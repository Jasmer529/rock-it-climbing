"""The Way Up loader: attempts, hold boxes, homography and contact ground truth."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "datasets" / "the_way_up"
DEV = {"p1", "p2a", "p2b", "p3"}
LIMBS = {"lh": "left_hand", "rh": "right_hand", "lf": "left_foot", "rf": "right_foot"}
EXPERIENCE = {"less than 1 year": 0, "1-2 years": 1, "2-5 years": 2, "5-10 years": 3, "more than 10 years": 4}


def attempts() -> list[tuple[str, str]]:
    out = []
    for folder in sorted(DATASET.glob("p*")):
        for route in ("green", "orange"):
            if (folder / f"{route}.mp4").exists() and (folder / f"{route}_holdUsage.csv").exists():
                out.append((folder.name, route))
    return out


def split(pid: str) -> str:
    return "dev" if pid in DEV else "test"


def holds(pid: str, route: str) -> list[dict]:
    data = json.loads((DATASET / pid / f"{route}_routeAnnotation.json").read_text())
    out = []
    for i, h in enumerate(data["holds"]):
        x0, y0 = h["topLeftCorner"]["x"], h["topLeftCorner"]["y"]
        x1, y1 = h["bottomRightCorner"]["x"], h["bottomRightCorner"]["y"]
        out.append({"id": i, "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0, "foothold": bool(h["isFoothold"])})
    return out


def homography(pid: str, route: str):
    """Image pixels -> wall cm, solved from the bolt-hole correspondences.

    The shipped `homography_mat` is not used. In 20 of the 22 four-point files
    the two top world points are listed in the opposite left/right order to
    their image points, so that matrix folds the wall onto itself (a bow-tie;
    the old pipeline's "17 km torso path" came from this). Four-point files are
    therefore paired geometrically: bottom-left, bottom-right, top-left,
    top-right in both spaces. p2a/green lists a full 350-point bolt grid in the
    right order and is fitted by least squares instead.
    """
    path = DATASET / pid / f"{route}_bolt_holes.json"
    if not path.exists():
        return None
    import cv2
    import numpy as np
    data = json.loads(path.read_text())
    src = np.asarray(data["img_coords"], np.float64)
    dst = np.asarray(data["world_coords"], np.float64)[:, :2]
    if len(src) > 4:
        return cv2.findHomography(src, dst, 0)[0].tolist()

    def corners(pts, y_up):
        bottom_first = np.argsort(-pts[:, 1] if not y_up else pts[:, 1])
        bottom, top = pts[bottom_first[:2]], pts[bottom_first[2:]]
        return np.vstack([bottom[np.argsort(bottom[:, 0])], top[np.argsort(top[:, 0])]]).astype(np.float32)

    return cv2.getPerspectiveTransform(corners(src, False), corners(dst, True)).tolist()


def _spans(text: str) -> list[tuple[int, int]]:
    out = []
    for part in filter(None, (p.strip() for p in text.split(","))):
        a, _, b = part.partition("-")
        out.append((int(a), int(b or a)))
    return out


def contacts(pid: str, route: str) -> tuple[list[dict], dict]:
    """Ground-truth contact events in 25 fps frame numbers; wall rubs are counted, not scored."""
    text = (DATASET / pid / f"{route}_holdUsage.csv").read_text(encoding="utf-8-sig")
    events, skipped = [], {"wall": 0, "unparsed": 0}
    for row in list(csv.reader(io.StringIO(text)))[1:]:
        if not row or not row[0].strip():
            continue
        label, *_ = row[0].strip().split(" ", 1) + [""]
        target = row[0].strip()[len(label):].strip()
        if label not in LIMBS or not target.isdigit():
            skipped["wall" if target == "w" else "unparsed"] += 1
            continue
        start, end = int(row[1]), int(row[2])
        occluded = sum(b - a + 1 for a, b in _spans(row[3] if len(row) > 3 else ""))
        events.append({"limb": LIMBS[label], "hold": int(target), "start": start, "end": end,
                       "occluded": occluded / max(1, end - start + 1)})
    return events, skipped


def participants() -> dict[str, dict]:
    text = (DATASET / "participant_form_data.csv").read_text(encoding="utf-8-sig")
    out = {}
    for row in csv.DictReader(io.StringIO(text)):
        notes = (row.get("notes") or "").lower()
        familiarity = 2 if "knew" in notes else 1 if "flash" in notes else 0
        out[row["Participant ID"].strip()] = {
            "experience": EXPERIENCE.get(row["For how long have you been climbing?"].strip(), None),
            "familiarity": familiarity,
            "height_cm": float(row["height (in cm)"] or 0) or None,
        }
    return out
