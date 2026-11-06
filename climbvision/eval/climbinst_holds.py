"""Measure wall candidate coverage on ClimbInst's instance polygons.

This is a candidate *box* benchmark, not COCO mask AP. It quantifies whether
the wall detector gives the contact pipeline a usable region for each hold.

    .venv/Scripts/python.exe -m climbvision.eval.climbinst_holds --split test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

from climbvision.server import wall


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "outputs" / "ClimbInst"


def _truth(path: Path) -> tuple[np.ndarray, np.ndarray]:
    item = json.loads(path.read_text(encoding="utf-8"))
    boxes, centres = [], []
    for shape in item["shapes"]:
        pts = np.asarray(shape["points"], dtype=np.float32)
        if len(pts) < 3:
            continue
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        boxes.append((x0, y0, x1, y1))
        moment = cv2.moments(pts)
        if abs(moment["m00"]) > 1e-6:
            centres.append((moment["m10"] / moment["m00"], moment["m01"] / moment["m00"]))
        else:
            centres.append(tuple(pts.mean(axis=0)))
    return np.asarray(boxes, np.float32).reshape(-1, 4), np.asarray(centres, np.float32).reshape(-1, 2)


def _box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    left = np.maximum(a[:, None, :2], b[None, :, :2])
    right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.prod(np.maximum(right - left, 0), axis=2)
    area_a = np.prod(np.maximum(a[:, 2:] - a[:, :2], 0), axis=1)
    area_b = np.prod(np.maximum(b[:, 2:] - b[:, :2], 0), axis=1)
    return intersection / np.maximum(area_a[:, None] + area_b[None, :] - intersection, 1)


def _matches(iou: np.ndarray, threshold: float) -> int:
    if iou.size == 0:
        return 0
    rows, cols = np.where(iou >= threshold)
    used_rows, used_cols = set(), set()
    matched = 0
    for k in np.argsort(iou[rows, cols])[::-1]:
        row, col = int(rows[k]), int(cols[k])
        if row not in used_rows and col not in used_cols:
            used_rows.add(row)
            used_cols.add(col)
            matched += 1
    return matched


def evaluate(data_root: Path, split: str, limit: int | None = None,
             detector=None) -> dict:
    annotation_dir = data_root / split / "annotations"
    image_dir = data_root / split / "images"
    detector = detector or wall.hold_blobs
    aggregate = {key: 0 for key in ("images", "truth", "candidates", "match25", "match50",
                                     "covered_centres", "duplicate_truth", "merged_candidates")}
    rows = []
    paths = sorted(annotation_dir.glob("*.json"),
                   key=lambda path: hashlib.sha1(path.stem.encode()).hexdigest())
    for path in paths[:limit]:
        image_path = image_dir / f"{path.stem}.jpg"
        if not image_path.exists():
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        truth, centres = _truth(path)
        blobs = detector(image)
        found = np.asarray([(b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"])
                            for b in blobs], np.float32).reshape(-1, 4)
        iou = _box_iou(truth, found)
        covered = ((centres[:, None, 0] >= found[None, :, 0]) &
                   (centres[:, None, 0] < found[None, :, 2]) &
                   (centres[:, None, 1] >= found[None, :, 1]) &
                   (centres[:, None, 1] < found[None, :, 3]))
        row = {"image": path.name, "truth": len(truth), "candidates": len(found),
               "match25": _matches(iou, .25), "match50": _matches(iou, .50),
               "covered_centres": int(np.any(covered, axis=1).sum()),
               "duplicate_truth": int((covered.sum(axis=1) > 1).sum()),
               "merged_candidates": int((covered.sum(axis=0) > 1).sum())}
        rows.append(row)
        aggregate["images"] += 1
        for key in row.keys() - {"image"}:
            aggregate[key] += row[key]
    aggregate["box_recall25"] = aggregate["match25"] / max(aggregate["truth"], 1)
    aggregate["box_recall50"] = aggregate["match50"] / max(aggregate["truth"], 1)
    aggregate["box_precision50"] = aggregate["match50"] / max(aggregate["candidates"], 1)
    aggregate["box_f1_50"] = (2 * aggregate["box_precision50"] * aggregate["box_recall50"] /
                              max(aggregate["box_precision50"] + aggregate["box_recall50"], 1e-9))
    aggregate["centre_recall"] = aggregate["covered_centres"] / max(aggregate["truth"], 1)
    aggregate["rows"] = rows
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", type=Path, help="trained YOLO segmentation weights")
    parser.add_argument("--confidence", type=float, default=.15)
    parser.add_argument("--local-background", action="store_true")
    parser.add_argument("--threshold", type=float, default=38)
    args = parser.parse_args()
    detector = None
    if args.model:
        if not args.model.exists():
            parser.error(f"model not found: {args.model}")
        os.environ["CLIMBVISION_HOLD_MODEL"] = str(args.model.resolve())
        from climbvision.server import hold_model
        detector = lambda image: hold_model.predict_holds(image, args.confidence)
    else:
        detector = lambda image: wall.hold_blobs(image, threshold=args.threshold,
                                                 local_background=args.local_background)
    report = evaluate(args.data, args.split, args.limit, detector)
    summary = {k: v for k, v in report.items() if k != "rows"}
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
