"""Benchmark the app pipeline on The Way Up (CVPRW 2025, 22 attempts).

Two hold settings are evaluated with the exact functions the web app uses:

* ``oracle``: hold boxes from ``*_routeAnnotation.json`` (the condition of the
  dataset paper and of training-free baselines that are given hold boxes).
* ``auto``: holds proposed by the app (wall median image, colour proposals,
  sustained-contact filter), matched to the annotated boxes afterwards.

Pose landmarks are cached per model and frame rate, so re-running metrics or
the threshold ablation does not repeat inference.

Run (after extracting the 720p videos to data/datasets/the_way_up):
    .venv\\Scripts\\python.exe scripts/eval_way_up.py
    .venv\\Scripts\\python.exe scripts/eval_way_up.py --model lite --ablation
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contact import LIMBS, clean_holds, contacts_from_nearest, detect_contacts, filter_contacted_holds, nearest_holds  # noqa: E402
from demo import analyze  # noqa: E402
from evaluate_contacts import match_events, temporal_iou  # noqa: E402
from hold_segmentation import build_wall_reference, suggest_colored_holds  # noqa: E402
from moves import suggest_moves  # noqa: E402


DATASET = ROOT / "data" / "datasets" / "the_way_up"
OUT = ROOT / "outputs" / "way_up"
MODELS = {"full": ROOT / "models" / "pose_landmarker_full.task", "lite": ROOT / "models" / "pose_landmarker_lite.task"}
SOURCE_W, SOURCE_H, FRAME_MS = 720, 1280, 40  # annotations refer to the 720x1280, 25 fps videos
LIMB_CODES = {"lh": "left_hand", "rh": "right_hand", "lf": "left_foot", "rf": "right_foot"}
THRESHOLDS = (0.0, 0.3, 0.5)
# Participants 1-3 tune thresholds; 4-10 are held out (no climber in both splits).
DEV = {"p1", "p2a", "p2b", "p3"}
BOUNDARY_TOLERANCE_MS = 500
PAUSE_GAP_MS = 2000
EXPERIENCE = {"less than 1 year": 0, "1-2 years": 1, "2-5 years": 2, "5-10 years": 3, "more than 10 years": 4}


# ---------------------------------------------------------------- data loading

def attempts(only: set[str] | None = None) -> list[tuple[str, str]]:
    def key(name):
        match = re.fullmatch(r"p(\d+)([a-z]?)", name)
        return (int(match.group(1)), match.group(2)) if match else (999, name)
    result = []
    for folder in sorted((p for p in DATASET.glob("p*") if p.is_dir()), key=lambda p: key(p.name)):
        for route in ("green", "orange"):
            if (folder / f"{route}.mp4").is_file() and (only is None or f"{folder.name}/{route}" in only):
                result.append((folder.name, route))
    return result


def _ranges(text: str) -> list[tuple[int, int]]:
    spans = []
    for part in filter(None, (piece.strip() for piece in text.split(","))):
        a, _, b = part.partition("-")
        spans.append((int(a), int(b or a)))
    return spans


def load_truth(path: Path) -> tuple[list[dict], dict]:
    """Hold events in app format; wall contacts and unusable rows are counted, not scored."""
    events, skipped = [], {"wall": 0, "unparsed": 0}
    rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8-sig"))))[1:]
    for row in rows:
        if not row or not row[0].strip():
            continue
        match = re.fullmatch(r"([lr][hf])\s*(\d+|w)", row[0].strip(), re.I)
        if not match or len(row) < 3:
            skipped["unparsed"] += 1
            continue
        if match.group(2).lower() == "w":
            skipped["wall"] += 1
            continue
        start, end = int(row[1]), int(row[2])
        if end < start:
            skipped["unparsed"] += 1
            continue
        occluded = sum(min(b, end) - max(a, start) + 1 for a, b in _ranges(row[3] if len(row) > 3 else "")
                       if min(b, end) >= max(a, start))
        events.append({
            "limb": LIMB_CODES[match.group(1).lower()],
            "hold_id": f"H{int(match.group(2)) + 1:02}",  # clean_holds numbers boxes from H01
            "start_ms": start * FRAME_MS, "end_ms": (end + 1) * FRAME_MS,
            "occluded_ratio": occluded / (end - start + 1),
        })
    return sorted(events, key=lambda e: (e["start_ms"], e["limb"])), skipped


def load_holds(path: Path, width: int, height: int) -> tuple[list[dict], list[bool]]:
    sx, sy = width / SOURCE_W, height / SOURCE_H
    raw, footholds = [], []
    for box in json.loads(path.read_text(encoding="utf-8"))["holds"]:
        x0, y0 = box["topLeftCorner"]["x"] * sx, box["topLeftCorner"]["y"] * sy
        x1, y1 = box["bottomRightCorner"]["x"] * sx, box["bottomRightCorner"]["y"] * sy
        x0, x1 = max(0, min(x0, x1)), min(width - 1, max(x0, x1))
        y0, y1 = max(0, min(y0, y1)), min(height - 1, max(y0, y1))
        polygon = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        radius = max(5, math.ceil(math.hypot(x1 - x0, y1 - y0) / 2))
        raw.append({"x": (x0 + x1) / 2, "y": (y0 + y1) / 2, "radius": radius, "polygon": polygon})
        footholds.append(bool(box.get("isFoothold")))
    return clean_holds(raw, width, height), footholds


def load_homography(path: Path):
    try:
        matrix = np.asarray(json.loads(path.read_text(encoding="utf-8"))["homography_mat"], dtype=np.float64)
        return matrix if matrix.shape == (3, 3) else None
    except (OSError, KeyError, ValueError):
        return None


def load_participants() -> dict[str, dict]:
    path = DATASET / "participant_form_data.csv"
    if not path.is_file():
        return {}
    result = {}
    for row in csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig"))):
        notes = (row.get("notes") or "").lower()
        familiarity = 2 if "knew routes" in notes else 1 if "flash" in notes else 0 if "on sight" in notes else None
        result[str(int(row["Participant ID"]))] = {
            "experience": EXPERIENCE.get(row.get("For how long have you been climbing?", "").strip()),
            "height_cm": float(row["height (in cm)"]) if row.get("height (in cm)") else None,
            "familiarity": familiarity,
        }
    return result


def pose_payload(pid: str, route: str, model: str, fps: float) -> dict:
    cache = OUT / "pose" / f"{model}_{fps:g}fps" / f"{pid}_{route}"
    landmarks = cache / "landmarks.json"
    if not landmarks.is_file():
        started = time.time()
        analyze(DATASET / pid / f"{route}.mp4", cache, MODELS[model], target_fps=fps, max_seconds=None)
        for name in ("trajectory.mp4", "route_map.png"):
            (cache / name).unlink(missing_ok=True)
        print(f"  pose {pid}/{route}: {time.time() - started:.0f} s", flush=True)
    return json.loads(landmarks.read_text(encoding="utf-8"))


def duration_ms(payload: dict) -> int:
    return payload["timeline"][-1]["time_ms"] + round(1000 / payload["processed_fps"])


# ---------------------------------------------------------------- metrics

def prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def event_counts(pred: list[dict], truth: list[dict], threshold: float) -> dict:
    matches = match_events(pred, truth, threshold)
    onset = [pred[p]["start_ms"] - truth[t]["start_ms"] for _, p, t in matches]
    offset = [pred[p]["end_ms"] - truth[t]["end_ms"] for _, p, t in matches]
    return {"tp": len(matches), "fp": len(pred) - len(matches), "fn": len(truth) - len(matches),
            "onset": onset, "offset": offset, "matched_truth": {t for _, _, t in matches}}


def frame_counts(active_frames: list[dict], timeline: list[dict], truth: list[dict]) -> dict:
    """Per sampled frame and limb: is the limb on a hold, and on the right one?"""
    counts = dict.fromkeys(("tp", "fp", "fn", "tn", "hold_correct", "both"), 0)
    for frame_index, row in enumerate(timeline):
        t = row["time_ms"]
        for limb in LIMBS:
            truth_holds = {e["hold_id"] for e in truth if e["limb"] == limb and e["start_ms"] <= t < e["end_ms"]}
            predicted = active_frames[frame_index].get(limb)
            if predicted and truth_holds:
                counts["tp"] += 1
                counts["both"] += 1
                counts["hold_correct"] += predicted in truth_holds
            elif predicted:
                counts["fp"] += 1
            elif truth_holds:
                counts["fn"] += 1
            else:
                counts["tn"] += 1
    return counts


def edit_distance(a: list, b: list) -> int:
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def hand_sequence(events: list[dict]) -> list[str]:
    sequence = []
    for event in sorted(events, key=lambda e: e["start_ms"]):
        if event["limb"].endswith("hand") and (not sequence or sequence[-1] != event["hold_id"]):
            sequence.append(event["hold_id"])
    return sequence


def boundary_counts(pred_moves: list[dict], truth_moves: list[dict]) -> dict:
    pred = [(m["end_ms"], m) for m in pred_moves[:-1]]
    truth = [(m["end_ms"], m) for m in truth_moves[:-1]]
    pairs = sorted((abs(p - t), i, j) for i, (p, _) in enumerate(pred) for j, (t, _) in enumerate(truth)
                   if abs(p - t) <= BOUNDARY_TOLERANCE_MS)
    used_p, used_t, matched = set(), set(), []
    for distance, i, j in pairs:
        if i not in used_p and j not in used_t:
            used_p.add(i)
            used_t.add(j)
            matched.append((distance, i, j))
    same_target = sum(pred[i][1]["target_hold_id"] == truth[j][1]["target_hold_id"] for _, i, j in matched)
    return {"tp": len(matched), "fp": len(pred) - len(matched), "fn": len(truth) - len(matched),
            "errors": [d for d, _, _ in matched], "same_target": same_target}


def efficiency(events: list[dict], moves: list[dict]) -> dict:
    """Observable movement descriptors; none of them is an energy estimate."""
    if not events:
        return {"climb_time_s": 0, "hand_moves": 0, "hand_contacts": 0, "foot_contacts": 0, "repeat_hand_contacts": 0,
                "short_hand_contacts": 0, "mean_hand_contact_s": 0, "pause_time_s": 0, "moves_per_min": 0}
    start, end = min(e["start_ms"] for e in events), max(e["end_ms"] for e in events)
    hands = [e for e in events if e["limb"].endswith("hand")]
    # Re-gripping or returning to a hold the same hand already used.
    seen, repeats = {}, 0
    for event in sorted(hands, key=lambda e: e["start_ms"]):
        used = seen.setdefault(event["limb"], set())
        repeats += event["hold_id"] in used
        used.add(event["hold_id"])
    onsets = sorted(e["start_ms"] for e in events)
    pause = sum(max(0, b - a - PAUSE_GAP_MS) for a, b in zip(onsets, onsets[1:]))
    hand_moves = sum(m["type"] == "hand_move" for m in moves)
    climb_s = (end - start) / 1000
    return {
        "climb_time_s": round(climb_s, 2),
        "hand_moves": hand_moves,
        "hand_contacts": len(hands),
        "foot_contacts": len(events) - len(hands),
        "repeat_hand_contacts": repeats,
        "short_hand_contacts": sum(e["end_ms"] - e["start_ms"] < 500 for e in hands),
        "mean_hand_contact_s": round(float(np.mean([e["end_ms"] - e["start_ms"] for e in hands])) / 1000, 2) if hands else 0,
        "pause_time_s": round(pause / 1000, 2),
        "moves_per_min": round(hand_moves / climb_s * 60, 2) if climb_s else 0,
    }


def body_path(payload: dict, homography) -> dict:
    """Torso path on the wall plane (cm) using the dataset's bolt-hole homography."""
    points = [row["tracks"].get("body") for row in payload["timeline"]]
    points = [p for p in points if p]
    if len(points) < 2 or homography is None:
        return {"torso_path_m": None, "vertical_gain_m": None, "path_straightness": None}
    sx, sy = SOURCE_W / payload["width"], SOURCE_H / payload["height"]
    image = np.asarray([[[x * sx, y * sy] for x, y in points]], dtype=np.float64)
    world = cv2.perspectiveTransform(image, homography)[0] / 100  # cm -> m
    steps = np.linalg.norm(np.diff(world, axis=0), axis=1)
    steps = steps[steps < 0.5]  # drop pose jumps (> 0.5 m between samples)
    length = float(steps.sum())
    gain = float(world[:, 1].max() - world[:, 1].min())
    return {"torso_path_m": round(length, 2), "vertical_gain_m": round(gain, 2),
            "path_straightness": round(gain / length, 3) if length else None}


def ranks(values) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = values.argsort()
    result = np.empty(len(values))
    result[order] = np.arange(len(values))
    for value in np.unique(values):
        tied = values == value
        result[tied] = result[tied].mean()
    return result


def spearman(a, b) -> float | None:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return round(float(np.corrcoef(ranks(a), ranks(b))[0, 1]), 3)


def icc_a1(a, b) -> float | None:
    """ICC(A,1): two-way, absolute agreement, single measurement (McGraw & Wong)."""
    data = np.column_stack([a, b]).astype(float)
    n, k = data.shape
    if n < 3:
        return None
    grand = data.mean()
    msr = k * ((data.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((data.mean(axis=0) - grand) ** 2).sum() / (k - 1)
    sse = ((data - data.mean(axis=1, keepdims=True) - data.mean(axis=0, keepdims=True) + grand) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    denominator = msr + (k - 1) * mse + k * (msc - mse) / n
    return round(float((msr - mse) / denominator), 3) if denominator else None


# ---------------------------------------------------------------- auto holds

def match_proposals(proposals: list[dict], boxes: list[dict]) -> dict[int, str]:
    """Proposal index -> annotated hold id when its centroid falls in an (expanded) box."""
    pairs = []
    for i, hold in enumerate(proposals):
        for box in boxes:
            xs, ys = [p[0] for p in box["polygon"]], [p[1] for p in box["polygon"]]
            pad_x, pad_y = max(6, 0.25 * (max(xs) - min(xs))), max(6, 0.25 * (max(ys) - min(ys)))
            if min(xs) - pad_x <= hold["x"] <= max(xs) + pad_x and min(ys) - pad_y <= hold["y"] <= max(ys) + pad_y:
                pairs.append((math.dist((hold["x"], hold["y"]), (box["x"], box["y"])), i, box["id"]))
    used_p, used_b, mapping = set(), set(), {}
    for _, i, hold_id in sorted(pairs):
        if i not in used_p and hold_id not in used_b:
            used_p.add(i)
            used_b.add(hold_id)
            mapping[i] = hold_id
    return mapping


def auto_holds(pid: str, route: str, payload: dict, model: str, fps: float) -> list[dict]:
    reference = OUT / "pose" / f"{model}_{fps:g}fps" / f"{pid}_{route}" / "wall_reference.png"
    result = build_wall_reference(DATASET / pid / f"{route}.mp4", reference, 0, duration_ms(payload),
                                  payload["width"], payload["height"])
    return filter_contacted_holds(payload, suggest_colored_holds(result["image"]))


# ---------------------------------------------------------------- evaluation

def evaluate_attempt(pid, route, payload, truth, boxes, footholds, homography, params, with_auto, model, fps):
    pred, active = detect_contacts(payload, boxes, **params)
    total_ms = duration_ms(payload)
    truth_moves, pred_moves = suggest_moves(truth, total_ms), suggest_moves(pred, total_ms)
    result = {
        "attempt": f"{pid}/{route}", "pid": pid, "route": route,
        "split": "dev" if pid in DEV else "test",
        "pose_frames": f"{payload['frames_with_pose']}/{payload['frames']}",
        "events": {str(th): event_counts(pred, truth, th) for th in THRESHOLDS},
        "by_limb": {group: {str(th): event_counts([e for e in pred if e["limb"].endswith(group)],
                                                  [e for e in truth if e["limb"].endswith(group)], th)
                            for th in THRESHOLDS} for group in ("hand", "foot")},
        "frames": frame_counts(active, payload["timeline"], truth),
        "occlusion": [(e["occluded_ratio"] >= 0.5) for e in truth],
        "hold_sets": {},
        "sequence_ned": None,
        "boundaries": boundary_counts(pred_moves, truth_moves),
        "move_count": {"truth": len(truth_moves), "pred": len(pred_moves)},
        "efficiency": {"truth": efficiency(truth, truth_moves), "pred": efficiency(pred, pred_moves)},
        "body": body_path(payload, homography),
    }
    for name, keep in (("any", lambda e: True), ("hand", lambda e: e["limb"].endswith("hand"))):
        used_truth = {e["hold_id"] for e in truth if keep(e)}
        used_pred = {e["hold_id"] for e in pred if keep(e)}
        result["hold_sets"][name] = {"tp": len(used_truth & used_pred), "fp": len(used_pred - used_truth),
                                     "fn": len(used_truth - used_pred)}
    a, b = hand_sequence(truth), hand_sequence(pred)
    result["sequence_ned"] = round(edit_distance(a, b) / max(1, len(a), len(b)), 4)
    if with_auto:
        proposals = auto_holds(pid, route, payload, model, fps)
        mapping = match_proposals(proposals, boxes)
        used = {e["hold_id"] for e in truth}
        foot_ids = {box["id"] for box, foot in zip(boxes, footholds) if foot}
        matched_used = {hold_id for hold_id in mapping.values() if hold_id in used}
        numbered = clean_holds(proposals, payload["width"], payload["height"])
        rename = {hold["id"]: mapping.get(i, f"X{i + 1:02}") for i, hold in enumerate(numbered)}
        auto_pred = [{**e, "hold_id": rename[e["hold_id"]]} for e in detect_contacts(payload, numbered, **params)[0]]
        result["auto"] = {
            "proposals": len(proposals),
            "proposal_tp": sum(hold_id in used for hold_id in mapping.values()),
            "used_holds": len(used), "used_recalled": len(matched_used),
            "used_foot": len(used & foot_ids), "used_foot_recalled": len(matched_used & foot_ids),
            "events": {str(th): event_counts(auto_pred, truth, th) for th in THRESHOLDS},
        }
    return result


def pooled(rows: list[dict], getter) -> dict:
    tp = sum(getter(r)["tp"] for r in rows)
    fp = sum(getter(r)["fp"] for r in rows)
    fn = sum(getter(r)["fn"] for r in rows)
    return prf(tp, fp, fn)


def summarize(rows: list[dict], participants: dict) -> dict:
    summary = {"attempts": len(rows)}
    splits = {"all": rows, "test": [r for r in rows if r["split"] == "test"], "dev": [r for r in rows if r["split"] == "dev"]}
    for split, subset in splits.items():
        if not subset:
            continue
        block = {"n": len(subset)}
        for th in map(str, THRESHOLDS):
            block[f"event_tiou_{th}"] = pooled(subset, lambda r: r["events"][th])
            block[f"event_tiou_{th}"]["macro_f1"] = round(float(np.mean([prf(**{k: r["events"][th][k] for k in ("tp", "fp", "fn")})["f1"] for r in subset])), 4)
            for group in ("hand", "foot"):
                block[f"{group}_tiou_{th}"] = pooled(subset, lambda r: r["by_limb"][group][th])
            if "auto" in subset[0]:
                block[f"auto_event_tiou_{th}"] = pooled(subset, lambda r: r["auto"]["events"][th])
        onset = [x for r in subset for x in r["events"]["0.3"]["onset"]]
        offset = [x for r in subset for x in r["events"]["0.3"]["offset"]]
        block["boundary_tiou_0.3_ms"] = {
            "onset_mae": round(float(np.mean(np.abs(onset))), 1) if onset else None,
            "onset_bias": round(float(np.mean(onset)), 1) if onset else None,
            "offset_mae": round(float(np.mean(np.abs(offset))), 1) if offset else None,
            "offset_bias": round(float(np.mean(offset)), 1) if offset else None,
        }
        frames = {k: sum(r["frames"][k] for r in subset) for k in subset[0]["frames"]}
        block["frame"] = {**prf(frames["tp"], frames["fp"], frames["fn"]),
                          "hold_accuracy_when_both_in_contact": round(frames["hold_correct"] / frames["both"], 4) if frames["both"] else None,
                          "state_accuracy": round((frames["tn"] + frames["hold_correct"]) / sum(frames[k] for k in ("tp", "fp", "fn", "tn")), 4)}
        occlusion = {"occluded": [0, 0], "visible": [0, 0]}
        for r in subset:
            for index, occluded in enumerate(r["occlusion"]):
                bucket = occlusion["occluded" if occluded else "visible"]
                bucket[0] += 1
                bucket[1] += index in r["events"]["0.3"]["matched_truth"]
        block["recall_by_occlusion_tiou_0.3"] = {k: {"n": n, "recall": round(hit / n, 4) if n else None} for k, (n, hit) in occlusion.items()}
        for name in ("any", "hand"):
            stats = pooled(subset, lambda r: r["hold_sets"][name])
            jaccard = [r["hold_sets"][name]["tp"] / max(1, sum(r["hold_sets"][name].values())) for r in subset]
            block[f"hold_usage_{name}"] = {**stats, "mean_jaccard": round(float(np.mean(jaccard)), 4)}
        block["hand_sequence_ned_mean"] = round(float(np.mean([r["sequence_ned"] for r in subset])), 4)
        block["move_boundary_pm500ms"] = pooled(subset, lambda r: r["boundaries"])
        errors = [x for r in subset for x in r["boundaries"]["errors"]]
        block["move_boundary_pm500ms"]["mean_abs_error_ms"] = round(float(np.mean(errors)), 1) if errors else None
        matched = sum(r["boundaries"]["tp"] for r in subset)
        block["move_boundary_pm500ms"]["target_hold_accuracy"] = round(sum(r["boundaries"]["same_target"] for r in subset) / matched, 4) if matched else None
        block["move_count_mae"] = round(float(np.mean([abs(r["move_count"]["truth"] - r["move_count"]["pred"]) for r in subset])), 2)
        if "auto" in subset[0]:
            props = sum(r["auto"]["proposals"] for r in subset)
            block["auto_holds"] = {
                "proposal_precision": round(sum(r["auto"]["proposal_tp"] for r in subset) / props, 4) if props else None,
                "used_hold_recall": round(sum(r["auto"]["used_recalled"] for r in subset) / max(1, sum(r["auto"]["used_holds"] for r in subset)), 4),
                "used_foothold_recall": round(sum(r["auto"]["used_foot_recalled"] for r in subset) / max(1, sum(r["auto"]["used_foot"] for r in subset)), 4),
                "mean_proposals": round(props / len(subset), 1),
            }
        summary[split] = block

    agreement = {}
    for metric in rows[0]["efficiency"]["truth"]:
        truth = [r["efficiency"]["truth"][metric] for r in rows]
        pred = [r["efficiency"]["pred"][metric] for r in rows]
        agreement[metric] = {"truth_mean": round(float(np.mean(truth)), 2), "pred_mean": round(float(np.mean(pred)), 2),
                             "mae": round(float(np.mean(np.abs(np.subtract(truth, pred)))), 2),
                             "spearman": spearman(truth, pred), "icc_a1": icc_a1(truth, pred)}
    summary["efficiency_agreement"] = agreement

    validity = {}
    for factor in ("experience", "familiarity"):
        for route in ("green", "orange"):
            subset = [r for r in rows if r["route"] == route and participants.get(re.sub(r"\D", "", r["pid"]), {}).get(factor) is not None]
            values = [participants[re.sub(r"\D", "", r["pid"])][factor] for r in subset]
            for metric in ("climb_time_s", "hand_moves", "repeat_hand_contacts", "pause_time_s"):
                validity[f"{factor}|{route}|{metric}(truth)"] = {"n": len(subset), "spearman": spearman(values, [r["efficiency"]["truth"][metric] for r in subset])}
            straightness = [(v, r["body"]["path_straightness"]) for v, r in zip(values, subset) if r["body"]["path_straightness"] is not None]
            if straightness:
                validity[f"{factor}|{route}|path_straightness(pose)"] = {"n": len(straightness), "spearman": spearman(*zip(*straightness))}
    summary["construct_validity"] = validity
    return summary


def ablation(cache: list) -> list[dict]:
    """Grid on oracle holds; hold matching is computed once per margin/visibility pair."""
    rows = []
    for margin in (0.0, 0.018, 0.036, 0.054):
        for visibility in (0.3, 0.45, 0.6):
            nearest = [(pid, payload, truth, nearest_holds(payload, boxes, margin, visibility))
                       for pid, payload, truth, boxes in cache]
            for dwell in (1, 2, 3, 4, 6):
                for gap in (1, 3, 6, 12):
                    totals = {"dev": [0, 0, 0], "test": [0, 0, 0]}
                    for pid, payload, truth, by_limb in nearest:
                        pred, _ = contacts_from_nearest(payload, by_limb, dwell, gap)
                        counts = event_counts(pred, truth, 0.5)
                        bucket = totals["dev" if pid in DEV else "test"]
                        bucket[0] += counts["tp"]
                        bucket[1] += counts["fp"]
                        bucket[2] += counts["fn"]
                    rows.append({"dwell_frames": dwell, "margin_ratio": margin, "min_visibility": visibility,
                                 "max_gap_frames": gap, "dev_f1": prf(*totals["dev"])["f1"], "test_f1": prf(*totals["test"])["f1"]})
    return sorted(rows, key=lambda r: -r["dev_f1"])


# ---------------------------------------------------------------- report

def _fmt(value):
    return "–" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)


def markdown(summary: dict, meta: dict, ablation_rows: list[dict] | None) -> str:
    lines = [f"# The Way Up 评测报告", "",
             f"- 姿态模型：MediaPipe Pose Landmarker **{meta['model']}**，分析帧率 {meta['fps']:g} fps；接触参数 `{meta['params']}`",
             f"- 尝试数 {summary['attempts']}；dev = {sorted(DEV)}，其余为 test；墙面接触 {meta['skipped']['wall']} 条、无法解析 {meta['skipped']['unparsed']} 条不计分",
             f"- 生成时间 {meta['generated']}；姿态推理总耗时 {meta['pose_seconds']:.0f} s", ""]
    for split in ("all", "test"):
        block = summary.get(split)
        if not block:
            continue
        lines += [f"## {split}（n = {block['n']}）", "", "### 1. 接触事件检测（同肢体 + 同岩点 + tIoU 阈值，一对一匹配）", "",
                  "| 设置 | tIoU | Precision | Recall | F1 | macro-F1 |", "| --- | --- | --- | --- | --- | --- |"]
        for th in map(str, THRESHOLDS):
            e = block[f"event_tiou_{th}"]
            lines.append(f"| oracle 岩点 · 全部肢体 | {th} | {e['precision']:.3f} | {e['recall']:.3f} | {e['f1']:.3f} | {e['macro_f1']:.3f} |")
        for group, label in (("hand", "手"), ("foot", "脚")):
            for th in map(str, THRESHOLDS):
                e = block[f"{group}_tiou_{th}"]
                lines.append(f"| oracle 岩点 · {label} | {th} | {e['precision']:.3f} | {e['recall']:.3f} | {e['f1']:.3f} | |")
        if "auto_event_tiou_0.5" in block:
            for th in map(str, THRESHOLDS):
                e = block[f"auto_event_tiou_{th}"]
                lines.append(f"| 自动岩点（端到端） | {th} | {e['precision']:.3f} | {e['recall']:.3f} | {e['f1']:.3f} | |")
        b = block["boundary_tiou_0.3_ms"]
        o = block["recall_by_occlusion_tiou_0.3"]
        f = block["frame"]
        lines += ["", f"- 匹配事件边界误差（tIoU≥0.3）：起点 MAE {_fmt(b['onset_mae'])} ms（偏差 {_fmt(b['onset_bias'])}），终点 MAE {_fmt(b['offset_mae'])} ms（偏差 {_fmt(b['offset_bias'])}）",
                  f"- 遮挡分层召回（tIoU≥0.3）：遮挡≥50% 的事件 {_fmt(o['occluded']['recall'])}（n={o['occluded']['n']}），其余 {_fmt(o['visible']['recall'])}（n={o['visible']['n']}）",
                  f"- 帧级：接触 P/R/F1 = {f['precision']:.3f}/{f['recall']:.3f}/{f['f1']:.3f}；双方都在接触时岩点一致率 {_fmt(f['hold_accuracy_when_both_in_contact'])}；整体状态准确率 {_fmt(f['state_accuracy'])}", "",
                  "### 2. 岩点使用（每次尝试用过哪些岩点，The Way Up 原任务）", "",
                  "| 范围 | Precision | Recall | F1 | 平均 Jaccard |", "| --- | --- | --- | --- | --- |"]
        for name, label in (("any", "任意肢体"), ("hand", "仅手")):
            h = block[f"hold_usage_{name}"]
            lines.append(f"| {label} | {h['precision']:.3f} | {h['recall']:.3f} | {h['f1']:.3f} | {h['mean_jaccard']:.3f} |")
        if "auto_holds" in block:
            a = block["auto_holds"]
            lines += ["", f"- 自动岩点候选：每次平均 {a['mean_proposals']} 个，Precision {_fmt(a['proposal_precision'])}；被使用岩点的召回 {_fmt(a['used_hold_recall'])}，其中脚点召回 {_fmt(a['used_foothold_recall'])}"]
        m = block["move_boundary_pm500ms"]
        lines += ["", "### 3. 序列与 Move 切分", "",
                  f"- 手部岩点序列归一化编辑距离（越低越好）：{block['hand_sequence_ned_mean']:.3f}",
                  f"- Move 边界 ±{BOUNDARY_TOLERANCE_MS} ms：P/R/F1 = {m['precision']:.3f}/{m['recall']:.3f}/{m['f1']:.3f}，匹配边界平均误差 {_fmt(m['mean_abs_error_ms'])} ms，目标岩点一致率 {_fmt(m['target_hold_accuracy'])}",
                  f"- 每次尝试 move 数量 MAE：{block['move_count_mae']}", ""]
    lines += ["## 4. 效率描述指标：自动 vs 真值（全部尝试）", "",
              "| 指标 | 真值均值 | 自动均值 | MAE | Spearman ρ | ICC(A,1) |", "| --- | --- | --- | --- | --- | --- |"]
    for metric, a in summary["efficiency_agreement"].items():
        lines.append(f"| {metric} | {a['truth_mean']} | {a['pred_mean']} | {a['mae']} | {_fmt(a['spearman'])} | {_fmt(a['icc_a1'])} |")
    lines += ["", "## 5. 构念效度（探索性，n 很小，仅作描述）", "", "| 因素 · 线路 · 指标 | n | Spearman ρ |", "| --- | --- | --- |"]
    for key, value in summary["construct_validity"].items():
        if value["n"] >= 3:
            lines.append(f"| {key} | {value['n']} | {_fmt(value['spearman'])} |")
    if ablation_rows:
        lines += ["", "## 6. 参数消融（oracle 岩点，事件 F1@tIoU 0.5；按 dev 排序，test 仅报告）", "",
                  "| dwell_frames | margin_ratio | min_visibility | max_gap_frames | dev F1 | test F1 |", "| --- | --- | --- | --- | --- | --- |"]
        for row in ablation_rows[:12]:
            lines.append(f"| {row['dwell_frames']} | {row['margin_ratio']} | {row['min_visibility']} | {row['max_gap_frames']} | {row['dev_f1']:.3f} | {row['test_f1']:.3f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", choices=sorted(MODELS), default="full")
    parser.add_argument("--fps", type=float, default=12, help="analysis frame rate, as in the web app")
    parser.add_argument("--only", nargs="*", help="limit to attempts such as p1/green")
    parser.add_argument("--no-auto", action="store_true", help="skip the automatic hold proposal setting")
    parser.add_argument("--ablation", action="store_true", help="grid over dwell, margin and visibility thresholds")
    parser.add_argument("--dwell-frames", type=int, default=2)
    parser.add_argument("--margin-ratio", type=float, default=0.018)
    parser.add_argument("--min-visibility", type=float, default=0.45)
    parser.add_argument("--max-gap-frames", type=int, default=1)
    parser.add_argument("--tag", help="suffix for report file names, e.g. tuned")
    args = parser.parse_args()
    selected = attempts(set(args.only) if args.only else None)
    if not selected:
        raise SystemExit(f"No attempts found under {DATASET}; extract the 720p videos and annotations first")
    params = {"dwell_frames": args.dwell_frames, "margin_ratio": args.margin_ratio,
              "min_visibility": args.min_visibility, "max_gap_frames": args.max_gap_frames}
    participants = load_participants()
    rows, cache, skipped, pose_seconds = [], [], {"wall": 0, "unparsed": 0}, 0.0
    for pid, route in selected:
        print(f"{pid}/{route}", flush=True)
        started = time.time()
        payload = pose_payload(pid, route, args.model, args.fps)
        pose_seconds += time.time() - started
        truth, dropped = load_truth(DATASET / pid / f"{route}_holdUsage.csv")
        for key in skipped:
            skipped[key] += dropped[key]
        boxes, footholds = load_holds(DATASET / pid / f"{route}_routeAnnotation.json", payload["width"], payload["height"])
        homography = load_homography(DATASET / pid / f"{route}_bolt_holes.json")
        rows.append(evaluate_attempt(pid, route, payload, truth, boxes, footholds, homography, params,
                                     not args.no_auto, args.model, args.fps))
        cache.append((pid, payload, truth, boxes))
    summary = summarize(rows, participants)
    ablation_rows = ablation(cache) if args.ablation else None
    meta = {"model": args.model, "fps": args.fps, "params": params, "skipped": skipped,
            "pose_seconds": pose_seconds, "generated": time.strftime("%Y-%m-%d %H:%M")}
    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"report_{args.model}_{args.fps:g}fps" + ("_subset" if args.only else "") + (f"_{args.tag}" if args.tag else "")
    for row in rows:
        for counts in [*row["events"].values(), *(v for g in row["by_limb"].values() for v in g.values()),
                       *row.get("auto", {}).get("events", {}).values()]:
            counts["matched_truth"] = sorted(counts["matched_truth"])
    (OUT / f"{stem}.json").write_text(json.dumps({"meta": meta, "summary": summary, "attempts": rows, "ablation": ablation_rows},
                                                 ensure_ascii=False, indent=1), encoding="utf-8")
    with (OUT / f"{stem}_attempts.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        metrics = list(rows[0]["efficiency"]["truth"])
        writer.writerow(["attempt", "split", "pose_frames", "f1_tiou0.5", "sequence_ned", *[f"truth_{m}" for m in metrics],
                         *[f"pred_{m}" for m in metrics], "torso_path_m", "vertical_gain_m", "path_straightness"])
        for row in rows:
            e = row["events"]["0.5"]
            writer.writerow([row["attempt"], row["split"], row["pose_frames"], prf(e["tp"], e["fp"], e["fn"])["f1"], row["sequence_ned"],
                             *[row["efficiency"]["truth"][m] for m in metrics], *[row["efficiency"]["pred"][m] for m in metrics],
                             row["body"]["torso_path_m"], row["body"]["vertical_gain_m"], row["body"]["path_straightness"]])
    report = markdown(summary, meta, ablation_rows)
    (OUT / f"{stem}.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved {OUT / stem}.{{md,json}} and {stem}_attempts.csv")


if __name__ == "__main__":
    main()
