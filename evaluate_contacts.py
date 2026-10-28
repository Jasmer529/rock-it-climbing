"""Evaluate predicted hold-contact events against human annotations.

The evaluator accepts the app's ``contacts.json`` format directly.  It also
understands the compact field names used in The Way Up paper (``extr``,
``hold``, ``start`` and ``end``), with ``--fps`` converting frames to time.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


LIMB_NAMES = {
    "lh": "left_hand",
    "rh": "right_hand",
    "lf": "left_foot",
    "rf": "right_foot",
    "left_hand": "left_hand",
    "right_hand": "right_hand",
    "left_foot": "left_foot",
    "right_foot": "right_foot",
}


def _event_list(payload: object) -> list[dict]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("events", "annotations", "usages", "contacts"):
            if isinstance(payload.get(key), list):
                return payload[key]
    raise ValueError("JSON 必须是事件列表，或包含 events/annotations/usages/contacts 列表")


def _hold_id(value: object) -> str:
    text = str(value).strip()
    if text.lower().startswith("h") and text[1:].isdigit():
        return f"H{int(text[1:]):02d}"
    if text.isdigit():
        return f"H{int(text):02d}"
    return text


def normalize_events(payload: object, fps: float | None = None) -> list[dict]:
    events = []
    for raw in _event_list(payload):
        limb = LIMB_NAMES.get(str(raw.get("limb", raw.get("extr", ""))).lower())
        if not limb:
            raise ValueError(f"未知肢体标记：{raw.get('limb', raw.get('extr'))}")
        hold = raw.get("hold_id", raw.get("hold"))
        if hold is None:
            raise ValueError("事件缺少 hold_id/hold")
        if "start_ms" in raw and "end_ms" in raw:
            start_ms, end_ms = float(raw["start_ms"]), float(raw["end_ms"])
        elif fps and "start" in raw and "end" in raw:
            start_ms = float(raw["start"]) * 1000 / fps
            end_ms = float(raw["end"]) * 1000 / fps
        else:
            raise ValueError("事件需要 start_ms/end_ms，或提供 --fps 后使用 start/end 帧")
        if start_ms < 0 or end_ms <= start_ms:
            raise ValueError(f"无效事件区间：{start_ms}–{end_ms}")
        events.append({"limb": limb, "hold_id": _hold_id(hold), "start_ms": start_ms, "end_ms": end_ms})
    return events


def temporal_iou(left: dict, right: dict) -> float:
    overlap = max(0.0, min(left["end_ms"], right["end_ms"]) - max(left["start_ms"], right["start_ms"]))
    union = max(left["end_ms"], right["end_ms"]) - min(left["start_ms"], right["start_ms"])
    return overlap / union if union > 0 else 0.0


def match_events(predictions: list[dict], ground_truth: list[dict], threshold: float) -> list[tuple[float, int, int]]:
    """Greedy one-to-one matching on the same limb and hold, highest tIoU first."""
    candidates = []
    for pred_index, pred in enumerate(predictions):
        for truth_index, truth in enumerate(ground_truth):
            if pred["limb"] == truth["limb"] and pred["hold_id"] == truth["hold_id"]:
                score = temporal_iou(pred, truth)
                if score > 0 and score >= threshold:
                    candidates.append((score, pred_index, truth_index))
    matched_predictions, matched_truth, matches = set(), set(), []
    for score, pred_index, truth_index in sorted(candidates, reverse=True):
        if pred_index in matched_predictions or truth_index in matched_truth:
            continue
        matched_predictions.add(pred_index)
        matched_truth.add(truth_index)
        matches.append((score, pred_index, truth_index))
    return matches


def evaluate(predictions: list[dict], ground_truth: list[dict], threshold: float) -> dict:
    matches = match_events(predictions, ground_truth, threshold)
    true_positive = len(matches)
    false_positive = len(predictions) - true_positive
    false_negative = len(ground_truth) - true_positive
    precision = true_positive / len(predictions) if predictions else (1.0 if not ground_truth else 0.0)
    recall = true_positive / len(ground_truth) if ground_truth else (1.0 if not predictions else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    boundary_errors = [
        (abs(predictions[p]["start_ms"] - ground_truth[t]["start_ms"]) +
         abs(predictions[p]["end_ms"] - ground_truth[t]["end_ms"])) / 2
        for _, p, t in matches
    ]
    return {
        "tiou_threshold": threshold,
        "ground_truth": len(ground_truth),
        "predictions": len(predictions),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_boundary_error_ms": round(sum(boundary_errors) / len(boundary_errors), 2) if boundary_errors else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate climbing hold-contact events")
    parser.add_argument("ground_truth", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--fps", type=float, help="FPS for ground-truth start/end frame numbers")
    args = parser.parse_args()
    truth = normalize_events(json.loads(args.ground_truth.read_text(encoding="utf-8")), args.fps)
    predictions = normalize_events(json.loads(args.predictions.read_text(encoding="utf-8")))
    report = {"results": [evaluate(predictions, truth, value) for value in (0.0, 0.3, 0.5)]}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
