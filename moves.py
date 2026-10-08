"""Suggest editable move intervals from hold contact events."""

from __future__ import annotations

import math

from techniques import list_techniques


MOVE_TYPES = {"hand_move", "footwork", "review"}
LIMBS = {"left_hand", "right_hand", "left_foot", "right_foot"}


def suggest_moves(events: list[dict], duration_ms: int) -> list[dict]:
    """Partition a clip at new hand contacts; use feet when no hand changes occur."""
    if duration_ms <= 0:
        return []
    ordered = sorted(events, key=lambda e: (e["start_ms"], e["limb"]))
    latest_hold: dict[str, str] = {}
    anchors = []
    for event in ordered:
        limb = event["limb"]
        changed = latest_hold.get(limb) != event["hold_id"]
        latest_hold[limb] = event["hold_id"]
        # Contacts at the opening frame are the starting stance, not a move.
        if changed and event["start_ms"] >= 350 and limb.endswith("hand"):
            anchors.append(event)
    if not anchors:
        latest_hold.clear()
        for event in ordered:
            limb = event["limb"]
            changed = latest_hold.get(limb) != event["hold_id"]
            latest_hold[limb] = event["hold_id"]
            if changed and event["start_ms"] >= 350 and limb.endswith("foot"):
                anchors.append(event)

    # Two near-simultaneous catches count as one provisional move.
    groups: list[list[dict]] = []
    for event in anchors:
        if groups and event["start_ms"] - groups[-1][0]["start_ms"] <= 300:
            groups[-1].append(event)
        else:
            groups.append([event])

    moves = []
    start = 0
    for group in groups:
        lead = group[0]
        boundary = min(duration_ms, max(start + 100, lead["start_ms"] + 150))
        if boundary >= duration_ms:
            break
        moves.append({
            "start_ms": start,
            "end_ms": boundary,
            "type": "hand_move" if lead["limb"].endswith("hand") else "footwork",
            "limb": lead["limb"],
            "target_hold_id": lead["hold_id"],
            "tags": [],
            "note": "",
            "source": "model_suggested",
        })
        start = boundary
    if moves:
        moves[-1]["end_ms"] = duration_ms
    else:
        moves = [{"start_ms": 0, "end_ms": duration_ms, "type": "review", "limb": None,
                  "target_hold_id": None, "tags": [], "note": "", "source": "model_suggested"}]
    return enrich_moves(moves, ordered)


def enrich_moves(moves: list[dict], events: list[dict]) -> list[dict]:
    result = []
    for i, move in enumerate(moves, 1):
        row = dict(move)
        row["id"] = f"M{i:02}"
        row["contact_events"] = [event for event in events if event["start_ms"] < row["end_ms"] and event["end_ms"] > row["start_ms"]]
        result.append(row)
    return result


def validate_moves(raw: object, duration_ms: int, hold_ids: set[str], events: list[dict]) -> list[dict]:
    if not isinstance(raw, list) or not (1 <= len(raw) <= 100):
        raise ValueError("move 数量必须在 1 到 100 之间")
    result = []
    previous_end = 0
    valid_tags = {item["id"] for item in list_techniques()}
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("move 格式无效")
        try:
            start_f, end_f = float(item["start_ms"]), float(item["end_ms"])
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError("move 时间无效") from exc
        if not (math.isfinite(start_f) and math.isfinite(end_f)):
            raise ValueError("move 时间必须是有限数字")
        start, end = round(start_f), round(end_f)
        if start != previous_end or end - start < 100 or end > duration_ms:
            raise ValueError("move 必须连续覆盖视频，且每段至少 0.1 秒")
        if item.get("type") not in MOVE_TYPES:
            raise ValueError("move 类型无效")
        limb, hold_id = item.get("limb"), item.get("target_hold_id")
        if limb is not None and limb not in LIMBS:
            raise ValueError("move 肢体无效")
        if hold_id is not None and hold_id not in hold_ids:
            raise ValueError("move 目标岩点无效")
        tags = item.get("tags", [])
        if not isinstance(tags, list) or len(tags) > 8 or any(tag not in valid_tags for tag in tags) or len(tags) != len(set(tags)):
            raise ValueError("动作标签无效")
        note = item.get("note", "")
        if not isinstance(note, str) or len(note) > 80 or any(ord(char) < 32 for char in note):
            raise ValueError("解说文字最多 80 字，不能包含控制字符")
        result.append({"start_ms": start, "end_ms": end, "type": item["type"],
                       "limb": limb, "target_hold_id": hold_id, "tags": tags, "note": note.strip(), "source": "human_corrected"})
        previous_end = end
    if previous_end != duration_ms:
        raise ValueError("move 必须覆盖至视频结束")
    return enrich_moves(result, events)
