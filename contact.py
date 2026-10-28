"""Contact candidates and annotated rendering from cached pose landmarks."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from demo import SKELETON, TRACKS, _draw_trails, _encode_h264
from techniques import list_techniques
from video_overlay import draw_move_overlay


LIMBS = {
    "left_hand": (19, 15),
    "right_hand": (20, 16),
    "left_foot": (31, 27),
    "right_foot": (32, 28),
}


def clean_holds(raw, width: int, height: int):
    if not isinstance(raw, list) or len(raw) > 100:
        raise ValueError("岩点数量必须在 0 到 100 之间")
    holds = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError("岩点格式错误")
        x, y, radius = float(item["x"]), float(item["y"]), float(item.get("radius", 24))
        if not all(math.isfinite(v) for v in (x, y, radius)):
            raise ValueError("岩点坐标必须是有限数字")
        max_radius = min(width, height) / (2 if item.get("polygon") else 3)
        if not (0 <= x < width and 0 <= y < height and 5 <= radius <= max_radius):
            raise ValueError("岩点坐标或半径超出画面")
        polygon = item.get("polygon")
        cleaned_polygon = None
        if polygon is not None:
            if not isinstance(polygon, list) or not (3 <= len(polygon) <= 128):
                raise ValueError("岩点轮廓格式错误")
            cleaned_polygon = []
            for point in polygon:
                if not isinstance(point, list) or len(point) != 2:
                    raise ValueError("岩点轮廓坐标格式错误")
                px, py = float(point[0]), float(point[1])
                if not (math.isfinite(px) and math.isfinite(py) and 0 <= px < width and 0 <= py < height):
                    raise ValueError("岩点轮廓超出画面")
                cleaned_polygon.append([round(px), round(py)])
            if abs(cv2.contourArea(np.asarray(cleaned_polygon, dtype=np.int32))) < 8:
                raise ValueError("岩点轮廓面积过小")
        hold = {"id": f"H{i + 1:02}", "x": round(x), "y": round(y), "radius": round(radius)}
        if cleaned_polygon:
            hold["polygon"] = cleaned_polygon
        holds.append(hold)
    return holds


def _limb_point(pose, indices, width, height, min_visibility=0.45):
    for index in indices:
        if len(pose) > index and pose[index][2] >= min_visibility:
            x, y = pose[index][:2]
            if 0 <= x <= 1 and 0 <= y <= 1:
                return (int(x * width), int(y * height))
    return None


def _point_matches_hold(point, hold, margin):
    if hold.get("polygon"):
        contour = np.asarray(hold["polygon"], dtype=np.float32)
        distance = cv2.pointPolygonTest(contour, point, True)
        return distance >= -margin, max(0.0, -distance) / max(1, hold["radius"])
    distance = math.dist(point, (hold["x"], hold["y"]))
    return distance <= hold["radius"] + margin, distance / max(1, hold["radius"])


def nearest_holds(payload, holds, margin_ratio=0.018, min_visibility=0.45):
    """Per limb, the best-matching hold id (or None) for every sampled frame."""
    width, height = payload["width"], payload["height"]
    margin = max(9, min(width, height) * margin_ratio)
    result = {}
    for limb, indices in LIMBS.items():
        nearest = []
        for row in payload["timeline"]:
            point = _limb_point(row["pose"], indices, width, height, min_visibility)
            candidates = []
            if point:
                for hold in holds:
                    matches, score = _point_matches_hold(point, hold, margin)
                    if matches:
                        candidates.append((score, hold["id"]))
            nearest.append(min(candidates)[1] if candidates else None)
        result[limb] = nearest
    return result


def contacts_from_nearest(payload, nearest_by_limb, dwell_frames=2, max_gap_frames=1):
    timeline = payload["timeline"]
    contacts = []
    active_by_frame = [dict() for _ in timeline]
    for limb, nearest in nearest_by_limb.items():
        nearest = list(nearest)
        # Bridge occlusion gaps only when both neighbors use the same hold.
        i = 1
        while i < len(nearest):
            if nearest[i] is None and nearest[i - 1] is not None:
                j = i
                while j < len(nearest) and nearest[j] is None:
                    j += 1
                if j < len(nearest) and j - i <= max_gap_frames and nearest[j] == nearest[i - 1]:
                    nearest[i:j] = [nearest[i - 1]] * (j - i)
                i = j
            else:
                i += 1
        start = 0
        while start < len(nearest):
            hold_id = nearest[start]
            end = start + 1
            while end < len(nearest) and nearest[end] == hold_id:
                end += 1
            if hold_id and end - start >= dwell_frames:
                event = {
                    "limb": limb, "hold_id": hold_id,
                    "start_ms": timeline[start]["time_ms"],
                    "end_ms": timeline[end - 1]["time_ms"] + round(1000 / payload["processed_fps"]),
                    "method": "proximity_and_dwell_candidate",
                }
                contacts.append(event)
                for frame_index in range(start, end):
                    active_by_frame[frame_index][limb] = hold_id
            start = end
    contacts.sort(key=lambda item: (item["start_ms"], item["limb"]))
    return contacts, active_by_frame


def detect_contacts(payload, holds, dwell_frames=2, margin_ratio=0.018, min_visibility=0.45, max_gap_frames=1):
    """Nearest hold + short persistence; output is a visual contact candidate."""
    nearest = nearest_holds(payload, holds, margin_ratio, min_visibility)
    return contacts_from_nearest(payload, nearest, dwell_frames, max_gap_frames)


def filter_contacted_holds(payload, candidates, min_contact_ms=300):
    """Keep wall candidates that a limb stayed on; ids are dropped for renumbering."""
    numbered = clean_holds(candidates, payload["width"], payload["height"])
    events, _ = detect_contacts(payload, numbered)
    contact_ms = {}
    for event in events:
        contact_ms[event["hold_id"]] = contact_ms.get(event["hold_id"], 0) + event["end_ms"] - event["start_ms"]
    holds = [hold for hold in numbered if contact_ms.get(hold["id"], 0) >= min_contact_ms]
    for hold in holds:
        hold.pop("id")
    return holds


def _draw_holds(frame, holds, active, used_ids=None):
    for hold in holds:
        center = (hold["x"], hold["y"])
        radius = hold["radius"]
        contour = np.asarray(hold["polygon"], dtype=np.int32).reshape((-1, 1, 2)) if hold.get("polygon") else None
        if contour is not None:
            cv2.polylines(frame, [contour], True, (215, 215, 215), 2, cv2.LINE_AA)
        else:
            cv2.circle(frame, center, radius, (215, 215, 215), 2, cv2.LINE_AA)
        if used_ids and hold["id"] in used_ids:
            if contour is not None:
                cv2.polylines(frame, [contour], True, (0, 190, 255), 3, cv2.LINE_AA)
            else:
                cv2.circle(frame, center, radius + 2, (0, 190, 255), 3, cv2.LINE_AA)
        for limb, hold_id in active.items():
            if hold_id == hold["id"]:
                color = TRACKS[limb][0]
                if contour is not None:
                    cv2.polylines(frame, [contour], True, color, 5, cv2.LINE_AA)
                else:
                    cv2.circle(frame, center, radius + 4, color, 5, cv2.LINE_AA)
                break
        label_y = max(18, min(point[1] for point in hold.get("polygon", [[hold["x"], hold["y"] - radius]])) - 8)
        cv2.putText(frame, hold["id"], (hold["x"] - 12, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 3, cv2.LINE_AA)
        cv2.putText(frame, hold["id"], (hold["x"] - 12, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)


def _draw_skeleton(frame, pose, width, height):
    def valid_point(index):
        if len(pose) <= index or pose[index][2] < 0.42:
            return None
        x, y = pose[index][:2]
        return (round(x * width), round(y * height)) if 0 <= x <= 1 and 0 <= y <= 1 else None

    for a, b in SKELETON:
        pa, pb = valid_point(a), valid_point(b)
        if pa and pb:
            cv2.line(frame, pa, pb, (15, 15, 15), 4, cv2.LINE_AA)
            cv2.line(frame, pa, pb, (245, 245, 245), 2, cv2.LINE_AA)
    for index in (15, 16, 23, 24, 27, 28, 31, 32):
        p = valid_point(index)
        if p:
            cv2.circle(frame, p, 4, (245, 245, 245), -1, cv2.LINE_AA)


def render_annotated(source_video: Path, payload: dict, holds: list, visible_tracks: list, output_dir: Path, override_events=None, moves=None):
    width, height = payload["width"], payload["height"]
    if override_events is None:
        contacts, active_frames = detect_contacts(payload, holds)
    else:
        contacts = override_events
        active_frames = [dict() for _ in payload["timeline"]]
        for event in contacts:
            for i, row in enumerate(payload["timeline"]):
                if event["start_ms"] <= row["time_ms"] < event["end_ms"]:
                    active_frames[i][event["limb"]] = event["hold_id"]
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_video = output_dir / "annotated.temp.mp4"
    final_video = output_dir / "annotated.mp4"
    map_path = output_dir / "contact_map.png"
    contacts_path = output_dir / "contacts.json"
    holds_path = output_dir / "holds.json"
    cap = cv2.VideoCapture(str(source_video))
    if not cap.isOpened():
        raise RuntimeError("无法重新打开原视频")
    writer = cv2.VideoWriter(str(temp_video), cv2.VideoWriter_fourcc(*"mp4v"), payload["processed_fps"], (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("无法创建描边视频")
    first_frame = None
    paths = {name: [] for name in TRACKS}
    used_ids = {item["hold_id"] for item in contacts}
    source_fps = payload["source_fps"]
    stride = max(1, round(source_fps / payload["processed_fps"]))
    read_index = int(payload.get("source_start_frame", 0))
    cap.set(cv2.CAP_PROP_POS_FRAMES, read_index)
    move_index = 0
    tag_names = {item["id"]: item["name"] for item in list_techniques()}
    try:
        for frame_index, row in enumerate(payload["timeline"]):
            target_index = int(payload.get("source_start_frame", 0)) + frame_index * stride
            while read_index <= target_index:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("原视频比关键点数据短")
                read_index += 1
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            if first_frame is None:
                first_frame = frame.copy()
            for name in TRACKS:
                p = row["tracks"].get(name)
                paths[name].append(tuple(p) if p else None)
            visual = cv2.addWeighted(frame, 0.78, np.zeros_like(frame), 0.22, 0)
            selected_paths = {name: paths[name] if name in visible_tracks else [] for name in TRACKS}
            _draw_trails(visual, selected_paths, width, height)
            _draw_skeleton(visual, row["pose"], width, height)
            _draw_holds(visual, holds, active_frames[frame_index])
            cv2.putText(visual, f"{row['time_ms'] / 1000:.1f}s", (14, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            if moves:
                while move_index < len(moves) - 1 and row["time_ms"] >= moves[move_index]["end_ms"]:
                    move_index += 1
                visual = draw_move_overlay(visual, moves[move_index], move_index, len(moves), row["time_ms"], tag_names)
            writer.write(visual)
    finally:
        cap.release()
        writer.release()
    if first_frame is None:
        raise RuntimeError("没有可渲染的视频帧")
    route = cv2.addWeighted(first_frame, 0.64, np.zeros_like(first_frame), 0.36, 0)
    selected_paths = {name: paths[name] if name in visible_tracks else [] for name in TRACKS}
    _draw_trails(route, selected_paths, width, height, full=True)
    _draw_holds(route, holds, {}, used_ids)
    cv2.imwrite(str(map_path), route)
    contacts_path.write_text(json.dumps(contacts, ensure_ascii=False, indent=2), encoding="utf-8")
    holds_path.write_text(json.dumps(holds, ensure_ascii=False, indent=2), encoding="utf-8")
    _encode_h264(temp_video, final_video, audio_source=source_video, audio_start_seconds=payload.get("source_start_ms", 0) / 1000)
    temp_video.unlink(missing_ok=True)
    return {"video": final_video, "map": map_path, "contacts": contacts_path, "holds": holds_path, "events": contacts}
