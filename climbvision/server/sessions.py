"""Session pipeline: one uploaded video -> everything the app shows.

storage/sessions/<id>/
  video.mp4      uploaded source
  pose.npz       landmarks in source pixels
  wall.jpg       climber-free wall image
  session.json   status, holds, contacts, moves, metrics, heatmap (what the app reads)
"""
from __future__ import annotations

import json
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path

import cv2
import numpy as np

from . import analysis, hold_model, pose, wall

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ROOT / "storage" / "sessions"
TORSO_CM = 50.0  # shoulder-mid to hip-mid of an adult; only used when the wall has no calibration
_lock = threading.Lock()


def _path(sid: str) -> Path:
    return SESSIONS / sid


def read(sid: str) -> dict:
    return json.loads((_path(sid) / "session.json").read_text(encoding="utf-8"))


def write(sid: str, data: dict) -> None:
    tmp = _path(sid) / "session.json.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(_path(sid) / "session.json")


def update(sid: str, **fields) -> dict:
    with _lock:
        data = read(sid)
        data.update(fields)
        write(sid, data)
        return data


def list_sessions() -> list[dict]:
    out = []
    for folder in SESSIONS.glob("*/session.json"):
        try:
            d = json.loads(folder.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if d.get("source") == "way_up":
            continue
        out.append({k: d.get(k) for k in ("id", "title", "created", "status", "progress", "source", "summary", "duration_s")})
    return sorted(out, key=lambda d: d.get("created") or 0, reverse=True)


def create(title: str, source: str, video_src: Path, copy: bool = True, extra: dict | None = None) -> str:
    sid = uuid.uuid4().hex[:10]
    folder = _path(sid)
    folder.mkdir(parents=True)
    if copy:
        shutil.copyfile(video_src, folder / "video.mp4")
    data = {"id": sid, "title": title, "created": time.time(), "status": "queued", "progress": 0.0,
            "stage": "排队中", "source": source, "video": str(video_src if not copy else folder / "video.mp4"),
            **(extra or {})}
    write(sid, data)
    threading.Thread(target=_run, args=(sid,), daemon=True).start()
    return sid


def delete(sid: str) -> None:
    shutil.rmtree(_path(sid), ignore_errors=True)


def video_path(sid: str) -> Path:
    return Path(read(sid)["video"])


# ------------------------------------------------------------------ processing

def detect_wall_holds(image: np.ndarray) -> tuple[list[dict], list[dict] | None, list[dict], str]:
    """Use model masks for confident identity and as tap-to-add suggestions."""
    blobs = wall.hold_blobs(image)
    if hold_model.available():
        try:
            predicted = hold_model.predict_holds(image, confidence=.15)
            if predicted:
                certain = [b for b in predicted if b["confidence"] >= .8]
                suggestions = [{"x": round(b["x"], 1), "y": round(b["y"], 1),
                                "w": round(b["w"], 1), "h": round(b["h"], 1),
                                "cx": round(b["cx"], 1), "cy": round(b["cy"], 1),
                                "confidence": round(b["confidence"], 3)}
                               for b in predicted if b["confidence"] >= .2]
                return blobs, certain, suggestions, "colour_plus_instance_model"
        except Exception as exc:
            import warnings
            warnings.warn(f"hold model unavailable, using colour candidates: {exc}", stacklevel=2)
    return blobs, None, [], "colour_candidates"


def _run(sid: str) -> None:
    folder = _path(sid)
    try:
        data = update(sid, status="running", stage="识别人体姿态", progress=0.02)
        video = Path(data["video"])
        pose_file = folder / "pose.npz"
        cached = data.get("pose_cache")
        if cached and Path(cached).exists():
            shutil.copyfile(cached, pose_file)
        elif not pose_file.exists():
            pose.extract(video, pose_file, progress=lambda f: update(sid, progress=0.02 + 0.78 * f))
        update(sid, stage="重建岩壁、发现岩点", progress=0.82)
        image = wall.wall_image(video)
        cv2.imwrite(str(folder / "wall.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 88])
        blobs, instances, suggestions, hold_detector = detect_wall_holds(image)
        update(sid, stage="分析接触与动作", progress=0.9)
        result = build(sid, pose.load(pose_file), blobs, read(sid), image=image,
                       instances=instances)
        result["hold_detector"] = hold_detector
        result["hold_suggestions"] = suggestions
        update(sid, status="done", stage="完成", progress=1.0, **result)
    except Exception as exc:  # surfaced to the app, which offers "retry"
        update(sid, status="error", stage="失败", error=f"{exc}", trace=traceback.format_exc()[-2000:])


def build(sid: str, p: dict, blobs: list[dict], meta: dict, params: analysis.Params | None = None,
          holds: list[dict] | None = None, image: np.ndarray | None = None,
          instances: list[dict] | None = None) -> dict:
    params = params or analysis.Params(**meta.get("params", {}))
    res = analysis.analyse(p["pose"], p["time_ms"], params, boxes=holds, blobs=blobs,
                           wall_image=image, instances=instances)
    body = wall.Projection(px_per_cm=res.scale / TORSO_CM)
    proj = wall.Projection(meta["homography"]) if meta.get("homography") else body
    torso_cm = proj.to_cm(res.torso)
    metrics = analysis.metrics(res.contacts, torso_cm, res.time_ms)
    # heat map is drawn over the video, so it lives in image pixels (body-scaled cells)
    heat = analysis.efficiency_grid(body.to_cm(res.torso), res.time_ms, res.contacts, cell_cm=20)
    heat["px_per_cm"] = body.px_per_cm
    hold_list = [{k: (round(v, 1) if isinstance(v, float) else v)
                  for k, v in h.items() if k != "polygon"} for h in res.holds]
    used = {c["hold"] for c in res.contacts}
    for h in hold_list:
        h["used"] = h["id"] in used
        h["touches"] = sum(1 for c in res.contacts if c["hold"] == h["id"])
    profile = _profile(res, torso_cm)
    duration = float(p["total_frames"] / p["fps"]) if p["fps"] else None
    return {
        "width": p["width"], "height": p["height"], "fps": p["fps"], "duration_s": duration,
        "params": params.as_dict(), "scale_px": res.scale,
        "holds": hold_list, "contacts": res.contacts, "moves": analysis.moves(res.contacts),
        "metrics": metrics, "heatmap": heat, "profile": profile,
        "summary": {"moves": len(analysis.moves(res.contacts)), "holds": len(used),
                    "time_s": metrics.get("climb_time_s"), "straightness": metrics.get("path_straightness")},
    }


def _profile(res, torso_cm, step_ms: int = 500) -> list[dict]:
    """Vertical progress and local efficiency, sampled for the app's timeline chart."""
    t = res.time_ms
    keep = np.arange(0, len(t), max(1, int(step_ms / max(np.median(np.diff(t)), 1))))
    out = []
    start = np.nanmin(torso_cm[:, 1]) if len(torso_cm) else 0
    for i in keep:
        y = torso_cm[i, 1] if np.isfinite(torso_cm[i, 1]) else None
        out.append({"t": float(t[i] / 1000), "height_cm": None if y is None else float(y - start)})
    return out


def reanalyse(sid: str, params: dict | None = None, holds: list[dict] | None = None) -> dict:
    """Re-run the cheap part (no pose inference) after the user edits holds or settings."""
    folder = _path(sid)
    meta = read(sid)
    p = pose.load(folder / "pose.npz")
    image = cv2.imread(str(folder / "wall.jpg"))
    blobs, instances, suggestions, hold_detector = detect_wall_holds(image)
    merged = {**meta.get("params", {}), **(params or {})}
    # Keep user-corrected hold boxes when only recognition settings change.
    effective_holds = holds if holds is not None else (meta.get("holds") if meta.get("holds_edited") else None)
    result = build(sid, p, blobs, {**meta, "params": merged}, analysis.Params(**merged),
                   effective_holds, image, instances)
    result["hold_detector"] = hold_detector
    result["hold_suggestions"] = suggestions
    if holds is not None:
        result["holds_edited"] = True
    return update(sid, **result)


def pose_json(sid: str, step: int = 1) -> dict:
    p = pose.load(_path(sid) / "pose.npz")
    arr = np.round(np.nan_to_num(p["pose"][::step], nan=-1), 1)
    return {"time_ms": p["time_ms"][::step].tolist(), "pose": arr.tolist()}
