"""Local browser app for marking holds and rendering contact candidates."""

from __future__ import annotations

import json
import html
import math
import re
import uuid
from pathlib import Path

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from contact import clean_holds, detect_contacts, filter_contacted_holds, render_annotated
from demo import ROOT, SAMPLE, TRACKS, analyze
from editor import clean_segments, export_edit
from hold_segmentation import build_wall_reference, merge_hold_polygons, segment_hold, suggest_colored_holds
from moves import suggest_moves, validate_moves
from techniques import add_technique, list_techniques


JOBS = ROOT / "outputs" / "web"
WEB = ROOT / "web"
ALLOWED_FILES = {"first_frame.png", "wall_reference.png", "annotated.mp4", "edited.mp4", "edit.json", "contact_map.png", "contacts.json", "holds.json", "landmarks.json", "moves.json"}
MANIFEST = ROOT / "data" / "samples" / "fixed_manifest.json"


def _samples():
    items = []
    if MANIFEST.is_file():
        for item in json.loads(MANIFEST.read_text(encoding="utf-8")):
            if not (ROOT / "data" / "samples" / item["file"]).is_file():
                continue
            author = re.sub(r"<[^>]*>", "", item.get("author_html", item.get("author", "")))
            items.append({
                "file": item["file"], "label": item.get("label", item["file"].replace("_", " ").replace(".mp4", "")),
                "license": item["license"], "author": html.unescape(author),
                "source_page": item["source_page"], "duration_s": item["duration_s"],
                "width": item["width"], "height": item["height"],
            })
    return items


def _job_dir(job_id: str):
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise ValueError("无效任务编号")
    directory = JOBS / job_id
    if not directory.is_dir():
        raise FileNotFoundError("任务不存在")
    return directory


async def home(request):
    return FileResponse(WEB / "index.html", media_type="text/html",
                        headers={"Cache-Control": "no-store"})


async def samples(request):
    return JSONResponse(_samples())


async def sample_video(request):
    name = request.path_params["name"]
    if name not in {item["file"] for item in _samples()}:
        return JSONResponse({"error": "未知样例视频"}, status_code=404)
    return FileResponse(ROOT / "data" / "samples" / name, media_type="video/mp4")


async def techniques(request):
    try:
        if request.method == "POST":
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("动作名称格式无效")
            item = add_technique(body.get("name"), body.get("description", ""))
            return JSONResponse({"technique": item, "techniques": list_techniques()})
        return JSONResponse(list_techniques())
    except (ValueError, json.JSONDecodeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def analyze_video(request):
    try:
        form = await request.form()
        uploaded = form.get("video")
        fps = float(form.get("fps", 12))
        max_seconds = float(form.get("max_seconds", 30))
        start_seconds = float(form.get("start_seconds", 0))
        roi_right = float(form.get("roi_right", 1))
        if not (5 <= fps <= 20 and 1 <= max_seconds <= 120 and math.isfinite(start_seconds) and 0 <= start_seconds <= 3600 and 0.4 <= roi_right <= 1):
            raise ValueError("分析参数超出允许范围")
        directory = JOBS / uuid.uuid4().hex
        directory.mkdir(parents=True)
        if uploaded and getattr(uploaded, "filename", ""):
            suffix = Path(uploaded.filename).suffix.lower()
            if suffix not in {".mp4", ".mov", ".m4v"}:
                raise ValueError("只支持 MP4、MOV、M4V")
            data = await uploaded.read()
            if len(data) > 200 * 1024 * 1024:
                raise ValueError("视频不能超过 200 MB")
            source = directory / f"input{suffix}"
            source.write_bytes(data)
        else:
            selected = str(form.get("sample", SAMPLE.name))
            allowed = {item["file"] for item in _samples()}
            if selected not in allowed:
                raise ValueError("未知样例视频")
            source = ROOT / "data" / "samples" / selected
            if not source.is_file():
                raise FileNotFoundError("公开样例视频不存在")
        result = await run_in_threadpool(analyze, source, directory, target_fps=fps, max_seconds=max_seconds, start_seconds=start_seconds, roi_right=roi_right)
        (directory / "job.json").write_text(json.dumps({"source": str(source)}), encoding="utf-8")
        job_id = directory.name
        payload = json.loads((directory / "landmarks.json").read_text(encoding="utf-8"))
        return JSONResponse({
            "job_id": job_id,
            "image": f"/api/jobs/{job_id}/first_frame.png",
            "width": payload["width"],
            "height": payload["height"],
            "frames": result["frames"], "frames_with_pose": result["frames_with_pose"],
            "duration_ms": payload["timeline"][-1]["time_ms"] + round(1000 / payload["processed_fps"]),
            "source_start_ms": payload["source_start_ms"],
        })
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def segment_hold_at_click(request):
    try:
        directory = _job_dir(request.path_params["job_id"])
        body = await request.json()
        x, y = round(float(body["x"])), round(float(body["y"]))
        radius = round(float(body.get("search_radius", 70)))
        tolerance = round(float(body.get("tolerance", 30)))
        if not all(math.isfinite(value) for value in (x, y, radius, tolerance)):
            raise ValueError("岩点识别参数无效")
        reference = directory / "wall_reference.png"
        image_path = reference if reference.is_file() else directory / "first_frame.png"
        hold = await run_in_threadpool(segment_hold, image_path, x, y, radius, tolerance)
        merge_with = body.get("merge_with")
        if merge_with is not None:
            hold = await run_in_threadpool(merge_hold_polygons, image_path, merge_with, hold)
        return JSONResponse({"hold": hold})
    except (ValueError, FileNotFoundError, KeyError, json.JSONDecodeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def auto_holds(request):
    try:
        directory = _job_dir(request.path_params["job_id"])
        payload = json.loads((directory / "landmarks.json").read_text(encoding="utf-8"))
        source = Path(json.loads((directory / "job.json").read_text(encoding="utf-8"))["source"])
        if not source.is_file():
            raise FileNotFoundError("原视频不存在")
        duration_ms = payload["timeline"][-1]["time_ms"] + round(1000 / payload["processed_fps"])
        reference = directory / "wall_reference.png"
        result = await run_in_threadpool(build_wall_reference, source, reference,
                                         payload["source_start_ms"], duration_ms,
                                         payload["width"], payload["height"])
        candidates = await run_in_threadpool(suggest_colored_holds, result["image"])
        # Only suggest holds with sustained limb proximity. The user can still
        # add misses manually, especially neutral-colored or occluded holds.
        holds = await run_in_threadpool(filter_contacted_holds, payload, candidates)
        return JSONResponse({"image": f"/api/jobs/{directory.name}/wall_reference.png",
                             "holds": holds, "sampled_frames": result["sampled_frames"],
                             "wall_candidates": len(candidates)})
    except (ValueError, FileNotFoundError, KeyError, RuntimeError, json.JSONDecodeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def render_video(request):
    try:
        directory = _job_dir(request.path_params["job_id"])
        body = await request.json()
        payload = json.loads((directory / "landmarks.json").read_text(encoding="utf-8"))
        holds = clean_holds(body.get("holds", []), payload["width"], payload["height"])
        tracks = body.get("tracks", ["body"])
        if not isinstance(tracks, list) or any(name not in TRACKS for name in tracks):
            raise ValueError("轨迹选项无效")
        overrides = body.get("manual_events")
        if overrides is not None:
            if not isinstance(overrides, list) or len(overrides) > 500:
                raise ValueError("接触标注数量无效")
            valid_hold_ids = {hold["id"] for hold in holds}
            duration_ms = payload["timeline"][-1]["time_ms"] + round(1000 / payload["processed_fps"])
            cleaned = []
            for event in overrides:
                if not isinstance(event, dict) or event.get("limb") not in TRACKS or event.get("limb") == "body" or event.get("hold_id") not in valid_hold_ids:
                    raise ValueError("接触标注的肢体或岩点无效")
                start_ms, end_ms = float(event["start_ms"]), float(event["end_ms"])
                if not (math.isfinite(start_ms) and math.isfinite(end_ms) and 0 <= start_ms < end_ms <= duration_ms + 100):
                    raise ValueError("接触标注的时间超出视频范围")
                cleaned.append({"limb": event["limb"], "hold_id": event["hold_id"], "start_ms": round(start_ms), "end_ms": round(end_ms), "method": "human_corrected"})
            overrides = cleaned
        source = Path(json.loads((directory / "job.json").read_text(encoding="utf-8"))["source"])
        duration_ms = payload["timeline"][-1]["time_ms"] + round(1000 / payload["processed_fps"])
        events = overrides if overrides is not None else detect_contacts(payload, holds)[0]
        moves = suggest_moves(events, duration_ms)
        result = await run_in_threadpool(render_annotated, source, payload, holds, tracks, directory, events, moves)
        (directory / "moves.json").write_text(json.dumps(moves, ensure_ascii=False, indent=2), encoding="utf-8")
        (directory / "render_config.json").write_text(json.dumps({"tracks": tracks}, ensure_ascii=False), encoding="utf-8")
        job_id = directory.name
        return JSONResponse({
            "video": f"/api/jobs/{job_id}/annotated.mp4",
            "map": f"/api/jobs/{job_id}/contact_map.png",
            "contacts_file": f"/api/jobs/{job_id}/contacts.json",
            "holds_file": f"/api/jobs/{job_id}/holds.json",
            "moves_file": f"/api/jobs/{job_id}/moves.json",
            "events": result["events"],
            "moves": moves,
        })
    except (ValueError, FileNotFoundError, RuntimeError, KeyError, json.JSONDecodeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def save_moves(request):
    try:
        directory = _job_dir(request.path_params["job_id"])
        payload = json.loads((directory / "landmarks.json").read_text(encoding="utf-8"))
        events = json.loads((directory / "contacts.json").read_text(encoding="utf-8"))
        holds = json.loads((directory / "holds.json").read_text(encoding="utf-8"))
        duration_ms = payload["timeline"][-1]["time_ms"] + round(1000 / payload["processed_fps"])
        body = await request.json()
        moves = validate_moves(body.get("moves"), duration_ms, {hold["id"] for hold in holds}, events)
        config = json.loads((directory / "render_config.json").read_text(encoding="utf-8"))
        source = Path(json.loads((directory / "job.json").read_text(encoding="utf-8"))["source"])
        await run_in_threadpool(render_annotated, source, payload, holds, config["tracks"], directory, events, moves)
        (directory / "moves.json").write_text(json.dumps(moves, ensure_ascii=False, indent=2), encoding="utf-8")
        return JSONResponse({"moves": moves, "moves_file": f"/api/jobs/{directory.name}/moves.json", "video": f"/api/jobs/{directory.name}/annotated.mp4"})
    except (ValueError, FileNotFoundError, RuntimeError, KeyError, json.JSONDecodeError, AttributeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def edit_video(request):
    try:
        directory = _job_dir(request.path_params["job_id"])
        payload = json.loads((directory / "landmarks.json").read_text(encoding="utf-8"))
        duration_ms = payload["timeline"][-1]["time_ms"] + round(1000 / payload["processed_fps"])
        body = await request.json()
        segments = clean_segments(body.get("segments"), duration_ms)
        await run_in_threadpool(export_edit, directory / "annotated.mp4", directory / "edited.mp4", segments)
        (directory / "edit.json").write_text(json.dumps({"segments": segments}, ensure_ascii=False, indent=2), encoding="utf-8")
        return JSONResponse({"video": f"/api/jobs/{directory.name}/edited.mp4", "edit_file": f"/api/jobs/{directory.name}/edit.json",
                             "duration_ms": sum(s["end_ms"] - s["start_ms"] for s in segments)})
    except (ValueError, FileNotFoundError, RuntimeError, KeyError, json.JSONDecodeError, AttributeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def job_file(request):
    try:
        directory = _job_dir(request.path_params["job_id"])
        name = request.path_params["name"]
        if name not in ALLOWED_FILES:
            raise FileNotFoundError("文件不存在")
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError("文件不存在")
        return FileResponse(path)
    except (ValueError, FileNotFoundError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)


app = Starlette(routes=[
    Route("/", home),
    Route("/api/samples", samples),
    Route("/api/samples/video/{name}", sample_video),
    Route("/api/techniques", techniques, methods=["GET", "POST"]),
    Route("/api/analyze", analyze_video, methods=["POST"]),
    Route("/api/segment-hold/{job_id}", segment_hold_at_click, methods=["POST"]),
    Route("/api/auto-holds/{job_id}", auto_holds, methods=["POST"]),
    Route("/api/render/{job_id}", render_video, methods=["POST"]),
    Route("/api/moves/{job_id}", save_moves, methods=["POST"]),
    Route("/api/edit/{job_id}", edit_video, methods=["POST"]),
    Route("/api/jobs/{job_id}/{name}", job_file),
])
