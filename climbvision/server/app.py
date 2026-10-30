"""ClimbVision API + static app.

  .venv\\Scripts\\python.exe -m uvicorn climbvision.server.app:app --port 8770
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from . import sessions

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
REPORTS = ROOT / "storage" / "way_up"
sessions.SESSIONS.mkdir(parents=True, exist_ok=True)
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))  # lets sessions import the eval package for benchmark attempts


def err(message: str, status: int = 400) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


async def list_sessions(request: Request):
    return JSONResponse(sessions.list_sessions())


async def upload(request: Request):
    form = await request.form()
    file = form.get("video")
    if file is None or not getattr(file, "filename", ""):
        return err("缺少视频文件")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".mp4", ".mov", ".m4v"}:
        return err("仅支持 MP4 / MOV / M4V")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        while chunk := await file.read(1 << 20):
            tmp.write(chunk)
    title = (form.get("title") or Path(file.filename).stem)[:60]
    sid = sessions.create(title, "upload", Path(tmp.name))
    Path(tmp.name).unlink(missing_ok=True)
    return JSONResponse({"id": sid})


async def session(request: Request):
    sid = request.path_params["sid"]
    try:
        data = sessions.read(sid)
    except FileNotFoundError:
        return err("没有这个记录", 404)
    if request.method == "DELETE":
        sessions.delete(sid)
        return JSONResponse({"ok": True})
    data.pop("trace", None)
    data.pop("truth_holds", None) if not request.query_params.get("truth") else None
    return JSONResponse(data)


async def reanalyse(request: Request):
    body = await request.json()
    try:
        data = sessions.reanalyse(request.path_params["sid"], body.get("params"), body.get("holds"))
    except FileNotFoundError:
        return err("没有这个记录", 404)
    data.pop("trace", None)
    return JSONResponse(data)


async def rename(request: Request):
    body = await request.json()
    return JSONResponse(sessions.update(request.path_params["sid"], title=str(body.get("title", ""))[:60]))


async def video(request: Request):
    return FileResponse(sessions.video_path(request.path_params["sid"]), media_type="video/mp4")


async def wall_image(request: Request):
    path = sessions.SESSIONS / request.path_params["sid"] / "wall.jpg"
    return FileResponse(path) if path.exists() else Response(status_code=404)


async def pose_data(request: Request):
    step = int(request.query_params.get("step", 1))
    return JSONResponse(sessions.pose_json(request.path_params["sid"], step))


async def benchmark(request: Request):
    out = {}
    for name in ("full", "full_tuned", "lite"):
        path = REPORTS / f"report_{name}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            out[name] = {"meta": data["meta"], **{m: {"summary": data[m]["summary"], "attempts": [
                {k: a[k] for k in ("pid", "route", "split", "n_truth", "n_pred", "f1@0.5", "f1@0.0", "hand@0.5", "foot@0.5",
                                   "sequence_ned", "metrics_pred", "metrics_truth") if k in a}
                for a in data[m]["attempts"]]} for m in ("oracle", "auto")}}
    return JSONResponse(out)


async def way_up_list(request: Request):
    from eval import dataset
    have = {s.get("title") for s in sessions.list_sessions()}
    return JSONResponse([{"pid": p, "route": r, "split": dataset.split(p),
                          "imported": f"The Way Up · {p} {r}" in have} for p, r in dataset.attempts()])


async def way_up_import(request: Request):
    body = await request.json()
    return JSONResponse({"id": sessions.import_way_up(body["pid"], body["route"])})


async def index(request: Request):
    return FileResponse(WEB / "index.html")


app = Starlette(routes=[
    Route("/api/sessions", list_sessions),
    Route("/api/sessions", upload, methods=["POST"]),
    Route("/api/sessions/{sid}", session, methods=["GET", "DELETE"]),
    Route("/api/sessions/{sid}/reanalyse", reanalyse, methods=["POST"]),
    Route("/api/sessions/{sid}/title", rename, methods=["POST"]),
    Route("/api/sessions/{sid}/video", video),
    Route("/api/sessions/{sid}/wall", wall_image),
    Route("/api/sessions/{sid}/pose", pose_data),
    Route("/api/benchmark", benchmark),
    Route("/api/way-up", way_up_list),
    Route("/api/way-up/import", way_up_import, methods=["POST"]),
    Route("/", index),
    Mount("/", StaticFiles(directory=WEB), name="web"),
])
