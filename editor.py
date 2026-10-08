"""Trim and join selected intervals from an already annotated video."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path


def clean_segments(raw: object, duration_ms: int) -> list[dict]:
    if not isinstance(raw, list) or not 1 <= len(raw) <= 40:
        raise ValueError("请保留 1–40 个剪辑片段")
    result = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("剪辑片段格式无效")
        try:
            start_f, end_f = float(item["start_ms"]), float(item["end_ms"])
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError("剪辑时间无效") from exc
        if not (math.isfinite(start_f) and math.isfinite(end_f)):
            raise ValueError("剪辑时间必须是有限数字")
        start_ms, end_ms = round(start_f), round(end_f)
        if not (0 <= start_ms < end_ms <= duration_ms and end_ms - start_ms >= 200):
            raise ValueError("每段至少 0.2 秒，且不能超出分析视频")
        result.append({"start_ms": start_ms, "end_ms": end_ms})
    return result


def _has_audio(path: Path) -> bool:
    output = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return bool(output.stdout.strip())


def export_edit(source: Path, destination: Path, segments: list[dict]) -> None:
    if not source.is_file():
        raise FileNotFoundError("请先生成带标注的视频")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name("edited.temp.mp4")
    audio = _has_audio(source)
    filters = []
    for i, segment in enumerate(segments):
        start, end = segment["start_ms"] / 1000, segment["end_ms"] / 1000
        filters.append(f"[0:v]trim=start={start:.3f}:end={end:.3f},setpts=PTS-STARTPTS[v{i}]")
        if audio:
            filters.append(f"[0:a]atrim=start={start:.3f}:end={end:.3f},asetpts=PTS-STARTPTS[a{i}]")
    inputs = "".join(f"[v{i}][a{i}]" if audio else f"[v{i}]" for i in range(len(segments)))
    filters.append(f"{inputs}concat=n={len(segments)}:v=1:a={1 if audio else 0}[v]" + ("[a]" if audio else ""))
    command = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(source), "-filter_complex", ";".join(filters),
               "-map", "[v]"]
    if audio:
        command += ["-map", "[a]", "-c:a", "aac", "-b:a", "160k"]
    command += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
    try:
        subprocess.run(command, check=True)
        temporary.replace(destination)
    except (subprocess.CalledProcessError, OSError) as exc:
        temporary.unlink(missing_ok=True)
        raise RuntimeError("视频剪辑导出失败") from exc
