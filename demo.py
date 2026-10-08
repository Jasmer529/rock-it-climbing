"""Make an animated climbing trajectory and a route-map image from a video."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Callable

import cv2
# MediaPipe imports Matplotlib. Keep its font cache inside the writable project.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".cache" / "matplotlib"))
import mediapipe as mp
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "pose_landmarker_full.task"
SAMPLE = ROOT / "data" / "samples" / "climbing-example.mp4"

# OpenCV uses BGR. The center path is bright orange; limbs have fixed colors.
TRACKS = {
    "body": ((0, 190, 255), (11, 12, 23, 24)),
    "left_hand": ((240, 160, 30), (15, 19)),
    "right_hand": ((60, 80, 255), (16, 20)),
    "left_foot": ((90, 220, 90), (27, 31)),
    "right_foot": ((200, 90, 200), (28, 32)),
}
SKELETON = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
    (24, 26), (26, 28), (27, 31), (28, 32),
]


def _point(landmarks, indices, width, height, visibility=0.42):
    good = [landmarks[i] for i in indices if landmarks[i].visibility >= visibility]
    if not good:
        return None
    x = sum(item.x for item in good) / len(good)
    y = sum(item.y for item in good) / len(good)
    if not (-0.03 <= x <= 1.03 and -0.03 <= y <= 1.03):
        return None
    return (int(np.clip(x * width, 0, width - 1)), int(np.clip(y * height, 0, height - 1)))


def _draw_legend(image, width):
    scale = max(0.55, min(1.0, width / 800))
    x, y = 16, 28
    names = {"body": "BODY", "left_hand": "L HAND", "right_hand": "R HAND", "left_foot": "L FOOT", "right_foot": "R FOOT"}
    for name, (color, _) in TRACKS.items():
        cv2.circle(image, (x + 6, y - 5), 6, color, -1, cv2.LINE_AA)
        cv2.putText(image, names[name], (x + 19, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
        y += int(27 * scale)


def _draw_trails(image, paths, width, height, full=False):
    for name, (color, _) in TRACKS.items():
        points = paths[name]
        if len(points) < 2:
            continue
        thickness = 5 if name == "body" else 3
        # Draw a dark outline, then color. This keeps lines visible over bright holds.
        for a, b in zip(points, points[1:]):
            if a is None or b is None:
                continue
            if math.dist(a, b) > 0.14 * math.hypot(width, height):
                continue
            cv2.line(image, a, b, (10, 10, 10), thickness + 3, cv2.LINE_AA)
            cv2.line(image, a, b, color, thickness, cv2.LINE_AA)
        if not full and points[-1] is not None:
            cv2.circle(image, points[-1], 8, color, -1, cv2.LINE_AA)
            cv2.circle(image, points[-1], 10, (255, 255, 255), 2, cv2.LINE_AA)


def _encode_h264(input_path: Path, output_path: Path, audio_source: Path | None = None, audio_start_seconds: float = 0):
    command = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(input_path)]
    if audio_source is not None:
        if audio_start_seconds > 0:
            command += ["-ss", f"{audio_start_seconds:.3f}"]
        command += ["-i", str(audio_source), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "160k", "-shortest"]
    else:
        command += ["-an"]
    command += [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output_path),
    ]
    subprocess.run(command, check=True)


def analyze(
    video_path: str | Path,
    output_dir: str | Path,
    model_path: str | Path = DEFAULT_MODEL,
    target_fps: float = 12.0,
    max_seconds: float | None = None,
    start_seconds: float = 0.0,
    roi_right: float = 1.0,
    progress: Callable[[float], None] | None = None,
):
    video_path, output_dir, model_path = Path(video_path), Path(output_dir), Path(model_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Pose model not found: {model_path}")
    if target_fps <= 0:
        raise ValueError("target_fps must be positive")
    if not math.isfinite(start_seconds) or start_seconds < 0:
        raise ValueError("start_seconds must be non-negative")
    if not 0.4 <= roi_right <= 1.0:
        raise ValueError("roi_right must be between 0.4 and 1.0")
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid video dimensions or frame rate")

    stride = max(1, round(fps / target_fps))
    output_fps = fps / stride
    start_frame = round(start_seconds * fps)
    if start_frame >= frame_count:
        cap.release()
        raise ValueError("开始时间已超过视频时长")
    limit_frames = min(frame_count, start_frame + int(max_seconds * fps)) if max_seconds else frame_count
    # Keep modest CPU cost and output dimensions for phone video.
    resize = min(1.0, 960 / max(width, height))
    out_w = max(2, int(width * resize) // 2 * 2)
    out_h = max(2, int(height * resize) // 2 * 2)
    overlay_temp = output_dir / "trajectory.temp.mp4"
    video_out = output_dir / "trajectory.mp4"
    route_out = output_dir / "route_map.png"
    first_out = output_dir / "first_frame.png"
    json_out = output_dir / "landmarks.json"
    writer = cv2.VideoWriter(str(overlay_temp), cv2.VideoWriter_fourcc(*"mp4v"), output_fps, (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Cannot create output video")

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
    )
    paths = {name: [] for name in TRACKS}
    smoothed = {}
    timeline = []
    first_frame = None
    read_index = start_frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    last_timestamp = -1
    detected = 0
    try:
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
            while read_index < limit_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                index = read_index
                read_index += 1
                if (index - start_frame) % stride:
                    continue
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                if first_frame is None:
                    first_frame = frame.copy()
                timestamp_ms = max(last_timestamp + 1, round((index - start_frame) * 1000 / fps))
                last_timestamp = timestamp_ms
                inference_frame = frame.copy()
                if roi_right < 1.0:
                    inference_frame[:, int(out_w * roi_right):] = 0
                rgb = cv2.cvtColor(inference_frame, cv2.COLOR_BGR2RGB)
                result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
                landmarks = result.pose_landmarks[0] if result.pose_landmarks else None
                if landmarks:
                    detected += 1
                row = {"time_ms": timestamp_ms, "tracks": {}, "pose": []}
                if landmarks:
                    row["pose"] = [[round(p.x, 5), round(p.y, 5), round(p.visibility, 4)] for p in landmarks]
                for name, (_, indices) in TRACKS.items():
                    point = _point(landmarks, indices, out_w, out_h) if landmarks else None
                    if point is not None:
                        previous = smoothed.get(name)
                        if previous is not None:
                            point = (int(0.55 * point[0] + 0.45 * previous[0]), int(0.55 * point[1] + 0.45 * previous[1]))
                        smoothed[name] = point
                    else:
                        smoothed.pop(name, None)
                    paths[name].append(point)
                    row["tracks"][name] = list(point) if point else None
                timeline.append(row)

                visual = frame.copy()
                dim = cv2.addWeighted(visual, 0.72, np.zeros_like(visual), 0.28, 0)
                _draw_trails(dim, paths, out_w, out_h)
                if landmarks:
                    for a, b in SKELETON:
                        pa = _point(landmarks, (a,), out_w, out_h)
                        pb = _point(landmarks, (b,), out_w, out_h)
                        if pa and pb:
                            cv2.line(dim, pa, pb, (245, 245, 245), 2, cv2.LINE_AA)
                _draw_legend(dim, out_w)
                cv2.putText(dim, f"{timestamp_ms / 1000:.1f}s", (16, out_h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                writer.write(dim)
                if progress:
                    progress(min(1.0, (read_index - start_frame) / max(1, limit_frames - start_frame)))
    finally:
        cap.release()
        writer.release()

    if not timeline:
        raise RuntimeError("No frames could be processed")
    cv2.imwrite(str(first_out), first_frame)
    route = cv2.addWeighted(first_frame, 0.58, np.zeros_like(first_frame), 0.42, 0)
    _draw_trails(route, paths, out_w, out_h, full=True)
    _draw_legend(route, out_w)
    cv2.imwrite(str(route_out), route)
    payload = {
        "source": str(video_path), "source_fps": fps, "processed_fps": output_fps,
        "source_start_frame": start_frame, "source_start_ms": round(start_frame * 1000 / fps),
        "width": out_w, "height": out_h, "frames": len(timeline),
        "frames_with_pose": detected, "timeline": timeline,
    }
    json_out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    try:
        _encode_h264(overlay_temp, video_out)
        overlay_temp.unlink(missing_ok=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("ffmpeg failed; install FFmpeg and ensure it is on PATH") from exc
    return {"video": video_out, "route_map": route_out, "first_frame": first_out, "landmarks": json_out, "frames": len(timeline), "frames_with_pose": detected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", default=str(SAMPLE), help="Input MP4 (defaults to the downloaded sample)")
    parser.add_argument("--output", default="outputs/demo", help="Output directory")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="MediaPipe .task model")
    parser.add_argument("--fps", type=float, default=12, help="Frames per second to analyze")
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional video duration limit")
    parser.add_argument("--start-seconds", type=float, default=0, help="Start analysis this many seconds into the source video")
    parser.add_argument("--roi-right", type=float, default=1.0, help="Ignore people to the right of this fraction of the frame")
    args = parser.parse_args()
    result = analyze(args.video, args.output, args.model, args.fps, args.max_seconds, args.start_seconds, args.roi_right)
    print(json.dumps({k: str(v) for k, v in result.items()}, indent=2))


if __name__ == "__main__":
    main()
