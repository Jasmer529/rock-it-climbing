"""Pose extraction: video -> compact per-frame landmark arrays (npz).

Each analysed frame stores the 33 MediaPipe landmarks as (x, y, visibility) in
*source pixel* coordinates, so every later stage (holds, contacts, heatmaps,
benchmark) works in one coordinate system and never needs to know the
inference resolution.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "full": ROOT / "models" / "pose_landmarker_full.task",
    "lite": ROOT / "models" / "pose_landmarker_lite.task",
}
INFER_LONG_SIDE = 960


def extract(video: Path, out: Path, model: str = "full", fps: float = 12.5, progress=None) -> Path:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = max(1, round(src_fps / fps))
    scale = min(1.0, INFER_LONG_SIDE / max(width, height))
    size = (round(width * scale), round(height * scale))

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODELS[model])),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.4,
        min_tracking_confidence=0.4,
    )
    frames, times, poses = [], [], []
    index = 0
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok = cap.grab()
            if not ok:
                break
            if index % stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if scale < 1 else frame
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                t = round(index * 1000 / src_fps)
                result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), t)
                pose = np.full((33, 3), np.nan, dtype=np.float32)
                if result.pose_landmarks:
                    for k, lm in enumerate(result.pose_landmarks[0]):
                        pose[k] = (lm.x * width, lm.y * height, lm.visibility)
                frames.append(index)
                times.append(t)
                poses.append(pose)
                if progress and len(frames) % 25 == 0:
                    progress(index / max(total, 1))
            index += 1
    cap.release()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, frame=np.array(frames, np.int32), time_ms=np.array(times, np.int32),
                        pose=np.stack(poses) if poses else np.zeros((0, 33, 3), np.float32),
                        meta=np.array([width, height, src_fps, total], np.float64))
    return out


def load(path: Path) -> dict:
    data = np.load(path)
    width, height, src_fps, total = data["meta"]
    return {"frame": data["frame"], "time_ms": data["time_ms"], "pose": data["pose"],
            "width": int(width), "height": int(height), "fps": float(src_fps), "total_frames": int(total)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", choices=sorted(MODELS), default="full")
    parser.add_argument("--fps", type=float, default=12.5)
    args = parser.parse_args()
    extract(args.video, args.out, args.model, args.fps)
