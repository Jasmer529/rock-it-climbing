"""Wall model: a climber-free wall image, candidate hold blobs and the wall projection.

The wall image is the per-pixel median of frames sampled across the video, so a
moving climber disappears. Hold *blobs* come from colour saturation on that
image; they are only candidates. Which blobs count as holds is decided later
by where the limbs actually stop (see `holds.py`).
"""
from __future__ import annotations

import cv2
import numpy as np


def wall_image(video_path, samples: int = 41) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    frames = []
    for index in np.linspace(0, count - 1, num=min(samples, count)).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"no readable frames in {video_path}")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def hold_blobs(wall: np.ndarray, min_area: int = 60) -> list[dict]:
    """Saturated, compact regions of the wall image (holds and volumes)."""
    hsv = cv2.cvtColor(wall, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(wall, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Distance from the wall's dominant colour catches dark and white holds that
    # saturation alone misses; saturation catches the coloured ones.
    base = np.median(lab.reshape(-1, 3), axis=0)
    colour_dist = np.linalg.norm(lab - base, axis=2)
    score = np.maximum(hsv[..., 1].astype(np.float32) / 255 * 100, colour_dist)
    mask = (cv2.GaussianBlur(score, (0, 0), 1.5) > 38).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    max_area = wall.shape[0] * wall.shape[1] * 0.02
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if not (min_area <= area <= max_area) or max(w, h) > 6 * min(w, h) + 10:
            continue
        out.append({"x": x, "y": y, "w": w, "h": h, "cx": float(cents[i][0]), "cy": float(cents[i][1])})
    return out


class Projection:
    """Image pixels <-> wall centimetres. Falls back to pixels scaled by body size."""

    def __init__(self, image_to_wall=None, px_per_cm: float | None = None):
        self.h = None if image_to_wall is None else np.asarray(image_to_wall, np.float64)
        self.px_per_cm = px_per_cm

    @property
    def metric(self) -> bool:
        return self.h is not None or self.px_per_cm is not None

    def to_cm(self, points) -> np.ndarray:
        pts = np.asarray(points, np.float64).reshape(-1, 2)
        if self.h is not None:
            return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), self.h).reshape(-1, 2)
        scale = self.px_per_cm or 1.0
        # image y grows downward; wall height grows upward
        return np.column_stack([pts[:, 0] / scale, -pts[:, 1] / scale])
