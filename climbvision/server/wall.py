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


def hold_blobs(wall: np.ndarray, min_area: int = 60, threshold: float = 38,
               local_background: bool = False) -> list[dict]:
    """Saturated, compact regions of the wall image (holds and volumes)."""
    hsv = cv2.cvtColor(wall, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(wall, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Distance from the wall's dominant colour catches dark and white holds that
    # saturation alone misses; saturation catches the coloured ones.
    if local_background:
        height, width = lab.shape[:2]
        small = cv2.resize(lab.astype(np.uint8), (max(1, width // 8), max(1, height // 8)),
                           interpolation=cv2.INTER_AREA)
        kernel = min(31, (min(small.shape[:2]) // 2) * 2 - 1)
        local = cv2.medianBlur(small, max(3, kernel))
        base = cv2.resize(local, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    else:
        base = np.median(lab.reshape(-1, 3), axis=0)
    colour_dist = np.linalg.norm(lab - base, axis=2)
    score = np.maximum(hsv[..., 1].astype(np.float32) / 255 * 100, colour_dist)
    mask = (cv2.GaussianBlur(score, (0, 0), 1.5) > threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    # Large foothold volumes can cover more than 2% of the frame. Dropping
    # them makes two feet on one volume appear to be two separate holds.
    max_area = wall.shape[0] * wall.shape[1] * 0.05
    out = []
    finer = None
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if not (min_area <= area <= max_area) or max(w, h) > 6 * min(w, h) + 10:
            continue
        # A sparse, sprawling component is usually wall/background connected
        # through shadows, rather than one large climbable volume.
        if area > wall.shape[0] * wall.shape[1] * 0.02 and area / (w * h) < 0.35:
            continue
        if area > wall.shape[0] * wall.shape[1] * 0.02:
            # A weak shadow may connect two adjacent volumes at the first threshold.
            # Try a stricter mask only for large components, then join nested
            # pieces of the same volume by their overlapping bounding boxes.
            if finer is None:
                fine_mask = (cv2.GaussianBlur(score, (0, 0), 1.5) > threshold + 7).astype(np.uint8)
                fine_mask = cv2.morphologyEx(fine_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                finer = cv2.connectedComponentsWithStats(fine_mask, connectivity=8)
            _, _, fine_stats, fine_cents = finer
            pieces = []
            for j in range(1, len(fine_stats)):
                fx, fy, fw, fh, fa = (int(v) for v in fine_stats[j])
                if (fa >= max(min_area, area * 0.08) and fx >= x and fy >= y
                        and fx + fw <= x + w and fy + fh <= y + h):
                    pieces.append({"x": fx, "y": fy, "w": fw, "h": fh, "area": fa,
                                   "cx": float(fine_cents[j][0]), "cy": float(fine_cents[j][1])})
            if len(pieces) >= 2:
                groups = []
                for piece in sorted(pieces, key=lambda b: -b["area"]):
                    for group in groups:
                        ix = max(0, min(group["x"] + group["w"], piece["x"] + piece["w"]) - max(group["x"], piece["x"]))
                        iy = max(0, min(group["y"] + group["h"], piece["y"] + piece["h"]) - max(group["y"], piece["y"]))
                        overlap = ix * iy / min(group["w"] * group["h"], piece["w"] * piece["h"])
                        if overlap >= 0.75:
                            right = max(group["x"] + group["w"], piece["x"] + piece["w"])
                            bottom = max(group["y"] + group["h"], piece["y"] + piece["h"])
                            total = group["area"] + piece["area"]
                            group["cx"] = (group["cx"] * group["area"] + piece["cx"] * piece["area"]) / total
                            group["cy"] = (group["cy"] * group["area"] + piece["cy"] * piece["area"]) / total
                            group["x"], group["y"] = min(group["x"], piece["x"]), min(group["y"], piece["y"])
                            group["w"], group["h"] = right - group["x"], bottom - group["y"]
                            group["area"] = total
                            break
                    else:
                        groups.append(piece.copy())
                if len(groups) >= 2:
                    out.extend({k: v for k, v in group.items() if k != "area"} for group in groups)
                    continue
        out.append({"x": x, "y": y, "w": w, "h": h, "cx": float(cents[i][0]), "cy": float(cents[i][1])})
    return out


class LineSurface:
    """Colour evidence between two proposed contacts on a fixed wall image.

    The overall wall colour is the usual reference. If a grip's pose becomes
    unreliable, a local wall colour can veto a doubtful long-range merge.
    """

    def __init__(self, image: np.ndarray):
        lab = cv2.medianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2LAB), 3)
        self.lab = lab.astype(np.float32)
        small = cv2.resize(lab, (max(1, image.shape[1] // 8), max(1, image.shape[0] // 8)),
                           interpolation=cv2.INTER_AREA)
        kernel = min(31, max(3, (min(small.shape[:2]) // 2) * 2 - 1))
        self.background = cv2.medianBlur(small, kernel).astype(np.float32)
        self.global_wall_colour = np.median(self.lab.reshape(-1, 3), axis=0)

    def relation(self, a: tuple[float, float], b: tuple[float, float], local_check: bool = True) -> str:
        x0, y0 = a
        x1, y1 = b
        distance = float(np.hypot(x1 - x0, y1 - y0))
        if distance < 6:
            return "unknown"
        n = min(256, int(np.ceil(distance)) + 1)
        xs = np.clip(np.rint(np.linspace(x0, x1, n)).astype(int), 0, self.lab.shape[1] - 1)
        ys = np.clip(np.rint(np.linspace(y0, y1, n)).astype(int), 0, self.lab.shape[0] - 1)
        colours = self.lab[ys, xs]
        edge = max(2, int(n * 0.12))
        mid_x = min(self.background.shape[1] - 1, max(0, int((x0 + x1) / 2 / self.lab.shape[1] * self.background.shape[1])))
        mid_y = min(self.background.shape[0] - 1, max(0, int((y0 + y1) / 2 / self.lab.shape[0] * self.background.shape[0])))
        local_wall_colour = self.background[mid_y, mid_x]
        global_relation = self._classify(colours, edge, distance, self.global_wall_colour)
        if not local_check or np.linalg.norm(local_wall_colour - self.global_wall_colour) < 20:
            return global_relation
        local_relation = self._classify(colours, edge, distance, local_wall_colour)
        if local_relation == "separate":
            return "separate"
        if global_relation == "same" and local_relation == "unknown":
            return "unknown"
        return global_relation

    @staticmethod
    def _classify(colours: np.ndarray, edge: int, distance: float, wall_colour: np.ndarray) -> str:
        n = len(colours)
        first = np.median(colours[:edge], axis=0)
        last = np.median(colours[-edge:], axis=0)
        first_wall = float(np.linalg.norm(first - wall_colour))
        last_wall = float(np.linalg.norm(last - wall_colour))
        if min(first_wall, last_wall) < 22:
            return "unknown"  # an endpoint may be on the wall, not a visible hold
        interior = colours[edge:-edge]
        if len(interior) == 0:
            return "unknown"
        wall_distance = np.linalg.norm(interior - wall_colour, axis=1)
        endpoint_distance = np.minimum(np.linalg.norm(interior - first, axis=1),
                                       np.linalg.norm(interior - last, axis=1))
        wall_section = (wall_distance < max(18, min(first_wall, last_wall) * 0.55)) & (endpoint_distance > 20)
        run = 0
        for is_wall in wall_section:
            run = run + 1 if is_wall else 0
            if run * distance / (n - 1) >= max(3, distance * 0.08):
                return "separate"
        if np.mean(wall_distance > max(18, min(first_wall, last_wall) * 0.5)) >= 0.8:
            return "same"
        return "unknown"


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
