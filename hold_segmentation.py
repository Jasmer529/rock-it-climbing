"""Interactive hold segmentation from one positive click.

The lightweight implementation combines colour similarity in Lab space with
GrabCut.  It has no model checkpoint and is intended as the fast local
baseline before adding an optional SAM-family segmenter.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np


def build_wall_reference(video_path: Path, image_path: Path, start_ms: int, duration_ms: int,
                         width: int, height: int, samples: int = 31) -> dict:
    """Use the temporal median of a fixed-camera clip to reduce climber occlusion."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError("无法读取原视频")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or total <= 0:
            raise ValueError("原视频缺少有效帧率或帧数")
        first = min(total - 1, max(0, round(start_ms * fps / 1000)))
        last = min(total - 1, first + max(1, round(duration_ms * fps / 1000)) - 1)
        indices = np.unique(np.linspace(first, last, min(samples, last - first + 1), dtype=int))
        frames = []
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if ok:
                frames.append(cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA))
        if not frames:
            raise ValueError("无法从原视频提取参考画面")
        reference = np.median(np.stack(frames), axis=0).astype(np.uint8)
        if not cv2.imwrite(str(image_path), reference):
            raise RuntimeError("无法保存岩墙参考图")
        return {"sampled_frames": len(frames), "image": reference}
    finally:
        cap.release()


def suggest_colored_holds(image: np.ndarray, max_holds: int = 100) -> list[dict]:
    """Conservative colored-hold proposals; never claim to cover neutral holds."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    # The nearby wall is usually less saturated than a painted hold.
    wall_saturation = cv2.GaussianBlur(saturation, (0, 0), 31)
    mask = ((saturation >= 83) & (saturation.astype(np.int16) - wall_saturation.astype(np.int16) >= 25)
            & (value >= 38)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = image.shape[:2]
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < max(35, width * height * 0.00007) or area > width * height * 0.08:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < 7 or h < 7 or max(w / h, h / w) > 8:
            continue
        # A candidate touching the frame border is likely only a fragment.
        if x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1:
            continue
        # Thresholding often keeps a painted rim but misses a shaded center.
        # A hull is a useful contact region until a learned mask is available.
        contour = cv2.convexHull(contour)
        moments = cv2.moments(contour)
        if not moments["m00"]:
            continue
        cx = round(moments["m10"] / moments["m00"])
        cy = round(moments["m01"] / moments["m00"])
        polygon = cv2.approxPolyDP(contour, max(1.2, 0.012 * cv2.arcLength(contour, True)), True).reshape(-1, 2)
        if len(polygon) < 3:
            continue
        if len(polygon) > 128:
            polygon = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True).reshape(-1, 2)
        radius = max(5, math.ceil(max(math.dist((cx, cy), p) for p in polygon)))
        candidates.append({"x": cx, "y": cy, "radius": radius,
                           "polygon": polygon.astype(int).tolist(), "area": round(area)})
    candidates.sort(key=lambda hold: (hold["y"], hold["x"]))
    return candidates[:max_holds]


def _component_at(mask: np.ndarray, point: tuple[int, int]) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    x, y = point
    label = int(labels[y, x]) if 0 <= y < labels.shape[0] and 0 <= x < labels.shape[1] else 0
    if label == 0 and count > 1:
        candidates = [(stats[i, cv2.CC_STAT_AREA], i) for i in range(1, count)]
        label = max(candidates)[1]
    return (labels == label).astype(np.uint8) if label else np.zeros_like(mask, dtype=np.uint8)


def segment_hold(image_path: Path, x: int, y: int, search_radius: int = 70, tolerance: int = 30) -> dict:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError("无法读取岩点参考画面")
    height, width = image.shape[:2]
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError("点击位置超出画面")
    search_radius = max(16, min(int(search_radius), min(width, height) // 2))
    tolerance = max(8, min(int(tolerance), 80))
    x0, y0 = max(0, x - search_radius), max(0, y - search_radius)
    x1, y1 = min(width, x + search_radius + 1), min(height, y + search_radius + 1)
    crop = image[y0:y1, x0:x1].copy()
    local_x, local_y = x - x0, y - y0

    smooth = cv2.bilateralFilter(crop, 7, 35, 35)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)
    # A wider seed patch avoids treating a dark bolt hole as the hold colour
    # when the user naturally clicks near the visual centre.
    seed_radius = max(5, min(9, round(search_radius * 0.09)))
    sy0, sy1 = max(0, local_y - seed_radius), min(lab.shape[0], local_y + seed_radius + 1)
    sx0, sx1 = max(0, local_x - seed_radius), min(lab.shape[1], local_x + seed_radius + 1)
    seed_colour = np.median(lab[sy0:sy1, sx0:sx1].reshape(-1, 3), axis=0)
    colour_distance = np.linalg.norm(lab - seed_colour, axis=2)
    colour_mask = (colour_distance <= tolerance).astype(np.uint8)
    colour_mask = cv2.morphologyEx(colour_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    colour_component = _component_at(colour_mask, (local_x, local_y))

    grab_mask = np.full(crop.shape[:2], cv2.GC_PR_BGD, np.uint8)
    grab_mask[colour_distance <= tolerance] = cv2.GC_PR_FGD
    border = max(2, round(search_radius * 0.05))
    grab_mask[:border, :] = grab_mask[-border:, :] = cv2.GC_BGD
    grab_mask[:, :border] = grab_mask[:, -border:] = cv2.GC_BGD
    cv2.circle(grab_mask, (local_x, local_y), max(2, round(search_radius * 0.06)), cv2.GC_FGD, -1)
    try:
        background, foreground = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(crop, grab_mask, None, background, foreground, 3, cv2.GC_INIT_WITH_MASK)
        candidate = np.isin(grab_mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
        candidate = _component_at(candidate, (local_x, local_y))
    except cv2.error:
        candidate = colour_component

    crop_area = candidate.shape[0] * candidate.shape[1]
    area = int(candidate.sum())
    colour_area = int(colour_component.sum())
    if area < 20 or area > crop_area * 0.7 or (colour_area >= 20 and area < colour_area * 0.25):
        candidate = colour_component
        area = int(candidate.sum())
    if area < 12 or area > crop_area * 0.8:
        raise ValueError("没有找到稳定轮廓，请调整识别范围或颜色容差")

    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [contour for contour in contours if cv2.pointPolygonTest(contour, (float(local_x), float(local_y)), False) >= 0]
    if not contours:
        raise ValueError("识别轮廓没有覆盖点击位置")
    contour = max(contours, key=cv2.contourArea)
    epsilon = max(1.2, 0.012 * cv2.arcLength(contour, True))
    polygon = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(polygon) < 3:
        raise ValueError("识别到的岩点轮廓过小")
    absolute = [[int(px + x0), int(py + y0)] for px, py in polygon]
    radius = max(5, math.ceil(max(math.dist((x, y), point) for point in absolute)))
    return {"x": x, "y": y, "radius": radius, "polygon": absolute, "area": round(cv2.contourArea(contour))}


def merge_hold_polygons(image_path: Path, existing: dict, addition: dict) -> dict:
    """Merge two prompted regions and return one outer hold boundary.

    A small morphological close joins fragments split by fingers. If the
    occlusion still leaves two islands, their convex hull supplies the hidden
    part of the hold boundary instead of returning two separate holds.
    """
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError("无法读取岩点参考画面")
    height, width = image.shape[:2]
    polygons = []
    for hold in (existing, addition):
        raw = hold.get("polygon") if isinstance(hold, dict) else None
        if not isinstance(raw, list) or len(raw) < 3:
            raise ValueError("补选岩点缺少有效轮廓")
        polygon = np.asarray(raw, dtype=np.int32).reshape(-1, 2)
        polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
        polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)
        polygons.append(polygon)

    mask = np.zeros((height, width), np.uint8)
    for polygon in polygons:
        cv2.fillPoly(mask, [polygon], 1)
    typical_radius = min(float(existing.get("radius", 40)), float(addition.get("radius", 40)))
    kernel_size = max(5, min(31, (round(typical_radius * 0.18) // 2) * 2 + 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    merged_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(merged_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [contour for contour in contours if cv2.contourArea(contour) >= 8]
    if not contours:
        raise ValueError("补选区域无法合并")
    contour = max(contours, key=cv2.contourArea) if len(contours) == 1 else cv2.convexHull(np.vstack(contours))
    epsilon = max(1.2, 0.01 * cv2.arcLength(contour, True))
    polygon = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(polygon) < 3:
        raise ValueError("合并后的岩点轮廓过小")

    moments = cv2.moments(contour)
    if moments["m00"]:
        center_x = round(moments["m10"] / moments["m00"])
        center_y = round(moments["m01"] / moments["m00"])
    else:
        center_x, center_y = map(int, polygon.mean(axis=0))
    absolute = [[int(px), int(py)] for px, py in polygon]
    radius = max(5, math.ceil(max(math.dist((center_x, center_y), point) for point in absolute)))
    return {
        "x": center_x,
        "y": center_y,
        "radius": radius,
        "polygon": absolute,
        "area": round(cv2.contourArea(contour)),
    }
