"""Optional one-class hold instance segmenter trained on ClimbInst.

The model is loaded lazily. The app remains usable without the extra ML package
or a trained weight file, in which case the existing OpenCV detector is used.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = ROOT / "models" / "hold_seg.pt"
_lock = threading.Lock()
_loaded_path: Path | None = None
_model = None


def available() -> bool:
    return Path(os.environ.get("CLIMBVISION_HOLD_MODEL", DEFAULT_WEIGHTS)).is_file()


def _get_model():
    global _loaded_path, _model
    path = Path(os.environ.get("CLIMBVISION_HOLD_MODEL", DEFAULT_WEIGHTS)).resolve()
    if not path.is_file():
        return None
    if _model is None or _loaded_path != path:
        os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "outputs" / "ultralytics_config"))
        from ultralytics import YOLO
        _model = YOLO(str(path))
        _loaded_path = path
    return _model


def _starts(length: int, size: int, overlap: int) -> list[int]:
    if length <= size:
        return [0]
    starts = list(range(0, length - size + 1, size - overlap))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts


def _deduplicate(blobs: list[dict]) -> list[dict]:
    kept = []
    for b in sorted(blobs, key=lambda item: -item["confidence"]):
        bx0, by0, bx1, by1 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
        duplicate = False
        for a in kept:
            ax0, ay0, ax1, ay1 = a["x"], a["y"], a["x"] + a["w"], a["y"] + a["h"]
            intersection = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
            union = a["w"] * a["h"] + b["w"] * b["h"] - intersection
            if intersection / max(union, 1) >= .5 and _polygon_iou(a["polygon"], b["polygon"]) >= .55:
                duplicate = True
                break
        if not duplicate:
            kept.append(b)
    return kept


def _polygon_iou(first: list[list[float]], second: list[list[float]]) -> float:
    a = np.asarray(first, np.float32)
    b = np.asarray(second, np.float32)
    x0 = int(np.floor(min(a[:, 0].min(), b[:, 0].min())))
    y0 = int(np.floor(min(a[:, 1].min(), b[:, 1].min())))
    x1 = int(np.ceil(max(a[:, 0].max(), b[:, 0].max()))) + 1
    y1 = int(np.ceil(max(a[:, 1].max(), b[:, 1].max()))) + 1
    if x1 <= x0 or y1 <= y0:
        return 0.0
    mask_a = np.zeros((y1 - y0, x1 - x0), np.uint8)
    mask_b = np.zeros_like(mask_a)
    shift = np.array([x0, y0], np.float32)
    cv2.fillPoly(mask_a, [np.rint(a - shift).astype(np.int32)], 1)
    cv2.fillPoly(mask_b, [np.rint(b - shift).astype(np.int32)], 1)
    intersection = np.count_nonzero(mask_a & mask_b)
    union = np.count_nonzero(mask_a | mask_b)
    return intersection / union if union else 0.0


def predict_holds(image: np.ndarray, confidence: float = .15, tile: int = 1024,
                  overlap: int = 128, imgsz: int = 640) -> list[dict] | None:
    """Return masks as polygons plus boxes; None means no installed model."""
    with _lock:
        model = _get_model()
        if model is None:
            return None
        height, width = image.shape[:2]
        tile_w, tile_h = min(tile, width), min(tile, height)
        blobs = []
        for top in _starts(height, tile_h, overlap):
            for left in _starts(width, tile_w, overlap):
                crop = image[top:top + tile_h, left:left + tile_w]
                result = model.predict(crop, imgsz=imgsz, conf=confidence, iou=.45,
                                       max_det=300, verbose=False)[0]
                if result.masks is None:
                    continue
                boxes = result.boxes.xyxy.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy()
                for box, score, points in zip(boxes, scores, result.masks.xy):
                    x0, y0, x1, y1 = (float(value) for value in box)
                    # A neighbouring tile gives a complete view of border-cut holds.
                    if ((left > 0 and x0 < 8) or (top > 0 and y0 < 8) or
                        (left + tile_w < width and x1 > tile_w - 8) or
                        (top + tile_h < height and y1 > tile_h - 8)):
                        continue
                    polygon = np.asarray(points, np.float32)
                    if len(polygon) < 3:
                        continue
                    polygon = cv2.approxPolyDP(polygon, 1.5, True).reshape(-1, 2)
                    polygon += (left, top)
                    blobs.append({"x": x0 + left, "y": y0 + top,
                                  "w": x1 - x0, "h": y1 - y0,
                                  "cx": (x0 + x1) / 2 + left,
                                  "cy": (y0 + y1) / 2 + top,
                                  "confidence": float(score), "source": "model",
                                  "polygon": polygon.tolist()})
        return _deduplicate(blobs)
