"""Convert ClimbInst Labelme polygons to tiled, one-class YOLO segmentation data.

Tiles retain small footholds that disappear when a whole 2800px wall is resized
to 640px. Tiles from one source image always stay in the same split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def tile_starts(length: int, size: int, overlap: int) -> list[int]:
    if length <= size:
        return [0]
    step = size - overlap
    starts = list(range(0, length - size + 1, step))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts


def clip_polygon(points: list[list[float]], left: float, top: float,
                 right: float, bottom: float) -> np.ndarray:
    """Sutherland-Hodgman clipping to an axis-aligned tile."""
    polygon = np.asarray(points, np.float32).reshape(-1, 2).tolist()
    for axis, bound, keep_greater in ((0, left, True), (0, right, False),
                                      (1, top, True), (1, bottom, False)):
        if not polygon:
            break
        clipped = []
        before = polygon[-1]
        before_inside = before[axis] >= bound if keep_greater else before[axis] <= bound
        for current in polygon:
            inside = current[axis] >= bound if keep_greater else current[axis] <= bound
            if inside != before_inside:
                t = (bound - before[axis]) / (current[axis] - before[axis])
                clipped.append([before[0] + t * (current[0] - before[0]),
                                before[1] + t * (current[1] - before[1])])
            if inside:
                clipped.append(current)
            before, before_inside = current, inside
        polygon = clipped
    return np.asarray(polygon, np.float32).reshape(-1, 2)


def prepare(data_root: Path, output: Path, tile_size: int = 1024,
            overlap: int = 128, fallback_validation: bool = False,
            max_images: int | None = None, include_test: bool = False) -> dict:
    if tile_size < 64 or overlap < 0 or overlap >= tile_size:
        raise ValueError("tile size must be >=64 and overlap must be smaller than tile size")
    available_validation = any((data_root / "validation" / "images").glob("*"))
    counts = {"train_images": 0, "validation_images": 0, "test_images": 0,
              "train_tiles": 0, "validation_tiles": 0, "test_tiles": 0,
              "instances": 0}
    for source_split in (("train", "validation", "test") if include_test else ("train", "validation")):
        annotations = data_root / source_split / "annotations"
        accepted = 0
        # A stable hash samples across filename/source groups instead of taking
        # the first N consecutive photos from one wall.
        paths = sorted(annotations.glob("*.json"),
                       key=lambda path: hashlib.sha1(path.stem.encode()).hexdigest())
        for path in paths:
            item = json.loads(path.read_text(encoding="utf-8"))
            image_path = data_root / source_split / "images" / item["imagePath"]
            if not image_path.exists():
                continue
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            if max_images is not None and accepted >= max_images:
                break
            accepted += 1
            target_split = source_split
            if source_split == "train" and fallback_validation and not available_validation:
                # Deterministic image-level 80/20 split; never split sibling tiles.
                target_split = "validation" if int(hashlib.sha1(path.stem.encode()).hexdigest()[:8], 16) % 5 == 0 else "train"
            counts[f"{target_split}_images"] += 1
            height, width = image.shape[:2]
            size_x, size_y = min(tile_size, width), min(tile_size, height)
            for y in tile_starts(height, size_y, overlap):
                for x in tile_starts(width, size_x, overlap):
                    lines = []
                    for shape in item["shapes"]:
                        polygon = clip_polygon(shape["points"], x, y, x + size_x - 1, y + size_y - 1)
                        if len(polygon) < 3 or cv2.contourArea(polygon) < 16:
                            continue
                        polygon[:, 0] = np.clip((polygon[:, 0] - x) / size_x, 0, 1)
                        polygon[:, 1] = np.clip((polygon[:, 1] - y) / size_y, 0, 1)
                        coords = " ".join(f"{value:.6f}" for value in polygon.ravel())
                        lines.append(f"0 {coords}")
                    stem = f"{source_split}_{path.stem}_{x}_{y}"
                    if not lines and target_split == "train":
                        # Keep a stable sample of floor/ceiling/background tiles
                        # so false positives receive training feedback.
                        if int(hashlib.sha1(stem.encode()).hexdigest()[:8], 16) % 8:
                            continue
                    image_out = output / "images" / target_split / f"{stem}.jpg"
                    label_out = output / "labels" / target_split / f"{stem}.txt"
                    image_out.parent.mkdir(parents=True, exist_ok=True)
                    label_out.parent.mkdir(parents=True, exist_ok=True)
                    if not image_out.exists():
                        cv2.imwrite(str(image_out), image[y:y + size_y, x:x + size_x],
                                    [cv2.IMWRITE_JPEG_QUALITY, 88])
                    label_out.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
                    counts[f"{target_split}_tiles"] += 1
                    counts["instances"] += len(lines)
    yaml = (f"path: {output.resolve().as_posix()}\ntrain: images/train\n"
            "val: images/validation\ntest: images/test\nnames:\n  0: hold\n")
    (output / "data.yaml").write_text(yaml, encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "outputs" / "ClimbInst")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "climbinst_yolo")
    parser.add_argument("--tile", type=int, default=1024)
    parser.add_argument("--overlap", type=int, default=128)
    parser.add_argument("--fallback-validation", action="store_true")
    parser.add_argument("--max-images", type=int, help="maximum available source images per split")
    parser.add_argument("--include-test", action="store_true", help="convert locked test images for final evaluation")
    args = parser.parse_args()
    print(json.dumps(prepare(args.data, args.output, args.tile, args.overlap,
                             args.fallback_validation, args.max_images,
                             args.include_test), indent=2))


if __name__ == "__main__":
    main()
