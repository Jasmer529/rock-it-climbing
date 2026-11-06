"""Independent ClimbInst test metrics for a trained one-class hold model.

Reports tiled COCO-style box/mask AP via Ultralytics and full-image candidate
coverage via the same detector adapter used by the app.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from climbvision.eval.climbinst_holds import DEFAULT_DATA, evaluate


ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--yolo-data", type=Path,
                        default=ROOT / "outputs" / "climbinst_yolo_full" / "data.yaml")
    parser.add_argument("--confidence", type=float, default=.15)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "outputs" / "hold_training" / "test_metrics.json")
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"weight file not found: {args.weights}")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "outputs" / "ultralytics_config"))
    os.environ["CLIMBVISION_HOLD_MODEL"] = str(args.weights.resolve())
    import torch
    from ultralytics import YOLO
    from climbvision.server import hold_model

    device = 0 if torch.cuda.is_available() else "cpu"
    start = time.time()
    metrics = YOLO(str(args.weights)).val(data=str(args.yolo_data), split="test",
                                          imgsz=640, batch=8, device=device,
                                          max_det=300, conf=.001, plots=False,
                                          project=str(args.output.parent), name="tiled_test")
    full = evaluate(args.data, "test",
                    detector=lambda image: hold_model.predict_holds(image, args.confidence))
    report = {
        "weights": str(args.weights.resolve()), "confidence": args.confidence,
        "device": str(device), "seconds": round(time.time() - start, 1),
        "tiled_test": {"box_ap": float(metrics.box.map), "box_ap50": float(metrics.box.map50),
                       "mask_ap": float(metrics.seg.map), "mask_ap50": float(metrics.seg.map50)},
        "full_image_candidates": {key: value for key, value in full.items() if key != "rows"},
        "per_image": full["rows"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "per_image"}, indent=2))


if __name__ == "__main__":
    main()
