"""Train a one-class instance segmentation baseline on prepared ClimbInst tiles.

Requires optional packages: `uv pip install ultralytics --torch-backend cu128`.
Training outputs stay under outputs/; copy best.pt to models/hold_seg.pt only after
independent test evaluation shows a benefit.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "outputs" / "climbinst_yolo" / "data.yaml")
    parser.add_argument("--weights", default="yolo11n-seg.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", default="climbinst_yolo11n_seg")
    args = parser.parse_args()
    if not args.data.exists():
        parser.error(f"dataset config not found: {args.data}")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "outputs" / "ultralytics_config"))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / "matplotlib_config"))
    os.environ.setdefault("TORCH_HOME", str(ROOT / "outputs" / "torch_cache"))
    import torch
    from ultralytics import YOLO

    device = (0 if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    print(f"Training on {device}; CUDA available: {torch.cuda.is_available()}", flush=True)
    model = YOLO(args.weights)
    model.train(data=str(args.data), epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, device=device, workers=2, seed=42,
                project=str(ROOT / "outputs" / "hold_training"), name=args.name,
                patience=8, close_mosaic=min(5, max(1, args.epochs // 4)),
                plots=False, save=True)


if __name__ == "__main__":
    main()
