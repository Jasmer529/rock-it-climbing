"""Extract poses for every The Way Up attempt (720p / 25 fps) in parallel.

Usage: python climbvision/eval/extract_way_up.py [--model full] [--workers 4]
Output: climbvision/storage/way_up/pose_<model>/<pid>_<route>.npz
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from server import pose  # noqa: E402
from eval.dataset import DATASET, attempts  # noqa: E402

STORAGE = HERE.parent / "storage" / "way_up"


def job(args):
    pid, route, model = args
    out = STORAGE / f"pose_{model}" / f"{pid}_{route}.npz"
    if out.exists():
        return pid, route, 0.0, "cached"
    start = time.time()
    pose.extract(DATASET / pid / f"{route}.mp4", out, model=model)
    return pid, route, time.time() - start, "done"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="full", choices=sorted(pose.MODELS))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    todo = [(pid, route, args.model) for pid, route in attempts()]
    with ProcessPoolExecutor(args.workers) as pool:
        for pid, route, seconds, status in pool.map(job, todo):
            print(f"{pid}/{route}: {status} {seconds:.0f}s", flush=True)


if __name__ == "__main__":
    main()
