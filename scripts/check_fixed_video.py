"""Save representative frames and estimate whether wall features stay still."""

import sys
from pathlib import Path

import cv2
import numpy as np


def main(path: Path) -> None:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"{path.name}: {width}x{height}, {fps:.2f} fps, {count} frames, {count/fps:.1f} s")
    if not cap.isOpened() or count < 3:
        raise SystemExit("Invalid or too short video")
    frames = []
    for index in [0, count // 2, count - 1]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            raise SystemExit(f"Could not read frame {index}")
        frames.append(frame)
        out = path.with_name(f"{path.stem}_frame_{index:04}.jpg")
        cv2.imwrite(str(out), frame)
        print(out)
    sift = cv2.SIFT_create()
    gray = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames]
    kps = []
    descs = []
    for frame in gray:
        kp, desc = sift.detectAndCompute(frame, None)
        kps.append(kp)
        descs.append(desc)
    for j in [1, 2]:
        pairs = cv2.BFMatcher().knnMatch(descs[0], descs[j], k=2)
        good = [a for a, b in pairs if a.distance < 0.7 * b.distance]
        src = np.float32([kps[0][m.queryIdx].pt for m in good])
        dst = np.float32([kps[j][m.trainIdx].pt for m in good])
        matrix, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
        inliers = int(mask.sum()) if mask is not None else 0
        print(f"frame 0 -> {j}: {len(good)} matches, {inliers} inliers, affine={matrix}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
