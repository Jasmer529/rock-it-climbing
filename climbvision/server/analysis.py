"""Core analysis: limb tracks -> still phases -> contacts -> holds, moves, metrics.

Design (deliberately different from proximity rules):
  * A contact is a *still phase* of a limb endpoint, not "a keypoint is inside
    a hold box". Wall-mounted cameras do not move, so a hand that is holding
    something stays put in image space even while the body swings around it.
  * Visibility gaps are bridged when the limb reappears where it disappeared:
    the most common reason a hand vanishes is that the head or torso covers it
    *while it is still gripping*.
  * All distances are in body units (median shoulder-to-hip length), so the
    same thresholds work for any resolution and camera distance.
Holds are then either given (benchmark oracle) or discovered by clustering the
places where limbs stopped (app mode), optionally snapped to wall colour blobs.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

# All-NaN frames (no pose) are expected; nanmean returning NaN for them is the intended result.
warnings.filterwarnings("ignore", message="Mean of empty slice")

LIMB_POINTS = {
    # endpoint = weighted mean of keypoints; hands lean on the knuckles, feet on the toe
    "left_hand": ((15, 0.2), (17, 0.4), (19, 0.4)),
    "right_hand": ((16, 0.2), (18, 0.4), (20, 0.4)),
    "left_foot": ((27, 0.2), (29, 0.2), (31, 0.6)),
    "right_foot": ((28, 0.2), (30, 0.2), (32, 0.6)),
}
LIMBS = tuple(LIMB_POINTS)


@dataclass
class Params:
    # Defaults = best dev F1@0.5 from `eval/tune_cv.py --round bridge` on The Way Up (p1–p3),
    # chosen after leave-one-participant-out CV over five grid rounds.
    min_visibility: float = 0.05
    still_speed: float = 1.7        # body units / s
    hand_still_speed: float | None = 4.0  # hands swing with the body while gripping; None = still_speed
    min_still_ms: int = 1000
    bridge_ms: int = 250             # max hidden gap bridged
    bridge_radius: float = 0.35      # body units the limb may move across a hidden gap
    merge_radius: float = 0.22       # adjacent still phases closer than this are one contact
    merge_gap_ms: int = 1200
    hold_margin: float = 0.25        # body units beyond a hold box that still counts
    cluster_radius: float = 0.28     # auto holds: stops within this distance are the same hold
    hidden_hold_ms: int = 6000       # a limb that vanishes while still is assumed to keep holding, up to this long
    move_lead_ms: int = 480          # ...and to have let go this long before it reappears elsewhere

    def as_dict(self):
        return dict(self.__dict__)


@dataclass
class Track:
    time_ms: np.ndarray
    xy: np.ndarray        # (n, 2) px, NaN where unknown
    observed: np.ndarray  # bool, True where the keypoints were actually visible
    scale: float          # px per body unit
    hand: bool = False


def body_scale(pose: np.ndarray) -> float:
    shoulders = np.nanmean(pose[:, [11, 12], :2], axis=1)
    hips = np.nanmean(pose[:, [23, 24], :2], axis=1)
    lengths = np.linalg.norm(shoulders - hips, axis=1)
    lengths = lengths[np.isfinite(lengths)]
    return float(np.median(lengths)) if len(lengths) else 100.0


def limb_track(pose: np.ndarray, time_ms: np.ndarray, limb: str, p: Params, scale: float) -> Track:
    pts = np.array([k for k, _ in LIMB_POINTS[limb]])
    w = np.array([w for _, w in LIMB_POINTS[limb]], np.float64)
    xy = (pose[:, pts, :2] * w[None, :, None]).sum(axis=1) / w.sum()
    vis = pose[:, pts, 2].min(axis=1)
    observed = np.isfinite(vis) & (vis >= p.min_visibility)
    xy = np.where(observed[:, None], xy, np.nan)
    xy = _median3(xy)
    xy = _bridge(xy, time_ms, p.bridge_ms, p.bridge_radius * scale)
    return Track(time_ms, xy, observed, scale, limb.endswith("hand"))


def torso_track(pose: np.ndarray) -> np.ndarray:
    return np.nanmean(pose[:, [11, 12, 23, 24], :2], axis=1)


def _median3(xy: np.ndarray) -> np.ndarray:
    out = xy.copy()
    for i in range(1, len(xy) - 1):
        win = xy[i - 1:i + 2]
        if np.isfinite(win).all():
            out[i] = np.median(win, axis=0)
    return out


def _bridge(xy: np.ndarray, t: np.ndarray, max_ms: int, max_px: float) -> np.ndarray:
    """Fill hidden gaps only if the limb comes back (almost) where it left."""
    out = xy.copy()
    ok = np.isfinite(xy[:, 0])
    i, n = 0, len(xy)
    while i < n:
        if ok[i]:
            i += 1
            continue
        j = i
        while j < n and not ok[j]:
            j += 1
        if 0 < i and j < n and t[j] - t[i - 1] <= max_ms and np.linalg.norm(xy[j] - xy[i - 1]) <= max_px:
            for k in range(i, j):
                a = (t[k] - t[i - 1]) / max(1, t[j] - t[i - 1])
                out[k] = xy[i - 1] * (1 - a) + xy[j] * a
        i = j
    return out


def still_phases(track: Track, p: Params) -> list[dict]:
    t, xy = track.time_ms, track.xy
    if len(t) < 3:
        return []
    dt = np.diff(t) / 1000.0
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1) / track.scale
    speed = np.full(len(t), np.nan)
    with np.errstate(invalid="ignore"):
        v = step / np.maximum(dt, 1e-3)
    # centred speed: average of the step before and after each sample
    speed[1:-1] = np.nanmean(np.vstack([v[:-1], v[1:]]), axis=0)
    speed[0], speed[-1] = v[0], v[-1]
    limit = p.hand_still_speed if track.hand and p.hand_still_speed is not None else p.still_speed
    still = np.isfinite(speed) & (speed < limit)

    phases, i, n = [], 0, len(t)
    while i < n:
        if not still[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and still[j + 1]:
            j += 1
        phases.append([i, j])
        i = j + 1

    # merge phases that are separated by a brief wobble at the same place
    merged = []
    for a, b in phases:
        if merged:
            pa, pb = merged[-1]
            gap = t[a] - t[pb]
            dist = np.linalg.norm(np.nanmedian(xy[a:b + 1], axis=0) - np.nanmedian(xy[pa:pb + 1], axis=0)) / track.scale
            if gap <= p.merge_gap_ms and dist <= p.merge_radius:
                merged[-1][1] = b
                continue
        merged.append([a, b])

    out = []
    for a, b in merged:
        end_ms = int(t[b])
        if b + 1 < n and not np.isfinite(xy[b + 1, 0]):
            # the limb vanished while still: occlusion by the head or torso, not a release
            k = b + 1
            while k < n and not np.isfinite(xy[k, 0]):
                k += 1
            back = t[k] if k < n else t[-1]
            end_ms = int(min(max(end_ms, back - p.move_lead_ms), end_ms + p.hidden_hold_ms))
        if end_ms - t[a] < p.min_still_ms:
            continue
        seg = xy[a:b + 1]
        out.append({"start_ms": int(t[a]), "end_ms": end_ms, "x": float(np.nanmedian(seg[:, 0])),
                    "y": float(np.nanmedian(seg[:, 1])),
                    "observed": float(track.observed[a:b + 1].mean())})
    return out


# ---------------------------------------------------------------- hold assignment

def assign_to_boxes(phases: list[dict], boxes: list[dict], margin_px: float, feet_only_footholds=False) -> list[dict]:
    out = []
    for ph in phases:
        best, best_d = None, None
        for box in boxes:
            dx = max(box["x"] - ph["x"], 0, ph["x"] - (box["x"] + box["w"]))
            dy = max(box["y"] - ph["y"], 0, ph["y"] - (box["y"] + box["h"]))
            d = (dx * dx + dy * dy) ** 0.5
            if d <= margin_px and (best_d is None or d < best_d):
                best, best_d = box["id"], d
        if best is not None:
            out.append({**ph, "hold": best})
    return out


def discover_holds(phases_by_limb: dict[str, list[dict]], radius_px: float, blobs: list[dict] | None = None) -> list[dict]:
    """Greedy agglomerative clustering of stop locations; each cluster is a hold.

    Holds are where *someone actually stopped*, which avoids proposing every
    coloured blob on a crowded gym wall. If colour blobs are given, a cluster
    snaps to the blob that contains it so the drawn outline matches the wall.
    """
    pts = [(ph["x"], ph["y"], ph["end_ms"] - ph["start_ms"]) for phs in phases_by_limb.values() for ph in phs]
    clusters: list[dict] = []
    for x, y, w in sorted(pts, key=lambda p: -p[2]):
        for c in clusters:
            if np.hypot(c["cx"] - x, c["cy"] - y) <= radius_px:
                total = c["weight"] + w
                c["cx"] = (c["cx"] * c["weight"] + x * w) / total
                c["cy"] = (c["cy"] * c["weight"] + y * w) / total
                c["weight"] = total
                break
        else:
            clusters.append({"cx": x, "cy": y, "weight": w})
    holds = []
    for i, c in enumerate(sorted(clusters, key=lambda c: -c["cy"])):
        r = radius_px * 0.5
        box = {"id": i, "x": c["cx"] - r, "y": c["cy"] - r, "w": 2 * r, "h": 2 * r, "cx": c["cx"], "cy": c["cy"],
               "dwell_ms": int(c["weight"]), "snapped": False}
        if blobs:
            inside = [b for b in blobs if b["x"] - 4 <= c["cx"] <= b["x"] + b["w"] + 4 and b["y"] - 4 <= c["cy"] <= b["y"] + b["h"] + 4]
            if inside:
                b = min(inside, key=lambda b: b["w"] * b["h"])
                box.update({"x": b["x"], "y": b["y"], "w": b["w"], "h": b["h"], "snapped": True})
        holds.append(box)
    return holds


# ---------------------------------------------------------------- full pipeline

@dataclass
class Result:
    contacts: list[dict]
    holds: list[dict]
    torso: np.ndarray
    time_ms: np.ndarray
    tracks: dict = field(default_factory=dict)
    scale: float = 100.0


def analyse(pose: np.ndarray, time_ms: np.ndarray, p: Params, boxes: list[dict] | None = None,
            blobs: list[dict] | None = None) -> Result:
    scale = body_scale(pose)
    tracks = {limb: limb_track(pose, time_ms, limb, p, scale) for limb in LIMBS}
    phases = {limb: still_phases(tr, p) for limb, tr in tracks.items()}
    if boxes is None:
        boxes = discover_holds(phases, p.cluster_radius * scale, blobs)
    contacts = []
    for limb, phs in phases.items():
        for c in assign_to_boxes(phs, boxes, p.hold_margin * scale):
            contacts.append({"limb": limb, **c})
    contacts = _merge_same_hold(contacts, p.merge_gap_ms)
    contacts.sort(key=lambda c: (c["start_ms"], c["limb"]))
    return Result(contacts, boxes, torso_track(pose), time_ms, tracks, scale)


def _merge_same_hold(contacts: list[dict], gap_ms: int) -> list[dict]:
    out = []
    for c in sorted(contacts, key=lambda c: (c["limb"], c["start_ms"])):
        if out and out[-1]["limb"] == c["limb"] and out[-1]["hold"] == c["hold"] and c["start_ms"] - out[-1]["end_ms"] <= gap_ms:
            out[-1]["end_ms"] = max(out[-1]["end_ms"], c["end_ms"])
            continue
        out.append(dict(c))
    return out


# ---------------------------------------------------------------- moves & metrics

def moves(contacts: list[dict]) -> list[dict]:
    """A move = one hand arriving on a new hold. Its span starts when that hand left its previous hold."""
    hands = [c for c in contacts if c["limb"].endswith("hand")]
    last = {}
    out = []
    for c in sorted(hands, key=lambda c: c["start_ms"]):
        prev = last.get(c["limb"])
        if prev is not None and prev["hold"] == c["hold"]:
            last[c["limb"]] = c
            continue
        start = prev["end_ms"] if prev is not None else c["start_ms"]
        out.append({"index": len(out) + 1, "limb": c["limb"], "from_hold": prev["hold"] if prev else None,
                    "to_hold": c["hold"], "start_ms": int(min(start, c["start_ms"])), "end_ms": int(c["start_ms"])})
        last[c["limb"]] = c
    return out


def metrics(contacts: list[dict], torso_cm: np.ndarray | None = None, time_ms: np.ndarray | None = None) -> dict:
    hands = [c for c in contacts if c["limb"].endswith("hand")]
    feet = [c for c in contacts if c["limb"].endswith("foot")]
    if not contacts:
        return {}
    start = min(c["start_ms"] for c in contacts)
    end = max(c["end_ms"] for c in contacts)
    seen, repeats = set(), 0
    for c in sorted(hands, key=lambda c: c["start_ms"]):
        key = (c["limb"], c["hold"])
        repeats += key in seen
        seen.add(key)
    starts = sorted(c["start_ms"] for c in contacts)
    pause = sum(max(0, b - a - 2000) for a, b in zip(starts, starts[1:]))
    mv = moves(contacts)
    out = {
        "climb_time_s": (end - start) / 1000,
        "hand_moves": len(mv),
        "hand_contacts": len(hands),
        "foot_contacts": len(feet),
        "repeat_hand_contacts": repeats,
        "pause_time_s": pause / 1000,
        "mean_hand_contact_s": float(np.mean([c["end_ms"] - c["start_ms"] for c in hands]) / 1000) if hands else 0.0,
        "moves_per_min": len(mv) / max((end - start) / 60000, 1e-6),
    }
    if torso_cm is not None and time_ms is not None:
        mask = (time_ms >= start) & (time_ms <= end) & np.isfinite(torso_cm[:, 0])
        path = torso_cm[mask]
        if len(path) > 2:
            length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) / 100
            gain = float(np.nanmax(path[:, 1]) - path[0, 1]) / 100
            out.update({"torso_path_m": length, "vertical_gain_m": gain,
                        "path_straightness": gain / length if length > 0 else 0.0})
    return out


def efficiency_grid(torso_cm: np.ndarray, time_ms: np.ndarray, contacts: list[dict], cell_cm: float = 25.0,
                    window_ms: int = 2000) -> dict:
    """Per wall cell: time spent and how much of the motion there was upward progress.

    efficiency = vertical progress / path length over a sliding window, so 1.0
    means the body went straight up and 0 means it moved without gaining height.
    Time is accumulated per cell; the app shades by efficiency and sizes by time.
    """
    ok = np.isfinite(torso_cm[:, 0])
    pts, t = torso_cm[ok], time_ms[ok]
    if len(pts) < 3:
        return {"cells": [], "cell_cm": cell_cm}
    eff = np.zeros(len(pts))
    j0 = j1 = 0
    for i in range(len(pts)):
        while t[j0] < t[i] - window_ms / 2:
            j0 += 1
        while j1 + 1 < len(pts) and t[j1 + 1] <= t[i] + window_ms / 2:
            j1 += 1
        seg = pts[j0:j1 + 1]
        length = np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()
        rise = seg[-1, 1] - seg[0, 1]
        eff[i] = np.clip(rise / length, -1, 1) if length > 2.0 else np.nan  # <2 cm: resting, not inefficient
    dt = np.diff(t, append=t[-1]) / 1000
    cells = {}
    for (x, y), e, d in zip(pts, eff, dt):
        key = (int(np.floor(x / cell_cm)), int(np.floor(y / cell_cm)))
        c = cells.setdefault(key, {"time_s": 0.0, "eff_sum": 0.0, "eff_w": 0.0})
        c["time_s"] += d
        if np.isfinite(e):
            c["eff_sum"] += e * d
            c["eff_w"] += d
    return {"cell_cm": cell_cm, "cells": [
        {"i": k[0], "j": k[1], "time_s": round(v["time_s"], 2),
         "efficiency": round(v["eff_sum"] / v["eff_w"], 3) if v["eff_w"] > 0 else None}
        for k, v in cells.items()]}
