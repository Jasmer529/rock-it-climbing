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
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np

from .wall import LineSurface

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
    start_window_ms: int = 500       # first visible pose must be this close to video start
    start_min_ms: int = 500          # reject a momentary keypoint while walking into frame
    starting_contacts: bool = True   # promote a visible initial grip; False for ablation

    def as_dict(self):
        return dict(self.__dict__)


@dataclass
class Track:
    time_ms: np.ndarray
    xy: np.ndarray        # (n, 2) px, NaN where unknown
    observed: np.ndarray  # bool, True where the keypoints were actually visible
    scale: float          # px per body unit
    hand: bool = False
    confidence: np.ndarray | None = None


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
    return Track(time_ms, xy, observed, scale, limb.endswith("hand"), vis)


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
        center = np.nanmedian(seg, axis=0)
        anchored = False
        if track.hand and track.confidence is not None and t[b] - t[a] >= 2000:
            early_end = min(b + 1, int(np.searchsorted(t, t[a] + 1000, side="right")))
            if early_end - a >= 3 and early_end < b + 1:
                early = np.nanmedian(xy[a:early_end], axis=0)
                early_vis = float(np.nanmedian(track.confidence[a:early_end]))
                later_vis = float(np.nanmedian(track.confidence[early_end:b + 1]))
                # Once an occluded hand starts drifting, the full-phase median
                # can jump to a neighbouring rock. Anchor to the visible grip.
                if (early_vis >= 0.5 and later_vis <= early_vis * 0.6
                        and np.linalg.norm(center - early) > 0.25 * track.scale):
                    center = early
                    anchored = True
        out.append({"start_ms": int(t[a]), "end_ms": end_ms, "x": float(center[0]),
                    "y": float(center[1]),
                    "observed": float(track.observed[a:b + 1].mean()), "position_uncertain": anchored})
    start = _starting_phase(track, p) if p.starting_contacts else None
    if start is not None:
        # A starting grip may last less than min_still_ms. Join it to the
        # ordinary still phase when both describe the same initial contact.
        for ph in out:
            if (ph["start_ms"] <= start["end_ms"] + p.merge_gap_ms
                    and np.hypot(ph["x"] - start["x"], ph["y"] - start["y"]) <= p.merge_radius * track.scale):
                ph["start_ms"] = start["start_ms"]
                ph["end_ms"] = max(ph["end_ms"], start["end_ms"])
                ph["starting"] = True
                break
        else:
            out.insert(0, start)
    elif out and p.starting_contacts:
        # A long first still phase may already cover frame zero even when the
        # stricter short-start check rejects its early wobble. It is still an
        # initial placement if its first observed position is on that hold.
        visible = np.flatnonzero(track.observed & np.isfinite(xy[:, 0]))
        if len(visible) and t[visible[0]] - t[0] <= p.start_window_ms:
            first = int(visible[0])
            for ph in out:
                if ph["start_ms"] > t[first] + 100:
                    break
                if np.hypot(ph["x"] - xy[first, 0], ph["y"] - xy[first, 1]) <= p.cluster_radius * track.scale:
                    ph["start_ms"] = int(t[0])
                    ph["starting"] = True
                    break
    return out


def _starting_phase(track: Track, p: Params) -> dict | None:
    """Preserve a visible starting placement even if it moves before 1 second."""
    t, xy = track.time_ms, track.xy
    valid = np.flatnonzero(track.observed & np.isfinite(xy[:, 0]))
    if len(valid) < 2 or t[valid[0]] - t[0] > p.start_window_ms:
        return None
    first = int(valid[0])
    # The first two observed points must agree; a lone keypoint at the edge
    # of a frame is too weak to create a hold.
    anchor = np.median(xy[valid[:2]], axis=0)
    radius = p.cluster_radius * track.scale
    if np.linalg.norm(xy[valid[0]] - xy[valid[1]]) > radius:
        return None
    end = first
    far = 0
    for k in range(first + 1, len(t)):
        if not np.isfinite(xy[k, 0]):
            break
        if np.linalg.norm(xy[k] - anchor) > radius:
            far += 1
            if far >= 2:
                break
        else:
            far = 0
            end = k
    if end == first or t[end] - t[first] < p.start_min_ms:
        return None
    segment = xy[first:end + 1]
    return {"start_ms": int(t[0]), "end_ms": int(t[end]), "starting": True,
            "x": float(np.nanmedian(segment[:, 0])), "y": float(np.nanmedian(segment[:, 1])),
            "observed": float(track.observed[first:end + 1].mean())}


# ---------------------------------------------------------------- hold assignment

def assign_to_boxes(phases: list[dict], boxes: list[dict], margin_px: float, feet_only_footholds=False) -> list[dict]:
    out = []
    for ph in phases:
        best, best_score = None, None
        for box in boxes:
            dx = max(box["x"] - ph["x"], 0, ph["x"] - (box["x"] + box["w"]))
            dy = max(box["y"] - ph["y"], 0, ph["y"] - (box["y"] + box["h"]))
            d = (dx * dx + dy * dy) ** 0.5
            polygon = box.get("polygon")
            if polygon:
                signed = cv2.pointPolygonTest(np.asarray(polygon, np.float32),
                                              (float(ph["x"]), float(ph["y"])), True)
                d = max(0.0, -signed)
            center_x = box.get("cx", box["x"] + box["w"] / 2)
            center_y = box.get("cy", box["y"] + box["h"] / 2)
            score = (d, float(np.hypot(ph["x"] - center_x, ph["y"] - center_y)))
            if d <= margin_px and (best_score is None or score < best_score):
                best, best_score = box["id"], score
        if best is not None:
            out.append({**ph, "hold": best})
    return out


def discover_holds(phases_by_limb: dict[str, list[dict]], radius_px: float, blobs: list[dict] | None = None,
                   image: np.ndarray | None = None,
                   instances: list[dict] | None = None) -> list[dict]:
    """Cluster stops using distance, wall blobs and colour along the joining line.

    Holds are where *someone actually stopped*, which avoids proposing every
    coloured blob on a crowded gym wall. If colour blobs are given, a cluster
    snaps to the blob that contains it so the drawn outline matches the wall.
    """
    pts = [(ph["x"], ph["y"], max(1, ph["end_ms"] - ph["start_ms"]), ph.get("position_uncertain", False))
           for phs in phases_by_limb.values() for ph in phs]
    surface = LineSurface(image) if image is not None else None
    clusters: list[dict] = []
    for x, y, w, uncertain in sorted(pts, key=lambda p: -p[2]):
        model_matches = []
        for i, region in enumerate(instances or []):
            polygon = region.get("polygon")
            if polygon:
                signed = cv2.pointPolygonTest(np.asarray(polygon, np.float32),
                                              (float(x), float(y)), True)
                if signed >= -4:
                    model_matches.append((-signed, region["w"] * region["h"], i))
        instance_index = min(model_matches)[2] if model_matches else None
        # Two shoes can land far apart on the same large hold. Associate each
        # stop with its wall region before applying a point-distance threshold.
        matches = []
        for i, b in enumerate(blobs or []):
            dx = max(b["x"] - x, 0, x - (b["x"] + b["w"]))
            dy = max(b["y"] - y, 0, y - (b["y"] + b["h"]))
            distance = np.hypot(dx, dy)
            if b.get("polygon"):
                signed = cv2.pointPolygonTest(np.asarray(b["polygon"], np.float32),
                                              (float(x), float(y)), True)
                distance = max(0.0, -signed)
            if distance <= 4:
                matches.append((distance, b["w"] * b["h"], i))
        blob_index = min(matches)[2] if matches else None
        best, best_distance = None, float("inf")
        for c in clusters:
            candidates = []
            separated = False
            for px, py, previous_blob, previous_uncertain, previous_instance in c["members"]:
                distance = float(np.hypot(px - x, py - y))
                if instance_index is not None and previous_instance is not None:
                    if instance_index != previous_instance:
                        separated = True
                        break
                    candidates.append(distance)
                    continue
                same_blob = blob_index is not None and previous_blob == blob_index
                if (blob_index is not None and previous_blob is not None and not same_blob):
                    # Two detected instances retain separate IDs even if a
                    # single sampled colour line looks continuous.
                    separated = True
                    break
                if same_blob and blobs[blob_index].get("source") == "model":
                    candidates.append(distance)
                    continue
                relation = surface.relation((px, py), (x, y), local_check=uncertain or previous_uncertain) if surface is not None else "unknown"
                if relation == "separate":
                    separated = True
                    break
                nearby = distance <= radius_px and (blob_index is None or previous_blob is None)
                continuous = (relation == "same" and (blob_index is None or previous_blob is None)
                              and not (uncertain or previous_uncertain)
                              and distance <= radius_px * 2.0)
                if same_blob or nearby or continuous:
                    candidates.append(distance)
            if not separated and candidates and min(candidates) < best_distance:
                best, best_distance = c, min(candidates)
        if best is None:
            clusters.append({"cx": x, "cy": y, "weight": w,
                             "members": [(x, y, blob_index, uncertain, instance_index)]})
        else:
            total = best["weight"] + w
            best["cx"] = (best["cx"] * best["weight"] + x * w) / total
            best["cy"] = (best["cy"] * best["weight"] + y * w) / total
            best["weight"] = total
            best["members"].append((x, y, blob_index, uncertain, instance_index))
    blob_usage = Counter(j for c in clusters for j in {member[2] for member in c["members"] if member[2] is not None})
    instance_usage = Counter(j for c in clusters for j in {member[4] for member in c["members"] if member[4] is not None})
    holds = []
    for i, c in enumerate(sorted(clusters, key=lambda c: -c["cy"])):
        r = radius_px * 0.5
        box = {"id": i, "x": c["cx"] - r, "y": c["cy"] - r, "w": 2 * r, "h": 2 * r, "cx": c["cx"], "cy": c["cy"],
               "dwell_ms": int(c["weight"]), "snapped": False}
        # Preserve a confident instance's mask in the final hold. Otherwise
        # clustering can keep two holds apart while overlapping colour boxes
        # assign both contacts back to the same hold.
        instance_ids = {member[4] for member in c["members"] if member[4] is not None}
        if len(instance_ids) == 1 and instance_usage[next(iter(instance_ids))] == 1:
            region = instances[next(iter(instance_ids))]
            x0 = min(region["x"], min(member[0] - 4 for member in c["members"]))
            y0 = min(region["y"], min(member[1] - 4 for member in c["members"]))
            x1 = max(region["x"] + region["w"], max(member[0] + 4 for member in c["members"]))
            y1 = max(region["y"] + region["h"], max(member[1] + 4 for member in c["members"]))
            box.update({"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0,
                        "polygon": region["polygon"], "snapped": True, "source": "model"})
            holds.append(box)
            continue
        # If the colour line split one oversized blob, using that whole blob
        # as both boxes would make both contacts resolve to the same hold.
        blob_ids = {member[2] for member in c["members"] if member[2] is not None and blob_usage[member[2]] == 1}
        if blob_ids:
            regions = [blobs[j] for j in blob_ids]
            x0, y0 = min(b["x"] for b in regions), min(b["y"] for b in regions)
            x1, y1 = max(b["x"] + b["w"] for b in regions), max(b["y"] + b["h"] for b in regions)
            # A shoe can touch beyond the segmented colour patch.
            x0 = min(x0, min(member[0] - 4 for member in c["members"]))
            y0 = min(y0, min(member[1] - 4 for member in c["members"]))
            x1 = max(x1, max(member[0] + 4 for member in c["members"]))
            y1 = max(y1, max(member[1] + 4 for member in c["members"]))
            box.update({"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0, "snapped": True})
            if len(blob_ids) == 1:
                region = blobs[next(iter(blob_ids))]
                if region.get("polygon"):
                    box["polygon"] = region["polygon"]
                if region.get("source"):
                    box["source"] = region["source"]
        else:
            x0 = min(member[0] for member in c["members"]) - r
            y0 = min(member[1] for member in c["members"]) - r
            x1 = max(member[0] for member in c["members"]) + r
            y1 = max(member[1] for member in c["members"]) + r
            box.update({"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0})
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
            blobs: list[dict] | None = None, wall_image: np.ndarray | None = None,
            instances: list[dict] | None = None) -> Result:
    scale = body_scale(pose)
    tracks = {limb: limb_track(pose, time_ms, limb, p, scale) for limb in LIMBS}
    phases = {limb: still_phases(tr, p) for limb, tr in tracks.items()}
    if boxes is None:
        boxes = discover_holds(phases, p.cluster_radius * scale, blobs, wall_image, instances)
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
        if c.get("starting"):
            last[c["limb"]] = c
            continue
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
