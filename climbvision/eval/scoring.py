"""Scoring functions shared by the benchmark: event matching, sequences, agreement statistics."""
from __future__ import annotations

import numpy as np

THRESHOLDS = (0.0, 0.3, 0.5)


def tiou(a: dict, b: dict) -> float:
    inter = min(a["end_ms"], b["end_ms"]) - max(a["start_ms"], b["start_ms"])
    if inter < 0:
        return -1.0
    union = max(a["end_ms"], b["end_ms"]) - min(a["start_ms"], b["start_ms"])
    return inter / union if union > 0 else 1.0


def match(pred: list[dict], truth: list[dict], threshold: float) -> list[tuple[int, int, float]]:
    """Greedy one-to-one matching on (limb, hold), highest temporal IoU first."""
    cands = []
    for i, p in enumerate(pred):
        for j, t in enumerate(truth):
            if p["limb"] == t["limb"] and p["hold"] == t["hold"]:
                iou = tiou(p, t)
                if iou >= threshold and (iou > 0 or threshold == 0):
                    cands.append((iou, i, j))
    used_p, used_t, out = set(), set(), []
    for iou, i, j in sorted(cands, reverse=True):
        if i not in used_p and j not in used_t:
            used_p.add(i)
            used_t.add(j)
            out.append((i, j, iou))
    return out


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def event_scores(pred, truth, threshold) -> dict:
    m = match(pred, truth, threshold)
    return prf(len(m), len(pred) - len(m), len(truth) - len(m))


def boundary_errors(pred, truth, threshold=0.3) -> dict:
    m = match(pred, truth, threshold)
    if not m:
        return {"start_mae_ms": None, "end_mae_ms": None, "start_bias_ms": None, "end_bias_ms": None}
    ds = np.array([pred[i]["start_ms"] - truth[j]["start_ms"] for i, j, _ in m], float)
    de = np.array([pred[i]["end_ms"] - truth[j]["end_ms"] for i, j, _ in m], float)
    return {"start_mae_ms": float(np.abs(ds).mean()), "end_mae_ms": float(np.abs(de).mean()),
            "start_bias_ms": float(ds.mean()), "end_bias_ms": float(de.mean())}


def frame_scores(pred, truth, step_ms=80, end_ms=None) -> dict:
    """Per sampled instant and limb: in contact or not, and on the right hold."""
    end_ms = end_ms or max([e["end_ms"] for e in pred + truth] + [0])
    tp = fp = fn = same = 0
    for limb in {e["limb"] for e in pred + truth}:
        P = [e for e in pred if e["limb"] == limb]
        T = [e for e in truth if e["limb"] == limb]
        for t in range(0, end_ms + 1, step_ms):
            hp = next((e["hold"] for e in P if e["start_ms"] <= t <= e["end_ms"]), None)
            ht = next((e["hold"] for e in T if e["start_ms"] <= t <= e["end_ms"]), None)
            if hp is not None and ht is not None:
                tp += 1
                same += hp == ht
            elif hp is not None:
                fp += 1
            elif ht is not None:
                fn += 1
    out = prf(tp, fp, fn)
    out["hold_agreement"] = same / tp if tp else 0.0
    return out


def hold_sequence(events) -> list[int]:
    seq = []
    for e in sorted((e for e in events if e["limb"].endswith("hand")), key=lambda e: e["start_ms"]):
        if not seq or seq[-1] != e["hold"]:
            seq.append(e["hold"])
    return seq


def ned(a: list, b: list) -> float:
    if not a and not b:
        return 0.0
    d = np.arange(len(b) + 1)
    for i, x in enumerate(a, 1):
        prev, d[0] = d.copy(), i
        for j, y in enumerate(b, 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (x != y))
    return float(d[-1]) / max(len(a), len(b))


def set_scores(pred: set, truth: set) -> dict:
    tp = len(pred & truth)
    out = prf(tp, len(pred - truth), len(truth - pred))
    out["jaccard"] = tp / len(pred | truth) if pred | truth else 1.0
    return out


def spearman(x, y) -> float | None:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return None
    rx, ry = _rank(x[ok]), _rank(y[ok])
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def _rank(v):
    order = v.argsort()
    ranks = np.empty(len(v))
    ranks[order] = np.arange(len(v))
    for value in np.unique(v):
        idx = v == value
        ranks[idx] = ranks[idx].mean()
    return ranks


def icc_a1(x, y) -> float | None:
    """ICC(A,1): two-way, absolute agreement, single measures (McGraw & Wong 1996)."""
    data = np.column_stack([x, y]).astype(float)
    data = data[np.isfinite(data).all(axis=1)]
    n, k = data.shape
    if n < 3:
        return None
    grand = data.mean()
    msr = k * ((data.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((data.mean(axis=0) - grand) ** 2).sum() / (k - 1)
    sse = ((data - data.mean(axis=1, keepdims=True) - data.mean(axis=0, keepdims=True) + grand) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / denom) if denom else None
