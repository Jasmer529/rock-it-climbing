"""Parameter selection on dev with leave-one-participant-out cross-validation.

  python climbvision/eval/tune_cv.py [--model full] [--workers 12]

Every grid point is scored once per dev attempt; folds are then formed from
that table, so the CV costs no extra analysis runs. p2a and p2b are the same
climber and always share a fold. Two selection objectives are compared:
  f1       : event F1@0.5 (pooled over the fold's attempts)
  balanced : mean of F1@0.5, hand F1@0.5 and 1 - hand-sequence NED
Test attempts are never touched here; benchmark.py --params evaluates a choice.
Output: climbvision/storage/way_up/tune_cv_<model>.{json,md}
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from server import analysis  # noqa: E402
from eval import benchmark, dataset, scoring  # noqa: E402

GRID = {
    "still_speed": [0.35, 0.55, 0.8, 1.0, 1.3],
    "min_still_ms": [240, 400, 700, 1000, 1400],
    "bridge_ms": [1500, 4000, 8000, 12000],
    "hold_margin": [0.15, 0.25, 0.4],
    "min_visibility": [0.1, 0.2, 0.35, 0.5],
}
# second round: the first grid's optimum sat on its upper still_speed / hold_margin
# and lower min_visibility edges, so extend in those directions
GRID_WIDE = {
    "still_speed": [1.0, 1.3, 1.7, 2.2, 3.0],
    "min_still_ms": [700, 1000, 1400],
    "bridge_ms": [1500, 4000, 8000],
    "hold_margin": [0.25, 0.4, 0.6, 0.8],
    "min_visibility": [0.0, 0.05, 0.1, 0.2],
}
# third round: hands want a much looser speed limit than feet (a gripping hand
# swings with the body), so search the two separately
GRID_LIMB = {
    "still_speed": [1.0, 1.3, 1.7, 2.2],
    "hand_still_speed": [1.7, 2.2, 3.0, 4.0],
    "min_still_ms": [700, 1000, 1400, 2000],
    "bridge_ms": [1500, 4000, 8000],
    "hold_margin": [0.25, 0.4],
    "min_visibility": [0.0, 0.05, 0.1],
}
# fourth round: the limb optimum sat on the upper hand_still_speed and lower
# bridge_ms / hold_margin edges; extend there, and keep None (shared limit) as a
# candidate so the CV itself decides whether separate hand limits help
GRID_LIMB_WIDE = {
    "still_speed": [1.3, 1.7, 2.2],
    "hand_still_speed": [None, 3.0, 4.0, 5.0, 6.5, 8.0],
    "min_still_ms": [700, 1000, 1400],
    "bridge_ms": [500, 1000, 1500, 4000],
    "hold_margin": [0.15, 0.25, 0.4],
    "min_visibility": [0.0, 0.05, 0.1],
}
# fifth round: bridge_ms then sat on its lower edge; take it down to 0 (no bridging)
GRID_BRIDGE = {
    "still_speed": [1.3, 1.7, 2.2],
    "hand_still_speed": [3.0, 4.0, 5.0],
    "min_still_ms": [700, 1000, 1400],
    "bridge_ms": [0, 250, 500, 1000],
    "hold_margin": [0.25, 0.4],
    "min_visibility": [0.0, 0.05, 0.1],
}
ROUNDS = {"base": GRID, "wide": GRID_WIDE, "limb": GRID_LIMB, "limb_wide": GRID_LIMB_WIDE, "bridge": GRID_BRIDGE}
OBJECTIVES = ("f1", "balanced")


def person(pid: str) -> str:
    return pid.rstrip("ab")


def _job(values):
    """Raw counts per dev attempt, so any fold can be pooled afterwards."""
    params = analysis.Params(**{"hand_still_speed": None, **values})  # rounds without the key share one limit
    rows = []
    for att in benchmark._ATTEMPTS:
        if dataset.split(att["pid"]) != "dev":
            continue
        _, pred, _ = benchmark.run_attempt(att, params, "oracle")
        truth = att["truth"]
        hp = [e for e in pred if e["limb"].endswith("hand")]
        ht = [e for e in truth if e["limb"].endswith("hand")]
        rows.append({"pid": att["pid"], "route": att["route"],
                     "all": scoring.event_scores(pred, truth, 0.5),
                     "hand": scoring.event_scores(hp, ht, 0.5),
                     "ned": scoring.ned(scoring.hold_sequence(pred), scoring.hold_sequence(truth))})
    return values, rows


def pooled(rows) -> dict:
    def f1(key):
        tp, fp, fn = (sum(r[key][k] for r in rows) for k in ("tp", "fp", "fn"))
        return scoring.prf(tp, fp, fn)["f1"]
    out = {"f1": f1("all"), "hand_f1": f1("hand"), "ned": float(np.mean([r["ned"] for r in rows]))}
    out["balanced"] = (out["f1"] + out["hand_f1"] + 1 - out["ned"]) / 3
    return out


def on_edge(values) -> list[str]:
    # visibility / bridge 0 are hard floors and None is a switch, not edges the grid could be extended past
    def edge(k, v):
        nums = [x for x in GRID[k] if x is not None]
        return v is not None and len(nums) > 1 and v in (nums[0], nums[-1]) and not (k in ("min_visibility", "bridge_ms") and v == 0)
    return [k for k, v in values.items() if edge(k, v)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="full")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--round", default="base", choices=sorted(ROUNDS))
    args = parser.parse_args()
    global GRID
    GRID = ROUNDS[args.round]

    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    start = time.time()
    with ProcessPoolExecutor(args.workers, initializer=benchmark._init, initargs=(args.model, False)) as pool:
        table = list(pool.map(_job, combos, chunksize=8))
    benchmark._init(args.model, False)  # for the untuned reference row if it is off-grid
    print(f"{len(combos)} combos x dev attempts in {time.time() - start:.0f}s")

    people = sorted({person(r["pid"]) for r in table[0][1]})
    report = {"model": args.model, "grid": GRID, "people": people, "objectives": {}}
    for obj in OBJECTIVES:
        folds = []
        for held in people:
            train = [(v, pooled([r for r in rows if person(r["pid"]) != held])) for v, rows in table]
            best_v, best_s = max(train, key=lambda t: t[1][obj])
            held_rows = next(rows for v, rows in table if v == best_v)
            folds.append({"held_out": held, "params": best_v, "train": best_s,
                          "held": pooled([r for r in held_rows if person(r["pid"]) == held]), "edge": on_edge(best_v)})
        full = sorted(((v, pooled(rows)) for v, rows in table), key=lambda t: -t[1][obj])
        best_v, best_s = full[0]
        # how many grid points are within noise of the best on all of dev
        near = [v for v, s in full if s[obj] >= best_s[obj] - 0.01]
        report["objectives"][obj] = {
            "folds": folds,
            "cv_held_out": {k: float(np.mean([f["held"][k] for f in folds])) for k in ("f1", "hand_f1", "ned", "balanced")},
            "final": {"params": best_v, "dev": best_s, "edge": on_edge(best_v)},
            "within_0.01": {"count": len(near), "ranges": {k: sorted({v[k] for v in near}, key=lambda x: (x is not None, x or 0)) for k in GRID}},
            "top": [{"params": v, **s} for v, s in full[:10]],
        }
    untuned = {"min_visibility": 0.1, "still_speed": 0.55, "min_still_ms": 400, "bridge_ms": 4000, "hold_margin": 0.25}
    hit = [rows for v, rows in table if v == untuned]
    report["untuned_dev"] = pooled(hit[0] if hit else _job(untuned)[1])

    out = benchmark.STORAGE / f"tune_cv_{args.model}{'' if args.round == 'base' else '_' + args.round}"
    out.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    out.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))


def markdown(rep) -> str:
    def p(v):
        return ", ".join(f"{k}={x}" for k, x in v.items())
    u = rep["untuned_dev"]
    lines = [f"# dev 参数选择：留一参与者交叉验证（{rep['model']}）", "",
             f"- 网格 {int(np.prod([len(v) for v in rep['grid'].values()]))} 组；参与者 {rep['people']}（p2a/p2b 同属 p2）",
             f"- 未调参在 dev 上：F1@0.5 {u['f1']:.3f}，手 F1 {u['hand_f1']:.3f}，NED {u['ned']:.3f}，balanced {u['balanced']:.3f}", ""]
    for obj, r in rep["objectives"].items():
        c = r["cv_held_out"]
        lines += [f"## 目标：{obj}", "", "| 留出 | 选中参数 | 训练 {0} | 留出 F1@0.5 | 留出手 F1 | 留出 NED | 落在网格边缘 |".format(obj),
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for f in r["folds"]:
            lines.append(f"| {f['held_out']} | {p(f['params'])} | {f['train'][obj]:.3f} | {f['held']['f1']:.3f} | "
                         f"{f['held']['hand_f1']:.3f} | {f['held']['ned']:.3f} | {', '.join(f['edge']) or '–'} |")
        lines += ["", f"- CV 留出均值：F1@0.5 {c['f1']:.3f}，手 F1 {c['hand_f1']:.3f}，NED {c['ned']:.3f}，balanced {c['balanced']:.3f}",
                  f"- 全部 dev 上的最终选择：{p(r['final']['params'])}（dev {obj} = {r['final']['dev'][obj]:.3f}；边缘：{', '.join(r['final']['edge']) or '无'}）",
                  f"- 与最优相差 ≤0.01 的组合 {r['within_0.01']['count']} 个，取值范围：{json.dumps(r['within_0.01']['ranges'])}", ""]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
