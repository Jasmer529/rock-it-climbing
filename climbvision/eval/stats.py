"""Paired bootstrap confidence intervals for attempt-level benchmark reports.

Resamples *participants* by default (both attempts each; `--cluster attempt`
is also available), recomputes the pooled event F1 for the baseline and each
variant on the same resample, and reports the difference with a percentile
95% CI.  This is the test the paper's hold-model claim needs: with seven
test participants, a 0.01 difference is well inside the sampling noise.

    python climbvision/eval/stats.py
    python climbvision/eval/stats.py --variant quick80=path/to/report.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STORAGE = HERE.parent / "storage" / "way_up"
DEFAULT_BASELINE = STORAGE / "report_full_cv.json"
DEFAULT_VARIANTS = {
    "80-image replace": STORAGE / "report_full_cv_holdreplace_quick80.json",
    "300-image replace": STORAGE / "report_full_cv_holdreplace_sample300.json",
    "300-image fuse": STORAGE / "report_full_cv_holdfusion.json",
}
SPLIT = "test"
METRIC = "f1@0.5"


def load_rows(path: Path, mode: str = "auto") -> dict[tuple[str, str], dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {(r["pid"], r["route"]): r for r in data[mode]["attempts"] if r["split"] == SPLIT}


def counts(rows: dict, attempts: list[tuple[str, str]], metric: str = METRIC) -> np.ndarray:
    return np.array([[rows[a][metric][k] for a in attempts] for k in ("tp", "fp", "fn")], float)


def _clusters(attempts: list[tuple[str, str]]) -> dict[str, list[tuple[str, str]]]:
    """p2a/p2b are the same climber; each test participant contributes both routes."""
    out: dict[str, list[tuple[str, str]]] = {}
    for attempt in attempts:
        out.setdefault(attempt[0].rstrip("ab"), []).append(attempt)
    return out


def f1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    p = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    r = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    return np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)


def pooled(rows: dict, attempts: list[tuple[str, str]], metric: str = METRIC) -> float:
    tp, fp, fn = counts(rows, attempts, metric).sum(axis=1)
    return float(f1(np.array([tp]), np.array([fp]), np.array([fn]))[0])


def paired(base: dict, variant: dict, attempts: list[tuple[str, str]],
           boot: int = 10000, seed: int = 20261116, metric: str = METRIC,
           cluster: str = "participant") -> dict:
    b = counts(base, attempts, metric)
    v = counts(variant, attempts, metric)
    base_f1 = pooled(base, attempts, metric)
    var_f1 = pooled(variant, attempts, metric)
    rng = np.random.default_rng(seed)
    selection = np.zeros((boot, len(attempts)))
    if cluster == "participant":
        groups = _clusters(attempts)
        keys = sorted(groups)
        index = {a: i for i, a in enumerate(attempts)}
        group_index = [np.array([index[a] for a in groups[k]], int) for k in keys]
        for row in range(boot):
            for chosen in rng.integers(0, len(keys), len(keys)):
                selection[row, group_index[chosen]] += 1
    else:
        idx = rng.integers(0, len(attempts), (boot, len(attempts)))
        np.add.at(selection, (np.repeat(np.arange(boot), len(attempts)), idx.ravel()), 1)
    b_sum = b @ selection.T
    v_sum = v @ selection.T
    b_boot = f1(b_sum[0], b_sum[1], b_sum[2])
    v_boot = f1(v_sum[0], v_sum[1], v_sum[2])
    diff = v_boot - b_boot
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {
        "n": len(attempts), "baseline_f1": base_f1, "variant_f1": var_f1,
        "delta": var_f1 - base_f1, "ci95": [float(lo), float(hi)],
        "p_delta_ge_0": float(np.mean(diff >= 0)),
        "p_delta_le_0": float(np.mean(diff <= 0)),
        "baseline_ci95": [float(x) for x in np.percentile(b_boot, [2.5, 97.5])],
        "variant_ci95": [float(x) for x in np.percentile(v_boot, [2.5, 97.5])],
        "boot": boot, "seed": seed, "cluster": cluster,
    }


def markdown(results: dict[str, dict], mode: str, cluster: str = "participant") -> str:
    by = "participant" if cluster == "participant" else "attempt"
    lines = [f"# Paired bootstrap ({mode}, {SPLIT}, resampled by {by})", "",
             "Delta = variant - baseline; a 95% CI containing 0 means the sample cannot distinguish them.", "",
             "| Variant | n | Baseline F1 | Variant F1 | Delta | 95% CI | P(delta>=0) | P(delta<=0) |",
             "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['n']} | {r['baseline_f1']:.3f} | {r['variant_f1']:.3f} | "
                     f"{r['delta']:+.3f} | [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | "
                     f"{r['p_delta_ge_0']:.3f} | {r['p_delta_le_0']:.3f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--variant", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--mode", choices=("auto", "oracle"), default="auto")
    parser.add_argument("--cluster", choices=("participant", "attempt"), default="participant",
                        help="resampling unit; participants are the unit of the dev/test split")
    parser.add_argument("--boot", type=int, default=10000)
    parser.add_argument("--output", type=Path, default=STORAGE / "stats_hold_ci")
    args = parser.parse_args()

    variants = dict(DEFAULT_VARIANTS)
    for item in args.variant:
        name, _, path = item.partition("=")
        variants[name] = Path(path)
    base = load_rows(args.baseline, args.mode)
    attempts = sorted(base)
    results = {}
    for name, path in variants.items():
        if not path.is_file():
            print(f"skip {name}: {path} not found")
            continue
        results[name] = paired(base, load_rows(path, args.mode), attempts, args.boot, cluster=args.cluster)
    if args.mode == "auto":
        # Reproduces the oracle--auto interval quoted in the main results table.
        oracle = load_rows(args.baseline, "oracle")
        common = [a for a in attempts if a in oracle]
        results["Oracle holds"] = paired({a: base[a] for a in common},
                                         {a: oracle[a] for a in common}, common, args.boot,
                                         cluster=args.cluster)
    text = markdown(results, args.mode, args.cluster)
    print(text)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".md").write_text(text, encoding="utf-8")
    args.output.with_suffix(".json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
