"""Component ablation on the development split (oracle holds; test untouched).

Each row removes one robustness rule from the frozen full model and re-scores
the eight development attempts.  The test split is deliberately not evaluated
here: the ablation is a design analysis, not a second test result.

    python climbvision/eval/ablate.py
    python climbvision/eval/ablate.py --latex paper/tables/ablation.tex
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from server import analysis  # noqa: E402
from eval import benchmark, dataset, scoring  # noqa: E402

STORAGE = HERE.parent / "storage" / "way_up"
VARIANTS = [
    ("Full", {}),
    ("No occlusion bridge", {"bridge_ms": 0}),
    ("No hidden-hold extension", {"hidden_hold_ms": 0, "move_lead_ms": 0}),
    ("Shared hand/foot limit", {"hand_still_speed": None}),
    ("No starting contacts", {"starting_contacts": False}),
    ("No robustness rules", {"bridge_ms": 0, "hidden_hold_ms": 0, "move_lead_ms": 0,
                             "hand_still_speed": None, "starting_contacts": False}),
]


def pooled(pred, truth, threshold):
    s = scoring.event_scores(pred, truth, threshold)
    return s["tp"], s["fp"], s["fn"]


def prf(counts):
    tp, fp, fn = counts
    return scoring.prf(tp, fp, fn)["f1"]


def run(overrides):
    params = analysis.Params(**overrides)
    total = [0, 0, 0]
    hand = [0, 0, 0]
    foot = [0, 0, 0]
    heavy_hit = heavy_total = 0
    for att in benchmark._ATTEMPTS:
        if dataset.split(att["pid"]) != "dev":
            continue
        _, pred, _ = benchmark.run_attempt(att, params, "oracle")
        truth = att["truth"]
        total = [a + b for a, b in zip(total, pooled(pred, truth, 0.5))]
        hp = [e for e in pred if e["limb"].endswith("hand")]
        ht = [e for e in truth if e["limb"].endswith("hand")]
        fp = [e for e in pred if e["limb"].endswith("foot")]
        ft = [e for e in truth if e["limb"].endswith("foot")]
        hand = [a + b for a, b in zip(hand, pooled(hp, ht, 0.5))]
        foot = [a + b for a, b in zip(foot, pooled(fp, ft, 0.5))]
        hits = {j for _, j, _ in scoring.match(pred, truth, 0.5)}
        for j, event in enumerate(truth):
            if event["occluded"] >= 0.5:
                heavy_total += 1
                heavy_hit += j in hits
    return {"f1@0.5": prf(total), "hand@0.5": prf(hand), "foot@0.5": prf(foot),
            "heavy_recall": heavy_hit / heavy_total if heavy_total else None,
            "heavy_n": heavy_total}


def markdown(rows):
    lines = ["# Component ablation (dev, 8 attempts, oracle holds)", "",
             "| Variant | F1@0.5 | Hand | Foot | Heavy recall (n) | Delta |",
             "| --- | ---: | ---: | ---: | --- | ---: |"]
    for name, r in rows:
        delta = r["delta"]
        heavy = "--" if r["heavy_recall"] is None else f"{r['heavy_recall']:.3f} ({r['heavy_n']})"
        lines.append(f"| {name} | {r['f1@0.5']:.3f} | {r['hand@0.5']:.3f} | "
                     f"{r['foot@0.5']:.3f} | {heavy} | "
                     f"{'--' if delta is None else f'{delta:+.3f}'} |")
    return "\n".join(lines) + "\n"


def latex(rows) -> str:
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{3.2pt}",
             r"\begin{tabular}{lccccc}", r"\toprule",
             r"Variant & $F_1$@0.5 & Hand & Foot & Heavy & $\Delta$ \\",
             r"\midrule"]
    for name, r in rows:
        delta = "--" if r["delta"] is None else f"{r['delta']:+.3f}"
        heavy = "--" if r["heavy_recall"] is None else f"{r['heavy_recall']:.3f}"
        label = r"\textbf{Full}" if name == "Full" else name
        lines.append(f"{label} & {r['f1@0.5']:.3f} & "
                     f"{r['hand@0.5']:.3f} & {r['foot@0.5']:.3f} & {heavy} & {delta} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Component ablation on the development split (8 attempts, oracle holds). "
              r"Each row removes one component from the full model; the test split is not used. "
              r"$\Delta$ is the change in event $F_1$@0.5. Heavy is recall on contacts occluded "
              r"for at least half their duration ($n$ in text).}",
              r"\label{tab:ablation}", r"\end{table}", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--latex", type=Path, help="also write a LaTeX table here")
    args = parser.parse_args()
    benchmark._init("full", False)
    rows = []
    full = None
    for name, overrides in VARIANTS:
        result = run(overrides)
        if full is None:
            full = result["f1@0.5"]
            result["delta"] = None
        else:
            result["delta"] = result["f1@0.5"] - full
        rows.append((name, result))
    text = markdown(rows)
    print(text)
    STORAGE.mkdir(parents=True, exist_ok=True)
    (STORAGE / "ablation_dev.md").write_text(text, encoding="utf-8")
    (STORAGE / "ablation_dev.json").write_text(
        json.dumps({name: r for name, r in rows}, indent=1), encoding="utf-8")
    if args.latex:
        args.latex.parent.mkdir(parents=True, exist_ok=True)
        args.latex.write_text(latex(rows), encoding="utf-8")
        print("wrote", args.latex)


if __name__ == "__main__":
    main()
