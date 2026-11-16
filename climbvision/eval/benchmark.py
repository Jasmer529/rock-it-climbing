"""Benchmark the ClimbVision pipeline on The Way Up.

  python climbvision/eval/benchmark.py              # oracle holds + auto holds, default params
  python climbvision/eval/benchmark.py --tune       # grid search on dev, report test with best params
  python climbvision/eval/benchmark.py --cv         # Params() defaults, i.e. the tune_cv.py choice
  python climbvision/eval/benchmark.py --model lite

Settings
  oracle : the dataset's hold boxes are given; measures contact detection alone.
  auto   : holds are discovered from the video like in the app; discovered holds
           are mapped to annotated ids by "centre inside the (25 % enlarged) box".
Outputs go to climbvision/storage/way_up/report_<model>[_tuned].{json,md} and are
also served to the app's Benchmark page.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from server import analysis, pose as pose_mod, wall  # noqa: E402
from eval import dataset, scoring  # noqa: E402

STORAGE = HERE.parent / "storage" / "way_up"
FRAME_MS = 40  # annotations are 25 fps
GRID = {
    "still_speed": [0.35, 0.55, 0.8],
    "min_still_ms": [240, 400, 700],
    "bridge_ms": [1500, 4000, 8000],
    "hold_margin": [0.15, 0.25, 0.4],
    "min_visibility": [0.05, 0.1, 0.2, 0.35],
}


def load_attempt(pid, route, model):
    data = pose_mod.load(STORAGE / f"pose_{model}" / f"{pid}_{route}.npz")
    truth, skipped = dataset.contacts(pid, route)
    truth = [{**e, "start_ms": e["start"] * FRAME_MS, "end_ms": e["end"] * FRAME_MS} for e in truth]
    return {"pid": pid, "route": route, "pose": data["pose"], "time_ms": data["time_ms"], "truth": truth,
            "skipped": skipped, "boxes": dataset.holds(pid, route), "H": dataset.homography(pid, route)}


def blobs_for(pid, route):
    # v2 includes large but compact volumes; the earlier cache discarded them.
    cache = STORAGE / "wall" / f"{pid}_{route}_v2.json"
    if cache.exists():
        return json.loads(cache.read_text())
    import cv2
    image_path = STORAGE / "wall" / f"{pid}_{route}.jpg"
    image = cv2.imread(str(image_path)) if image_path.exists() else None
    if image is None:
        image = wall.wall_image(dataset.DATASET / pid / f"{route}.mp4")
        image_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(image_path), image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    cache.parent.mkdir(parents=True, exist_ok=True)
    blobs = wall.hold_blobs(image)
    cache.write_text(json.dumps(blobs))
    return blobs


def map_auto_holds(found, boxes, grow=0.25):
    """discovered hold id -> annotated hold id (one-to-one, nearest centre wins)."""
    pairs = []
    for f in found:
        for b in boxes:
            gx, gy = b["w"] * grow + 6, b["h"] * grow + 6
            if b["x"] - gx <= f["cx"] <= b["x"] + b["w"] + gx and b["y"] - gy <= f["cy"] <= b["y"] + b["h"] + gy:
                d = np.hypot(f["cx"] - (b["x"] + b["w"] / 2), f["cy"] - (b["y"] + b["h"] / 2))
                pairs.append((d, f["id"], b["id"]))
    mapping, used = {}, set()
    for _, fid, bid in sorted(pairs):
        if fid not in mapping and bid not in used:
            mapping[fid] = bid
            used.add(bid)
    return mapping


def run_attempt(att, params, mode, blobs=None):
    boxes = att["boxes"] if mode == "oracle" else None
    res = analysis.analyse(att["pose"], att["time_ms"], params, boxes=boxes, blobs=blobs,
                           wall_image=att.get("wall_image") if mode == "auto" else None,
                           instances=att.get("instances") if mode == "auto" else None)
    pred = res.contacts
    extra = {}
    if mode == "auto":
        mapping = map_auto_holds(res.holds, att["boxes"])
        pred = [{**c, "hold": mapping.get(c["hold"], 10_000 + c["hold"])} for c in pred]
        used = {e["hold"] for e in att["truth"]}
        feet = {b["id"] for b in att["boxes"] if b["foothold"]} & used
        found = set(mapping.values())
        extra = {"auto_holds": len(res.holds), "auto_precision": len(mapping) / max(1, len(res.holds)),
                 "used_hold_recall": len(found & used) / max(1, len(used)),
                 "foothold_recall": len(found & feet) / max(1, len(feet)) if feet else None}
    return res, pred, extra


def score_attempt(att, res, pred, extra):
    truth = att["truth"]
    row = {"pid": att["pid"], "route": att["route"], "split": dataset.split(att["pid"]),
           "n_truth": len(truth), "n_pred": len(pred), **extra}
    for th in scoring.THRESHOLDS:
        row[f"f1@{th}"] = scoring.event_scores(pred, truth, th)
    for group in ("hand", "foot"):
        row[f"{group}@0.5"] = scoring.event_scores([e for e in pred if e["limb"].endswith(group)],
                                                   [e for e in truth if e["limb"].endswith(group)], 0.5)
    row["boundary"] = scoring.boundary_errors(pred, truth)
    row["frame"] = scoring.frame_scores(pred, truth)
    row["hold_set"] = scoring.set_scores({e["hold"] for e in pred}, {e["hold"] for e in truth})
    row["hand_hold_set"] = scoring.set_scores({e["hold"] for e in pred if e["limb"].endswith("hand")},
                                              {e["hold"] for e in truth if e["limb"].endswith("hand")})
    row["sequence_ned"] = scoring.ned(scoring.hold_sequence(pred), scoring.hold_sequence(truth))
    # occlusion-stratified recall
    hits = {j for _, j, _ in scoring.match(pred, truth, 0.5)}
    row["occluded"] = {k: [sum(1 for j, e in enumerate(truth) if sel(e) and j in hits), sum(1 for e in truth if sel(e))]
                       for k, sel in (("heavy", lambda e: e["occluded"] >= 0.5), ("light", lambda e: e["occluded"] < 0.5))}
    proj = wall.Projection(att["H"]) if att["H"] else wall.Projection(px_per_cm=res.scale / 50)
    torso_cm = proj.to_cm(np.nan_to_num(res.torso, nan=np.nan))
    row["metrics_pred"] = analysis.metrics(pred, torso_cm, res.time_ms)
    row["metrics_truth"] = analysis.metrics(truth, torso_cm, res.time_ms)
    # Pose-only metrics do not depend on contacts; agreement on them would only measure
    # how the climb window differs. Report them once, over the annotated window.
    for k in ("torso_path_m", "vertical_gain_m", "path_straightness"):
        if k in row["metrics_truth"]:
            row["metrics_pred"][k] = row["metrics_truth"][k]
    return row


def summarise(rows):
    out = {}
    for name, subset in (("all", rows), ("dev", [r for r in rows if r["split"] == "dev"]),
                         ("test", [r for r in rows if r["split"] == "test"])):
        if not subset:
            continue
        s = {"attempts": len(subset)}
        for key in [f"f1@{th}" for th in scoring.THRESHOLDS] + ["hand@0.5", "foot@0.5", "frame", "hold_set", "hand_hold_set"]:
            tp = sum(r[key]["tp"] for r in subset)
            fp = sum(r[key]["fp"] for r in subset)
            fn = sum(r[key]["fn"] for r in subset)
            s[key] = scoring.prf(tp, fp, fn)
        s["macro_f1@0.5"] = float(np.mean([r["f1@0.5"]["f1"] for r in subset]))
        s["hold_agreement"] = float(np.mean([r["frame"]["hold_agreement"] for r in subset]))
        s["jaccard"] = float(np.mean([r["hold_set"]["jaccard"] for r in subset]))
        s["sequence_ned"] = float(np.mean([r["sequence_ned"] for r in subset]))
        for k in ("start_mae_ms", "end_mae_ms", "start_bias_ms", "end_bias_ms"):
            vals = [r["boundary"][k] for r in subset if r["boundary"][k] is not None]
            s[k] = float(np.mean(vals)) if vals else None
        for k in ("heavy", "light"):
            hit = sum(r["occluded"][k][0] for r in subset)
            tot = sum(r["occluded"][k][1] for r in subset)
            s[f"recall_occluded_{k}"] = [hit / tot if tot else None, tot]
        for k in ("auto_holds", "auto_precision", "used_hold_recall", "foothold_recall"):
            vals = [r[k] for r in subset if r.get(k) is not None]
            if vals:
                s[k] = float(np.mean(vals))
        out[name] = s
    keys = sorted({k for r in rows for k in r["metrics_truth"]} - {"torso_path_m", "vertical_gain_m", "path_straightness"})
    agree = {}
    for k in keys:
        x = [r["metrics_truth"].get(k, np.nan) for r in rows]
        y = [r["metrics_pred"].get(k, np.nan) for r in rows]
        agree[k] = {"icc": scoring.icc_a1(x, y), "spearman": scoring.spearman(x, y),
                    "mae": float(np.nanmean(np.abs(np.array(x, float) - np.array(y, float)))),
                    "truth_mean": float(np.nanmean(x)), "pred_mean": float(np.nanmean(y))}
    out["metric_agreement"] = agree
    people = dataset.participants()
    validity = {}
    for route in ("green", "orange"):
        sub = [r for r in rows if r["route"] == route]
        exp = [people.get(r["pid"].rstrip("ab").lstrip("p"), {}).get("experience") for r in sub]
        fam = [people.get(r["pid"].rstrip("ab").lstrip("p"), {}).get("familiarity") for r in sub]
        exp = [np.nan if v is None else v for v in exp]
        fam = [np.nan if v is None else v for v in fam]
        validity[route] = {}
        for k in ("repeat_hand_contacts", "pause_time_s", "climb_time_s", "path_straightness"):
            for src in ("truth", "pred"):
                vals = [r[f"metrics_{src}"].get(k, np.nan) for r in sub]
                validity[route][f"{k}:{src}"] = {"experience": scoring.spearman(exp, vals),
                                                 "familiarity": scoring.spearman(fam, vals), "n": len(sub)}
    out["construct_validity"] = validity
    return out


_ATTEMPTS = None


def _init(model, with_blobs):
    global _ATTEMPTS
    _ATTEMPTS = []
    for pid, route in dataset.attempts():
        att = load_attempt(pid, route, model)
        att["blobs"] = blobs_for(pid, route) if with_blobs else None
        if with_blobs:
            import cv2
            att["wall_image"] = cv2.imread(str(STORAGE / "wall" / f"{pid}_{route}.jpg"))
        _ATTEMPTS.append(att)


def _grid_job(values):
    params = analysis.Params(**{"hand_still_speed": None, **values})  # this grid predates per-limb limits
    tp = fp = fn = 0
    for att in _ATTEMPTS:
        if dataset.split(att["pid"]) != "dev":
            continue
        _, pred, _ = run_attempt(att, params, "oracle")
        s = scoring.event_scores(pred, att["truth"], 0.5)
        tp, fp, fn = tp + s["tp"], fp + s["fp"], fn + s["fn"]
    return values, scoring.prf(tp, fp, fn)["f1"]


def tune(model, workers):
    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(model, False)) as pool:
        results = list(pool.map(_grid_job, combos, chunksize=8))
    results.sort(key=lambda r: -r[1])
    return results


def evaluate(model, params, attempts_data):
    report = {}
    for mode in ("oracle", "auto"):
        rows = []
        for att in attempts_data:
            res, pred, extra = run_attempt(att, params, mode, att["blobs"] if mode == "auto" else None)
            rows.append(score_attempt(att, res, pred, extra))
        report[mode] = {"summary": summarise(rows), "attempts": rows}
    return report


def markdown(report, meta):
    def f(v, d=3):
        return "–" if v is None else f"{v:.{d}f}"
    lines = [f"# ClimbVision × The Way Up ({meta['model']}, {meta['label']})", "",
             f"- 生成 {meta['generated']}；dev = {sorted(dataset.DEV)}，其余为 test",
             f"- 参数：`{json.dumps(meta['params'])}`", ""]
    if meta.get("hold_model"):
        lines.insert(-1, f"- 岩点实例权重：`{meta['hold_model']}`（{meta.get('hold_mode')}，置信度 {meta.get('hold_confidence')}）")
    for mode, title in (("oracle", "设置 A：给定岩点（只测接触检测）"), ("auto", "设置 B：自动岩点（端到端）")):
        lines += [f"## {title}", "", "| split | F1@0 | F1@0.3 | F1@0.5 | 手 F1@0.5 | 脚 F1@0.5 | 帧级 P / R | 岩点集合 F1 | 序列 NED |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for split in ("dev", "test", "all"):
            s = report[mode]["summary"].get(split)
            if not s:
                continue
            lines.append(f"| {split} | {f(s['f1@0.0']['f1'])} | {f(s['f1@0.3']['f1'])} | **{f(s['f1@0.5']['f1'])}** | "
                         f"{f(s['hand@0.5']['f1'])} | {f(s['foot@0.5']['f1'])} | {f(s['frame']['precision'], 2)} / {f(s['frame']['recall'], 2)} | "
                         f"{f(s['hold_set']['f1'])} | {f(s['sequence_ned'])} |")
        t = report[mode]["summary"]["test"]
        lines += ["", f"- test 遮挡 ≥50% 召回 {f(t['recall_occluded_heavy'][0])}（n={t['recall_occluded_heavy'][1]}），"
                      f"其余 {f(t['recall_occluded_light'][0])}（n={t['recall_occluded_light'][1]}）",
                  f"- 边界：起点 MAE {f(t['start_mae_ms'], 0)} ms（偏差 {f(t['start_bias_ms'], 0)}），终点 MAE {f(t['end_mae_ms'], 0)} ms（偏差 {f(t['end_bias_ms'], 0)}）"]
        if "auto_holds" in t:
            lines.append(f"- 自动岩点：每次 {f(t['auto_holds'], 1)} 个，精度 {f(t['auto_precision'])}，被用岩点召回 {f(t['used_hold_recall'])}，脚点召回 {f(t.get('foothold_recall'))}")
        lines.append("")
    lines += ["## 效率指标一致性（设置 A，22 次尝试）", "", "| 指标 | 真值均值 | 自动均值 | ICC(A,1) | Spearman ρ |", "| --- | --- | --- | --- | --- |"]
    for k, v in report["oracle"]["summary"]["metric_agreement"].items():
        lines.append(f"| {k} | {f(v['truth_mean'], 2)} | {f(v['pred_mean'], 2)} | {f(v['icc'])} | {f(v['spearman'])} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="full", choices=sorted(pose_mod.MODELS))
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--cv", action="store_true", help="use Params() defaults (selected by eval/tune_cv.py)")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--hold-model", type=Path, help="trained hold instance weights (see --hold-mode)")
    parser.add_argument("--hold-mode", choices=("fuse", "replace"), default="fuse",
                        help="fuse: keep colour candidates, use high-confidence masks for identity; "
                             "replace: use the model's masks as the hold candidates")
    parser.add_argument("--hold-tag", default=None,
                        help="short label for the report filename, e.g. quick80 or sample300")
    args = parser.parse_args()

    # "untuned" = hand-picked values before any grid search; kept as the ablation baseline
    params = analysis.Params(min_visibility=0.1, still_speed=0.55, hand_still_speed=None, min_still_ms=400, bridge_ms=4000)
    label = "untuned"
    grid_top = None
    if args.tune:
        start = time.time()
        results = tune(args.model, args.workers)
        params = replace(analysis.Params(hand_still_speed=None), **results[0][0])
        label = "tuned"
        grid_top = [{"params": v, "dev_f1@0.5": f1} for v, f1 in results[:15]]
        print(f"grid {len(results)} combos in {time.time() - start:.0f}s; best dev F1@0.5 = {results[0][1]:.3f} {results[0][0]}")
    elif args.cv:
        params = analysis.Params()
        label = "cv"
    _init(args.model, True)
    if args.hold_model:
        if not args.hold_model.is_file():
            parser.error(f"hold model not found: {args.hold_model}")
        import os
        from server import hold_model
        os.environ["CLIMBVISION_HOLD_MODEL"] = str(args.hold_model.resolve())
        confidence = .8 if args.hold_mode == "fuse" else .15
        for att in _ATTEMPTS:
            predicted = hold_model.predict_holds(att["wall_image"], confidence=confidence) or []
            if args.hold_mode == "replace":
                # The model's masks are the candidate set; colour blobs are not used.
                att["blobs"] = predicted
            else:
                att["instances"] = predicted
    report = evaluate(args.model, params, _ATTEMPTS)
    hold_suffix = ""
    if args.hold_model:
        hold_suffix = "_holdfusion" if args.hold_mode == "fuse" else "_holdreplace"
        if args.hold_tag:
            hold_suffix += f"_{args.hold_tag}"
    meta = {"model": args.model, "label": label, "params": params.as_dict(),
            "generated": time.strftime("%Y-%m-%d %H:%M"), "grid_top": grid_top,
            "hold_model": str(args.hold_model.resolve()) if args.hold_model else None,
            "hold_mode": args.hold_mode if args.hold_model else None,
            "hold_confidence": confidence if args.hold_model else None,
            "hold_tag": args.hold_tag}
    stem = STORAGE / f"report_{args.model}{'_tuned' if args.tune else '_cv' if args.cv else ''}{hold_suffix}"
    stem.with_suffix(".json").write_text(json.dumps({"meta": meta, **report}, ensure_ascii=False, indent=1, default=float),
                                         encoding="utf-8")
    stem.with_suffix(".md").write_text(markdown(report, meta), encoding="utf-8")
    for mode in ("oracle", "auto"):
        t = report[mode]["summary"]["test"]
        print(f"{mode:6s} test F1@0.5={t['f1@0.5']['f1']:.3f} hand={t['hand@0.5']['f1']:.3f} foot={t['foot@0.5']['f1']:.3f} "
              f"F1@0={t['f1@0.0']['f1']:.3f} NED={t['sequence_ned']:.3f}")


if __name__ == "__main__":
    main()
