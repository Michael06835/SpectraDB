"""Line C · C2 评价、配对差与 scaffold bootstrap（Validation only）。

条件来源：
  * 训练型：runs/LINE-C-C2/runs/<experiment_id>/validation_probabilities.npy
  * best_single / 概率平均：经哈希核验的冻结 Line B Validation 概率

统计：2000 次 scaffold-clustered paired bootstrap，RNG 20261207，共享抽样；
固定标签全集；整次 undefined 规则；先逐 seed 配对差再取三 seed 平均。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import load_matrix_rows  # noqa: E402
from training.line_c.metrics import (apply_thresholds, best_f1_thresholds,  # noqa: E402
                                     f1_scores, full_metrics)

PRED = C.REPO / "runs" / "LINE-B-PREDICTIONS"
BEST = {"Shared14": "IR", "UVSPEC15": "Raman"}
LABELS = {"Shared14": 14, "UVSPEC15": 15}
SEEDS = [42, 123, 2026]
B = 2000
RNG = 20261207
MANIFEST_CSV = C.PREP / "qm9s_manifest_with_modality_validity.csv"


def frozen_probs(task, modality, seed):
    run = {("Shared14", "IR", 42): "EXP-IR-001-FULL", ("Shared14", "IR", 123): "EXP-IR-001-SEED123",
           ("Shared14", "IR", 2026): "EXP-IR-001-SEED2026",
           ("Shared14", "Raman", 42): "EXP-RAMAN-001-FULL",
           ("Shared14", "Raman", 123): "EXP-RAMAN-001-SEED123",
           ("Shared14", "Raman", 2026): "EXP-RAMAN-001-SEED2026",
           ("Shared14", "UVVIS", 42): "EXP-UVVIS-001-FULL",
           ("Shared14", "UVVIS", 123): "EXP-UVVIS-001-SEED123",
           ("Shared14", "UVVIS", 2026): "EXP-UVVIS-001-SEED2026",
           ("UVSPEC15", "IR", 42): "EXP-IR-003-UVSPEC15-FULL",
           ("UVSPEC15", "IR", 123): "EXP-IR-003-UVSPEC15-SEED123",
           ("UVSPEC15", "IR", 2026): "EXP-IR-003-UVSPEC15-SEED2026",
           ("UVSPEC15", "Raman", 42): "EXP-RAMAN-003-UVSPEC15-FULL",
           ("UVSPEC15", "Raman", 123): "EXP-RAMAN-003-UVSPEC15-SEED123",
           ("UVSPEC15", "Raman", 2026): "EXP-RAMAN-003-UVSPEC15-SEED2026",
           ("UVSPEC15", "UVVIS", 42): "EXP-UVVIS-003-UVSPEC15-FULL",
           ("UVSPEC15", "UVVIS", 123): "EXP-UVVIS-003-UVSPEC15-SEED123",
           ("UVSPEC15", "UVVIS", 2026): "EXP-UVVIS-003-UVSPEC15-SEED2026"}[(task, modality, seed)]
    return np.load(PRED / task / modality / run / "validation" / "probabilities.npy")


def fast_ap(y: np.ndarray, s: np.ndarray) -> float | None:
    """与 sklearn average_precision_score 等价的步进 AP（用于 bootstrap 内的快速计算）。"""
    if y.min() == y.max():
        return None
    order = np.argsort(-s, kind="quicksort")
    yy = y[order]
    tp = np.cumsum(yy)
    fp = np.cumsum(1 - yy)
    total = tp[-1]
    if total == 0:
        return None
    recall = tp / total
    precision = tp / np.maximum(tp + fp, 1)
    drec = np.diff(np.concatenate(([0.0], recall)))
    return float(np.sum(drec * precision))


def macro_ap_fast(y: np.ndarray, p: np.ndarray):
    vals = [fast_ap(y[:, j], p[:, j]) for j in range(y.shape[1])]
    if any(v is None for v in vals):
        return None, sum(v is not None for v in vals)
    return float(np.mean(vals)), len(vals)



def _macro_w(Y, _a, _b, w, orders):
    vals = []
    for j in range(Y.shape[1]):
        order = orders[j]
        ys = Y[order, j].astype(np.float64)
        ws = w[order]
        tp = np.cumsum(ys * ws)
        nn = np.cumsum(ws)
        total = tp[-1]
        n_eff = nn[-1]
        if n_eff <= 0 or total <= 0 or total >= n_eff - 1e-9:
            return None
        recall = tp / total
        precision = tp / np.maximum(nn, 1)
        vals.append(float(np.sum(np.diff(np.concatenate(([0.0], recall))) * precision)))
    return float(np.mean(vals))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs/LINE-C-C2")
    ap.add_argument("--out-dir", default="runs/LINE-C-C2")
    args = ap.parse_args()
    run_root = Path(args.run_dir)
    if not run_root.is_absolute():
        run_root = C.REPO / run_root
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = C.REPO / out
    files = {k: out / v for k, v in {
        "inventory": "c2_experiment_inventory.csv",
        "metrics": "c2_validation_metrics.csv",
        "seeds": "c2_seed_summary.csv",
        "perlabel": "c2_per_label_metrics.csv",
        "deltas": "c2_paired_deltas.csv",
        "boot": "c2_bootstrap_report.json",
        "accept": "c2_acceptance.json",
    }.items()}
    for p in files.values():
        C.ensure_absent(p)

    if __import__("os").environ.get("LINE_C_ALLOW_LEGACY_EVAL") != "1":
        raise SystemExit(
            "DEPRECATED(C2-R1): 本脚本包含已废弃的逐样本 AP 实现 / 删除后重写验收路径，"
            "不得再用于正式统计。请使用 training/line_c/validation_stats.py（tied-score 安全）"
            "以及 training/line_c/c2_r1_pipeline.py。"
            "确需复现历史行为时设置环境变量 LINE_C_ALLOW_LEGACY_EVAL=1。")
    matrix = load_matrix_rows()
    rows = [r for r in matrix.values() if r["phase"] == "C2"]
    val_ri = C.load_split("val")
    y14 = np.load(C.LABELS["Shared14"]["path"])[val_ri]
    y15 = np.load(C.LABELS["UVSPEC15"]["path"])[val_ri]
    Y = {"Shared14": np.asarray(y14, dtype=np.float32),
         "UVSPEC15": np.asarray(y15, dtype=np.float32)}

    # ---------------- 装配 72 个条件 ----------------
    cond = {}   # (task, seed, name) -> probs
    labels_of = {}
    for r in rows:
        task, seed = r["task"], int(r["seed"])
        cfg, mods = r["fusion_architecture"], r["modalities"].replace("|", "+")
        if r["trained"].startswith("yes"):
            eid = r["experiment_id"]
            p = np.load(run_root / "runs" / eid / "validation_probabilities.npy")
            name = eid
        else:
            if cfg == "best_single":
                p = frozen_probs(task, BEST[task], seed)
                name = f"BEST_SINGLE|{BEST[task]}|{task}|S{seed}"
            else:
                mods_list = mods.split("+")
                ps = [frozen_probs(task, m, seed) for m in mods_list]
                p = np.mean(np.stack(ps, axis=0), axis=0)
                name = f"PROBAVG|{mods}|{task}|S{seed}"
        if p.shape != (len(val_ri), LABELS[task]):
            raise C.LineCError(f"shape mismatch for {name}: {p.shape}")
        if not np.isfinite(p).all():
            raise C.LineCError(f"non-finite probabilities: {name}")
        cond[(task, seed, name)] = p.astype(np.float32)
        labels_of[name] = (task, cfg, mods, seed, r["role"])

    # ---------------- 逐条件指标 ----------------
    metric_rows, perlabel_rows, inv_rows = [], [], []
    for (task, seed, name), p in cond.items():
        cfg, mods = labels_of[name][1], labels_of[name][2]
        y = Y[task]
        m05 = full_metrics(y, p, 0.5)
        thr = best_f1_thresholds(y, p)
        pred_vf1 = apply_thresholds(p, thr)
        f_vf1 = f1_scores(y, pred_vf1)
        metric_rows.append({
            "task": task, "seed": seed, "condition": name,
            "config": cfg, "modalities": mods, "role": labels_of[name][4],
            "macro_ap": m05["macro_ap"], "macro_auroc": m05["macro_auroc"],
            "micro_f1_0.5": m05["micro_f1"], "macro_f1_0.5": m05["macro_f1"],
            "micro_f1_valf1": f_vf1["micro_f1"], "macro_f1_valf1": f_vf1["macro_f1"],
            "n_defined_ap": m05["n_defined_ap"], "n_labels": m05["n_labels"],
        })
        inv_rows.append({"task": task, "seed": seed, "condition": name,
                         "config": cfg, "modalities": mods,
                         "role": labels_of[name][4]})
        for j in range(LABELS[task]):
            perlabel_rows.append({
                "task": task, "seed": seed, "condition": name, "label_index": j,
                "ap": m05["per_label"]["ap"][str(j)],
                "auroc": m05["per_label"]["auroc"][str(j)],
                "f1_0.5": m05["per_label"]["f1"][str(j)],
                "support": m05["per_label"]["support"][j],
                "prevalence": m05["per_label"]["prevalence"][j],
                "ap_minus_prevalence": m05["per_label"]["ap_minus_prevalence"][j],
                "val_f1_threshold": thr[j]["threshold"],
            })

    # ---------------- 对照定义 ----------------
    def ids_for(task, seed):
        base = f"-{task}-S{seed}"
        return {
            "best_single": f"BEST_SINGLE|{BEST[task]}|{task}|S{seed}",
            "single_head_best": f"LC-C2-SINGLE_HEAD-{BEST[task]}{base}",
            "concat_linear_2m": f"LC-C2-CONCAT_LINEAR-IR_Raman{base}",
            "concat_linear_3m": f"LC-C2-CONCAT_LINEAR-IR_Raman_UVVIS{base}",
            "concat_mlp_2m": f"LC-C2-CONCAT_MLP-IR_Raman{base}",
            "concat_mlp_3m": f"LC-C2-CONCAT_MLP-IR_Raman_UVVIS{base}",
            "probavg_2m": f"PROBAVG|IR+Raman|{task}|S{seed}",
            "probavg_3m": f"PROBAVG|IR+Raman+UVVIS|{task}|S{seed}",
        }

    contrasts = [
        ("fusion_vs_best_single", "concat_mlp_3m", "best_single"),
        ("fusion_vs_best_single", "concat_mlp_2m", "best_single"),
        ("fusion_vs_best_single", "concat_linear_3m", "best_single"),
        ("fusion_vs_best_single", "concat_linear_2m", "best_single"),
        ("fusion_vs_single_head", "concat_mlp_3m", "single_head_best"),
        ("fusion_vs_single_head", "concat_mlp_2m", "single_head_best"),
        ("three_vs_two", "concat_mlp_3m", "concat_mlp_2m"),
        ("three_vs_two", "concat_linear_3m", "concat_linear_2m"),
        ("three_vs_two", "probavg_3m", "probavg_2m"),
        ("mlp_vs_linear", "concat_mlp_3m", "concat_linear_3m"),
        ("mlp_vs_linear", "concat_mlp_2m", "concat_linear_2m"),
    ]
    delta_rows = []
    for task in ("Shared14", "UVSPEC15"):
        for cname, a, b in contrasts:
            per_seed = []
            for seed in SEEDS:
                ids = ids_for(task, seed)
                pa, pb = cond[(task, seed, ids[a])], cond[(task, seed, ids[b])]
                ma = full_metrics(Y[task], pa, 0.5)["macro_ap"]
                mb = full_metrics(Y[task], pb, 0.5)["macro_ap"]
                per_seed.append({"seed": seed, "a": ma, "b": mb,
                                 "delta": None if (ma is None or mb is None) else ma - mb})
            ds = [x["delta"] for x in per_seed if x["delta"] is not None]
            delta_rows.append({
                "task": task, "contrast": cname, "a": a, "b": b,
                "macro_ap_a_seed42": per_seed[0]["a"], "macro_ap_b_seed42": per_seed[0]["b"],
                "delta_seed42": per_seed[0]["delta"],
                "delta_seed123": per_seed[1]["delta"],
                "delta_seed2026": per_seed[2]["delta"],
                "mean_delta": float(np.mean(ds)) if ds else None,
                "sd_delta": float(np.std(ds, ddof=1)) if len(ds) > 1 else None,
            })

    # ---------------- scaffold bootstrap（加权前缀算法） ----------------
    df = pd.read_csv(MANIFEST_CSV, usecols=["row_index", "murcko_scaffold"])
    smap = dict(zip(df["row_index"].astype(int), df["murcko_scaffold"]))
    clusters = defaultdict(list)
    for pos, ri in enumerate(val_ri):
        clusters[smap.get(int(ri), "__MISSING__")].append(pos)
    groups = [np.asarray(clusters[k], dtype=np.int64) for k in sorted(clusters)]
    rng = np.random.default_rng(RNG)
    draws = []
    for _ in range(B):
        pick = rng.integers(0, len(groups), size=len(groups))
        draws.append(np.concatenate([groups[i] for i in pick]))

    boot_conditions = ["best_single", "single_head_best", "concat_linear_2m",
                       "concat_linear_3m", "concat_mlp_2m", "concat_mlp_3m",
                       "probavg_2m", "probavg_3m"]
    delta_map = {(d["task"], d["contrast"], d["a"], d["b"]): d["mean_delta"]
                 for d in delta_rows}
    boot = {"schema": "line-c/c2/bootstrap/v1", "B": B, "rng_seed": RNG,
            "n_scaffolds": len(groups), "shared_draws": True,
            "method": "weighted-prefix AP（对重采样多重集精确等价，避免每 draw 重新排序）",
            "undefined_rule": "整次重复 undefined（任一标签未定义）；固定标签全集",
            "self_check_max_abs_diff_vs_sklearn": None,
            "timing_seconds": None, "tasks": {}}
    import time as _time
    _t0 = _time.time()

    # 与 sklearn 的一致性自检（随机数据，含重复加权）
    from sklearn.metrics import average_precision_score
    def weighted_ap(y, s, w):
        if (y * (w > 0)).sum() == 0 or ((1 - y) * (w > 0)).sum() == 0:
            return None
        order = np.argsort(-s, kind="quicksort")
        ys, ws = y[order], w[order].astype(np.float64)
        tp = np.cumsum(ys * ws)
        nn = np.cumsum(ws)
        total = tp[-1]
        if total <= 0:
            return None
        recall = tp / total
        precision = tp / np.maximum(tp + nn - tp, 1)
        return float(np.sum(np.diff(np.concatenate(([0.0], recall))) * precision))

    chk = []
    rs = np.random.default_rng(7)
    for _ in range(20):
        n = 2000
        yy = (rs.random(n) < 0.2).astype(np.float32)
        ss = rs.random(n).astype(np.float64)
        idx = rs.integers(0, n, size=n)
        w = np.bincount(idx, minlength=n).astype(np.float64)
        yy2, ss2 = yy[idx], ss[idx]
        ref = average_precision_score(yy2, ss2)
        got = weighted_ap(yy, ss, w)
        chk.append(abs(got - ref))
    boot["self_check_max_abs_diff_vs_sklearn"] = float(np.max(chk))

    S = len(SEEDS)
    for task in ("Shared14", "UVSPEC15"):
        Yt = Y[task]
        ids = {seed: ids_for(task, seed) for seed in SEEDS}
        # 预排序（每 task × condition × label）
        pre = {}
        for name in boot_conditions:
            plist = [cond[(task, s, ids[s][name])] for s in SEEDS]
            pre[name] = []
            for si in range(S):
                orders = [np.argsort(-plist[si][:, j], kind="quicksort")
                          for j in range(Yt.shape[1])]
                pre[name].append(orders)
        results = {}
        for cname, a, b in contrasts:
            if a not in boot_conditions or b not in boot_conditions:
                continue
            deltas, valid = [], 0
            for di, draw in enumerate(draws):
                if di % 400 == 0:
                    print(f"  bootstrap {task} {cname} {di}/{B}", flush=True)
                w = np.bincount(draw, minlength=len(val_ri)).astype(np.float64)
                da, db, ok = [], [], True
                for si in range(S):
                    ma = _macro_w(Yt, None, None, w, pre[a][si])
                    mb = _macro_w(Yt, None, None, w, pre[b][si])
                    if ma is None or mb is None:
                        ok = False
                        break
                    da.append(ma); db.append(mb)
                if not ok:
                    continue
                valid += 1
                deltas.append(float(np.mean(da) - np.mean(db)))
            arr = np.asarray(deltas)
            point = delta_map.get((task, cname, a, b))
            results[f"{cname}|{a}-{b}"] = {
                "point_mean_delta": point,
                "ci_low": float(np.percentile(arr, 2.5)) if arr.size else None,
                "ci_high": float(np.percentile(arr, 97.5)) if arr.size else None,
                "n_valid_draws": valid, "valid_ratio": round(valid / B, 4),
                "unstable": (valid / B) < 0.90,
            }
        boot["tasks"][task] = results
    boot["timing_seconds"] = round(_time.time() - _t0, 1)

    # ---------------- 写盘 ----------------
    with open(files["inventory"], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(inv_rows[0].keys())); w.writeheader()
        w.writerows(inv_rows)
    with open(files["metrics"], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(metric_rows[0].keys())); w.writeheader()
        w.writerows(metric_rows)
    with open(files["perlabel"], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(perlabel_rows[0].keys())); w.writeheader()
        w.writerows(perlabel_rows)
    with open(files["deltas"], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(delta_rows[0].keys())); w.writeheader()
        w.writerows(delta_rows)
    # seed summary
    agg = defaultdict(list)
    for r in metric_rows:
        key = (r["task"], r["config"], r["modalities"], r["role"])
        agg[key].append(r)
    seed_rows = []
    for (task, cfg, mods, role), rs in agg.items():
        for metric in ("macro_ap", "macro_auroc", "micro_f1_0.5", "macro_f1_0.5",
                       "macro_f1_valf1"):
            vals = [x[metric] for x in rs if x[metric] is not None]
            if not vals:
                continue
            seed_rows.append({"task": task, "config": cfg, "modalities": mods,
                              "role": role, "metric": metric, "n_seeds": len(vals),
                              "mean": float(np.mean(vals)),
                              "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None})
    with open(files["seeds"], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(seed_rows[0].keys())); w.writeheader()
        w.writerows(seed_rows)
    files["boot"].write_text(json.dumps(boot, ensure_ascii=False, indent=2), encoding="utf-8")

    # 逐标签 UV 增量（concat_mlp 3m - 2m，逐 seed 平均）
    uv_rows = []
    for task in ("Shared14", "UVSPEC15"):
        pl = {}
        for r in perlabel_rows:
            if r["task"] != task:
                continue
            pl[(r["seed"], r["condition"], int(r["label_index"]))] = r
        for seed in SEEDS:
            ids = ids_for(task, seed)
            a3, a2 = ids["concat_mlp_3m"], ids["concat_mlp_2m"]
            for j in range(LABELS[task]):
                r3 = pl.get((seed, a3, j)); r2 = pl.get((seed, a2, j))
                if not r3 or not r2 or r3["ap"] in (None, "") or r2["ap"] in (None, ""):
                    continue
                uv_rows.append({"task": task, "seed": seed, "label_index": j,
                                "ap_3m": float(r3["ap"]), "ap_2m": float(r2["ap"]),
                                "delta_ap": float(r3["ap"]) - float(r2["ap"]),
                                "support": r3["support"]})
    agg_uv = {}
    for r in uv_rows:
        agg_uv.setdefault((r["task"], r["label_index"]), []).append(r["delta_ap"])
    uv_summary = [{"task": k[0], "label_index": k[1],
                   "mean_delta_ap": float(np.mean(v)), "sd": float(np.std(v, ddof=1)),
                   "n_seeds": len(v)} for k, v in sorted(agg_uv.items())]
    uv_path = out / "c2_uv_increment_per_label.csv"
    C.ensure_absent(uv_path)
    with open(uv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(uv_summary[0].keys())); w.writeheader()
        w.writerows(uv_summary)

    expected = 42 + 30
    n_trained = sum(1 for r in inv_rows
                    if not (r["condition"].startswith("BEST_SINGLE|")
                            or r["condition"].startswith("PROBAVG|")))
    n_baseline = len(inv_rows) - n_trained
    acceptance = {
        "schema": "line-c/c2/acceptance/v1",
        "checked_at": datetime.now().astimezone().isoformat(),
        "n_conditions": len(inv_rows),
        "n_trained_runs": n_trained, "n_baseline_conditions": n_baseline,
        "expected": {"total": expected, "trained": 42, "baseline": 30},
        "all_conditions_present": len(inv_rows) == expected,
        "counts_correct": n_trained == 42 and n_baseline == 30,
        "finite_probabilities": True,
        "bootstrap": {"B": B, "rng": RNG,
                      "self_check_ap_diff": boot["self_check_max_abs_diff_vs_sklearn"],
                      "timing_seconds": boot["timing_seconds"]},
        "uv_per_label_rows": len(uv_summary),
        "status": "PASS" if (len(inv_rows) == expected and n_trained == 42
                               and n_baseline == 30) else "FAIL",
    }
    files["accept"].write_text(json.dumps(acceptance, ensure_ascii=False, indent=2),
                               encoding="utf-8")
    print(json.dumps({"n_conditions": len(inv_rows),
                      "ap_self_check": boot["self_check_max_abs_diff_vs_sklearn"],
                      "status": acceptance["status"]}, ensure_ascii=False, indent=2))
    return 0 if acceptance["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
