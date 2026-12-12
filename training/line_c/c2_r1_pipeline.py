"""Line C · C2-R1：独立验收补正与全量统计重算（不重训、不访问 Test）。

覆盖：
  1. 42 个训练 run 预测的哈希/形状/对齐/有限性核验；
  2. 30 个零训练条件（best_single、概率平均）的资产生成与核验；
  3. 72 个条件的修正阈值（tied-score 安全）与阈值算法核验；
  4. 全部指标、三 seed 汇总、预登记配对差；
  5. 2,000 次 scaffold bootstrap（分组 AP、共享 draw、draw matrix 落盘、逐标签 CI）；
  6. 敏感性分析（排除 nitro、support-weighted）；
  7. 原结果 vs 修正结果差异表与严格验收。

用法：python training/line_c/c2_r1_pipeline.py --out-dir runs/LINE-C-C2-VERIFY-R1
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c.bootstrap_ap import grouped_ap, grouped_macro_ap  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import load_matrix_rows  # noqa: E402
from training.line_c.metrics import (apply_thresholds, best_f1_thresholds,  # noqa: E402
                                     f1_scores, full_metrics)

C2 = C.REPO / "runs" / "LINE-C-C2"
PRED = C.REPO / "runs" / "LINE-B-PREDICTIONS"
BEST = {"Shared14": "IR", "UVSPEC15": "Raman"}
LABELS = {"Shared14": 14, "UVSPEC15": 15}
SEEDS = [42, 123, 2026]
B = 2000
RNG = 20261207
TOL = 1e-10
FROZEN_RUNS = {
    ("Shared14", "IR", 42): "EXP-IR-001-FULL", ("Shared14", "IR", 123): "EXP-IR-001-SEED123",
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
    ("UVSPEC15", "UVVIS", 2026): "EXP-UVVIS-003-UVSPEC15-SEED2026",
}


def safe(name: str) -> str:
    return name.replace("|", "_").replace("+", "_").replace(" ", "")


def sha(p: Path) -> str:
    return C.sha256_file(p)


def frozen_probs(task, modality, seed):
    d = PRED / task / modality / FROZEN_RUNS[(task, modality, seed)] / "validation"
    return d / "probabilities.npy"


def build_conditions(matrix, val_ri, Y):
    cond, meta = {}, {}
    trained = [r for r in matrix.values()
               if r["phase"] == "C2" and r["trained"].startswith("yes")]
    baseline = [r for r in matrix.values()
                if r["phase"] == "C2" and not r["trained"].startswith("yes")]
    inv = []
    for r in trained:
        eid = r["experiment_id"]
        run = C2 / "runs" / eid
        if not run.exists():
            raise C.LineCError(f"missing run dir: {eid}")
        p_path = run / "validation_probabilities.npy"
        ri_path = run / "validation_row_index.npy"
        y_path = run / "validation_labels.npy"
        p = np.load(p_path)
        ri = np.load(ri_path)
        y = np.load(y_path)
        task, seed = r["task"], int(r["seed"])
        if p.shape != (len(val_ri), LABELS[task]):
            raise C.LineCError(f"{eid}: prob shape {p.shape}")
        if p.dtype != np.float32:
            raise C.LineCError(f"{eid}: prob dtype {p.dtype}")
        if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
            raise C.LineCError(f"{eid}: prob invalid range/finite")
        if not np.array_equal(ri, val_ri):
            raise C.LineCError(f"{eid}: row_index mismatch")
        if not np.array_equal(y, Y[task]):
            raise C.LineCError(f"{eid}: labels mismatch")
        cond[(task, seed, eid)] = p
        meta[(task, seed, eid)] = {"kind": "trained", "config": r["fusion_architecture"],
                                   "modalities": r["modalities"], "role": r["role"],
                                   "probs": str(p_path), "probs_sha256": sha(p_path)}
        inv.append({"condition": eid, "task": task, "seed": seed,
                    "kind": "trained", "config": r["fusion_architecture"],
                    "modalities": r["modalities"], "role": r["role"],
                    "probs_sha256": sha(p_path), "n_rows": int(p.shape[0]),
                    "labels_sha256": sha(y_path), "row_index_sha256": sha(ri_path)})
    for r in baseline:
        task, seed = r["task"], int(r["seed"])
        cfg, mods = r["fusion_architecture"], r["modalities"].replace("|", "+")
        if cfg == "best_single":
            src_mods = [BEST[task]]
            name = f"BEST_SINGLE|{BEST[task]}|{task}|S{seed}"
            kind = "best_single"
        else:
            src_mods = mods.split("+")
            name = f"PROBAVG|{mods}|{task}|S{seed}"
            kind = "prob_average"
        ps, shas = [], []
        for m in src_mods:
            fp = frozen_probs(task, m, seed)
            ps.append(np.load(fp))
            shas.append(sha(fp))
        p = np.mean(np.stack(ps, 0), axis=0).astype(np.float32)
        if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
            raise C.LineCError(f"{name}: invalid probs")
        cond[(task, seed, name)] = p
        meta[(task, seed, name)] = {"kind": kind, "config": cfg, "modalities": mods,
                                    "role": r["role"], "sources": shas}
        inv.append({"condition": name, "task": task, "seed": seed, "kind": kind,
                    "config": cfg, "modalities": mods, "role": r["role"],
                    "probs_sha256": "AVERAGE_OF:" + ",".join(shas),
                    "n_rows": int(p.shape[0]), "labels_sha256": "--",
                    "row_index_sha256": "--"})
    return cond, meta, inv, trained, baseline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C2-VERIFY-R1")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = C.REPO / out
    out.mkdir(parents=True, exist_ok=True)
    outs = {k: out / v for k, v in {
        "accept": "c2_r1_acceptance.json", "inventory": "source_prediction_inventory.csv",
        "thr_inv": "corrected_threshold_inventory.csv",
        "metrics": "c2_r1_validation_metrics.csv", "seeds": "c2_r1_seed_summary.csv",
        "perlabel": "c2_r1_per_label_metrics.csv", "deltas": "c2_r1_paired_deltas.csv",
        "boot": "c2_r1_bootstrap_report.json", "draw": "scaffold_draw_matrix.npy",
        "drawm": "bootstrap_draw_manifest.json", "orig": "original_vs_corrected_metrics.csv",
        "sens": "sensitivity_analysis.csv", "code": "code_provenance.json",
    }.items()}
    for p in outs.values():
        C.ensure_absent(p)

    t0 = time.time()
    matrix = load_matrix_rows()
    val_ri = C.load_split("val")
    Y = {"Shared14": np.asarray(np.load(C.LABELS["Shared14"]["path"])[val_ri], np.float32),
         "UVSPEC15": np.asarray(np.load(C.LABELS["UVSPEC15"]["path"])[val_ri], np.float32)}
    cond, meta, inv, trained_rows, baseline_rows = build_conditions(matrix, val_ri, Y)
    if len(inv) != 72 or len(trained_rows) != 42 or len(baseline_rows) != 30:
        raise C.LineCError(f"condition counts wrong: {len(inv)}/{len(trained_rows)}/{len(baseline_rows)}")

    # ---------------- 30 个基线资产 ----------------
    for (task, seed, name), p in cond.items():
        if meta[(task, seed, name)]["kind"] == "trained":
            continue
        d = out / "conditions" / safe(name)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "validation_probabilities.npy", p.astype(np.float32))
        np.save(d / "validation_row_index.npy", np.asarray(val_ri, dtype=np.int64))
        np.save(d / "validation_labels.npy", Y[task])
        (d / "source_manifest.json").write_text(json.dumps({
            "condition": name, "task": task, "seed": seed,
            "kind": meta[(task, seed, name)]["kind"],
            "average": "probabilities (not logits), equal weights",
            "sources": meta[(task, seed, name)]["sources"],
            "created_at": datetime.now().astimezone().isoformat()}, ensure_ascii=False,
            indent=2), encoding="utf-8")

    # ---------------- 修正阈值（全部 72） ----------------
    thr_assets, thr_rows, thr_checks = {}, [], {"n_checked": 0, "n_verified": 0,
                                                "n_mismatch": 0, "max_abs_diff": 0.0}
    for (task, seed, name), p in cond.items():
        y = Y[task]
        corrected = best_f1_thresholds(y, p)
        thr_assets[(task, seed, name)] = corrected
        n_ok = sum(1 for v in corrected.values() if v.get("verified"))
        thr_checks["n_checked"] += len(corrected)
        thr_checks["n_verified"] += n_ok
        # 原阈值（仅训练 run 有）
        orig_path = C2 / "runs" / name / "thresholds.json"
        orig = None
        orig_f1 = None
        if orig_path.exists():
            orig = json.loads(orig_path.read_text(encoding="utf-8"))["thresholds"]
            pred_o = apply_thresholds(p, {int(k): v for k, v in orig.items()})
            orig_f1 = f1_scores(y, pred_o)["macro_f1"]
        pred_c = apply_thresholds(p, corrected)
        corr_f1 = f1_scores(y, pred_c)["macro_f1"]
        diff = None if orig_f1 is None else corr_f1 - orig_f1
        thr_rows.append({"condition": name, "task": task, "seed": seed,
                         "kind": meta[(task, seed, name)]["kind"],
                         "has_original": orig is not None,
                         "original_macro_f1": orig_f1, "corrected_macro_f1": corr_f1,
                         "delta": diff, "n_thresholds": len(corrected),
                         "n_verified": n_ok,
                         "probs_sha256": (meta[(task, seed, name)].get("probs_sha256")
                                          or "AVERAGE")})
        d = out / "corrected_thresholds"
        d.mkdir(exist_ok=True)
        (d / f"{safe(name)}.json").write_text(json.dumps({
            "condition": name, "task": task, "seed": seed,
            "algorithm": "grouped_unique_scores_v2",
            "thresholds": {str(k): v for k, v in corrected.items()},
            "original_thresholds_available": orig is not None,
            "original_macro_f1": orig_f1, "corrected_macro_f1": corr_f1,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- 指标 ----------------
    metric_rows, perlabel_rows = [], []
    for (task, seed, name), p in cond.items():
        y = Y[task]
        m05 = full_metrics(y, p, 0.5)
        corrected = thr_assets[(task, seed, name)]
        pred = apply_thresholds(p, corrected)
        f_vf1 = f1_scores(y, pred)
        m = meta[(task, seed, name)]
        metric_rows.append({
            "condition": name, "task": task, "seed": seed, "kind": m["kind"],
            "config": m["config"], "modalities": m["modalities"], "role": m["role"],
            "macro_ap": m05["macro_ap"], "macro_auroc": m05["macro_auroc"],
            "micro_f1_0.5": m05["micro_f1"], "macro_f1_0.5": m05["macro_f1"],
            "micro_f1_valf1": f_vf1["micro_f1"],
            "macro_f1_valf1": f_vf1["macro_f1"],
            "n_defined_ap": m05["n_defined_ap"], "n_labels": m05["n_labels"]})
        for j in range(LABELS[task]):
            perlabel_rows.append({
                "condition": name, "task": task, "seed": seed, "label_index": j,
                "ap": m05["per_label"]["ap"][str(j)],
                "auroc": m05["per_label"]["auroc"][str(j)],
                "f1_0.5": m05["per_label"]["f1"][str(j)],
                "support": m05["per_label"]["support"][j],
                "prevalence": m05["per_label"]["prevalence"][j],
                "ap_minus_prevalence": m05["per_label"]["ap_minus_prevalence"][j],
                "corrected_threshold": corrected[j]["threshold"],
                "corrected_best_f1": corrected[j]["best_f1"],
                "threshold_verified": corrected[j]["verified"]})

    # ---------------- 配对差 ----------------
    def ids_for(task, seed):
        base = f"-{task}-S{seed}"
        return {"best_single": f"BEST_SINGLE|{BEST[task]}|{task}|S{seed}",
                "single_head_best": f"LC-C2-SINGLE_HEAD-{BEST[task]}{base}",
                "concat_linear_2m": f"LC-C2-CONCAT_LINEAR-IR_Raman{base}",
                "concat_linear_3m": f"LC-C2-CONCAT_LINEAR-IR_Raman_UVVIS{base}",
                "concat_mlp_2m": f"LC-C2-CONCAT_MLP-IR_Raman{base}",
                "concat_mlp_3m": f"LC-C2-CONCAT_MLP-IR_Raman_UVVIS{base}",
                "probavg_2m": f"PROBAVG|IR+Raman|{task}|S{seed}",
                "probavg_3m": f"PROBAVG|IR+Raman+UVVIS|{task}|S{seed}"}
    contrasts = [
        ("fusion_vs_best_single", "concat_mlp_3m", "best_single"),
        ("fusion_vs_best_single", "concat_mlp_2m", "best_single"),
        ("fusion_vs_best_single", "concat_linear_3m", "best_single"),
        ("fusion_vs_best_single", "concat_linear_2m", "best_single"),
        ("fusion_vs_best_single", "single_head_best", "best_single"),
        ("fusion_vs_best_single", "probavg_3m", "best_single"),
        ("fusion_vs_single_head", "concat_mlp_3m", "single_head_best"),
        ("fusion_vs_single_head", "concat_mlp_2m", "single_head_best"),
        ("three_vs_two", "concat_mlp_3m", "concat_mlp_2m"),
        ("three_vs_two", "concat_linear_3m", "concat_linear_2m"),
        ("three_vs_two", "probavg_3m", "probavg_2m"),
        ("mlp_vs_linear", "concat_mlp_3m", "concat_linear_3m"),
        ("mlp_vs_linear", "concat_mlp_2m", "concat_linear_2m"),
    ]
    delta_rows, delta_map = [], {}
    for task in ("Shared14", "UVSPEC15"):
        for cname, a, b in contrasts:
            per = []
            for seed in SEEDS:
                ids = ids_for(task, seed)
                ma = full_metrics(Y[task], cond[(task, seed, ids[a])], 0.5)["macro_ap"]
                mb = full_metrics(Y[task], cond[(task, seed, ids[b])], 0.5)["macro_ap"]
                per.append({"seed": seed, "a": ma, "b": mb,
                            "delta": None if ma is None or mb is None else ma - mb})
            ds = [x["delta"] for x in per if x["delta"] is not None]
            row = {"task": task, "contrast": cname, "a": a, "b": b,
                   "delta_seed42": per[0]["delta"], "delta_seed123": per[1]["delta"],
                   "delta_seed2026": per[2]["delta"],
                   "mean_delta": float(np.mean(ds)) if ds else None,
                   "sd_delta": float(np.std(ds, ddof=1)) if len(ds) > 1 else None}
            delta_rows.append(row)
            delta_map[(task, cname, a, b)] = row

    # ---------------- scaffold 完整性 ----------------
    df = pd.read_csv(C.PREP / "qm9s_manifest_with_modality_validity.csv",
                     usecols=["row_index", "murcko_scaffold"])
    smap = dict(zip(df["row_index"].astype(int), df["murcko_scaffold"]))
    missing = [int(r) for r in val_ri if int(r) not in smap or
               not isinstance(smap[int(r)], str) or smap[int(r)] == ""]
    if missing:
        raise C.LineCError(f"scaffold mapping missing for {len(missing)} rows; "
                           "refusing to lump them into __MISSING__")
    clusters = defaultdict(list)
    for pos, ri in enumerate(val_ri):
        clusters[smap[int(ri)]].append(pos)
    groups = [np.asarray(clusters[k], dtype=np.int64) for k in sorted(clusters)]
    n_scaffolds = len(groups)

    # ---------------- 共享 draw matrix ----------------
    rng = np.random.default_rng(RNG)
    draw_idx = rng.integers(0, n_scaffolds, size=(B, n_scaffolds)).astype(np.int32)
    np.save(outs["draw"], draw_idx)
    draw_sha = sha(outs["draw"])
    C.write_json_new(outs["drawm"], {
        "schema": "line-c/c2-r1/draw-manifest/v1", "B": B, "rng_seed": RNG,
        "n_scaffolds": n_scaffolds, "n_val_rows": int(len(val_ri)),
        "matrix_shape": list(draw_idx.shape), "matrix_sha256": draw_sha,
        "shared_across": "all tasks, seeds, conditions and contrasts",
        "scaffold_source": "processed/qm9s/prepared/qm9s_manifest_with_modality_validity.csv",
        "missing_scaffold_rows": 0})

    # ---------------- bootstrap ----------------
    boot_conditions = ["best_single", "single_head_best", "concat_linear_2m",
                       "concat_linear_3m", "concat_mlp_2m", "concat_mlp_3m",
                       "probavg_2m", "probavg_3m"]
    boot = {"schema": "line-c/c2-r1/bootstrap/v1", "B": B, "rng_seed": RNG,
            "n_scaffolds": n_scaffolds, "shared_draws": True,
            "draw_matrix_sha256": draw_sha,
            "ap_method": "grouped weighted AP（tied-score 安全；与 sklearn AP 等价，见算法测试）",
            "undefined_rule": "整次重复 undefined（任一标签未定义）；固定标签全集",
            "ap_self_check_vs_sklearn": None, "timing_seconds": None, "tasks": {}}
    from sklearn.metrics import average_precision_score
    chk = []
    rs = np.random.default_rng(7)
    for _ in range(20):
        yy = (rs.random(2000) < 0.2).astype(float)
        ss = rs.random(2000)
        w = np.bincount(rs.integers(0, 2000, 2000), minlength=2000).astype(float)
        chk.append(abs(grouped_ap(yy, ss, w)
                       - average_precision_score(yy, ss, sample_weight=w)))
    boot["ap_self_check_vs_sklearn"] = float(np.max(chk))

    # ---- 预排序（每个 task × condition × seed × label 只排一次）----
    from training.line_c.bootstrap_ap import group_ends

    prepared = {}
    for task in ("Shared14", "UVSPEC15"):
        Yt = Y[task]
        ids_s = {s: ids_for(task, s) for s in SEEDS}
        for name in boot_conditions:
            for si, s in enumerate(SEEDS):
                p_ = cond[(task, s, ids_s[s][name])]
                per_label = []
                for j in range(LABELS[task]):
                    order = np.argsort(-p_[:, j], kind="stable")
                    s_sorted = p_[order, j]
                    per_label.append({
                        "order": order.astype(np.int32),
                        "y": Yt[order, j].astype(np.float64),
                        "s": s_sorted.astype(np.float64),
                        "ends": group_ends(s_sorted),
                    })
                prepared[(task, name, si)] = per_label

    def macro_ap_prepared(task, name, si, w):
        vals = []
        for j, prep in enumerate(prepared[(task, name, si)]):
            ws = w[prep["order"]]
            n_eff = ws.sum()
            if n_eff <= 0:
                return None
            tp = np.cumsum(prep["y"] * ws)[prep["ends"]]
            wn = np.cumsum(ws)[prep["ends"]]
            total = tp[-1]
            if total <= 0 or total >= n_eff - 1e-12:
                return None
            recall = tp / total
            precision = tp / np.maximum(wn, 1e-300)
            vals.append(float(np.sum(np.diff(np.concatenate(([0.0], recall))) * precision)))
        return float(np.mean(vals))

    def label_ap_prepared(task, name, si, j, w):
        prep = prepared[(task, name, si)][j]
        ws = w[prep["order"]]
        n_eff = ws.sum()
        if n_eff <= 0:
            return None
        tp = np.cumsum(prep["y"] * ws)[prep["ends"]]
        wn = np.cumsum(ws)[prep["ends"]]
        total = tp[-1]
        if total <= 0 or total >= n_eff - 1e-12:
            return None
        recall = tp / total
        precision = tp / np.maximum(wn, 1e-300)
        return float(np.sum(np.diff(np.concatenate(([0.0], recall))) * precision))

    effect_store = {}
    for task in ("Shared14", "UVSPEC15"):
        Yt = Y[task]
        ids = {s: ids_for(task, s) for s in SEEDS}
        mat = None
        results = {}
        for cname, a, b in contrasts:
            if a not in boot_conditions or b not in boot_conditions:
                continue
            deltas, valid_flags = [], []
            for d_i in range(B):
                rows_pick = np.concatenate([groups[k] for k in draw_idx[d_i]])
                w = np.bincount(rows_pick, minlength=len(val_ri)).astype(np.float64)
                da, db, ok = [], [], True
                for si in range(len(SEEDS)):
                    ma = macro_ap_prepared(task, a, si, w)
                    mb = macro_ap_prepared(task, b, si, w)
                    if ma is None or mb is None:
                        ok = False
                        break
                    da.append(ma); db.append(mb)
                valid_flags.append(1 if ok else 0)
                deltas.append(float(np.mean(da) - np.mean(db)) if ok else np.nan)
            arr = np.asarray(deltas)
            v = np.asarray(valid_flags)
            n_valid = int(v.sum())
            good = arr[v == 1]
            row = delta_map[(task, cname, a, b)]
            results[f"{cname}|{a}-{b}"] = {
                "point_mean_delta": row["mean_delta"],
                "ci_low": float(np.percentile(good, 2.5)) if good.size else None,
                "ci_high": float(np.percentile(good, 97.5)) if good.size else None,
                "n_valid_draws": n_valid, "valid_ratio": round(n_valid / B, 4),
                "unstable": (n_valid / B) < 0.90,
            }
            effect_store[f"{task}|{cname}|{a}-{b}|delta"] = arr.astype(np.float32)
            effect_store[f"{task}|{cname}|{a}-{b}|valid"] = v.astype(np.int8)
        boot["tasks"][task] = results

    # 逐标签 CI（3m−best_single 与 3m−2m）
    per_label_ci = {}
    for task in ("Shared14", "UVSPEC15"):
        Yt = Y[task]
        ids = {s: ids_for(task, s) for s in SEEDS}
        for cname, a, b in [("fusion_vs_best_single", "concat_mlp_3m", "best_single"),
                            ("three_vs_two", "concat_mlp_3m", "concat_mlp_2m")]:
            arr = np.full((B, LABELS[task]), np.nan, dtype=np.float32)
            for d_i in range(B):
                rows_pick = np.concatenate([groups[k] for k in draw_idx[d_i]])
                w = np.bincount(rows_pick, minlength=len(val_ri)).astype(np.float64)
                for j in range(LABELS[task]):
                    da, db, ok = [], [], True
                    for si in range(len(SEEDS)):
                        x = label_ap_prepared(task, a, si, j, w)
                        yv = label_ap_prepared(task, b, si, j, w)
                        if x is None or yv is None:
                            ok = False; break
                        da.append(x); db.append(yv)
                    if ok:
                        arr[d_i, j] = float(np.mean(da) - np.mean(db))
            entry = {}
            for j in range(LABELS[task]):
                col = arr[:, j]
                good = col[~np.isnan(col)]
                entry[str(j)] = {"point": float(np.nanmean(col)) if good.size else None,
                                 "ci_low": float(np.percentile(good, 2.5)) if good.size else None,
                                 "ci_high": float(np.percentile(good, 97.5)) if good.size else None,
                                 "n_valid": int(good.size)}
            per_label_ci[f"{task}|{cname}"] = entry
            effect_store[f"{task}|{cname}|per_label_delta"] = arr
    boot["per_label_ci"] = per_label_ci
    boot["timing_seconds"] = round(time.time() - t0, 1)

    # ---------------- 敏感性分析 ----------------
    sens_rows = []
    names = {"Shared14": ["single_head", "concat_mlp", "concat_mlp"],
             "UVSPEC15": []}
    def label_ap(task, name, seed):
        y = Y[task]
        p = cond[(task, seed, ids_for(task, seed)[name])]
        return [full_metrics(y, p, 0.5)["per_label"]["ap"][str(j)]
                for j in range(LABELS[task])]
    for task in ("Shared14", "UVSPEC15"):
        keep = [j for j in range(LABELS[task])]
        if task == "Shared14":
            keep = [j for j in range(14) if j != 13]  # 固定排除 nitro（index 13）
        for name in ("best_single", "concat_mlp_2m", "concat_mlp_3m"):
            vals = []
            for seed in SEEDS:
                aps = label_ap(task, name, seed)
                vals.append(float(np.mean([aps[j] for j in keep])))
            supp = [int(Y[task][:, j].sum()) for j in range(LABELS[task])]
            wvals = []
            for seed in SEEDS:
                aps = label_ap(task, name, seed)
                num = sum(supp[j] * aps[j] for j in keep)
                den = sum(supp[j] for j in keep)
                wvals.append(float(num / den))
            sens_rows.append({"task": task, "condition": name,
                              "metric": "macro_ap_excluded_nitro" if task == "Shared14"
                              else "macro_ap_full",
                              "excluded_labels": "nitro(13)" if task == "Shared14" else "none",
                              "mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)),
                              "n_seeds": len(vals)})
            sens_rows.append({"task": task, "condition": name,
                              "metric": "support_weighted_macro_ap",
                              "excluded_labels": "none",
                              "mean": float(np.mean(wvals)),
                              "sd": float(np.std(wvals, ddof=1)), "n_seeds": len(wvals)})
    # 敏感性参考值核对
    def sens_value(task, cond_name, metric):
        for r in sens_rows:
            if r["task"] == task and r["condition"] == cond_name and r["metric"] == metric:
                return r["mean"]
        return None
    ref = {"best_single": 0.976303, "concat_mlp_2m": 0.988833, "concat_mlp_3m": 0.990697}
    sens_check = {k: {"r1": sens_value("Shared14", k, "macro_ap_excluded_nitro"),
                      "upper_reference": v}
                  for k, v in ref.items()}
    sens_check["delta_3m_best_single"] = {
        "r1": (sens_value("Shared14", "concat_mlp_3m", "macro_ap_excluded_nitro")
               - sens_value("Shared14", "best_single", "macro_ap_excluded_nitro")),
        "upper_reference": 0.014394}
    sens_check["delta_3m_2m"] = {
        "r1": (sens_value("Shared14", "concat_mlp_3m", "macro_ap_excluded_nitro")
               - sens_value("Shared14", "concat_mlp_2m", "macro_ap_excluded_nitro")),
        "upper_reference": 0.001864}

    # ---------------- seed 汇总 & 原/新对照 ----------------
    agg = defaultdict(list)
    for r in metric_rows:
        agg[(r["task"], r["config"], r["modalities"], r["kind"])].append(r)
    seed_rows = []
    for (task, cfg, mods, kind), rs in agg.items():
        for metric in ("macro_ap", "macro_auroc", "micro_f1_0.5", "macro_f1_0.5",
                       "macro_f1_valf1"):
            vals = [x[metric] for x in rs if x[metric] is not None]
            if vals:
                seed_rows.append({"task": task, "config": cfg, "modalities": mods,
                                  "kind": kind, "metric": metric, "n_seeds": len(vals),
                                  "mean": float(np.mean(vals)),
                                  "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None})

    orig_rows = []
    old_metrics_path = C2 / "c2_validation_metrics.csv"
    if old_metrics_path.exists():
        old = {(r["task"], r["condition"]): r
               for r in csv.DictReader(open(old_metrics_path, encoding="utf-8"))}
        for r in metric_rows:
            o = old.get((r["task"], r["condition"]))
            if not o:
                continue
            orig_rows.append({
                "condition": r["condition"], "task": r["task"], "seed": r["seed"],
                "macro_ap_orig": float(o["macro_ap"]), "macro_ap_r1": r["macro_ap"],
                "macro_ap_diff": (None if r["macro_ap"] is None else
                                  r["macro_ap"] - float(o["macro_ap"])),
                "macro_auroc_orig": float(o["macro_auroc"]),
                "macro_auroc_r1": r["macro_auroc"],
                "macro_auroc_diff": (None if r["macro_auroc"] is None else
                                     r["macro_auroc"] - float(o["macro_auroc"])),
                "macro_f1_0.5_orig": float(o["macro_f1_0.5"]),
                "macro_f1_0.5_r1": r["macro_f1_0.5"],
                "macro_f1_0.5_diff": (None if r["macro_f1_0.5"] is None else
                                      r["macro_f1_0.5"] - float(o["macro_f1_0.5"])),
                "macro_f1_valf1_orig": float(o["macro_f1_valf1"]),
                "macro_f1_valf1_r1": r["macro_f1_valf1"],
                "macro_f1_valf1_diff": (None if r["macro_f1_valf1"] is None else
                                        r["macro_f1_valf1"] - float(o["macro_f1_valf1"])),
            })

    # ---------------- 写盘 ----------------
    def write_csv(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    write_csv(outs["inventory"], inv)
    write_csv(outs["thr_inv"], thr_rows)
    write_csv(outs["metrics"], metric_rows)
    write_csv(outs["seeds"], seed_rows)
    write_csv(outs["perlabel"], perlabel_rows)
    write_csv(outs["deltas"], delta_rows)
    write_csv(outs["sens"], sens_rows)
    if orig_rows:
        write_csv(outs["orig"], orig_rows)
    np.savez_compressed(out / "bootstrap_effects.npz", **effect_store)
    boot["bootstrap_effects_sha256"] = sha(out / "bootstrap_effects.npz")
    outs["boot"].write_text(json.dumps(boot, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- 严格验收 ----------------
    expected_ids = {r["experiment_id"] for r in trained_rows} | \
                   {i["condition"] for i in inv if i["kind"] != "trained"}
    got_ids = {i["condition"] for i in inv}
    checks = {
        "n_conditions_72": len(inv) == 72,
        "n_trained_42": len(trained_rows) == 42,
        "n_baseline_30": len(baseline_rows) == 30,
        "ids_match_matrix": got_ids == expected_ids,
        "trained_predictions_finite": all(
            np.isfinite(cond[(r["task"], int(r["seed"]), r["experiment_id"])]).all()
            for r in trained_rows),
        "row_index_all_equal": all(
            np.array_equal(np.load(C2 / "runs" / r["experiment_id"]
                                   / "validation_row_index.npy"), val_ri)
            for r in trained_rows),
        "thresholds_verified_all": thr_checks["n_checked"] == thr_checks["n_verified"],
        "bootstrap_self_check": boot["ap_self_check_vs_sklearn"] <= TOL,
        "scaffold_2852": n_scaffolds == 2852,
        "draw_matrix_saved": outs["draw"].exists(),
        "preregistered_contrasts_complete": len(delta_rows) == 26,
        "baseline_assets_complete": sum(
            1 for i in inv if i["kind"] != "trained"
            and (out / "conditions" / safe(i["condition"]) /
                 "validation_probabilities.npy").exists()) == 30,
    }
    acceptance = {
        "schema": "line-c/c2-r1/acceptance/v1",
        "checked_at": datetime.now().astimezone().isoformat(),
        "checks": checks,
        "threshold_checks": thr_checks,
        "counts": {"conditions": len(inv), "trained": len(trained_rows),
                   "baseline": len(baseline_rows), "scaffolds": n_scaffolds},
        "sensitivity_reference_check": sens_check,
        "runtime_seconds": round(time.time() - t0, 1),
        "status": "PASS" if all(checks.values()) else "FAIL",
    }
    outs["accept"].write_text(json.dumps(acceptance, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    # code provenance
    code_files = ["training/line_c/bootstrap_ap.py", "training/line_c/metrics.py",
                  "training/line_c/c2_r1_pipeline.py", "training/line_c/algorithm_tests.py",
                  "training/line_c/common.py",
                  "training/line_c/datasets/multimodal_embedding_dataset.py"]
    C.write_json_new(outs["code"], {
        "schema": "line-c/c2-r1/code-provenance/v1",
        "note": ("C2 训练期实际执行代码（training/line_c/train_fusion.py 等）的字节已不可恢复；"
                 "本文件登记的是 C2-R1 阶段代码，**不代表** C2 训练时的代码版本。"),
        "c2_training_code_status": "unknown",
        "files": {f: {"sha256": sha(C.REPO / f), "bytes": (C.REPO / f).stat().st_size}
                  for f in code_files}})
    print(json.dumps({"status": acceptance["status"], "checks": checks,
                      "threshold_checks": thr_checks,
                      "n_scaffolds": n_scaffolds,
                      "bootstrap_seconds": boot["timing_seconds"],
                      "ap_self_check": boot["ap_self_check_vs_sklearn"],
                      "sens_check": sens_check}, ensure_ascii=False, indent=2))
    return 0 if acceptance["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
