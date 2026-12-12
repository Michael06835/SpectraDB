"""Line C · C7 联合验证评价（12 训练 + 12 干预 + 机制/子群/假设判定）。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c import validation_stats as VS  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import load_matrix_rows  # noqa: E402
from training.line_c.metrics import (apply_thresholds, best_f1_thresholds,  # noqa: E402
                                     f1_scores, full_metrics)

R = C.REPO
C7 = R / "runs/LINE-C-C7"
OUT = R / "runs/LINE-C-C7-ANALYSIS"
C2R1 = R / "runs/LINE-C-C2-VERIFY-R1"
DRAW_SHA = "e52fe75827abab6c6fe6d2c21b92e6532678d40ffb725e759031d3cfbdca8feb"
SEEDS = [42, 123, 2026]
LAB = {"Shared14": 14, "UVSPEC15": 15}
BEST = {"Shared14": "IR", "UVSPEC15": "Raman"}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C7-ANALYSIS")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = R / out
    out.mkdir(parents=True, exist_ok=True)
    val_ri = C.load_split("val")
    Y = {"Shared14": np.asarray(np.load(C.LABELS["Shared14"]["path"])[val_ri], np.float32),
         "UVSPEC15": np.asarray(np.load(C.LABELS["UVSPEC15"]["path"])[val_ri], np.float32)}
    matrix = load_matrix_rows()
    rows = [r for r in matrix.values() if r["phase"] == "C7"]
    trained = [r for r in rows if r["trained"].startswith("yes")]
    infer = [r for r in rows if not r["trained"].startswith("yes")]

    def nm(task, seed, short):
        base = f"-{task}-S{seed}"
        return {
            "concat_proj": f"LC-C7-CONCAT_PROJ-IR_Raman_UVVIS{base}",
            "capacity_mlp": f"LC-C7-CAPACITY_MATCHED_MLP-IR_Raman_UVVIS{base}",
            "concat_mlp_3m": f"LC-C2-CONCAT_MLP-IR_Raman_UVVIS{base}",
            "concat_mlp_2m": f"LC-C2-CONCAT_MLP-IR_Raman{base}",
            "concat_linear_3m": f"LC-C2-CONCAT_LINEAR-IR_Raman_UVVIS{base}",
            "static_weight": f"LC-C3-STATIC_WEIGHT-IR_Raman_UVVIS{base}",
            "sample_gate": f"LC-C3-SAMPLE_GATE-IR_Raman_UVVIS{base}",
            "generic_attention": f"LC-C3-GENERIC_ATTENTION-IR_Raman_UVVIS{base}",
            "label_gate": f"LC-C4-LABEL_GATE-IR_Raman_UVVIS{base}",
            "chem_sample_gate": f"LC-C5-CHEM_SAMPLE_GATE-IR_Raman_UVVIS{base}",
            "chem_label_gate": f"LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS{base}",
            "label_gate_2m": f"LC-C5-LABEL_GATE_2M-IR_Raman{base}",
            "best_single": f"BEST_SINGLE|{BEST[task]}|{task}|S{seed}",
            "mask_ir": f"LC-C7-MASK-IR-CHEM_LABEL_GATE-{task}-S{seed}",
            "mask_uv": f"LC-C7-MASK-UVVIS-CHEM_LABEL_GATE-{task}-S{seed}",
        }[short]

    def probs(task, seed, short):
        n = nm(task, seed, short)
        if short == "best_single":
            return np.load(C2R1 / "conditions" / n.replace("|", "_") / "validation_probabilities.npy")
        if short.startswith("mask_"):
            return np.load(C7 / "conditions" / n / "validation_probabilities.npy")
        if short in ("concat_proj", "capacity_mlp"):
            return np.load(C7 / "runs" / n / "validation_probabilities.npy")
        if short.startswith("concat"):
            return np.load(R / "runs/LINE-C-C2/runs" / n / "validation_probabilities.npy")
        if short in ("static_weight", "sample_gate", "generic_attention"):
            return np.load(R / "runs/LINE-C-C3/runs" / n / "validation_probabilities.npy")
        if short == "label_gate":
            return np.load(R / "runs/LINE-C-C4/runs" / n / "validation_probabilities.npy")
        return np.load(R / "runs/LINE-C-C5/runs" / n / "validation_probabilities.npy")

    # ---------- 指标 ----------
    metric_rows, perlabel = [], []
    for task in ("Shared14", "UVSPEC15"):
        for seed in SEEDS:
            for short in ("concat_proj", "capacity_mlp", "concat_mlp_3m", "concat_mlp_2m",
                          "concat_linear_3m", "static_weight", "sample_gate",
                          "generic_attention", "label_gate", "chem_sample_gate",
                          "chem_label_gate", "label_gate_2m", "best_single",
                          "mask_ir", "mask_uv"):
                p = probs(task, seed, short)
                y = Y[task]
                m = full_metrics(y, p, 0.5)
                thr = best_f1_thresholds(y, p)
                f_v = f1_scores(y, apply_thresholds(p, thr))
                metric_rows.append({"task": task, "seed": seed, "condition": nm(task, seed, short),
                                    "short": short, "macro_ap": m["macro_ap"],
                                    "macro_auroc": m["macro_auroc"],
                                    "micro_f1_0.5": m["micro_f1"],
                                    "macro_f1_0.5": m["macro_f1"],
                                    "macro_f1_valf1": f_v["macro_f1"],
                                    "family": ("C7" if short in ("concat_proj", "capacity_mlp",
                                                                 "mask_ir", "mask_uv") else "history")})
                for j in range(LAB[task]):
                    perlabel.append({"task": task, "seed": seed, "condition": nm(task, seed, short),
                                     "short": short, "label_index": j,
                                     "ap": m["per_label"]["ap"][str(j)],
                                     "support": m["per_label"]["support"][j]})

    # ---------- 对照 ----------
    contrasts = [
        ("HC3", "sample_gate", "capacity_mlp"),
        ("exploratory", "capacity_mlp", "concat_mlp_3m"),
        ("exploratory", "capacity_mlp", "best_single"),
        ("exploratory", "concat_proj", "concat_mlp_3m"),
        ("exploratory", "concat_proj", "concat_linear_3m"),
        ("exploratory", "concat_proj", "static_weight"),
        ("exploratory", "concat_proj", "sample_gate"),
        ("exploratory", "concat_proj", "best_single"),
        ("mask", "chem_label_gate", "mask_ir"),
        ("mask", "chem_label_gate", "mask_uv"),
    ]
    delta_rows, delta_map = [], {}
    for task in ("Shared14", "UVSPEC15"):
        for fam, a, b in contrasts:
            per = []
            for s in SEEDS:
                ma = full_metrics(Y[task], probs(task, s, a), 0.5)["macro_ap"]
                mb = full_metrics(Y[task], probs(task, s, b), 0.5)["macro_ap"]
                per.append(ma - mb)
            row = {"task": task, "family": fam, "a": a, "b": b,
                   "delta_seed42": per[0], "delta_seed123": per[1],
                   "delta_seed2026": per[2], "mean_delta": float(np.mean(per)),
                   "sd_delta": float(np.std(per, ddof=1))}
            delta_rows.append(row); delta_map[(task, a, b)] = row

    # ---------- Bootstrap ----------
    scaf = pd.read_csv(R / "processed/qm9s/prepared/qm9s_manifest_with_modality_validity.csv",
                       usecols=["row_index", "murcko_scaffold"])
    smap = dict(zip(scaf["row_index"].astype(int), scaf["murcko_scaffold"]))
    dm = VS.build_draw_matrix(C2R1 / "scaffold_draw_matrix.npy", val_ri, smap, DRAW_SHA, 2852)
    prepared = {}
    for task in ("Shared14", "UVSPEC15"):
        for s in SEEDS:
            for short in ("sample_gate", "capacity_mlp", "concat_proj", "concat_mlp_3m",
                          "concat_linear_3m", "static_weight", "best_single",
                          "chem_label_gate", "mask_ir", "mask_uv"):
                prepared[(task, s, short)] = VS.prepare_labels(Y[task], probs(task, s, short))
    boots_needed = ("sample_gate", "capacity_mlp", "concat_proj", "concat_mlp_3m",
                    "concat_linear_3m", "static_weight", "best_single",
                    "chem_label_gate", "mask_ir", "mask_uv")
    per_draw = {}
    for task in ("Shared14", "UVSPEC15"):
        for s in SEEDS:
            for short in boots_needed:
                arr = np.full(dm.B, np.nan)
                for bi in range(dm.B):
                    w = dm.weights(bi, len(val_ri))
                    v = VS.macro_ap_prepared(prepared[(task, s, short)], w)
                    if v is not None:
                        arr[bi] = v
                per_draw[(task, s, short)] = arr
    boot = {"schema": "line-c/c7/bootstrap/v1", "B": dm.B, "rng_seed": 20261207,
            "draw_matrix_sha256": dm.sha256, "n_scaffolds": dm.n_scaffolds, "tasks": {}}
    effects = {}
    for task in ("Shared14", "UVSPEC15"):
        res = {}
        for fam, a, b in contrasts:
            with np.errstate(all="ignore"):
                eff = np.nanmean(np.stack([
                    per_draw[(task, s, a)] - per_draw[(task, s, b)] for s in SEEDS]), 0)
            valid = (~np.isnan(eff)).astype(np.int8)
            good = eff[valid == 1]
            res[f"{a}-{b}"] = {"family": fam,
                               "point_estimate": delta_map[(task, a, b)]["mean_delta"],
                               "bootstrap_mean": float(np.mean(good)) if good.size else None,
                               "ci_low": float(np.percentile(good, 2.5)) if good.size else None,
                               "ci_high": float(np.percentile(good, 97.5)) if good.size else None,
                               "n_valid": int(valid.sum()),
                               "valid_ratio": round(float(valid.mean()), 4)}
            effects[f"{task}|{a}-{b}"] = eff.astype(np.float32)
            effects[f"{task}|{a}-{b}|valid"] = valid
        boot["tasks"][task] = res
    np.savez_compressed(out / "bootstrap_effects.npz", **effects)
    boot["bootstrap_effects_sha256"] = sha(out / "bootstrap_effects.npz")
    (out / "bootstrap_report.json").write_text(json.dumps(boot, ensure_ascii=False, indent=2),
                                               encoding="utf-8")

    # ---------- seed summary ----------
    agg = defaultdict(list)
    for r in metric_rows:
        agg[(r["task"], r["short"])].append(r)
    seed_rows = []
    for (task, short), rs in agg.items():
        for metric in ("macro_ap", "macro_auroc", "macro_f1_0.5", "macro_f1_valf1"):
            vals = [x[metric] for x in rs]
            seed_rows.append({"task": task, "condition": short, "metric": metric,
                              "n_seeds": len(vals), "mean": float(np.mean(vals)),
                              "sd": float(np.std(vals, ddof=1))})
    # ---------- 参数比较 ----------
    param_rows = []
    for short in ("concat_proj", "capacity_mlp", "sample_gate", "concat_mlp_3m",
                  "concat_linear_3m", "static_weight", "chem_label_gate"):
        for r in trained:
            pass
    for short, cfg in (("concat_proj", "concat_proj"),
                       ("capacity_mlp", "capacity_matched_mlp"),
                       ("sample_gate", "sample_gate"),
                       ("concat_mlp_3m", "concat_mlp"),
                       ("concat_linear_3m", "concat_linear"),
                       ("static_weight", "static_weight"),
                       ("chem_label_gate", "chem_label_gate")):
        mrow = next((r for r in matrix.values()
                     if r["fusion_architecture"] == cfg and r["phase"] in ("C2", "C3", "C5", "C7")
                     and r["task"] == "Shared14"), None)
        if mrow:
            param_rows.append({"condition": short, "config": cfg,
                               "trainable_params_shared14": int(mrow["trainable_params"]),
                               "capacity_ratio_vs_sample_gate": None})
    base = next(p["trainable_params_shared14"] for p in param_rows if p["condition"] == "sample_gate")
    for p in param_rows:
        p["capacity_ratio_vs_sample_gate"] = round(p["trainable_params_shared14"] / base, 4)

    # ---------- Gate 与干预一致性 ----------
    gate_rows, consistency = [], []
    for task in ("Shared14", "UVSPEC15"):
        for seed in SEEDS:
            g = np.load(R / "runs/LINE-C-C5/runs" / nm(task, seed, "chem_label_gate")
                        / "gate_validation.npy")
            n = LAB[task]
            for j in range(n):
                gate_rows.append({"task": task, "seed": seed, "label_index": j,
                                  "ir": float(g[:, j, 0].mean()),
                                  "raman": float(g[:, j, 1].mean()),
                                  "uvvis": float(g[:, j, 2].mean())})
            # 遮蔽 ΔAP per label
            base_p = probs(task, seed, "chem_label_gate")
            ir_p = probs(task, seed, "mask_ir")
            uv_p = probs(task, seed, "mask_uv")
            ap_b = full_metrics(Y[task], base_p, 0.5)["per_label"]["ap"]
            ap_ir = full_metrics(Y[task], ir_p, 0.5)["per_label"]["ap"]
            ap_uv = full_metrics(Y[task], uv_p, 0.5)["per_label"]["ap"]
            for j in range(n):
                w_ir = float(g[:, j, 0].mean()); w_uv = float(g[:, j, 2].mean())
                consistency.append({"task": task, "seed": seed, "label_index": j,
                                    "ir_weight": w_ir, "uv_weight": w_uv,
                                    "delta_ap_mask_ir": ap_b[str(j)] - ap_ir[str(j)],
                                    "delta_ap_mask_uv": ap_b[str(j)] - ap_uv[str(j)]})
    import torch

    def _pearson(a, b):
        x = torch.tensor(np.asarray(a, dtype=np.float64))
        y = torch.tensor(np.asarray(b, dtype=np.float64))
        xm, ym = x - x.mean(), y - y.mean()
        denom = xm.norm() * ym.norm()
        return float((xm * ym).sum() / denom) if float(denom) > 0 else None

    def _rank(v):
        return np.argsort(np.argsort(np.asarray(v, dtype=np.float64))).astype(np.float64)

    corr = {}
    for task in ("Shared14", "UVSPEC15"):
        d = [x for x in consistency if x["task"] == task]
        corr[task] = {
            "n": len(d),
            "pearson_ir_weight_vs_mask_ir_delta":
                _pearson([x["ir_weight"] for x in d], [x["delta_ap_mask_ir"] for x in d]),
            "pearson_uv_weight_vs_mask_uv_delta":
                _pearson([x["uv_weight"] for x in d], [x["delta_ap_mask_uv"] for x in d]),
            "spearman_ir": _pearson(_rank([x["ir_weight"] for x in d]),
                                     _rank([x["delta_ap_mask_ir"] for x in d])),
            "spearman_uv": _pearson(_rank([x["uv_weight"] for x in d]),
                                     _rank([x["delta_ap_mask_uv"] for x in d]))}

    # ---------- 结构子群（探索性，基于恢复的结构库） ----------
    lib = pd.read_csv(R / "processed/qm9s/structures/qm9s_structure_library.csv",
                      encoding="utf-8")
    lib.columns = [c.lstrip("\ufeff") for c in lib.columns]
    lib = lib.set_index("row_index")
    sub_rows = []
    for task in ("Shared14", "UVSPEC15"):
        for seed in SEEDS:
            base_p = probs(task, seed, "chem_label_gate")
            ir_p = probs(task, seed, "mask_ir")
            uv_p = probs(task, seed, "mask_uv")
            for name, mask_rows in (
                    ("heavy_atom_q1", lib.loc[val_ri, "heavy_atom_count"]
                     <= lib.loc[val_ri, "heavy_atom_count"].quantile(0.25)),
                    ("heavy_atom_q4", lib.loc[val_ri, "heavy_atom_count"]
                     >= lib.loc[val_ri, "heavy_atom_count"].quantile(0.75)),
                    ("aromatic_ring_ge1", lib.loc[val_ri, "aromatic_ring_count"] >= 1)):
                sel = np.where(np.asarray(mask_rows))[0]
                y = Y[task][sel]
                mb = full_metrics(y, base_p[sel], 0.5)["macro_ap"]
                mi = full_metrics(y, ir_p[sel], 0.5)["macro_ap"]
                mu = full_metrics(y, uv_p[sel], 0.5)["macro_ap"]
                sub_rows.append({"task": task, "seed": seed, "subgroup": name,
                                 "n": int(len(sel)), "macro_ap_normal": mb,
                                 "macro_ap_mask_ir": mi, "macro_ap_mask_uv": mu,
                                 "delta_mask_ir": mb - mi, "delta_mask_uv": mb - mu,
                                 "note": "探索性；子群定义基于结构库静态字段，非 C0 预登记"})

    # ---------- 训练/验证对比 ----------
    tv = []
    for r in trained:
        eid = r["experiment_id"]
        d = C7 / "runs" / eid
        met = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        tv.append({"experiment_id": eid, "task": r["task"], "config": r["fusion_architecture"],
                   "val_macro_ap": met["validation"]["macro_ap"],
                   "train_diagnostic_macro_ap": met["train_diagnostic"]["macro_ap"],
                   "gap": met["train_diagnostic"]["macro_ap"] - met["validation"]["macro_ap"],
                   "n_diagnostic": 20000})

    # ---------- 模型排名 ----------
    cands = ["concat_mlp_3m", "concat_mlp_2m", "concat_linear_3m", "static_weight",
             "sample_gate", "generic_attention", "label_gate", "chem_sample_gate",
             "chem_label_gate", "label_gate_2m", "concat_proj", "capacity_mlp"]
    rank_rows = []
    for task in ("Shared14", "UVSPEC15"):
        for short in set(cands):
            vals = [full_metrics(Y[task], probs(task, s, short), 0.5)["macro_ap"]
                    for s in SEEDS]
            rank_rows.append({"task": task, "condition": short,
                              "mean_macro_ap": float(np.mean(vals)),
                              "sd": float(np.std(vals, ddof=1)),
                              "per_seed": [float(x) for x in vals]})
    rank_rows.sort(key=lambda x: (x["task"], -x["mean_macro_ap"]))
    for task in ("Shared14", "UVSPEC15"):
        for i, r in enumerate([x for x in rank_rows if x["task"] == task], 1):
            r["rank"] = i

    # ---------- C8 清单 ----------
    c8 = [r for r in matrix.values()
          if "C8_test_once" in r.get("evaluation_rule", "")]
    val_only = [r for r in matrix.values()
                if "C7_validation_only" in r.get("evaluation_rule", "")]

    def wcsv(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    wcsv(out / "validation_metrics.csv", metric_rows)
    wcsv(out / "seed_summary.csv", seed_rows)
    wcsv(out / "per_label_metrics.csv", perlabel)
    wcsv(out / "paired_deltas.csv", delta_rows)
    wcsv(out / "parameter_comparison.csv", param_rows)
    wcsv(out / "gate_statistics.csv", gate_rows)
    wcsv(out / "gate_intervention_consistency.csv", consistency)
    wcsv(out / "structure_subgroup_metrics.csv", sub_rows)
    wcsv(out / "validation_model_ranking.csv", rank_rows)
    wcsv(out / "c8_expected_evaluation_inventory.csv",
         [{"experiment_id": r["experiment_id"], "phase": r["phase"],
           "trained": r["trained"], "evaluation_rule": r["evaluation_rule"]} for r in c8])
    wcsv(out / "c7_validation_only_inventory.csv",
         [{"experiment_id": r["experiment_id"], "phase": r["phase"],
           "evaluation_rule": r["evaluation_rule"]} for r in val_only])
    wcsv(out / "train_validation_comparison.csv", tv)
    (out / "gate_intervention_correlation.json").write_text(
        json.dumps({"schema": "line-c/c7/gate-intervention-correlation/v1",
                    "note": "描述性相关；权重非因果归因；遮蔽同时改变输入与路由",
                    "correlations": corr}, ensure_ascii=False, indent=2), encoding="utf-8")
    wcsv(out / "experiment_inventory.csv",
         [{"experiment_id": r["experiment_id"], "kind": ("trained" if r["trained"].startswith("yes")
                                                         else "intervention"),
           "config": r["fusion_architecture"], "task": r["task"], "seed": r["seed"]}
          for r in rows])
    sens = []
    for task in ("Shared14", "UVSPEC15"):
        for seed in SEEDS:
            for short in ("concat_proj", "capacity_mlp", "chem_label_gate",
                          "mask_ir", "mask_uv"):
                p_ = probs(task, seed, short)
                ap = full_metrics(Y[task], p_, 0.5)["per_label"]["ap"]
                supp = [int(Y[task][:, j].sum()) for j in range(LAB[task])]
                aps = [ap[str(j)] for j in range(LAB[task])]
                keep = [x for j, x in enumerate(aps)
                        if not (task == "Shared14" and j == 13)]
                sens.append({"task": task, "seed": seed, "condition": short,
                             "macro_ap": float(np.mean(aps)),
                             "support_weighted_macro_ap":
                                 VS.support_weighted_macro_ap(aps, supp),
                             "macro_ap_excluded_nitro": (float(np.mean(keep))
                                                         if task == "Shared14" else None)})
    wcsv(out / "sensitivity_analysis.csv", sens)
    print(json.dumps({"status": "OK", "c8": len(c8), "val_only": len(val_only),
                      "corr": corr}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
