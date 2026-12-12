"""Line C · C5 联合 Validation 评价（30 训练 + 6 推断置换）。

复用 validation_stats（grouped AP、共用 draw matrix）与修正阈值；不训练、不访问 Test。
"""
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
C2R1 = R / "runs" / "LINE-C-C2-VERIFY-R1"
C5 = R / "runs" / "LINE-C-C5"
DRAW_SHA = "e52fe75827abab6c6fe6d2c21b92e6532678d40ffb725e759031d3cfbdca8feb"
SEEDS = [42, 123, 2026]
LABELS = {"Shared14": 14, "UVSPEC15": 15}
BEST = {"Shared14": "IR", "UVSPEC15": "Raman"}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C5-ANALYSIS")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = R / out
    out.mkdir(parents=True, exist_ok=True)
    val_ri = C.load_split("val")
    Y = {"Shared14": np.asarray(np.load(C.LABELS["Shared14"]["path"])[val_ri], np.float32),
         "UVSPEC15": np.asarray(np.load(C.LABELS["UVSPEC15"]["path"])[val_ri], np.float32)}
    matrix = load_matrix_rows()
    rows = [r for r in matrix.values() if r["phase"] == "C5"]
    train_rows = [r for r in rows if r["trained"].startswith("yes")]
    infer_rows = [r for r in rows if not r["trained"].startswith("yes")]
    if len(train_rows) != 30 or len(infer_rows) != 6:
        raise SystemExit(f"rows {len(train_rows)}/{len(infer_rows)}")

    cond, meta, inv = {}, {}, []

    def add(task, seed, name, p, kind, cfg, mods):
        if p.shape != (len(val_ri), LABELS[task]) or p.dtype != np.float32:
            raise SystemExit(f"{name}: bad array")
        if not (np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1):
            raise SystemExit(f"{name}: invalid values")
        cond[(task, seed, name)] = p
        meta[(task, seed, name)] = {"kind": kind, "config": cfg, "modalities": mods}
        inv.append({"condition": name, "task": task, "seed": seed, "kind": kind,
                    "config": cfg, "modalities": mods})

    for r in train_rows:
        eid = r["experiment_id"]
        d = C5 / "runs" / eid
        p = np.load(d / "validation_probabilities.npy")
        if not np.array_equal(np.load(d / "validation_row_index.npy"), val_ri):
            raise SystemExit(f"{eid}: row mismatch")
        if not np.array_equal(np.load(d / "validation_labels.npy"), Y[r["task"]]):
            raise SystemExit(f"{eid}: label mismatch")
        add(r["task"], int(r["seed"]), eid, p, "trained", r["fusion_architecture"],
            r["modalities"])
    for r in infer_rows:
        eid = r["experiment_id"]
        d = C5 / "conditions" / eid
        add(r["task"], int(r["seed"]), eid, np.load(d / "validation_probabilities.npy"),
            "permuted_infer", r["fusion_architecture"], r["modalities"])

    def nm(task, seed, short):
        base = f"-{task}-S{seed}"
        return {
            "best_single": f"BEST_SINGLE|{BEST[task]}|{task}|S{seed}",
            "concat_mlp_3m": f"LC-C2-CONCAT_MLP-IR_Raman_UVVIS{base}",
            "concat_mlp_2m": f"LC-C2-CONCAT_MLP-IR_Raman{base}",
            "static_weight": f"LC-C3-STATIC_WEIGHT-IR_Raman_UVVIS{base}",
            "sample_gate": f"LC-C3-SAMPLE_GATE-IR_Raman_UVVIS{base}",
            "label_gate": f"LC-C4-LABEL_GATE-IR_Raman_UVVIS{base}",
            "chem_sample_gate": f"LC-C5-CHEM_SAMPLE_GATE-IR_Raman_UVVIS{base}",
            "chem_label_gate": f"LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS{base}",
            "matched": f"LC-C5-CHEM_LABEL_GATE_MATCHED-IR_Raman_UVVIS{base}",
            "permuted_train": f"LC-C5-CHEM_LABEL_GATE_PERMUTED_TRAIN-IR_Raman_UVVIS{base}",
            "permuted_infer": f"LC-C5-CHEM_LABEL_GATE-PERMUTED_INFER-I_R_UV{base}",
            "label_gate_2m": f"LC-C5-LABEL_GATE_2M-IR_Raman{base}",
        }[short]

    def load_base(task, seed, short):
        if short == "best_single":
            d = C2R1 / "conditions" / nm(task, seed, short).replace("|", "_").replace("+", "_")
        elif short.startswith("concat"):
            d = R / "runs/LINE-C-C2/runs" / nm(task, seed, short)
        elif short in ("static_weight", "sample_gate"):
            d = R / "runs/LINE-C-C3/runs" / nm(task, seed, short)
        else:
            d = R / "runs/LINE-C-C4/runs" / nm(task, seed, short)
        return np.load(d / "validation_probabilities.npy")

    for task in ("Shared14", "UVSPEC15"):
        for seed in SEEDS:
            for short in ("best_single", "concat_mlp_3m", "concat_mlp_2m",
                          "static_weight", "sample_gate", "label_gate"):
                add(task, seed, nm(task, seed, short), load_base(task, seed, short),
                    "reference", short, "IR+Raman+UVVIS")

    # ---------- 指标与阈值 ----------
    metric_rows, perlabel_rows = [], []
    thr_dir = out / "thresholds"
    thr_dir.mkdir(exist_ok=True)
    for (task, seed, name), p in sorted(cond.items()):
        y = Y[task]
        m05 = full_metrics(y, p, 0.5)
        thr = best_f1_thresholds(y, p)
        if not all(v.get("verified") for v in thr.values()):
            raise SystemExit(f"{name}: threshold verify failed")
        f_v = f1_scores(y, apply_thresholds(p, thr))
        mm = meta[(task, seed, name)]
        metric_rows.append({"condition": name, "task": task, "seed": seed,
                            "kind": mm["kind"], "config": mm["config"],
                            "macro_ap": m05["macro_ap"], "macro_auroc": m05["macro_auroc"],
                            "micro_f1_0.5": m05["micro_f1"],
                            "macro_f1_0.5": m05["macro_f1"],
                            "macro_f1_valf1": f_v["macro_f1"]})
        for j in range(LABELS[task]):
            perlabel_rows.append({"condition": name, "task": task, "seed": seed,
                                  "label_index": j, "ap": m05["per_label"]["ap"][str(j)],
                                  "auroc": m05["per_label"]["auroc"][str(j)],
                                  "support": m05["per_label"]["support"][j],
                                  "threshold": thr[j]["threshold"],
                                  "threshold_verified": thr[j]["verified"]})
        VS.save_json_new(thr_dir / f"{name.replace('|', '_').replace('+', '_')}.json",
                         {"condition": name, "task": task, "seed": seed,
                          "algorithm": "grouped_unique_scores_v2",
                          "thresholds": {str(k): v for k, v in thr.items()}})

    # ---------- 共用 draw + 逐 draw Macro-AP ----------
    scaf = pd.read_csv(R / "processed/qm9s/prepared/qm9s_manifest_with_modality_validity.csv",
                       usecols=["row_index", "murcko_scaffold"])
    smap = dict(zip(scaf["row_index"].astype(int), scaf["murcko_scaffold"]))
    dm = VS.build_draw_matrix(C2R1 / "scaffold_draw_matrix.npy", val_ri, smap,
                              DRAW_SHA, 2852)

    def per_draw(task, short):
        prep = [VS.prepare_labels(Y[task], cond[(task, s, nm(task, s, short))]) for s in SEEDS]
        arr = np.full(dm.B, np.nan)
        for b in range(dm.B):
            w = dm.weights(b, len(val_ri))
            vals = []
            for si in range(len(SEEDS)):
                v = VS.macro_ap_prepared(prep[si], w)
                if v is None:
                    vals = None
                    break
                vals.append(v)
            if vals:
                arr[b] = float(np.mean(vals))
        return arr

    needed = sorted({nm(t, s, x) for t in ("Shared14", "UVSPEC15") for s in SEEDS
                     for x in ("best_single", "concat_mlp_3m", "concat_mlp_2m",
                               "static_weight", "sample_gate", "label_gate",
                               "chem_sample_gate", "chem_label_gate", "matched",
                               "permuted_train", "permuted_infer", "label_gate_2m")})
    draws = {}
    for task in ("Shared14", "UVSPEC15"):
        for seed in SEEDS:
            for short in ("best_single", "concat_mlp_3m", "concat_mlp_2m", "static_weight",
                          "sample_gate", "label_gate", "chem_sample_gate",
                          "chem_label_gate", "matched", "permuted_train",
                          "permuted_infer", "label_gate_2m"):
                draws[(task, seed, short)] = per_draw(task, short)

    contrasts = [
        ("Family1", "chem_label_gate", "best_single"),
        ("Family3", "chem_label_gate", "matched"),
        ("Family3", "chem_label_gate", "permuted_infer"),
        ("Family3", "chem_label_gate", "permuted_train"),
        ("Supplemental", "chem_label_gate", "label_gate"),
        ("Supplemental", "chem_sample_gate", "sample_gate"),
        ("Supplemental", "chem_label_gate", "chem_sample_gate"),
        ("Supplemental", "chem_label_gate", "concat_mlp_3m"),
        ("Supplemental", "chem_label_gate", "static_weight"),
        ("Supplemental", "matched", "best_single"),
        ("Supplemental", "permuted_train", "best_single"),
        ("Supplemental", "label_gate_2m", "best_single"),
        ("Supplemental", "chem_sample_gate", "best_single"),
    ]
    delta_rows, boot = [], {"schema": "line-c/c5/bootstrap/v1", "B": dm.B,
                            "rng_seed": 20261207, "draw_matrix_sha256": dm.sha256,
                            "n_scaffolds": dm.n_scaffolds,
                            "ap_method": "grouped weighted AP", "tasks": {}}
    effects = {}
    for task in ("Shared14", "UVSPEC15"):
        res = {}
        for family, a, b in contrasts:
            per_seed = []
            for s in SEEDS:
                pa = full_metrics(Y[task], cond[(task, s, nm(task, s, a))], 0.5)["macro_ap"]
                pb = full_metrics(Y[task], cond[(task, s, nm(task, s, b))], 0.5)["macro_ap"]
                per_seed.append(pa - pb)
            eff = np.nanmean(
                np.stack([draws[(task, s, a)] - draws[(task, s, b)] for s in SEEDS], 0), axis=0)
            valid = (~np.isnan(eff)).astype(np.int8)
            delta_rows.append({"task": task, "family": family, "a": a, "b": b,
                               "delta_seed42": per_seed[0], "delta_seed123": per_seed[1],
                               "delta_seed2026": per_seed[2],
                               "mean_delta": float(np.mean(per_seed)),
                               "sd_delta": float(np.std(per_seed, ddof=1))})
            good = eff[valid == 1]
            res[f"{a}-{b}"] = {"family": family,
                               "point_estimate": float(np.mean(per_seed)),
                               "bootstrap_mean": float(np.mean(good)) if good.size else None,
                               "ci_low": float(np.percentile(good, 2.5)) if good.size else None,
                               "ci_high": float(np.percentile(good, 97.5)) if good.size else None,
                               "n_valid": int(valid.sum()),
                               "valid_ratio": round(float(valid.mean()), 4),
                               "unstable": float(valid.mean()) < 0.90}
            effects[f"{task}|{a}-{b}"] = eff.astype(np.float32)
            effects[f"{task}|{a}-{b}|valid"] = valid
        # Family 4 复合差值
        with np.errstate(all="ignore"):
            import warnings
            warnings.simplefilter("ignore", RuntimeWarning)
            d_concat = np.nanmean(np.stack([draws[(task, s, "concat_mlp_3m")]
                                            - draws[(task, s, "concat_mlp_2m")] for s in SEEDS]), 0)
            d_chem = np.nanmean(np.stack([draws[(task, s, "chem_label_gate")]
                                          - draws[(task, s, "label_gate_2m")] for s in SEEDS]), 0)
        d_mit = d_chem - d_concat
        for label, arr in (("delta_concat", d_concat), ("delta_chem", d_chem),
                           ("delta_mitigation", d_mit)):
            good = arr[~np.isnan(arr)]
            res[f"Family4|{label}"] = {"family": "Family4",
                                       "point_estimate": float(np.nanmean(arr)),
                                       "ci_low": float(np.percentile(good, 2.5)) if good.size else None,
                                       "ci_high": float(np.percentile(good, 97.5)) if good.size else None,
                                       "n_valid": int(good.size),
                                       "valid_ratio": round(float(good.size / dm.B), 4),
                                       "unstable": good.size / dm.B < 0.90}
            effects[f"{task}|Family4|{label}"] = arr.astype(np.float32)
        boot["tasks"][task] = res

    np.savez_compressed(out / "bootstrap_effects.npz", **effects)
    boot["bootstrap_effects_sha256"] = sha(out / "bootstrap_effects.npz")
    VS.save_json_new(out / "bootstrap_report.json", boot)

    # ---------- seed summary ----------
    agg = defaultdict(list)
    for r in metric_rows:
        agg[(r["task"], r["config"], r["kind"])].append(r)
    seed_rows = []
    for (task, cfg, kind), rs in agg.items():
        for metric in ("macro_ap", "macro_auroc", "micro_f1_0.5", "macro_f1_0.5",
                       "macro_f1_valf1"):
            vals = [x[metric] for x in rs if x[metric] is not None]
            if vals:
                seed_rows.append({"task": task, "config": cfg, "kind": kind, "metric": metric,
                                  "n_seeds": len(vals), "mean": float(np.mean(vals)),
                                  "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None})

    # ---------- gate 分析 ----------
    gate_rows, label_assoc, diag = [], [], {}
    for (task, seed, name), p in sorted(cond.items()):
        mm = meta[(task, seed, name)]
        if mm["kind"] not in ("trained", "permuted_infer"):
            continue
        gpath = (C5 / "runs" / name / "gate_validation.npy") if mm["kind"] == "trained" \
            else (C5 / "conditions" / name / "gate_validation.npy")
        if not gpath.exists():
            continue
        g = np.load(gpath)
        y = Y[task]
        pred = (p >= 0.5).astype(np.int8)
        rec = {"experiment_id": name, "config": mm["config"], "task": task, "seed": seed,
               "shape": list(g.shape), "kind": mm["kind"]}
        if g.ndim == 2:
            rec["mean"] = [float(x) for x in g.mean(0)]
            rec["sd_across_samples"] = [float(x) for x in g.std(0)]
            ent = -(g * np.log(np.clip(g, 1e-12, 1))).sum(1)
            rec["entropy_mean"] = float(ent.mean())
            rec["collapse_share"] = float((g.max(1) > 0.99).mean())
            for i, mod in enumerate(["ir", "raman", "uvvis"]):
                pos = y[:, 0]  # 占位，避免把单标签当总体
                gate_rows.append({"experiment_id": name, "config": mm["config"],
                                  "task": task, "seed": seed, "modality": mod,
                                  "mean": float(g[:, i].mean()),
                                  "sd": float(g[:, i].std())})
        else:
            rec["mean_per_label_modality"] = g.mean(0).tolist()
            ent = -(g * np.log(np.clip(g, 1e-12, 1))).sum(2)
            rec["entropy_mean"] = float(ent.mean())
            rec["collapse_share_pairs"] = float((g.max(-1) > 0.99).mean())
            mods = ["ir", "raman", "uvvis"][:g.shape[-1]]
            # 正例/负例、TP/TN/FP/FN 分层
            for i, mod in enumerate(mods):
                w = g[..., i]
                strata = {}
                for lab_name, mask in (
                        ("pos", y == 1), ("neg", y == 0),
                        ("TP", (pred == 1) & (y == 1)), ("TN", (pred == 0) & (y == 0)),
                        ("FP", (pred == 1) & (y == 0)), ("FN", (pred == 0) & (y == 1))):
                    vals = w[mask]
                    strata[lab_name] = float(vals.mean()) if vals.size else None
                rec.setdefault("strata", {})[mod] = strata
                gate_rows.append({"experiment_id": name, "config": mm["config"],
                                  "task": task, "seed": seed, "modality": mod,
                                  "mean": float(w.mean()), "sd": float(w.std())})
            # 逐标签关联
            for j in range(LABELS[task]):
                ap = full_metrics(y, p, 0.5)["per_label"]["ap"][str(j)]
                label_assoc.append({
                    "experiment_id": name, "task": task, "seed": seed, "label_index": j,
                    "uv_mean": (float(g[:, j, 2].mean()) if g.shape[-1] > 2 else None),
                    "ir_mean": float(g[:, j, 0].mean()),
                    "raman_mean": float(g[:, j, 1].mean()),
                    "label_prevalence": float(y[:, j].mean()),
                    "label_ap": ap,
                    "mean_abs_weight_change_vs_label_gate": None})
        diag[name] = rec

    # 置换前后 gate 变化
    perm_changes = {}
    for task in ("Shared14", "UVSPEC15"):
        for seed in SEEDS:
            a = nm(task, seed, "chem_label_gate")
            b = nm(task, seed, "permuted_infer")
            ga = np.load(C5 / "runs" / a / "gate_validation.npy")
            gb = np.load(C5 / "conditions" / b / "gate_validation.npy")
            perm_changes[f"{task}|S{seed}"] = {
                "mean_abs_gate_change": float(np.abs(ga - gb).mean()),
                "max_abs_gate_change": float(np.abs(ga - gb).max()),
                "per_modality_mean_abs_change": [float(x) for x in np.abs(ga - gb).mean((0, 1))]}
    diag["permutation_gate_change"] = perm_changes

    # ---------- 敏感性 ----------
    sens_rows = []
    for (task, seed, name), p in sorted(cond.items()):
        y = Y[task]
        aps = full_metrics(y, p, 0.5)["per_label"]["ap"]
        supp = [int(y[:, j].sum()) for j in range(LABELS[task])]
        aps_l = [aps[str(j)] for j in range(LABELS[task])]
        sw = VS.support_weighted_macro_ap(aps_l, supp)
        keep = [x for j, x in enumerate(aps_l) if not (task == "Shared14" and j == 13)]
        sens_rows.append({"task": task, "seed": seed, "condition": name,
                          "macro_ap": float(np.mean(aps_l)),
                          "support_weighted_macro_ap": sw,
                          "macro_ap_excluded_nitro": (float(np.mean(keep))
                                                      if task == "Shared14" else None)})

    def wcsv(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    wcsv(out / "experiment_inventory.csv", inv)
    wcsv(out / "validation_metrics.csv", metric_rows)
    wcsv(out / "per_label_metrics.csv", perlabel_rows)
    wcsv(out / "paired_deltas.csv", delta_rows)
    wcsv(out / "seed_summary.csv", seed_rows)
    wcsv(out / "gate_statistics.csv", gate_rows)
    wcsv(out / "gate_label_associations.csv", label_assoc)
    wcsv(out / "sensitivity_analysis.csv", sens_rows)
    VS.save_json_new(out / "gate_diagnostics.json",
                     {"schema": "line-c/c5/gate-diagnostics/v1",
                      "note": "权重是学习到的路由系数，不等同因果贡献或 XAI 归因",
                      "models": diag})
    VS.save_json_new(out / "code_provenance.json", {
        "schema": "line-c/c5/code-provenance/v1",
        "files": {f: {"sha256": sha(R / f)} for f in [
            "training/line_c/validation_stats.py", "training/line_c/bootstrap_ap.py",
            "training/line_c/metrics.py", "training/line_c/models/fusion.py",
            "training/line_c/train_c5.py", "training/line_c/build_c5_conditions.py",
            "training/line_c/c5_infer_permuted.py", "training/line_c/c5_analysis.py"]},
        "c5_snapshot": "runs/LINE-C-C5/code_snapshot/code_snapshot_manifest.json"})
    print(json.dumps({"status": "WROTE", "n_conditions": len(inv),
                      "bootstrap_seconds_note": "see report"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
