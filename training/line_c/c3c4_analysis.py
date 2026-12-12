"""Line C · C3+C4 联合 Validation 评价（共用 C2-R1 draw matrix 与统一统计模块）。

只读取已保存预测；不训练、不访问 Test。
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
from training.line_c.canonical import BEST, build_canonical_map  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import load_matrix_rows  # noqa: E402
from training.line_c.metrics import (apply_thresholds, best_f1_thresholds,  # noqa: E402
                                     f1_scores, full_metrics)

R = C.REPO
C2R1 = R / "runs" / "LINE-C-C2-VERIFY-R1"
C2 = R / "runs" / "LINE-C-C2"
DRAW_SHA = "e52fe75827abab6c6fe6d2c21b92e6532678d40ffb725e759031d3cfbdca8feb"
SEEDS = [42, 123, 2026]
LABELS = {"Shared14": 14, "UVSPEC15": 15}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C3-C4-ANALYSIS")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = R / out
    out.mkdir(parents=True, exist_ok=True)

    matrix = load_matrix_rows()
    val_ri = C.load_split("val")
    Y = {"Shared14": np.asarray(np.load(C.LABELS["Shared14"]["path"])[val_ri], np.float32),
         "UVSPEC15": np.asarray(np.load(C.LABELS["UVSPEC15"]["path"])[val_ri], np.float32)}
    new_rows = [r for r in matrix.values()
                if r["phase"] in ("C3", "C4") and r["trained"].startswith("yes")]
    if len(new_rows) != 24:
        raise SystemExit(f"expected 24 new rows, got {len(new_rows)}")

    # ---------------- 条件装配 ----------------
    cond, meta, inv = {}, {}, []

    def add(name, task, seed, p, kind, config, mods, source):
        if p.shape != (len(val_ri), LABELS[task]):
            raise SystemExit(f"{name}: shape {p.shape}")
        if p.dtype != np.float32 or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
            raise SystemExit(f"{name}: invalid probabilities")
        cond[(task, seed, name)] = p
        meta[(task, seed, name)] = {"kind": kind, "config": config, "modalities": mods}
        inv.append({"condition": name, "task": task, "seed": seed, "kind": kind,
                    "config": config, "modalities": mods, "source": source})

    for r in new_rows:
        eid = r["experiment_id"]
        d = R / ("runs/LINE-C-C3" if r["phase"] == "C3" else "runs/LINE-C-C4") / "runs" / eid
        p = np.load(d / "validation_probabilities.npy")
        ri = np.load(d / "validation_row_index.npy")
        yv = np.load(d / "validation_labels.npy")
        if not np.array_equal(ri, val_ri):
            raise SystemExit(f"{eid}: row_index mismatch")
        if not np.array_equal(yv, Y[r["task"]]):
            raise SystemExit(f"{eid}: labels mismatch")
        add(eid, r["task"], int(r["seed"]), p, "trained", r["fusion_architecture"],
            r["modalities"], f"runs/LINE-C-C3/runs/{eid}")
    # C2 训练模型（concat MLP / single head）与基线
    for r in matrix.values():
        if r["phase"] != "C2":
            continue
        eid = r["experiment_id"]
        if r["trained"].startswith("yes"):
            if r["fusion_architecture"] not in ("concat_mlp", "single_head"):
                continue
            p = np.load(C2 / "runs" / eid / "validation_probabilities.npy")
            add(eid, r["task"], int(r["seed"]), p, "c2_trained",
                r["fusion_architecture"], r["modalities"], f"runs/LINE-C-C2/runs/{eid}")
        else:
            canon = build_canonical_map(matrix)
            display = canon[eid]
            d = C2R1 / "conditions" / display.replace("|", "_").replace("+", "_")
            p = np.load(d / "validation_probabilities.npy")
            add(display, r["task"], int(r["seed"]), p,
                r["fusion_architecture"], r["fusion_architecture"],
                r["modalities"], f"runs/LINE-C-C2-VERIFY-R1/conditions/{display}")

    # ---------------- 指标与阈值资产 ----------------
    metric_rows, perlabel_rows = [], []
    thr_dir = out / "thresholds"
    thr_dir.mkdir(exist_ok=True)
    for (task, seed, name), p in sorted(cond.items()):
        y = Y[task]
        m05 = full_metrics(y, p, 0.5)
        thr = best_f1_thresholds(y, p)
        if not all(v.get("verified") for v in thr.values()):
            raise SystemExit(f"{name}: threshold verification failed")
        f_v = f1_scores(y, apply_thresholds(p, thr))
        mm = meta[(task, seed, name)]
        metric_rows.append({"condition": name, "task": task, "seed": seed,
                            "kind": mm["kind"], "config": mm["config"],
                            "modalities": mm["modalities"],
                            "macro_ap": m05["macro_ap"], "macro_auroc": m05["macro_auroc"],
                            "micro_f1_0.5": m05["micro_f1"],
                            "macro_f1_0.5": m05["macro_f1"],
                            "micro_f1_valf1": f_v["micro_f1"],
                            "macro_f1_valf1": f_v["macro_f1"],
                            "n_defined_ap": m05["n_defined_ap"]})
        for j in range(LABELS[task]):
            perlabel_rows.append({"condition": name, "task": task, "seed": seed,
                                  "label_index": j,
                                  "ap": m05["per_label"]["ap"][str(j)],
                                  "auroc": m05["per_label"]["auroc"][str(j)],
                                  "f1_0.5": m05["per_label"]["f1"][str(j)],
                                  "support": m05["per_label"]["support"][j],
                                  "prevalence": m05["per_label"]["prevalence"][j],
                                  "threshold": thr[j]["threshold"],
                                  "threshold_verified": thr[j]["verified"]})
        fname = name.replace("|", "_").replace("+", "_")
        VS.save_json_new(thr_dir / f"{fname}.json",
                         {"condition": name, "task": task, "seed": seed,
                          "algorithm": "grouped_unique_scores_v2",
                          "thresholds": {str(k): v for k, v in thr.items()}})

    # ---------------- 对照 ----------------
    def name_of(task, seed, short):
        base = f"-{task}-S{seed}"
        return {
            "best_single": f"BEST_SINGLE|{BEST[task]}|{task}|S{seed}",
            "static_weight": f"LC-C3-STATIC_WEIGHT-IR_Raman_UVVIS{base}",
            "sample_gate": f"LC-C3-SAMPLE_GATE-IR_Raman_UVVIS{base}",
            "generic_attention": f"LC-C3-GENERIC_ATTENTION-IR_Raman_UVVIS{base}",
            "label_gate": f"LC-C4-LABEL_GATE-IR_Raman_UVVIS{base}",
            "concat_mlp_3m": f"LC-C2-CONCAT_MLP-IR_Raman_UVVIS{base}",
            "concat_mlp_2m": f"LC-C2-CONCAT_MLP-IR_Raman{base}",
            "probavg_3m": f"PROBAVG|IR+Raman+UVVIS|{task}|S{seed}",
            "single_head_best": f"LC-C2-SINGLE_HEAD-{BEST[task]}{base}",
        }[short]

    contrasts = [
        ("SAP", "static_weight", "best_single"),
        ("SAP", "sample_gate", "best_single"),
        ("SAP", "generic_attention", "best_single"),
        ("SAP", "label_gate", "best_single"),
        ("exploratory", "sample_gate", "static_weight"),
        ("exploratory", "label_gate", "sample_gate"),
        ("SAP", "static_weight", "concat_mlp_3m"),
        ("SAP", "sample_gate", "concat_mlp_3m"),
        ("SAP", "generic_attention", "concat_mlp_3m"),
        ("SAP", "label_gate", "concat_mlp_3m"),
        ("background", "label_gate", "concat_mlp_2m"),
        ("background", "label_gate", "probavg_3m"),
        ("background", "label_gate", "single_head_best"),
        ("background", "static_weight", "probavg_3m"),
    ]
    delta_rows = []
    for task in ("Shared14", "UVSPEC15"):
        for family, a, b in contrasts:
            per = []
            for seed in SEEDS:
                ma = full_metrics(Y[task], cond[(task, seed, name_of(task, seed, a))], 0.5)["macro_ap"]
                mb = full_metrics(Y[task], cond[(task, seed, name_of(task, seed, b))], 0.5)["macro_ap"]
                per.append(ma - mb)
            delta_rows.append({"task": task, "family": family, "a": a, "b": b,
                               "delta_seed42": per[0], "delta_seed123": per[1],
                               "delta_seed2026": per[2],
                               "mean_delta": float(np.mean(per)),
                               "sd_delta": float(np.std(per, ddof=1))})

    # ---------------- bootstrap（共用 draw） ----------------
    scaf = pd.read_csv(R / "processed/qm9s/prepared/qm9s_manifest_with_modality_validity.csv",
                       usecols=["row_index", "murcko_scaffold"])
    smap = dict(zip(scaf["row_index"].astype(int), scaf["murcko_scaffold"]))
    dm = VS.build_draw_matrix(C2R1 / "scaffold_draw_matrix.npy", val_ri, smap,
                              DRAW_SHA, 2852)
    need_names = sorted({name_of(t, s, short) for t in ("Shared14", "UVSPEC15")
                         for s in SEEDS for _, a, b in contrasts for short in (a, b)})
    prepared = {}
    for task in ("Shared14", "UVSPEC15"):
        for seed in SEEDS:
            for short in ("best_single", "static_weight", "sample_gate",
                          "generic_attention", "label_gate", "concat_mlp_3m",
                          "concat_mlp_2m", "probavg_3m", "single_head_best"):
                n = name_of(task, seed, short)
                prepared[(task, seed, short)] = VS.prepare_labels(Y[task], cond[(task, seed, n)])

    boot = {"schema": "line-c/c3-c4/bootstrap/v1", "B": dm.B, "rng_seed": 20261207,
            "draw_matrix_sha256": dm.sha256, "n_scaffolds": dm.n_scaffolds,
            "ap_method": "grouped weighted AP（tied-score 安全）",
            "undefined_rule": "整次 undefined；固定标签全集",
            "shared_draws": True, "tasks": {}, "per_label_ci": {}}
    effects = {}
    for task in ("Shared14", "UVSPEC15"):
        res = {}
        for family, a, b in contrasts:
            prep_a = [prepared[(task, s, a)] for s in SEEDS]
            prep_b = [prepared[(task, s, b)] for s in SEEDS]
            eff, valid = VS.paired_bootstrap(prep_a, prep_b, dm, len(val_ri))
            row = next(d for d in delta_rows
                       if d["task"] == task and d["a"] == a and d["b"] == b)
            res[f"{a}-{b}"] = {"family": family,
                               **VS.summarize_effect(eff, valid, row["mean_delta"])}
            effects[f"{task}|{a}-{b}|delta"] = eff.astype(np.float32)
            effects[f"{task}|{a}-{b}|valid"] = valid
        boot["tasks"][task] = res

    for task in ("Shared14", "UVSPEC15"):
        for a, b in (("label_gate", "best_single"), ("label_gate", "concat_mlp_3m")):
            entry = {}
            for j in range(LABELS[task]):
                prep_a = [prepared[(task, s, a)] for s in SEEDS]
                prep_b = [prepared[(task, s, b)] for s in SEEDS]
                eff, valid = VS.paired_bootstrap_labels(prep_a, prep_b, j, dm, len(val_ri))
                pts = []
                for s in SEEDS:
                    ra = full_metrics(Y[task], cond[(task, s, name_of(task, s, a))], 0.5)["per_label"]["ap"][str(j)]
                    rb = full_metrics(Y[task], cond[(task, s, name_of(task, s, b))], 0.5)["per_label"]["ap"][str(j)]
                    pts.append(ra - rb)
                entry[str(j)] = {**VS.summarize_effect(eff, valid, float(np.mean(pts))),
                                 "support": int(Y[task][:, j].sum()),
                                 "unstable_nitro": bool(task == "Shared14" and j == 13)}
            boot["per_label_ci"][f"{task}|{a}-{b}"] = entry
            effects[f"{task}|{a}-{b}|per_label"] = np.stack(
                [np.array([entry[str(j)]["point_estimate"] or 0.0
                           for j in range(LABELS[task])])], 0)

    np.savez_compressed(out / "bootstrap_effects.npz", **effects)
    boot["bootstrap_effects_sha256"] = sha(out / "bootstrap_effects.npz")
    VS.save_json_new(out / "bootstrap_report.json", boot)

    # ---------------- seed 汇总 ----------------
    agg = defaultdict(list)
    for r in metric_rows:
        agg[(r["task"], r["config"], r["kind"])].append(r)
    seed_rows = []
    for (task, cfg, kind), rs in agg.items():
        for metric in ("macro_ap", "macro_auroc", "micro_f1_0.5", "macro_f1_0.5",
                       "macro_f1_valf1"):
            vals = [x[metric] for x in rs if x[metric] is not None]
            if vals:
                seed_rows.append({"task": task, "config": cfg, "kind": kind,
                                  "metric": metric, "n_seeds": len(vals),
                                  "mean": float(np.mean(vals)),
                                  "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None})

    # ---------------- Gate / Attention ----------------
    gate_rows, gate_diag, attn_diag = [], {}, {}
    for r in new_rows:
        eid = r["experiment_id"]
        cfg = r["fusion_architecture"]
        task, seed = r["task"], int(r["seed"])
        base = R / ("runs/LINE-C-C3" if r["phase"] == "C3" else "runs/LINE-C-C4")
        g = np.load(base / "runs" / eid / "gate_validation.npy")
        rec = {"experiment_id": eid, "config": cfg, "task": task, "seed": seed,
               "shape": list(g.shape), "finite": bool(np.isfinite(g).all())}
        if g.ndim == 2:
            w = g  # [N,3]
            rec["row_sum_ok"] = bool(np.allclose(w.sum(1), 1.0, atol=1e-5))
            rec["min"] = float(w.min()); rec["max"] = float(w.max())
            rec["per_modality_mean"] = [float(x) for x in w.mean(0)]
            rec["per_modality_sd"] = [float(x) for x in w.std(0)]
            ent = -(w * np.log(np.clip(w, 1e-12, 1))).sum(1)
            rec["entropy_mean"] = float(ent.mean())
            rec["entropy_max_possible"] = float(np.log(3))
            rec["collapse_share_max_gt_099"] = float((w.max(1) > 0.99).mean())
            if cfg == "static_weight":
                rec["static_max_row_diff"] = float(np.abs(w - w[0:1]).max())
            else:
                rec["cross_sample_sd_of_mean"] = float(w.mean(0).std())
            for i, mod in enumerate(["ir", "raman", "uvvis"]):
                gate_rows.append({"experiment_id": eid, "config": cfg, "task": task,
                                  "seed": seed, "modality": mod,
                                  "mean": float(w[:, i].mean()),
                                  "sd": float(w[:, i].std()),
                                  "q05": float(np.quantile(w[:, i], 0.05)),
                                  "q50": float(np.quantile(w[:, i], 0.5)),
                                  "q95": float(np.quantile(w[:, i], 0.95)),
                                  "entropy_mean": rec["entropy_mean"]})
        else:  # attention [N,3,3]
            rec["row_sum_ok"] = bool(np.allclose(g.sum(-1), 1.0, atol=1e-5))
            rec["finite"] = bool(np.isfinite(g).all())
            mean_mat = g.mean(0)
            rec["mean_matrix"] = mean_mat.tolist()
            ent = -(g * np.log(np.clip(g, 1e-12, 1))).sum(-1)
            rec["row_entropy_mean"] = [float(x) for x in ent.mean(0)]
            attn_diag[eid] = {"mean_attention": mean_mat.tolist(),
                              "row_entropy_mean": rec["row_entropy_mean"],
                              "note": "注意力矩阵不是模态贡献比例，不能解释为因果贡献"}
        if cfg == "label_gate":
            wl = g  # [N,L,3]
            rec["label_shape_ok"] = list(wl.shape)[1:] == [LABELS[task], 3]
            rec["label_row_sum_ok"] = bool(np.allclose(wl.sum(2), 1.0, atol=1e-5))
            ent = -(wl * np.log(np.clip(wl, 1e-12, 1))).sum(2)
            rec["label_entropy_mean"] = float(ent.mean())
            rec["within_label_sd_mean"] = float(wl.std(0).mean())
            rec["between_label_sd_mean"] = float(wl.mean(0).std(0).mean())
            rec["label_mean_weights"] = wl.mean(0).tolist()
        gate_diag[eid] = rec
    VS.save_json_new(out / "gate_diagnostics.json",
                     {"schema": "line-c/c3-c4/gate-diagnostics/v1",
                      "note": "权重是学习到的路由系数，不等同因果贡献、置信度或 XAI 归因",
                      "models": gate_diag})
    VS.save_json_new(out / "attention_diagnostics.json",
                     {"schema": "line-c/c3-c4/attention-diagnostics/v1",
                      "note": "attention 沿 key 维 softmax；不得解释为三模态贡献比例",
                      "models": attn_diag})

    # 跨 seed 稳定性
    stability = {}
    for task in ("Shared14", "UVSPEC15"):
        for cfg in ("static_weight", "sample_gate", "label_gate"):
            means = []
            for seed in SEEDS:
                eid = name_of(task, seed, cfg)
                if eid in gate_diag:
                    g = np.load((R / ("runs/LINE-C-C3" if cfg != "label_gate" else "runs/LINE-C-C4"))
                                / "runs" / eid / "gate_validation.npy")
                    means.append(g.mean(0) if g.ndim == 2 else g.mean(0).mean(0))
            if len(means) == 3:
                arr = np.stack(means)
                stability[f"{task}|{cfg}"] = {
                    "per_seed_mean_weights": [list(map(float, m)) for m in arr],
                    "across_seed_sd": [float(x) for x in arr.std(0)] if arr.ndim == 2
                    else float(arr.std())}
    gate_diag["cross_seed_stability"] = stability

    # ---------------- 敏感性 ----------------
    sens_rows = []
    for (task, seed, name), p in sorted(cond.items()):
        y = Y[task]
        aps = full_metrics(y, p, 0.5)["per_label"]["ap"]
        supp = [int(y[:, j].sum()) for j in range(LABELS[task])]
        aps_l = [aps[str(j)] for j in range(LABELS[task])]
        sw = VS.support_weighted_macro_ap(aps_l, supp)
        keep = [x for j, x in enumerate(aps_l) if not (task == "Shared14" and j == 13)]
        sens_rows.append({"task": task, "seed": seed, "condition": name,
                          "macro_ap": float(np.mean(aps_l)) if all(x is not None for x in aps_l) else None,
                          "support_weighted_macro_ap": sw,
                          "macro_ap_excluded_nitro": (float(np.mean(keep)) if task == "Shared14"
                                                      and all(x is not None for x in keep) else None)})

    # ---------------- 写盘 ----------------
    def write_csv(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    write_csv(out / "experiment_inventory.csv", inv)
    write_csv(out / "validation_metrics.csv", metric_rows)
    write_csv(out / "per_label_metrics.csv", perlabel_rows)
    write_csv(out / "paired_deltas.csv", delta_rows)
    write_csv(out / "seed_summary.csv", seed_rows)
    write_csv(out / "gate_statistics.csv", gate_rows)
    write_csv(out / "sensitivity_analysis.csv", sens_rows)
    VS.save_json_new(out / "code_provenance.json", {
        "schema": "line-c/c3-c4/code-provenance/v1",
        "files": {f: {"sha256": sha(R / f)} for f in [
            "training/line_c/validation_stats.py", "training/line_c/bootstrap_ap.py",
            "training/line_c/metrics.py", "training/line_c/canonical.py",
            "training/line_c/train_c3c4.py", "training/line_c/c3c4_analysis.py",
            "training/line_c/models/fusion.py",
            "training/line_c/datasets/multimodal_embedding_dataset.py"]},
        "c3_code_snapshot": "runs/LINE-C-C3/code_snapshot/code_snapshot_manifest.json",
        "c4_code_snapshot": "runs/LINE-C-C4/code_snapshot/code_snapshot_manifest.json"})

    # ---------------- 验收 ----------------
    checks = {
        "n_new_conditions_24": len(new_rows) == 24,
        "ids_match_matrix": {r["experiment_id"] for r in new_rows} ==
                            {r["experiment_id"] for r in matrix.values()
                             if r["phase"] in ("C3", "C4") and r["trained"].startswith("yes")},
        "all_probs_valid": all(v.dtype == np.float32 and np.isfinite(v).all()
                               and v.min() >= 0 and v.max() <= 1 for v in cond.values()),
        "thresholds_verified": all(r["threshold_verified"] for r in perlabel_rows),
        "gate_shapes_ok": all(g["shape"] == [12981, 3] for g in gate_diag.values()
                              if isinstance(g, dict) and g.get("config") in
                              ("static_weight", "sample_gate")) and
                          all(g["shape"] == [12981, 3, 3] for g in gate_diag.values()
                              if isinstance(g, dict) and g.get("config") == "generic_attention") and
                          all(g["shape"] == [12981, LABELS[g["task"]], 3]
                              for g in gate_diag.values()
                              if isinstance(g, dict) and g.get("config") == "label_gate"),
        "gate_row_sums_ok": all(g.get("row_sum_ok", True) for g in gate_diag.values()
                                if isinstance(g, dict) and "config" in g),
        "draw_sha_ok": dm.sha256 == DRAW_SHA,
        "scaffolds_2852": dm.n_scaffolds == 2852,
        "contrasts_28": len(delta_rows) == 28,
    }
    accept = {"schema": "line-c/c3-c4/acceptance/v1",
              "checked_at": datetime.now().astimezone().isoformat(),
              "checks": checks,
              "counts": {"new_conditions": len(new_rows), "contrasts": len(delta_rows),
                         "scaffolds": dm.n_scaffolds},
              "status": "PASS" if all(checks.values()) else "FAIL"}
    VS.save_json_new(out / "acceptance.json", accept)
    print(json.dumps({"status": accept["status"], "checks": checks}, ensure_ascii=False,
                     indent=2))
    return 0 if accept["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
