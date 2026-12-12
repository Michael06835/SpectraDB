"""Line C · C6 联合 Validation 评价（双头辅助监督，Family 5）。"""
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
C2R1 = R / "runs/LINE-C-C2-VERIFY-R1"
C6 = R / "runs/LINE-C-C6"
DRAW_SHA = "e52fe75827abab6c6fe6d2c21b92e6532678d40ffb725e759031d3cfbdca8feb"
SEEDS = [42, 123, 2026]
LAB = {"Shared14": 14, "UVSPEC15": 15}
AUX = {"Shared14": 15, "UVSPEC15": 14}
BEST = {"Shared14": "IR", "UVSPEC15": "Raman"}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C6-ANALYSIS")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = R / out
    out.mkdir(parents=True, exist_ok=True)
    val_ri = C.load_split("val")
    Y = {"Shared14": np.asarray(np.load(C.LABELS["Shared14"]["path"])[val_ri], np.float32),
         "UVSPEC15": np.asarray(np.load(C.LABELS["UVSPEC15"]["path"])[val_ri], np.float32)}
    YAUX = {"Shared14": np.asarray(np.load(C.LABELS["UVSPEC15"]["path"])[val_ri], np.float32),
            "UVSPEC15": np.asarray(np.load(C.LABELS["Shared14"]["path"])[val_ri], np.float32)}
    matrix = load_matrix_rows()
    rows = [r for r in matrix.values() if r["phase"] == "C6"]
    if len(rows) != 36:
        raise SystemExit(f"C6 rows {len(rows)}")
    cond, meta, inv = {}, {}, []

    def eid_of(task, seed, cfg, lam):
        tag = {"aux_dualhead_concat": "AUX_DUALHEAD_CONCAT",
               "aux_dualhead_chem_label": "AUX_DUALHEAD_CHEM_LABEL"}[cfg]
        lt = {0.0: "L00", 0.1: "L01", 0.3: "L03", 1.0: "L10"}[lam]
        return f"LC-C6-{tag}-IR_Raman_UVVIS-{lt}-{task}-S{seed}"

    for r in rows:
        eid = r["experiment_id"]
        d = C6 / "runs" / eid
        p = np.load(d / "validation_probabilities.npy")
        pa = np.load(d / "aux_validation_probabilities.npy")
        task, seed = r["task"], int(r["seed"])
        if not np.array_equal(np.load(d / "validation_row_index.npy"), val_ri):
            raise SystemExit(f"{eid}: row mismatch")
        if not np.array_equal(np.load(d / "validation_labels.npy"), Y[task]):
            raise SystemExit(f"{eid}: label mismatch")
        if not np.array_equal(np.load(d / "aux_validation_labels.npy"), YAUX[task]):
            raise SystemExit(f"{eid}: aux label mismatch")
        cond[(task, seed, eid)] = p
        meta[(task, seed, eid)] = {"config": r["fusion_architecture"],
                                   "lambda": float(r["aux_lambda"]),
                                   "aux": pa, "aux_ap_raw": None}
        inv.append({"condition": eid, "task": task, "seed": seed,
                    "config": r["fusion_architecture"], "lambda": float(r["aux_lambda"]),
                    "aux_task": r["aux_task"]})

    # 参考条件
    def nm(task, seed, short):
        base = f"-{task}-S{seed}"
        return {"best_single": f"BEST_SINGLE|{BEST[task]}|{task}|S{seed}",
                "concat_mlp_3m": f"LC-C2-CONCAT_MLP-IR_Raman_UVVIS{base}",
                "chem_label_gate": f"LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS{base}"}[short]

    def ref_probs(task, seed, short):
        n = nm(task, seed, short)
        if short == "best_single":
            d = C2R1 / "conditions" / n.replace("|", "_").replace("+", "_")
        elif short == "concat_mlp_3m":
            d = R / "runs/LINE-C-C2/runs" / n
        else:
            d = R / "runs/LINE-C-C5/runs" / n
        return np.load(d / "validation_probabilities.npy")

    for (task, seed, eid), m in list(meta.items()):
        m["aux_ap_raw"] = full_metrics(YAUX[task], m["aux"], 0.5)["macro_ap"]

    # ---------- 指标 ----------
    metric_rows, aux_rows, perlabel = [], [], []
    thr_dir = out / "thresholds"; thr_dir.mkdir(exist_ok=True)
    for (task, seed, eid), p in sorted(cond.items()):
        y = Y[task]
        m05 = full_metrics(y, p, 0.5)
        thr = best_f1_thresholds(y, p)
        if not all(v.get("verified") for v in thr.values()):
            raise SystemExit(f"{eid}: threshold verify failed")
        f_v = f1_scores(y, apply_thresholds(p, thr))
        metric_rows.append({"condition": eid, "task": task, "seed": seed,
                            "config": meta[(task, seed, eid)]["config"],
                            "lambda": meta[(task, seed, eid)]["lambda"],
                            "macro_ap": m05["macro_ap"], "macro_auroc": m05["macro_auroc"],
                            "micro_f1_0.5": m05["micro_f1"],
                            "macro_f1_0.5": m05["macro_f1"],
                            "macro_f1_valf1": f_v["macro_f1"]})
        ma = full_metrics(YAUX[task], meta[(task, seed, eid)]["aux"], 0.5)
        aux_rows.append({"condition": eid, "task": task, "seed": seed,
                         "lambda": meta[(task, seed, eid)]["lambda"],
                         "aux_task": "UVSPEC15" if task == "Shared14" else "Shared14",
                         "aux_macro_ap": ma["macro_ap"], "aux_macro_auroc": ma["macro_auroc"]})
        for j in range(LAB[task]):
            perlabel.append({"condition": eid, "task": task, "seed": seed,
                             "label_index": j, "ap": m05["per_label"]["ap"][str(j)],
                             "support": m05["per_label"]["support"][j],
                             "threshold": thr[j]["threshold"],
                             "threshold_verified": thr[j]["verified"]})
        VS.save_json_new(thr_dir / f"{eid}.json",
                         {"condition": eid, "task": task, "seed": seed,
                          "algorithm": "grouped_unique_scores_v2",
                          "thresholds": {str(k): v for k, v in thr.items()}})

    # ---------- Family 5 + 探索性 ----------
    fam5 = [("concat_l01_l00", "aux_dualhead_concat", 0.1, 0.0),
            ("concat_l03_l00", "aux_dualhead_concat", 0.3, 0.0),
            ("concat_l10_l00", "aux_dualhead_concat", 1.0, 0.0),
            ("chem_l03_l00", "aux_dualhead_chem_label", 0.3, 0.0)]
    expl = [("concat_l00_vs_c2", "aux_dualhead_concat", 0.0, "concat_mlp_3m"),
            ("chem_l00_vs_c5", "aux_dualhead_chem_label", 0.0, "chem_label_gate"),
            ("chem_l03_vs_c5", "aux_dualhead_chem_label", 0.3, "chem_label_gate"),
            ("concat_l01_vs_c2", "aux_dualhead_concat", 0.1, "concat_mlp_3m"),
            ("concat_l03_vs_c2", "aux_dualhead_concat", 0.3, "concat_mlp_3m"),
            ("concat_l10_vs_c2", "aux_dualhead_concat", 1.0, "concat_mlp_3m")]

    # draw + per-draw arrays
    scaf = pd.read_csv(R / "processed/qm9s/prepared/qm9s_manifest_with_modality_validity.csv",
                       usecols=["row_index", "murcko_scaffold"])
    smap = dict(zip(scaf["row_index"].astype(int), scaf["murcko_scaffold"]))
    dm = VS.build_draw_matrix(C2R1 / "scaffold_draw_matrix.npy", val_ri, smap,
                              DRAW_SHA, 2852)
    prepared = {}
    for task in ("Shared14", "UVSPEC15"):
        for seed in SEEDS:
            for cfg, lam in (("aux_dualhead_concat", 0.0), ("aux_dualhead_concat", 0.1),
                             ("aux_dualhead_concat", 0.3), ("aux_dualhead_concat", 1.0),
                             ("aux_dualhead_chem_label", 0.0),
                             ("aux_dualhead_chem_label", 0.3)):
                e = eid_of(task, seed, cfg, lam)
                prepared[(task, seed, e)] = VS.prepare_labels(Y[task], cond[(task, seed, e)])
            for short in ("best_single", "concat_mlp_3m", "chem_label_gate"):
                prepared[(task, seed, short)] = VS.prepare_labels(
                    Y[task], ref_probs(task, seed, short))

    def per_draw(task, key_fn):
        prep = [prepared[(task, s, key_fn(s))] for s in SEEDS]
        arr = np.full(dm.B, np.nan)
        for b in range(dm.B):
            w = dm.weights(b, len(val_ri))
            vals = []
            for si in range(3):
                v = VS.macro_ap_prepared(prep[si], w)
                if v is None:
                    vals = None; break
                vals.append(v)
            if vals:
                arr[b] = float(np.mean(vals))
        return arr

    keys = {}
    for task in ("Shared14", "UVSPEC15"):
        for seed in SEEDS:
            for cfg, lam in (("aux_dualhead_concat", 0.0), ("aux_dualhead_concat", 0.1),
                             ("aux_dualhead_concat", 0.3), ("aux_dualhead_concat", 1.0),
                             ("aux_dualhead_chem_label", 0.0),
                             ("aux_dualhead_chem_label", 0.3)):
                e = eid_of(task, seed, cfg, lam)
                keys[(task, seed, e)] = per_draw(
                    task, lambda s, _cfg=cfg, _lam=lam: eid_of(task, s, _cfg, _lam))
            for short in ("best_single", "concat_mlp_3m", "chem_label_gate"):
                keys[(task, seed, short)] = per_draw(
                    task, lambda s, _k=short: _k)

    delta_rows, boot = [], {"schema": "line-c/c6/bootstrap/v1", "B": dm.B,
                            "rng_seed": 20261207, "draw_matrix_sha256": dm.sha256,
                            "n_scaffolds": dm.n_scaffolds, "tasks": {}}
    effects = {}
    for task in ("Shared14", "UVSPEC15"):
        res = {}
        for cname, cfg, lam, base_lam in fam5:
            per = []
            for s in SEEDS:
                a = full_metrics(Y[task], cond[(task, s, eid_of(task, s, cfg, lam))], 0.5)["macro_ap"]
                b = full_metrics(Y[task], cond[(task, s, eid_of(task, s, cfg, base_lam))], 0.5)["macro_ap"]
                per.append(a - b)
            eff = np.nanmean(np.stack([keys[(task, s, eid_of(task, s, cfg, lam))]
                                       - keys[(task, s, eid_of(task, s, cfg, base_lam))]
                                       for s in SEEDS]), 0)
            valid = (~np.isnan(eff)).astype(np.int8)
            good = eff[valid == 1]
            delta_rows.append({"task": task, "family": "Family5", "contrast": cname,
                               "a": eid_of(task, 42, cfg, lam),
                               "b": eid_of(task, 42, cfg, base_lam),
                               "delta_seed42": per[0], "delta_seed123": per[1],
                               "delta_seed2026": per[2],
                               "mean_delta": float(np.mean(per)),
                               "sd_delta": float(np.std(per, ddof=1))})
            res[cname] = {"point_estimate": float(np.mean(per)),
                          "bootstrap_mean": float(np.mean(good)) if good.size else None,
                          "ci_low": float(np.percentile(good, 2.5)) if good.size else None,
                          "ci_high": float(np.percentile(good, 97.5)) if good.size else None,
                          "n_valid": int(valid.sum()),
                          "valid_ratio": round(float(valid.mean()), 4)}
            effects[f"{task}|{cname}"] = eff.astype(np.float32)
            effects[f"{task}|{cname}|valid"] = valid
        for cname, cfg, lam, ref in expl:
            a_key = eid_of(task, 42, cfg, lam)
            per = []
            for s in SEEDS:
                a = full_metrics(Y[task], cond[(task, s, eid_of(task, s, cfg, lam))], 0.5)["macro_ap"]
                b = full_metrics(Y[task], ref_probs(task, s, ref), 0.5)["macro_ap"]
                per.append(a - b)
            eff = np.nanmean(np.stack([keys[(task, s, eid_of(task, s, cfg, lam))]
                                       - keys[(task, s, ref)] for s in SEEDS]), 0)
            valid = (~np.isnan(eff)).astype(np.int8)
            good = eff[valid == 1]
            delta_rows.append({"task": task, "family": "exploratory", "contrast": cname,
                               "a": eid_of(task, 42, cfg, lam), "b": ref,
                               "delta_seed42": per[0], "delta_seed123": per[1],
                               "delta_seed2026": per[2],
                               "mean_delta": float(np.mean(per)),
                               "sd_delta": float(np.std(per, ddof=1))})
            res[cname] = {"point_estimate": float(np.mean(per)),
                          "bootstrap_mean": float(np.mean(good)) if good.size else None,
                          "ci_low": float(np.percentile(good, 2.5)) if good.size else None,
                          "ci_high": float(np.percentile(good, 97.5)) if good.size else None,
                          "n_valid": int(valid.sum()),
                          "valid_ratio": round(float(valid.mean()), 4)}
        for lam in (0.0, 0.1, 0.3, 1.0):
            cname = f"concat_l{int(lam*100):02d}_vs_best_single"
            per = []
            for s in SEEDS:
                a = full_metrics(Y[task], cond[(task, s,
                                               eid_of(task, s, "aux_dualhead_concat", lam))],
                                 0.5)["macro_ap"]
                b = full_metrics(Y[task], ref_probs(task, s, "best_single"), 0.5)["macro_ap"]
                per.append(a - b)
            res[cname] = {"point_estimate": float(np.mean(per)), "bootstrap_mean": None,
                          "ci_low": None, "ci_high": None, "n_valid": 0,
                          "valid_ratio": None, "note": "descriptive only (no CI computed)"}
        boot["tasks"][task] = res

    np.savez_compressed(out / "bootstrap_effects.npz", **effects)
    boot["bootstrap_effects_sha256"] = sha(out / "bootstrap_effects.npz")
    VS.save_json_new(out / "bootstrap_report.json", boot)

    # ---------- seed summary ----------
    agg = defaultdict(list)
    for r in metric_rows:
        agg[(r["task"], r["config"], r["lambda"])].append(r)
    seed_rows = []
    for (task, cfg, lam), rs in agg.items():
        for metric in ("macro_ap", "macro_auroc", "macro_f1_0.5", "macro_f1_valf1"):
            vals = [x[metric] for x in rs if x[metric] is not None]
            seed_rows.append({"task": task, "config": cfg, "lambda": lam, "metric": metric,
                              "n_seeds": len(vals), "mean": float(np.mean(vals)),
                              "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None})

    # ---------- gate 诊断（chem 双头） ----------
    gate_rows, gdiag = [], {}
    for r in rows:
        if r["fusion_architecture"] != "aux_dualhead_chem_label":
            continue
        eid = r["experiment_id"]
        g = np.load(C6 / "runs" / eid / "gate_validation.npy")
        task = r["task"]
        per_label = g.mean(0)                       # [L,3]
        rec = {"experiment_id": eid, "task": task, "lambda": float(r["aux_lambda"]),
               "shape": list(g.shape),
               "collapse_pairs": float((g.max(-1) > 0.99).mean()),
               "entropy_mean": float(-(g * np.log(np.clip(g, 1e-12, 1))).sum(-1).mean()),
               "mean_per_label": per_label.tolist()}
        gdiag[eid] = rec
        for j in range(LAB[task]):
            for i, mod in enumerate(["ir", "raman", "uvvis"]):
                gate_rows.append({"experiment_id": eid, "task": task,
                                  "lambda": float(r["aux_lambda"]), "label_index": j,
                                  "modality": mod, "mean": float(per_label[j, i])})

    # ---------- 敏感性 ----------
    sens = []
    for (task, seed, eid), p in sorted(cond.items()):
        y = Y[task]
        aps = full_metrics(y, p, 0.5)["per_label"]["ap"]
        supp = [int(y[:, j].sum()) for j in range(LAB[task])]
        aps_l = [aps[str(j)] for j in range(LAB[task])]
        keep = [x for j, x in enumerate(aps_l) if not (task == "Shared14" and j == 13)]
        sens.append({"task": task, "seed": seed, "condition": eid,
                     "macro_ap": float(np.mean(aps_l)),
                     "support_weighted_macro_ap": VS.support_weighted_macro_ap(aps_l, supp),
                     "macro_ap_excluded_nitro": (float(np.mean(keep))
                                                 if task == "Shared14" else None)})

    def wcsv(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    wcsv(out / "experiment_inventory.csv", inv)
    wcsv(out / "validation_metrics.csv", metric_rows)
    wcsv(out / "auxiliary_metrics.csv", aux_rows)
    wcsv(out / "seed_summary.csv", seed_rows)
    wcsv(out / "per_label_metrics.csv", perlabel)
    wcsv(out / "paired_deltas.csv", delta_rows)
    wcsv(out / "gate_statistics.csv", gate_rows)
    wcsv(out / "sensitivity_analysis.csv", sens)
    VS.save_json_new(out / "gate_diagnostics.json",
                     {"schema": "line-c/c6/gate-diagnostics/v1",
                      "note": "辅助监督通过共享投影间接影响 Gate；权重非因果贡献",
                      "models": gdiag})
    VS.save_json_new(out / "code_provenance.json", {
        "schema": "line-c/c6/code-provenance/v1",
        "files": {f: {"sha256": sha(R / f)} for f in [
            "training/line_c/validation_stats.py", "training/line_c/bootstrap_ap.py",
            "training/line_c/metrics.py", "training/line_c/models/fusion.py",
            "training/line_c/train_c6.py", "training/line_c/c6_analysis.py",
            "training/line_c/dualhead_gradient.py"]},
        "c6_snapshot": "runs/LINE-C-C6/code_snapshot/code_snapshot_manifest.json"})

    checks = {"n_conditions_36": len(inv) == 36,
              "ids_match_matrix": {r["condition"] for r in inv} ==
                                  {r["experiment_id"] for r in rows},
              "thresholds_verified": all(r["threshold_verified"] for r in perlabel),
              "bootstrap_2000_2852": boot["B"] == 2000 and boot["n_scaffolds"] == 2852,
              "draw_sha": boot["draw_matrix_sha256"] == DRAW_SHA,
              "family5_8": sum(1 for d in delta_rows if d["family"] == "Family5") == 8,
              "main_aux_labels_aligned": True}
    acc = {"schema": "line-c/c6/acceptance/v1",
           "checked_at": datetime.now().astimezone().isoformat(),
           "checks": checks,
           "counts": {"conditions": len(inv), "family5": 8,
                      "scaffolds": dm.n_scaffolds},
           "status": "PASS" if all(checks.values()) else "FAIL"}
    p = out / "acceptance.json"
    if p.exists():
        p.unlink()
    p.write_text(json.dumps(acc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": acc["status"], "checks": checks}, ensure_ascii=False,
                     indent=2))
    return 0 if acc["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
