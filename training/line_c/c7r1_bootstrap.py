"""C7-R1：为 20 组 C7 正式对照补齐 [B,L] 逐标签 Bootstrap 效应。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c import validation_stats as VS  # noqa: E402

R = C.REPO
C2R1 = R / "runs/LINE-C-C2-VERIFY-R1"
DRAW_SHA = "e52fe75827abab6c6fe6d2c21b92e6532678d40ffb725e759031d3cfbdca8feb"
LAB = {"Shared14": 14, "UVSPEC15": 15}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C7-VERIFY-R1")
    args = ap.parse_args()
    out = R / args.out_dir
    val_ri = C.load_split("val")
    Y = {"Shared14": np.asarray(np.load(C.LABELS["Shared14"]["path"])[val_ri], np.float32),
         "UVSPEC15": np.asarray(np.load(C.LABELS["UVSPEC15"]["path"])[val_ri], np.float32)}
    scaf = pd.read_csv(R / "processed/qm9s/prepared/qm9s_manifest_with_modality_validity.csv",
                       usecols=["row_index", "murcko_scaffold"])
    smap = dict(zip(scaf["row_index"].astype(int), scaf["murcko_scaffold"]))
    dm = VS.build_draw_matrix(C2R1 / "scaffold_draw_matrix.npy", val_ri, smap, DRAW_SHA, 2852)

    def nm(task, seed, short):
        base = f"-{task}-S{seed}"
        return {"sample_gate": f"LC-C3-SAMPLE_GATE-IR_Raman_UVVIS{base}",
                "capacity_mlp": f"LC-C7-CAPACITY_MATCHED_MLP-IR_Raman_UVVIS{base}",
                "concat_proj": f"LC-C7-CONCAT_PROJ-IR_Raman_UVVIS{base}",
                "concat_mlp_3m": f"LC-C2-CONCAT_MLP-IR_Raman_UVVIS{base}",
                "concat_linear_3m": f"LC-C2-CONCAT_LINEAR-IR_Raman_UVVIS{base}",
                "static_weight": f"LC-C3-STATIC_WEIGHT-IR_Raman_UVVIS{base}",
                "best_single": f"BEST_SINGLE|{'IR' if task=='Shared14' else 'Raman'}|{task}|S{seed}",
                "chem_label_gate": f"LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS{base}",
                "mask_ir": f"LC-C7-MASK-IR-CHEM_LABEL_GATE-{task}-S{seed}",
                "mask_uv": f"LC-C7-MASK-UVVIS-CHEM_LABEL_GATE-{task}-S{seed}"}[short]

    def probs(task, seed, short):
        n = nm(task, seed, short)
        if short == "best_single":
            return np.load(C2R1 / "conditions" / n.replace("|", "_") / "validation_probabilities.npy")
        if short.startswith("mask_"):
            return np.load(R / "runs/LINE-C-C7/conditions" / n / "validation_probabilities.npy")
        if short in ("capacity_mlp", "concat_proj"):
            return np.load(R / "runs/LINE-C-C7/runs" / n / "validation_probabilities.npy")
        if short.startswith("concat"):
            return np.load(R / "runs/LINE-C-C2/runs" / n / "validation_probabilities.npy")
        if short in ("sample_gate", "static_weight"):
            return np.load(R / "runs/LINE-C-C3/runs" / n / "validation_probabilities.npy")
        return np.load(R / "runs/LINE-C-C5/runs" / n / "validation_probabilities.npy")

    contrasts = [("sample_gate", "capacity_mlp"), ("capacity_mlp", "concat_mlp_3m"),
                 ("capacity_mlp", "best_single"), ("concat_proj", "concat_mlp_3m"),
                 ("concat_proj", "concat_linear_3m"), ("concat_proj", "static_weight"),
                 ("concat_proj", "sample_gate"), ("concat_proj", "best_single"),
                 ("chem_label_gate", "mask_ir"), ("chem_label_gate", "mask_uv")]
    effects, report = {}, {"schema": "line-c/c7-r1/per-label-bootstrap/v1",
                           "draw_matrix_sha256": DRAW_SHA, "B": dm.B,
                           "n_scaffolds": dm.n_scaffolds, "entries": {}}
    for task in ("Shared14", "UVSPEC15"):
        for a, b in contrasts:
            prep_a = [VS.prepare_labels(Y[task], probs(task, s, a)) for s in (42, 123, 2026)]
            prep_b = [VS.prepare_labels(Y[task], probs(task, s, b)) for s in (42, 123, 2026)]
            eff = np.full((dm.B, LAB[task]), np.nan, dtype=np.float32)
            valid = np.zeros((dm.B, LAB[task]), dtype=np.int8)
            entry = {}
            for j in range(LAB[task]):
                e, v = VS.paired_bootstrap_labels(prep_a, prep_b, j, dm, len(val_ri))
                eff[:, j] = e
                valid[:, j] = v
                good = e[v == 1]
                from training.line_c.metrics import full_metrics
                pts = [full_metrics(Y[task], probs(task, s, a), 0.5)["per_label"]["ap"][str(j)]
                       - full_metrics(Y[task], probs(task, s, b), 0.5)["per_label"]["ap"][str(j)]
                       for s in (42, 123, 2026)]
                entry[str(j)] = {"point_estimate": float(np.mean(pts)),
                                 "bootstrap_mean": float(np.mean(good)) if good.size else None,
                                 "ci_low": float(np.percentile(good, 2.5)) if good.size else None,
                                 "ci_high": float(np.percentile(good, 97.5)) if good.size else None,
                                 "n_valid": int(good.size),
                                 "valid_ratio": round(float(v.mean()), 4),
                                 "support": int(Y[task][:, j].sum()),
                                 "unstable": bool(v.mean() < 0.90),
                                 "nitro": bool(task == "Shared14" and j == 13)}
            effects[f"{task}|{a}-{b}"] = eff
            effects[f"{task}|{a}-{b}|valid"] = valid
            report["entries"][f"{task}|{a}-{b}"] = entry
    np.savez_compressed(out / "c7_per_label_bootstrap_effects.npz", **effects)
    (out / "c7_per_label_bootstrap_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"groups": len(report["entries"]),
                      "arrays": len(effects)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
