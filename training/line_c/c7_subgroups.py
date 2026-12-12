"""C7 结构子群分析（修正分箱：QM9S 重原子数仅 1–9）。"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c.metrics import full_metrics  # noqa: E402

R = C.REPO
OUT = R / "runs" / "LINE-C-C7-ANALYSIS"
LAB = {"Shared14": 14, "UVSPEC15": 15}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C7-ANALYSIS")
    args = ap.parse_args()
    out = R / args.out_dir
    val_ri = C.load_split("val")
    Y = {"Shared14": np.asarray(np.load(C.LABELS["Shared14"]["path"])[val_ri], np.float32),
         "UVSPEC15": np.asarray(np.load(C.LABELS["UVSPEC15"]["path"])[val_ri], np.float32)}
    lib = pd.read_csv(R / "processed/qm9s/structures/qm9s_structure_library.csv",
                      encoding="utf-8")
    lib.columns = [c.lstrip("\ufeff") for c in lib.columns]
    lib = lib.set_index("row_index")
    heavy = lib.loc[val_ri, "heavy_atom_count"].to_numpy()
    arom = lib.loc[val_ri, "aromatic_ring_count"].to_numpy()
    subs = {"heavy_atoms_le5": heavy <= 5,
            "heavy_atoms_ge8": heavy >= 8,
            "aromatic_ring_ge1": arom >= 1}
    rows = []
    for task in ("Shared14", "UVSPEC15"):
        for seed in (42, 123, 2026):
            n = lambda short: np.load(
                R / ("runs/LINE-C-C7/runs" if short in ("concat_proj", "capacity_mlp")
                     else "runs/LINE-C-C5/runs") /
                {"concat_proj": f"LC-C7-CONCAT_PROJ-IR_Raman_UVVIS-{task}-S{seed}",
                 "capacity_mlp": f"LC-C7-CAPACITY_MATCHED_MLP-IR_Raman_UVVIS-{task}-S{seed}",
                 "chem": f"LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS-{task}-S{seed}"}[short]
                / "validation_probabilities.npy")
            base = np.load(R / "runs/LINE-C-C5/runs" /
                           f"LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS-{task}-S{seed}" /
                           "validation_probabilities.npy")
            ir = np.load(R / "runs/LINE-C-C7/conditions" /
                         f"LC-C7-MASK-IR-CHEM_LABEL_GATE-{task}-S{seed}" /
                         "validation_probabilities.npy")
            uv = np.load(R / "runs/LINE-C-C7/conditions" /
                         f"LC-C7-MASK-UVVIS-CHEM_LABEL_GATE-{task}-S{seed}" /
                         "validation_probabilities.npy")
            for name, mask in subs.items():
                sel = np.where(mask)[0]
                y = Y[task][sel]
                if len(sel) < 50:
                    continue
                mb = full_metrics(y, base[sel], 0.5)["macro_ap"]
                mi = full_metrics(y, ir[sel], 0.5)["macro_ap"]
                mu = full_metrics(y, uv[sel], 0.5)["macro_ap"]
                rows.append({"task": task, "seed": seed, "subgroup": name,
                             "n": int(len(sel)),
                             "heavy_atom_range": (f"{int(heavy[sel].min())}-"
                                                  f"{int(heavy[sel].max())}"),
                             "macro_ap_normal": mb,
                             "macro_ap_mask_ir": mi, "macro_ap_mask_uv": mu,
                             "delta_mask_ir": mb - mi, "delta_mask_uv": mb - mu,
                             "note": "探索性；分箱依据结构库静态字段（重原子数 1–9、芳环数），"
                                     "非 C0 预登记；不使用全局 scaffold draw"})
    with open(out / "structure_subgroup_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(pd.DataFrame(rows).groupby(["task", "subgroup"]).agg(
        n=("n", "first"), d_ir=("delta_mask_ir", "mean"),
        d_uv=("delta_mask_uv", "mean")).to_string())


if __name__ == "__main__":
    main()
