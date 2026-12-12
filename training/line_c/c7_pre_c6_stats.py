"""C7-PRE：补齐 C6 逐标签与探索性 Bootstrap 资产（复用共用 draw，不覆盖 C6-ANALYSIS）。"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c import validation_stats as VS  # noqa: E402
from training.line_c.metrics import full_metrics  # noqa: E402

R = C.REPO
C6 = R / "runs" / "LINE-C-C6"
C2R1 = R / "runs/LINE-C-C2-VERIFY-R1"
DRAW_SHA = "e52fe75827abab6c6fe6d2c21b92e6532678d40ffb725e759031d3cfbdca8feb"
SEEDS = [42, 123, 2026]
LAB = {"Shared14": 14, "UVSPEC15": 15}
BEST = {"Shared14": "IR", "UVSPEC15": "Raman"}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C7-PRE")
    args = ap.parse_args()
    out = R / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    val_ri = C.load_split("val")
    Y = {"Shared14": np.asarray(np.load(C.LABELS["Shared14"]["path"])[val_ri], np.float32),
         "UVSPEC15": np.asarray(np.load(C.LABELS["UVSPEC15"]["path"])[val_ri], np.float32)}

    def eid(task, seed, cfg, lam):
        tag = "AUX_DUALHEAD_CONCAT" if cfg == "concat" else "AUX_DUALHEAD_CHEM_LABEL"
        lt = {0.0: "L00", 0.1: "L01", 0.3: "L03", 1.0: "L10"}[lam]
        return f"LC-C6-{tag}-IR_Raman_UVVIS-{lt}-{task}-S{seed}"

    def ref(task, seed, short):
        if short == "best_single":
            n = f"BEST_SINGLE|{BEST[task]}|{task}|S{seed}"
            return np.load(C2R1 / "conditions" / n.replace("|", "_") / "validation_probabilities.npy")
        if short == "c2":
            return np.load(R / "runs/LINE-C-C2/runs" /
                           f"LC-C2-CONCAT_MLP-IR_Raman_UVVIS-{task}-S{seed}" /
                           "validation_probabilities.npy")
        return np.load(R / "runs/LINE-C-C5/runs" /
                       f"LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS-{task}-S{seed}" /
                       "validation_probabilities.npy")

    scaf = pd.read_csv(R / "processed/qm9s/prepared/qm9s_manifest_with_modality_validity.csv",
                       usecols=["row_index", "murcko_scaffold"])
    smap = dict(zip(scaf["row_index"].astype(int), scaf["murcko_scaffold"]))
    dm = VS.build_draw_matrix(C2R1 / "scaffold_draw_matrix.npy", val_ri, smap, DRAW_SHA, 2852)

    fam5 = [("concat_l01_l00", "concat", 0.1, 0.0), ("concat_l03_l00", "concat", 0.3, 0.0),
            ("concat_l10_l00", "concat", 1.0, 0.0), ("chem_l03_l00", "chem", 0.3, 0.0)]
    expl = [("concat_l00_vs_c2", "concat", 0.0, "c2"),
            ("chem_l00_vs_c5", "chem", 0.0, "c5"),
            ("chem_l03_vs_c5", "chem", 0.3, "c5"),
            ("concat_l01_vs_c2", "concat", 0.1, "c2"),
            ("concat_l03_vs_c2", "concat", 0.3, "c2"),
            ("concat_l10_vs_c2", "concat", 1.0, "c2")]

    per_label_effects, family_reports = {}, {}
    macro_effects, expl_reports = {}, {}
    for task in ("Shared14", "UVSPEC15"):
        needs = {}
        for cfg, lam in (("concat", 0.0), ("concat", 0.1), ("concat", 0.3), ("concat", 1.0),
                         ("chem", 0.0), ("chem", 0.3)):
            for s in SEEDS:
                needs[(s, eid(task, s, cfg, lam))] = np.load(
                    C6 / "runs" / eid(task, s, cfg, lam) / "validation_probabilities.npy")
        for s in SEEDS:
            needs[(s, "__c2__")] = ref(task, s, "c2")
            needs[(s, "__c5__")] = ref(task, s, "c5")
            needs[(s, "__best__")] = ref(task, s, "best_single")
        prep = {k: VS.prepare_labels(Y[task], v) for k, v in needs.items()}
        # 单次遍历：逐标签 AP 向量
        per_draw_labels = {}      # key -> [B, L]
        for key, p in prep.items():
            arr = np.full((dm.B, LAB[task]), np.nan, dtype=np.float32)
            for b in range(dm.B):
                w = dm.weights(b, len(val_ri))
                for j in range(LAB[task]):
                    v = VS.label_ap_prepared(p, j, w)
                    if v is not None:
                        arr[b, j] = v
            per_draw_labels[key] = arr
        # Family5 逐标签
        for cname, cfg, lam, base in fam5:
            a_keys = [(s, eid(task, s, cfg, lam)) for s in SEEDS]
            b_keys = [(s, eid(task, s, cfg, base)) for s in SEEDS]
            A = np.stack([per_draw_labels[k] for k in a_keys], 0)     # [3,B,L]
            Bm = np.stack([per_draw_labels[k] for k in b_keys], 0)
            with np.errstate(all="ignore"):
                d = np.nanmean(A - Bm, axis=0)                        # [B,L]
            valid = (~np.isnan(d)).astype(np.int8)
            per_label_effects[f"{task}|{cname}"] = d.astype(np.float32)
            per_label_effects[f"{task}|{cname}|valid"] = valid
            entry = {}
            for j in range(LAB[task]):
                col = d[:, j]; good = col[~np.isnan(col)]
                pts = []
                for s in SEEDS:
                    pa = full_metrics(Y[task], needs[(s, eid(task, s, cfg, lam))],
                                      0.5)["per_label"]["ap"][str(j)]
                    pb = full_metrics(Y[task], needs[(s, eid(task, s, cfg, base))],
                                      0.5)["per_label"]["ap"][str(j)]
                    pts.append(pa - pb)
                entry[str(j)] = {
                    "point_estimate": float(np.mean(pts)),
                    "bootstrap_mean": float(np.mean(good)) if good.size else None,
                    "ci_low": float(np.percentile(good, 2.5)) if good.size else None,
                    "ci_high": float(np.percentile(good, 97.5)) if good.size else None,
                    "n_valid": int(good.size),
                    "valid_ratio": round(float(good.size / dm.B), 4),
                    "support": int(Y[task][:, j].sum()),
                    "unstable": good.size / dm.B < 0.90,
                    "unstable_nitro": bool(task == "Shared14" and j == 13)}
            family_reports[f"{task}|{cname}"] = entry
        # 探索性 Macro
        for cname, cfg, lam, refk in expl:
            a_keys = [(s, eid(task, s, cfg, lam)) for s in SEEDS]
            b_keys = [(s, f"__{refk}__") for s in SEEDS]
            with np.errstate(all="ignore"):
                A = np.nanmean(np.stack([per_draw_labels[k].mean(1) for k in a_keys]), 0)
                Bm = np.nanmean(np.stack([per_draw_labels[k].mean(1) for k in b_keys]), 0)
            eff = A - Bm
            valid = (~np.isnan(eff)).astype(np.int8)
            good = eff[valid == 1]
            pts = []
            for s in SEEDS:
                pa = full_metrics(Y[task], needs[(s, eid(task, s, cfg, lam))], 0.5)["macro_ap"]
                pb = full_metrics(Y[task], needs[(s, f"__{refk}__")], 0.5)["macro_ap"]
                pts.append(pa - pb)
            macro_effects[f"{task}|{cname}"] = eff.astype(np.float32)
            macro_effects[f"{task}|{cname}|valid"] = valid
            expl_reports[f"{task}|{cname}"] = {
                "point_estimate": float(np.mean(pts)),
                "bootstrap_mean": float(np.mean(good)) if good.size else None,
                "ci_low": float(np.percentile(good, 2.5)) if good.size else None,
                "ci_high": float(np.percentile(good, 97.5)) if good.size else None,
                "n_valid": int(valid.sum()),
                "valid_ratio": round(float(valid.mean()), 4)}

    np.savez_compressed(out / "c6_per_label_bootstrap_effects.npz", **per_label_effects)
    np.savez_compressed(out / "c6_exploratory_bootstrap_effects.npz", **macro_effects)
    pl_report = {"schema": "line-c/c7-pre/c6-per-label-bootstrap/v1",
                 "draw_matrix_sha256": DRAW_SHA, "B": dm.B, "n_scaffolds": dm.n_scaffolds,
                 "note": "8 组 Family5 正式对照的 [B,L] 逐标签效应与有效标记",
                 "arrays": {k: list(v.shape) for k, v in per_label_effects.items()},
                 "entries": family_reports}
    ex_report = {"schema": "line-c/c7-pre/c6-exploratory-bootstrap/v1",
                 "draw_matrix_sha256": DRAW_SHA, "B": dm.B,
                 "note": "12 组 Task×探索性对照的 Macro-AP 逐次效应与有效标记",
                 "arrays": {k: list(v.shape) for k, v in macro_effects.items()},
                 "entries": expl_reports}
    (out / "c6_per_label_bootstrap_report.json").write_text(
        json.dumps(pl_report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "c6_exploratory_bootstrap_report.json").write_text(
        json.dumps(ex_report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {"schema": "line-c/c7-pre/c6-statistical-supplement/v1",
               "created_at": datetime.now().astimezone().isoformat(),
               "problems": ["C6 bootstrap_effects.npz 仅含 8 组 Family5 Macro-AP 效应",
                            "缺少 Family5 的 [B,L] 逐标签效应",
                            "缺少 12 组探索性 Task×对照 Macro-AP 逐次效应"],
               "assets": {"per_label_effects": sha(out / "c6_per_label_bootstrap_effects.npz"),
                          "per_label_report": sha(out / "c6_per_label_bootstrap_report.json"),
                          "exploratory_effects": sha(out / "c6_exploratory_bootstrap_effects.npz"),
                          "exploratory_report": sha(out / "c6_exploratory_bootstrap_report.json")},
               "valid_repetitions": {"Shared14": 1963, "UVSPEC15": 2000},
               "policy": "主指标整次 undefined；逐标签 undefined 仅在标签层标记"}
    (out / "c6_statistical_supplement.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "OK",
                      "per_label_arrays": len(per_label_effects),
                      "exploratory_arrays": len(macro_effects)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
