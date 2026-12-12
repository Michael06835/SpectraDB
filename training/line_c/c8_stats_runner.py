"""Unit B 统计 CLI：资产加载 + 统计核心调用 + 落盘 + 报告表。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import c8_statistics as S  # noqa: E402

R = Path(r"E:\Projects\曦源计划\数据\SpectraDB")
RUN = R / "runs/LINE-C-C8-UNIT-A-R1/validation"
REF = R / "runs/LINE-C-C7-VERIFY-R1"
MATRIX_CSV = R / "runs/LINE-C-C0-PROTOCOL-FINAL/experiment_matrix.csv"
DRAW_NPY = R / "runs/LINE-C-C2-VERIFY-R1/scaffold_draw_matrix.npy"
DRAW_SHA = "e52fe75827abab6c6fe6d2c21b92e6532678d40ffb725e759031d3cfbdca8feb"
OUT = R / "runs/LINE-C-C8-UNIT-B"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ah(a) -> str:
    return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def matrix_rows():
    with open(MATRIX_CSV, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows


def parse_thresholds(path: Path, names) -> np.ndarray:
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw = raw.get("thresholds", raw)
    out = {}
    for k, v in raw.items():
        val = v.get("threshold") if isinstance(v, dict) else v
        idx = names.index(k) if k in names else int(k)
        require(0.0 < float(val) < 1.0, f"threshold range {k}")
        require(idx not in out, f"dup {idx}")
        out[idx] = float(val)
    require(sorted(out) == list(range(len(names))), f"label set {path.name}")
    return np.array([out[i] for i in range(len(names))], dtype=float)


def load_real():
    reg = {r["experiment_id"]: r for r in csv.DictReader(
        open(REF / "c8_threshold_registry.csv", encoding="utf-8"))}
    ids, y, p, thr, names = [], {}, {}, {}, {}
    for d in sorted((RUN / "conditions").iterdir()):
        eid = d.name
        require(eid in reg, f"unknown {eid}")
        man = json.loads((d / "source_manifest.json").read_text(encoding="utf-8"))
        prob = np.load(d / "probabilities.npy")
        lab = np.load(d / "labels.npy")
        nm = json.loads((d / "label_names.json").read_text(encoding="utf-8"))
        require(ah(prob) == man["probs_sha256"], f"prob sha {eid}")
        require(ah(lab) == man["labels_sha256"], f"label sha {eid}")
        tp = R / reg[eid]["threshold_source"]
        require(sha(tp) == reg[eid]["thresholds_sha256"], f"thr sha {eid}")
        ids.append(eid); y[eid] = lab; p[eid] = prob; names[eid] = nm
        thr[eid] = parse_thresholds(tp, nm)
    return ids, y, p, thr, names


def scaffolds_real(ri_check=None):
    with open(REF / "per_label_metrics.csv", encoding="utf-8-sig") as f:
        pass
    import pandas as pd
    m = pd.read_csv(R / "processed/qm9s/prepared/qm9s_manifest_with_modality_validity.csv",
                    usecols=["row_index", "murcko_scaffold"])
    smap = dict(zip(m["row_index"].astype(int), m["murcko_scaffold"]))
    ri = np.load(RUN / "conditions" / "LC-C2-CONCAT_MLP-IR_Raman-Shared14-S42" /
                 "row_index.npy")
    require(len(ri) == 12981, "row count")
    sc = [smap[int(i)] for i in ri]
    require(all(isinstance(s, str) and s.strip() for s in sc), "bad scaffold")
    return ri, np.array(sc, dtype=object)


def run(ids, y, p, thr, names, scaffolds, draws, matrix, out: Path):
    reg_ids = {r["experiment_id"]: r for r in matrix
               if "C8_test_once" in r["evaluation_rule"]}
    require(set(ids) == set(reg_ids) and len(ids) == 180, "inventory mismatch")
    W, clust = S.scaffold_weights(scaffolds, draws)
    stats = {eid: S.score_statistics(y[eid], p[eid], thr[eid], W) for eid in ids}
    registry = S.register(matrix)
    out.mkdir(parents=True, exist_ok=True)
    contrast_rows, effects = [], {}
    for (task, fam, name), terms in registry.items():
        per_seed, mean = S.contrast(stats, terms, "macro_ap")
        summ = S.summarize(mean)
        row = {"task": task, "family": fam, "contrast": name,
               "point_estimate": summ["point_estimate"],
               "bootstrap_mean": summ.get("bootstrap_mean"),
               "ci_low": summ.get("ci_low"), "ci_high": summ.get("ci_high"),
               "n_valid": summ.get("n_valid"), "valid_ratio": summ.get("valid_ratio"),
               "unstable": summ.get("unstable"),
               "n_draws": int(len(mean) - 1),
               "operands": json.dumps({str(s): [e for e, _ in terms[s]] for s in S.SEEDS})}
        for s in S.SEEDS:
            row[f"seed_{s}"] = float(per_seed[S.SEEDS.index(s)][0])
        contrast_rows.append(row)
        effects[f"{task}|{fam}|{name}"] = mean.astype(np.float32)
        _, perlabel = S.contrast(stats, terms, "ap")
        effects[f"{task}|{fam}|{name}|per_label"] = np.asarray(perlabel, np.float32)
    np.savez_compressed(out / "bootstrap_effects.npz", **effects)
    with open(out / "contrast_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(contrast_rows[0].keys()))
        w.writeheader(); w.writerows(contrast_rows)
    (out / "contrast_registry.json").write_text(json.dumps(
        {f"{t}|{fm}|{n}": {str(s): [e for e, _ in ops]
                           for s, ops in terms.items()}
         for (t, fm, n), terms in registry.items()}, indent=2), encoding="utf-8")
    # point metrics per condition
    with open(out / "condition_point_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["experiment_id", "task", "macro_ap", "macro_auroc",
                    "micro_f1_0.5", "macro_f1_0.5", "micro_f1_valf1",
                    "macro_f1_valf1"])
        for eid in ids:
            st = stats[eid]
            rows = [eid, reg_ids[eid]["task"]]
            rows.append(float(st["macro_ap"][0]))
            rows.append(float(st["macro_auroc"][0]))
            w.writerow([rows[0], rows[1], rows[2], rows[3],
                        float(st["micro_f1_05"][0]), float(st["macro_f1_05"][0]),
                        float(st["micro_f1_valf1"][0]), float(st["macro_f1_valf1"][0])])
    # per-label + sensitivities
    pl_rows, sens_rows = [], []
    for eid in ids:
        st = stats[eid]
        for j in range(len(names[eid])):
            pl: dict = {"experiment_id": eid, "label": names[eid][j]}
            for k in ("ap", "auroc", "f1_05", "f1_valf1", "support", "prevalence",
                      "ap_minus_prevalence"):
                pl[k] = float(st[k][0][j]) if np.isfinite(st[k][0][j]) else None
            pl_rows.append(pl)
        sn = S.sensitivities(st, names[eid])
        sens_rows.append({"experiment_id": eid,
                          "support_weighted_macro_ap": float(sn["support_weighted_macro_ap"][0])
                          if np.isfinite(sn["support_weighted_macro_ap"][0]) else None,
                          "macro_ap_exclude_nitro": float(sn["macro_ap_exclude_nitro"][0])
                          if np.isfinite(sn["macro_ap_exclude_nitro"][0]) else None})
    for name, rows_ in (("condition_per_label_metrics.csv", pl_rows),
                        ("sensitivity_analysis.csv", sens_rows)):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_[0].keys()))
            w.writeheader(); w.writerows(rows_)
    (out / "draw_manifest.json").write_text(json.dumps({
        "n_draws": int(draws.shape[0]), "n_clusters": int(len(clust)),
        "scaffold_sha256": ah(np.array(list(scaffolds), dtype=object).astype(str)),
        "draw_sha256": ah(draws), "W_sha256": ah(W),
        "row0_is_point_estimate": True}, indent=2), encoding="utf-8")
    return stats, contrast_rows


def compare_reference(rows, ref_path: Path):
    ref = json.loads(ref_path.read_text(encoding="utf-8"))["validation_macro_ap_engineering_results"]
    diffs = []
    for r in rows:
        key = f"{r['task']}|{r['family']}|{r['contrast']}"
        if key in ref:
            a = ref[key]["point_estimate"]
            diffs.append({"key": key, "ref": a, "got": r["point_estimate"],
                          "diff": abs(a - r["point_estimate"]),
                          "ci_low_diff": abs(ref[key]["ci_low"] - r["ci_low"])
                          if r["ci_low"] is not None else None})
    return diffs


def synthetic(B=2000, n=40):
    rng = np.random.default_rng(20261207)
    rows = matrix_rows()
    ids = [r["experiment_id"] for r in rows if "C8_test_once" in r["evaluation_rule"]]
    names = {"Shared14": json.loads((R / "processed/qm9s/prepared/"
                                     "functional_group_label_names.json").read_text(encoding="utf-8")),
             "UVSPEC15": json.loads((R / "processed/qm9s/prepared/"
                                     "uvspec15_label_names.json").read_text(encoding="utf-8"))}
    y, p, thr = {}, {}, {}
    task_of = {r["experiment_id"]: r["task"] for r in rows}
    for eid in ids:
        task = task_of[eid]
        L = len(names[task])
        yy = (rng.random((n, L)) > 0.5).astype(np.float32)
        for j in range(L):
            if j % 7 == 0:
                yy[:, j] = 0
            elif j % 11 == 0:
                yy[:, j] = 1
        pp = rng.random((n, L)).astype(np.float32)
        if eid.endswith("S42"):
            pp[:, 0] = 0.5  # ties
        y[eid] = yy; p[eid] = pp
        thr[eid] = np.full(L, 0.5)
        names[eid] = names[task]
    scaffolds = np.array([f"s{(i*7)%5}" for i in range(n)], dtype=object)
    draws = rng.integers(0, 5, size=(B, 5)).astype(np.int32)
    return ids, y, p, thr, names, scaffolds, draws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["real", "synthetic"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--bootstrap", type=int, default=0)
    ap.add_argument("--reference", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else OUT / a.cmd
    if out.is_absolute() is False:
        out = R / out
    if a.cmd == "real":
        ids, y, p, thr, names = load_real()
        ri, sc = scaffolds_real()
        draws_full = np.load(DRAW_NPY)
        require(sha(DRAW_NPY) == DRAW_SHA, "draw sha")
        B = a.bootstrap or 20
        draws = draws_full[:B]
        stats, rows = run(ids, y, p, thr, names, sc, draws, matrix_rows(), out)
        diffs = compare_reference(rows, Path(a.reference)) if a.reference else []
        (out / "reference_compare.json").write_text(json.dumps({
            "n": len(diffs),
            "max_point_diff": max((d["diff"] for d in diffs), default=None),
            "max_ci_low_diff": max((d["ci_low_diff"] for d in diffs
                                    if d["ci_low_diff"] is not None), default=None),
            "rows": diffs}, indent=2), encoding="utf-8")
        print(json.dumps({"n_conditions": len(ids), "n_draws": B,
                          "contrasts": len(rows),
                          "max_point_diff": max((d["diff"] for d in diffs), default=None)},
                         indent=2))
    else:
        ids, y, p, thr, names, sc, draws = synthetic(a.bootstrap or 2000)
        stats, rows = run(ids, y, p, thr, names, sc, draws, matrix_rows(), out)
        print(json.dumps({"n_conditions": len(ids), "n_draws": draws.shape[0],
                          "contrasts": len(rows)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
