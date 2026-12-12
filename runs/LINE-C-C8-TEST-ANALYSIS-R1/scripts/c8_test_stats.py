"""C8 正式 Test 离线统计与报告（FORMAL_TEST_EXPLORATORY）。

输入：runs/LINE-C-C8-TEST-PREDICTIONS（不重新推断）。
输出：runs/LINE-C-C8-TEST-ANALYSIS。
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import c8_statistics as S  # noqa: E402
from training.line_c import common as C  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import load_matrix_rows  # noqa: E402

R = C.REPO
PRED = R / "runs/LINE-C-C8-TEST-PREDICTIONS"
OUT = Path(__file__).resolve().parents[2] / "runs/LINE-C-C8-TEST-ANALYSIS-R1"
REG = R / "runs/LINE-C-C7-VERIFY-R1/c8_threshold_registry.csv"
HIST = R / "runs/LINE-C-C8-UNIT-B-R2/report"
FORMAL = "FORMAL_TEST_EXPLORATORY"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_conditions():
    reg = {r["experiment_id"]: r for r in csv.DictReader(open(REG, encoding="utf-8"))}
    data = {}
    for d in sorted((PRED / "conditions").iterdir()):
        eid = d.name
        p = np.load(d / "probabilities.npy")
        y = np.load(d / "labels.npy")
        ri = np.load(d / "row_index.npy")
        t = np.load(d / "thresholds.npy")
        names = json.loads((d / "label_names.json").read_text(encoding="utf-8"))
        aux = np.load(d / "aux_probabilities.npy") if (d / "aux_probabilities.npy").exists() else None
        gate = np.load(d / "gate.npy") if (d / "gate.npy").exists() else None
        data[eid] = {"p": p, "y": y, "ri": ri, "t": t, "names": names,
                     "aux": aux, "gate": gate, "reg": reg[eid]}
    return data


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    matrix = list(load_matrix_rows().values())
    rows = [r for r in matrix if "C8_test_once" in r["evaluation_rule"]]
    if len(rows) != 180:
        raise SystemExit("C8 inventory != 180")
    data = load_conditions()
    if set(data) != {r["experiment_id"] for r in rows}:
        raise SystemExit("prediction IDs mismatch")
    import argparse
    scaff_idx = np.load(PRED / "scaffold_index.npy")
    scaffold_ids = np.load(PRED / "scaffold_ids.npy", allow_pickle=True)
    draws = np.load(PRED / "scaffold_draw_matrix.npy")
    if draws.shape != (2000, 2853):
        raise SystemExit("draw matrix shape mismatch")
    scaffolds = scaffold_ids[scaff_idx].astype(str)
    W, clust = S.scaffold_weights(scaffolds, draws)
    if not np.array_equal(np.asarray(clust, dtype=str), scaffold_ids.astype(str)):
        raise SystemExit("scaffold order mismatch vs saved scaffold_ids")
    expect = np.bincount(scaff_idx, minlength=len(scaffold_ids))
    for b in range(0, len(draws), 97):
        if not np.array_equal(W[b + 1], np.bincount(draws[b], minlength=len(scaffold_ids))[scaff_idx]):
            raise SystemExit("W mapping mismatch")
    if not np.all(W[0] == 1):
        raise SystemExit("W[0] must be all ones")
    print(f"W {W.shape} clusters {len(clust)} mapping-ok", flush=True)

    stats, cond_rows = {}, []
    t0 = time.time()
    for i, r in enumerate(sorted(rows, key=lambda x: x["experiment_id"])):
        eid = r["experiment_id"]
        d = data[eid]
        if not np.array_equal(d["ri"], np.load(PRED / "conditions" / eid / "row_index.npy")):
            raise SystemExit("row identity")
        st = S.score_statistics(d["y"], d["p"], d["t"], W)
        st.update(S.sensitivities(st, d["names"]))
        stats[eid] = st
        row = {"experiment_id": eid, "task": r["task"], "seed": int(r["seed"]),
               "config": r["fusion_architecture"]}
        for k in ("macro_ap", "macro_auroc", "macro_f1_05", "macro_f1_valf1",
                  "micro_f1_05", "micro_f1_valf1", "support_weighted_macro_ap",
                  "macro_ap_exclude_nitro"):
            row[k] = float(st[k][0]) if np.isfinite(st[k][0]) else None
        cond_rows.append(row)
        if (i + 1) % 30 == 0:
            print(f"  {i+1}/180 {time.time()-t0:.1f}s", flush=True)

    # 对照
    regs = S.register(matrix)
    eff, flags, crow, plabel = {}, {}, [], []
    for (task, fam, name), ops in regs.items():
        for metric in ("macro_ap", "macro_auroc", "macro_f1_05", "macro_f1_valf1",
                       "micro_f1_05", "micro_f1_valf1"):
            per, mean = S.contrast(stats, ops, metric)
            eff[f"{task}|{fam}|{name}|{metric}"] = mean.astype(np.float64)
            flags[f"{task}|{fam}|{name}|{metric}"] = np.isfinite(mean).astype(np.uint8)
            ss = S.summarize(mean)
            crow.append({"task": task, "family": fam, "contrast": name, "metric": metric,
                         "classification": FORMAL, "B": 2000,
                         **{f"seed_{s}": float(per[i][0]) for i, s in enumerate(S.SEEDS)},
                         **{k: ss.get(k) for k in ("point_estimate", "bootstrap_mean",
                                                   "ci_low", "ci_high", "n_valid",
                                                   "valid_ratio", "unstable")}})
        for metric in ("ap", "f1_05", "f1_valf1", "support", "prevalence"):
            per, mean = S.contrast(stats, ops, metric)
            key = f"{task}|{fam}|{name}|{metric}"
            eff[key] = mean.astype(np.float64)
            flags[key] = np.isfinite(mean).astype(np.uint8)
            if metric in ("ap", "f1_05", "f1_valf1"):
                first = ops[S.SEEDS[0]][0][0]
                for j, lab in enumerate(data[first]["names"]):
                    ss = S.summarize(mean[:, j])
                    plabel.append({"task": task, "family": fam, "contrast": name,
                                   "metric": metric, "label_index": j, "label": lab,
                                   "B": 2000,
                                   "nitro_extremely_unstable": lab == "nitro",
                                   **{k: ss.get(k) for k in ("point_estimate", "ci_low",
                                                             "ci_high", "n_valid",
                                                             "valid_ratio", "unstable")}})
    np.savez_compressed(OUT / "bootstrap_effects.npz", **eff)
    np.savez_compressed(OUT / "bootstrap_valid_flags.npz", **flags)

    def wcsv(name, data_):
        with open(OUT / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data_[0].keys()))
            w.writeheader(); w.writerows(data_)

    wcsv("condition_point_metrics.csv", cond_rows)
    wcsv("contrast_summary.csv", crow)
    wcsv("per_label_contrasts.csv", plabel)

    # 逐标签条件指标
    pl = []
    for eid, st in stats.items():
        for j, lab in enumerate(data[eid]["names"]):
            rec = {"experiment_id": eid, "label_index": j, "label": lab}
            for k in ("ap", "auroc", "f1_05", "f1_valf1", "support", "prevalence"):
                rec[k] = float(st[k][0][j]) if np.isfinite(st[k][0][j]) else None
            for k in ("ap", "f1_05", "f1_valf1"):
                ss = S.summarize(st[k][:, j])
                rec[f"{k}_ci_low"] = ss.get("ci_low")
                rec[f"{k}_ci_high"] = ss.get("ci_high")
                rec[f"{k}_n_valid"] = ss.get("n_valid")
                rec[f"{k}_valid_ratio"] = ss.get("valid_ratio")
            pl.append(rec)
    wcsv("condition_per_label_metrics.csv", pl)

    # HC / C6-AUX
    def get(task, fam, name, metric="macro_ap"):
        for c in crow:
            if (c["task"], c["family"], c["contrast"], c["metric"]) == (task, fam, name, metric):
                return c
        return None

    def direction(c):
        if c is None or c["ci_low"] is None:
            return "na"
        return "positive" if c["ci_low"] > 0 else ("negative" if c["ci_high"] < 0 else "ns")

    hc = {}
    for task in ("Shared14", "UVSPEC15"):
        f1 = [c for c in crow if c["task"] == task and c["family"] == "F1"
              and c["metric"] == "macro_ap"]
        wins = [c["contrast"] for c in f1 if direction(c) == "positive"]
        hc.setdefault("HC1", {})[task] = {
            "status": "SUPPORTED" if wins else "NOT_SUPPORTED", "wins": wins,
            "detail": {c["contrast"]: [c["point_estimate"], c["ci_low"], c["ci_high"]]
                       for c in f1}}
        hc.setdefault("HC2", {})[task] = {
            c["contrast"]: {"delta": c["point_estimate"],
                            "ci": [c["ci_low"], c["ci_high"]], "dir": direction(c)}
            for c in crow if c["task"] == task and c["family"] == "F2"
            and c["metric"] == "macro_ap"}
        hc.setdefault("HC3", {})[task] = {
            "sample-capacity": {"dir": direction(get(task, "HC3", "sample-capacity")),
                                "point": (get(task, "HC3", "sample-capacity") or {}).get("point_estimate")}}
        hc.setdefault("HC4", {})[task] = {
            c["contrast"]: {"delta": c["point_estimate"],
                            "ci": [c["ci_low"], c["ci_high"]], "dir": direction(c)}
            for c in crow if c["task"] == task and c["family"] == "F3"
            and c["metric"] == "macro_ap"}
        hc.setdefault("HC6", {})[task] = {
            "delta_concat": (get(task, "F2", "mlp3-mlp2") or {}).get("point_estimate"),
            "status": "TRIGGERED" if ((get(task, "F2", "mlp3-mlp2") or {})
                                      .get("point_estimate") or 0) < 0 else "NOT_APPLICABLE"}
    hc["HC5"] = {"status": "DESCRIPTIVE",
                 "note": "Gate 权重非因果贡献、非置信度、非完整 XAI"}
    hc["C6_AUX"] = [{"task": c["task"], "contrast": c["contrast"],
                     "delta": c["point_estimate"], "dir": direction(c)}
                    for c in crow if c["family"] == "F5" and c["metric"] == "macro_ap"]
    (OUT / "HC_status.json").write_text(json.dumps(hc, ensure_ascii=False, indent=2),
                                        encoding="utf-8")

    # T9: Test Gate 统计与结构子群（描述性）
    gate_rows = []
    for eid, d in data.items():
        if d["gate"] is None:
            continue
        g = d["gate"]
        for j, lab in enumerate(d["names"]):
            gate_rows.append({"experiment_id": eid, "label_index": j, "label": lab,
                              "ir": float(g[:, j, 0].mean()),
                              "raman": float(g[:, j, 1].mean()),
                              "uvvis": float(g[:, j, 2].mean())})
    wcsv("T9_gate_statistics.csv", gate_rows)
    import pandas as pd
    m = pd.read_csv(R / "processed/qm9s/prepared/"
                    "qm9s_manifest_with_modality_validity.csv",
                    usecols=["row_index", "murcko_scaffold", "heavy_atom_count",
                             "aromatic_ring_count"])
    m = m.set_index("row_index")
    base = "LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS"
    sub_rows = []
    for task in ("Shared14", "UVSPEC15"):
        for seed in (42, 123, 2026):
            eid = f"{base}-{task}-S{seed}"
            d = data[eid]
            ri = d["ri"]
            for name, mask in (("heavy_atoms_ge8", m.loc[ri, "heavy_atom_count"].to_numpy() >= 8),
                               ("aromatic_ring_ge1", m.loc[ri, "aromatic_ring_count"].to_numpy() >= 1)):
                sel = np.where(mask)[0]
                y = d["y"][sel]
                from training.line_c.metrics import full_metrics
                mm = full_metrics(y, d["p"][sel], 0.5)
                sub_rows.append({"task": task, "seed": seed, "subgroup": name,
                                 "n_molecules": int(len(sel)),
                                 "macro_ap": mm["macro_ap"],
                                 "macro_auroc": mm["macro_auroc"]})
    wcsv("T9_structure_subgroups.csv", sub_rows)

    # T7 / T8 / T10 / S1 历史引用
    refs = {}
    for name in ("T7_train_validation_test.csv", "T8_parameters.csv",
                 "T10_mask_interventions.csv", "S1_sensitivity.csv",
                 "T6_paired_ap_historical_intervals.csv"):
        p = (R / "runs/LINE-C-C7-ANALYSIS" / name) if "T10" in name else (HIST / name)
        refs[name] = {"path": str(p.relative_to(R)), "exists": p.exists()}
    (OUT / "historical_refs.json").write_text(json.dumps(refs, indent=2), encoding="utf-8")

    # 资产清单（不含自身）
    assets = {}
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name != "asset_sha256.json":
            assets[str(p.relative_to(OUT)).replace("\\", "/")] = {
                "bytes": p.stat().st_size, "sha256": sha(p)}
    (OUT / "asset_sha256.json").write_text(json.dumps({
        "schema": "line-c/c8/test-analysis-assets/v1", "n_files": len(assets),
        "files": assets}, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {"schema": "line-c/c8/test-analysis/summary/v1",
               "classification": FORMAL, "n_conditions": len(cond_rows),
               "n_contrasts": len({(c["task"], c["family"], c["contrast"]) for c in crow}),
               "B": 2000, "n_scaffolds": len(clust),
               "seconds": round(time.time() - t0, 1),
               "hc1_shared": hc["HC1"]["Shared14"]["status"],
               "hc1_uv": hc["HC1"]["UVSPEC15"]["status"]}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
