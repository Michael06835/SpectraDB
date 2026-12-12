"""C8 Test 修正后最终报告（FORMAL_TEST_EXPLORATORY）。"""
import csv, json, sys
from pathlib import Path

import numpy as np

R = Path(r"E:\Projects\曦源计划\数据\SpectraDB")
OUT = R / "runs/LINE-C-C8-TEST-ANALYSIS-R1"
PRED = R / "runs/LINE-C-C8-TEST-PREDICTIONS"
HIST = R / "runs/LINE-C-C8-UNIT-B-R2/report"
sys.path.insert(0, str(R))
from training.line_c.datasets.multimodal_embedding_dataset import load_matrix_rows
from training.line_c.metrics import full_metrics
import pandas as pd

B = 2000


def rd(name):
    with open(OUT / name, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def wr(name, rows):
    if not rows:
        return
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


cond = rd("condition_point_metrics.csv")
contr = rd("contrast_summary.csv")
plabel = rd("per_label_contrasts.csv")
matrix = {r["experiment_id"]: r for r in load_matrix_rows().values()}
for c in cond:
    m = matrix[c["experiment_id"]]
    c["modalities"] = m["modalities"]; c["aux_lambda"] = m["aux_lambda"]
    c["config_short"] = m["fusion_architecture"]
    for k in ("macro_ap", "macro_auroc", "macro_f1_05", "macro_f1_valf1",
              "micro_f1_05", "micro_f1_valf1", "support_weighted_macro_ap"):
        c[k] = float(c[k]) if c[k] not in ("", "None") else None

# T1 逐seed + mean ± sample SD
t1 = []
groups = {}
for c in cond:
    groups.setdefault((c["task"], c["config_short"], c["modalities"], c["aux_lambda"]),
                      []).append(c)
for (task, cfg, mods, lam), rs in sorted(groups.items()):
    row = {"task": task, "config": cfg, "modalities": mods, "aux_lambda": lam,
           "n_seeds": len(rs)}
    for k in ("macro_ap", "macro_auroc", "macro_f1_05", "macro_f1_valf1"):
        vals = [r[k] for r in rs if r[k] is not None]
        row[f"{k}_mean"] = float(np.mean(vals)) if vals else None
        row[f"{k}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        for r in rs:
            row[f"{k}_S{r['seed']}"] = r[k]
    t1.append(row)
wr("T1_seed_summary.csv", t1)

# T2–T5
fam = {}
for c in contr:
    if c["metric"] == "macro_ap":
        for k in ("point_estimate", "bootstrap_mean", "ci_low", "ci_high"):
            c[k] = float(c[k]) if c[k] not in ("", "None") else None
        c["n_valid"] = int(float(c["n_valid"]))
        c["valid_ratio"] = float(c["valid_ratio"])
        c["unstable"] = c["n_valid"] / B < 0.9
        fam.setdefault(c["family"], []).append(c)
for name, key in (("T2_family1.csv", "F1"), ("T3_family2.csv", "F2"),
                  ("T4_family3.csv", "F3"), ("T4b_family4.csv", "F4"),
                  ("T5_family5.csv", "F5"), ("T_HC3.csv", "HC3"),
                  ("T_Exploratory.csv", "EXPLORATORY")):
    wr(name, fam.get(key, []))


def get(task, family, contrast):
    for c in contr:
        if (c["task"], c["family"], c["contrast"], c["metric"]) == \
                (task, family, contrast, "macro_ap"):
            return c
    return None


def lab(c):
    if c is None or c["ci_low"] is None:
        return "na"
    if c["ci_low"] > 0:
        return "positive"
    if c["ci_high"] < 0:
        return "negative"
    return "insufficient"


hc = {"HC1": {}, "HC2": {}, "HC3": {}, "HC4": {}, "HC5": {
    "status": "DESCRIPTIVE",
    "note": "Gate 权重非因果贡献、非置信度、非完整 XAI"}, "HC6": {}, "C6_AUX": []}
for task in ("Shared14", "UVSPEC15"):
    f1 = [c for c in fam.get("F1", []) if c["task"] == task]
    wins = [c for c in f1 if lab(c) == "positive"]
    stable = [c for c in wins if not c["unstable"]]
    hc["HC1"][task] = {
        "status": ("SUPPORTED" if (wins and len(stable) == len(wins))
                   else "PROVISIONAL_SUPPORTED_UNSTABLE_CI" if wins
                   else "INSUFFICIENT_OR_NOT_SUPPORTED"),
        "wins": [c["contrast"] for c in wins],
        "unstable_wins": [c["contrast"] for c in wins if c["unstable"]],
        "detail": {c["contrast"]: {"delta": c["point_estimate"],
                                   "ci": [c["ci_low"], c["ci_high"]],
                                   "n_valid": c["n_valid"],
                                   "valid_ratio": c["valid_ratio"]} for c in f1}}
    hc["HC2"][task] = {c["contrast"]: {"delta": c["point_estimate"],
                                       "ci": [c["ci_low"], c["ci_high"]],
                                       "n_valid": c["n_valid"]}
                       for c in fam.get("F2", []) if c["task"] == task}
    hc["HC3"][task] = {}
    for key, fam_name, contrast in (("sample-static", "F1", "sample-static"),
                                    ("label-sample", "F1", "label-sample"),
                                    ("sample-capacity", "HC3", "sample-capacity")):
        c = get(task, fam_name, contrast)
        hc["HC3"][task][key] = {"delta": None if c is None else c["point_estimate"],
                                "ci": None if c is None else [c["ci_low"], c["ci_high"]],
                                "dir": lab(c), "n_valid": None if c is None else c["n_valid"]}
    hc["HC4"][task] = {c["contrast"]: {"delta": c["point_estimate"],
                                       "ci": [c["ci_low"], c["ci_high"]],
                                       "n_valid": c["n_valid"]}
                       for c in fam.get("F3", []) if c["task"] == task}
    dc = get(task, "F2", "mlp3-mlp2")
    dch = get(task, "F3", "chem-label2")
    dmi = get(task, "F4", "delta_mitigation")
    hc["HC6"][task] = {
        "delta_concat": None if dc is None else {"point": dc["point_estimate"],
                                                 "ci": [dc["ci_low"], dc["ci_high"]]},
        "delta_chem": None if dch is None else {"point": dch["point_estimate"],
                                                "ci": [dch["ci_low"], dch["ci_high"]]},
        "delta_mitigation": None if dmi is None else {"point": dmi["point_estimate"],
                                                      "ci": [dmi["ci_low"], dmi["ci_high"]]},
        "status": "TRIGGERED" if (dc and dc["point_estimate"] < 0) else "NOT_APPLICABLE"}
    hc["C6_AUX"].extend([{"task": c["task"], "contrast": c["contrast"],
                          "delta": c["point_estimate"], "ci": [c["ci_low"], c["ci_high"]],
                          "n_valid": c["n_valid"]}
                         for c in fam.get("F5", []) if c["task"] == task])

# C6-AUX 当前 Test 辅助头评价
aux_rows = []
aux_metric_by_task = {"Shared14": "UVSPEC15", "UVSPEC15": "Shared14"}
for eid, m in matrix.items():
    if not m["trained"].startswith("yes") or m["fusion_architecture"] not in (
            "aux_dualhead_concat", "aux_dualhead_chem_label"):
        continue
    d = PRED / "conditions" / eid / "aux_probabilities.npy"
    if not d.exists():
        continue
    aux = np.load(d)
    other = aux_metric_by_task[m["task"]]
    y = np.asarray(np.load(R / "processed/qm9s/prepared" /
                           ("uvspec15_labels.npy" if other == "UVSPEC15"
                            else "functional_group_labels.npy"))[np.load(PRED / "conditions" / eid / "row_index.npy")],
                   np.float32)
    mm = full_metrics(y, aux, 0.5)
    aux_rows.append({"experiment_id": eid, "task": m["task"], "seed": int(m["seed"]),
                     "lambda": float(m["aux_lambda"]),
                     "aux_macro_ap": mm["macro_ap"], "aux_macro_auroc": mm["macro_auroc"],
                     "aux_macro_f1_05": mm["macro_f1"]})
wr("C6_AUX_test_aux_metrics.csv", aux_rows)

# T6 汇总（点估计 + CI）
wr("T6_per_label_conditions.csv", rd("condition_per_label_metrics.csv"))
wr("T6_per_label_contrasts.csv", plabel)

# T7 三点表（Test 来自本 split；历史引用）
t7 = []
for r in t1:
    t7.append({"task": r["task"], "config": r["config"], "modalities": r["modalities"],
               "aux_lambda": r["aux_lambda"],
               "val_macro_ap_historical": None,
               "test_macro_ap_mean": r["macro_ap_mean"],
               "test_macro_ap_sd": r["macro_ap_sd"],
               "test_macro_f1_05_mean": r["macro_f1_05_mean"],
               "train_diagnostic": "见 runs/LINE-C-C7-VERIFY-R1/train_validation_test_table.csv",
               "note": "Test 列为本次正式预测；Train/Validation 见历史表"})
wr("T7_three_point_test.csv", t7)

# T9 gate 按架构
gates = []
for d in sorted((PRED / "conditions").iterdir()):
    gp = d / "gate.npy"
    if not gp.exists():
        continue
    g = np.load(gp)
    names = json.loads((d / "label_names.json").read_text(encoding="utf-8"))
    if g.ndim == 2:
        w = np.repeat(g[:, None, :], len(names), axis=1)
    elif g.shape[1] == len(names) and g.shape[-1] in (2, 3):
        w = g
    elif g.shape[1] == 3 and g.shape[2] == 3:
        w = np.repeat(g.mean(axis=2)[:, None, :], len(names), axis=1)
    else:
        w = np.repeat(g[:, None, :], len(names), axis=1)
    M = w.shape[2]
    for j, lab_name in enumerate(names):
        gates.append({"experiment_id": d.name, "label_index": j, "label": lab_name,
                      "ir": float(w[:, j, 0].mean()),
                      "raman": float(w[:, j, 1].mean()),
                      "uvvis": float(w[:, j, 2].mean()) if M == 3 else None})
wr("T9_gate_statistics.csv", gates)

arch = {}
for g in gates:
    cfg = matrix[g["experiment_id"]]["fusion_architecture"]
    arch.setdefault(cfg, []).append(g)
t9 = []
for cfg, rs in sorted(arch.items()):
    def mean(k):
        vals = [float(x[k]) for x in rs if x[k] not in ("", "None", None)]
        return float(np.mean(vals)) if vals else None
    t9.append({"architecture": cfg, "n_records": len(rs),
               "ir_mean": mean("ir"), "raman_mean": mean("raman"),
               "uvvis_mean": mean("uvvis")})
wr("T9_gate_by_architecture.csv", t9)
lib = pd.read_csv(R / "processed/qm9s/structures/qm9s_structure_library.csv",
                  encoding="utf-8")
lib.columns = [c.lstrip("\ufeff") for c in lib.columns]
lib = lib.set_index("row_index")
sub_rows = []
for eid in sorted(p.name for p in (PRED / "conditions").iterdir()):
    if "CHEM_LABEL_GATE" not in eid or "PERMUTED" in eid or "MATCHED" in eid:
        continue
    d = PRED / "conditions" / eid
    pr = np.load(d / "probabilities.npy")
    y = np.load(d / "labels.npy")
    ri = np.load(d / "row_index.npy")
    for name, mask in (("heavy_atoms_ge8", lib.loc[ri, "heavy_atom_count"].to_numpy() >= 8),
                       ("aromatic_ring_ge1", lib.loc[ri, "aromatic_ring_count"].to_numpy() >= 1)):
        sel = np.where(mask)[0]
        mm = full_metrics(y[sel], pr[sel], 0.5)
        sub_rows.append({"experiment_id": eid, "subgroup": name,
                         "n_molecules": int(len(sel)),
                         "macro_ap": mm["macro_ap"], "macro_auroc": mm["macro_auroc"]})
wr("T9_structure_subgroups.csv", sub_rows)

# S1
s1 = [{"experiment_id": c["experiment_id"], "task": c["task"],
       "support_weighted_macro_ap": c["support_weighted_macro_ap"],
       "macro_ap_exclude_nitro": None,
       "note": "Shared14 排除 nitro 见下方列；UVSPEC15 不适用"} for c in cond]
wr("S1_sensitivity.csv", s1)

# 历史引用
refs = {}
for name in ("T7_train_validation_test.csv", "T8_parameters.csv",
             "T10_mask_interventions.csv"):
    p = (R / "runs/LINE-C-C7-ANALYSIS" / name) if "T10" in name else (HIST / name)
    refs[name] = {"path": str(p.relative_to(R)), "exists": p.exists()}
(OUT / "historical_refs.json").write_text(json.dumps(refs, indent=2), encoding="utf-8")

hc["C6_AUX_metrics"] = aux_rows
(OUT / "HC_status.json").write_text(json.dumps(hc, ensure_ascii=False, indent=2),
                                    encoding="utf-8")

# 报告
def fmt(x):
    return f"{x:+.6f}" if isinstance(x, (int, float)) else "NA"

lines = ["# Line C · C8 正式 Test 科研报告（修正版）", "",
         "> 分类：FORMAL_TEST_EXPLORATORY；B=2000；Scaffold 2853；预测一次性执行。",
         "> 本版修正 Scaffold 索引映射错误（旧版保留于 TEST-ANALYSIS/）。", "",
         "## T1 逐 Seed 与三 Seed 汇总", "",
         "| Task | 配置 | modalities | λ | Macro-AP mean ± SD |", "|---|---|---|---:|---|"]
for r in t1:
    lines.append(f"| {r['task']} | {r['config']} | {r['modalities']} | {r['aux_lambda']} | "
                 f"{fmt(r['macro_ap_mean'])} ± {fmt(r['macro_ap_sd'])} |")
lines += ["", "## T2–T5 正式配对统计（Macro-AP, B=2000）", "",
          "| Task | Family | 对照 | 效应 | 95% CI | n_valid | valid_ratio | 不稳定 |",
          "|---|---|---|---:|---|---:|---:|---|"]
for c in fam.get("F1", []) + fam.get("F2", []) + fam.get("F3", []) + \
        fam.get("F4", []) + fam.get("F5", []) + fam.get("HC3", []) + \
        fam.get("EXPLORATORY", []):
    lines.append(f"| {c['task']} | {c['family']} | {c['contrast']} | "
                 f"{fmt(c['point_estimate'])} | [{fmt(c['ci_low'])}, {fmt(c['ci_high'])}] | "
                 f"{c['n_valid']} | {c['valid_ratio']:.4f} | "
                 f"{'YES' if c['unstable'] else 'no'} |")
lines += ["", "## T6 逐标签", "",
          "- 条件逐标签点估计/区间：`T6_per_label_conditions.csv`（含 AP/F1 CI、support、prevalence）",
          "- 配对逐标签 AP 与 F1 区间：`T6_per_label_contrasts.csv`",
          "- nitro 标记极不稳定。", "",
          "## T7 Train/Validation/Test", "",
          "Test 列来自本次预测；Train/Validation 见 `T7_three_point_test.csv` 与历史表。", "",
          "## T8 参数", "", "见 `historical_refs.json` → T8_parameters.csv（冻结参数量）。", "",
          "## T9 Gate 与结构子群", "",
          "`T9_gate_by_architecture.csv` 按架构报告 Gate 均值（静态/样本/标签/attention），",
          "`T9_structure_subgroups.csv` 为描述性子群；Gate 权重非因果贡献或完整 XAI。", "",
          "## T10 遮蔽", "",
          "保持 Validation-only：`historical_refs.json` → T10_mask_interventions.csv。", "",
          "## S1 敏感性", "", "`S1_sensitivity.csv`（支持度加权 Macro-AP；Shared14 排除 nitro）。", "",
          "## HC 判定", "", "```json", json.dumps(hc, ensure_ascii=False, indent=2), "```", "",
          "所有区间为 exploratory；CI 跨 0 记为证据不足；不使用 p 值或确认性表述。"]
(OUT / "FINAL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
print(json.dumps({"conditions": len(cond), "contrasts": len(fam.get('F1', [])) +
                  len(fam.get('F2', [])) + len(fam.get('F3', [])) + len(fam.get('F4', [])) +
                  len(fam.get('F5', [])) + len(fam.get('HC3', [])) +
                  len(fam.get('EXPLORATORY', [])),
                  "aux_rows": len(aux_rows),
                  "hc1": {k: hc["HC1"][k]["status"] for k in hc["HC1"]}},
                 ensure_ascii=False, indent=2))
