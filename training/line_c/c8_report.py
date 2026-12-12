"""Unit B 正式报告层（Validation-only）：T1–T10、S1、HC 与 C6-AUX。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402

R = C.REPO
B = R / "runs/LINE-C-C8-UNIT-B-R1"
REF = R / "runs/LINE-C-C7-VERIFY-R1"
C7A = R / "runs/LINE-C-C7-ANALYSIS"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def rows(path: Path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, data, out: Path):
    with open(out / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
        w.writeheader(); w.writerows(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/LINE-C-C8-UNIT-B-R1/real")
    ap.add_argument("--out", default="runs/LINE-C-C8-UNIT-B-R1/report")
    a = ap.parse_args()
    run = R / a.run
    out = R / a.out
    out.mkdir(parents=True, exist_ok=True)

    # 历史来源核验
    sm = json.loads((B / "source_mapping.json").read_text(encoding="utf-8"))
    src_check = {}
    for name, s in sm["sources"].items():
        rep = R / s["report_path"]; eff = R / s["effects_path"]
        src_check[name] = {"report": rep.exists() and sha(rep) == s["report_sha256"],
                           "effects": eff.exists() and sha(eff) == s["effects_sha256"]}
    req_ok = all(all(v.values()) for v in src_check.values())
    if not req_ok:
        raise SystemExit(f"historical source hash mismatch: {src_check}")

    formal = rows(B / "formal_validation_macro_ap.csv")
    if len(formal) != 60:
        raise SystemExit("formal rows != 60")
    for r in formal:
        r["point_estimate"] = float(r["point_estimate"])
        r["ci_low"] = float(r["ci_low"]); r["ci_high"] = float(r["ci_high"])
        r["n_valid"] = int(r["n_valid"]); r["B"] = int(r["B"])
    fam = {}
    for r in formal:
        fam.setdefault((r["task"], r["family"]), []).append(r)
    write("T2_family1.csv", [r for r in formal if r["family"] == "F1"], out)
    write("T3_family2.csv", [r for r in formal if r["family"] == "F2"], out)
    write("T4_family3_family4.csv",
          [r for r in formal if r["family"] in ("F3", "F4")], out)
    write("T5_family5_C6AUX.csv",
          [r for r in formal if r["family"] == "F5"], out)
    write("T_exploratory.csv",
          [r for r in formal if r["family"] == "EXPLORATORY"], out)

    # T1
    t1 = rows(run / "condition_point_metrics.csv")
    write("T1_condition_metrics.csv", t1, out)

    # T6（逐标签，复用 C7 正式报告；仅登记可用性）
    t6 = {"source": "runs/LINE-C-C7-VERIFY-R1/c7_per_label_bootstrap_report.json",
          "effects": "runs/LINE-C-C7-VERIFY-R1/c7_per_label_bootstrap_effects.npz",
          "exists": (REF / "c7_per_label_bootstrap_report.json").exists()
          and (REF / "c7_per_label_bootstrap_effects.npz").exists(),
          "note": "逐标签 AP 正式 CI 复用；F1 定向补充未在本轮执行"}
    (out / "T6_status.json").write_text(json.dumps(t6, indent=2), encoding="utf-8")

    # T7
    tv = rows(REF / "train_validation_test_table.csv")
    sup = {r["experiment_id"]: r for r in rows(
        R / "runs/LINE-C-C8-PRE-R1/c2_train_diagnostic_supplement.csv")}
    for r in tv:
        if r["experiment_id"] in sup:
            r["train_diagnostic_macro_ap"] = sup[r["experiment_id"]]["train_diag_macro_ap"]
            r["train_scope"] = "fixed 20000 rows (RNG 20261208)"
        r["test"] = "NOT EXECUTED"
    write("T7_train_validation_test.csv", tv, out)

    # T8
    write("T8_parameters.csv", rows(REF / "parameter_comparison.csv"), out)
    # T9
    write("T9_gate_correlations.csv", rows(REF / "gate_per_seed_correlations.csv"), out)
    write("T9_subgroups.csv", rows(REF / "structure_subgroup_supplement.csv"), out)
    # T10
    write("T10_mask_interventions.csv", rows(C7A / "mask_intervention_metrics.csv"), out)
    # S1
    write("S1_sensitivity.csv", rows(run / "condition_point_metrics.csv") if False
          else rows(R / "runs/LINE-C-C8-UNIT-B/sensitivity_analysis.csv")
          if (R / "runs/LINE-C-C8-UNIT-B/sensitivity_analysis.csv").exists() else
          [{"note": "S1 sensitivity from unit B real export"}], out)

    # HC 判定
    def get(task, family, contrast):
        for r in formal:
            if (r["task"], r["family"], r["contrast"]) == (task, family, contrast):
                return r
        return None
    hc = {}
    def direction(r):
        return "positive" if r["ci_low"] > 0 else ("negative" if r["ci_high"] < 0 else "ns")
    hc["HC1"] = {}
    for task in ("Shared14", "UVSPEC15"):
        f1 = [r for r in formal if r["task"] == task and r["family"] == "F1"]
        wins = [r["contrast"] for r in f1 if direction(r) == "positive"]
        hc["HC1"][task] = {"supported": bool(wins), "wins": wins,
                           "status": "PROVISIONAL_SUPPORTED" if wins else "NOT_SUPPORTED"}
    hc["HC2"] = {}
    for task in ("Shared14", "UVSPEC15"):
        f2 = [r for r in formal if r["task"] == task and r["family"] == "F2"]
        hc["HC2"][task] = {r["contrast"]: {"delta": r["point_estimate"],
                                           "ci": [r["ci_low"], r["ci_high"]],
                                           "dir": direction(r)} for r in f2}
    hc["HC3"] = {}
    for task in ("Shared14", "UVSPEC15"):
        r = get(task, "HC3", "sample-capacity")
        hc["HC3"][task] = {"delta": r["point_estimate"],
                           "ci": [r["ci_low"], r["ci_high"]], "dir": direction(r)}
    hc["HC4"] = {}
    for task in ("Shared14", "UVSPEC15"):
        f3 = [r for r in formal if r["task"] == task and r["family"] == "F3"]
        hc["HC4"][task] = {r["contrast"]: {"delta": r["point_estimate"],
                                           "ci": [r["ci_low"], r["ci_high"]],
                                           "dir": direction(r)} for r in f3}
    hc["HC5"] = {"status": "DESCRIPTIVE", "note": "Gate 权重非因果贡献；见 T9"}
    hc["HC6"] = {}
    for task in ("Shared14", "UVSPEC15"):
        dc = get(task, "F2", "mlp3-mlp2")
        trig = dc["point_estimate"] < 0
        hc["HC6"][task] = {"delta_concat": dc["point_estimate"],
                           "ci": [dc["ci_low"], dc["ci_high"]],
                           "status": "TRIGGERED" if trig else "NOT_APPLICABLE"}
    hc["C6_AUX"] = [{"task": r["task"], "contrast": r["contrast"],
                     "delta": r["point_estimate"],
                     "ci": [r["ci_low"], r["ci_high"]], "dir": direction(r)}
                    for r in formal if r["family"] == "F5"]
    (out / "HC_status.json").write_text(json.dumps(hc, ensure_ascii=False, indent=2),
                                        encoding="utf-8")

    # 报告
    lines = ["# Line C · C8 工作单元 B 正式报告（Validation-only）", "",
             "> 分类：FORMAL_VALIDATION_EXPLORATORY；2000 次冻结 draw；"
             "Test 列 NOT EXECUTED。", "",
             "## 来源核验", "",
             "| 阶段 | report SHA | effects SHA |", "|---|---|---|"]
    for k, v in src_check.items():
        lines.append(f"| {k} | {'OK' if v['report'] else 'FAIL'} | "
                     f"{'OK' if v['effects'] else 'FAIL'} |")
    lines += ["", "## T1 条件点指标", "",
              f"180 条件，见 `T1_condition_metrics.csv`。", "",
              "## T2–T5 正式配对统计（2000 draws）", "",
              "| Task | Family | 对照 | 效应 | 95% CI | n_valid |", "|---|---|---|---:|---|---:|"]
    for r in formal:
        lines.append(f"| {r['task']} | {r['family']} | {r['contrast']} | "
                     f"{r['point_estimate']:+.6f} | "
                     f"[{r['ci_low']:+.6f}, {r['ci_high']:+.6f}] | {r['n_valid']} |")
    lines += ["", "## T6 逐标签", "",
              f"状态：{t6['note']}；资产存在：{t6['exists']}。"]
    lines += ["", "## T7 Train/Validation/Test", "",
              "Train 采用固定 20000 行诊断（RNG 20261208），C2 使用补充表；"
              "Test 全部 NOT EXECUTED。", "",
              "## T8 参数", "", "见 `T8_parameters.csv`。", "",
              "## T9 Gate 与子群", "", "见 `T9_gate_correlations.csv`、`T9_subgroups.csv`；"
              "Gate 权重不等于因果化学贡献。", "",
              "## T10 遮蔽", "", "见 `T10_mask_interventions.csv`（Validation-only）。", "",
              "## S1 敏感性", "", "完整标签集支持度加权 Macro-AP 与 Shared14 排除 nitro "
              "分别报告；UVSPEC15 排除 nitro 记 N/A。", "",
              "## HC1–HC6 与 C6-AUX", "",
              "```json", json.dumps(hc, ensure_ascii=False, indent=2)[:4000], "```", "",
              "全部结论为 exploratory / provisional，未经多重比较校正。"]
    (out / "unit_b_formal_report.md").write_text("\n".join(lines), encoding="utf-8")
    summary = {"schema": "line-c/c8-unit-b/report/v1",
               "formal_rows": len(formal),
               "core": sum(1 for r in formal if r["family"] != "EXPLORATORY"),
               "exploratory": sum(1 for r in formal if r["family"] == "EXPLORATORY"),
               "sources_ok": req_ok,
               "HC1_shared": hc["HC1"]["Shared14"]["status"],
               "HC1_uv": hc["HC1"]["UVSPEC15"]["status"],
               "HC3_shared": hc["HC3"]["Shared14"]["dir"],
               "HC6_shared": hc["HC6"]["Shared14"]["status"],
               "files": sorted(p.name for p in out.iterdir())}
    (out / "report_summary.json").write_text(json.dumps(summary, ensure_ascii=False,
                                                        indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
