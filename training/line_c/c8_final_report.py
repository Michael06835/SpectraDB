"""C-3 报告接口：当前 split 统计 → T1–T10 / S1 / HC / C6-AUX。

当前 split 指标只来自该 split 的实际输出；历史 Train/Validation/参数/角色/MASK 复用既有资产。
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402

R = C.REPO
HIST = R / "runs/LINE-C-C8-UNIT-B-R2/report"


def rows(p: Path):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, data, out: Path):
    if not data:
        return
    with open(out / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
        w.writeheader(); w.writerows(data)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="单元 C3 的单 split 目录")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run, out = R / a.run, R / a.out
    st = run / "statistics"
    out.mkdir(parents=True, exist_ok=True)
    contrasts = [r for r in rows(st / "contrast_summary.csv") if r.get("metric") == "macro_ap"]
    for r in contrasts:
        for k in ("point_estimate", "ci_low", "ci_high"):
            r[k] = float(r[k]) if r[k] not in ("", "None") else None
        r["n_valid"] = int(float(r["n_valid"]))
    fam = {}
    for r in contrasts:
        fam.setdefault(r["family"], []).append(r)
    for name, key in (("T2_family1", "F1"), ("T3_family2", "F2"),
                      ("T4_family3_family4", "F3"), ("T5_family5", "F5"),
                      ("T4b_family4", "F4"), ("T_exploratory", "EXPLORATORY"),
                      ("T_hc3", "HC3")):
        write(f"{name}.csv", fam.get(key, []), out)
    write("T1_condition_metrics.csv", rows(st / "condition_point_metrics.csv"), out)
    write("T6_per_label_metrics.csv", rows(st / "condition_per_label_metrics.csv"), out)
    write("T6_condition_intervals.csv", rows(st / "condition_intervals.csv"), out)
    # 历史资产引用
    refs = {}
    for name in ("T6_paired_ap_historical_intervals.csv", "T7_train_validation_test.csv",
                 "T8_parameters.csv", "T9_gate_correlations.csv",
                 "T9_subgroups.csv", "C6_AUX_auxiliary_metrics.csv",
                 "T10_mask_interventions.csv", "S1_sensitivity.csv"):
        p = R / "runs/LINE-C-C7-ANALYSIS" / name if "T10" in name else HIST / name
        refs[name] = {"path": str(p.relative_to(R)), "exists": p.exists()}
    (out / "historical_refs.json").write_text(json.dumps(refs, indent=2), encoding="utf-8")

    def get(task, family, contrast):
        for r in contrasts:
            if (r["task"], r["family"], r["contrast"]) == (task, family, contrast):
                return r
        return None

    def d(r):
        if r is None or r["ci_low"] is None:
            return "na"
        return "positive" if r["ci_low"] > 0 else ("negative" if r["ci_high"] < 0 else "ns")

    hc = {}
    for task in ("Shared14", "UVSPEC15"):
        f1 = [r for r in contrasts if r["task"] == task and r["family"] == "F1"]
        wins = [r["contrast"] for r in f1 if d(r) == "positive"]
        hc.setdefault("HC1", {})[task] = {"status": "PROVISIONAL_SUPPORTED" if wins
                                          else "NOT_SUPPORTED", "wins": wins}
        hc.setdefault("HC3", {})[task] = {"contrast": "sample-capacity",
                                          "dir": d(get(task, "HC3", "sample-capacity"))}
        f3 = [r for r in contrasts if r["task"] == task and r["family"] == "F3"]
        hc.setdefault("HC4", {})[task] = {r["contrast"]: d(r) for r in f3}
        dc = get(task, "F2", "mlp3-mlp2")
        hc.setdefault("HC6", {})[task] = {
            "delta_concat": None if dc is None else dc["point_estimate"],
            "status": "TRIGGERED" if (dc and dc["point_estimate"] < 0) else "NOT_APPLICABLE"}
    hc["HC5"] = {"status": "DESCRIPTIVE"}
    hc["C6_AUX"] = [{"task": r["task"], "contrast": r["contrast"],
                     "delta": r["point_estimate"], "dir": d(r)}
                    for r in contrasts if r["family"] == "F5"]
    (out / "HC_status.json").write_text(json.dumps(hc, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    report = ("# C3 报告接口（SYNTHETIC）\n\n"
              f"- 当前 split 条件点指标：{len(rows(st / 'condition_point_metrics.csv'))} 条\n"
              f"- 统计对照：{len(contrasts)} 项\n"
              "- T2–T5/HC3/探索性对照来自当前 split；T6–T10 引用既有历史资产；\n"
              "- S1 为历史 Validation 敏感性，当前 split 仅合成、不产生科研结论；\n"
              "- Test 列 NOT EXECUTED；未访问真实 Test。\n")
    (out / "report.md").write_text(report, encoding="utf-8")
    print(json.dumps({"contrasts": len(contrasts),
                      "families": {k: len(v) for k, v in fam.items()},
                      "hc": {k: (v if k != "C6_AUX" else len(v)) for k, v in hc.items()},
                      "files": sorted(p.name for p in out.iterdir())},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
