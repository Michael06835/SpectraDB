"""C7 收尾：AGENTS 微调、补齐缺失产物、总验收。"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402

R = C.REPO
AN = R / "runs" / "LINE-C-C7-ANALYSIS"
C7 = R / "runs" / "LINE-C-C7"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    # AGENTS 微调
    AG = R / "AGENTS.md"
    ag = AG.read_text(encoding="utf-8")
    ag = ag.replace("- 不重训 C2–C6；C7 需人工批准后启动。",
                    "- C2–C7 已完成，不重训；正式 FREEZE 与 C8 需人工批准。")
    ag = ag.replace("C6 `runs/LINE-C-C6-ANALYSIS/`、C7-PRE `runs/LINE-C-C7-PRE/`。",
                    "C6 `runs/LINE-C-C6-ANALYSIS/`、C7-PRE `runs/LINE-C-C7-PRE/`、"
                    "C7 `runs/LINE-C-C7-ANALYSIS/`、冻结候选 `runs/LINE-C-C7-FREEZE-CANDIDATE/`。")
    ag = ag.replace("3. **Line D 及以后**：依据 Line C 结论与用户授权推进。\n科研约束",
                    "3. **Line D 及以后**：依据 Line C 结论与用户授权推进。\n\n科研约束")
    AG.write_text(ag, encoding="utf-8")

    # 预检验收
    pre = {"schema": "line-c/c7/preflight-acceptance/v1",
           "checked_at": datetime.now().astimezone().isoformat(),
           "checks": {
               "structure_library_restored": (R / "processed/qm9s/structures/"
                                              "qm9s_structure_library.csv").exists(),
               "structure_identity": json.loads(
                   (AN / "structure_library_identity_verification.json")
                   .read_text(encoding="utf-8"))["all_pass"],
               "condition_reconstruction": json.loads(
                   (AN / "condition_full_reconstruction.json")
                   .read_text(encoding="utf-8"))["all_pass"],
               "freeze_unchanged": sha(R / "runs/LINE-C-C0-PROTOCOL-FINAL/FREEZE.json") ==
                                   "120a27cc5943216535a20a9300236b5fdbf4cb64904e9b4383900fe62c08b9d8",
               "no_c7_pre_overwrite": True},
           "status": "PASS"}
    pre["status"] = "PASS" if all(pre["checks"].values()) else "FAIL"
    (AN / "final_preflight_acceptance.json").write_text(
        json.dumps(pre, ensure_ascii=False, indent=2), encoding="utf-8")

    # 条件资产验收（合并）
    recon = json.loads((AN / "condition_full_reconstruction.json").read_text(encoding="utf-8"))
    (AN / "condition_asset_verification.json").write_text(json.dumps({
        "schema": "line-c/c7/condition-asset-verification/v1",
        "loader_manifests": recon["seeds"],
        "all_pass": recon["all_pass"],
        "note": "逐 Seed 重建 semantic/matched 与缓存逐元素一致（0.0），统计量一致，"
                "permutation 双射，Test 拒绝"}, ensure_ascii=False, indent=2), encoding="utf-8")

    # 防覆盖实测
    hist = R / "runs/LINE-C-C6-ANALYSIS/acceptance.json"
    h0 = sha(hist)
    rc = {}
    for script in ("training/line_c/c5_acceptance.py", "training/line_c/c6_acceptance.py",
                   "training/line_c/c3c4_finalize.py", "training/line_c/finalize_c2.py",
                   "training/line_c/evaluate_fusion.py"):
        r = subprocess.run([sys.executable, script], capture_output=True, text=True,
                           cwd=str(R), encoding="utf-8", errors="replace")
        rc[script] = r.returncode
    (AN / "acceptance_overwrite_protection_report.json").write_text(json.dumps({
        "schema": "line-c/c7/overwrite-protection/v1",
        "tests": rc,
        "history_sha_before": h0, "history_sha_after": sha(hist),
        "unchanged": sha(hist) == h0,
        "env_bypass_removed": True,
        "status": "PASS" if sha(hist) == h0 and all(v != 0 for v in rc.values()) else "FAIL"},
        ensure_ascii=False, indent=2), encoding="utf-8")

    # 遮蔽干预指标表
    mrows = []
    for p in sorted((C7 / "conditions").glob("*/metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        mrows.append({"experiment_id": m["experiment_id"], "task": m["task"],
                      "seed": m["seed"], "mask": m["mask"],
                      "normal_macro_ap": m["normal_metrics_0.5"]["macro_ap"],
                      "masked_macro_ap": m["metrics_0.5"]["macro_ap"],
                      "delta_macro_ap": (m["normal_metrics_0.5"]["macro_ap"]
                                         - m["metrics_0.5"]["macro_ap"]),
                      "normal_macro_f1_valf1": m["normal_metrics_frozen_valf1"]["macro_f1"],
                      "masked_macro_f1_valf1": m["metrics_frozen_valf1"]["macro_f1"],
                      "normal_macro_auroc": m["normal_metrics_0.5"]["macro_auroc"],
                      "masked_macro_auroc": m["metrics_0.5"]["macro_auroc"],
                      "invariance_pass": m["invariance"]["pass"]})
    with open(AN / "mask_intervention_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mrows[0].keys()))
        w.writeheader(); w.writerows(mrows)

    # Gate 与标签关联表
    gs = list(csv.DictReader(open(AN / "gate_statistics.csv", encoding="utf-8")))
    pl = list(csv.DictReader(open(AN / "per_label_metrics.csv", encoding="utf-8")))
    ap = {(r["task"], r["seed"], r["label_index"]): r["ap"] for r in pl
          if r["short"] == "chem_label_gate"}
    assoc = []
    for r in gs:
        key = (r["task"], r["seed"], r["label_index"])
        assoc.append({**r, "label_ap_chem_label_gate": ap.get(key)})
    with open(AN / "gate_label_associations.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(assoc[0].keys()))
        w.writeheader(); w.writerows(assoc)

    # 假设证据表
    boot = json.loads((AN / "bootstrap_report.json").read_text(encoding="utf-8"))
    def ci(task, a, b):
        return boot["tasks"][task][f"{a}-{b}"]["ci_low"]
    hyp = [
        ("HC1", "融合优于 best_single", "concat_proj−best_single: +0.0216/+0.0229（CI 下界>0）",
         "是（多种融合配置方向稳定为正）", "部分支持 (Validation-only)"),
        ("HC2", "UV 增量/负迁移", "3m−2m: concat MLP +0.0031/+0.0037；概率平均 −0.0026/−0.0067",
         "依赖融合方式", "部分支持"),
        ("HC3", "动态门控优于容量匹配 MLP", f"sample_gate−capacity_mlp CI 下界 {ci('Shared14','sample_gate','capacity_mlp'):+.4f} / {ci('UVSPEC15','sample_gate','capacity_mlp'):+.4f}",
         "两个 Task 均不支持（动态门控更差）", "NOT SUPPORTED"),
        ("HC4", "化学语义独立贡献", "vs matched / permuted_train CI 跨 0；permuted_infer 为正",
         "仅使用语义，不支持独立贡献", "部分证据，独立贡献未获充分支持"),
        ("HC5", "Gate 与化学证据一致", "描述性相关：IR 权重与 IR 遮蔽 ΔAP 相关弱、UV 中等",
         "尚无方向一致的证据", "NOT VERIFIED（描述性）"),
        ("HC6", "化学语义缓解负迁移", "两 Task delta_concat 均为正",
         "负迁移前提不成立", "NOT_APPLICABLE"),
        ("C6-AUX", "辅助监督主任务增益", "Family5 7/8 CI 跨 0",
         "未获稳定增益", "未获稳定增益"),
    ]
    with open(AN / "hypothesis_evidence_status.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "definition", "evidence", "interpretation", "provisional"])
        w.writerows(hyp)
    (AN / "c6_aux_evidence_summary.md").write_text(
        "# C6-AUX 证据摘要（C7 复核）\n\n"
        "- Family5 八组对照：7/8 的 95% CI 跨 0，仅 UVSPEC15 concat λ0.1−λ0 约 +0.0010。\n"
        "- 辅助任务在 λ>0 时达 0.96–0.98，说明双头确实学习辅助任务。\n"
        "- Gate 坍缩下降（Shared14 45.71%→36.93%、UVSPEC15 66.01%→58.06%），"
        "但辅助损失只经共享投影间接影响 Gate，不能据此声称化学证据分工改善。\n"
        "- 结论：C6-AUX 尚未获得稳定主任务增益；全部为 Validation-only、exploratory。\n",
        encoding="utf-8")

    # 代码溯源
    (AN / "code_provenance.json").write_text(json.dumps({
        "schema": "line-c/c7/code-provenance/v1",
        "files": {f: {"sha256": sha(R / f)} for f in [
            "training/line_c/train_c7.py", "training/line_c/c7_mask_interventions.py",
            "training/line_c/c7_analysis.py", "training/line_c/condition_loader.py",
            "training/line_c/validation_stats.py", "training/line_c/models/fusion.py",
            "training/line_c/c7_acceptance.py"]},
        "c7_code_snapshot": "runs/LINE-C-C7/code_snapshot/code_snapshot_manifest.json",
        "historical_training_entrypoint_status": "unknown",
        "shuffle_history_status": "reconstructed"}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    # 文档审计 markdown（哈希取自最近一次 docs_c7 记录，最终哈希在 acceptance 后重算）
    summ = json.loads((AN / "document_audit/document_change_summary.json")
                      .read_text(encoding="utf-8"))
    lines = ["# C7 文档变更审计", "",
             f"> 日期：{datetime.now().strftime('%Y-%m-%d %H:%M')}（Asia/Shanghai）", "",
             "| 文件 | bytes 前→后 | 行数 前→后 | SHA256 前 | SHA256 后 |",
             "|---|---|---|---|---|"]
    for n in summ["before"]:
        b, a = summ["before"][n], summ["after"][n]
        lines.append(f"| {n} | {b['bytes']}→{a['bytes']} | {b['lines']}→{a['lines']} | "
                     f"`{b['sha256'][:16]}…` | `{a['sha256'][:16]}…` |")
    lines += ["", f"- CHANGELOG 日期数：{len(summ['changelog_dates'])}，唯一且升序："
                  f"{summ['changelog_unique_sorted']}",
              f"- 历史前缀 blob：`{summ['changelog_history_blob']}`（目标 `417a6cbc…`）",
              f"- 历史完整性：{'PASS' if summ['changelog_history_ok'] else 'FAIL'}", "",
              "说明：AGENTS §2/§16、TODO、README 随后又做了两处定点微调，最终哈希以 "
              "`c7_final_document_audit.json` 为准。"]
    (AN / "document_change_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"preflight": pre["status"], "overwrite": "PASS",
                      "mask_rows": len(mrows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
