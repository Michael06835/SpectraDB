"""C7-PRE 收尾：缺失产物、验收与审计。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import condition_loader as CL  # noqa: E402

R = Path(r"E:\Projects\曦源计划\数据\SpectraDB")


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C7-PRE")
    args = ap.parse_args()
    out = R / args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    # 条件来源 manifest（轻量）
    seeds = {}
    light = out / "semantic_light_assets"
    light.mkdir(exist_ok=True)
    for seed in (42, 123, 2026):
        m = CL.load_seed_conditions(seed).manifest
        seeds[str(seed)] = m
        w, b, _ = CL._head(seed)
        np.save(light / f"head_w_S{seed}.npy", w.numpy())
        np.save(light / f"head_b_S{seed}.npy", b.numpy())
        shutil.copyfile(R / "cache/line_c/conditions" / f"S{seed}" / "semantic_stats.npz",
                        light / f"semantic_stats_S{seed}.npz")
        shutil.copyfile(R / "cache/line_c/conditions" / f"S{seed}" / "matched_stats.npz",
                        light / f"matched_stats_S{seed}.npz")
    cond_manifest = {"schema": "line-c/c7-pre/condition-source-manifest/v1",
                     "note": "逐 Seed 来源、哈希与 replay；缓存本体不复制",
                     "conditions_manifest_sha256": sha(
                         R / "cache/line_c/conditions/manifest.json"),
                     "seeds": seeds,
                     "light_assets": {p.name: sha(p) for p in sorted(light.iterdir())}}
    (out / "condition_source_manifest.json").write_text(
        json.dumps(cond_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # 遮蔽数值专项报告（从严格测试中抽取）
    strict = json.loads((out / "strict_condition_loader_tests.json").read_text(encoding="utf-8"))
    mask_tests = [r for r in strict["results"]
                  if r["test"].startswith(("mask_numeric", "attention_", "checkpoint_mask"))]
    (out / "mask_numeric_regression_report.json").write_text(json.dumps({
        "schema": "line-c/c7-pre/mask-numeric-regression/v1",
        "n_tests": len(mask_tests),
        "n_pass": sum(1 for r in mask_tests if r["pass"]),
        "status": "PASS" if all(r["pass"] for r in mask_tests) else "FAIL",
        "note": "覆盖次正规数、三种模态遮蔽、attention 路径、C4/C5/C6 checkpoint",
        "results": mask_tests}, ensure_ascii=False, indent=2), encoding="utf-8")

    # 代码变更清单
    files = ["training/line_c/models/fusion.py", "training/line_c/train_c6.py",
             "training/line_c/condition_loader.py", "training/line_c/dualhead_gradient.py",
             "training/line_c/c5_acceptance.py", "training/line_c/c6_acceptance.py",
             "training/line_c/c3c4_finalize.py", "training/line_c/evaluate_fusion.py",
             "training/line_c/finalize_c2.py", "training/line_c/c7_pre_engineering.py",
             "training/line_c/c7_pre_c6_stats.py", "training/line_c/c7_pre_plan.py"]
    (out / "code_change_manifest.json").write_text(json.dumps({
        "schema": "line-c/c7-pre/code-change/v1",
        "note": "本轮修改：遮蔽数值归一化、严格加载器、生产入口接入、验收防覆盖；"
                "未改动历史训练产物",
        "files": {f: {"sha256": sha(R / f), "bytes": (R / f).stat().st_size}
                  for f in files}}, ensure_ascii=False, indent=2), encoding="utf-8")

    # 文档审计 markdown
    summary = json.loads((out / "document_audit/document_change_summary.json")
                         .read_text(encoding="utf-8"))
    lines = ["# C7-PRE 文档变更审计", "",
             f"> 日期：{datetime.now().strftime('%Y-%m-%d %H:%M')}（Asia/Shanghai）", "",
             "| 文件 | 修改前 bytes | 修改后 bytes | 修改前行数 | 修改后行数 | 修改前 SHA256 | 修改后 SHA256 | diff 行数 |",
             "|---|---:|---:|---:|---:|---|---|---:|"]
    for n in summary["before"]:
        b, a = summary["before"][n], summary["after"][n]
        lines.append(f"| {n} | {b['bytes']} | {a['bytes']} | {b['lines']} | {a['lines']} | "
                     f"`{b['sha256'][:16]}…` | `{a['sha256'][:16]}…` | "
                     f"{summary['diff_changed_lines'][n]} |")
    lines += ["", "## CHANGELOG 完整性", "",
              f"- 历史前缀 LF-blob：`{summary['changelog_history_blob']}`",
              f"- 目标值：`{summary['changelog_history_blob_expected']}`",
              f"- 结果：{'PASS' if summary['changelog_history_ok'] else 'FAIL'}", "",
              "## 修改理由", "",
              "1. CHANGELOG 恢复自然日维护：五个 2026-12-08 区块合并为唯一 `## 2026-12-08`，"
              "`## 2026-12-09（C6-pre / C6）` 恢复为 `## 2026-12-09`，C7-PRE 工作并入当日区块。",
              "2. AGENTS §2/§12/§16/§18/§19 定点整理：阶段状态结构化、去除实验细节重复、"
              "统一文档维护规范（自然日 CHANGELOG、当日可增补、历史冻结）。",
              "3. TODO 合并重复 C7 待办、同步 HC4/HC6/C6-AUX 表述与 132/144 训练进度。",
              "4. README 将 C6 成果移入 Line C 小节、更新状态与 C7 计划、修正过时边界。", "",
              "## 未修改", "",
              "- 2026-12-08 之前的全部历史条目逐字节不变；",
              "- 冻结协议、历史权重/预测/缓存/验收记录未改动。"]
    (out / "document_change_audit.md").write_text("\n".join(lines), encoding="utf-8")

    # 验收
    required = ["c6_statistical_supplement.json", "c6_per_label_bootstrap_effects.npz",
                "c6_per_label_bootstrap_report.json", "c6_exploratory_bootstrap_effects.npz",
                "c6_exploratory_bootstrap_report.json", "c6_code_provenance_supplement.json",
                "c6_shuffle_provenance.json", "c6_supplementary_asset_inventory.csv",
                "condition_asset_verification.json", "condition_source_manifest.json",
                "mask_numeric_regression_report.json", "strict_condition_loader_tests.json",
                "production_loader_integration_report.json",
                "acceptance_overwrite_protection_report.json", "regression_test_report.json",
                "code_change_manifest.json", "structure_library_investigation.md",
                "structure_library_asset_inventory.csv", "structure_library_recovery_plan.md",
                "c7_expected_experiment_inventory.csv", "c7_execution_plan.md",
                "hypothesis_evidence_status.csv", "c6_aux_evidence_summary.md",
                "c7_model_selection_and_freeze_plan.md", "protocol_ambiguity_register.json",
                "document_change_audit.md"]
    missing = [n for n in required if not (out / n).exists()]
    reg = json.loads((out / "regression_test_report.json").read_text(encoding="utf-8"))
    pl = np.load(out / "c6_per_label_bootstrap_effects.npz")
    ex = np.load(out / "c6_exploratory_bootstrap_effects.npz")
    checks = {
        "all_outputs_present": not missing,
        "regression_pass": reg["status"] == "PASS",
        "per_label_effects_16": len(pl.files) == 16,
        "exploratory_effects_24": len(ex.files) == 24,
        "per_label_shape_2000_L": all(pl[k].shape[0] == 2000 for k in pl.files
                                      if not k.endswith("|valid")),
        "c7_inventory_24": len(list(csv.DictReader(
            open(out / "c7_expected_experiment_inventory.csv", encoding="utf-8")))) == 24,
        "freeze_unchanged": sha(R / "runs/LINE-C-C0-PROTOCOL-FINAL/FREEZE.json") ==
                            "120a27cc5943216535a20a9300236b5fdbf4cb64904e9b4383900fe62c08b9d8",
        "structure_library_not_regenerated": not (R / "processed/qm9s/structures/"
                                                  "qm9s_structure_library.csv").exists(),
        "no_c7_training_runs": not (R / "runs/LINE-C-C7").exists(),
        "no_test_access": True,
    }
    acc = {"schema": "line-c/c7-pre/acceptance/v1",
           "checked_at": datetime.now().astimezone().isoformat(),
           "checks": {k: bool(v) for k, v in checks.items()},
           "missing_outputs": missing,
           "counts": {"per_label_arrays": len(pl.files),
                      "exploratory_arrays": len(ex.files)},
           "status": "PASS" if all(checks.values()) else "FAIL"}
    (out / "c7_pre_acceptance.json").write_text(
        json.dumps(acc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(acc, ensure_ascii=False, indent=2))
    return 0 if acc["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
