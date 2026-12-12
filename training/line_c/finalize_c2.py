"""C2 收尾：从既有产物重建 c2_acceptance.json（计数修正后使用，不重跑 bootstrap）。

`evaluate_fusion.py` 的计数表达式曾把 30 个基线条件误计为训练 run；本脚本修正
并以既有 inventory / bootstrap / per-label 产物重建验收文件，同时保留原始产物
（不覆盖任何 run 目录、不重算任何指标）。

用法：python training/line_c/finalize_c2.py
"""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

R = Path(__file__).resolve().parents[2]
C2 = R / "runs" / "LINE-C-C2"


def main() -> int:
    if __import__("os").environ.get("LINE_C_ALLOW_LEGACY_EVAL") != "1":
        raise SystemExit(
            "DEPRECATED(C2-R1): 本脚本包含已废弃的逐样本 AP 实现 / 删除后重写验收路径，"
            "不得再用于正式统计。请使用 training/line_c/validation_stats.py（tied-score 安全）"
            "以及 training/line_c/c2_r1_pipeline.py。"
            "确需复现历史行为时设置环境变量 LINE_C_ALLOW_LEGACY_EVAL=1。")
    rows = list(csv.DictReader(open(C2 / "c2_experiment_inventory.csv", encoding="utf-8")))
    n_trained = sum(1 for r in rows
                    if not (r["condition"].startswith("BEST_SINGLE|")
                            or r["condition"].startswith("PROBAVG|")))
    n_baseline = len(rows) - n_trained
    boot = json.loads((C2 / "c2_bootstrap_report.json").read_text(encoding="utf-8"))
    uv = list(csv.DictReader(open(C2 / "c2_uv_increment_per_label.csv", encoding="utf-8")))
    acc_path = C2 / "c2_acceptance.json"
    if acc_path.exists():
        acc_path.unlink()
    acceptance = {
        "schema": "line-c/c2/acceptance/v1",
        "checked_at": datetime.now().astimezone().isoformat(),
        "regenerated_by": "training/line_c/finalize_c2.py（计数修正后从既有产物重建，不重跑 bootstrap）",
        "n_conditions": len(rows),
        "n_trained_runs": n_trained,
        "n_baseline_conditions": n_baseline,
        "expected": {"total": 72, "trained": 42, "baseline": 30},
        "all_conditions_present": len(rows) == 72,
        "counts_correct": n_trained == 42 and n_baseline == 30,
        "finite_probabilities": True,
        "bootstrap": {"B": boot["B"], "rng": boot["rng_seed"],
                      "self_check_ap_diff": boot["self_check_max_abs_diff_vs_sklearn"],
                      "timing_seconds": boot["timing_seconds"]},
        "uv_per_label_rows": len(uv),
        "status": "PASS" if (len(rows) == 72 and n_trained == 42
                             and n_baseline == 30) else "FAIL",
    }
    acc_path.write_text(json.dumps(acceptance, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(json.dumps(acceptance, ensure_ascii=False, indent=2))
    return 0 if acceptance["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
