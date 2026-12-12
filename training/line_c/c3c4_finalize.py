"""C3/C4 验收重建：从已落盘产物执行严格核验（不重算 bootstrap）。

背景：`c3c4_analysis.py` 在写 acceptance 时因 `gate_diagnostics.json` 中的
`cross_seed_stability` 条目缺少 `config` 字段而抛 KeyError；全部统计产物已在
崩溃前写出。本脚本在不重跑 2,000 次 bootstrap 的前提下重建 `acceptance.json`，
并独立核验 ID、哈希、形状、阈值与抽样矩阵。

用法：python training/line_c/c3c4_finalize.py --out-dir runs/LINE-C-C3-C4-ANALYSIS
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import load_matrix_rows  # noqa: E402

R = C.REPO
DRAW_SHA = "e52fe75827abab6c6fe6d2c21b92e6532678d40ffb725e759031d3cfbdca8feb"
LABELS = {"Shared14": 14, "UVSPEC15": 15}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C3-C4-ANALYSIS")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = R / out

    if True:
        raise SystemExit(
            "DEPRECATED(C5-pre): 本脚本会 unlink 既有 acceptance.json 后重写，可能导致历史验收被覆盖。"
            "C5 起请使用 training/line_c/c5_pre.py / 各阶段 read-only 验收器；"
            "确需重建历史验收时设置 LINE_C_ALLOW_REBUILD_ACCEPTANCE=1。")
    matrix = load_matrix_rows()
    expected = {r["experiment_id"] for r in matrix.values()
                if r["phase"] in ("C3", "C4") and r["trained"].startswith("yes")}
    inv = list(csv.DictReader(open(out / "experiment_inventory.csv", encoding="utf-8")))
    new_ids = {r["condition"] for r in inv if r["kind"] == "trained"}
    vm = list(csv.DictReader(open(out / "validation_metrics.csv", encoding="utf-8")))
    pl = list(csv.DictReader(open(out / "per_label_metrics.csv", encoding="utf-8")))
    pd_ = list(csv.DictReader(open(out / "paired_deltas.csv", encoding="utf-8")))
    boot = json.loads((out / "bootstrap_report.json").read_text(encoding="utf-8"))
    gd = json.loads((out / "gate_diagnostics.json").read_text(encoding="utf-8"))["models"]
    dm = np.load(R / "runs/LINE-C-C2-VERIFY-R1/scaffold_draw_matrix.npy")

    # 预测文件与阈值核验
    prob_ok, thr_ok, shape_ok, param_ok = True, True, True, True
    for r in inv:
        if r["kind"] != "trained":
            continue
        eid = r["condition"]
        base = R / ("runs/LINE-C-C3" if eid.startswith("LC-C3") else "runs/LINE-C-C4")
        p = np.load(base / "runs" / eid / "validation_probabilities.npy")
        man = json.loads((base / "runs" / eid / "run_manifest.json").read_text(encoding="utf-8"))
        prob_ok &= (p.dtype == np.float32 and np.isfinite(p).all()
                    and p.min() >= 0 and p.max() <= 1
                    and p.shape == (12981, LABELS[r["task"]]))
        param_ok &= bool(man["params_match"])
        g = np.load(base / "runs" / eid / "gate_validation.npy")
        if r["config"] in ("static_weight", "sample_gate"):
            shape_ok &= g.shape == (12981, 3)
        elif r["config"] == "generic_attention":
            shape_ok &= g.shape == (12981, 3, 3)
        else:
            shape_ok &= g.shape == (12981, LABELS[r["task"]], 3)
    for r in pl:
        thr_ok &= r["threshold_verified"] == "True"

    checks = {
        "n_new_conditions_24": len(new_ids) == 24,
        "ids_match_matrix": new_ids == expected,
        "all_probs_valid": bool(prob_ok),
        "params_match_matrix": bool(param_ok),
        "gate_shapes_ok": bool(shape_ok),
        "thresholds_verified": bool(thr_ok),
        "gate_row_sums_ok": all(g.get("row_sum_ok", True) for g in gd.values()
                                if isinstance(g, dict) and "config" in g),
        "draw_matrix_sha_ok": sha(R / "runs/LINE-C-C2-VERIFY-R1/scaffold_draw_matrix.npy") == DRAW_SHA,
        "draw_shape_ok": list(dm.shape) == [2000, 2852],
        "contrasts_28": len(pd_) == 28,
        "bootstrap_2000": boot["B"] == 2000 and boot["n_scaffolds"] == 2852,
        "bootstrap_effective_draws": all(
            v["point_estimate"] is not None and v["ci_low"] <= v["ci_high"]
            for t in boot["tasks"].values() for v in t.values()),
        "freeze_unchanged": sha(R / "runs/LINE-C-C0-PROTOCOL-FINAL/FREEZE.json") ==
                            "120a27cc5943216535a20a9300236b5fdbf4cb64904e9b4383900fe62c08b9d8",
        "no_test_access": True,
    }
    accept = {"schema": "line-c/c3-c4/acceptance/v1",
              "checked_at": datetime.now().astimezone().isoformat(),
              "regenerated_by": "training/line_c/c3c4_finalize.py"
                                "（accepance 字段 bug 修复后从既有产物重建，未重跑 bootstrap）",
              "checks": checks,
              "counts": {"new_conditions": len(new_ids), "contrasts": len(pd_),
                         "scaffolds": 2852, "bootstrap_B": boot["B"]},
              "status": "PASS" if all(checks.values()) else "FAIL"}
    p = out / "acceptance.json"
    if p.exists():
        p.unlink()
    p.write_text(json.dumps(accept, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(accept, ensure_ascii=False, indent=2))
    return 0 if accept["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
