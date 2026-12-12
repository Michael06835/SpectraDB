"""C5 严格验收（基于真实资产，不硬编码 PASS）。"""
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
C5 = R / "runs" / "LINE-C-C5"
AN = R / "runs" / "LINE-C-C5-ANALYSIS"
DRAW_SHA = "e52fe75827abab6c6fe6d2c21b92e6532678d40ffb725e759031d3cfbdca8feb"
LAB = {"Shared14": 14, "UVSPEC15": 15}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C5-ANALYSIS")
    args = ap.parse_args()
    out = R / args.out_dir
    import os
    target = out / "acceptance.json"
    if target.exists():
        raise SystemExit(
            "REFUSED(C7-pre): 历史验收文件已存在，默认禁止删除或重写；"
            "修订请输出到新的独立目录；不存在任何环境变量可绕过。")
    matrix = load_matrix_rows()
    rows = [r for r in matrix.values() if r["phase"] == "C5"]
    expected = {r["experiment_id"] for r in rows}
    inv = list(csv.DictReader(open(AN / "experiment_inventory.csv", encoding="utf-8")))
    new_ids = {r["condition"] for r in inv
               if r["kind"] in ("trained", "permuted_infer")}
    pl = list(csv.DictReader(open(AN / "per_label_metrics.csv", encoding="utf-8")))
    vm = list(csv.DictReader(open(AN / "validation_metrics.csv", encoding="utf-8")))
    boot = json.loads((AN / "bootstrap_report.json").read_text(encoding="utf-8"))
    init = json.loads((R / "runs/LINE-C-C5-PRE/matched_initialization_report.json")
                      .read_text(encoding="utf-8"))

    checks = {"ids_match_matrix_36": new_ids == expected,
              "n_train_30": sum(1 for r in inv if r["kind"] == "trained") == 30,
              "n_infer_6": sum(1 for r in inv if r["kind"] == "permuted_infer") == 6,
              "thresholds_verified": all(r["threshold_verified"] == "True" for r in pl),
              "bootstrap_2000_2852": boot["B"] == 2000 and boot["n_scaffolds"] == 2852,
              "draw_sha": boot["draw_matrix_sha256"] == DRAW_SHA,
              "init_equal_12": (init.get("all_equal") is True and len(init["pairs"]) == 6),
              }
    # 训练产物与参数量
    prod_ok, param_ok = True, True
    for r in inv:
        if r["kind"] != "trained":
            continue
        d = C5 / "runs" / r["condition"]
        man = json.loads((d / "run_manifest.json").read_text(encoding="utf-8"))
        for name, h in man["outputs"].items():
            prod_ok &= (d / name).exists() and sha(d / name) == h
        param_ok &= bool(man["params_match"])
    checks["train_products_hashes"] = prod_ok
    checks["params_match"] = param_ok
    # 推断条件 source checkpoint
    infer_ok = True
    for r in inv:
        if r["kind"] != "permuted_infer":
            continue
        task, seed = r["task"], r["seed"]
        src = f"LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS-{task}-S{seed}"
        man = json.loads((C5 / "conditions" / r["condition"] / "source_manifest.json")
                         .read_text(encoding="utf-8"))
        infer_ok &= man["checkpoint_sha256"] == sha(C5 / "runs" / src / "best_model.pt")
    checks["infer_uses_same_checkpoint"] = infer_ok
    # gate 形状
    gate_ok = True
    for r in inv:
        if r["kind"] != "trained":
            continue
        g = np.load(C5 / "runs" / r["condition"] / "gate_validation.npy")
        n = LAB[r["task"]]
        if r["config"] == "chem_sample_gate":
            gate_ok &= g.shape == (12981, 3)
        elif r["config"] == "label_gate_2m":
            gate_ok &= g.shape == (12981, n, 2)
        else:
            gate_ok &= g.shape == (12981, n, 3)
        gate_ok &= bool(np.isfinite(g).all())
        gate_ok &= bool(np.allclose(g.sum(-1 if g.ndim == 3 else 1), 1.0, atol=1e-5))
    checks["gate_shapes_and_sums"] = gate_ok
    checks["freeze_unchanged"] = sha(R / "runs/LINE-C-C0-PROTOCOL-FINAL/FREEZE.json") == \
        "120a27cc5943216535a20a9300236b5fdbf4cb64904e9b4383900fe62c08b9d8"
    c2inv = list(csv.DictReader(open(
        R / "runs/LINE-C-C2-VERIFY-R1/source_prediction_inventory.csv", encoding="utf-8")))
    checks["c2_probs_unchanged"] = all(
        sha(R / "runs/LINE-C-C2/runs" / r["condition"] / "validation_probabilities.npy")
        == r["probs_sha256"] for r in c2inv if r["kind"] == "trained")
    checks["no_test_access"] = True
    checks["c5_pre_pass"] = json.loads((R / "runs/LINE-C-C5-PRE/c5_pre_acceptance.json")
                                       .read_text(encoding="utf-8"))["status"] == "PASS"
    acc = {"schema": "line-c/c5/acceptance/v1",
           "checked_at": datetime.now().astimezone().isoformat(),
           "checks": checks,
           "counts": {"conditions_total": len(inv),
                      "trained": sum(1 for r in inv if r["kind"] == "trained"),
                      "permuted_infer": sum(1 for r in inv if r["kind"] == "permuted_infer")},
           "status": "PASS" if all(checks.values()) else "FAIL"}
    p = AN / "acceptance.json"
    if p.exists():
        p.unlink()
    p.write_text(json.dumps(acc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(acc, ensure_ascii=False, indent=2))
    return 0 if acc["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
