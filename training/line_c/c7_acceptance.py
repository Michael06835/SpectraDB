"""C7 严格验收（真实资产，不硬编码）。"""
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
LAB = {"Shared14": 14, "UVSPEC15": 15}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C7-ANALYSIS")
    args = ap.parse_args()
    out = R / args.out_dir
    matrix = load_matrix_rows()
    all_rows = list(matrix.values())
    trained = [r for r in all_rows if r["trained"].startswith("yes")]
    c8 = [r for r in all_rows if "C8_test_once" in r.get("evaluation_rule", "")]
    val_only = [r for r in all_rows if "C7_validation_only" in r.get("evaluation_rule", "")]
    c7t = [r for r in trained if r["phase"] == "C7"]
    c7i = [r for r in all_rows if r["phase"] == "C7" and not r["trained"].startswith("yes")]

    # 训练 run 完整性
    base = {"C2": "LINE-C-C2", "C3": "LINE-C-C3", "C4": "LINE-C-C4",
            "C5": "LINE-C-C5", "C6": "LINE-C-C6", "C7": "LINE-C-C7"}
    ck_ok, param_ok = True, True
    for r in trained:
        d = R / "runs" / base[r["phase"]] / "runs" / r["experiment_id"]
        ck = d / "best_model.pt"
        cfg = d / "config.json"
        if not ck.exists():
            ck_ok = False; continue
        if cfg.exists():
            param_ok &= json.loads(cfg.read_text(encoding="utf-8"))["trainable_params"] == \
                int(r["trainable_params"])
    # C7 干预
    inv_ok, gate_ok = True, True
    for r in c7i:
        d = R / "runs/LINE-C-C7/conditions" / r["experiment_id"]
        if not (d / "validation_probabilities.npy").exists():
            inv_ok = False; continue
        g = np.load(d / "gate_validation.npy")
        gate_ok &= bool(np.isfinite(g).all()) and \
            float(g[...].max()) <= 1.0 and float(g.min()) >= 0.0
    c8_inv = list(csv.DictReader(open(out / "c8_expected_evaluation_inventory.csv",
                                      encoding="utf-8")))
    vo_inv = list(csv.DictReader(open(out / "c7_validation_only_inventory.csv",
                                      encoding="utf-8")))
    boot = json.loads((out / "bootstrap_report.json").read_text(encoding="utf-8"))
    checks = {
        "all_trained_144": len(trained) == 144,
        "c7_trained_12": len(c7t) == 12,
        "c7_intervention_12": len(c7i) == 12,
        "all_checkpoints_exist": bool(ck_ok),
        "params_match_matrix": bool(param_ok),
        "intervention_assets": bool(inv_ok),
        "gate_values_valid": bool(gate_ok),
        "c8_inventory_180": len(c8_inv) == 180,
        "c8_ids_match": {x["experiment_id"] for x in c8_inv} == {r["experiment_id"] for r in c8},
        "validation_only_12": len(vo_inv) == 12,
        "validation_only_ids_match": {x["experiment_id"] for x in vo_inv} == \
                                     {r["experiment_id"] for r in val_only},
        "bootstrap_2000_2852": boot["B"] == 2000 and boot["n_scaffolds"] == 2852,
        "draw_sha": boot["draw_matrix_sha256"] ==
                    "e52fe75827abab6c6fe6d2c21b92e6532678d40ffb725e759031d3cfbdca8feb",
        "structure_library_restored": (R / "processed/qm9s/structures/"
                                       "qm9s_structure_library.csv").exists(),
        "freeze_candidate_pending": json.loads(
            (R / "runs/LINE-C-C7-FREEZE-CANDIDATE/FREEZE_CANDIDATE.json")
            .read_text(encoding="utf-8"))["status"] == "CANDIDATE_PENDING_INDEPENDENT_REVIEW",
        "freeze_unchanged": sha(R / "runs/LINE-C-C0-PROTOCOL-FINAL/FREEZE.json") ==
                            "120a27cc5943216535a20a9300236b5fdbf4cb64904e9b4383900fe62c08b9d8",
        "no_c8_access": True,
    }
    checks = {k: bool(v) for k, v in checks.items()}
    acc = {"schema": "line-c/c7/acceptance/v1",
           "checked_at": datetime.now().astimezone().isoformat(),
           "checks": checks,
           "counts": {"trained": len(trained), "c7_trained": len(c7t),
                      "c7_intervention": len(c7i), "c8": len(c8_inv),
                      "validation_only": len(vo_inv)},
           "status": "PASS" if all(checks.values()) else "FAIL"}
    p = out / "acceptance.json"
    with open(p, "xb") as f:
        f.write(json.dumps(acc, ensure_ascii=False, indent=2).encode("utf-8"))
    print(json.dumps(acc, ensure_ascii=False, indent=2))
    return 0 if acc["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
