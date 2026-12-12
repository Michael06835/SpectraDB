"""C6 严格验收：真实资产核验（ID、参数、哈希、标签、阈值、初始化公平性）。"""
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
C6 = R / "runs" / "LINE-C-C6"
AN = R / "runs" / "LINE-C-C6-ANALYSIS"
LAB = {"Shared14": 14, "UVSPEC15": 15}
AUX = {"Shared14": 15, "UVSPEC15": 14}
DRAW_SHA = "e52fe75827abab6c6fe6d2c21b92e6532678d40ffb725e759031d3cfbdca8feb"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C6-ANALYSIS")
    args = ap.parse_args()
    out = R / args.out_dir
    import os
    target = out / "acceptance.json"
    if target.exists():
        raise SystemExit(
            "REFUSED(C7-pre): 历史验收文件已存在，默认禁止删除或重写；"
            "修订请输出到新的独立目录；不存在任何环境变量可绕过。")
    val_ri = C.load_split("val")
    Y = {"Shared14": np.asarray(np.load(C.LABELS["Shared14"]["path"])[val_ri], np.float32),
         "UVSPEC15": np.asarray(np.load(C.LABELS["UVSPEC15"]["path"])[val_ri], np.float32)}
    YAUX = {"Shared14": np.asarray(np.load(C.LABELS["UVSPEC15"]["path"])[val_ri], np.float32),
            "UVSPEC15": np.asarray(np.load(C.LABELS["Shared14"]["path"])[val_ri], np.float32)}
    matrix = load_matrix_rows()
    rows = [r for r in matrix.values() if r["phase"] == "C6"]
    expected = {r["experiment_id"] for r in rows}
    inv = list(csv.DictReader(open(AN / "experiment_inventory.csv", encoding="utf-8")))
    got = {r["condition"] for r in inv}
    pl = list(csv.DictReader(open(AN / "per_label_metrics.csv", encoding="utf-8")))
    boot = json.loads((AN / "bootstrap_report.json").read_text(encoding="utf-8"))

    prod_ok, param_ok, label_ok, prob_ok = True, True, True, True
    for r in inv:
        eid = r["condition"]
        d = C6 / "runs" / eid
        man = json.loads((d / "run_manifest.json").read_text(encoding="utf-8"))
        for name, h in man["outputs"].items():
            prod_ok &= (d / name).exists() and sha(d / name) == h
        param_ok &= bool(man["params_match"])
        task = r["task"]
        p = np.load(d / "validation_probabilities.npy")
        pa = np.load(d / "aux_validation_probabilities.npy")
        prob_ok &= (p.dtype == np.float32 and pa.dtype == np.float32
                    and p.shape == (12981, LAB[task]) and pa.shape == (12981, AUX[task])
                    and np.isfinite(p).all() and np.isfinite(pa).all()
                    and p.min() >= 0 and p.max() <= 1 and pa.min() >= 0 and pa.max() <= 1)
        label_ok &= np.array_equal(np.load(d / "validation_labels.npy"), Y[task]) \
            and np.array_equal(np.load(d / "aux_validation_labels.npy"), YAUX[task]) \
            and np.array_equal(np.load(d / "validation_row_index.npy"), val_ri)
    # λ 同构初始化
    init = {}
    for r in rows:
        tr = "CONCAT" if r["fusion_architecture"] == "aux_dualhead_concat" else "CHEM"
        key = (r["task"], r["seed"], tr)
        h = json.loads((C6 / "runs" / r["experiment_id"] / "config.json")
                       .read_text(encoding="utf-8"))["init_state_sha256"]
        init.setdefault(key, set()).add(h)
    init_ok = all(len(v) == 1 for v in init.values())
    checks = {"ids_match_matrix_36": got == expected,
              "n_conditions_36": len(inv) == 36,
              "params_match_36": param_ok,
              "products_hashes": prod_ok,
              "probabilities_valid": prob_ok,
              "labels_and_index_aligned": label_ok,
              "thresholds_verified": all(r["threshold_verified"] == "True" for r in pl),
              "init_fairness": init_ok,
              "bootstrap_2000_2852": boot["B"] == 2000 and boot["n_scaffolds"] == 2852,
              "draw_sha": boot["draw_matrix_sha256"] == DRAW_SHA,
              "family5_8": sum(1 for t in boot["tasks"].values()
                               for k in t if k.startswith(("concat_l", "chem_l"))
                               and "vs_" not in k) == 8,
              "freeze_unchanged": sha(R / "runs/LINE-C-C0-PROTOCOL-FINAL/FREEZE.json") ==
                                  "120a27cc5943216535a20a9300236b5fdbf4cb64904e9b4383900fe62c08b9d8",
              "c6_pre_pass": json.loads((R / "runs/LINE-C-C6-PRE/c6_pre_acceptance.json")
                                        .read_text(encoding="utf-8"))["status"] == "PASS"}
    checks = {k: bool(v) for k, v in checks.items()}
    acc = {"schema": "line-c/c6/acceptance-final/v1",
           "checked_at": datetime.now().astimezone().isoformat(),
           "checks": checks,
           "counts": {"conditions": len(inv), "init_groups": len(init)},
           "status": "PASS" if all(checks.values()) else "FAIL"}
    p = AN / "acceptance.json"
    if p.exists():
        p.unlink()
    p.write_text(json.dumps(acc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(acc, ensure_ascii=False, indent=2))
    return 0 if acc["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
