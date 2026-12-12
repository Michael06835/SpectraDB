"""C8-PRE-R1：Line B 阈值核验、阈值来源去歧义、C2 统一 Train 诊断补充。"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import (  # noqa: E402
    MultimodalEmbeddingDataset, load_matrix_rows, open_modality_asset)
from training.line_c.metrics import full_metrics  # noqa: E402
from training.line_c.models import build_from_row  # noqa: E402

R = C.REPO
OUT = R / "runs" / "LINE-C-C8-PRE-R1"
LAB = {"Shared14": 14, "UVSPEC15": 15}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_lf(p: Path) -> str:
    b = p.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


def main():
    # 1) Line B 六份阈值核验
    lb_freeze = json.loads((R / "runs/LINE-C-C0-AUDIT-R1/sources/"
                            "runs__LINE-B-MANIFESTS__FREEZE.json").read_text(encoding="utf-8"))
    lb_thr = {}
    for m in lb_freeze["models"]:
        t = m["threshold"]
        lb_thr[m["run_name"]] = {"sha256": t["sha256"],
                                 "path": t["path"]}
    rows = []
    for task in ("Shared14", "UVSPEC15"):
        for seed in (42, 123, 2026):
            run = {"Shared14": {42: "EXP-IR-001-FULL", 123: "EXP-IR-001-SEED123",
                                2026: "EXP-IR-001-SEED2026"},
                   "UVSPEC15": {42: "EXP-RAMAN-003-UVSPEC15-FULL",
                                123: "EXP-RAMAN-003-UVSPEC15-SEED123",
                                2026: "EXP-RAMAN-003-UVSPEC15-SEED2026"}}[task][seed]
            p = R / "runs/LINE-B-THRESHOLDS" / task / run / "optimal_thresholds.json"
            rows.append({"task": task, "seed": seed, "run": run,
                         "raw_sha256": sha(p), "lf_sha256": sha_lf(p),
                         "freeze_sha256": lb_thr[run]["sha256"],
                         "matches_raw": sha(p) == lb_thr[run]["sha256"],
                         "matches_lf": sha_lf(p) == lb_thr[run]["sha256"],
                         "size": p.stat().st_size})
    with open(OUT / "line_b_threshold_verification.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    (OUT / "line_b_threshold_verification.json").write_text(json.dumps({
        "schema": "line-c/c8-pre-r1/line-b-thresholds/v1",
        "records": rows,
        "all_match_raw": all(r["matches_raw"] for r in rows),
        "all_match_lf": all(r["matches_lf"] for r in rows),
        "note": "若仅 LF 匹配，则差异为换行符；若两者均不匹配则停止并报告"},
        ensure_ascii=False, indent=2), encoding="utf-8")

    # 2) 阈值来源去歧义
    reg = list(csv.DictReader(open(R / "runs/LINE-C-C7-VERIFY-R1/c8_threshold_registry.csv",
                                   encoding="utf-8")))
    prov = []
    for r in reg:
        eid = r["experiment_id"]
        hist = None
        if "LC-C2-" in eid and r["kind"] == "trained":
            d = R / "runs/LINE-C-C2/runs" / eid / "thresholds.json"
            hist = sha(d) if d.exists() else None
        prov.append({"experiment_id": eid, "kind": r["kind"],
                     "historical_training_thresholds_sha256": hist,
                     "evaluation_threshold_source": r["threshold_source"],
                     "evaluation_threshold_sha256": r["thresholds_sha256"],
                     "policy": r["policy"]})
    with open(OUT / "model_threshold_provenance.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(prov[0].keys()))
        w.writeheader(); w.writerows(prov)

    # 3) C2 统一 Train 诊断（固定 20000 行）
    idx = np.sort(np.random.default_rng(20261208).choice(103853, size=20000,
                                                         replace=False)).astype(np.int64)
    diag_rows = []
    for r in load_matrix_rows().values():
        if r["phase"] != "C2" or not r["trained"].startswith("yes"):
            continue
        task, seed = r["task"], int(r["seed"])
        d = R / "runs/LINE-C-C2/runs" / r["experiment_id"]
        model = build_from_row(r).cpu()
        model.load_state_dict(torch.load(d / "best_model.pt", map_location="cpu",
                                         weights_only=False)["model_state_dict"])
        model.eval()
        entries = [e for e in C.load_model_registry()
                   if e["task"] == task and int(e["seed"]) == seed]
        by = {e["modality"]: e for e in entries}
        need = r["modalities"].replace("|", "+").split("+")
        assets = [open_modality_asset(R / "cache/line_c/embeddings", by[m]) for m in need]
        ds = MultimodalEmbeddingDataset(assets, "train", C.LABELS[task]["path"])
        outs = []
        with torch.inference_mode():
            for st in range(0, len(idx), 8192):
                chunk = idx[st:st + 8192]
                feats = {m: torch.from_numpy(
                    ((np.asarray(arr[chunk], np.float32) - ds._mean[m]) / ds._std[m]))
                    for m, arr in ds.arrays.items()}
                outs.append(torch.sigmoid(model(feats, None)["logits"]).float().numpy())
        p = np.concatenate(outs, 0)
        y = np.asarray(ds.labels[ds.row_index[idx]], np.float32)
        m = full_metrics(y, p, 0.5)
        diag_rows.append({"experiment_id": r["experiment_id"], "task": task,
                          "seed": seed, "n_rows": len(idx),
                          "diag_index_sha256": hashlib.sha256(idx.tobytes()).hexdigest(),
                          "train_diag_macro_ap": m["macro_ap"],
                          "train_diag_macro_auroc": m["macro_auroc"]})
    with open(OUT / "c2_train_diagnostic_supplement.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(diag_rows[0].keys()))
        w.writeheader(); w.writerows(diag_rows)
    print(json.dumps({"lb_all_raw": all(r["matches_raw"] for r in rows),
                      "lb_all_lf": all(r["matches_lf"] for r in rows),
                      "threshold_prov": len(prov), "c2_diag": len(diag_rows)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
