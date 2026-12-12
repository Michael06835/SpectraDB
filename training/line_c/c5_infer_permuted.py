"""C5 推断期置换（permuted_infer）：同一 checkpoint，仅置换 Validation 语义行。"""
from __future__ import annotations

import argparse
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
from training.line_c.models import build_from_row  # noqa: E402

R = C.REPO
LAB = {"Shared14": 14, "UVSPEC15": 15}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C5")
    args = ap.parse_args()
    out = R / args.out_dir
    cache = R / "cache/line_c/embeddings"
    val_ri = C.load_split("val")
    matrix = load_matrix_rows()
    rows = [r for r in matrix.values()
            if r["phase"] == "C5" and not r["trained"].startswith("yes")]
    results = []
    for row in rows:
        eid = row["experiment_id"]
        task, seed = row["task"], int(row["seed"])
        src = f"LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS-{task}-S{seed}"
        ck = R / "runs/LINE-C-C5/runs" / src / "best_model.pt"
        obj = torch.load(ck, map_location="cpu", weights_only=False)
        model = build_from_row(matrix[src]).cpu()
        model.load_state_dict(obj["model_state_dict"])
        model.eval()
        entries = [e for e in C.load_model_registry()
                   if e["task"] == task and int(e["seed"]) == seed]
        assets = [open_modality_asset(cache, e) for e in entries]
        ds = MultimodalEmbeddingDataset(assets, "val", C.LABELS[task]["path"])
        sem = np.load(R / "cache/line_c/conditions" / f"S{seed}" /
                      "semantic_val.npy")[np.load(R / "cache/line_c/conditions" / f"S{seed}" /
                                                  "perm_val.npy")]
        outs, gates = [], []
        with torch.inference_mode():
            for st in range(0, len(ds), 4096):
                chunk = np.arange(st, min(st + 4096, len(ds)))
                feats = {m: torch.from_numpy(
                    (np.asarray(arr[chunk], dtype=np.float32) - ds._mean[m]) / ds._std[m])
                    for m, arr in ds.arrays.items()}
                o = model(feats, torch.from_numpy(sem[chunk]))
                outs.append(torch.sigmoid(o["logits"]).float().numpy())
                gates.append(o["gate"].float().numpy())
        p = np.concatenate(outs, 0).astype(np.float32)
        g = np.concatenate(gates, 0).astype(np.float32)
        d = out / "conditions" / eid
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "validation_probabilities.npy", p)
        np.save(d / "validation_row_index.npy", np.asarray(val_ri, np.int64))
        np.save(d / "validation_labels.npy",
                np.asarray(np.load(C.LABELS[task]["path"])[val_ri], np.float32))
        np.save(d / "gate_validation.npy", g)
        (d / "source_manifest.json").write_text(json.dumps({
            "condition": eid, "kind": "permuted_infer", "task": task, "seed": seed,
            "source_checkpoint": str(ck.relative_to(R)), "checkpoint_sha256": sha(ck),
            "semantic_permutation_sha256": sha(R / "cache/line_c/conditions" / f"S{seed}"
                                               / "perm_val.npy"),
            "note": "同一 checkpoint、同一特征/标签/顺序，仅置换 Validation 语义行"},
            ensure_ascii=False, indent=2), encoding="utf-8")
        results.append({"experiment_id": eid, "sha256": sha(d / "validation_probabilities.npy")})
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    p = out / "permuted_infer_manifest.json"
    C.ensure_absent(p)
    p.write_text(json.dumps({"n": len(results), "conditions": results}, indent=2),
                 encoding="utf-8")


if __name__ == "__main__":
    main()
