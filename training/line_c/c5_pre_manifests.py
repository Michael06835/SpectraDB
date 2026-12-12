"""从既有 C5 条件缓存重建 manifest（只读，不重算/不覆盖缓存）。"""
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
from training.line_c.datasets.multimodal_embedding_dataset import open_modality_asset  # noqa: E402

R = C.REPO
CACHE = R / "cache" / "line_c" / "conditions"
OUT = R / "runs" / "LINE-C-C5-PRE"
EMB = R / "cache" / "line_c" / "embeddings"
SEEDS = {42: "EXP-UVVIS-003-UVSPEC15-FULL",
         123: "EXP-UVVIS-003-UVSPEC15-SEED123",
         2026: "EXP-UVVIS-003-UVSPEC15-SEED2026"}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    inv, replay = [], {"schema": "line-c/c5/semantic-replay/v1", "tolerance": 1e-6,
                       "models": []}
    for seed, run_name in SEEDS.items():
        d = CACHE / f"S{seed}"
        entry = next(e for e in C.load_model_registry()
                     if e["task"] == "UVSPEC15" and e["modality"] == "UVVIS"
                     and int(e["seed"]) == seed)
        asset = open_modality_asset(EMB, entry, verify_file_hashes=True)
        ck = R / "runs" / run_name / "best_model.pt"
        sd = torch.load(ck, map_location="cpu", weights_only=False)["model_state_dict"]
        w, b = sd["feature_head.weight"].float(), sd["feature_head.bias"].float()
        raw = np.asarray(np.load(asset.paths["val"], mmap_mode="r"), dtype=np.float32)
        outs = []
        with torch.no_grad():
            for st in range(0, raw.shape[0], 4096):
                x = torch.from_numpy(np.array(raw[st:st + 4096], dtype=np.float32))
                outs.append(torch.sigmoid(torch.nn.functional.linear(x, w, b)).numpy())
        raw_val = np.concatenate(outs, 0)
        frozen = np.load(R / "runs/LINE-B-PREDICTIONS/UVSPEC15/UVVIS" / run_name
                         / "validation" / "probabilities.npy")
        err = float(np.abs(raw_val - frozen).max())
        replay["models"].append({"seed": seed, "run_name": run_name,
                                 "checkpoint_sha256": sha(ck), "max_abs_diff": err,
                                 "pass": err <= 1e-6})
        inv.append({"seed": seed, "dir": str(d.relative_to(R)), "run_name": run_name,
                    "checkpoint_sha256": sha(ck),
                    "uv_embedding_train_sha256": sha(asset.paths["train"]),
                    "uv_embedding_val_sha256": sha(asset.paths["val"]),
                    "semantic_train_shape": list(np.load(d / "semantic_train.npy",
                                                         mmap_mode="r").shape),
                    "semantic_val_shape": list(np.load(d / "semantic_val.npy",
                                                       mmap_mode="r").shape),
                    "matched_train_shape": list(np.load(d / "matched_train.npy",
                                                        mmap_mode="r").shape),
                    "semantic_train_sha256": sha(d / "semantic_train.npy"),
                    "semantic_val_sha256": sha(d / "semantic_val.npy"),
                    "matched_train_sha256": sha(d / "matched_train.npy"),
                    "matched_val_sha256": sha(d / "matched_val.npy"),
                    "perm_train_sha256": sha(d / "perm_train.npy"),
                    "perm_val_sha256": sha(d / "perm_val.npy"),
                    "replay_max_abs_diff": err})
    replay["all_pass"] = all(m["pass"] for m in replay["models"])
    (OUT / "semantic_replay_report.json").write_text(
        json.dumps(replay, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(OUT / "condition_cache_inventory.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(inv[0].keys()))
        wr.writeheader(); wr.writerows(inv)
    perm = {"schema": "line-c/c5/permutation-manifest/v1", "rng": 20261207,
            "note": "只置换 semantic 条件行；不改变光谱/标签/Embedding 顺序",
            "seeds": {}}
    for seed in SEEDS:
        d = CACHE / f"S{seed}"
        pt = np.load(d / "perm_train.npy"); pv = np.load(d / "perm_val.npy")
        perm["seeds"][str(seed)] = {
            "perm_train_sha256": sha(d / "perm_train.npy"),
            "perm_val_sha256": sha(d / "perm_val.npy"),
            "n_train": int(len(pt)), "n_val": int(len(pv)),
            "bijective": bool(np.array_equal(np.sort(pt), np.arange(103853))
                              and np.array_equal(np.sort(pv), np.arange(12981)))}
    (OUT / "permutation_manifest.json").write_text(
        json.dumps(perm, ensure_ascii=False, indent=2), encoding="utf-8")
    proj = {"schema": "line-c/c5/random-projection-manifest/v1", "rng": 20261207,
            "shape": [15, 256], "dtype": "float64",
            "path": "cache/line_c/conditions/R_fixed.npy",
            "sha256": sha(CACHE / "R_fixed.npy"),
            "used_by": "matched 条件（投影后独立 Train-only z-score）"}
    (OUT / "random_projection_manifest.json").write_text(
        json.dumps(proj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"replay": replay["all_pass"], "r": proj["sha256"],
                      "n": len(inv)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
