"""C5 条件缓存：semantic / matched / permutation（不覆盖 C1 Embedding）。

semantic:
  s_raw = sigmoid(FrozenHead15(raw_z_UV))，raw_z_UV 为**未标准化**的 256 维 UV Embedding；
  先计算冻结头预测，再做 Train-only z-score。
matched:
  R_fixed ~ N(0,1) shape (15,256)，RNG 20261207；先在原始 Embedding 上投影，
  再使用**独立**的 Train-only mean/std 标准化。
permutation:
  独立生成 Train / Validation 置换（不跨 split），只置换 semantic 条件行。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import open_modality_asset  # noqa: E402

R = C.REPO
CACHE = R / "cache" / "line_c" / "conditions"
EMB = R / "cache" / "line_c" / "embeddings"
RNG = 20261207
SEEDS = {42: "EXP-UVVIS-003-UVSPEC15-FULL",
         123: "EXP-UVVIS-003-UVSPEC15-SEED123",
         2026: "EXP-UVVIS-003-UVSPEC15-SEED2026"}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen_head(run_name: str):
    ck = R / "runs" / run_name / "best_model.pt"
    obj = torch.load(ck, map_location="cpu", weights_only=False)
    sd = obj["model_state_dict"]
    w = sd["feature_head.weight"].float()      # [15,256]
    b = sd["feature_head.bias"].float()
    return w, b, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C5-PRE")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = R / out
    out.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    r_fixed = np.random.default_rng(RNG).normal(size=(15, 256)).astype(np.float64)
    r_path = CACHE / "R_fixed.npy"
    if r_path.exists():
        raise SystemExit("R_fixed already exists; refusing to overwrite")
    np.save(r_path, r_fixed)
    r_sha = sha(r_path)

    inv, replay = [], {"schema": "line-c/c5/semantic-replay/v1", "tolerance": 1e-6,
                       "models": []}
    for seed, run_name in SEEDS.items():
        d = CACHE / f"S{seed}"
        d.mkdir(parents=True, exist_ok=True)
        entry = next(e for e in C.load_model_registry()
                     if e["task"] == "UVSPEC15" and e["modality"] == "UVVIS"
                     and int(e["seed"]) == seed)
        asset = open_modality_asset(EMB, entry, verify_file_hashes=True)
        w, b, ck = frozen_head(run_name)
        raw = {"train": np.load(asset.paths["train"], mmap_mode="r"),
               "val": np.load(asset.paths["val"], mmap_mode="r")}
        sem = {}
        for split in ("train", "val"):
            arr = np.asarray(raw[split], dtype=np.float32)
            chunks = []
            with torch.no_grad():
                for st in range(0, arr.shape[0], 4096):
                    x = torch.from_numpy(np.array(arr[st:st + 4096], dtype=np.float32))
                    chunks.append(torch.sigmoid(torch.nn.functional.linear(x, w, b)).numpy())
            sem[split] = np.concatenate(chunks, 0).astype(np.float32)
        # 冻结头 replay：Validation 原始语义概率 vs 冻结 UVSPEC15 UV 概率
        frozen_val = np.load(R / "runs/LINE-B-PREDICTIONS/UVSPEC15/UVVIS" / run_name
                             / "validation" / "probabilities.npy")
        rep_err = float(np.abs(sem["val"] - frozen_val).max())
        replay["models"].append({"seed": seed, "run_name": run_name,
                                 "checkpoint_sha256": sha(ck),
                                 "max_abs_diff": rep_err,
                                 "pass": rep_err <= 1e-6})
        # Train-only z-score
        mu = sem["train"].astype(np.float64).mean(0)
        sd = sem["train"].astype(np.float64).std(0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        z = {s: ((sem[s] - mu) / sd).astype(np.float32) for s in ("train", "val")}
        np.save(d / "semantic_train.npy", z["train"])
        np.save(d / "semantic_val.npy", z["val"])
        np.savez(d / "semantic_stats.npz", mean=mu.astype(np.float32), std=sd.astype(np.float32))
        # matched：固定随机投影 + 独立 z-score
        mraw = {}
        for split in ("train", "val"):
            arr = np.asarray(raw[split], dtype=np.float32)
            mraw[split] = (torch.from_numpy(arr.astype(np.float64))
                           @ torch.from_numpy(r_fixed).t()).numpy().astype(np.float32)
        mmu = mraw["train"].astype(np.float64).mean(0)
        msd = mraw["train"].astype(np.float64).std(0)
        msd = np.where(msd < 1e-8, 1.0, msd)
        mz = {s: ((mraw[s] - mmu) / msd).astype(np.float32) for s in ("train", "val")}
        np.save(d / "matched_train.npy", mz["train"])
        np.save(d / "matched_val.npy", mz["val"])
        np.savez(d / "matched_stats.npz", mean=mmu.astype(np.float32), std=msd.astype(np.float32))
        # 置换（不跨 split）
        ntr, nva = len(z["train"]), len(z["val"])
        perm_tr = np.random.default_rng(RNG).permutation(ntr).astype(np.int64)
        perm_va = np.random.default_rng(RNG).permutation(nva).astype(np.int64)
        np.save(d / "perm_train.npy", perm_tr)
        np.save(d / "perm_val.npy", perm_va)
        inv.append({"seed": seed, "dir": str(d.relative_to(R)), "run_name": run_name,
                    "checkpoint_sha256": sha(ck),
                    "uv_embedding_train_sha256": sha(asset.paths["train"]),
                    "uv_embedding_val_sha256": sha(asset.paths["val"]),
                    "semantic_train_shape": list(z["train"].shape),
                    "semantic_val_shape": list(z["val"].shape),
                    "matched_train_shape": list(mz["train"].shape),
                    "semantic_train_sha256": sha(d / "semantic_train.npy"),
                    "semantic_val_sha256": sha(d / "semantic_val.npy"),
                    "matched_train_sha256": sha(d / "matched_train.npy"),
                    "matched_val_sha256": sha(d / "matched_val.npy"),
                    "perm_train_sha256": sha(d / "perm_train.npy"),
                    "perm_val_sha256": sha(d / "perm_val.npy"),
                    "replay_max_abs_diff": rep_err,
                    "semantic_val_mean": [float(x) for x in z["val"].mean(0)[:3]],
                    "semantic_val_std": [float(x) for x in z["val"].std(0)[:3]]})

    with open(out / "condition_cache_inventory.csv", "w", newline="",
              encoding="utf-8") as f:
        import csv
        wtr = csv.DictWriter(f, fieldnames=list(inv[0].keys()))
        wtr.writeheader(); wtr.writerows(inv)
    replay["all_pass"] = all(m["pass"] for m in replay["models"])
    p = out / "semantic_replay_report.json"
    C.ensure_absent(p)
    p.write_text(json.dumps(replay, ensure_ascii=False, indent=2), encoding="utf-8")

    perm_manifest = {"schema": "line-c/c5/permutation-manifest/v1",
                     "rng": RNG, "note": "只置换 semantic 条件行；不改变光谱/标签/Embedding 顺序",
                     "seeds": {}}
    for seed in SEEDS:
        d = CACHE / f"S{seed}"
        perm_manifest["seeds"][str(seed)] = {
            "perm_train_sha256": sha(d / "perm_train.npy"),
            "perm_val_sha256": sha(d / "perm_val.npy"),
            "n_train": int(len(np.load(d / "perm_train.npy"))),
            "n_val": int(len(np.load(d / "perm_val.npy"))),
            "bijective": bool(np.array_equal(np.sort(np.load(d / "perm_train.npy")),
                                             np.arange(103853)) and
                              np.array_equal(np.sort(np.load(d / "perm_val.npy")),
                                             np.arange(12981)))}
    p = out / "permutation_manifest.json"
    C.ensure_absent(p)
    p.write_text(json.dumps(perm_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    proj = {"schema": "line-c/c5/random-projection-manifest/v1",
            "rng": RNG, "shape": [15, 256], "dtype": "float64",
            "path": str(r_path.relative_to(R)), "sha256": r_sha,
            "used_by": "matched 条件（投影后再做独立 Train-only z-score）"}
    p = out / "random_projection_manifest.json"
    C.ensure_absent(p)
    p.write_text(json.dumps(proj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"replay": replay["all_pass"], "n_models": len(inv),
                      "r_sha": r_sha}, ensure_ascii=False, indent=2))
    return 0 if replay["all_pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
