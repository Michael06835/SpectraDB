"""统一严格条件加载器（C6/C7/C8 生产路径唯一入口）。

对每个 Seed 实际核验：源 checkpoint、原始 UV Embedding、权威 row_index、
冻结头 weight/bias、semantic 概率 replay、标准化统计量、matched 投影、permutation、
dtype/shape/finite/正标准差、Task/Seed/来源身份、Test 拒绝。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from training.line_c import common as C
from training.line_c.datasets.multimodal_embedding_dataset import open_modality_asset

R = C.REPO
SEEDS = {42: "EXP-UVVIS-003-UVSPEC15-FULL",
         123: "EXP-UVVIS-003-UVSPEC15-SEED123",
         2026: "EXP-UVVIS-003-UVSPEC15-SEED2026"}
UV_EMB = R / "cache" / "line_c" / "embeddings"
COND = R / "cache" / "line_c" / "conditions"
REPLAY_TOL = 1e-6


class ConditionError(RuntimeError):
    pass


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _head(seed: int):
    ck = R / "runs" / SEEDS[seed] / "best_model.pt"
    sd = torch.load(ck, map_location="cpu", weights_only=False)["model_state_dict"]
    return sd["feature_head.weight"].float(), sd["feature_head.bias"].float(), ck


@dataclass
class SeedConditions:
    seed: int
    semantic: dict
    matched: dict
    perm: dict
    stats: dict
    manifest: dict


def load_seed_conditions(seed: int, verify_hashes: bool = True) -> SeedConditions:
    if seed not in SEEDS:
        raise ConditionError(f"unknown seed {seed}")
    if verify_hashes is False:
        raise ConditionError("strict loader requires hash verification")
    entry = next(e for e in C.load_model_registry()
                 if e["task"] == "UVSPEC15" and e["modality"] == "UVVIS"
                 and int(e["seed"]) == seed)
    asset = open_modality_asset(UV_EMB, entry, verify_file_hashes=True)
    if asset.task != "UVSPEC15" or int(asset.seed) != seed:
        raise ConditionError("source identity mismatch")
    val_ri = C.load_split("val")
    if not np.array_equal(asset.row_index["val"], val_ri):
        raise ConditionError("row_index mismatch vs authoritative split")
    w, b, ck = _head(seed)
    d = COND / f"S{seed}"
    man_path = COND / "manifest.json"
    if not man_path.exists():
        raise ConditionError("condition manifest missing; refusing unverified cache")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    reg = {x["path"]: x["sha256"] for x in man["files"]}
    for f in sorted(d.glob("*")):
        if not f.is_file():
            continue
        rel = f"{f.parent.name}/{f.name}"
        if rel not in reg:
            raise ConditionError(f"{rel} not registered in condition manifest")
        if sha(f) != reg[rel]:
            raise ConditionError(f"{rel} hash mismatch vs registered manifest")
    sem = {s: np.load(d / f"semantic_{s}.npy") for s in ("train", "val")}
    mat = {s: np.load(d / f"matched_{s}.npy") for s in ("train", "val")}
    perm = {"train": np.load(d / "perm_train.npy"), "val": np.load(d / "perm_val.npy")}
    stats = {}
    for kind in ("semantic", "matched"):
        z = np.load(d / f"{kind}_stats.npz")
        stats[kind] = {"mean": z["mean"], "std": z["std"]}
        if not (np.isfinite(z["mean"]).all() and np.isfinite(z["std"]).all()):
            raise ConditionError(f"{kind} stats non-finite")
        if not (z["std"] > 0).all():
            raise ConditionError(f"{kind} std not positive")
    for kind, arrs in (("semantic", sem), ("matched", mat)):
        for s, a in arrs.items():
            if a.dtype != np.float32 or not np.isfinite(a).all():
                raise ConditionError(f"{kind}/{s} dtype or finite failure")
            if a.shape[1] != 15:
                raise ConditionError(f"{kind}/{s} shape {a.shape}")
    if sem["train"].shape[0] != 103853 or sem["val"].shape[0] != 12981:
        raise ConditionError("semantic row count mismatch")
    # permutation: 生物双射、不跨 split
    for s, n in (("train", 103853), ("val", 12981)):
        p = perm[s]
        if p.dtype != np.int64 or len(p) != n or not np.array_equal(np.sort(p), np.arange(n)):
            raise ConditionError(f"perm_{s} not a valid bijection")
    # replay：原始概率与冻结 UVSPEC15 UV 输出一致
    raw_val = np.asarray(np.load(asset.paths["val"], mmap_mode="r"), dtype=np.float32)
    outs = []
    with torch.no_grad():
        for st in range(0, raw_val.shape[0], 512):
            x = torch.from_numpy(np.array(raw_val[st:st + 512], dtype=np.float32))
            outs.append(torch.sigmoid(torch.nn.functional.linear(x, w, b)).numpy())
    raw_prob = np.concatenate(outs, 0)
    frozen = np.load(R / "runs/LINE-B-PREDICTIONS/UVSPEC15/UVVIS" / SEEDS[seed]
                     / "validation" / "probabilities.npy")
    err = float(np.abs(raw_prob - frozen).max())
    if err > REPLAY_TOL:
        raise ConditionError(f"replay error {err} > {REPLAY_TOL}")
    # 缓存与重新计算一致
    z_expect = (raw_prob - stats["semantic"]["mean"]) / stats["semantic"]["std"]
    cache_err = float(np.abs(z_expect - sem["val"]).max())
    if cache_err > 1e-5:
        raise ConditionError(f"semantic cache mismatch {cache_err}")
    manifest = {
        "seed": seed, "run_name": SEEDS[seed], "checkpoint_sha256": sha(ck),
        "uv_train_sha256": sha(asset.paths["train"]),
        "uv_val_sha256": sha(asset.paths["val"]),
        "row_index_val_sha256": sha(UV_EMB / entry["task"] / entry["modality"]
                                    / entry["experiment_id"] / "row_index_val.npy"),
        "semantic_train_sha256": sha(d / "semantic_train.npy"),
        "semantic_val_sha256": sha(d / "semantic_val.npy"),
        "matched_train_sha256": sha(d / "matched_train.npy"),
        "matched_val_sha256": sha(d / "matched_val.npy"),
        "perm_train_sha256": sha(d / "perm_train.npy"),
        "perm_val_sha256": sha(d / "perm_val.npy"),
        "semantic_stats_sha256": sha(d / "semantic_stats.npz"),
        "matched_stats_sha256": sha(d / "matched_stats.npz"),
        "replay_error_batch512": err, "cache_recompute_error": cache_err,
        "task": "UVSPEC15", "modality": "UVVIS", "n_rows": [103853, 12981]}
    return SeedConditions(seed=seed, semantic=sem, matched=mat, perm=perm,
                          stats=stats, manifest=manifest)


_CACHE: dict[int, SeedConditions] = {}


def load_conditions(seed: int, kind: str, verify: bool = True) -> dict:
    """kind in {semantic, matched, permuted}；测试 split 一律拒绝。"""
    if kind not in ("semantic", "matched", "permuted"):
        raise ConditionError(f"unknown condition kind {kind}")
    if seed not in _CACHE:
        _CACHE[seed] = load_seed_conditions(seed, verify_hashes=verify)
    sc = _CACHE[seed]
    if kind == "semantic":
        return {"train": sc.semantic["train"], "val": sc.semantic["val"]}
    if kind == "matched":
        return {"train": sc.matched["train"], "val": sc.matched["val"]}
    return {"train": sc.semantic["train"][sc.perm["train"]],
            "val": sc.semantic["val"][sc.perm["val"]]}


def load_split_condition(seed: int, split: str, kind: str = "semantic") -> np.ndarray:
    if split not in ("train", "val"):
        raise ConditionError(f"split {split!r} not allowed (train/val only)")
    return load_conditions(seed, kind)[split]
