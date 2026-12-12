"""Line C · 严格 Embedding 资产加载器（C1-R1 补强）。

修复点（对照上层复核意见）：
  * 不再"只检查行数后默认对齐"：每个模态的 row_index 必须与权威 split 逐元素一致，
    且所有模态之间逐元素一致；
  * 校验 manifest 与实际缓存（row_index / standardization 哈希、shape、dtype、seed、task）；
  * 缓存按**局部位置 i** 读取特征，标签按**全局 row_index[i]** 读取，二者显式区分；
  * 拒绝 Test split；
  * 完整 2 GB 哈希只在阶段启动时做一次（由 C1-R1 生成只读登记），此处只做廉价的
    manifest/索引/统计量校验。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from training.line_c import common as C

MODALITY_DIR = {"ir": "IR", "raman": "Raman", "uvvis": "UVVIS"}
VALID_SPLITS = ("train", "val")


class AssetError(C.LineCError):
    """资产不符合正式协议时抛错（绝不静默放行）。"""


@dataclass
class ModalityAsset:
    task: str
    modality: str
    experiment_id: str
    seed: int
    n_labels: int
    base: Path
    manifest: dict
    row_index: dict          # split -> np.ndarray
    paths: dict              # split -> Path (npy)
    standardization: Path
    mean: np.ndarray
    std: np.ndarray

    def features(self, split: str) -> np.ndarray:
        return np.load(self.paths[split], mmap_mode="r")


def load_matrix_rows(matrix_csv: Path | None = None) -> dict[str, dict]:
    import csv
    p = matrix_csv or (C.REPO / "runs" / "LINE-C-C0-PROTOCOL-FINAL" / "experiment_matrix.csv")
    if not p.exists():
        raise AssetError(f"experiment matrix not found: {p}")
    out = {}
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["experiment_id"]] = r
    return out


def open_modality_asset(cache_root: Path, entry: dict, expected: dict | None = None,
                        verify_file_hashes: bool = False) -> ModalityAsset:
    """打开并校验单个模型（Task×Modality×Seed）的缓存。

    `expected` 可选：用于声明该资产应属于哪个 Task/Modality/Seed/Label 数
    （C1 资产由冻结 Encoder 注册表定义；实验矩阵通过 encoder_source 引用它们）。
    """
    eid = entry["experiment_id"]
    exp = {"task": entry["task"], "modality": entry["modality"],
           "seed": int(entry["seed"]), "n_labels": int(entry["n_labels"])}
    if expected:
        for k in ("task", "modality", "seed", "n_labels"):
            if k in expected:
                exp[k] = expected[k] if k == "task" or k == "modality" else int(expected[k])
    task, modality = entry["task"], entry["modality"]
    if exp["task"] != task or exp["modality"] != modality:
        raise AssetError(f"{eid}: expected task/modality mismatch")
    if int(exp["seed"]) != int(entry["seed"]):
        raise AssetError(f"{eid}: expected seed mismatch")
    if int(exp["n_labels"]) != int(entry["n_labels"]):
        raise AssetError(f"{eid}: expected n_labels mismatch")
    base = cache_root / task / MODALITY_DIR[entry["modality_key"]] / eid
    man_p = base / "manifest.json"
    if not man_p.exists():
        raise AssetError(f"{eid}: manifest missing in {base}")
    man = json.loads(man_p.read_text(encoding="utf-8"))
    for k, v in (("experiment_id", eid), ("task", task), ("modality", modality),
                 ("n_labels", int(entry["n_labels"])), ("seed", int(entry["seed"]))):
        if man.get(k) != v:
            raise AssetError(f"{eid}: manifest {k}={man.get(k)!r} != {v!r}")
    if man.get("checkpoint_sha256_before") != entry["checkpoint_sha256"]:
        raise AssetError(f"{eid}: manifest checkpoint hash != registry")
    if not man.get("head_replay", {}).get("pass"):
        raise AssetError(f"{eid}: extraction manifest does not claim replay pass")

    row_index, paths = {}, {}
    for split in VALID_SPLITS:
        ri_p = base / f"row_index_{split}.npy"
        arr_p = base / f"{split}.npy"
        if not ri_p.exists() or not arr_p.exists():
            raise AssetError(f"{eid}: {split} cache incomplete")
        try:
            ri = np.load(ri_p, allow_pickle=False)
        except Exception as exc:  # noqa: BLE001
            raise AssetError(f"{eid}: {split} row_index unreadable/corrupt: {exc}") from exc
        if ri.dtype != np.int64:
            raise AssetError(f"{eid}: {split} row_index dtype {ri.dtype} != int64")
        if ri.ndim != 1:
            raise AssetError(f"{eid}: {split} row_index not 1-D")
        if len(np.unique(ri)) != ri.size:
            raise AssetError(f"{eid}: {split} row_index has duplicates")
        if ri.min() < 0 or ri.max() > 129816:
            raise AssetError(f"{eid}: {split} row_index out of range")
        authoritative = C.load_split(split)
        if ri.shape != authoritative.shape or not np.array_equal(ri, authoritative):
            raise AssetError(f"{eid}: {split} row_index != authoritative split")
        exp_sha = man["splits"][split]["sha256"]
        if verify_file_hashes and C.sha256_file(arr_p) != exp_sha:
            raise AssetError(f"{eid}: {split} cache file hash mismatch")
        if man.get(f"row_index_{split}_sha256") != C.sha256_file(ri_p):
            raise AssetError(f"{eid}: {split} row_index hash mismatch vs manifest")
        try:
            a = np.load(arr_p, mmap_mode="r")
        except Exception as exc:  # noqa: BLE001
            raise AssetError(f"{eid}: {split} cache unreadable/corrupt: {exc}") from exc
        if tuple(a.shape) != (len(ri), C.EMBEDDING_DIM) or str(a.dtype) != "float32":
            raise AssetError(f"{eid}: {split} cache shape/dtype mismatch {a.shape}/{a.dtype}")
        row_index[split], paths[split] = ri, arr_p

    std_p = base / "standardization.npz"
    if not std_p.exists():
        raise AssetError(f"{eid}: standardization missing")
    if man["standardization"]["sha256"] != C.sha256_file(std_p):
        raise AssetError(f"{eid}: standardization hash mismatch vs manifest")
    try:
        z = np.load(std_p, allow_pickle=False)
    except Exception as exc:  # noqa: BLE001
        raise AssetError(f"{eid}: standardization unreadable/corrupt: {exc}") from exc
    mean, std = np.asarray(z["mean"]), np.asarray(z["std"])
    if mean.shape != (C.EMBEDDING_DIM,) or std.shape != (C.EMBEDDING_DIM,):
        raise AssetError(f"{eid}: standardization shape != (256,)")
    if not (np.isfinite(mean).all() and np.isfinite(std).all()):
        raise AssetError(f"{eid}: standardization contains non-finite values")
    if not np.all(std > 0):
        raise AssetError(f"{eid}: standardization std must be strictly positive")
    return ModalityAsset(task=task, modality=modality, experiment_id=eid,
                         seed=int(entry["seed"]), n_labels=int(entry["n_labels"]),
                         base=base, manifest=man, row_index=row_index, paths=paths,
                         standardization=std_p, mean=mean, std=std)


class MultimodalEmbeddingDataset(Dataset):
    """严格对齐的多模态 Embedding Dataset。

    * 所有模态必须属于同一 Task、同一 split，且 row_index 逐元素一致；
    * 特征按局部位置 i 读取，标签按全局 row_index[i] 读取；
    * standardized=True 时使用 Train-only z-score（统计量来自资产自身）。
    """

    def __init__(self, assets: list[ModalityAsset], split: str, labels_path: Path,
                 standardized: bool = True):
        if split not in VALID_SPLITS:
            raise AssetError(f"split '{split}' is not allowed (test forbidden)")
        if not assets:
            raise AssetError("no modality asset provided")
        tasks = {a.task for a in assets}
        if len(tasks) != 1:
            raise AssetError(f"mixed tasks across modalities: {sorted(tasks)}")
        self.task = tasks.pop()
        seeds = {a.seed for a in assets}
        if len(seeds) != 1:
            raise AssetError(f"mixed seeds across modalities: {sorted(seeds)}")
        self.seed = seeds.pop()
        self.split = split
        ref = assets[0].row_index[split]
        for a in assets[1:]:
            if not np.array_equal(a.row_index[split], ref):
                raise AssetError(
                    f"{a.experiment_id}: row_index differs from {assets[0].experiment_id}")
        self.assets = assets
        # 统一使用小写模态键（与融合模型的 MOD_KEYS 对齐）
        self.modalities = [a.modality.lower() for a in assets]
        self.row_index = ref
        self.labels = np.load(labels_path, mmap_mode="r")
        if self.labels.shape[0] != 129817:
            raise AssetError(f"label matrix rows {self.labels.shape[0]} != 129817")
        if self.labels.shape[1] != assets[0].n_labels:
            raise AssetError("label count mismatch between matrix and asset")
        self.standardized = standardized
        self.arrays = {a.modality.lower(): a.features(split) for a in assets}
        self._mean = {a.modality.lower(): a.mean.astype(np.float32) for a in assets}
        self._std = {a.modality.lower(): a.std.astype(np.float32) for a in assets}

    def __len__(self) -> int:
        return int(len(self.row_index))

    def __getitem__(self, i: int) -> dict:
        feats = {}
        for m, arr in self.arrays.items():
            x = np.array(arr[i], dtype=np.float32, copy=True)
            if self.standardized:
                x = (x - self._mean[m]) / self._std[m]
            feats[m] = torch.from_numpy(x)
        g = int(self.row_index[i])
        y = torch.from_numpy(np.array(self.labels[g], dtype=np.float32, copy=True))
        return {"features": feats, "labels": y, "row_index": g, "local_index": int(i)}
