"""Line C · 多模态 Embedding Dataset（C2 起使用，C1 负责生成缓存）。

只读 mmap；不复制大数组到内存；支持按 row_index 取样本。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

SPLITS = ("train", "val")


class MultimodalEmbeddingDataset(Dataset):
    """读取 1–3 个模态的冻结 Embedding（已按 Train-only z-score 标准化）。

    参数
    ----
    embedding_paths : {modality_key: path_to_npy}
    labels_path : 标签矩阵 .npy（按 row_index 直接索引）
    row_index : 该 split 的 row_index 数组
    standardized : True 时读取 `standardization.npz` 并做 z-score（仅 Train 统计量）
    standardization_paths : {modality_key: standardization.npz}
    """

    def __init__(self, embedding_paths: dict[str, Path], labels_path: Path,
                 row_index: np.ndarray, standardized: bool = True,
                 standardization_paths: dict[str, Path] | None = None):
        if not embedding_paths:
            raise ValueError("at least one modality is required")
        self.modalities = list(embedding_paths)
        self.arrays = {m: np.load(embedding_paths[m], mmap_mode="r")
                       for m in self.modalities}
        self.labels = np.load(labels_path, mmap_mode="r")
        self.row_index = np.asarray(row_index, dtype=np.int64)
        self.standardized = standardized
        self.stats = {}
        if standardized:
            if not standardization_paths:
                raise ValueError("standardization_paths required when standardized=True")
            for m in self.modalities:
                z = np.load(standardization_paths[m])
                self.stats[m] = (z["mean"].astype(np.float32),
                                 z["std"].astype(np.float32))
        n = len(self.row_index)
        for m, a in self.arrays.items():
            if a.shape[0] != n:
                raise ValueError(f"{m}: cache rows {a.shape[0]} != split rows {n}")
            if a.shape[1] != 256:
                raise ValueError(f"{m}: embedding dim {a.shape[1]} != 256")

    def __len__(self) -> int:
        return len(self.row_index)

    def __getitem__(self, i: int) -> dict:
        feats = {}
        for m in self.modalities:
            x = np.asarray(self.arrays[m][i], dtype=np.float32).copy()
            if self.standardized:
                mean, std = self.stats[m]
                x = (x - mean) / std
            feats[m] = torch.from_numpy(x)
        y = torch.from_numpy(np.asarray(self.labels[self.row_index[i]],
                                        dtype=np.float32))
        return {"embeddings": feats, "labels": y,
                "row_index": int(self.row_index[i])}


def load_manifest(cache_root: Path, task: str, modality: str, run: str) -> dict:
    p = cache_root / task / modality / run / "manifest.json"
    with open(p, encoding="utf-8") as f:
        return json.load(f)
