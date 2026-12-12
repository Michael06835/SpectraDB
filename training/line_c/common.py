"""Line C · 公共配置与只读工具（C1）。

约束：
  * 只读取原始光谱、冻结 split 与冻结 checkpoint；
  * 绝不索引 split 的 ``test`` 键（显式拒绝）；
  * 任何输出路径在写入前断言不存在。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PREP = REPO / "processed" / "qm9s" / "prepared"
SPLIT_PATH = PREP / "multimodal_complete_scaffold_split.npz"
PREP_DIR = REPO / "processed" / "qm9s" / "prepared"
LABELS = {
    "Shared14": {"path": PREP / "functional_group_labels.npy",
                 "names": PREP / "functional_group_label_names.json", "n": 14},
    "UVSPEC15": {"path": PREP / "uvspec15_labels.npy",
                 "names": PREP / "uvspec15_label_names.json", "n": 15},
}
SPECTRA = {"ir": PREP / "ir_float32.npy",
           "raman": PREP / "raman_float32.npy",
           "uvvis": PREP / "uvvis_float32.npy"}
INPUT_LEN = {"ir": 3501, "raman": 3501, "uvvis": 701}
REGISTRY_CSV = REPO / "runs" / "LINE-C-C0-AUDIT-R1" / "checkpoint_registry_r1.csv"
FREEZE_JSON = REPO / "runs" / "LINE-C-C0-PROTOCOL-FINAL" / "FREEZE.json"
EMBEDDING_DIM = 256


class LineCError(RuntimeError):
    pass


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def ensure_absent(path: Path) -> None:
    if path.exists():
        raise LineCError(f"output already exists, refusing to overwrite: {path}")


def write_json_new(path: Path, payload: dict) -> None:
    ensure_absent(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_split(split: str) -> np.ndarray:
    """只允许 train / val；test 明确拒绝。"""
    if split not in ("train", "val"):
        raise LineCError(f"split '{split}' is not allowed in C1 (test is forbidden)")
    with np.load(SPLIT_PATH) as z:
        return np.asarray(z[split])


def load_model_registry() -> list[dict]:
    import csv
    if not REGISTRY_CSV.exists():
        raise LineCError(f"checkpoint registry not found: {REGISTRY_CSV}")
    out = []
    with open(REGISTRY_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            out.append({
                "experiment_id": r["experiment_id"],
                "task": r["task"],
                "modality": r["modality"],
                "modality_key": r["modality"].lower(),
                "seed": int(r["seed"]),
                "n_labels": int(r["n_labels"]),
                "checkpoint_path": r["checkpoint_path"],
                "checkpoint_sha256": r["checkpoint_sha256"],
            })
    if len(out) != 18:
        raise LineCError(f"expected 18 checkpoints, got {len(out)}")
    return out


def models_fingerprint(models: list[dict]) -> str:
    payload = json.dumps([[m["experiment_id"], m["checkpoint_sha256"]] for m in models],
                         sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def verify_checkpoint(entry: dict) -> str:
    p = REPO / entry["checkpoint_path"]
    if not p.exists():
        raise LineCError(f"checkpoint missing: {p}")
    got = sha256_file(p)
    if got != entry["checkpoint_sha256"]:
        raise LineCError(f"checkpoint hash mismatch for {entry['experiment_id']}: "
                         f"{got} != {entry['checkpoint_sha256']}")
    return got


def load_frozen_model(entry: dict):
    """strict 加载 + eval + 冻结参数。返回 (model, checkpoint_obj)。"""
    import torch
    if REPO not in sys.path:
        sys.path.insert(0, str(REPO))
    from training.models.spectrum_cnn1d import SpectrumStructureModel

    obj = torch.load(REPO / entry["checkpoint_path"], map_location="cpu",
                     weights_only=False)
    model = SpectrumStructureModel(num_labels=entry["n_labels"],
                                   embedding_dim=EMBEDDING_DIM)
    model.load_state_dict(obj["model_state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, obj


def check_label_order(ckpt_names, task: str) -> bool:
    expected = json.loads(LABELS[task]["names"].read_text(encoding="utf-8"))
    return list(ckpt_names) == expected


def check_finite(a: np.ndarray) -> bool:
    return bool(np.isfinite(a).all())


def check_row_index_equal(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and np.array_equal(a, b)


def check_unique(a: np.ndarray) -> bool:
    return len(np.unique(a)) == a.size


def replay_max_abs_error(z_val: np.ndarray, head_w: np.ndarray, head_b: np.ndarray,
                         probs: np.ndarray, device: str = "cpu",
                         batch_size: int = 512) -> float:
    """sigmoid(z @ Wᵀ + b) 与冻结概率的最大绝对误差（FP32, torch, 按 512 分批）。

    C1-R1 补强：任何形状/取值/有限性异常一律抛错，绝不返回默认 0.0。
    分批是必须的：整矩阵 GEMM 会改变 cuBLAS 累加顺序（实测 1.73e-6），
    按冻结导出的 batch 512 可复现到 0.0；容差本身不变（1e-6）。
    """
    import torch
    z = np.asarray(z_val, dtype=np.float32)
    w = np.asarray(head_w, dtype=np.float32)
    b = np.asarray(head_b, dtype=np.float32)
    ref = np.asarray(probs, dtype=np.float32)
    if z.ndim != 2:
        raise LineCError(f"embedding must be 2-D, got shape {z.shape}")
    if w.ndim != 2 or w.shape[1] != z.shape[1]:
        raise LineCError(f"head weight shape {w.shape} incompatible with embedding {z.shape}")
    if b.ndim != 1 or b.shape[0] != w.shape[0]:
        raise LineCError(f"head bias shape {b.shape} != n_labels {w.shape[0]}")
    if ref.shape != (z.shape[0], w.shape[0]):
        raise LineCError(f"reference probs shape {ref.shape} != {(z.shape[0], w.shape[0])}")
    for name, arr in (("embedding", z), ("head_weight", w), ("head_bias", b),
                      ("reference_probs", ref)):
        if not np.isfinite(arr).all():
            raise LineCError(f"{name} contains non-finite values")
    if ref.min() < -1e-6 or ref.max() > 1.0 + 1e-6:
        raise LineCError(f"reference probs out of [0,1]: min={ref.min()} max={ref.max()}")
    if batch_size <= 0:
        raise LineCError("batch_size must be positive")
    dev = torch.device(device)
    zt = torch.from_numpy(z.copy())
    wt = torch.from_numpy(w.copy()).to(dev)
    bt = torch.from_numpy(b.copy()).to(dev)
    worst = 0.0
    with torch.inference_mode():
        for st in range(0, zt.shape[0], batch_size):
            out = torch.sigmoid(torch.nn.functional.linear(
                zt[st:st + batch_size].to(dev), wt, bt)).cpu().numpy()
            if not np.isfinite(out).all():
                raise LineCError("replayed probabilities contain non-finite values")
            worst = max(worst, float(np.max(np.abs(out - ref[st:st + batch_size]))))
    if not np.isfinite(worst):
        raise LineCError("replay error is non-finite")
    return float(worst)


def replay_pass(max_abs_err: float, tol: float = 1e-6) -> bool:
    return bool(max_abs_err <= tol)


def cache_paths(cache_dir: Path, entry: dict) -> dict:
    base = cache_dir / entry["task"] / entry["modality"] / entry["experiment_id"]
    return {
        "base": base,
        "train": base / "train.npy",
        "val": base / "val.npy",
        "row_index_train": base / "row_index_train.npy",
        "row_index_val": base / "row_index_val.npy",
        "standardization": base / "standardization.npz",
        "manifest": base / "manifest.json",
    }


def atomic_save_npy(path: Path, array: np.ndarray) -> None:
    ensure_absent(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if tmp.exists():
        raise LineCError(f"temporary file exists: {tmp}")
    np.save(tmp, array)
    os.replace(tmp, path)
