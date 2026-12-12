"""Line C · 统一 Validation 统计模块（C3 起唯一允许的 AP/Bootstrap 实现）。

设计约束（见 C3 任务书 §2.3）：
  * 唯一 score group 的 tied-score 安全 AP（`bootstrap_ap.grouped_ap`）；
  * 加权 scaffold bootstrap，固定标签全集，整次 undefined；
  * 共用同一 draw matrix（禁止各阶段自行抽样）；
  * 点估计 = 原始 Validation 上逐 seed 配对差的算术平均；
  * 保存逐次效应量与 draw hash；
  * 阈值资产保存与回验，防覆盖。

C3/C4 评价脚本**不得**再实现另一套 AP。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from training.line_c.bootstrap_ap import group_ends, grouped_ap


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@dataclass
class DrawMatrix:
    indices: np.ndarray          # [B, n_scaffolds] 每个 scaffold 被选中的次数（索引）
    groups: list[np.ndarray]     # scaffold -> Validation 行位置
    scaffold_ids: list[str]
    sha256: str

    @property
    def B(self) -> int:
        return int(self.indices.shape[0])

    @property
    def n_scaffolds(self) -> int:
        return len(self.groups)

    def weights(self, b: int, n_rows: int) -> np.ndarray:
        rows = np.concatenate([self.groups[k] for k in self.indices[b]])
        return np.bincount(rows, minlength=n_rows).astype(np.float64)


def load_draw_matrix(path: Path, expected_sha256: str,
                     expected_scaffolds: int = 2852) -> DrawMatrix:
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"draw matrix sha256 mismatch: {actual}")
    idx = np.load(path)
    if idx.ndim != 2 or idx.shape[1] != expected_scaffolds:
        raise ValueError(f"draw matrix shape {idx.shape}")
    return DrawMatrix(indices=idx, groups=[], scaffold_ids=[],
                      sha256=actual)


def build_draw_matrix(path: Path, val_ri: np.ndarray, scaffold_map: dict,
                      expected_sha256: str, expected_scaffolds: int = 2852) -> DrawMatrix:
    """校验 scaffold 映射完整性（缺一即拒绝，不能塞进 __MISSING__）。"""
    missing = [int(r) for r in val_ri if int(r) not in scaffold_map]
    if missing:
        raise ValueError(f"{len(missing)} validation rows lack scaffold id")
    buckets: dict[str, list[int]] = {}
    for pos, ri in enumerate(val_ri):
        sid = scaffold_map[int(ri)]
        if not isinstance(sid, str) or sid == "":
            raise ValueError(f"empty scaffold id at row {int(ri)}")
        buckets.setdefault(sid, []).append(pos)
    ids = sorted(buckets)
    if len(ids) != expected_scaffolds:
        raise ValueError(f"n_scaffolds {len(ids)} != {expected_scaffolds}")
    dm = load_draw_matrix(path, expected_sha256, expected_scaffolds)
    if dm.indices.min() < 0 or dm.indices.max() >= len(ids):
        raise ValueError("draw index out of scaffold range")
    dm.groups = [np.asarray(buckets[k], dtype=np.int64) for k in ids]
    dm.scaffold_ids = ids
    return dm


def scaffold_order_sha256(ids: list[str]) -> str:
    h = hashlib.sha256()
    for s in ids:
        h.update(s.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def prepare_labels(y: np.ndarray, p: np.ndarray) -> list[dict]:
    """逐标签预排序（一次），供后续 2000 次 draw 复用。"""
    prep = []
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y)
    for j in range(y.shape[1]):
        order = np.argsort(-p[:, j], kind="stable")
        s_sorted = p[order, j]
        prep.append({"order": order.astype(np.int32),
                     "y": y[order, j].astype(np.float64),
                     "s": s_sorted.astype(np.float64),
                     "ends": group_ends(s_sorted)})
    return prep


def macro_ap_prepared(prep: list[dict], w: np.ndarray):
    vals = []
    for item in prep:
        ws = w[item["order"]]
        n_eff = ws.sum()
        if n_eff <= 0:
            return None
        tp = np.cumsum(item["y"] * ws)[item["ends"]]
        wn = np.cumsum(ws)[item["ends"]]
        total = tp[-1]
        if total <= 0 or total >= n_eff - 1e-12:
            return None
        recall = tp / total
        precision = tp / np.maximum(wn, 1e-300)
        vals.append(float(np.sum(np.diff(np.concatenate(([0.0], recall))) * precision)))
    return float(np.mean(vals))


def label_ap_prepared(prep: list[dict], j: int, w: np.ndarray):
    item = prep[j]
    ws = w[item["order"]]
    n_eff = ws.sum()
    if n_eff <= 0:
        return None
    tp = np.cumsum(item["y"] * ws)[item["ends"]]
    wn = np.cumsum(ws)[item["ends"]]
    total = tp[-1]
    if total <= 0 or total >= n_eff - 1e-12:
        return None
    recall = tp / total
    precision = tp / np.maximum(wn, 1e-300)
    return float(np.sum(np.diff(np.concatenate(([0.0], recall))) * precision))


def paired_bootstrap(prep_a: list[list[dict]], prep_b: list[list[dict]],
                     dm: DrawMatrix, n_rows: int):
    """返回 (effects[B], valid[B])；effects 为 NaN 表示该重复 undefined。"""
    eff = np.full(dm.B, np.nan, dtype=np.float64)
    valid = np.zeros(dm.B, dtype=np.int8)
    for b in range(dm.B):
        w = dm.weights(b, n_rows)
        da, db, ok = [], [], True
        for si in range(len(prep_a)):
            x = macro_ap_prepared(prep_a[si], w)
            y = macro_ap_prepared(prep_b[si], w)
            if x is None or y is None:
                ok = False
                break
            da.append(x); db.append(y)
        if ok:
            eff[b] = float(np.mean(da) - np.mean(db))
            valid[b] = 1
    return eff, valid


def paired_bootstrap_labels(prep_a, prep_b, j: int, dm: DrawMatrix, n_rows: int):
    eff = np.full(dm.B, np.nan)
    valid = np.zeros(dm.B, dtype=np.int8)
    for b in range(dm.B):
        w = dm.weights(b, n_rows)
        da, db, ok = [], [], True
        for si in range(len(prep_a)):
            x = label_ap_prepared(prep_a[si], j, w)
            y = label_ap_prepared(prep_b[si], j, w)
            if x is None or y is None:
                ok = False
                break
            da.append(x); db.append(y)
        if ok:
            eff[b] = float(np.mean(da) - np.mean(db))
            valid[b] = 1
    return eff, valid


def summarize_effect(eff: np.ndarray, valid: np.ndarray, point: float | None,
                     unstable_ratio: float = 0.90) -> dict:
    good = eff[valid == 1]
    n_valid = int(valid.sum())
    return {
        "point_estimate": point,
        "bootstrap_mean": float(np.mean(good)) if good.size else None,
        "ci_low": float(np.percentile(good, 2.5)) if good.size else None,
        "ci_high": float(np.percentile(good, 97.5)) if good.size else None,
        "n_valid": n_valid,
        "valid_ratio": round(n_valid / len(eff), 4),
        "unstable": (n_valid / len(eff)) < unstable_ratio,
    }


def support_weighted_macro_ap(per_label_ap: list[float | None],
                              supports: list[int]) -> float | None:
    """完整标签全集上的支持度加权 Macro-AP（不支持排除任何标签）。"""
    num, den = 0.0, 0
    for ap, n in zip(per_label_ap, supports):
        if ap is None:
            return None
        num += float(ap) * int(n)
        den += int(n)
    return None if den == 0 else num / den


def save_json_new(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def save_threshold_asset(path: Path, payload: dict) -> str:
    """保存阈值资产并返回文件哈希；已存在则拒绝（防覆盖）。"""
    save_json_new(path, payload)
    return sha256_file(path)
