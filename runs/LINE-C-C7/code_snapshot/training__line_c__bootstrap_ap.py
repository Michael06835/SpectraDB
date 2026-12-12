"""Line C · 分组（tied-score 安全）的加权 AP。

背景：此前实现按**样本**更新 Precision–Recall，在存在大量相同预测分数（tie）时
与 sklearn 的 AP 定义不一致（sklearn 在**每个唯一阈值**处计算 P/R）。
本模块按完全相同的预测分数分组，只在组末尾更新 P/R，从而对重采样多重集
（含重复权重）与 sklearn `average_precision_score` 精确等价。

约定：
  * weights >= 0，表示该样本在多重集中的出现次数（0 表示未抽中）；
  * undefined 规则：加权后正例数为 0、或全部样本均为正例 → 返回 None。
"""
from __future__ import annotations

import numpy as np


def group_ends(scores_sorted: np.ndarray) -> np.ndarray:
    """返回布尔掩码：True 表示该位置是某个唯一分数的最后一个元素。"""
    s = np.asarray(scores_sorted)
    if s.ndim != 1:
        raise ValueError("scores must be 1-D")
    if s.size == 0:
        return np.zeros(0, dtype=bool)
    change = np.empty(s.size, dtype=bool)
    change[:-1] = s[1:] != s[:-1]
    change[-1] = True
    return change


def grouped_ap(y: np.ndarray, scores: np.ndarray, weights: np.ndarray | None = None):
    """加权多重集上的 AP（tied-score 安全）。返回 float 或 None（undefined）。"""
    y = np.asarray(y, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    w = np.ones_like(s) if weights is None else np.asarray(weights, dtype=np.float64)
    if not (y.shape == s.shape == w.shape):
        raise ValueError("y/scores/weights shape mismatch")
    if (w < 0).any():
        raise ValueError("negative weights")
    if not np.isfinite(s).all():
        raise ValueError("non-finite scores")
    n_eff = float(w.sum())
    if n_eff <= 0:
        return None
    order = np.argsort(-s, kind="stable")
    s_s, y_s, w_s = s[order], y[order], w[order]
    ends = group_ends(s_s)
    tp = np.cumsum(y_s * w_s)
    wn = np.cumsum(w_s)
    tp_g, wn_g = tp[ends], wn[ends]
    total = float(tp_g[-1])
    if total <= 0 or total >= n_eff - 1e-12:
        return None
    recall = tp_g / total
    precision = tp_g / np.maximum(wn_g, 1e-300)
    drec = np.diff(np.concatenate(([0.0], recall)))
    return float(np.sum(drec * precision))


def grouped_macro_ap(y: np.ndarray, p: np.ndarray,
                     weights: np.ndarray | None = None):
    """逐标签 grouped AP 的等权平均；任一标签 undefined 则整次返回 None。"""
    y = np.asarray(y)
    p = np.asarray(p)
    vals = []
    for j in range(y.shape[1]):
        v = grouped_ap(y[:, j], p[:, j], weights)
        if v is None:
            return None
        vals.append(v)
    return float(np.mean(vals))
