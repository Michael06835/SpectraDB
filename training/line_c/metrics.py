"""Line C · 指标计算（与 Line B 口径一致：Macro-AP 为主）。

避免任何 numpy BLAS matmul（本机 BLAS 崩溃）；sklearn 的 AP/AUROC/F1 不依赖 BLAS。
undefined 规则：某标签在评估子集内全正或全负时，该标签指标为 undefined，
从 Macro 的分子与分母同时剔除，并记录 n_defined / n_total。
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

EPS = 1e-6


def per_label_ap(y: np.ndarray, p: np.ndarray) -> tuple[dict, dict]:
    ap, defined = {}, {}
    for j in range(y.shape[1]):
        yj = y[:, j]
        if yj.min() == yj.max():
            ap[j] = None
            defined[j] = False
        else:
            ap[j] = float(average_precision_score(yj, p[:, j]))
            defined[j] = True
    return ap, defined


def per_label_auroc(y: np.ndarray, p: np.ndarray) -> dict:
    out = {}
    for j in range(y.shape[1]):
        yj = y[:, j]
        out[j] = None if yj.min() == yj.max() else float(roc_auc_score(yj, p[:, j]))
    return out


def macro_ap(y: np.ndarray, p: np.ndarray) -> tuple[float | None, int, int]:
    ap, defined = per_label_ap(y, p)
    vals = [v for v in ap.values() if v is not None]
    if not vals:
        return None, 0, y.shape[1]
    return float(np.mean(vals)), len(vals), y.shape[1]


def macro_auroc(y: np.ndarray, p: np.ndarray) -> tuple[float | None, int, int]:
    a = per_label_auroc(y, p)
    vals = [v for v in a.values() if v is not None]
    if not vals:
        return None, 0, y.shape[1]
    return float(np.mean(vals)), len(vals), y.shape[1]


def f1_scores(y: np.ndarray, pred: np.ndarray) -> dict:
    micro = float(f1_score(y, pred, average="micro", zero_division=0))
    macro = float(f1_score(y, pred, average="macro", zero_division=0))
    prec = float(precision_score(y, pred, average="micro", zero_division=0))
    rec = float(recall_score(y, pred, average="micro", zero_division=0))
    return {"micro_f1": micro, "macro_f1": macro,
            "micro_precision": prec, "micro_recall": rec}


def per_label_f1(y: np.ndarray, pred: np.ndarray) -> dict:
    out = {}
    for j in range(y.shape[1]):
        yj, pj = y[:, j], pred[:, j]
        tp = int(((yj == 1) & (pj == 1)).sum())
        fp = int(((yj == 0) & (pj == 1)).sum())
        fn = int(((yj == 1) & (pj == 0)).sum())
        denom = 2 * tp + fp + fn
        out[j] = None if denom == 0 else float(2 * tp / denom)
    return out


def full_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    y = np.asarray(y, dtype=np.float32)
    p = np.asarray(p, dtype=np.float32)
    pred = (p >= thr).astype(np.int8)
    m_ap, n_ap, tot = macro_ap(y, p)
    m_auc, n_auc, _ = macro_auroc(y, p)
    f1 = f1_scores(y, pred)
    ap_l, _ = per_label_ap(y, p)
    auroc_l = per_label_auroc(y, p)
    f1_l = per_label_f1(y, pred)
    positive = [int(x) for x in y.sum(0)]
    prevalence = [float(x) / y.shape[0] for x in positive]
    return {
        "macro_ap": m_ap, "n_defined_ap": n_ap, "n_labels": tot,
        "macro_auroc": m_auc, "n_defined_auroc": n_auc,
        "micro_f1": f1["micro_f1"], "macro_f1": f1["macro_f1"],
        "micro_precision": f1["micro_precision"], "micro_recall": f1["micro_recall"],
        "threshold": thr,
        "per_label": {
            "ap": {str(k): v for k, v in ap_l.items()},
            "auroc": {str(k): v for k, v in auroc_l.items()},
            "f1": {str(k): v for k, v in f1_l.items()},
            "support": positive, "prevalence": prevalence,
            "ap_minus_prevalence": [None if ap_l[j] is None else ap_l[j] - prevalence[j]
                                    for j in range(tot)],
        },
    }


def best_f1_thresholds(y: np.ndarray, p: np.ndarray) -> dict:
    """逐标签在给定数据上最大化 F1 的阈值（tied-score 安全）。

    C2-R1 修正：只在**唯一预测分数组的末尾**计算 F1，避免在 tie 内部逐样本更新
    造成"不可实现的 best_f1"；并列时取**较小阈值**；返回后立即用
    `p >= threshold` 重新计算实际 F1，并与登记的 best_f1 核验（`verified`）。
    """
    from training.line_c.bootstrap_ap import group_ends

    out = {}
    for j in range(y.shape[1]):
        yj = y[:, j].astype(np.int64)
        pj = p[:, j].astype(np.float64)
        total_pos = int(yj.sum())
        if total_pos == 0 or total_pos == yj.size:
            out[j] = {"threshold": None, "best_f1": None, "verified_f1": None,
                      "verified": False, "status": "undefined"}
            continue
        order = np.argsort(-pj, kind="stable")
        s_s, y_s = pj[order], yj[order]
        ends = group_ends(s_s)
        tp = np.cumsum(y_s)
        fp = np.cumsum(1 - y_s)
        tp_g, fp_g, s_g = tp[ends], fp[ends], s_s[ends]
        fn_g = total_pos - tp_g
        denom = 2 * tp_g + fp_g + fn_g
        f1 = np.where(denom > 0, 2.0 * tp_g / np.maximum(denom, 1), 0.0)
        best = float(f1.max())
        picks = np.where(f1 >= best - 1e-12)[0]
        k = int(picks[-1])            # 排序后靠后 = 更小阈值
        thr = float(s_g[k])
        pred = (pj >= thr).astype(np.int64)
        tp2 = int(((yj == 1) & (pred == 1)).sum())
        fp2 = int(((yj == 0) & (pred == 1)).sum())
        fn2 = int(((yj == 1) & (pred == 0)).sum())
        d2 = 2 * tp2 + fp2 + fn2
        actual = 0.0 if d2 == 0 else 2.0 * tp2 / d2
        out[j] = {"threshold": thr, "best_f1": best, "verified_f1": float(actual),
                  "verified": bool(abs(actual - best) <= 1e-12), "status": "defined"}
    return out


def apply_thresholds(p: np.ndarray, thr: dict) -> np.ndarray:
    out = np.zeros_like(p, dtype=np.int8)
    for j in range(p.shape[1]):
        t = thr.get(j, {}).get("threshold")
        out[:, j] = (p[:, j] >= (0.5 if t is None else t)).astype(np.int8)
    return out
