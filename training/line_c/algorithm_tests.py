"""C2-R1 算法测试：tied-score AP 与阈值搜索。

对照对象：sklearn `average_precision_score`（显式重复样本 与 sample_weight 两种口径）
与 sklearn `precision_recall_curve`。

覆盖：全同概率、0/1 饱和、tie 内混合正负、tie 内顺序交换、零权重/重复权重、
无正例/无负例、稀有标签、真实 C2 概率 + 真实 scaffold draw。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c.bootstrap_ap import grouped_ap, group_ends  # noqa: E402
from training.line_c.metrics import best_f1_thresholds  # noqa: E402

TOL = 1e-10
R = C.REPO
RES = []


def check(name, expected_ok, detail):
    RES.append({"test": name, "pass": bool(expected_ok), "detail": detail})


def cmp_weighted(y, s, w, name):
    """weighted AP vs sklearn(sample_weight)。"""
    ref = average_precision_score(y, s, sample_weight=w)
    got = grouped_ap(y, s, w)
    diff = abs(got - ref) if got is not None else float("inf")
    check(name + "_sample_weight", diff <= TOL,
          {"ref": float(ref), "got": None if got is None else float(got), "abs_diff": diff})


def cmp_duplicated(y, s, idx, name):
    """显式重复样本口径。"""
    ref = average_precision_score(y[idx], s[idx])
    w = np.bincount(idx, minlength=len(y)).astype(np.float64)
    got = grouped_ap(y, s, w)
    diff = abs(got - ref)
    check(name + "_duplicated", diff <= TOL,
          {"ref": float(ref), "got": float(got), "abs_diff": diff})


def random_scores(rng, n=500, kind="continuous"):
    if kind == "continuous":
        return rng.random(n)
    if kind == "binary":
        return (rng.random(n) < 0.5).astype(np.float64)
    if kind == "saturated":
        s = np.where(rng.random(n) < 0.5, 1.0, 0.0)
        jitter = rng.random(n) < 0.2
        s[jitter] = rng.random(jitter.sum())
        return s
    raise ValueError(kind)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        R / "runs" / "LINE-C-C2-VERIFY-R1" / "bootstrap_algorithm_tests.json"
    C.ensure_absent(out)
    rng = np.random.default_rng(20261208)

    # 1) 全部概率相同
    n = 400
    y = (rng.random(n) < 0.3).astype(float)
    s = np.full(n, 0.5)
    w = np.ones(n)
    cmp_weighted(y, s, w, "all_tied")
    idx = rng.integers(0, n, size=n)
    cmp_duplicated(y, s, idx, "all_tied")

    # 2) 0/1 饱和预测
    y2 = (rng.random(n) < 0.25).astype(float)
    s2 = random_scores(rng, n, "saturated")
    cmp_weighted(y2, s2, np.ones(n), "saturated")
    cmp_duplicated(y2, s2, rng.integers(0, n, size=n), "saturated")

    # 3) tie 内混合正负
    y3 = np.zeros(n); s3 = np.full(n, 0.7); s3[: n // 2] = 0.9
    y3[: n // 2] = (rng.random(n // 2) < 0.5)
    y3[n // 2:] = (rng.random(n - n // 2) < 0.2)
    cmp_weighted(y3, s3, np.ones(n), "tie_mixed_signs")

    # 4) tie 内样本顺序交换（AP 必须不变）
    order = np.arange(n); rng.shuffle(order)
    y4, s4 = y3[order], s3[order]
    a = grouped_ap(y3, s3, np.ones(n)); b = grouped_ap(y4, s4, np.ones(n))
    check("tie_order_invariance", abs(a - b) <= TOL, {"a": a, "b": b})

    # 5) 零权重与重复权重
    w5 = rng.integers(0, 4, size=n).astype(float)
    w5[rng.random(n) < 0.3] = 0
    if w5.sum() > 0:
        cmp_weighted(y2, s2, w5, "zero_and_repeated_weights")

    # 6) 无正例 / 无负例
    none_pos = grouped_ap(np.zeros(n), rng.random(n))
    all_pos = grouped_ap(np.ones(n), rng.random(n))
    check("no_positive_undefined", none_pos is None, {"value": none_pos})
    check("all_positive_undefined", all_pos is None, {"value": all_pos})

    # 7) 稀有标签
    yr = np.zeros(2000); yr[:7] = 1
    sr = rng.random(2000)
    cmp_weighted(yr, sr, np.ones(2000), "rare_label")

    # 8) 真实 C2 概率 + 真实 scaffold draw
    c2 = R / "runs" / "LINE-C-C2"
    probs = np.load(c2 / "runs" / "LC-C2-CONCAT_MLP-IR_Raman_UVVIS-Shared14-S42" /
                    "validation_probabilities.npy")
    val_ri = C.load_split("val")
    import pandas as pd
    df = pd.read_csv(C.PREP / "qm9s_manifest_with_modality_validity.csv",
                     usecols=["row_index", "murcko_scaffold"])
    smap = dict(zip(df["row_index"].astype(int), df["murcko_scaffold"]))
    groups = {}
    for pos, ri in enumerate(val_ri):
        groups.setdefault(smap[int(ri)], []).append(pos)
    gs = [np.asarray(v) for v in groups.values()]
    drng = np.random.default_rng(20261207)
    labels14 = np.asarray(np.load(C.LABELS["Shared14"]["path"])[val_ri], dtype=float)
    real = []
    for _ in range(5):
        pick = drng.integers(0, len(gs), size=len(gs))
        rows = np.concatenate([gs[i] for i in pick])
        w = np.bincount(rows, minlength=len(val_ri)).astype(float)
        ref = average_precision_score(labels14[:, 0], probs[:, 0], sample_weight=w)
        got = grouped_ap(labels14[:, 0], probs[:, 0], w)
        real.append(abs(got - ref))
    check("real_c2_probs_scaffold_draws", max(real) <= TOL,
          {"max_abs_diff": float(max(real)), "n_draws": len(real)})

    # ---- 阈值搜索测试 ----
    def thr_case(name, y_, p_):
        thr = best_f1_thresholds(y_.reshape(-1, 1), p_.reshape(-1, 1))[0]
        t = thr["threshold"]
        pred = (p_ >= t).astype(int)
        tp = int(((y_ == 1) & (pred == 1)).sum())
        fp = int(((y_ == 0) & (pred == 1)).sum())
        fn = int(((y_ == 1) & (pred == 0)).sum())
        f1 = 0.0 if (2 * tp + fp + fn) == 0 else 2 * tp / (2 * tp + fp + fn)
        # sklearn 穷举唯一阈值
        _, _, thr_pr = precision_recall_curve(y_.astype(int), p_)
        best_sk = 0.0
        thr_sorted = np.unique(p_)
        for tt in thr_sorted:
            pr = (p_ >= tt).astype(int)
            tp2 = int(((y_ == 1) & (pr == 1)).sum())
            fp2 = int(((y_ == 0) & (pr == 1)).sum())
            fn2 = int(((y_ == 1) & (pr == 0)).sum())
            d = 2 * tp2 + fp2 + fn2
            best_sk = max(best_sk, 0.0 if d == 0 else 2 * tp2 / d)
        ok = (abs(f1 - thr["best_f1"]) <= TOL and abs(f1 - best_sk) <= TOL
              and thr.get("verified", True))
        check("threshold_" + name, ok,
              {"threshold": float(t), "actual_f1": float(f1),
               "reported_best_f1": float(thr["best_f1"]),
               "sklearn_best": float(best_sk)})

    thr_case("all_tied", (rng.random(300) < 0.4).astype(int), np.full(300, 0.42))
    thr_case("saturated", (rng.random(400) < 0.3).astype(int),
             random_scores(rng, 400, "saturated"))
    thr_case("tie_mixed", y3.astype(int), s3)
    thr_case("rare", yr.astype(int), sr)
    thr_case("real_c2", labels14[:, 0].astype(int), probs[:, 0])

    report = {
        "schema": "line-c/c2-r1/bootstrap-algorithm-tests/v1",
        "tolerance": TOL,
        "n_tests": len(RES),
        "n_pass": sum(1 for r in RES if r["pass"]),
        "results": RES,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n_tests": report["n_tests"], "n_pass": report["n_pass"],
                      "failed": [r["test"] for r in RES if not r["pass"]]},
                     ensure_ascii=False, indent=2))
    return 0 if report["n_pass"] == report["n_tests"] else 2


if __name__ == "__main__":
    sys.exit(main())
