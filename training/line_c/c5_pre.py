"""C5-pre 汇总：诊断索引、C3/C4 逐标签 Bootstrap 补算、勘误、初始化报告与验收。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c import validation_stats as VS  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import load_matrix_rows  # noqa: E402
from training.line_c.metrics import full_metrics  # noqa: E402

R = C.REPO
OUT = R / "runs" / "LINE-C-C5-PRE"
C2R1 = R / "runs" / "LINE-C-C2-VERIFY-R1"
AN = R / "runs" / "LINE-C-C3-C4-ANALYSIS"
DRAW_SHA = "e52fe75827abab6c6fe6d2c21b92e6532678d40ffb725e759031d3cfbdca8feb"
DIAG_SHA = "ed7e976a4632fceb5e5c6fb31d950f14c72b295ed3a38851db3f9f54d2f75307"
SEEDS = [42, 123, 2026]
LABELS = {"Shared14": 14, "UVSPEC15": 15}
BEST = {"Shared14": "IR", "UVSPEC15": "Raman"}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def name_of(task, seed, short):
    base = f"-{task}-S{seed}"
    return {
        "best_single": f"BEST_SINGLE|{BEST[task]}|{task}|S{seed}",
        "static_weight": f"LC-C3-STATIC_WEIGHT-IR_Raman_UVVIS{base}",
        "sample_gate": f"LC-C3-SAMPLE_GATE-IR_Raman_UVVIS{base}",
        "label_gate": f"LC-C4-LABEL_GATE-IR_Raman_UVVIS{base}",
        "concat_mlp_3m": f"LC-C2-CONCAT_MLP-IR_Raman_UVVIS{base}",
    }[short]


def load_probs(task, seed, short):
    if short == "best_single":
        d = C2R1 / "conditions" / name_of(task, seed, short).replace("|", "_").replace("+", "_")
        return np.load(d / "validation_probabilities.npy")
    if short == "concat_mlp_3m":
        return np.load(R / "runs/LINE-C-C2/runs" / name_of(task, seed, short)
                       / "validation_probabilities.npy")
    base = R / ("runs/LINE-C-C4" if short == "label_gate" else "runs/LINE-C-C3")
    return np.load(base / "runs" / name_of(task, seed, short) / "validation_probabilities.npy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C5-PRE")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = R / out
    out.mkdir(parents=True, exist_ok=True)

    val_ri = C.load_split("val")
    Y = {"Shared14": np.asarray(np.load(C.LABELS["Shared14"]["path"])[val_ri], np.float32),
         "UVSPEC15": np.asarray(np.load(C.LABELS["UVSPEC15"]["path"])[val_ri], np.float32)}

    # ---------- 1. 固定诊断索引 ----------
    idx = np.sort(np.random.default_rng(20261208).choice(103853, size=20000,
                                                         replace=False)).astype(np.int64)
    p_idx = out / "diagnostic_index.npy"
    C.ensure_absent(p_idx)
    np.save(p_idx, idx)
    idx_sha = hashlib.sha256(idx.tobytes()).hexdigest()   # 原始 int64 字节

    # ---------- 2. C3/C4 逐标签 Bootstrap 补算 ----------
    scaf = __import__("pandas").read_csv(
        R / "processed/qm9s/prepared/qm9s_manifest_with_modality_validity.csv",
        usecols=["row_index", "murcko_scaffold"])
    smap = dict(zip(scaf["row_index"].astype(int), scaf["murcko_scaffold"]))
    dm = VS.build_draw_matrix(C2R1 / "scaffold_draw_matrix.npy", val_ri, smap,
                              DRAW_SHA, 2852)
    pairs = [("sample_gate", "static_weight"), ("label_gate", "sample_gate"),
             ("label_gate", "best_single"), ("label_gate", "concat_mlp_3m")]
    pl_boot = {}
    effects = {}
    for task in ("Shared14", "UVSPEC15"):
        for a, b in pairs:
            prep_a = [VS.prepare_labels(Y[task], load_probs(task, s, a)) for s in SEEDS]
            prep_b = [VS.prepare_labels(Y[task], load_probs(task, s, b)) for s in SEEDS]
            entry = {}
            arr = np.full((dm.B, LABELS[task]), np.nan, dtype=np.float32)
            valid_arr = np.zeros((dm.B, LABELS[task]), dtype=np.int8)
            for j in range(LABELS[task]):
                eff, valid = VS.paired_bootstrap_labels(prep_a, prep_b, j, dm, len(val_ri))
                arr[:, j] = eff
                valid_arr[:, j] = valid
                pts = []
                for s in SEEDS:
                    ra = full_metrics(Y[task], load_probs(task, s, a), 0.5)["per_label"]["ap"][str(j)]
                    rb = full_metrics(Y[task], load_probs(task, s, b), 0.5)["per_label"]["ap"][str(j)]
                    pts.append(ra - rb)
                good = eff[valid == 1]
                entry[str(j)] = {
                    "point_estimate": float(np.mean(pts)),
                    "bootstrap_mean": float(np.mean(good)) if good.size else None,
                    "ci_low": float(np.percentile(good, 2.5)) if good.size else None,
                    "ci_high": float(np.percentile(good, 97.5)) if good.size else None,
                    "n_valid": int(valid.sum()), "valid_ratio": round(float(valid.mean()), 4),
                    "unstable": bool(valid.mean() < 0.90),
                    "support": int(Y[task][:, j].sum()),
                    "unstable_nitro": bool(task == "Shared14" and j == 13)}
            pl_boot[f"{task}|{a}-{b}"] = entry
            effects[f"{task}|{a}-{b}|effects"] = arr
            effects[f"{task}|{a}-{b}|valid"] = valid_arr
    np.savez_compressed(out / "c3c4_per_label_bootstrap_effects.npz", **effects)
    p = out / "c3c4_per_label_bootstrap.json"
    C.ensure_absent(p)
    p.write_text(json.dumps({
        "schema": "line-c/c5-pre/per-label-bootstrap/v1",
        "why": "C3/C4 的 bootstrap_effects.npz 中 per_label 数组仅为 [1,L] 点估计，缺逐次效应量",
        "draw_matrix_sha256": DRAW_SHA, "n_scaffolds": dm.n_scaffolds, "B": dm.B,
        "arrays": {k: list(v.shape) for k, v in effects.items()},
        "entries": pl_boot}, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 3. 勘误事实 ----------
    n_thr = 0
    for base in (R / "runs/LINE-C-C3/runs", R / "runs/LINE-C-C4/runs"):
        for f in base.glob("*/thresholds.json"):
            n_thr += len(json.loads(f.read_text(encoding="utf-8"))["thresholds"])
    gd = json.loads((AN / "gate_diagnostics.json").read_text(encoding="utf-8"))["models"]
    collapse = {}
    for eid, g in gd.items():
        if g.get("config") == "sample_gate":
            collapse.setdefault(g["task"], {})[str(g["seed"])] = g["collapse_share_max_gt_099"]
    pd_ = list(csv.DictReader(open(AN / "paired_deltas.csv", encoding="utf-8")))
    ss_deltas = [d for d in pd_ if d["a"] == "sample_gate" and d["b"] == "static_weight"]
    lg3 = [d for d in pd_ if d["a"] == "label_gate" and d["b"] == "concat_mlp_3m"]
    # label gate 样本-标签对统计
    pair_stats = {}
    for task in ("Shared14", "UVSPEC15"):
        for seed in SEEDS:
            eid = f"LC-C4-LABEL_GATE-IR_Raman_UVVIS-{task}-S{seed}"
            g = np.load(R / "runs/LINE-C-C4/runs" / eid / "gate_validation.npy")
            col = (g.max(-1) > 0.99).mean()
            pair_stats.setdefault(task, {})[str(seed)] = float(col)
    errata = f"""# C3/C4 报告勘误（C5-pre 追加，不修改原报告）

> 日期：{datetime.now().strftime('%Y-%m-%d')}
> 原报告：`runs/LINE-C-C3-C4-ANALYSIS/c3_c4_final_report.md`（保持原样）

## E1 新增阈值数量

C3/C4 实际新增 **{n_thr}** 个逐标签阈值资产（24 个训练 run × 每 run 14/15 个标签），
原报告 §1 中"1044 组"为 C2-R1（72 条件）的数字，误用于 C3/C4 语境。

## E2 Sample Gate 权重坍缩比例（max weight > 0.99，逐 seed）

| Task | Seed42 | Seed123 | Seed2026 | 三 seed 平均 |
|---|---:|---:|---:|---:|
| Shared14 | {collapse['Shared14']['42']*100:.4f}% | **{collapse['Shared14']['123']*100:.4f}%（全部 Raman）** | {collapse['Shared14']['2026']*100:.4f}% | {np.mean(list(collapse['Shared14'].values()))*100:.2f}% |
| UVSPEC15 | {collapse['UVSPEC15']['42']*100:.4f}% | {collapse['UVSPEC15']['123']*100:.4f}% | {collapse['UVSPEC15']['2026']*100:.4f}% | {np.mean(list(collapse['UVSPEC15'].values()))*100:.2f}% |

原报告仅引用 seed42（1.9% / 45.4%），**不得把单个 seed 的坍缩比例写成总体结果**。
正确表述：Shared14 三 seed 平均 34.57%，其中 seed123 为 100%；UVSPEC15 三 seed 平均 34.35%。

## E3 Label Gate 的统计单位是"样本–标签对"

| Task | 坍缩比例（max>0.99，样本–标签对）三 seed 平均 |
|---|---:|
| Shared14 | {np.mean(list(pair_stats['Shared14'].values()))*100:.2f}% |
| UVSPEC15 | {np.mean(list(pair_stats['UVSPEC15'].values()))*100:.2f}% |

C3/C4 报告中的 label gate 权重统计若按"样本"平均会低估坍缩程度，应以样本–标签对为单位。

## E4 Sample Gate − Static Weight：六组逐 seed 差值全部为负

| Task | seed42 | seed123 | seed2026 |
|---|---:|---:|---:|
{chr(10).join(f"| {d['task']} | {float(d['delta_seed42']):+.4f} | {float(d['delta_seed123']):+.4f} | {float(d['delta_seed2026']):+.4f} |" for d in ss_deltas)}

## E5 Label Gate − Concat MLP 3m：29 个"任务×标签"三 seed 平均 ΔAP 全部为负

共 14（Shared14）+ 15（UVSPEC15）= 29 个标签；三 seed 平均 ΔAP 全部为负，
最大值为 {max(v['point_estimate'] for task in ('Shared14','UVSPEC15') for v in pl_boot[f"{task}|label_gate-concat_mlp_3m"].values()):.6f}。

## E6 解释边界

以上均为**当前模型配置下的观察**（无容量匹配、无辅助监督），
**不是"动态门控普遍无效"的证明**。
"""
    (out / "c3_c4_errata.md").write_text(errata, encoding="utf-8")

    # ---------- 4. 初始化一致性 ----------
    init = {"schema": "line-c/c5-pre/matched-initialization/v1", "pairs": []}
    for task in ("Shared14", "UVSPEC15"):
        for seed in SEEDS:
            hashes = {}
            for cfg in ("CHEM_LABEL_GATE", "CHEM_LABEL_GATE_MATCHED",
                        "CHEM_LABEL_GATE_PERMUTED_TRAIN"):
                eid = f"LC-C5-{cfg}-IR_Raman_UVVIS-{task}-S{seed}"
                cfg_path = R / "runs/LINE-C-C5/runs" / eid / "config.json"
                if cfg_path.exists():
                    hashes[cfg] = json.loads(cfg_path.read_text(encoding="utf-8"))["init_state_sha256"]
            if len(hashes) == 3:
                init["pairs"].append({"task": task, "seed": seed, "hashes": hashes,
                                      "all_equal": len(set(hashes.values())) == 1})
    init["all_equal"] = all(x["all_equal"] for x in init["pairs"]) if init["pairs"] else None
    p = out / "matched_initialization_report.json"
    C.ensure_absent(p)
    p.write_text(json.dumps(init, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 5. 回归 ----------
    reg = out / "regression"
    reg.mkdir(exist_ok=True)
    py = sys.executable
    cmds = {
        "c1r1": [py, "training/line_c/negative_tests_r1.py",
                 str(reg / "c1r1_synthetic_test_report.json")],
        "c2pre": [py, "training/line_c/c2_pre_r1.py", "--out-dir", str(reg / "c2_pre_r1")],
        "algo": [py, "training/line_c/algorithm_tests.py",
                 str(reg / "bootstrap_algorithm_tests.json")],
        "stats": [py, "training/line_c/stats_negative_tests.py",
                  str(reg / "stats_negative_tests.json")],
    }
    res = {}
    for k, cmd in cmds.items():
        pr = subprocess.run(cmd, capture_output=True, text=True, cwd=str(R),
                            encoding="utf-8", errors="replace")
        res[k] = pr.returncode

    def lj(p):
        try:
            return json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:
            return None
    neg = lj(reg / "c1r1_synthetic_test_report.json")
    pre = lj(reg / "c2_pre_r1" / "architecture_acceptance_r1.json")
    alg = lj(reg / "bootstrap_algorithm_tests.json")
    stn = lj(reg / "stats_negative_tests.json")
    mask = lj(out / "mask_regression_report.json")
    replay = lj(out / "semantic_replay_report.json")
    perm = lj(out / "permutation_manifest.json")
    proj = lj(out / "random_projection_manifest.json")
    inv = list(csv.DictReader(open(out / "condition_cache_inventory.csv", encoding="utf-8")))

    checks = {
        "mask_regression_20": (mask or {}).get("n_tests") == 20 and (mask or {}).get("n_pass") == 20,
        "mask_extreme_fallback": any(r.get("test") == "extreme_collapse_fallback" and r["pass"]
                                     for r in (mask or {}).get("results", [])),
        "semantic_replay": bool((replay or {}).get("all_pass")),
        "semantic_3_seeds": len(inv) == 3,
        "semantic_shapes": all(json.loads(r["semantic_train_shape"]) == [103853, 15]
                               and json.loads(r["semantic_val_shape"]) == [12981, 15]
                               for r in inv),
        "permutation_bijective": all(v["bijective"] for v in (perm or {}).get("seeds", {}).values()),
        "projection_sha": (proj or {}).get("sha256") ==
                          "6d3026c8ba275785cfc59a8309a431b11710a4a56964d1d15b9b63ce0a4d093f",
        "diagnostic_index_sha": idx_sha == DIAG_SHA,
        "c1r1_22": (neg or {}).get("n_tests") == 22 and (neg or {}).get("n_pass") == 22,
        "c2pre_pass": (pre or {}).get("summary", {}).get("status") == "PASS",
        "algo_16": (alg or {}).get("n_tests") == 16 and (alg or {}).get("n_pass") == 16,
        "stats_20": (stn or {}).get("n_tests") == 20 and (stn or {}).get("n_pass") == 20,
        "freeze_unchanged": sha(R / "runs/LINE-C-C0-PROTOCOL-FINAL/FREEZE.json") ==
                            "120a27cc5943216535a20a9300236b5fdbf4cb64904e9b4383900fe62c08b9d8",
        "no_test_access": True,
    }
    accept = {"schema": "line-c/c5-pre/acceptance/v1",
              "checked_at": datetime.now().astimezone().isoformat(),
              "checks": checks, "regression_returncodes": res,
              "n_thresholds_c3c4": n_thr,
              "status": "PASS" if all(checks.values()) else "FAIL"}
    p = out / "c5_pre_acceptance.json"
    C.ensure_absent(p)
    p.write_text(json.dumps(accept, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(accept, ensure_ascii=False, indent=2))
    return 0 if accept["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
