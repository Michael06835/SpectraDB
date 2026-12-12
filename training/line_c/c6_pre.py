"""C6-pre：C5 统计勘误、条件资产严格核验、遮蔽/阈值回归与门禁。"""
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
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c import validation_stats as VS  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import open_modality_asset  # noqa: E402
from training.line_c.metrics import apply_thresholds, full_metrics  # noqa: E402

R = C.REPO
C5A = R / "runs" / "LINE-C-C5-ANALYSIS"
C5 = R / "runs" / "LINE-C-C5"
OUT = R / "runs" / "LINE-C-C6-PRE"
COND = R / "cache" / "line_c" / "conditions"
SEEDS = {42: "EXP-UVVIS-003-UVSPEC15-FULL",
         123: "EXP-UVVIS-003-UVSPEC15-SEED123",
         2026: "EXP-UVVIS-003-UVSPEC15-SEED2026"}
LAB = {"Shared14": 14, "UVSPEC15": 15}
BEST = {"Shared14": "IR", "UVSPEC15": "Raman"}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def name_of(task, seed, short):
    base = f"-{task}-S{seed}"
    return {
        "best_single": f"BEST_SINGLE|{BEST[task]}|{task}|S{seed}",
        "concat_mlp_3m": f"LC-C2-CONCAT_MLP-IR_Raman_UVVIS{base}",
        "concat_mlp_2m": f"LC-C2-CONCAT_MLP-IR_Raman{base}",
        "chem_label_gate": f"LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS{base}",
        "label_gate_2m": f"LC-C5-LABEL_GATE_2M-IR_Raman{base}",
        "chem_label_gate_matched": f"LC-C5-CHEM_LABEL_GATE_MATCHED-IR_Raman_UVVIS{base}",
        "chem_label_gate_permuted_train": f"LC-C5-CHEM_LABEL_GATE_PERMUTED_TRAIN-IR_Raman_UVVIS{base}",
        "matched": f"LC-C5-CHEM_LABEL_GATE_MATCHED-IR_Raman_UVVIS{base}",
        "permuted_train": f"LC-C5-CHEM_LABEL_GATE_PERMUTED_TRAIN-IR_Raman_UVVIS{base}",
        "permuted_infer": f"LC-C5-CHEM_LABEL_GATE-PERMUTED_INFER-I_R_UV{base}",
        "label_gate": f"LC-C4-LABEL_GATE-IR_Raman_UVVIS{base}",
        "sample_gate": f"LC-C3-SAMPLE_GATE-IR_Raman_UVVIS{base}",
        "chem_sample_gate": f"LC-C5-CHEM_SAMPLE_GATE-IR_Raman_UVVIS{base}",
    }[short]


def probs(task, seed, short):
    n = name_of(task, seed, short)
    if short == "best_single":
        d = R / "runs/LINE-C-C2-VERIFY-R1/conditions" / n.replace("|", "_").replace("+", "_")
    elif short.startswith("concat"):
        d = R / "runs/LINE-C-C2/runs" / n
    elif short == "permuted_infer":
        d = C5 / "conditions" / n
    elif short in ("label_gate", "sample_gate"):
        base = R / ("runs/LINE-C-C4" if short == "label_gate" else "runs/LINE-C-C3")
        d = base / "runs" / n
    else:
        d = C5 / "runs" / n
    return np.load(d / "validation_probabilities.npy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C6-PRE")
    args = ap.parse_args()
    out = R / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    val_ri = C.load_split("val")
    Y = {"Shared14": np.asarray(np.load(C.LABELS["Shared14"]["path"])[val_ri], np.float32),
         "UVSPEC15": np.asarray(np.load(C.LABELS["UVSPEC15"]["path"])[val_ri], np.float32)}
    checks, detail = {}, {}

    # ---------- 1. Family 4 点估计勘误 ----------
    fam4 = {}
    for task in ("Shared14", "UVSPEC15"):
        d = {}
        for name, a, b in (("delta_concat", "concat_mlp_3m", "concat_mlp_2m"),
                           ("delta_chem", "chem_label_gate", "label_gate_2m")):
            per = []
            for s in SEEDS:
                ma = full_metrics(Y[task], probs(task, s, a), 0.5)["macro_ap"]
                mb = full_metrics(Y[task], probs(task, s, b), 0.5)["macro_ap"]
                per.append(ma - mb)
            d[name] = {"point_estimate": float(np.mean(per)),
                       "per_seed": [float(x) for x in per]}
        d["delta_mitigation"] = {
            "point_estimate": d["delta_chem"]["point_estimate"] - d["delta_concat"]["point_estimate"]}
        fam4[task] = d
    ref = {"Shared14": {"delta_concat": 0.0031438224385383906,
                        "delta_chem": 0.006391555840109753,
                        "delta_mitigation": 0.003247733401571362},
           "UVSPEC15": {"delta_concat": 0.003723968137972933,
                        "delta_chem": 0.0010660301457838806,
                        "delta_mitigation": -0.0026579379921890522}}
    checks["family4_point_matches_reference"] = all(
        abs(fam4[t][k]["point_estimate"] - ref[t][k]) <= 1e-9
        for t in ref for k in ref[t])
    old_boot = json.loads((C5A / "bootstrap_report.json").read_text(encoding="utf-8"))
    for task in fam4:
        for k in ("delta_concat", "delta_chem", "delta_mitigation"):
            fam4[task][k]["old_reported_point"] = \
                old_boot["tasks"][task].get(f"Family4|{k}", {}).get("point_estimate")
            good = None
            eff = np.load(C5A / "bootstrap_effects.npz").get(f"{task}|Family4|{k}")
            if eff is not None:
                good = eff[~np.isnan(eff)]
            fam4[task][k]["bootstrap_mean"] = float(np.mean(good)) if good is not None and good.size else None
            fam4[task][k]["ci_low"] = (float(np.percentile(good, 2.5))
                                       if good is not None and good.size else None)
            fam4[task][k]["ci_high"] = (float(np.percentile(good, 97.5))
                                        if good is not None and good.size else None)
            fam4[task][k]["n_valid"] = int(good.size) if good is not None else 0

    # ---------- 2. Gate 坍缩逐 Seed 表 ----------
    collapse = {}
    for cfg in ("chem_label_gate", "matched", "permuted_train", "label_gate_2m",
                "chem_sample_gate", "label_gate", "sample_gate"):
        per = {}
        for task in ("Shared14", "UVSPEC15"):
            vals = []
            for seed in SEEDS:
                short = cfg
                n = name_of(task, seed, short)
                if cfg in ("label_gate", "sample_gate"):
                    base = R / ("runs/LINE-C-C4" if cfg == "label_gate" else "runs/LINE-C-C3")
                    g = np.load(base / "runs" / n / "gate_validation.npy")
                else:
                    g = np.load(C5 / "runs" / n / "gate_validation.npy")
                if g.ndim == 2:   # sample gate: 样本
                    vals.append(float((g.max(1) > 0.99).mean()))
                else:             # label gate: 样本–标签对
                    vals.append(float((g.max(-1) > 0.99).mean()))
            per[task] = {"per_seed": vals, "mean": float(np.mean(vals)),
                         "sd": float(np.std(vals, ddof=1))}
        collapse[cfg] = per
    ref_collapse = {"chem_label_gate": (45.7067, 66.0107), "matched": (43.4347, 70.7982),
                    "permuted_train": (30.0479, 70.3853), "label_gate_2m": (52.7659, 73.1550),
                    "chem_sample_gate": (0.7421, 30.9452), "label_gate": (47.74, 67.97),
                    "sample_gate": (34.57, 34.35)}
    checks["collapse_matches_reference"] = all(
        abs(collapse[c]["Shared14"]["mean"] * 100 - ref_collapse[c][0]) <= 0.01
        and abs(collapse[c]["UVSPEC15"]["mean"] * 100 - ref_collapse[c][1]) <= 0.01
        for c in ref_collapse)
    detail["collapse"] = collapse

    # ---------- 3. 推断干预阈值政策 ----------
    thr_policy = {}
    for task in ("Shared14", "UVSPEC15"):
        rows = []
        for seed in SEEDS:
            p_norm = probs(task, seed, "chem_label_gate")
            p_perm = probs(task, seed, "permuted_infer")
            thr = json.loads((C5 / "runs" / name_of(task, seed, "chem_label_gate")
                              / "thresholds.json").read_text(encoding="utf-8"))["thresholds"]
            thr = {int(k): v for k, v in thr.items()}
            y = Y[task]
            m_norm = full_metrics(y, p_norm, 0.5)
            from training.line_c.metrics import f1_scores
            f_norm = f1_scores(y, apply_thresholds(p_norm, thr))["macro_f1"]
            f_perm_frozen = f1_scores(y, apply_thresholds(p_perm, thr))["macro_f1"]
            from training.line_c.metrics import best_f1_thresholds
            thr_refit = best_f1_thresholds(y, p_perm)
            f_perm_refit = f1_scores(y, apply_thresholds(p_perm, thr_refit))["macro_f1"]
            rows.append({"seed": seed, "normal_macro_f1": f_norm,
                         "permuted_frozen_threshold_macro_f1": f_perm_frozen,
                         "permuted_refit_threshold_macro_f1": f_perm_refit})
        thr_policy[task] = {"per_seed": rows,
                            "normal": float(np.mean([r["normal_macro_f1"] for r in rows])),
                            "frozen": float(np.mean([r["permuted_frozen_threshold_macro_f1"] for r in rows])),
                            "refit": float(np.mean([r["permuted_refit_threshold_macro_f1"] for r in rows]))}
    ref_thr = {"Shared14": (0.962201, 0.960196, 0.955095),
               "UVSPEC15": (0.940008, 0.938488, 0.935997)}
    checks["threshold_policy_matches_reference"] = all(
        abs(thr_policy[t]["normal"] - ref_thr[t][0]) <= 5e-6
        and abs(thr_policy[t]["refit"] - ref_thr[t][1]) <= 5e-6
        and abs(thr_policy[t]["frozen"] - ref_thr[t][2]) <= 5e-6 for t in ref_thr)
    detail["threshold_policy"] = thr_policy

    # ---------- 4. 条件资产严格核验 ----------
    asset_rows, replay = [], {}
    for seed, run_name in SEEDS.items():
        entry = next(e for e in C.load_model_registry()
                     if e["task"] == "UVSPEC15" and e["modality"] == "UVVIS"
                     and int(e["seed"]) == seed)
        asset = open_modality_asset(R / "cache/line_c/embeddings", entry,
                                    verify_file_hashes=True)
        ck = R / "runs" / run_name / "best_model.pt"
        sd = torch.load(ck, map_location="cpu", weights_only=False)["model_state_dict"]
        w, b = sd["feature_head.weight"].float(), sd["feature_head.bias"].float()
        d = COND / f"S{seed}"
        raw_val = np.asarray(np.load(asset.paths["val"], mmap_mode="r"), dtype=np.float32)
        raw_tr = np.asarray(np.load(asset.paths["train"], mmap_mode="r"), dtype=np.float32)

        def semantic(arr, batch):
            outs = []
            with torch.no_grad():
                for st in range(0, arr.shape[0], batch):
                    x = torch.from_numpy(np.array(arr[st:st + batch], dtype=np.float32))
                    outs.append(torch.sigmoid(torch.nn.functional.linear(x, w, b)).numpy())
            return np.concatenate(outs, 0)
        sem4096 = semantic(raw_val, 4096)
        sem512 = semantic(raw_val, 512)
        frozen = np.load(R / "runs/LINE-B-PREDICTIONS/UVSPEC15/UVVIS" / run_name
                         / "validation" / "probabilities.npy")
        err4096 = float(np.abs(sem4096 - frozen).max())
        err512 = float(np.abs(sem512 - frozen).max())
        z = np.load(d / "semantic_val.npy")
        stats = np.load(d / "semantic_stats.npz")
        rec = {"seed": seed, "checkpoint_sha256": sha(ck),
               "uv_train_sha256": sha(asset.paths["train"]),
               "uv_val_sha256": sha(asset.paths["val"]),
               "row_index_match": bool(np.array_equal(asset.row_index["val"], val_ri)),
               "semantic_val_sha": sha(d / "semantic_val.npy"),
               "matched_val_sha": sha(d / "matched_val.npy"),
               "perm_val_sha": sha(d / "perm_val.npy"),
               "semantic_val_shape": list(z.shape),
               "semantic_val_finite": bool(np.isfinite(z).all()),
               "std_positive": bool((stats["std"] > 0).all()),
               "replay_batch4096": err4096, "replay_batch512": err512,
               "row_pairing_ok": bool(len(z) == len(val_ri))}
        # 行配对：用 semantic_val 反标准化后与 head 前向比对（抽查 512 行）
        idx = np.arange(512)
        with torch.no_grad():
            s_raw = torch.sigmoid(torch.nn.functional.linear(
                torch.from_numpy(np.array(raw_val[idx], dtype=np.float32)), w, b)).numpy()
        z_expect = (s_raw - stats["mean"]) / stats["std"]
        rec["row_pairing_max_diff"] = float(np.abs(z_expect - z[idx]).max())
        # replay 门禁仍为 1e-6；行配对是 z-score 重建一致性检查，FP32 往返容差 1e-5
        rec["pass"] = (err4096 <= 1e-6 and err512 <= 1e-6 and rec["row_index_match"]
                       and rec["std_positive"] and rec["row_pairing_max_diff"] <= 1e-5)
        asset_rows.append(rec)
    checks["condition_assets_verified"] = all(r["pass"] for r in asset_rows)
    detail["condition_assets"] = asset_rows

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
        "mask": [py, "training/line_c/mask_regression_c6.py",
                 "--out-dir", str(reg / "mask")],
    }
    rc = {}
    for k, cmd in cmds.items():
        rc[k] = subprocess.run(cmd, capture_output=True, text=True, cwd=str(R),
                               encoding="utf-8", errors="replace").returncode

    def lj(p):
        try:
            return json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:
            return None
    neg = lj(reg / "c1r1_synthetic_test_report.json")
    pre = lj(reg / "c2_pre_r1" / "architecture_acceptance_r1.json")
    alg = lj(reg / "bootstrap_algorithm_tests.json")
    stn = lj(reg / "stats_negative_tests.json")
    msk = lj(reg / "mask" / "mask_regression_report.json")
    checks.update({
        "c1r1_22": (neg or {}).get("n_tests") == 22 and (neg or {}).get("n_pass") == 22,
        "c2pre_144": (pre or {}).get("summary", {}).get("n_param_match") == 144,
        "algo_16": (alg or {}).get("n_tests") == 16 and (alg or {}).get("n_pass") == 16,
        "stats_20": (stn or {}).get("n_tests") == 20 and (stn or {}).get("n_pass") == 20,
        "mask_27": (msk or {}).get("n_tests") == 27 and (msk or {}).get("n_pass") == 27,
        "freeze_unchanged": sha(R / "runs/LINE-C-C0-PROTOCOL-FINAL/FREEZE.json") ==
                            "120a27cc5943216535a20a9300236b5fdbf4cb64904e9b4383900fe62c08b9d8",
    })

    # ---------- 6. 写盘 ----------
    errata = {"schema": "line-c/c5/statistical-errata-v1",
              "created_at": datetime.now().astimezone().isoformat(),
              "items": [
                  {"id": "E1-family4-point",
                   "problem": "Family4 point_estimate 使用了 np.nanmean(Bootstrap 效应)，即 Bootstrap 均值",
                   "fix": "改用原始 Validation 上逐 seed 配对差的算术平均；Bootstrap 均值单列",
                   "reference": ref, "computed": {t: {k: fam4[t][k]["point_estimate"]
                                                      for k in ("delta_concat", "delta_chem",
                                                                "delta_mitigation")}
                                                  for t in fam4}},
                  {"id": "E2-gate-collapse",
                   "problem": "C5 报告再次把 Seed42 写成总体比例",
                   "fix": "按三 seed 计算 mean±sample SD；label gate 以样本–标签对为单位",
                   "note": "chem_label_gate 两 Task 平均坍缩均略降；原'UVSPEC15 加剧'表述错误；"
                           "不得据此宣称门控改善"},
                  {"id": "E3-hc4",
                   "problem": "HC4 判读表述",
                   "fix": "按冻结 SAP 记为部分证据；独立贡献未获充分支持；正式判定留待 C7/C8"},
                  {"id": "E4-threshold-policy",
                   "problem": "C5 推断置换的 Val-F1 来自干预后重拟合阈值",
                   "fix": "新增三政策：0.5 / 正常模型冻结阈值（正式次政策）/ 干预后重拟合（oracle-like 诊断）",
                   "reference": ref_thr}],
              "family4": fam4, "gate_collapse": collapse,
              "threshold_policy": thr_policy}
    VS.save_json_new(out / "c5_statistical_errata.json", errata)
    VS.save_json_new(out / "condition_asset_verification.json",
                     {"schema": "line-c/c6-pre/condition-assets/v1",
                      "records": asset_rows, "all_pass": all(r["pass"] for r in asset_rows)})

    accept = {"schema": "line-c/c6-pre/acceptance/v1",
              "checked_at": datetime.now().astimezone().isoformat(),
              "checks": checks, "regression_returncodes": rc,
              "status": "PASS" if all(checks.values()) else "FAIL"}
    VS.save_json_new(out / "c6_pre_acceptance.json", accept)
    print(json.dumps({"status": accept["status"], "checks": checks,
                      "replay": [(r["seed"], r["replay_batch4096"], r["replay_batch512"])
                                 for r in asset_rows]}, ensure_ascii=False, indent=2))
    return 0 if accept["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
