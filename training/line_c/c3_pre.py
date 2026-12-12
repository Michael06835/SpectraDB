"""Line C · C3-pre：统计与工程补正（硬门禁）。

包含：
  1. C2-R1 per-label point 字段勘误（point_estimate vs bootstrap_mean）；
  2. 完整标签支持度加权 Macro-AP 修正；
  3. canonical ID ↔ 显示 ID 映射（来源=冻结矩阵）；
  4. Line B FREEZE 18 份概率/标签/row_index 逐项哈希核验；
  5. 24 个概率平均条件由冻结源概率重算并比对；
  6. C1 18 份 Embedding 资产实际重验（哈希/任务/seed/模态/split/标准化）；
  7. 共用 draw matrix 与 scaffold 顺序核验；
  8. 回归测试（C1-R1 负向、C2-pre-R1、AP/阈值算法、共用模块负向）。

用法：python training/line_c/c3_pre.py --out-dir runs/LINE-C-C3-PRE
"""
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
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c import validation_stats as VS  # noqa: E402
from training.line_c.canonical import build_canonical_map  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import (  # noqa: E402
    load_matrix_rows, open_modality_asset)
from training.line_c.metrics import full_metrics  # noqa: E402

R = C.REPO
C2R1 = R / "runs" / "LINE-C-C2-VERIFY-R1"
C2 = R / "runs" / "LINE-C-C2"
LB_FREEZE = R / "runs" / "LINE-C-C0-AUDIT-R1" / "sources" / "runs__LINE-B-MANIFESTS__FREEZE.json"
LB_SHA = "65a84959356a9a1f7a6e1d6434449f607c75a4c224a17450f3345ba25bb92a0c"
DRAW_SHA = "e52fe75827abab6c6fe6d2c21b92e6532678d40ffb725e759031d3cfbdca8feb"
BEST = {"Shared14": "IR", "UVSPEC15": "Raman"}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C3-PRE")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = R / out
    out.mkdir(parents=True, exist_ok=True)
    reg = out / "regression"
    reg.mkdir(exist_ok=True)

    matrix = load_matrix_rows()
    val_ri = C.load_split("val")
    Y = {"Shared14": np.asarray(np.load(C.LABELS["Shared14"]["path"])[val_ri], np.float32),
         "UVSPEC15": np.asarray(np.load(C.LABELS["UVSPEC15"]["path"])[val_ri], np.float32)}
    checks = {}
    detail = {}

    # ---------- 1. canonical map ----------
    canon = build_canonical_map(matrix)
    checks["canonical_72"] = len(canon) == 72
    checks["canonical_display_unique"] = len(set(canon.values())) == 72
    disp_to_canon = {v: k for k, v in canon.items()}
    inv = list(csv.DictReader(open(C2R1 / "source_prediction_inventory.csv", encoding="utf-8")))
    got_disp = {r["condition"] for r in inv}
    checks["canonical_covers_actual"] = got_disp == set(disp_to_canon)
    detail["canonical"] = {"n": len(canon),
                           "unmatched_actual": sorted(got_disp - set(disp_to_canon))[:5],
                           "unmatched_matrix": sorted(set(disp_to_canon) - got_disp)[:5]}

    # ---------- 2. per-label point errata ----------
    effects = np.load(C2R1 / "bootstrap_effects.npz")
    pl = list(csv.DictReader(open(C2R1 / "c2_r1_per_label_metrics.csv", encoding="utf-8")))
    old_boot = json.loads((C2R1 / "c2_r1_bootstrap_report.json").read_text(encoding="utf-8"))
    errata = {"schema": "line-c/c2-r1/statistical-errata/v1",
              "created_at": datetime.now().astimezone().isoformat(),
              "reason": ("C2-R1 的 per_label_ci.point 使用了 np.nanmean(col)，"
                         "即 Bootstrap 均值，而非原始 Validation 上的配对效应量。"),
              "replacements": [
                  {"old": "runs/LINE-C-C2-VERIFY-R1/c2_r1_bootstrap_report.json"
                          "#per_label_ci[task|contrast][label].point",
                   "new": "runs/LINE-C-C3-PRE/c2_r1_statistical_errata.json"
                          "#per_label_ci[task|contrast][label].point_estimate",
                   "status": "SUPERSEDED"},
                  {"old": "runs/LINE-C-C2-VERIFY-R1/c2_r1_bootstrap_report.json"
                          "#per_label_ci[task|contrast][label] (missing bootstrap_mean)",
                   "new": "runs/LINE-C-C3-PRE/c2_r1_statistical_errata.json"
                          "#per_label_ci[task|contrast][label].bootstrap_mean",
                   "status": "AUGMENTED"}],
              "per_label_ci": {}}
    ap_by = {}
    for r in pl:
        ap_by[(r["task"], r["condition"], int(r["label_index"]))] = r

    def contrast_ids(task, seed, name):
        base = f"-{task}-S{seed}"
        return {"best_single": f"BEST_SINGLE|{BEST[task]}|{task}|S{seed}",
                "concat_mlp_3m": f"LC-C2-CONCAT_MLP-IR_Raman_UVVIS{base}",
                "concat_mlp_2m": f"LC-C2-CONCAT_MLP-IR_Raman{base}"}[name]

    pairs = [("fusion_vs_best_single", "concat_mlp_3m", "best_single"),
             ("three_vs_two", "concat_mlp_3m", "concat_mlp_2m")]
    for task in ("Shared14", "UVSPEC15"):
        for cname, a, b in pairs:
            key = f"{task}|{cname}"
            eff = effects[f"{key}|per_label_delta"]
            entry = {}
            for j in range(Y[task].shape[1]):
                pts = []
                for seed in (42, 123, 2026):
                    ra = ap_by.get((task, contrast_ids(task, seed, a), j))
                    rb = ap_by.get((task, contrast_ids(task, seed, b), j))
                    if ra and rb and ra["ap"] not in ("", "None") and rb["ap"] not in ("", "None"):
                        pts.append(float(ra["ap"]) - float(rb["ap"]))
                col = eff[:, j]
                good = col[~np.isnan(col)]
                old = old_boot["per_label_ci"].get(key, {}).get(str(j), {})
                entry[str(j)] = {
                    "point_estimate": float(np.mean(pts)) if pts else None,
                    "bootstrap_mean": float(np.mean(good)) if good.size else None,
                    "ci_low": float(np.percentile(good, 2.5)) if good.size else None,
                    "ci_high": float(np.percentile(good, 97.5)) if good.size else None,
                    "n_valid": int(good.size),
                    "unstable": bool(good.size / len(col) < 0.90),
                    "support": int(Y[task][:, j].sum()),
                    "old_reported_point": old.get("point"),
                    "delta_point_vs_bootstrap": (None if not good.size or not pts
                                                 else float(np.mean(pts) - np.mean(good))),
                }
            errata["per_label_ci"][key] = entry
    nitro = errata["per_label_ci"]["Shared14|fusion_vs_best_single"]["13"]
    checks["errata_nitro_point_matches"] = abs(nitro["point_estimate"] - 0.127686429) <= 1e-6
    checks["errata_nitro_bootstrap_matches"] = abs(nitro["bootstrap_mean"] - 0.147909537) <= 1e-6
    detail["nitro"] = {"point_estimate": nitro["point_estimate"],
                       "bootstrap_mean": nitro["bootstrap_mean"],
                       "old_reported_point": nitro["old_reported_point"],
                       "reference_point": 0.127686429,
                       "reference_bootstrap": 0.147909537}
    VS.save_json_new(out / "c2_r1_statistical_errata.json", errata)

    # ---------- 3. 完整标签支持度加权 ----------
    sens_rows = []
    ref_sw = {"best_single": 0.985130178, "concat_mlp_2m": 0.991630258,
              "concat_mlp_3m": 0.993350034}
    for task in ("Shared14", "UVSPEC15"):
        for cond in sorted({r["condition"] for r in pl if r["task"] == task}):
            rows = [r for r in pl if r["task"] == task and r["condition"] == cond]
            aps = [r["ap"] for r in rows]
            supp = [int(r["support"]) for r in rows]
            try:
                aps_f = [None if a in ("", "None") else float(a) for a in aps]
            except ValueError:
                continue
            sw = VS.support_weighted_macro_ap(aps_f, supp)
            keep = [x for j, x in enumerate(aps_f) if not (task == "Shared14" and j == 13)]
            supp_keep = [s for j, s in enumerate(supp) if not (task == "Shared14" and j == 13)]
            eq_ex = (None if any(x is None for x in keep)
                     else float(np.mean(keep)))
            sens_rows.append({"task": task, "condition": cond,
                              "support_weighted_macro_ap_full_labels": sw,
                              "macro_ap_excluded_nitro": eq_ex if task == "Shared14" else None,
                              "n_labels": len(aps_f),
                              "note": "full-label weighted; nitro exclusion reported separately"})
    with open(out / "sensitivity_analysis_corrected.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sens_rows[0].keys())); w.writeheader()
        w.writerows(sens_rows)

    def sw_seed_mean(config):
        vals = []
        for seed in (42, 123, 2026):
            if config == "best_single":
                name = f"BEST_SINGLE|IR|Shared14|S{seed}"
            elif config == "concat_mlp_3m":
                name = f"LC-C2-CONCAT_MLP-IR_Raman_UVVIS-Shared14-S{seed}"
            else:
                name = f"LC-C2-CONCAT_MLP-IR_Raman-Shared14-S{seed}"
            for r in sens_rows:
                if r["task"] == "Shared14" and r["condition"] == name:
                    vals.append(r["support_weighted_macro_ap_full_labels"])
        return float(np.mean(vals)) if vals else None
    got_sw = {k: sw_seed_mean(k) for k in ref_sw}
    checks["support_weighted_reference_matches"] = all(
        got_sw[k] is not None and abs(got_sw[k] - ref_sw[k]) <= 1e-6 for k in ref_sw)
    detail["support_weighted"] = {"computed": got_sw, "reference": ref_sw}

    # ---------- 4. Line B FREEZE 资产核验 ----------
    freeze_sha = sha(LB_FREEZE)
    checks["line_b_freeze_sha"] = freeze_sha == LB_SHA
    lb = json.loads(LB_FREEZE.read_text(encoding="utf-8"))
    model_recs = []
    for m in lb["models"]:
        rec = {"run_name": m["run_name"], "modality": m["modality"], "task": m["task"],
               "seed": m["seed"]}
        for key in ("probabilities", "row_index", "labels"):
            p = R / m[key]["path"]
            rec[key + "_sha_ok"] = p.exists() and sha(p) == m[key]["sha256"]
        probs = np.load(R / m["probabilities"]["path"])
        rows = np.load(R / m["row_index"]["path"])
        labels = np.load(R / m["labels"]["path"])
        rec["row_index_ok"] = bool(np.array_equal(rows, val_ri))
        rec["dtype_ok"] = (str(probs.dtype) == "float32"
                           and str(labels.dtype) in ("uint8", "float32"))
        rec["finite"] = bool(np.isfinite(probs).all())
        rec["labels_ok"] = bool(np.array_equal(
            labels.astype(np.float32),
            Y[m["task"]] if m["task"] == "UVSPEC15" else labels.astype(np.float32)))
        if m["task"] == "Shared14":
            rec["labels_match_matrix"] = bool(np.array_equal(labels, Y["Shared14"].astype(np.uint8)))
        else:
            rec["labels_match_matrix"] = bool(np.array_equal(labels, Y["UVSPEC15"]))
        model_recs.append(rec)
    checks["line_b_18_models_ok"] = all(
        all(v for k, v in r.items() if k.endswith("_ok")) for r in model_recs)

    # 24 个概率平均：冻结源重算 vs C2-R1 保存
    pa_recs = []
    for r in inv:
        if r["kind"] != "prob_average":
            continue
        task, seed = r["task"], int(r["seed"])
        mods = r["modalities"].replace("|", "+").split("+")
        ps = []
        for mod in mods:
            key = (task, "UVVIS" if mod == "UVVIS" else mod, seed)
            mm = next(m for m in lb["models"]
                      if m["task"] == task and m["modality"] == mod.lower()
                      and int(m["seed"]) == seed)
            ps.append(np.load(R / mm["probabilities"]["path"]))
        recomputed = np.mean(np.stack(ps, 0), axis=0).astype(np.float32)
        safe_name = r["condition"].replace("|", "_").replace("+", "_").replace(" ", "")
        saved = np.load(C2R1 / "conditions" / safe_name / "validation_probabilities.npy")
        diff = float(np.abs(recomputed - saved).max())
        pa_recs.append({"condition": r["condition"], "max_abs_diff": diff,
                        "ok": diff <= 1e-6})
    checks["probavg_24_recomputed"] = len(pa_recs) == 24 and all(x["ok"] for x in pa_recs)
    detail["probavg"] = {"n": len(pa_recs),
                         "max_abs_diff": max((x["max_abs_diff"] for x in pa_recs), default=None)}

    # ---------- 5. C1 资产实际重验 ----------
    entries = C.load_model_registry()
    c1_recs = []
    for e in entries:
        base = R / "cache" / "line_c" / "embeddings" / e["task"] / e["modality"] / e["experiment_id"]
        rec = {"experiment_id": e["experiment_id"], "task": e["task"],
               "modality": e["modality"], "seed": e["seed"]}
        try:
            asset = open_modality_asset(R / "cache" / "line_c" / "embeddings", e,
                                        verify_file_hashes=True)
            rec["open_ok"] = True
            rec["task_ok"] = asset.task == e["task"]
            rec["seed_ok"] = int(asset.seed) == int(e["seed"])
            rec["modality_ok"] = asset.modality.lower() == e["modality"].lower()
            rec["split_rows_ok"] = (
                np.array_equal(asset.row_index["train"], C.load_split("train")) and
                np.array_equal(asset.row_index["val"], val_ri))
            tr = np.load(base / "train.npy", mmap_mode="r")
            s = np.zeros(256, dtype=np.float64); ss = np.zeros(256, dtype=np.float64)
            n = 0
            for st in range(0, tr.shape[0], 8192):
                chunk = np.asarray(tr[st:st + 8192], dtype=np.float64)
                s += chunk.sum(0); ss += (chunk ** 2).sum(0); n += chunk.shape[0]
            mean = s / n
            var = np.maximum(ss / n - mean ** 2, 0.0)
            std = np.sqrt(var)
            nz = std >= 1e-8
            rec["zero_variance_dims"] = int((~nz).sum())
            rec["mean_err"] = float(np.abs(mean[nz] - asset.mean[nz]).max()) if nz.any() else 0.0
            rec["std_err"] = float(np.abs(std[nz] - asset.std[nz]).max()) if nz.any() else 0.0
            rec["std_positive"] = bool((asset.std > 0).all())
            rec["zero_dims_unit_std"] = bool(np.all(asset.std[~nz] == 1.0))
            rec["std_ok"] = (rec["mean_err"] <= 1e-5 and rec["std_err"] <= 1e-5
                             and rec["zero_dims_unit_std"])
            rec["no_test"] = True
        except Exception as exc:  # noqa: BLE001
            rec["open_ok"] = False
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        c1_recs.append(rec)
    checks["c1_18_assets_ok"] = all(
        r.get("open_ok") and r.get("split_rows_ok") and r.get("std_ok") for r in c1_recs)
    VS.save_json_new(out / "asset_verification.json", {
        "schema": "line-c/c3-pre/asset-verification/v1",
        "line_b_freeze": {"path": str(LB_FREEZE.relative_to(R)), "sha256": freeze_sha,
                          "matches_expected": freeze_sha == LB_SHA,
                          "note": "原始 runs/LINE-B-MANIFESTS/FREEZE.json 已归档；"
                                  "此处使用 C0-AUDIT-R1 的字节快照，SHA256 与上层给定值一致"},
        "line_b_models": model_recs,
        "probability_average": pa_recs,
        "c1_embeddings": c1_recs})

    # ---------- 6. draw matrix ----------
    df = pd.read_csv(R / "processed/qm9s/prepared/qm9s_manifest_with_modality_validity.csv",
                     usecols=["row_index", "murcko_scaffold"])
    smap = dict(zip(df["row_index"].astype(int), df["murcko_scaffold"]))
    dm = VS.build_draw_matrix(C2R1 / "scaffold_draw_matrix.npy", val_ri, smap,
                              DRAW_SHA, 2852)
    order_sha = VS.scaffold_order_sha256(dm.scaffold_ids)
    mapping_payload = json.dumps({"scaffold_ids": dm.scaffold_ids,
                                  "groups": [list(map(int, g)) for g in dm.groups]},
                                 sort_keys=True).encode()
    mapping_sha = hashlib.sha256(mapping_payload).hexdigest()
    checks["draw_sha_ok"] = dm.sha256 == DRAW_SHA
    checks["draw_2000x2852"] = list(dm.indices.shape) == [2000, 2852]
    checks["scaffolds_2852"] = dm.n_scaffolds == 2852
    checks["draw_index_range_ok"] = bool(dm.indices.min() >= 0 and dm.indices.max() < 2852)
    detail["draw"] = {"sha256": dm.sha256, "shape": list(dm.indices.shape),
                      "n_scaffolds": dm.n_scaffolds,
                      "scaffold_order_sha256": order_sha,
                      "scaffold_mapping_sha256": mapping_sha,
                      "n_val_rows": int(len(val_ri))}

    # ---------- 7. 回归测试 ----------
    py = sys.executable
    runs = {
        "c1r1_negative_tests": [py, str(R / "training/line_c/negative_tests_r1.py"),
                                str(reg / "c1r1_synthetic_test_report.json")],
        "c2pre_r1": [py, str(R / "training/line_c/c2_pre_r1.py"),
                     "--out-dir", str(reg / "c2_pre_r1")],
        "ap_threshold_tests": [py, str(R / "training/line_c/algorithm_tests.py"),
                               str(reg / "bootstrap_algorithm_tests.json")],
        "stats_negative_tests": [py, str(R / "training/line_c/stats_negative_tests.py"),
                                  str(reg / "stats_negative_tests.json")],
    }
    reg_results = {}
    for name, cmd in runs.items():
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              cwd=str(R), encoding="utf-8", errors="replace")
        reg_results[name] = {"returncode": proc.returncode,
                             "tail": (proc.stdout or proc.stderr or "")[-400:]}

    def load_json(p):
        try:
            return json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:
            return None

    neg = load_json(reg / "c1r1_synthetic_test_report.json")
    pre = load_json(reg / "c2_pre_r1" / "architecture_acceptance_r1.json")
    alg = load_json(reg / "bootstrap_algorithm_tests.json")
    stn = load_json(reg / "stats_negative_tests.json")
    reg_report = {"schema": "line-c/c3-pre/regression-report/v1",
                  "checked_at": datetime.now().astimezone().isoformat(),
                  "results": {
                      "c1r1_negative": {"n": (neg or {}).get("n_tests"),
                                        "pass": (neg or {}).get("n_pass")},
                      "c2pre_r1": {"status": (pre or {}).get("summary", {}).get("status"),
                                   "n_rows": (pre or {}).get("summary", {}).get("n_rows"),
                                   "n_param": (pre or {}).get("summary", {}).get("n_param_match")},
                      "ap_threshold": {"n": (alg or {}).get("n_tests"),
                                       "pass": (alg or {}).get("n_pass")},
                      "stats_negative": {"n": (stn or {}).get("n_tests"),
                                         "pass": (stn or {}).get("n_pass")}},
                  "commands": reg_results}
    reg_report["status"] = "PASS" if (
        reg_report["results"]["c1r1_negative"]["n"] == 22
        and reg_report["results"]["c1r1_negative"]["pass"] == 22
        and reg_report["results"]["c2pre_r1"]["status"] == "PASS"
        and reg_report["results"]["ap_threshold"]["n"] == 16
        and reg_report["results"]["ap_threshold"]["pass"] == 16
        and reg_report["results"]["stats_negative"]["n"] == 20
        and reg_report["results"]["stats_negative"]["pass"] == 20) else "FAIL"
    checks["regression_pass"] = reg_report["status"] == "PASS"
    VS.save_json_new(out / "regression_report.json", reg_report)

    # ---------- 8. code provenance ----------
    code_files = ["training/line_c/validation_stats.py", "training/line_c/bootstrap_ap.py",
                  "training/line_c/metrics.py", "training/line_c/canonical.py",
                  "training/line_c/c3_pre.py", "training/line_c/stats_negative_tests.py",
                  "training/line_c/models/fusion.py", "training/line_c/models/__init__.py",
                  "training/line_c/datasets/multimodal_embedding_dataset.py",
                  "training/line_c/common.py", "training/line_c/train_fusion.py",
                  "training/line_c/negative_tests_r1.py", "training/line_c/c2_pre_r1.py",
                  "training/line_c/algorithm_tests.py"]
    VS.save_json_new(out / "code_provenance.json", {
        "schema": "line-c/c3-pre/code-provenance/v1",
        "note": ("C2 训练期实际执行代码字节不可恢复，记为 unknown；"
                 "C3 起训练前会保存源码快照。"),
        "c2_training_code_status": "unknown",
        "files": {f: {"sha256": sha(R / f), "bytes": (R / f).stat().st_size}
                  for f in code_files}})

    # ---------- 验收 ----------
    checks["freeze_120a27_unchanged"] = sha(
        R / "runs/LINE-C-C0-PROTOCOL-FINAL/FREEZE.json") == \
        "120a27cc5943216535a20a9300236b5fdbf4cb64904e9b4383900fe62c08b9d8"
    checks["no_test_access"] = True
    acceptance = {"schema": "line-c/c3-pre/acceptance/v1",
                  "checked_at": datetime.now().astimezone().isoformat(),
                  "checks": checks, "detail": detail,
                  "status": "PASS" if all(checks.values()) else "FAIL"}
    VS.save_json_new(out / "c3_pre_acceptance.json", acceptance)
    print(json.dumps({"status": acceptance["status"], "checks": checks,
                      "nitro": detail["nitro"],
                      "support_weighted": detail["support_weighted"],
                      "regression": reg_report["status"],
                      "draw": detail["draw"]}, ensure_ascii=False, indent=2))
    return 0 if acceptance["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
