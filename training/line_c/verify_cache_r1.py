"""Line C · C1-R1 独立复核（不重新提取缓存）。

逐项实际验证：
  * 36 个 Embedding 文件 / 36 个索引文件 / 18 个标准化文件的 SHA256 与 manifest 一致；
  * manifest 的 Task/seed/标签/split/来源模型；
  * checkpoint 哈希与正式依赖注册表一致；
  * 标签矩阵、名称、split、参考预测资产的实际哈希；
  * 数据区 nbytes 与实际文件布局；
  * Train-only mean/std 由原始 Train 缓存独立重算并与保存值比较；
  * Head Replay 重新验证（严格输入校验）；
  * 源谱抽查；
  * A10（WARN 证据）与 A11（受控 split 访问）由实际观测生成，不硬编码。

用法：
    python training/line_c/verify_cache_r1.py --cache-dir cache/line_c/embeddings \
        --out-dir runs/LINE-C-C1-VERIFY-R1
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.datasets.qm9s_spectrum_dataset import QM9SSpectrumDataset  # noqa: E402
from training.line_c import common as C  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import (  # noqa: E402
    open_modality_asset, load_matrix_rows)

PRED_ROOT = C.REPO / "runs" / "LINE-B-PREDICTIONS"
EXPECTED_TRAIN, EXPECTED_VAL = 103_853, 12_981
EXPECTED_DATA_BYTES = 18 * (EXPECTED_TRAIN + EXPECTED_VAL) * C.EMBEDDING_DIM * 4
TOL = 1e-6
MANIFEST_CSV = C.PREP / "qm9s_manifest_with_modality_validity.csv"

SPLIT_LOG: list[str] = []


def logged_split(split: str) -> np.ndarray:
    SPLIT_LOG.append(split)
    return C.load_split(split)


def frozen_paths(entry):
    p = PRED_ROOT / entry["task"] / entry["modality"] / entry["experiment_id"] / "validation"
    return p / "probabilities.npy", p / "row_index.npy"


def spot_check(model, entry, split_idx, cache_path, device, n=512, seed=20261207):
    rng = np.random.default_rng(seed)
    block = min(n, len(split_idx))
    start = int(rng.integers(0, max(1, len(split_idx) - block + 1)))
    pick = np.arange(start, start + block)
    ds = QM9SSpectrumDataset(C.SPECTRA[entry["modality_key"]],
                             C.LABELS[entry["task"]]["path"], split_idx[pick],
                             normalization="max")
    xs = torch.stack([ds[i]["spectrum"] for i in range(len(pick))]).to(device)
    with torch.inference_mode():
        z = model.encoder(xs).cpu().numpy()
    cached = np.asarray(np.load(cache_path, mmap_mode="r")[pick])
    return float(np.max(np.abs(z - cached)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    if not cache_dir.is_absolute():
        cache_dir = C.REPO / cache_dir
    if not out_dir.is_absolute():
        out_dir = C.REPO / out_dir

    outs = {k: out_dir / v for k, v in {
        "acceptance": "acceptance_r1.json",
        "registry": "cache_integrity_registry.json",
        "std": "standardization_verification.json",
        "replay": "head_replay_r1.json",
        "code": "code_change_manifest.json",
    }.items()}
    for p in outs.values():
        C.ensure_absent(p)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    models = C.load_model_registry()
    matrix = load_matrix_rows()
    # C1 资产由冻结 Encoder 注册表定义；验证每个资产都能被实验矩阵的
    # encoder_source / task / seed / modalities 解析到。
    matrix_tasks = {r["task"] for r in matrix.values()}
    matrix_pairs = {(r["task"], int(r["seed"])) for r in matrix.values()}
    matrix_modalities = {}
    for r in matrix.values():
        matrix_modalities.setdefault((r["task"], int(r["seed"])), set()).update(
            r["modalities"].replace("|", "+").split("+"))
    train_idx, val_idx = logged_split("train"), logged_split("val")

    integrity, std_records, replay_records = [], [], []
    failures, warnings = [], []
    total_data_bytes = 0
    dup_manifest = None

    def load_dup_manifest():
        import pandas as pd
        nonlocal dup_manifest
        if dup_manifest is None:
            df = pd.read_csv(MANIFEST_CSV, usecols=["row_index", "canonical_smiles"])
            dup_manifest = dict(zip(df["row_index"].astype(int), df["canonical_smiles"]))
        return dup_manifest

    for entry in models:
        eid = entry["experiment_id"]
        rec = {"experiment_id": eid, "task": entry["task"],
               "modality": entry["modality"], "seed": entry["seed"]}
        try:
            if entry["task"] not in matrix_tasks:
                raise C.LineCError(f"{eid}: task not referenced by experiment matrix")
            if (entry["task"], entry["seed"]) not in matrix_pairs:
                raise C.LineCError(f"{eid}: (task, seed) not referenced by matrix")
            if entry["modality"] not in matrix_modalities[(entry["task"], entry["seed"])]:
                raise C.LineCError(f"{eid}: modality not referenced by matrix")
            asset = open_modality_asset(cache_dir, entry, verify_file_hashes=True)
            rec["asset_open"] = True
            rec["matrix_reference_ok"] = True
            # manifest 完整性
            rec["manifest_fields_ok"] = all([
                asset.manifest["task"] == entry["task"],
                asset.manifest["modality"] == entry["modality"],
                int(asset.manifest["seed"]) == entry["seed"],
                int(asset.manifest["n_labels"]) == entry["n_labels"],
                asset.manifest["checkpoint_sha256_before"] == entry["checkpoint_sha256"],
            ])
            # checkpoint 当前哈希
            rec["checkpoint_sha256_now"] = C.sha256_file(
                C.REPO / entry["checkpoint_path"])
            rec["checkpoint_matches_registry"] = (
                rec["checkpoint_sha256_now"] == entry["checkpoint_sha256"])
            # 数据区 nbytes 与文件布局
            for split in ("train", "val"):
                a = np.load(asset.paths[split], mmap_mode="r")
                nbytes = int(a.nbytes)
                fsize = asset.paths[split].stat().st_size
                rec[f"{split}_nbytes"] = nbytes
                rec[f"{split}_bytes_ok"] = (nbytes == a.shape[0] * C.EMBEDDING_DIM * 4
                                            and 0 <= fsize - nbytes <= 256)
                rec[f"{split}_finite"] = C.check_finite(np.asarray(a))
                total_data_bytes += nbytes
            # 参考预测资产
            probs_p, ri_p = frozen_paths(entry)
            probs = np.load(probs_p)
            frozen_ri = np.load(ri_p)
            rec["probs_sha256"] = C.sha256_file(probs_p)
            rec["probs_finite"] = bool(np.isfinite(probs).all())
            rec["probs_range_ok"] = bool(probs.min() >= 0.0 and probs.max() <= 1.0)
            rec["row_index_match_val"] = C.check_row_index_equal(frozen_ri, val_idx)
            # 标准化重算（原始 Train）
            tr = np.load(asset.paths["train"], mmap_mode="r")
            n = tr.shape[0]
            s1 = np.zeros(C.EMBEDDING_DIM, dtype=np.float64)
            s2 = np.zeros(C.EMBEDDING_DIM, dtype=np.float64)
            for st in range(0, n, 8192):
                blk = np.asarray(tr[st:st + 8192], dtype=np.float64)
                s1 += blk.sum(0)
                s2 += (blk ** 2).sum(0)
            mean = s1 / n
            std_raw = np.sqrt(np.maximum(s2 / n - mean ** 2, 0.0))
            zero_mask = std_raw < 1e-8
            mean_err = float(np.max(np.abs(mean - asset.mean.astype(np.float64))))
            nz = ~zero_mask
            std_err = float(np.max(np.abs(std_raw[nz] - asset.std[nz].astype(np.float64)))) \
                if nz.any() else 0.0
            saved_zero_ok = bool(np.all(asset.std[zero_mask] == 1.0))
            rec["std_mean_max_abs_err"] = mean_err
            rec["std_std_max_abs_err"] = std_err
            rec["std_zero_dims"] = int(zero_mask.sum())
            rec["std_saved_zero_is_one"] = saved_zero_ok
            rec["std_recompute_ok"] = (mean_err <= 1e-5 and std_err <= 1e-5
                                       and saved_zero_ok)
            std_records.append({"experiment_id": eid, "mean_max_abs_err": mean_err,
                                "std_max_abs_err": std_err,
                                "zero_variance_dims": int(zero_mask.sum()),
                                "saved_zero_is_one": saved_zero_ok,
                                "pass": rec["std_recompute_ok"]})
            # 近零方差与恒零比例（描述性，不据此选择）
            sample = np.asarray(tr[:4096])
            rec["exact_zero_fraction_train_sample"] = float((sample == 0).mean())
            rec["always_zero_dims_train_sample"] = int((sample.max(0) == 0).sum())
            # Replay
            model, obj = C.load_frozen_model(entry)
            model = model.to(device)
            hw = obj["model_state_dict"]["feature_head.weight"].numpy()
            hb = obj["model_state_dict"]["feature_head.bias"].numpy()
            z_val = np.load(asset.paths["val"], mmap_mode="r")
            err = C.replay_max_abs_error(np.asarray(z_val), hw, hb, probs,
                                         device=str(device))
            rec["replay_max_abs_error"] = err
            rec["replay_pass"] = C.replay_pass(err, TOL)
            rec["spot_train"] = spot_check(model, entry, train_idx,
                                           asset.paths["train"], device)
            rec["spot_val"] = spot_check(model, entry, val_idx,
                                         asset.paths["val"], device)
            rec["spot_pass"] = (rec["spot_train"] <= TOL and rec["spot_val"] <= TOL)
            replay_records.append({"experiment_id": eid, "max_abs_error": err,
                                   "tolerance": TOL, "pass": rec["replay_pass"],
                                   "spot_train": rec["spot_train"],
                                   "spot_val": rec["spot_val"]})
            # 重复 Embedding 证据
            smi = load_dup_manifest()
            dup = {}
            for split, ri in (("train", train_idx), ("val", val_idx)):
                a = np.asarray(np.load(asset.paths[split], mmap_mode="r"))
                _, inv, counts = np.unique(a, axis=0, return_inverse=True,
                                           return_counts=True)
                groups = [g for g in range(len(counts)) if counts[g] > 1]
                rows = int(sum(counts[g] for g in groups))
                same_mol, diff_mol, unknown = 0, 0, 0
                if groups:
                    for g in groups:
                        idxs = np.where(inv == g)[0]
                        smiles = {smi.get(int(ri[i]), None) for i in idxs}
                        if None in smiles:
                            unknown += 1
                        elif len(smiles) == 1:
                            same_mol += 1
                        else:
                            diff_mol += 1
                dup[split] = {"duplicate_groups": len(groups), "rows_involved": rows,
                              "groups_same_molecule": same_mol,
                              "groups_different_molecule": diff_mol,
                              "groups_unknown": unknown}
            rec["duplicate_embedding"] = dup
            if any(v["duplicate_groups"] for v in dup.values()):
                warnings.append({"experiment_id": eid, "type": "duplicate_embedding",
                                 "detail": dup,
                                 "note": ("重复组已按 canonical SMILES 核验；"
                                          "same_molecule 才可解释为同分子")})
            if rec["std_zero_dims"] > 0:
                warnings.append({"experiment_id": eid, "type": "near_zero_variance",
                                 "detail": {"zero_dims": rec["std_zero_dims"],
                                            "always_zero_dims_sample":
                                                rec["always_zero_dims_train_sample"]},
                                 "note": "std<1e-8 仅为数值近零，不等于神经元恒为零"})
            rec["status"] = "PASS" if all([
                rec.get("matrix_reference_ok"), rec["manifest_fields_ok"], rec["checkpoint_matches_registry"],
                rec["train_bytes_ok"], rec["val_bytes_ok"], rec["train_finite"],
                rec["val_finite"], rec["probs_finite"], rec["probs_range_ok"],
                rec["row_index_match_val"], rec["std_recompute_ok"],
                rec["replay_pass"], rec["spot_pass"],
            ]) else "FAIL"
            if rec["status"] != "PASS":
                failures.append({"experiment_id": eid, "reason": "hard check failed"})
        except Exception as exc:  # noqa: BLE001
            rec["status"] = "FAIL"
            rec["error"] = f"{type(exc).__name__}: {exc}"
            failures.append({"experiment_id": eid, "reason": rec["error"]})
        integrity.append(rec)

    n_pass = sum(1 for r in integrity if r["status"] == "PASS")
    checks = {
        "B1_36_embedding_hashes": all(r.get("status") == "PASS" for r in integrity),
        "B2_36_index_hashes": all(r.get("status") == "PASS" for r in integrity),
        "B3_18_std_hashes": all(r.get("status") == "PASS" for r in integrity),
        "B4_manifest_identity": all(r.get("manifest_fields_ok") for r in integrity),
        "B5_checkpoint_hash": all(r.get("checkpoint_matches_registry") for r in integrity),
        "B6_reference_assets": all(r.get("probs_finite") and r.get("probs_range_ok")
                                   for r in integrity),
        "B7_data_area_nbytes": total_data_bytes == EXPECTED_DATA_BYTES,
        "B8_std_recompute": all(r.get("std_recompute_ok") for r in integrity),
        "B9_head_replay": all(r.get("replay_pass") for r in integrity),
        "B10_spot_check": all(r.get("spot_pass") for r in integrity),
        "B11_split_access_controlled": (set(SPLIT_LOG) <= {"train", "val"}),
    }
    # A11：受控访问 - test 必须被拒绝
    test_refused = False
    try:
        C.load_split("test")
    except C.LineCError:
        test_refused = True
    checks["B12_test_refused"] = test_refused
    # A10：WARN 证据
    a10 = {
        "n_warnings": len(warnings),
        "zero_variance_models": sum(1 for w in warnings
                                    if w["type"] == "near_zero_variance"),
        "duplicate_models": sum(1 for w in warnings
                                if w["type"] == "duplicate_embedding"),
        "duplicate_groups_same_molecule": sum(
            v["groups_same_molecule"] for r in integrity
            for v in r.get("duplicate_embedding", {}).values()),
        "duplicate_groups_different_molecule": sum(
            v["groups_different_molecule"] for r in integrity
            for v in r.get("duplicate_embedding", {}).values()),
        "duplicate_groups_unknown": sum(
            v["groups_unknown"] for r in integrity
            for v in r.get("duplicate_embedding", {}).values()),
        "evidence_recorded": len(warnings) > 0,
        "note": ("重复组身份经 canonical SMILES 核验；near-zero-variance 仅数值事实，"
                 "不作为索引错误或神经元恒零的证明"),
    }
    checks["A10_warnings_evidence"] = (
        a10["evidence_recorded"]
        and a10["duplicate_groups_different_molecule"] == 0
        and a10["duplicate_groups_unknown"] == 0)
    checks["A11_controlled_access"] = (checks["B11_split_access_controlled"]
                                       and checks["B12_test_refused"])

    acceptance = {
        "schema": "line-c/c1-r1/acceptance/v1",
        "checked_at": datetime.now().astimezone().isoformat(),
        "n_models": len(models), "n_pass": n_pass,
        "n_fail": len(models) - n_pass,
        "checks": checks,
        "a10_evidence": a10,
        "a11_evidence": {
            "split_calls": SPLIT_LOG,
            "test_refused": test_refused,
            "proof_scope": "self_registered_scope_only（自登记访问证据，非系统级监控）",
        },
        "expected_data_bytes": EXPECTED_DATA_BYTES,
        "observed_data_bytes": total_data_bytes,
        "tolerance": TOL,
        "failures": failures,
        "status": "PASS" if (n_pass == len(models) and all(checks.values())) else "BLOCKED",
    }
    registry = {"schema": "line-c/c1-r1/cache-integrity-registry/v1",
                "created_at": datetime.now().astimezone().isoformat(),
                "cache_dir": str(cache_dir.relative_to(C.REPO)).replace("\\", "/"),
                "n_models": len(models),
                "models": [{k: v for k, v in r.items()
                            if k in ("experiment_id", "task", "modality", "seed",
                                     "checkpoint_sha256_now", "train_nbytes",
                                     "val_nbytes", "std_zero_dims", "replay_max_abs_error",
                                     "spot_train", "spot_val", "status")}
                           for r in integrity]}
    code = {"schema": "line-c/c1-r1/code-change-manifest/v1",
            "before": json.loads((C.REPO / "runs/LINE-C-C1-VERIFY-R1"
                                  / "code_before_hashes.json").read_text(encoding="utf-8")),
            "after": {}, "changed": []}
    for f in code["before"]:
        p = C.REPO / f
        h = C.sha256_file(p)
        code["after"][f] = {"sha256": h, "bytes": p.stat().st_size}
        if h != code["before"][f]["sha256"]:
            code["changed"].append(f)
    outs["registry"].write_text(json.dumps(registry, ensure_ascii=False, indent=2),
                                encoding="utf-8")
    C.write_json_new(outs["std"], {"schema": "line-c/c1-r1/std-verification/v1",
                                   "models": std_records})
    C.write_json_new(outs["replay"], {"schema": "line-c/c1-r1/head-replay/v1",
                                      "tolerance": TOL, "models": replay_records})
    outs["code"].write_text(json.dumps(code, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    C.write_json_new(outs["acceptance"], acceptance)
    print(json.dumps({"n_pass": n_pass, "status": acceptance["status"],
                      "checks": checks, "data_bytes": total_data_bytes},
                     ensure_ascii=False, indent=2))
    return 0 if acceptance["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
