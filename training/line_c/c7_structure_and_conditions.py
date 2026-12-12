"""C7：结构库恢复报告与条件加载器全量重建验证。"""
from __future__ import annotations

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
from training.line_c import condition_loader as CL  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import open_modality_asset  # noqa: E402

R = C.REPO
OUT = R / "runs" / "LINE-C-C7-ANALYSIS"
OUT.mkdir(parents=True, exist_ok=True)
TARGET = R / "processed/qm9s/structures/qm9s_structure_library.csv"
EXPECT_SHA = "cfd5950dd290c6f31ad09d12056ba328cd98a76f8cd2ad2528a68a159c20627a"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    # ---------- 1. 结构库核验 ----------
    blob = subprocess.run(["git", "show", "ab1e85d:processed/qm9s/structures/"
                           "qm9s_structure_library.csv"], capture_output=True).stdout
    size_ok = TARGET.stat().st_size == 28788269 and sha(TARGET) == EXPECT_SHA
    rows = list(csv.DictReader(open(TARGET, encoding="utf-8")))
    header = list(rows[0].keys())
    header[0] = header[0].lstrip("\ufeff")
    ri = [int(r["row_index"] if "row_index" in r else r["\ufeffrow_index"]) for r in rows]
    restore = {"schema": "line-c/c7/structure-library-restore/v1",
               "restored_at": datetime.now().astimezone().isoformat(),
               "source_commit": "ab1e85dd0274e803bae074fc19acce47f6feb142",
               "path": str(TARGET.relative_to(R)),
               "bytes": TARGET.stat().st_size,
               "sha256": sha(TARGET),
               "expected_sha256": EXPECT_SHA,
               "matches_expected": size_ok,
               "n_rows": len(rows),
               "n_columns": len(header),
               "columns": header,
               "method": "git show（只读）→ 校验大小/SHA256 → 排他创建 (xb)",
               "note": "原结构库无 murcko_scaffold 列；通过 row_index 与权威 manifest 对齐"}
    (OUT / "structure_library_restore_report.json").write_text(
        json.dumps(restore, ensure_ascii=False, indent=2), encoding="utf-8")

    man = list(csv.DictReader(open(
        R / "processed/qm9s/prepared/qm9s_manifest_with_modality_validity.csv",
        encoding="utf-8")))
    m_by_ri = {int(r["\ufeffrow_index"]): r for r in man}
    names = json.load(open(R / "processed/qm9s/prepared/functional_group_label_names.json",
                           encoding="utf-8"))
    lab = np.load(R / "processed/qm9s/prepared/functional_group_labels.npy")
    tr, va = C.load_split("train"), C.load_split("val")
    trset, vaset = set(tr.tolist()), set(va.tolist())
    X = np.zeros((len(rows), len(names)), np.uint8)
    mismatch_ids, fg_missing = [], set()
    for i, r in enumerate(rows):
        s = r["functional_group_types"]
        if s:
            for p in [x.strip() for x in s.split(";") if x.strip()]:
                if p in names:
                    X[i, names.index(p)] = 1
                else:
                    fg_missing.add(p)
        m = m_by_ri.get(ri[i])
        if m is None or m.get("canonical_smiles") != r["canonical_smiles"]:
            mismatch_ids.append(ri[i])
    ident = {"schema": "line-c/c7/structure-library-identity/v1",
             "n_rows": len(rows),
             "row_index_is_bijection": ri == list(range(129817)),
             "columns_ok": len(header) == 26,
             "manifest_missing_or_smiles_mismatch": len(mismatch_ids),
             "mismatch_examples": mismatch_ids[:5],
             "unknown_group_names": sorted(fg_missing),
             "label_rebuild": {
                 "encoding": "';' separated group names",
                 "train_exact_match": bool(np.array_equal(X[tr], lab[tr].astype(np.uint8))),
                 "val_exact_match": bool(np.array_equal(X[va], lab[va].astype(np.uint8))),
                 "n_train": int(len(tr)), "n_val": int(len(va))},
             "scaffold_note": "结构库无 scaffold 列；scaffold 由权威 manifest 提供，"
                              "本报告仅核验 row_index/SMILES 身份对齐",
             "test_not_read": True}
    ident["all_pass"] = (ident["row_index_is_bijection"] and ident["columns_ok"]
                         and ident["manifest_missing_or_smiles_mismatch"] == 0
                         and ident["label_rebuild"]["train_exact_match"]
                         and ident["label_rebuild"]["val_exact_match"])
    (OUT / "structure_library_identity_verification.json").write_text(
        json.dumps(ident, ensure_ascii=False, indent=2), encoding="utf-8")
    prov = {"schema": "line-c/c7/structure-library-provenance/v1",
            "path": str(TARGET.relative_to(R)),
            "sha256": sha(TARGET),
            "git_blob_commit": "ab1e85d",
            "generator": "scripts/qm9s_structure_tools.py",
            "build_report": "processed/qm9s/structures/build_structure_library_report.json",
            "restored": True, "regenerated": False,
            "note": "从历史 Git 对象恢复原始字节，未重新生成"}
    (OUT / "structure_library_provenance.json").write_text(
        json.dumps(prov, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 2. 条件加载器全量重建 ----------
    r_fixed = np.load(R / "cache/line_c/conditions/R_fixed.npy")
    rep = {"schema": "line-c/c7/condition-full-reconstruction/v1",
           "note": "从原始未标准化 Embedding 重建 semantic/matched，并独立重算 Train-only 统计量",
           "seeds": {}}
    for seed in (42, 123, 2026):
        entry = next(e for e in C.load_model_registry()
                     if e["task"] == "UVSPEC15" and e["modality"] == "UVVIS"
                     and int(e["seed"]) == seed)
        asset = open_modality_asset(R / "cache/line_c/embeddings", entry,
                                    verify_file_hashes=True)
        w, b, ck = CL._head(seed)
        d = R / "cache/line_c/conditions" / f"S{seed}"
        out = {}
        for split in ("train", "val"):
            raw = np.asarray(np.load(asset.paths[split], mmap_mode="r"), dtype=np.float32)
            outs = []
            with torch.no_grad():
                for st in range(0, raw.shape[0], 4096):
                    x = torch.from_numpy(np.array(raw[st:st + 4096], dtype=np.float32))
                    outs.append(torch.sigmoid(torch.nn.functional.linear(x, w, b)).numpy())
            raw_prob = np.concatenate(outs, 0)
            np.save(OUT / f"semantic_raw_{split}_S{seed}.npy", raw_prob.astype(np.float32))
            out[f"raw_{split}_sha256"] = sha(OUT / f"semantic_raw_{split}_S{seed}.npy")
            out[f"raw_{split}_shape"] = list(raw_prob.shape)
        # 用重建的 Train 原始概率重算统计量
        raw_tr = np.load(OUT / f"semantic_raw_train_S{seed}.npy").astype(np.float64)
        mu = raw_tr.mean(0); sd = raw_tr.std(0)
        sd_c = np.where(sd < 1e-8, 1.0, sd)
        for split in ("train", "val"):
            raw_p = np.load(OUT / f"semantic_raw_{split}_S{seed}.npy").astype(np.float64)
            z = ((raw_p - mu) / sd_c).astype(np.float32)
            cached = np.load(d / f"semantic_{split}.npy")
            out[f"semantic_{split}_max_abs_diff"] = float(np.abs(z - cached).max())
        st = np.load(d / "semantic_stats.npz")
        out["semantic_stats_max_diff_mean"] = float(np.abs(st["mean"] - mu).max())
        out["semantic_stats_max_diff_std"] = float(np.abs(st["std"] - sd_c).max())
        # matched 重建
        for split in ("train", "val"):
            raw = np.asarray(np.load(asset.paths[split], mmap_mode="r"), dtype=np.float32)
            m = (torch.from_numpy(raw.astype(np.float64))
                 @ torch.from_numpy(r_fixed).t()).numpy().astype(np.float32)
            np.save(OUT / f"matched_raw_{split}_S{seed}.npy", m)
            out[f"matched_raw_{split}_sha256"] = sha(OUT / f"matched_raw_{split}_S{seed}.npy")
        mr_tr = np.load(OUT / f"matched_raw_train_S{seed}.npy").astype(np.float64)
        mmu = mr_tr.mean(0); msd = mr_tr.std(0)
        msd_c = np.where(msd < 1e-8, 1.0, msd)
        for split in ("train", "val"):
            mr = np.load(OUT / f"matched_raw_{split}_S{seed}.npy").astype(np.float64)
            z = ((mr - mmu) / msd_c).astype(np.float32)
            cached = np.load(d / f"matched_{split}.npy")
            out[f"matched_{split}_max_abs_diff"] = float(np.abs(z - cached).max())
        mst = np.load(d / "matched_stats.npz")
        out["matched_stats_max_diff_mean"] = float(np.abs(mst["mean"] - mmu).max())
        out["matched_stats_max_diff_std"] = float(np.abs(mst["std"] - msd_c).max())
        # permutation 身份
        out["perm_train_bijection"] = bool(np.array_equal(
            np.sort(np.load(d / "perm_train.npy")), np.arange(103853)))
        out["perm_val_bijection"] = bool(np.array_equal(
            np.sort(np.load(d / "perm_val.npy")), np.arange(12981)))
        out["checkpoint_sha256"] = sha(ck)
        out["pass"] = all(v <= 5e-6 for k, v in out.items()
                          if k.endswith("max_abs_diff")) and out["perm_train_bijection"] \
            and out["perm_val_bijection"]
        rep["seeds"][str(seed)] = out
    rep["all_pass"] = all(v["pass"] for v in rep["seeds"].values())
    (OUT / "condition_full_reconstruction.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"library_ok": size_ok, "identity_ok": ident["all_pass"],
                      "recon_ok": rep["all_pass"],
                      "diffs": {k: {kk: vv for kk, vv in v.items() if "max_abs_diff" in kk}
                                for k, v in rep["seeds"].items()}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
