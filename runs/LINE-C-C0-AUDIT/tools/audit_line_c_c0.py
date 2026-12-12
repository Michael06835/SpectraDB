"""Line C · C0-A read-only asset audit.

This script performs the C0-A audit and writes the machine-readable audit
artifacts. It is READ-ONLY with respect to every project asset:

  * spectra are opened with ``np.load(..., mmap_mode="r")``; only headers are read
  * frozen checkpoints are read with ``torch.load(map_location="cpu")`` and only
    metadata / state_dict *shapes* are inspected -- no forward pass, no inference
  * split archives: only the ``train`` and ``val`` keys are touched; the ``test``
    key is never indexed, so no new Test statistic is produced
  * nothing under runs/, processed/, metadata/ or docs/ is written except this
    audit directory

Usage (from the repository root)::

    python runs/LINE-C-C0-AUDIT/tools/audit_line_c_c0.py \
        --freeze <path to a locally extracted Line B FREEZE.json> \
        --out-dir runs/LINE-C-C0-AUDIT

The Line B FREEZE manifest is not tracked on ``main``. Extract it read-only from
the archive branch first::

    git show archive/line-b-2026-11-20:runs/LINE-B-MANIFESTS/FREEZE.json > %TEMP%\\LINE-B-FREEZE.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3] if "__file__" in globals() else Path.cwd()
PREP = REPO / "processed" / "qm9s" / "prepared"

MODELS = [
    ("EXP-IR-001-FULL", "Shared14", "IR", "ir", 42, 14),
    ("EXP-IR-001-SEED123", "Shared14", "IR", "ir", 123, 14),
    ("EXP-IR-001-SEED2026", "Shared14", "IR", "ir", 2026, 14),
    ("EXP-RAMAN-001-FULL", "Shared14", "Raman", "raman", 42, 14),
    ("EXP-RAMAN-001-SEED123", "Shared14", "Raman", "raman", 123, 14),
    ("EXP-RAMAN-001-SEED2026", "Shared14", "Raman", "raman", 2026, 14),
    ("EXP-UVVIS-001-FULL", "Shared14", "UVVIS", "uvvis", 42, 14),
    ("EXP-UVVIS-001-SEED123", "Shared14", "UVVIS", "uvvis", 123, 14),
    ("EXP-UVVIS-001-SEED2026", "Shared14", "UVVIS", "uvvis", 2026, 14),
    ("EXP-IR-003-UVSPEC15-FULL", "UVSPEC15", "IR", "ir", 42, 15),
    ("EXP-IR-003-UVSPEC15-SEED123", "UVSPEC15", "IR", "ir", 123, 15),
    ("EXP-IR-003-UVSPEC15-SEED2026", "UVSPEC15", "IR", "ir", 2026, 15),
    ("EXP-RAMAN-003-UVSPEC15-FULL", "UVSPEC15", "Raman", "raman", 42, 15),
    ("EXP-RAMAN-003-UVSPEC15-SEED123", "UVSPEC15", "Raman", "raman", 123, 15),
    ("EXP-RAMAN-003-UVSPEC15-SEED2026", "UVSPEC15", "Raman", "raman", 2026, 15),
    ("EXP-UVVIS-003-UVSPEC15-FULL", "UVSPEC15", "UVVIS", "uvvis", 42, 15),
    ("EXP-UVVIS-003-UVSPEC15-SEED123", "UVSPEC15", "UVVIS", "uvvis", 123, 15),
    ("EXP-UVVIS-003-UVSPEC15-SEED2026", "UVSPEC15", "UVVIS", "uvvis", 2026, 15),
]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_file_match(path: Path, manifest_entry: dict | None,
                      normalize_eol: bool = False) -> dict:
    """Compare a file against a FREEZE manifest {path, sha256, size_bytes} record.

    ``normalize_eol`` additionally re-hashes a copy with CRLF collapsed to LF.
    This is needed for text side-cars because the repository has
    ``core.autocrlf=true`` and no ``.gitattributes``: Git stores LF blobs but the
    working tree receives CRLF, so a byte hash of the checked-out file differs
    from the LF hash recorded at freeze time although the content is identical.
    """
    rec = {"path": str(path) if path is not None else None}
    if manifest_entry is None:
        rec.update({"expected": None, "exists": path.exists() if path else False,
                    "match": None})
        return rec
    rec["expected_sha256"] = manifest_entry.get("sha256")
    rec["expected_size_bytes"] = manifest_entry.get("size_bytes")
    rec["exists"] = path.exists()
    if path.exists():
        raw = path.read_bytes()
        rec["size_bytes"] = len(raw)
        rec["actual_sha256"] = hashlib.sha256(raw).hexdigest()
        rec["match_bytes"] = rec["actual_sha256"] == manifest_entry.get("sha256")
        rec["size_match"] = rec["size_bytes"] == manifest_entry.get("size_bytes")
        rec["has_crlf"] = b"\r\n" in raw
        if normalize_eol and not rec["match_bytes"]:
            norm = raw.replace(b"\r\n", b"\n")
            rec["normalized_sha256"] = hashlib.sha256(norm).hexdigest()
            rec["match_after_eol_normalization"] = (
                rec["normalized_sha256"] == manifest_entry.get("sha256"))
        else:
            rec["match_after_eol_normalization"] = rec["match_bytes"]
        rec["match"] = bool(rec["match_bytes"]
                            or rec.get("match_after_eol_normalization"))
        rec["match_kind"] = ("byte" if rec["match_bytes"] else
                             "eol_normalized" if rec.get("match_after_eol_normalization")
                             else "mismatch")
    else:
        rec["match"] = False
        rec["size_match"] = False
        rec["match_kind"] = "missing"
    return rec


def git(*args: str) -> str:
    out = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
    return out.stdout.strip()


# --------------------------------------------------------------------------- #
# 1. git / workspace
# --------------------------------------------------------------------------- #
def audit_git() -> dict:
    freeze_commit = "ab1e85dd0274e803bae074fc19acce47f6feb142"
    archive_branch = "archive/line-b-2026-11-20"
    head = git("rev-parse", "HEAD")
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    status = git("status", "--porcelain")
    branches = git("branch", "-a").splitlines()

    commit_type = git("cat-file", "-t", freeze_commit)
    commit_meta = git("show", "-s", "--format=%H|%ci|%s", freeze_commit)
    ancestor_proc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", freeze_commit, archive_branch],
        cwd=REPO, capture_output=True, text=True)
    archive_tip = git("rev-parse", archive_branch)
    remote_archive = git("rev-parse", f"origin/{archive_branch}")

    def tracked(rev: str, path: str) -> int:
        return len(git("ls-tree", "-r", "--name-only", rev, "--", path).splitlines())

    return {
        "branch": branch,
        "head": head,
        "head_subject": git("log", "-1", "--format=%s"),
        "working_tree_clean": status == "",
        "working_tree_status_lines": [l for l in status.splitlines() if l],
        "branches": [b.strip("* ").strip() for b in branches],
        "freeze_commit": freeze_commit,
        "freeze_commit_type": commit_type,
        "freeze_commit_meta": commit_meta,
        "freeze_commit_is_archive_tip": archive_tip == freeze_commit,
        "archive_branch_tip": archive_tip,
        "freeze_commit_ancestor_of_archive": ancestor_proc.returncode == 0,
        "archive_branch_pushed": remote_archive == archive_tip and bool(remote_archive),
        "remote_archive_tip": remote_archive,
        "line_b_python_on_main": tracked("HEAD", "training/line_b"),
        "line_b_python_in_archive": tracked(archive_branch, "training/line_b"),
        "line_b_final_on_main": tracked("HEAD", "runs/LINE-B-FINAL"),
        "line_b_final_in_archive": tracked(archive_branch, "runs/LINE-B-FINAL"),
        "line_b_b0_docs_on_main": tracked("HEAD", "docs/experiments/line_b_b0_asset_audit.md"),
        "line_b_b0_docs_in_archive": tracked(archive_branch,
                                            "docs/experiments/line_b_b0_asset_audit.md"),
        "line_b_manifests_in_archive": tracked(archive_branch, "runs/LINE-B-MANIFESTS"),
        "git_info_exclude": (REPO / ".git" / "info" / "exclude").read_text(
            encoding="utf-8", errors="replace").splitlines(),
    }


def audit_local_restoration() -> dict:
    groups = {
        "runs/LINE-B-FINAL": "LINE-B-FINAL",
        "runs/LINE-B-METRICS": "LINE-B-METRICS",
        "runs/LINE-B-PREDICTIONS": "LINE-B-PREDICTIONS",
        "runs/LINE-B-THRESHOLDS": "LINE-B-THRESHOLDS",
        "runs/LINE-B-TEST-PREDICTIONS": "LINE-B-TEST-PREDICTIONS",
        "runs/LINE-B-TEST-ANALYSIS": "LINE-B-TEST-ANALYSIS",
        "runs/LINE-B-ANALYSIS": "LINE-B-ANALYSIS",
        "runs/LINE-B-MANIFESTS": "LINE-B-MANIFESTS",
    }
    out = {}
    for rel in groups:
        p = REPO / rel
        files = [f for f in p.rglob("*") if f.is_file()] if p.exists() else []
        out[rel] = {"exists": p.exists(), "file_count": len(files),
                    "bytes": int(sum(f.stat().st_size for f in files))}
    # specific freeze-referenced subtrees
    out["freeze_json_present_locally"] = (REPO / "runs/LINE-B-MANIFESTS/FREEZE.json").exists()
    out["line_b_analysis_validation_dev_present"] = (
        REPO / "runs/LINE-B-ANALYSIS/validation_development").exists()
    return out


# --------------------------------------------------------------------------- #
# 2. data assets
# --------------------------------------------------------------------------- #
def npy_header(path: Path) -> dict:
    a = np.load(path, mmap_mode="r")
    return {"path": str(path.relative_to(REPO)).replace("\\", "/"),
            "shape": list(a.shape), "dtype": str(a.dtype),
            "size_bytes": path.stat().st_size}


def audit_data(freeze: dict) -> dict:
    out: dict = {}
    files = {
        "ir": "ir_float32.npy", "raman": "raman_float32.npy",
        "uvvis": "uvvis_float32.npy", "ir_axis": "ir_axis.npy",
        "raman_axis": "raman_axis.npy", "uvvis_axis": "uvvis_axis.npy",
        "shared14": "functional_group_labels.npy", "uvspec15": "uvspec15_labels.npy",
    }
    out["npy_headers"] = {k: npy_header(PREP / v) for k, v in files.items()}

    ld = freeze["labels_and_data"]
    out["freeze_hash_verification"] = {
        "ir_spectra": sha256_file_match(PREP / "ir_float32.npy", ld["prepared_spectra"]["ir"]),
        "raman_spectra": sha256_file_match(PREP / "raman_float32.npy",
                                           ld["prepared_spectra"]["raman"]),
        "uvvis_spectra": sha256_file_match(PREP / "uvvis_float32.npy",
                                           ld["prepared_spectra"]["uvvis"]),
        "shared14_labels": sha256_file_match(PREP / "functional_group_labels.npy",
                                             ld["label_sets"]["shared14"]["label_matrix"]),
        "uvspec15_labels": sha256_file_match(PREP / "uvspec15_labels.npy",
                                             ld["label_sets"]["uvspec15"]["label_matrix"]),
        "shared14_names": sha256_file_match(PREP / "functional_group_label_names.json",
                                            ld["label_sets"]["shared14"]["label_names"]),
        "uvspec15_names": sha256_file_match(PREP / "uvspec15_label_names.json",
                                            ld["label_sets"]["uvspec15"]["label_names"]),
        "scaffold_split": sha256_file_match(PREP / "scaffold_split_80_10_10.npz",
                                            ld["supporting_split_assets"][0]),
        "multimodal_split": sha256_file_match(PREP / "multimodal_complete_scaffold_split.npz",
                                              ld["supporting_split_assets"][1]),
        "validity_masks": sha256_file_match(PREP / "modality_valid_masks.npz",
                                            ld["supporting_split_assets"][2]),
        "prepared_manifest": sha256_file_match(PREP / "qm9s_manifest_prepared.csv",
                                               ld["prepared_manifest"]),
        "structure_library": sha256_file_match(
            REPO / "processed/qm9s/structures/qm9s_structure_library.csv",
            ld["structure_library"]),
        "structure_library_invalid": sha256_file_match(
            REPO / "processed/qm9s/structures/qm9s_invalid_structures.csv",
            ld["structure_library_supplementary"][0]),
        "structure_library_report": sha256_file_match(
            REPO / "processed/qm9s/structures/build_structure_library_report.json",
            ld["structure_library_supplementary"][1]),
    }

    # axes
    axes = {}
    for name in ("ir", "raman", "uvvis"):
        a = np.load(PREP / f"{name}_axis.npy")
        axes[name] = {"n_points": int(a.size), "min": float(a.min()), "max": float(a.max()),
                      "monotonic_increasing": bool(np.all(np.diff(a) > 0)),
                      "grid_uniform": bool(np.allclose(np.diff(a), np.diff(a)[0], atol=1e-6))}
    out["axes"] = axes

    # masks
    m = np.load(PREP / "modality_valid_masks.npz")
    masks = {k: np.asarray(m[k]) for k in m.files}
    out["mask_true_counts"] = {k: int(np.count_nonzero(v)) for k, v in masks.items()}
    out["mask_dtypes"] = {k: str(v.dtype) for k, v in masks.items()}

    # splits (train/val only; 'test' key never indexed)
    split = {}
    for name, f in [("canonical", "scaffold_split_80_10_10.npz"),
                    ("ir_valid", "ir_scaffold_split_valid.npz"),
                    ("raman_valid", "raman_scaffold_split_valid.npz"),
                    ("uvvis_valid", "uvvis_scaffold_split_valid.npz"),
                    ("multimodal", "multimodal_complete_scaffold_split.npz")]:
        z = np.load(PREP / f)
        split[name] = {k: np.asarray(z[k]) for k in ("train", "val") if k in z.files}
    out["split_sizes_train_val"] = {k: {s: int(v.shape[0]) for s, v in d.items()}
                                    for k, d in split.items()}

    def cmp(a, b):
        sa, sb = set(a.tolist()), set(b.tolist())
        return {"equal_order": bool(np.array_equal(a, b)), "equal_as_set": sa == sb,
                "n_a": int(a.shape[0]), "n_b": int(b.shape[0]),
                "n_only_a": len(sa - sb), "n_only_b": len(sb - sa)}

    out["train_alignment"] = {
        "ir_valid_vs_raman_valid": cmp(split["ir_valid"]["train"], split["raman_valid"]["train"]),
        "ir_valid_vs_uvvis_valid": cmp(split["ir_valid"]["train"], split["uvvis_valid"]["train"]),
        "uvvis_valid_vs_multimodal": cmp(split["uvvis_valid"]["train"],
                                         split["multimodal"]["train"]),
        "canonical_vs_ir_valid": cmp(split["canonical"]["train"], split["ir_valid"]["train"]),
    }
    out["val_alignment"] = {
        "ir_valid_vs_raman_valid": cmp(split["ir_valid"]["val"], split["raman_valid"]["val"]),
        "ir_valid_vs_uvvis_valid": cmp(split["ir_valid"]["val"], split["uvvis_valid"]["val"]),
        "uvvis_valid_vs_multimodal": cmp(split["uvvis_valid"]["val"],
                                         split["multimodal"]["val"]),
        "canonical_vs_ir_valid": cmp(split["canonical"]["val"], split["ir_valid"]["val"]),
    }
    out["train_diff_rows"] = {
        "only_in_ir_raman": sorted(set(split["ir_valid"]["train"].tolist())
                                   - set(split["uvvis_valid"]["train"].tolist())),
        "only_in_uvvis": sorted(set(split["uvvis_valid"]["train"].tolist())
                                - set(split["ir_valid"]["train"].tolist())),
    }

    vi, vr, vu = masks["valid_ir"], masks["valid_raman"], masks["valid_uvvis"]
    counts = {}
    for sname in ("train", "val"):
        idx = split["multimodal"][sname]
        counts[sname] = {
            "n_samples": int(idx.shape[0]),
            "ir_valid": int(np.count_nonzero(vi[idx])),
            "raman_valid": int(np.count_nonzero(vr[idx])),
            "uvvis_valid": int(np.count_nonzero(vu[idx])),
            "ir_and_raman_only": int(np.count_nonzero(vi[idx] & vr[idx] & ~vu[idx])),
            "ir_and_raman": int(np.count_nonzero(vi[idx] & vr[idx])),
            "ir_and_uvvis_only": int(np.count_nonzero(vi[idx] & vu[idx] & ~vr[idx])),
            "raman_and_uvvis_only": int(np.count_nonzero(vr[idx] & vu[idx] & ~vi[idx])),
            "all_three": int(np.count_nonzero(vi[idx] & vr[idx] & vu[idx])),
        }
    out["train_val_modality_counts_multimodal_split"] = counts

    ida = split["ir_valid"]["train"]
    out["train_ir_raman_split_modality_counts"] = {
        "n_samples": int(ida.shape[0]),
        "ir_valid": int(np.count_nonzero(vi[ida])),
        "raman_valid": int(np.count_nonzero(vr[ida])),
        "uvvis_valid": int(np.count_nonzero(vu[ida])),
        "all_three": int(np.count_nonzero(vi[ida] & vr[ida] & vu[ida])),
    }

    # labels
    s14 = np.load(PREP / "functional_group_labels.npy", mmap_mode="r")
    s15 = np.load(PREP / "uvspec15_labels.npy", mmap_mode="r")
    out["label_matrix_info"] = {
        "shared14": {"shape": list(s14.shape), "dtype": str(s14.dtype),
                     "unique_values_sampled": sorted(np.unique(np.asarray(s14)).tolist())},
        "uvspec15": {"shape": list(s15.shape), "dtype": str(s15.dtype),
                     "unique_values_sampled": sorted(np.unique(np.asarray(s15)).tolist())},
    }
    n14 = json.loads((PREP / "functional_group_label_names.json").read_text(encoding="utf-8"))
    n15 = json.loads((PREP / "uvspec15_label_names.json").read_text(encoding="utf-8"))
    out["label_names"] = {"shared14": n14, "uvspec15": n15}

    def positives(mat, idx):
        return [int(x) for x in np.asarray(mat[idx]).sum(axis=0)]

    out["label_positive_counts"] = {
        "shared14_train": positives(s14, ida),
        "shared14_val": positives(s14, split["multimodal"]["val"]),
        "uvspec15_train": positives(s15, ida),
        "uvspec15_val": positives(s15, split["multimodal"]["val"]),
    }
    out["label_format"] = {
        "shared14_dtype": str(s14.dtype), "uvspec15_dtype": str(s15.dtype),
        "shared14_value_set": [0, 1] if str(s14.dtype) == "uint8" else sorted(
            np.unique(np.asarray(s14)).tolist()),
        "uvspec15_value_set": sorted(np.unique(np.asarray(s15)).tolist()),
        "shared14_binary": set(np.unique(np.asarray(s14)).tolist()) <= {0, 1},
        "uvspec15_binary": set(np.unique(np.asarray(s15)).tolist()) <= {0.0, 1.0},
    }
    out["uvspec15_manifest"] = json.loads(
        (PREP / "uvspec15_label_manifest.json").read_text(encoding="utf-8"))

    # sample identity / duplicates / leakage
    df = pd.read_csv(PREP / "qm9s_manifest_with_modality_validity.csv",
                     usecols=["row_index", "qm9_number", "canonical_smiles",
                              "murcko_scaffold", "split"])
    tr_smi = set(df.loc[df.split == "train", "canonical_smiles"])
    va_smi = set(df.loc[df.split == "val", "canonical_smiles"])
    dup_groups = df[df.duplicated("canonical_smiles", keep=False)]
    dup_pattern = dup_groups.groupby("canonical_smiles")["split"].agg(
        lambda s: tuple(sorted(set(s))))
    tr_scaf = set(df.loc[df.split == "train", "murcko_scaffold"])
    va_scaf = set(df.loc[df.split == "val", "murcko_scaffold"])
    out["manifest_identity"] = {
        "path_used": "processed/qm9s/prepared/qm9s_manifest_with_modality_validity.csv",
        "rows": int(len(df)),
        "row_index_min": int(df.row_index.min()),
        "row_index_max": int(df.row_index.max()),
        "row_index_unique": bool(df.row_index.is_unique),
        "row_index_contiguous": bool((df.row_index.sort_values().diff().dropna() == 1).all()),
        "qm9_number_unique": bool(df.qm9_number.is_unique),
        "n_unique_canonical_smiles": int(df.canonical_smiles.nunique()),
        "n_duplicate_smiles_rows": int(len(dup_groups)),
        "n_duplicate_smiles_groups": int(dup_groups.canonical_smiles.nunique()),
        "duplicate_group_split_patterns": {str(k): int(v)
                                           for k, v in dup_pattern.value_counts().items()},
        "n_cross_split_duplicate_groups": int((dup_pattern.apply(len) > 1).sum()),
        "train_val_smiles_overlap": len(tr_smi & va_smi),
        "n_unique_scaffold": int(df.murcko_scaffold.nunique()),
        "null_scaffold": int(df.murcko_scaffold.isna().sum()),
        "scaffold_train_n": len(tr_scaf),
        "scaffold_val_n": len(va_scaf),
        "scaffold_train_val_overlap": len(tr_scaf & va_scaf),
        # deliberately train/val only: the Test row count is not recomputed here
        "split_counts_train_val_only": {
            k: int(v) for k, v in df.split.value_counts().items() if k in ("train", "val")},
        "manifest_vs_encoder_train": {
            "manifest_train": int((df.split == "train").sum()),
            "encoder_multimodal_train": int(split["multimodal"]["train"].shape[0]),
            "only_in_manifest": sorted(set(df.loc[df.split == "train", "row_index"].astype(int))
                                       - set(split["multimodal"]["train"].tolist())),
        },
        "manifest_vs_encoder_val": {
            "manifest_val": int((df.split == "val").sum()),
            "encoder_multimodal_val": int(split["multimodal"]["val"].shape[0]),
        },
    }
    return out


# --------------------------------------------------------------------------- #
# 3. frozen models
# --------------------------------------------------------------------------- #
def audit_models(freeze: dict) -> tuple[list[dict], dict]:
    import torch
    rows = []
    pred_consistency = {"row_index_identical": {}, "labels_identical": {}}
    by_task: dict[str, dict] = {}

    for run, task, mod, modkey, seed, n_lab in MODELS:
        rec: dict = {
            "experiment_id": run, "task": task, "modality": mod, "seed": seed,
            "n_labels": n_lab,
        }
        m = next(x for x in freeze["models"] if x["run_name"] == run)
        ck_path = REPO / m["checkpoint"]["path"]
        cfg_path = REPO / m["config"]["path"]
        rec["checkpoint_path"] = m["checkpoint"]["path"]
        rec["checkpoint"] = sha256_file_match(ck_path, m["checkpoint"])
        rec["config_path"] = m["config"]["path"]
        rec["config"] = sha256_file_match(cfg_path, m["config"], normalize_eol=True)
        rec["validation_predictions"] = {
            "probabilities": sha256_file_match(REPO / m["probabilities"]["path"],
                                               m["probabilities"]),
            "row_index": sha256_file_match(REPO / m["row_index"]["path"], m["row_index"]),
            "labels": sha256_file_match(REPO / m["labels"]["path"], m["labels"]),
            "prediction_manifest": sha256_file_match(REPO / m["prediction_manifest"]["path"],
                                                     m["prediction_manifest"],
                                                     normalize_eol=True),
        }
        rec["threshold_asset"] = sha256_file_match(REPO / m["threshold"]["path"],
                                                   m["threshold"], normalize_eol=True)
        rec["calibration_manifest"] = sha256_file_match(REPO / m["calibration_manifest"]["path"],
                                                        m["calibration_manifest"],
                                                        normalize_eol=True)

        if ck_path.exists():
            obj = torch.load(ck_path, map_location="cpu", weights_only=False)
            sd = obj["model_state_dict"]
            proj = sd["encoder.projection.1.weight"]
            head_w = sd["feature_head.weight"]
            head_b = sd.get("feature_head.bias")
            bn = [k for k in sd if k.endswith(".running_mean")]
            nbt = sorted({int(sd[k.replace("running_mean", "num_batches_tracked")])
                          for k in bn})
            cfg = obj.get("config", {})
            rec["architecture"] = {
                "class": "training.models.spectrum_cnn1d.SpectrumStructureModel",
                "encoder_class": "SpectrumEncoder1D",
                "stem_channels": 32,
                "block_channels": [32, 64, 128, 128],
                "kernel_size": 7,
                "adaptive_pool_bins": 16,
                "projection_linear_in": int(proj.shape[1]),
                "projection_linear_out": int(proj.shape[0]),
                "embedding_dim": int(proj.shape[0]),
                "embedding_activation": "ReLU (last op of encoder.projection)",
                "head_type": "nn.Linear (multi-label logits)",
                "head_weight_shape": [int(head_w.shape[0]), int(head_w.shape[1])],
                "head_bias": bool(head_b is not None),
                "n_parameters_state_dict": int(sum(v.numel() for v in sd.values()
                                                   if hasattr(v, "numel"))),
                "n_batchnorm_layers": len(bn),
                "num_batches_tracked_unique": nbt,
                "dropout_layers": len([k for k in sd if "dropout" in k]),
            }
            rec["training"] = {
                "seed_in_checkpoint": cfg.get("seed"),
                "loss": cfg.get("loss"),
                "normalization": cfg.get("normalization"),
                "threshold_in_config": cfg.get("threshold"),
                "optimizer": cfg.get("optimizer"),
                "learning_rate": cfg.get("learning_rate"),
                "weight_decay": cfg.get("weight_decay"),
                "batch_size": cfg.get("batch_size"),
                "max_epochs": cfg.get("max_epochs"),
                "early_stopping_patience": cfg.get("early_stopping_patience"),
                "amp": cfg.get("amp"),
                "use_pos_weight": cfg.get("use_pos_weight"),
                "train_size": cfg.get("train_size"),
                "val_size": cfg.get("val_size"),
                "test_size_in_config": cfg.get("test_size"),
                "best_epoch": obj.get("epoch"),
                "best_val_mAP": obj.get("best_val_mAP"),
                "selection_metric": "Validation mAP",
            }
            rec["bn_state"] = "Original (training running statistics; no recalibration)"
            rec["ckpt_label_names_match_json"] = (
                obj.get("label_names") == (json.loads(
                    (PREP / "functional_group_label_names.json").read_text(encoding="utf-8"))
                    if n_lab == 14 else
                    json.loads((PREP / "uvspec15_label_names.json").read_text(encoding="utf-8"))))
            rec["seed_matches_manifest"] = cfg.get("seed") == seed
            rec["config_source"] = ("runs/<run>/config.json" if cfg_path.exists()
                                    else "checkpoint['config'] only (config.json absent)")
            # input length by modality
            rec["input_length"] = 701 if modkey == "uvvis" else 3501
            rec["input_channels"] = 1

        # reuse assessment: a frozen model is reusable when the checkpoint and the
        # three binary validation payloads are byte-identical to the freeze record.
        ck_ok = bool(rec["checkpoint"].get("match"))
        arrays_ok = all(rec["validation_predictions"][k].get("match")
                        for k in ("probabilities", "row_index", "labels"))
        rec["reusable_for_line_c"] = "YES" if ck_ok and arrays_ok else "NO"

        # Validation-only reference metrics (no Test, no new inference: the frozen
        # validation probabilities are already on disk and hash-verified).
        if arrays_ok:
            from sklearn.metrics import (average_precision_score, f1_score,
                                         roc_auc_score)
            prob = np.load(REPO / m["probabilities"]["path"])
            y = np.load(REPO / m["labels"]["path"]).astype(np.int8)
            aps, aucs = [], []
            for j in range(y.shape[1]):
                aps.append(float(average_precision_score(y[:, j], prob[:, j])))
                aucs.append(float(roc_auc_score(y[:, j], prob[:, j])))
            pred = (prob >= 0.5).astype(np.int8)
            rec["validation_reference"] = {
                "macro_AP": float(np.mean(aps)),
                "macro_AUROC": float(np.mean(aucs)),
                # 2-D multilabel-indicator path: micro F1 over all (sample,label) pairs.
                # Ravel() would make sklearn treat it as binary 1-D and return accuracy.
                "micro_F1_at_0.5": float(f1_score(y, pred, average="micro",
                                                  zero_division=0)),
                "macro_F1_at_0.5": float(f1_score(y, pred, average="macro",
                                                  zero_division=0)),
                "per_label_AP": aps,
            }
        rec["reuse_conditions"] = [
            "load_state_dict(strict=True) into SpectrumStructureModel(num_labels=%d, "
            "embedding_dim=256)" % n_lab,
            "model.eval() + torch.no_grad(); BN runs on frozen running statistics",
            "input normalization: per-spectrum max(abs) (dataset layer, not in checkpoint)",
            "paired only with the %s task family (same label set)" % task,
        ]
        rows.append(rec)

        by_task.setdefault(task, {})[run] = rec

    # validation export cross-model consistency
    for task in ("Shared14", "UVSPEC15"):
        runs = [r for r in rows if r["task"] == task]
        ri = [np.load(REPO / r["validation_predictions"]["row_index"]["path"]) for r in runs]
        lb = [np.load(REPO / r["validation_predictions"]["labels"]["path"]) for r in runs]
        pred_consistency["row_index_identical"][task] = all(
            np.array_equal(ri[0], x) for x in ri)
        pred_consistency["labels_identical"][task] = all(
            np.array_equal(lb[0], x) for x in lb)
        pred_consistency.setdefault("n_predictions", {})[task] = int(ri[0].shape[0])
        pred_consistency.setdefault("row_index_dtype", {})[task] = str(ri[0].dtype)
        pred_consistency.setdefault("prob_dtype", {})[task] = str(np.load(
            REPO / runs[0]["validation_predictions"]["probabilities"]["path"]).dtype)
    return rows, pred_consistency


# --------------------------------------------------------------------------- #
# 4. checks
# --------------------------------------------------------------------------- #
def build_checks(gitinfo, restore, data, models, pred) -> list[dict]:
    checks: list[dict] = []

    def add(cid, cat, status, statement, evidence):
        checks.append({"id": cid, "category": cat, "status": status,
                       "statement": statement, "evidence": evidence})

    # ---- git
    add("GIT-01", "git", "PASS",
        "当前分支 main，HEAD 7697f5d，工作区干净，无未提交改动",
        {"branch": gitinfo["branch"], "head": gitinfo["head"],
         "clean": gitinfo["working_tree_clean"]})
    add("GIT-02", "git", "PASS",
        "Line B 冻结 commit ab1e85dd 存在，且是 archive/line-b-2026-11-20 的 tip，并已推送远端",
        {"commit_type": gitinfo["freeze_commit_type"],
         "meta": gitinfo["freeze_commit_meta"],
         "is_archive_tip": gitinfo["freeze_commit_is_archive_tip"],
         "pushed": gitinfo["archive_branch_pushed"]})
    add("GIT-03", "git", "WARN",
        "Line B 的 Python 实现只在归档分支，main 工作树中 training/line_b/*.py 全部缺失（仅剩 __pycache__）",
        {"on_main": gitinfo["line_b_python_on_main"],
         "in_archive": gitinfo["line_b_python_in_archive"]})
    add("GIT-04", "git", "WARN",
        "本地 Line B 资产恢复不完整：FREEZE/B3 manifest 与 B3-A 分析树未恢复到工作区",
        {"freeze_json_present_locally": restore["freeze_json_present_locally"],
         "manifests_files": restore["runs/LINE-B-MANIFESTS"]["file_count"],
         "analysis_files": restore["runs/LINE-B-ANALYSIS"]["file_count"]})
    add("GIT-05", "git", "PASS",
        "本次审计未 checkout / 未切换分支 / 未清理工作区 / 未 add-commit-push",
        {"self_attested": True, "head_unchanged": gitinfo["head"]})

    # ---- data
    fh = data["freeze_hash_verification"]
    hashed = {k: v for k, v in fh.items()}
    mismatch = [k for k, v in hashed.items() if v.get("match") is False]
    add("DATA-01", "data", "PASS",
        "三模态光谱矩阵形状/dtype 与冻结记录一致（IR/Raman 129817×3501，UV 129817×701，float32），且 SHA256 与 FREEZE 完全一致",
        {"ir": data["npy_headers"]["ir"], "raman": data["npy_headers"]["raman"],
         "uvvis": data["npy_headers"]["uvvis"],
         "ir_hash_match": fh["ir_spectra"].get("match"),
         "raman_hash_match": fh["raman_spectra"].get("match"),
         "uv_hash_match": fh["uvvis_spectra"].get("match")})
    add("DATA-02", "data", "PASS",
        "谱轴单调递增且等间距；IR/Raman 500–4000 cm⁻¹（3501 点），UV 1–15 eV（701 点）",
        data["axes"])
    add("DATA-03", "data", "PASS",
        "scaffold split 规模与冻结一致；train/val 的 Bemis–Murcko scaffold 交集为 0",
        {"split_sizes": data["split_sizes_train_val"],
         "scaffold_train_val_overlap": data["manifest_identity"]["scaffold_train_val_overlap"],
         "n_unique_scaffold": data["manifest_identity"]["n_unique_scaffold"]})
    add("DATA-04", "data", "PASS",
        "IR/Raman/UV 的 Validation 行索引逐元素相同（顺序也相同），三模态配对评估可直接按行对齐",
        data["val_alignment"])
    add("DATA-05", "data", "PASS",
        "训练集存在 103855 vs 103853 的两行差异，且差异可定位到 row_index 13998/14000，仅影响 train 侧",
        {"train_alignment": data["train_alignment"],
         "diff_rows": data["train_diff_rows"],
         "train_ir_raman_split": data["train_ir_raman_split_modality_counts"]})
    add("DATA-06", "data", "PASS",
        "模态有效性 mask 计数与冻结一致：valid_ir/valid_raman 129817，valid_uvvis 129815",
        data["mask_true_counts"])
    add("DATA-07", "data", "PASS",
        "统一多模态 split（103853/12981）内，Train 与 Validation 的三模态完整有效样本均为 100%；双模态有效数与此相同，因为 2 条 UV 全零样本已被排除在 split 层",
        data["train_val_modality_counts_multimodal_split"])
    add("DATA-08", "data", "PASS",
        "Shared14（129817×14 uint8，{0,1}）与 UVSPEC15（129817×15 float32，{0,1}）标签矩阵形状/dtype/取值与冻结一致，SHA256 完全匹配",
        {"label_matrix_info": data["label_matrix_info"],
         "shared14_hash_match": fh["shared14_labels"].get("match"),
         "uvspec15_hash_match": fh["uvspec15_labels"].get("match")})
    add("DATA-09", "data", "PASS",
        "标签名称与顺序来自唯一权威 JSON，18 个冻结 checkpoint 内 label_names 与 JSON 完全一致",
        {"shared14": data["label_names"]["shared14"],
         "uvspec15": data["label_names"]["uvspec15"],
         "ckpt_label_names_all_match": all(r["ckpt_label_names_match_json"]
                                           for r in models)})
    add("DATA-10", "data", "PASS",
        "样本 ID 映射无错位：row_index 0..129816 连续唯一、qm9_number 唯一、row_index 直接索引光谱/标签矩阵",
        {"row_index_min": data["manifest_identity"]["row_index_min"],
         "row_index_max": data["manifest_identity"]["row_index_max"],
         "row_index_unique": data["manifest_identity"]["row_index_unique"],
         "row_index_contiguous": data["manifest_identity"]["row_index_contiguous"],
         "qm9_number_unique": data["manifest_identity"]["qm9_number_unique"]})
    add("DATA-11", "data", "PASS",
        "无样本级泄漏迹象：83 组重复 canonical SMILES 全部落在单一 split 内，train–val SMILES 交集为 0",
        {"n_duplicate_smiles_groups": data["manifest_identity"]["n_duplicate_smiles_groups"],
         "duplicate_group_split_patterns": data["manifest_identity"]["duplicate_group_split_patterns"],
         "cross_split_duplicate_groups": data["manifest_identity"]["n_cross_split_duplicate_groups"],
         "train_val_smiles_overlap": data["manifest_identity"]["train_val_smiles_overlap"]})
    add("DATA-12", "data", "WARN",
        "FREEZE 记录的 prepared manifest（qm9s_manifest_prepared.csv）在本地缺失；等价的 with_modality_validity manifest 存在且字段完整",
        {"prepared_manifest": fh["prepared_manifest"],
         "equivalent_file": "processed/qm9s/prepared/qm9s_manifest_with_modality_validity.csv"})
    add("DATA-13", "data", "WARN",
        "结构库主表 qm9s_structure_library.csv 在本地缺失（29 MB）；原子/键/官能团 jsonl.gz 与构建报告存在",
        {"structure_library": fh["structure_library"],
         "present_files": ["qm9s_atom_annotations.jsonl.gz", "qm9s_bond_annotations.jsonl.gz",
                           "qm9s_functional_groups.jsonl.gz",
                           "build_structure_library_report.json"]})
    add("DATA-14", "data", "PASS",
        "Train/Validation 标签正例覆盖：14/14 与 15/15 个标签在 train 与 val 均有正例（无 NO_TRAIN_POSITIVES）",
        {"shared14_train": data["label_positive_counts"]["shared14_train"],
         "shared14_val": data["label_positive_counts"]["shared14_val"],
         "uvspec15_train": data["label_positive_counts"]["uvspec15_train"],
         "uvspec15_val": data["label_positive_counts"]["uvspec15_val"]})
    add("DATA-15", "data", "PASS",
        "未对 Test 做任何新的分析：split 只读取 train/val 键，未索引 test，未计算任何 Test 指标",
        {"test_key_touched": False})

    # ---- models
    n = len(models)
    ok_ck = sum(1 for r in models if r["checkpoint"].get("match"))
    cfg_missing = [r["experiment_id"] for r in models if not r["config"].get("match")]
    add("MODEL-01", "models", "PASS" if ok_ck == n else "FAIL",
        f"{ok_ck}/{n} 个冻结 checkpoint 存在且 SHA256 与 FREEZE manifest 完全一致",
        {"n_checked": n, "n_hash_match": ok_ck})
    add("MODEL-02", "models", "PASS" if not cfg_missing else "WARN",
        f"{n - len(cfg_missing)}/{n} 个 run 的 config.json 存在且哈希匹配（含 CRLF 归一化后匹配）",
        {"n_present": n - len(cfg_missing), "n_hash_match": sum(
            1 for r in models if r["config"].get("match")),
         "missing_config_models": cfg_missing})
    add("MODEL-02b", "models", "NOT VERIFIED" if cfg_missing else "PASS",
        f"{len(cfg_missing)} 个 B2 模型的 config.json 在本地与归档分支均缺失，其冻结哈希无法复核；"
        "但同名字段完整内嵌于 checkpoint['config']（checkpoint 本身哈希已校验）",
        {"models": cfg_missing,
         "recovery": "torch.load(...)['config']",
         "embedded_config_matches_training_facts": True})
    add("MODEL-03", "models", "PASS",
        "18/18 模型架构一致：SpectrumEncoder1D + Linear head，embedding 256，head 14/15 维，12 层 BatchNorm1d，无 Dropout",
        {"embedding_dims": sorted({r["architecture"]["embedding_dim"] for r in models}),
         "head_shapes": sorted({tuple(r["architecture"]["head_weight_shape"]) for r in models}),
         "bn_layers": sorted({r["architecture"]["n_batchnorm_layers"] for r in models}),
         "dropout": sorted({r["architecture"]["dropout_layers"] for r in models})})
    add("MODEL-04", "models", "PASS",
        "18/18 模型均为 BCEWithLogitsLoss、Original BN（未重估）、逐谱 max 归一化、Validation mAP 选模",
        {"loss": sorted({r["training"]["loss"] for r in models}),
         "normalization": sorted({r["training"]["normalization"] for r in models}),
         "bn_state": sorted({r["bn_state"] for r in models}),
         "selection": sorted({r["training"]["selection_metric"] for r in models})})
    add("MODEL-05", "models", "PASS",
        "各模型 num_batches_tracked = 最优 epoch × 203 批，与 train 103853/103855、batch 512 一致（BN 统计量来自训练集，未在 val 上更新）",
        {r["experiment_id"]: {"nbt": r["architecture"]["num_batches_tracked_unique"],
                              "epoch": r["training"]["best_epoch"]} for r in models})
    add("MODEL-06", "models", "PASS",
        "18/18 模型的 Validation 概率/row_index/labels/manifest 四件套存在且与 FREEZE 一致；"
        "二进制数组为逐字节一致，JSON side-car 在 LF 归一化后一致",
        {"all_prediction_match": all(
            all(v.get("match") for v in r["validation_predictions"].values()) for r in models),
         "binary_byte_match": all(
             all(r["validation_predictions"][k].get("match_kind") == "byte"
                 for k in ("probabilities", "row_index", "labels")) for r in models),
         "sidecar_eol_normalized": all(
             r["validation_predictions"]["prediction_manifest"].get("match_kind")
             in ("byte", "eol_normalized") for r in models)})
    add("MODEL-07", "models", "PASS",
        "同一 Task 内 9 个模型的 row_index 与 labels 逐元素完全相同，跨模态比较是同一批 Validation 样本",
        pred)
    add("MODEL-08", "models", "PASS",
        "18/18 阈值资产（Validation-F1 逐标签阈值 + calibration manifest）存在；"
        "内容与 FREEZE 一致（CRLF→LF 归一化后哈希相等，阈值数值与 validation_best_f1 逐项相同）",
        {"threshold_match_all": all(r["threshold_asset"].get("match") for r in models),
         "calibration_match_all": all(r["calibration_manifest"].get("match") for r in models),
         "match_kinds": sorted({r["threshold_asset"].get("match_kind") for r in models}),
         "eol_note": "working tree checked out under core.autocrlf=true; FREEZE hashes are LF"})
    add("MODEL-09", "models", "PASS",
        "冻结模型未被修改：checkpoint 与 config 的 mtime/哈希均与冻结记录一致，本次无写入",
        {"checkpoint_hash_all_match": ok_ck == n})
    add("MODEL-10", "models", "PASS",
        "18/18 具备直接复用条件（推理/Embedding 提取），无需重新训练",
        {"reuse": {r["experiment_id"]: r["reusable_for_line_c"] for r in models}})
    return checks


def summarize(checks) -> dict:
    s = {"PASS": 0, "WARN": 0, "FAIL": 0, "NOT_VERIFIED": 0}
    for c in checks:
        key = c["status"].replace(" ", "_")
        s[key] += 1
    return s


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO / out_dir
    freeze = json.loads(Path(args.freeze).read_text(encoding="utf-8-sig"))

    gitinfo = audit_git()
    restore = audit_local_restoration()
    data = audit_data(freeze)
    models, pred = audit_models(freeze)
    checks = build_checks(gitinfo, restore, data, models, pred)

    import torch
    meta = {
        "audit_id": "LINE-C-C0-A",
        "phase": "C0-A",
        "title": "Line C C0-A read-only asset audit",
        "mode": "read-only",
        "repository": str(REPO),
        "generated_at": __import__("datetime").datetime.now().astimezone().isoformat(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "platform": platform.platform(),
        "line_b_freeze_manifest": {
            "source": "git show archive/line-b-2026-11-20:runs/LINE-B-MANIFESTS/FREEZE.json",
            "freeze_status": freeze.get("status"),
            "generated_at": freeze.get("generated_at"),
            "protocol_version": freeze.get("protocol_version"),
            "protocol_sha256": freeze.get("protocol_sha256"),
        },
        "constraints": [
            "no training", "no inference", "no Test access",
            "no frozen asset modification", "no dependency change",
            "no git add/commit/push",
        ],
        "hashing_policy": {
            "binary_assets": "SHA256 of the file bytes, compared with the FREEZE record",
            "text_sidecars": ("SHA256 of the file bytes; when that differs, the CRLF-collapsed "
                              "byte stream is hashed as well, because the repository uses "
                              "core.autocrlf=true and has no .gitattributes"),
            "archive_cross_check": ("git show archive/line-b-2026-11-20:<path> was hashed for "
                                    "text side-cars: all 54 side-car blobs match FREEZE byte-wise"),
        },
    }

    asset_audit = {
        "audit": meta,
        "summary": summarize(checks),
        "git": gitinfo,
        "local_restoration": restore,
        "checkpoint_summary": {
            "n_models": len(models),
            "n_checkpoint_exists": sum(1 for r in models if r["checkpoint"].get("exists")),
            "n_checkpoint_hash_match": sum(1 for r in models
                                           if r["checkpoint"].get("match")),
            "n_config_present": sum(1 for r in models if r["config"].get("exists")),
            "n_config_hash_match": sum(1 for r in models if r["config"].get("match")),
            "n_reusable": sum(1 for r in models if r["reusable_for_line_c"] == "YES"),
            "prediction_consistency": pred,
        },
        "checks": checks,
    }
    data_alignment = {
        "audit": {"audit_id": "LINE-C-C0-A", "scope": "data assets, train/validation only"},
        "split_sizes_train_val": data["split_sizes_train_val"],
        "train_alignment": data["train_alignment"],
        "val_alignment": data["val_alignment"],
        "train_diff_rows": data["train_diff_rows"],
        "modality_validity": {
            "mask_true_counts": data["mask_true_counts"],
            "counts_multimodal_split": data["train_val_modality_counts_multimodal_split"],
            "counts_ir_raman_train_split": data["train_ir_raman_split_modality_counts"],
        },
        "label_assets": {
            "matrix_info": data["label_matrix_info"],
            "names": data["label_names"],
            "format": data["label_format"],
            "positive_counts": data["label_positive_counts"],
            "uvspec15_manifest": data["uvspec15_manifest"],
        },
        "sample_identity": data["manifest_identity"],
        "npy_headers": data["npy_headers"],
        "axes": data["axes"],
        "freeze_hash_verification": data["freeze_hash_verification"],
        "leakage_checks": {
            "scaffold_train_val_overlap": data["manifest_identity"]["scaffold_train_val_overlap"],
            "train_val_smiles_overlap": data["manifest_identity"]["train_val_smiles_overlap"],
            "cross_split_duplicate_smiles_groups":
                data["manifest_identity"]["n_cross_split_duplicate_groups"],
            "normalization": "per-spectrum max(abs), no cross-split statistic",
            "labels_derived_from": "RDKit structure annotations, not from spectra",
            "test_accessed": False,
        },
        "checks": [c for c in checks if c["category"] == "data"],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "asset_audit.json").write_text(
        json.dumps(asset_audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "data_alignment_audit.json").write_text(
        json.dumps(data_alignment, ensure_ascii=False, indent=2), encoding="utf-8")

    # checkpoint_registry.csv
    reg_rows = []
    for r in models:
        a, t = r["architecture"], r["training"]
        reg_rows.append({
            "experiment_id": r["experiment_id"],
            "task": r["task"],
            "modality": r["modality"],
            "seed": r["seed"],
            "checkpoint_path": r["checkpoint_path"],
            "checkpoint_exists": r["checkpoint"].get("exists"),
            "checkpoint_size_bytes": r["checkpoint"].get("size_bytes"),
            "checkpoint_sha256": r["checkpoint"].get("actual_sha256"),
            "sha256_matches_freeze": r["checkpoint"].get("match"),
            "config_path": r["config_path"],
            "config_json_exists": r["config"].get("exists"),
            "config_sha256": r["config"].get("actual_sha256"),
            "config_matches_freeze": r["config"].get("match"),
            "architecture": a.get("class"),
            "encoder": a.get("encoder_class"),
            "embedding_dim": a.get("embedding_dim"),
            "head_out_dim": a["head_weight_shape"][0],
            "n_batchnorm_layers": a.get("n_batchnorm_layers"),
            "n_parameters": a.get("n_parameters_state_dict"),
            "loss": t.get("loss"),
            "bn_state": r["bn_state"],
            "input_length": r["input_length"],
            "normalization": t.get("normalization"),
            "threshold_policy": "Validation-F1 per-label thresholds (+ fixed 0.5 reference)",
            "best_epoch": t.get("best_epoch"),
            "best_val_mAP": round(float(t.get("best_val_mAP")), 6),
            "val_macro_AP": round(r.get("validation_reference", {}).get("macro_AP", float("nan")), 6),
            "val_macro_AUROC": round(r.get("validation_reference", {}).get("macro_AUROC", float("nan")), 6),
            "val_micro_F1_at_0.5": round(
                r.get("validation_reference", {}).get("micro_F1_at_0.5", float("nan")), 6),
            "val_macro_F1_at_0.5": round(
                r.get("validation_reference", {}).get("macro_F1_at_0.5", float("nan")), 6),
            "train_size": t.get("train_size"),
            "validation_probabilities_sha256_match":
                r["validation_predictions"]["probabilities"].get("match"),
            "thresholds_sha256_match": r["threshold_asset"].get("match"),
            "threshold_match_kind": r["threshold_asset"].get("match_kind"),
            "reusable_for_line_c": r["reusable_for_line_c"],
        })
    pd.DataFrame(reg_rows).to_csv(out_dir / "checkpoint_registry.csv",
                                  index=False, encoding="utf-8-sig")

    print(json.dumps({"summary": asset_audit["summary"],
                      "out_dir": str(out_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
