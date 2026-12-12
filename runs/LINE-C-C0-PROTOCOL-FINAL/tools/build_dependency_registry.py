"""Line C · C0-B-R2：生成完整冻结依赖链 experiment_dependency_registry.json。

登记 11 类依赖（协议产物 / 工具 / C0-A 审计 / Line B FREEZE / 18 个 checkpoint /
manifest / 派生配置 / 标签 / 光谱-划分-mask / EOL 规则 / Draft.1 不可变）。

写前断言不存在，不覆盖。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DRAFT1 = REPO / "runs" / "LINE-C-C0-PROTOCOL"
DRAFT2 = REPO / "runs" / "LINE-C-C0-PROTOCOL-R2"
R0 = REPO / "runs" / "LINE-C-C0-AUDIT"

PROTOCOL_ARTIFACTS = [
    "line_c_protocol_v1.0_DRAFT.md",
    "experiment_matrix.csv",
    "hypothesis_registry.json",
    "statistical_analysis_plan.md",
    "c1_acceptance_checklist.md",
    "asset_resolution_report.md",
    "c0_a_correction_report.md",
    "architecture_specification.md",
    "test_boundary_statement_v2.json",
    "draft1_to_draft2_diff.md",
    "final_errata.md",
]
TOOLS = ["build_experiment_matrix.py", "protocol_preflight.py", "negative_tests.py",
         "build_dependency_registry.py"]
C0A = [
    "runs/LINE-C-C0-AUDIT-R1/asset_audit_r1.json",
    "runs/LINE-C-C0-AUDIT-R1/checkpoint_registry_r1.csv",
    "runs/LINE-C-C0-AUDIT-R1/data_alignment_audit_r1.json",
    "runs/LINE-C-C0-AUDIT-R1/self_test_report.json",
    "runs/LINE-C-C0-AUDIT-R1/test_boundary_statement.json",
    "runs/LINE-C-C0-AUDIT-R1/archive_extraction.json",
    "runs/LINE-C-C0-AUDIT-R1/archive_text_hash_convention.json",
    "runs/LINE-C-C0-AUDIT-R1/derived_configs_manifest.json",
    "runs/LINE-C-C0-AUDIT-R1/tools/audit_line_c_c0_r1.py",
    "runs/LINE-C-C0-AUDIT-R1/tools/check_archive_text_hash_convention.py",
]
LABELS = [
    "processed/qm9s/prepared/functional_group_labels.npy",
    "processed/qm9s/prepared/functional_group_label_names.json",
    "processed/qm9s/prepared/uvspec15_labels.npy",
    "processed/qm9s/prepared/uvspec15_label_names.json",
    "processed/qm9s/prepared/uvspec15_label_manifest.json",
]
SPECTRA = [
    "processed/qm9s/prepared/ir_float32.npy",
    "processed/qm9s/prepared/raman_float32.npy",
    "processed/qm9s/prepared/uvvis_float32.npy",
    "processed/qm9s/prepared/multimodal_complete_scaffold_split.npz",
    "processed/qm9s/prepared/modality_valid_masks.npz",
]
MANIFESTS = [
    "processed/qm9s/prepared/qm9s_manifest_with_modality_validity.csv",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def entry(rel: str) -> dict:
    p = REPO / rel
    return {"path": rel, "exists": p.exists(),
            "sha256": sha256(p) if p.exists() else None,
            "bytes": p.stat().st_size if p.exists() else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    d = Path(args.dir)
    if not d.is_absolute():
        d = REPO / d
    out = d / "experiment_dependency_registry.json"
    if out.exists():
        raise SystemExit(f"refusing to overwrite: {out}")

    missing = []
    protocol = []
    for name in PROTOCOL_ARTIFACTS:
        p = d / name
        if not p.exists():
            missing.append(name)
            continue
        protocol.append({"path": str(p.relative_to(REPO)).replace("\\", "/"),
                         "sha256": sha256(p), "bytes": p.stat().st_size})
    tools = []
    for name in TOOLS:
        p = d / "tools" / name
        if not p.exists():
            missing.append(f"tools/{name}")
            continue
        tools.append({"path": str(p.relative_to(REPO)).replace("\\", "/"),
                      "sha256": sha256(p), "bytes": p.stat().st_size})
    if missing:
        raise SystemExit(f"missing artifacts, cannot build registry: {missing}")

    # 18 checkpoints（从 R1 注册表解析）
    reg_csv = REPO / "runs" / "LINE-C-C0-AUDIT-R1" / "checkpoint_registry_r1.csv"
    checkpoints = []
    with open(reg_csv, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            checkpoints.append({
                "experiment_id": r["experiment_id"],
                "task": r["task"], "modality": r["modality"], "seed": int(r["seed"]),
                "n_labels": int(r["n_labels"]),
                "checkpoint_path": r["checkpoint_path"],
                "checkpoint_sha256": r["checkpoint_sha256"],
                "stage1_exists": r["stage1_exists"],
                "stage2_hash_match": r["stage2_hash_match"],
                "stage3_static_compatible": r["stage3_static_compatible"],
                "stage4_to_6": "DEFERRED_TO_C1",
            })
    if len(checkpoints) != 18:
        raise SystemExit(f"expected 18 checkpoints, got {len(checkpoints)}")

    # 派生配置
    dman = json.loads((REPO / "runs/LINE-C-C0-AUDIT-R1/derived_configs_manifest.json")
                      .read_text(encoding="utf-8"))
    derived = [{
        "experiment_id": e["experiment_id"],
        "derived_path": e["derived_path"],
        "derived_sha256": e["derived_sha256"],
        "source_checkpoint_path": e["source_checkpoint_path"],
        "source_checkpoint_sha256": e["source_checkpoint_sha256"],
        "historical_config_sha256": None,
        "historical_config_status": e["historical_config_status"],
        "DERIVED": True, "NOT_HISTORICAL": True,
    } for e in dman["entries"]]

    # 历史产物不可变快照
    def snapshot(root: Path) -> list[dict]:
        out = []
        for p in sorted(root.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                out.append({"path": str(p.relative_to(REPO)).replace("\\", "/"),
                            "sha256": sha256(p), "bytes": p.stat().st_size})
        return out

    draft1 = snapshot(DRAFT1)
    draft2 = snapshot(DRAFT2)
    r0 = snapshot(R0)

    registry = {
        "schema": "line-c/c0-b-r2/dependency-registry/v1",
        "protocol_version": "line-c-v1.0",
        "created_at": __import__("datetime").datetime.now().astimezone().isoformat(),
        "repo_head": __import__("subprocess").run(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO),
            capture_output=True, text=True).stdout.strip(),
        "categories": {
            "protocol_artifacts": protocol,
            "tools": tools,
            "c0a_audit": [entry(p) for p in C0A],
            "line_b_freeze": {
                "commit": "ab1e85dd0274e803bae074fc19acce47f6feb142",
                "freeze_path": "runs/LINE-B-MANIFESTS/FREEZE.json",
                "freeze_sha256":
                    "65a84959356a9a1f7a6e1d6434449f607c75a4c224a17450f3345ba25bb92a0c",
                "protocol_sha256":
                    "713fa92f5fd1f2134c1512bd2e49f689433a2158d120e41c9460ff5c287dd46a",
                "protocol_hash_eol": "crlf",
            },
            "checkpoints": checkpoints,
            "manifests": [entry(p) for p in MANIFESTS],
            "derived_configs": derived,
            "labels": [entry(p) for p in LABELS],
            "spectra_split_mask": [entry(p) for p in SPECTRA],
            "eol_hash_rules": {
                "binary_assets": "byte-level SHA256 only; CRLF normalization forbidden",
                "model_text_sidecars": {
                    "paths": "prediction_manifest / optimal_thresholds / calibration_manifest",
                    "count": 54, "hash_basis": "lf_git_blob",
                    "verification": "git show bytes; raw SHA256 must equal FREEZE",
                },
                "line_b_protocol": {
                    "path": "docs/experiments/line_b_protocol_draft.md",
                    "hash_basis": "crlf_working_tree",
                    "verification": "lf->crlf normalized SHA256 equals FREEZE protocol_sha256",
                },
                "evidence": "runs/LINE-C-C0-AUDIT-R1/archive_text_hash_convention.json",
            },
            "draft1_immutable": draft1,
            "draft2_immutable": draft2,
            "r0_immutable": r0,
        },
        "counts": {
            "n_protocol_artifacts": len(protocol),
            "n_tools": len(tools),
            "n_c0a_files": len(C0A),
            "n_checkpoints": len(checkpoints),
            "n_derived_configs": len(derived),
            "n_draft1_files": len(draft1),
            "n_draft2_files": len(draft2),
            "n_r0_files": len(r0),
        },
    }
    out.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(registry["counts"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
