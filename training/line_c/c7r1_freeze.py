"""C7 冻结候选 R1（仍为 CANDIDATE_PENDING_INDEPENDENT_REVIEW）。"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

R = Path(r"E:\Projects\曦源计划\数据\SpectraDB")
OUT = R / "runs" / "LINE-C-C7-FREEZE-CANDIDATE-R1"
AN = R / "runs" / "LINE-C-C7-VERIFY-R1"
LAB = {"Shared14": 14, "UVSPEC15": 15}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = json.loads((R / "runs/LINE-C-C7-FREEZE-CANDIDATE/FREEZE_CANDIDATE.json")
                      .read_text(encoding="utf-8"))
    manifest = {"schema": "line-c/c7/freeze-candidate-r1/v1",
                "status": "CANDIDATE_PENDING_INDEPENDENT_REVIEW",
                "created_at": datetime.now().astimezone().isoformat(),
                "supersedes": "runs/LINE-C-C7-FREEZE-CANDIDATE/FREEZE_CANDIDATE.json",
                "note": "评价完整性、阈值来源与源码冻结补正后的新版候选；不写正式 FROZEN"}
    manifest["protocol"] = base["protocol"]
    manifest["line_b_freeze"] = base["line_b_freeze"]
    manifest["models"] = base["models"]
    manifest["n_trained_conditions"] = base["n_trained_conditions"]
    manifest["c8_evaluation_inventory"] = {
        "path": "runs/LINE-C-C7-VERIFY-R1/c8_threshold_registry.csv",
        "n": 180, "sha256": sha(AN / "c8_threshold_registry.csv")}
    manifest["validation_only_inventory"] = {
        "path": "runs/LINE-C-C7-ANALYSIS/c7_validation_only_inventory.csv",
        "n": 12,
        "sha256": sha(R / "runs/LINE-C-C7-ANALYSIS/c7_validation_only_inventory.csv")}
    manifest["thresholds"] = {
        "registry": "runs/LINE-C-C7-VERIFY-R1/c8_threshold_registry.csv",
        "registry_sha256": sha(AN / "c8_threshold_registry.csv"),
        "manifest": "runs/LINE-C-C7-VERIFY-R1/c8_threshold_registry_manifest.json",
        "policies": ["C2-R1 corrected (C2 conditions)",
                     "model validation-f1 frozen file (C3–C7)",
                     "Line B frozen (best_single)",
                     "normal chem_label_gate frozen (permuted_infer / masks; no refit)"]}
    manifest["ranking"] = {
        "path": "runs/LINE-C-C7-VERIFY-R1/validation_model_ranking.csv",
        "sha256": sha(AN / "validation_model_ranking.csv"),
        "n_candidates": 114,
        "research_primary_model": "chem_label_gate (C5)",
        "best_candidate": {"Shared14": "aux_dualhead_concat λ=1.0",
                           "UVSPEC15": "aux_dualhead_concat λ=0.1"}}
    manifest["data_dependencies"] = {
        "structure_library": {"path": "processed/qm9s/structures/qm9s_structure_library.csv",
                              "sha256": sha(R / "processed/qm9s/structures/"
                                            "qm9s_structure_library.csv"),
                              "rows": 129817},
        "manifest": {"path": "processed/qm9s/prepared/"
                             "qm9s_manifest_with_modality_validity.csv",
                     "sha256": sha(R / "processed/qm9s/prepared/"
                                   "qm9s_manifest_with_modality_validity.csv")},
        "split": {"path": "processed/qm9s/prepared/scaffold_split_80_10_10.npz",
                  "sha256": sha(R / "processed/qm9s/prepared/scaffold_split_80_10_10.npz")},
        "labels": {p: sha(R / p) for p in [
            "processed/qm9s/prepared/functional_group_labels.npy",
            "processed/qm9s/prepared/uvspec15_labels.npy",
            "processed/qm9s/prepared/functional_group_label_names.json",
            "processed/qm9s/prepared/uvspec15_label_names.json"]},
        "conditions_manifest": {"path": "cache/line_c/conditions/manifest.json",
                                "sha256": sha(R / "cache/line_c/conditions/manifest.json")},
        "r_fixed": {"path": "cache/line_c/conditions/R_fixed.npy",
                    "sha256": sha(R / "cache/line_c/conditions/R_fixed.npy")},
        "scaffold_draw": {"path": "runs/LINE-C-C2-VERIFY-R1/scaffold_draw_matrix.npy",
                          "sha256": sha(R / "runs/LINE-C-C2-VERIFY-R1/"
                                        "scaffold_draw_matrix.npy")}}
    manifest["code"] = {"sha256": {f: sha(R / f) for f in [
        "training/line_c/validation_stats.py", "training/line_c/condition_loader.py",
        "training/line_c/models/fusion.py", "training/line_c/c7r1_evaluate.py",
        "training/line_c/c7r1_supplements.py", "training/line_c/c8_pre.py",
        "training/line_c/train_c7.py"]},
        "c7_snapshot": "runs/LINE-C-C7/code_snapshot/code_snapshot_manifest.json",
        "historical_training_entrypoint_status": "unknown",
        "shuffle_history_status": "reconstructed",
        "c6_entry_unknown": True}
    manifest["known_limitations"] = base["known_limitations"] + [
        "C7 训练前快照未包含 train_c7.py，历史入口不可完全验证",
        "候选状态不解锁 Test；正式 FREEZE 需独立验收与人工批准"]
    (OUT / "FREEZE_CANDIDATE.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(OUT / "freeze_candidate_inventory.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest["models"][0].keys()))
        w.writeheader(); w.writerows(manifest["models"])
    print(json.dumps({"status": manifest["status"],
                      "models": len(manifest["models"]),
                      "c8_sha": manifest["c8_evaluation_inventory"]["sha256"][:16]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
