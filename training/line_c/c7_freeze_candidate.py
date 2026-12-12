"""C7 冻结候选清单（CANDIDATE_PENDING_INDEPENDENT_REVIEW，不写正式 FREEZE）。"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c.datasets.multimodal_embedding_dataset import load_matrix_rows  # noqa: E402

R = Path(r"E:\Projects\曦源计划\数据\SpectraDB")
OUT = R / "runs" / "LINE-C-C7-FREEZE-CANDIDATE"
AN = R / "runs" / "LINE-C-C7-ANALYSIS"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    matrix = load_matrix_rows()
    trained = [r for r in matrix.values()
               if r["trained"].startswith("yes") and r["phase"] in
               ("C2", "C3", "C4", "C5", "C6", "C7")]
    # 训练 run 目录映射
    base = {"C2": "LINE-C-C2", "C3": "LINE-C-C3", "C4": "LINE-C-C4",
            "C5": "LINE-C-C5", "C6": "LINE-C-C6", "C7": "LINE-C-C7"}
    entries, missing = [], []
    for r in sorted(trained, key=lambda x: (x["phase"], x["experiment_id"])):
        d = R / "runs" / base[r["phase"]] / "runs" / r["experiment_id"]
        ck = d / "best_model.pt"
        cfg = d / "config.json"
        thr = d / "thresholds.json"
        be = d / "best_epoch.json"
        if not ck.exists():
            missing.append({"experiment_id": r["experiment_id"], "missing": "best_model.pt"})
            continue
        entries.append({
            "experiment_id": r["experiment_id"], "phase": r["phase"],
            "task": r["task"], "seed": r["seed"],
            "config": r["fusion_architecture"], "modalities": r["modalities"],
            "role": r["role"], "trainable_params": int(r["trainable_params"]),
            "checkpoint_path": str(ck.relative_to(R)), "checkpoint_sha256": sha(ck),
            "config_sha256": sha(cfg) if cfg.exists() else None,
            "thresholds_sha256": sha(thr) if thr.exists() else None,
            "best_epoch": (json.loads(be.read_text(encoding="utf-8"))["best_epoch"]
                           if be.exists() else None),
            "checkpoint_bytes": ck.stat().st_size})
    c8 = [r for r in matrix.values() if "C8_test_once" in r.get("evaluation_rule", "")]
    val_only = [r for r in matrix.values()
                if "C7_validation_only" in r.get("evaluation_rule", "")]
    manifest = {
        "schema": "line-c/c7/freeze-candidate/v1",
        "status": "CANDIDATE_PENDING_INDEPENDENT_REVIEW",
        "created_at": datetime.now().astimezone().isoformat(),
        "note": "候选清单，不是正式 FROZEN 状态；不得据此启动 C8",
        "protocol": {"freeze_json": "runs/LINE-C-C0-PROTOCOL-FINAL/FREEZE.json",
                     "freeze_sha256": sha(R / "runs/LINE-C-C0-PROTOCOL-FINAL/FREEZE.json")},
        "line_b_freeze": {"path": "runs/LINE-C-C0-AUDIT-R1/sources/runs__LINE-B-MANIFESTS__FREEZE.json",
                          "sha256": sha(R / "runs/LINE-C-C0-AUDIT-R1/sources/"
                                        "runs__LINE-B-MANIFESTS__FREEZE.json")},
        "n_trained_conditions": len(entries),
        "n_expected_trained": 144,
        "models": entries,
        "missing_trained": missing,
        "c8_evaluation_inventory": {
            "n": len(c8),
            "path": "runs/LINE-C-C7-ANALYSIS/c8_expected_evaluation_inventory.csv"},
        "validation_only_inventory": {
            "n": len(val_only),
            "path": "runs/LINE-C-C7-ANALYSIS/c7_validation_only_inventory.csv"},
        "roles": {"research_primary_model": "chem_label_gate (C5)",
                  "validation_best_performance_candidate":
                      "见 runs/LINE-C-C7-ANALYSIS/validation_model_ranking.csv"},
        "threshold_policy": {"primary": "fixed 0.5",
                             "secondary": "validation-f1 per model (frozen file)"},
        "frozen_encoders": {"desc": "Line B 18 个冻结模型 checkpoint（见 Line B FREEZE）",
                            "n": 18},
        "known_limitations": [
            "C6 历史训练入口源码不可恢复：historical_training_entrypoint_status = unknown",
            "C6 shuffle 历史无实际记录：shuffle_history_status = reconstructed",
            "容量匹配对照仅近似匹配参数量，不构成单因素因果对照",
            "全部结论为 Validation-only；C8 尚未执行"],
        "dependency_hashes": {
            "cache/line_c/conditions/manifest.json": sha(R / "cache/line_c/conditions/manifest.json"),
            "runs/LINE-C-C2-VERIFY-R1/scaffold_draw_matrix.npy": sha(
                R / "runs/LINE-C-C2-VERIFY-R1/scaffold_draw_matrix.npy"),
            "processed/qm9s/structures/qm9s_structure_library.csv": sha(
                R / "processed/qm9s/structures/qm9s_structure_library.csv"),
            "processed/qm9s/prepared/functional_group_labels.npy": sha(
                R / "processed/qm9s/prepared/functional_group_labels.npy"),
            "processed/qm9s/prepared/uvspec15_labels.npy": sha(
                R / "processed/qm9s/prepared/uvspec15_labels.npy")},
        "code": {"sha256": {f: sha(R / f) for f in [
            "training/line_c/validation_stats.py", "training/line_c/condition_loader.py",
            "training/line_c/models/fusion.py", "training/line_c/train_c7.py",
            "training/line_c/c7_mask_interventions.py", "training/line_c/c7_analysis.py"]}},
    }
    (OUT / "FREEZE_CANDIDATE.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(OUT / "freeze_candidate_inventory.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(entries[0].keys()))
        w.writeheader(); w.writerows(entries)
    print(json.dumps({"status": manifest["status"], "n_trained": len(entries),
                      "missing": len(missing), "c8": len(c8),
                      "val_only": len(val_only)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
