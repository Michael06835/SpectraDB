"""C8 候选冻结 R3：绑定最终管线与全部回归证据。"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

R = Path(r"E:\Projects\曦源计划\数据\SpectraDB")
OUT = R / "runs" / "LINE-C-C7-FREEZE-CANDIDATE-R3"
AN = R / "runs" / "LINE-C-C8-PRE-R2"
V1 = R / "runs" / "LINE-C-C7-VERIFY-R1"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    r2 = json.loads((R / "runs/LINE-C-C7-FREEZE-CANDIDATE-R2/FREEZE_CANDIDATE.json")
                    .read_text(encoding="utf-8"))
    reg = list(csv.DictReader(open(V1 / "c8_threshold_registry.csv", encoding="utf-8")))
    c8_ids = [r["experiment_id"] for r in reg]
    vo = [r["experiment_id"] for r in csv.DictReader(
        open(R / "runs/LINE-C-C7-ANALYSIS/c7_validation_only_inventory.csv", encoding="utf-8"))]
    m = {"schema": "line-c/c7/freeze-candidate-r3/v1",
         "status": "CANDIDATE_PENDING_INDEPENDENT_REVIEW",
         "created_at": datetime.now().astimezone().isoformat(),
         "supersedes": "runs/LINE-C-C7-FREEZE-CANDIDATE-R2/FREEZE_CANDIDATE.json",
         "note": "绑定最终可执行 C8 管线与全部回归；不写正式 FROZEN"}
    m["protocol"] = r2["protocol"]
    m["line_b_freeze"] = r2["line_b_freeze"]
    m["models"] = [{"experiment_id": x["experiment_id"], "checkpoint_path": x["checkpoint_path"],
                    "checkpoint_sha256": x["checkpoint_sha256"],
                    "config_sha256": x.get("config_sha256"),
                    "trainable_params": x["trainable_params"],
                    "historical_thresholds_sha256": x.get("thresholds_sha256")}
                   for x in r2["models"]]
    m["c8_evaluation_inventory"] = {"n": 180, "ids": c8_ids,
                                    "sha256": sha(V1 / "c8_threshold_registry.csv")}
    m["validation_only_inventory"] = {"n": 12, "ids": vo,
                                      "sha256": sha(R / "runs/LINE-C-C7-ANALYSIS/"
                                                    "c7_validation_only_inventory.csv")}
    m["thresholds"] = {"registry": "runs/LINE-C-C7-VERIFY-R1/c8_threshold_registry.csv",
                       "registry_sha256": sha(V1 / "c8_threshold_registry.csv"),
                       "provenance": "runs/LINE-C-C8-PRE-R1/model_threshold_provenance.csv",
                       "provenance_sha256": sha(R / "runs/LINE-C-C8-PRE-R1/model_threshold_provenance.csv"),
                       "authority": "evaluation registry only; historical training thresholds "
                                    "retained for provenance",
                       "line_b_lf_verified": True}
    m["data_dependencies"] = dict(r2["data_dependencies"])
    m["data_dependencies"]["multimodal_complete_split"] = {
        "path": "processed/qm9s/prepared/multimodal_complete_scaffold_split.npz",
        "sha256": sha(R / "processed/qm9s/prepared/multimodal_complete_scaffold_split.npz")}
    m["data_dependencies"]["train_diag_supplement"] = {
        "path": "runs/LINE-C-C8-PRE-R1/c2_train_diagnostic_supplement.csv",
        "sha256": sha(R / "runs/LINE-C-C8-PRE-R1/c2_train_diagnostic_supplement.csv")}
    m["code"] = {"sha256": {f: sha(R / f) for f in [
        "training/line_c/c8_runner.py", "training/line_c/c8_pipeline.py",
        "training/line_c/condition_loader.py", "training/line_c/validation_stats.py",
        "training/line_c/models/fusion.py", "training/line_c/metrics.py",
        "training/models/spectrum_cnn1d.py"]},
        "entry": "python training/line_c/c8_runner.py run-test --freeze ... "
                 "--approval ... --out-dir ...",
        "historical_training_entrypoint_status": "unknown",
        "shuffle_history_status": "reconstructed"}
    m["regression"] = {p.name: sha(p) for p in [
        AN / "validation-run/conditions_metrics.json",
        AN / "validation-run/families.json",
        AN / "validation-run/run_manifest.json",
        AN / "permuted_cpu_repro.json",
        AN / "test_refusal.json"]}
    m["resume_policy"] = {"exclusive_output_dir": True, "completed_conditions_rerun": False,
                          "test_retry_after_failure": "forbidden without human approval"}
    m["known_limitations"] = r2["known_limitations"] + [
        "Test 未访问；Test 首次访问需正式 FROZEN + 结构化批准凭证"]
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "FREEZE_CANDIDATE.json"
    if p.exists():
        raise SystemExit("exists")
    with open(p, "xb") as f:
        f.write(json.dumps(m, ensure_ascii=False, indent=2).encode("utf-8"))
    print(json.dumps({"status": m["status"], "models": len(m["models"]),
                      "c8": m["c8_evaluation_inventory"]["n"],
                      "code": len(m["code"]["sha256"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
