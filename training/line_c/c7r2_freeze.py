"""C8 候选冻结 R2（绑定真实执行管线与回归资产）。"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

R = Path(r"E:\Projects\曦源计划\数据\SpectraDB")
OUT = R / "runs" / "LINE-C-C7-FREEZE-CANDIDATE-R2"
AN = R / "runs" / "LINE-C-C8-PRE-R1"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    r1 = json.loads((R / "runs/LINE-C-C7-FREEZE-CANDIDATE-R1/FREEZE_CANDIDATE.json")
                    .read_text(encoding="utf-8"))
    m = {"schema": "line-c/c7/freeze-candidate-r2/v1",
         "status": "CANDIDATE_PENDING_INDEPENDENT_REVIEW",
         "created_at": datetime.now().astimezone().isoformat(),
         "supersedes": "runs/LINE-C-C7-FREEZE-CANDIDATE-R1/FREEZE_CANDIDATE.json",
         "note": "绑定 C8 实际执行管线与真实回归资产；仍不写正式 FROZEN"}
    for k in ("protocol", "line_b_freeze", "models", "n_trained_conditions",
              "c8_evaluation_inventory", "validation_only_inventory", "thresholds",
              "ranking", "data_dependencies", "known_limitations", "code"):
        m[k] = r1[k]
    m["c8_pipeline"] = {
        "entry": "training/line_c/c8_pipeline.py",
        "commands": ["guard-test", "encoders", "synthetic", "validation-replay",
                     "stats-sanity"],
        "code_sha256": {f: sha(R / f) for f in [
            "training/line_c/c8_pipeline.py",
            "training/line_c/condition_loader.py",
            "training/line_c/validation_stats.py",
            "training/line_c/models/fusion.py",
            "training/line_c/metrics.py"]},
        "regression": {p.name: sha(p) for p in AN.glob("*.json")},
        "test_guard": {"requires": ["formal FROZEN", "structured approval bound to freeze hash",
                                    "144 models", "180 C8 conditions"],
                       "status": "implemented_and_negative_tested"},
        "resume_policy": "输出目录排他创建；已完成条件不重推；中断按冻结顺序恢复"}
    m["historical_provenance"] = {
        "c6_training_entrypoint": "unknown", "c7_training_entrypoint": "unknown",
        "shuffle_history": "reconstructed"}
    (OUT).mkdir(parents=True, exist_ok=True)
    p = OUT / "FREEZE_CANDIDATE.json"
    if p.exists():
        raise SystemExit("R2 candidate exists")
    with open(p, "xb") as f:
        f.write(json.dumps(m, ensure_ascii=False, indent=2).encode("utf-8"))
    print(json.dumps({"status": m["status"], "models": len(m["models"]),
                      "code": len(m["c8_pipeline"]["code_sha256"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
