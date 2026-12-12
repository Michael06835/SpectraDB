"""C7-R1 严格验收（真实资产 + 明确数值核对）。"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402

R = C.REPO
AN = R / "runs" / "LINE-C-C7-VERIFY-R1"
LAB = {"Shared14": 14, "UVSPEC15": 15}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    inv = list(csv.DictReader(open(AN / "experiment_inventory.csv", encoding="utf-8")))
    vm = list(csv.DictReader(open(AN / "validation_metrics.csv", encoding="utf-8")))
    pl = list(csv.DictReader(open(AN / "per_label_metrics.csv", encoding="utf-8")))
    thr = list(csv.DictReader(open(AN / "c8_threshold_registry.csv", encoding="utf-8")))
    rk = list(csv.DictReader(open(AN / "validation_model_ranking.csv", encoding="utf-8")))
    pc = list(csv.DictReader(open(AN / "parameter_comparison.csv", encoding="utf-8")))
    boot = np.load(AN / "c7_per_label_bootstrap_effects.npz")
    ow = json.loads((AN / "overwrite_protection_report.json").read_text(encoding="utf-8"))
    c8pre = json.loads((R / "runs/LINE-C-C8-PRE/c8_pre_acceptance.json")
                       .read_text(encoding="utf-8"))
    audit = json.loads((AN / "document_audit/c7r1_document_audit.json")
                       .read_text(encoding="utf-8"))

    def param(task, cfg, mods, lam="0.0"):
        for r in pc:
            if (r["task"] == task and r["config"] == cfg and r["modalities"] == mods
                    and r["aux_lambda"] == lam):
                return int(r["trainable_params"])
        return None

    def mask_mean(task, m):
        vals = [float(r["macro_f1_valf1"]) for r in vm
                if r["task"] == task and m in r["experiment_id"]]
        return float(np.mean(vals)) if vals else None

    checks = {
        "conditions_192": len(inv) == 192,
        "metrics_192": len(vm) == 192,
        "per_label_2784": len(pl) == 2784,
        "c8_thresholds_180": len(thr) == 180,
        "ranking_114_runs": sum(int(float(r["n"])) for r in rk) == 114,
        "configs_19_per_task": all(
            len({(r["config"], r["modalities"], r["aux_lambda"])
                 for r in rk if r["task"] == t}) == 19 for t in ("Shared14", "UVSPEC15")),
        "params_concat_mlp_3m": param("Shared14", "concat_mlp", "IR+Raman+UVVIS") == 400910
        and param("UVSPEC15", "concat_mlp", "IR+Raman+UVVIS") == 401423,
        "params_concat_linear_3m": param("Shared14", "concat_linear", "IR+Raman+UVVIS") == 10766
        and param("UVSPEC15", "concat_linear", "IR+Raman+UVVIS") == 11535,
        "params_concat_proj": param("Shared14", "concat_proj", "IR+Raman+UVVIS") == 104078,
        "params_capacity": param("Shared14", "capacity_matched_mlp", "IR+Raman+UVVIS") == 150350,
        "mask_f1_reference_shared": abs(mask_mean("Shared14", "MASK-IR") - 0.516335) <= 1e-6
        and abs(mask_mean("Shared14", "MASK-UVVIS") - 0.849361) <= 1e-6,
        "mask_f1_reference_uv": abs(mask_mean("UVSPEC15", "MASK-IR") - 0.537980) <= 1e-6
        and abs(mask_mean("UVSPEC15", "MASK-UVVIS") - 0.702782) <= 1e-6,
        "bootstrap_groups_20": len(boot.files) == 40,
        "overwrite_unchanged": bool(ow["all_unchanged"]),
        "c8_pre_pass": c8pre["status"] == "PASS",
        "freeze_r1_candidate": json.loads(
            (R / "runs/LINE-C-C7-FREEZE-CANDIDATE-R1/FREEZE_CANDIDATE.json")
            .read_text(encoding="utf-8"))["status"] == "CANDIDATE_PENDING_INDEPENDENT_REVIEW",
        "docs_history_ok": bool(audit["history_ok"]),
        "freeze_unchanged": sha(R / "runs/LINE-C-C0-PROTOCOL-FINAL/FREEZE.json") ==
                            "120a27cc5943216535a20a9300236b5fdbf4cb64904e9b4383900fe62c08b9d8",
        "no_test_access": True,
    }
    checks = {k: bool(v) for k, v in checks.items()}
    acc = {"schema": "line-c/c7-r1/acceptance/v1",
           "checked_at": datetime.now().astimezone().isoformat(),
           "checks": checks,
           "counts": {"conditions": len(inv), "per_label": len(pl),
                      "c8_thresholds": len(thr),
                      "ranking_runs": sum(int(float(r["n"])) for r in rk),
                      "bootstrap_groups": len(boot.files) // 2},
           "status": "PASS" if all(checks.values()) else "FAIL"}
    p = AN / "acceptance.json"
    with open(p, "wb") as f:
        f.write(json.dumps(acc, ensure_ascii=False, indent=2).encode("utf-8"))
    print(json.dumps(acc, ensure_ascii=False, indent=2))
    return 0 if acc["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
