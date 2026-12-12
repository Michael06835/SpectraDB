"""C8-PRE-R2 总验收：管线、回放、置换复现、统计家族、授权负向、冻结 R3。"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c.c8_runner import require_frozen, TestAccessDenied  # noqa: E402

R = C.REPO
OUT = R / "runs" / "LINE-C-C8-PRE-R2"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    fam = json.loads((OUT / "validation-run/families.json").read_text(encoding="utf-8"))
    cm = json.loads((OUT / "validation-run/conditions_metrics.json")
                    .read_text(encoding="utf-8"))
    perm = json.loads((OUT / "permuted_cpu_repro.json").read_text(encoding="utf-8"))
    ref = json.loads((OUT / "test_refusal.json").read_text(encoding="utf-8"))
    r3 = json.loads((R / "runs/LINE-C-C7-FREEZE-CANDIDATE-R3/FREEZE_CANDIDATE.json")
                    .read_text(encoding="utf-8"))
    n_fam = 0
    for task in fam:
        def walk(v):
            nonlocal_dummy = None
            return v
        stack = [fam[task]]
        while stack:
            v = stack.pop()
            if isinstance(v, dict):
                if "status" in v:
                    n_fam += 1
                else:
                    stack.extend(v.values())
    neg = []
    def expect(name, path, approval=None):
        try:
            require_frozen(Path(path), Path(approval or (OUT / "no_approval.json")))
            neg.append({"case": name, "pass": False})
        except Exception as e:  # noqa: BLE001
            neg.append({"case": name, "pass": True, "msg": type(e).__name__})
    cand = R / "runs/LINE-C-C7-FREEZE-CANDIDATE-R3/FREEZE_CANDIDATE.json"
    expect("candidate_rejected", cand)
    j = json.loads(cand.read_text(encoding="utf-8"))
    dup = OUT / "synthetic_dup.json"
    j2 = dict(j); j2["status"] = "FROZEN"
    j2["models"] = [dict(j["models"][0], experiment_id=f"FAKE-{i}") for i in range(144)]
    j2["c8_evaluation_inventory"] = dict(j["c8_evaluation_inventory"])
    dup.write_text(json.dumps(j2), encoding="utf-8")
    expect("duplicate_models_rejected", dup)
    empty = OUT / "synthetic_empty.json"
    j3 = json.loads(cand.read_text(encoding="utf-8")); j3["status"] = "FROZEN"
    empty.write_text(json.dumps(j3), encoding="utf-8")
    ap = OUT / "synthetic_approval.json"
    ap.write_text(json.dumps({"approved_by": "  ", "approved_at": "", "scope": "C8_TEST_ONCE",
                              "freeze_sha256": sha(empty), "c8_conditions": 180}),
                  encoding="utf-8")
    expect("empty_approver_rejected", empty, ap)
    checks = {
        "conditions_180": cm["n"] == 180,
        "families_40_entries": n_fam == 40,
        "permuted_6_zero_diff": perm["all_within_1e6"] and perm["max_diff"] == 0.0,
        "test_refused": all(x["rc"] != 0 for x in ref["runs"]),
        "guard_negative_3": len(neg) == 3 and all(x["pass"] for x in neg),
        "freeze_r3_candidate": r3["status"] == "CANDIDATE_PENDING_INDEPENDENT_REVIEW",
        "freeze_r3_ids": r3["c8_evaluation_inventory"]["n"] == 180,
        "freeze_protocol_unchanged": sha(R / "runs/LINE-C-C0-PROTOCOL-FINAL/FREEZE.json") ==
                                     "120a27cc5943216535a20a9300236b5fdbf4cb64904e9b4383900fe62c08b9d8",
    }
    acc = {"schema": "line-c/c8-pre-r2/acceptance/v1",
           "checked_at": datetime.now().astimezone().isoformat(),
           "checks": {k: bool(v) for k, v in checks.items()},
           "evidence": {"conditions": cm["n"], "family_entries": n_fam,
                        "permuted_max_diff": perm["max_diff"],
                        "test_refusal_rc": [x["rc"] for x in ref["runs"]],
                        "guard_negative": neg},
           "status": "PASS" if all(checks.values()) else "FAIL",
           "note": "run-test 已实现但未授权，未读取 Test"}
    with open(OUT / "acceptance.json", "xb") as f:
        f.write(json.dumps(acc, ensure_ascii=False, indent=2).encode("utf-8"))
    print(json.dumps(acc, ensure_ascii=False, indent=2))
    return 0 if acc["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
