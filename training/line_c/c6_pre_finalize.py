"""Generate C6-pre initialization + regression reports from existing artifacts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import load_matrix_rows  # noqa: E402

R = C.REPO
PRE = R / "runs/LINE-C-C6-PRE"
C6 = R / "runs/LINE-C-C6"


def lj(p):
    return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).exists() else None


def main():
    matrix = load_matrix_rows()
    groups = {}
    for r in matrix.values():
        if r["phase"] != "C6":
            continue
        trunk = "concat" if r["fusion_architecture"] == "aux_dualhead_concat" else "chem"
        cfg = C6 / "runs" / r["experiment_id"] / "config.json"
        if not cfg.exists():
            continue
        h = json.loads(cfg.read_text(encoding="utf-8"))["init_state_sha256"]
        groups.setdefault((r["task"], int(r["seed"]), trunk), set()).add(h)
    pairs = [{"task": k[0], "seed": k[1], "trunk": k[2],
              "hashes": sorted(v), "n_lambda": len(v), "all_equal": len(v) == 1}
             for k, v in sorted(groups.items())]
    rep = {"schema": "line-c/c6/dualhead-initialization/v1",
           "n_groups": len(pairs), "n_groups_equal": sum(p["all_equal"] for p in pairs),
           "all_equal": all(p["all_equal"] for p in pairs), "groups": pairs}
    (PRE / "dualhead_initialization_report.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    neg = lj(PRE / "regression/c1r1_synthetic_test_report.json")
    pre = lj(PRE / "regression/c2_pre_r1/architecture_acceptance_r1.json")
    alg = lj(PRE / "regression/bootstrap_algorithm_tests.json")
    stn = lj(PRE / "regression/stats_negative_tests.json")
    msk = lj(PRE / "regression/mask/mask_regression_report.json")
    grad = lj(PRE / "dualhead_gradient_boundary_report.json")
    reg = {"schema": "line-c/c6-pre/regression-report/v1",
           "results": {
               "c1r1_negative": {"n": (neg or {}).get("n_tests"),
                                 "pass": (neg or {}).get("n_pass")},
               "c2pre_r1": {"n_param": (pre or {}).get("summary", {}).get("n_param_match")},
               "ap_threshold": {"n": (alg or {}).get("n_tests"),
                                "pass": (alg or {}).get("n_pass")},
               "stats_negative": {"n": (stn or {}).get("n_tests"),
                                  "pass": (stn or {}).get("n_pass")},
               "mask_regression": {"n": (msk or {}).get("n_tests"),
                                   "pass": (msk or {}).get("n_pass")},
               "dualhead_gradient": {"n": (grad or {}).get("n_tests"),
                                     "pass": (grad or {}).get("n_pass")}}}
    r = reg["results"]
    ok = (r["c1r1_negative"]["n"] == 22 and r["c1r1_negative"]["pass"] == 22
          and r["c2pre_r1"]["n_param"] == 144
          and r["ap_threshold"]["n"] == 16 and r["ap_threshold"]["pass"] == 16
          and r["stats_negative"]["n"] == 20 and r["stats_negative"]["pass"] == 20
          and r["mask_regression"]["n"] == 27 and r["mask_regression"]["pass"] == 27
          and r["dualhead_gradient"]["n"] == 14 and r["dualhead_gradient"]["pass"] == 14)
    reg["status"] = "PASS" if ok else "FAIL"
    (PRE / "regression_report.json").write_text(
        json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"init": rep["all_equal"], "n_groups": rep["n_groups"],
                      "regression": reg["status"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
