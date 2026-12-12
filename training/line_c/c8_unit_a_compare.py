"""对照 C8-UNIT-A Validation 实际预测与历史资产。"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402

R = C.REPO
OUT = R / "runs/LINE-C-C8-UNIT-A/validation"
C7 = R / "runs/LINE-C-C7-VERIFY-R1"
BASE = {"C2": "LINE-C-C2", "C3": "LINE-C-C3", "C4": "LINE-C-C4",
        "C5": "LINE-C-C5", "C6": "LINE-C-C6", "C7": "LINE-C-C7"}


def hist_path(eid):
    for sub in BASE.values():
        for rel in (f"runs/{sub}/runs/{eid}/validation_probabilities.npy",
                    f"runs/{sub}/conditions/{eid}/validation_probabilities.npy"):
            p = R / "runs" / rel
            if p.exists():
                return p
    short = eid.replace("LC-C2-", "").replace("-", "_")
    p = R / "runs/LINE-C-C2-VERIFY-R1/conditions" / short / "validation_probabilities.npy"
    return p if p.exists() else None


def main():
    c7 = {r["experiment_id"]: r for r in csv.DictReader(
        open(C7 / "validation_metrics.csv", encoding="utf-8"))}
    recs, worst = [], {"diff": 0.0, "eid": None}
    worst_f1 = 0.0
    for d in sorted((OUT / "conditions").iterdir()):
        eid = d.name
        p = np.load(d / "probabilities.npy")
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        hp = hist_path(eid)
        diff = float(np.abs(p - np.load(hp)).max()) if hp else None
        if diff is not None and diff > worst["diff"]:
            worst = {"diff": diff, "eid": eid}
        df1 = abs(m["macro_f1_valf1"] - float(c7[eid]["macro_f1_valf1"]))
        worst_f1 = max(worst_f1, df1)
        recs.append({"experiment_id": eid, "max_abs_diff": diff,
                     "macro_ap": m["macro_ap"],
                     "macro_ap_c7": float(c7[eid]["macro_ap"]),
                     "f1_valf1": m["macro_f1_valf1"],
                     "f1_c7": float(c7[eid]["macro_f1_valf1"]),
                     "f1_diff": df1,
                     "row_index_sha": m["row_index_sha256"],
                     "probs_sha": m["probs_sha256"]})
    # 两个边界样本
    boundary = []
    for eid, row, lab, thr in (
            ("LC-C5-CHEM_LABEL_GATE-PERMUTED_INFER-I_R_UV-Shared14-S123", 51166, 2,
             0.8016853928565979),
            ("LC-C5-CHEM_LABEL_GATE-PERMUTED_INFER-I_R_UV-UVSPEC15-S123", 23043, 2,
             0.7474281191825867)):
        p = np.load(OUT / "conditions" / eid / "probabilities.npy")
        ri = np.load(OUT / "conditions" / eid / "row_index.npy")
        i = int(np.where(ri == row)[0][0])
        boundary.append({"experiment_id": eid, "row_index": row, "label": lab,
                         "prob": float(p[i, lab]), "threshold": thr,
                         "pred": int(p[i, lab] >= thr),
                         "below_threshold": bool(p[i, lab] < thr)})
    rep = {"schema": "line-c/c8-unit-a/validation-compare/v1", "n": len(recs),
           "worst_diff": worst, "worst_f1_diff": worst_f1,
           "n_within_1e6": sum(1 for r in recs
                               if r["max_abs_diff"] is not None and r["max_abs_diff"] <= 1e-6),
           "n_prob_missing": sum(1 for r in recs if r["max_abs_diff"] is None),
           "boundary": boundary, "records": recs}
    (OUT.parent / "validation_compare.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n": rep["n"], "worst": worst, "worst_f1": worst_f1,
                      "within_1e6": rep["n_within_1e6"],
                      "missing": rep["n_prob_missing"],
                      "boundary": boundary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
