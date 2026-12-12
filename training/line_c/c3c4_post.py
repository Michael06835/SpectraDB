"""C3/C4 后处理：按 modalities 重新聚合 seed summary + 计算跨 seed 权重稳定性。"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402

R = C.REPO
OUT = R / "runs" / "LINE-C-C3-C4-ANALYSIS"
SEEDS = [42, 123, 2026]
LABELS = {"Shared14": 14, "UVSPEC15": 15}


def name_of(task, seed, short):
    base = f"-{task}-S{seed}"
    best = {"Shared14": "IR", "UVSPEC15": "Raman"}[task]
    return {
        "best_single": f"BEST_SINGLE|{best}|{task}|S{seed}",
        "static_weight": f"LC-C3-STATIC_WEIGHT-IR_Raman_UVVIS{base}",
        "sample_gate": f"LC-C3-SAMPLE_GATE-IR_Raman_UVVIS{base}",
        "generic_attention": f"LC-C3-GENERIC_ATTENTION-IR_Raman_UVVIS{base}",
        "label_gate": f"LC-C4-LABEL_GATE-IR_Raman_UVVIS{base}",
        "concat_mlp_3m": f"LC-C2-CONCAT_MLP-IR_Raman_UVVIS{base}",
    }[short]


def main():
    vm = list(csv.DictReader(open(OUT / "validation_metrics.csv", encoding="utf-8")))
    agg = defaultdict(list)
    for r in vm:
        agg[(r["task"], r["config"], r["modalities"], r["kind"])].append(r)
    rows = []
    for (task, cfg, mods, kind), rs in agg.items():
        for metric in ("macro_ap", "macro_auroc", "micro_f1_0.5", "macro_f1_0.5",
                       "macro_f1_valf1"):
            vals = [float(x[metric]) for x in rs if x[metric] not in ("", "None")]
            if vals:
                rows.append({"task": task, "config": cfg, "modalities": mods,
                             "kind": kind, "metric": metric, "n_seeds": len(vals),
                             "mean": float(np.mean(vals)),
                             "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None})
    rows.sort(key=lambda r: (r["task"], r["kind"], r["config"], r["modalities"], r["metric"]))
    p = OUT / "seed_summary.csv"
    p.unlink()
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # 跨 seed 稳定性
    stab = {}
    for task in ("Shared14", "UVSPEC15"):
        for cfg in ("static_weight", "sample_gate", "label_gate"):
            base = R / ("runs/LINE-C-C4" if cfg == "label_gate" else "runs/LINE-C-C3")
            mats = []
            for seed in SEEDS:
                eid = name_of(task, seed, cfg)
                g = np.load(base / "runs" / eid / "gate_validation.npy")
                mats.append(g.mean(0) if g.ndim == 2 else g.mean(0).mean(0))
            arr = np.stack(mats)                      # [seed, 3]
            stab[f"{task}|{cfg}"] = {
                "per_seed_mean_weights": [[float(x) for x in m] for m in arr],
                "across_seed_sd": [float(x) for x in arr.std(0, ddof=1)],
                "across_seed_range": [float(x) for x in (arr.max(0) - arr.min(0))],
            }
    (OUT / "gate_cross_seed.json").write_text(json.dumps({
        "schema": "line-c/c3-c4/gate-cross-seed/v1",
        "note": "均值权重的跨 seed 离散度；不代表统计显著性",
        "stability": stab}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"seed_summary_rows": len(rows), "stability": stab},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
