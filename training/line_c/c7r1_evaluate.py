"""C7-R1: 192 条件统一评价、阈值来源、排名、参数、三点表、HC 判定。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c.canonical import BEST, display_name  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import load_matrix_rows  # noqa: E402
from training.line_c.metrics import (apply_thresholds, best_f1_thresholds,  # noqa: E402
                                     f1_scores, full_metrics)

R = C.REPO
OUT = R / "runs" / "LINE-C-C7-VERIFY-R1"
C2R1 = R / "runs/LINE-C-C2-VERIFY-R1"
LAB = {"Shared14": 14, "UVSPEC15": 15}
BASE = {"C2": "LINE-C-C2", "C3": "LINE-C-C3", "C4": "LINE-C-C4",
        "C5": "LINE-C-C5", "C6": "LINE-C-C6", "C7": "LINE-C-C7"}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def safe(n: str) -> str:
    return n.replace("|", "_").replace("+", "_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C7-VERIFY-R1")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = R / out
    out.mkdir(parents=True, exist_ok=True)
    val_ri = C.load_split("val")
    Y = {"Shared14": np.asarray(np.load(C.LABELS["Shared14"]["path"])[val_ri], np.float32),
         "UVSPEC15": np.asarray(np.load(C.LABELS["UVSPEC15"]["path"])[val_ri], np.float32)}
    matrix = load_matrix_rows()

    def resolve(row):
        """返回 (probs, labels, row_index, threshold_dict, threshold_source, label_order)。"""
        eid, phase = row["experiment_id"], row["phase"]
        task = row["task"]
        if row["trained"].startswith("yes"):
            d = R / "runs" / BASE[phase] / "runs" / eid
            p = np.load(d / "validation_probabilities.npy")
            y = np.load(d / "validation_labels.npy")
            ri = np.load(d / "validation_row_index.npy")
            if phase == "C2":
                src = "runs/LINE-C-C2-VERIFY-R1/corrected_thresholds/" + safe(eid) + ".json"
                thr = json.loads((R / src).read_text(encoding="utf-8"))["thresholds"]
                policy = "C2-R1 corrected grouped thresholds"
            else:
                src = str((d / "thresholds.json").relative_to(R))
                thr = json.loads((d / "thresholds.json").read_text(encoding="utf-8"))["thresholds"]
                policy = "model validation-f1 (frozen file)"
            return p, y, ri, {int(k): v for k, v in thr.items()}, src, policy, d / "validation_probabilities.npy"
        cfg = row["fusion_architecture"]
        if cfg == "best_single":
            name = display_name(row)
            d = C2R1 / "conditions" / safe(name)
            mod = {"Shared14": "IR", "UVSPEC15": "Raman"}[task]
            run = {"Shared14": "EXP-IR-001", "UVSPEC15": "EXP-RAMAN-003-UVSPEC15"}[task]
            run = {42: f"{run}-{('FULL' if task=='Shared14' else 'FULL')}",
                   123: f"{run}-SEED123", 2026: f"{run}-SEED2026"}[int(row["seed"])]
            if task == "Shared14":
                run = {42: "EXP-IR-001-FULL", 123: "EXP-IR-001-SEED123",
                       2026: "EXP-IR-001-SEED2026"}[int(row["seed"])]
            src = f"runs/LINE-B-THRESHOLDS/{task}/{run}/optimal_thresholds.json"
            thr_raw = json.loads((R / src).read_text(encoding="utf-8"))["thresholds"]
            names = json.load(open(R / ("processed/qm9s/prepared/functional_group_label_names.json"
                                        if task == "Shared14"
                                        else "processed/qm9s/prepared/uvspec15_label_names.json"),
                                  encoding="utf-8"))
            thr = {}
            for k, v in thr_raw.items():
                if k in names:
                    thr[names.index(k)] = v
                else:
                    thr[int(k)] = v
            return (np.load(d / "validation_probabilities.npy"),
                    np.load(d / "validation_labels.npy"),
                    np.load(d / "validation_row_index.npy"),
                    thr, src, "line-b-frozen", d / "validation_probabilities.npy")
        if cfg in ("prob_average", "none_prob_average"):
            name = display_name(row)
            d = C2R1 / "conditions" / safe(name)
            src = "runs/LINE-C-C2-VERIFY-R1/corrected_thresholds/" + safe(name) + ".json"
            thr = json.loads((R / src).read_text(encoding="utf-8"))["thresholds"]
            return (np.load(d / "validation_probabilities.npy"),
                    np.load(d / "validation_labels.npy"),
                    np.load(d / "validation_row_index.npy"),
                    {int(k): v for k, v in thr.items()}, src, "C2-R1 corrected", d / "validation_probabilities.npy")
        if "MASK-" in eid:
            d = R / "runs/LINE-C-C7/conditions" / eid
            src_base = f"LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS-{task}-S{int(row['seed'])}"
            src = f"runs/LINE-C-C5/runs/{src_base}/thresholds.json"
            thr = json.loads((R / src).read_text(encoding="utf-8"))["thresholds"]
            return (np.load(d / "validation_probabilities.npy"),
                    np.load(d / "validation_labels.npy"),
                    np.load(d / "validation_row_index.npy"),
                    {int(k): v for k, v in thr.items()}, src,
                    "normal chem_label_gate frozen (mask: no refit)",
                    d / "validation_probabilities.npy")
        if "PERMUTED_INFER" in eid or cfg == "chem_label_gate_permuted_infer":
            d = R / "runs/LINE-C-C5/conditions" / eid
            src_base = eid.replace("PERMUTED_INFER-I_R_UV", "IR_Raman_UVVIS")
            src = f"runs/LINE-C-C5/runs/{src_base}/thresholds.json"
            thr = json.loads((R / src).read_text(encoding="utf-8"))["thresholds"]
            return (np.load(d / "validation_probabilities.npy"),
                    np.load(d / "validation_labels.npy"),
                    np.load(d / "validation_row_index.npy"),
                    {int(k): v for k, v in thr.items()}, src,
                    "normal chem_label_gate frozen", d / "validation_probabilities.npy")
        # masks
        d = R / "runs/LINE-C-C7/conditions" / eid
        src_base = f"LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS-{task}-S{int(row['seed'])}"
        src = f"runs/LINE-C-C5/runs/{src_base}/thresholds.json"
        thr = json.loads((R / src).read_text(encoding="utf-8"))["thresholds"]
        return (np.load(d / "validation_probabilities.npy"),
                np.load(d / "validation_labels.npy"),
                np.load(d / "validation_row_index.npy"),
                {int(k): v for k, v in thr.items()}, src,
                "normal chem_label_gate frozen (mask: no refit)", d / "validation_probabilities.npy")

    rows = [r for r in matrix.values()]
    if len(rows) != 192:
        raise SystemExit(f"matrix rows {len(rows)}")
    inv, mrows, plabel, thr_inv = [], [], [], []
    for r in rows:
        task, seed = r["task"], int(r["seed"])
        p, y, ri, thr, src, policy, probs_path = resolve(r)
        if not np.array_equal(ri, val_ri):
            raise SystemExit(f"{r['experiment_id']}: row mismatch")
        y = np.asarray(y, np.float32)
        if not np.array_equal(y, Y[task]):
            raise SystemExit(f"{r['experiment_id']}: label mismatch")
        m = full_metrics(y, p, 0.5)
        # 次政策：冻结 Val-F1 阈值
        if thr is not None:
            thr_apply = {k: (v if isinstance(v, dict) else {"threshold": float(v)})
                         for k, v in thr.items()}
            f_v = f1_scores(y, apply_thresholds(p, thr_apply))["macro_f1"]
            f_v_micro = f1_scores(y, apply_thresholds(p, thr_apply))["micro_f1"]
        else:
            f_v = f_v_micro = None
        inv.append({"experiment_id": r["experiment_id"], "phase": r["phase"],
                    "task": task, "seed": seed,
                    "kind": "trained" if r["trained"].startswith("yes") else "evaluation",
                    "config": r["fusion_architecture"], "modalities": r["modalities"],
                    "evaluation_rule": r.get("evaluation_rule", ""),
                    "probs_sha256": sha(probs_path)})
        mrows.append({"experiment_id": r["experiment_id"], "phase": r["phase"],
                      "task": task, "seed": seed,
                      "macro_ap": m["macro_ap"], "macro_auroc": m["macro_auroc"],
                      "micro_f1_0.5": m["micro_f1"], "macro_f1_0.5": m["macro_f1"],
                      "micro_f1_valf1": f_v_micro, "macro_f1_valf1": f_v,
                      "n_defined_ap": m["n_defined_ap"], "n_labels": m["n_labels"]})
        for j in range(LAB[task]):
            plabel.append({"experiment_id": r["experiment_id"], "task": task,
                           "seed": seed, "label_index": j,
                           "ap": m["per_label"]["ap"][str(j)],
                           "f1_0.5": m["per_label"]["f1"][str(j)],
                           "support": m["per_label"]["support"][j],
                           "threshold_value": (thr or {}).get(j)}
                          )
        thr_inv.append({"experiment_id": r["experiment_id"], "task": task, "seed": seed,
                        "threshold_source": src, "policy": policy,
                        "n_thresholds": len(thr) if thr else None,
                        "thresholds_sha256": (sha(R / src) if (R / src).is_file() else None)})
    # seed summary
    agg = defaultdict(list)
    for r in mrows:
        agg[(r["task"], r["experiment_id"])].append(r)
    seed_rows = []
    for (task, eid), rs in sorted(agg.items()):
        pass
    # 按 config 聚合
    agg2 = defaultdict(list)
    for r in mrows:
        row = matrix[r["experiment_id"]]
        agg2[(r["task"], row["fusion_architecture"], row["modalities"],
              str(row["aux_lambda"]), r["phase"])].append(r)
    for (task, cfg, mods, lam, phase), rs in agg2.items():
        for metric in ("macro_ap", "macro_auroc", "micro_f1_0.5", "macro_f1_0.5",
                       "macro_f1_valf1"):
            vals = [x[metric] for x in rs if x[metric] is not None]
            if vals:
                seed_rows.append({"task": task, "config": cfg, "modalities": mods,
                                  "aux_lambda": lam, "phase": phase, "metric": metric,
                                  "n_seeds": len(vals), "mean": float(np.mean(vals)),
                                  "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None})

    # 参数比较（严格按 Task+config+modalities+λ）
    params = {}
    for r in matrix.values():
        if r["trained"].startswith("yes"):
            params.setdefault((r["task"], r["fusion_architecture"], r["modalities"],
                               str(r["aux_lambda"])), int(r["trainable_params"]))
    param_rows = []
    for key, tp in sorted(params.items()):
        param_rows.append({"task": key[0], "config": key[1], "modalities": key[2],
                           "aux_lambda": key[3], "trainable_params": tp})

    # 排名：正常未干预多模态训练配置（19 配置/Task）
    include = {"concat_mlp", "concat_linear", "concat_proj", "capacity_matched_mlp",
               "static_weight", "sample_gate", "generic_attention", "label_gate",
               "label_gate_2m", "chem_sample_gate", "chem_label_gate",
               "aux_dualhead_concat", "aux_dualhead_chem_label"}
    rank = []
    for r in matrix.values():
        if not r["trained"].startswith("yes"):
            continue
        if r["fusion_architecture"] not in include:
            continue
        if r["fusion_architecture"] in ("chem_label_gate_matched",
                                        "chem_label_gate_permuted_train"):
            continue
        if "IR_Raman" == r["modalities"] and r["fusion_architecture"] not in (
                "concat_mlp", "concat_linear", "label_gate_2m"):
            continue
        d = R / "runs" / BASE[r["phase"]] / "runs" / r["experiment_id"]
        p = np.load(d / "validation_probabilities.npy")
        ap = full_metrics(Y[r["task"]], p, 0.5)["macro_ap"]
        rank.append({"task": r["task"], "experiment_id": r["experiment_id"],
                     "config": r["fusion_architecture"], "modalities": r["modalities"],
                     "aux_lambda": float(r["aux_lambda"]), "seed": int(r["seed"]),
                     "macro_ap": ap})
    df = pd.DataFrame(rank)
    grouped = df.groupby(["task", "config", "modalities", "aux_lambda"]).agg(
        mean=("macro_ap", "mean"), sd=("macro_ap", lambda x: float(np.std(x, ddof=1))),
        n=("macro_ap", "size")).reset_index()
    grouped["rank"] = grouped.groupby("task")["mean"].rank(ascending=False, method="min")
    rank_rows = grouped.sort_values(["task", "rank"]).to_dict("records")

    def wcsv(path, rows_):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_[0].keys()))
            w.writeheader(); w.writerows(rows_)
    wcsv(out / "experiment_inventory.csv", inv)
    wcsv(out / "validation_metrics.csv", mrows)
    wcsv(out / "per_label_metrics.csv", plabel)
    wcsv(out / "seed_summary.csv", seed_rows)
    wcsv(out / "threshold_source_inventory.csv", thr_inv)
    wcsv(out / "parameter_comparison.csv", param_rows)
    wcsv(out / "validation_model_ranking.csv",
         [{**x, "mean": round(float(x["mean"]), 6)} for x in rank_rows])
    print(json.dumps({"conditions": len(inv), "per_label": len(plabel),
                      "ranked_configs": len(rank_rows),
                      "top_shared14": [ (x["config"], x["aux_lambda"], round(x["mean"],6))
                                        for x in rank_rows if x["task"]=="Shared14"][:3],
                      "top_uv": [ (x["config"], x["aux_lambda"], round(x["mean"],6))
                                  for x in rank_rows if x["task"]=="UVSPEC15"][:3]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
