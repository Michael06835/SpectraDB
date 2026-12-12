"""C5-pre：模态遮蔽信息泄漏回归测试（真实 C4 checkpoint + 随机非零 Gate）。

检验：被遮蔽模态的 Embedding 与投影（含 bias）不得影响 logits/Gate；
MASK-UVVIS 同时移除语义条件；被遮蔽列严格为 0、行和为 1；极端坍缩回退正确；
mask=None 时与已保存预测一致。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import (  # noqa: E402
    MultimodalEmbeddingDataset, open_modality_asset)
from training.line_c.models.fusion import FusionModel  # noqa: E402

R = C.REPO
TASKS = ["Shared14", "UVSPEC15"]
LAB = {"Shared14": 14, "UVSPEC15": 15}


def build(task, seed):
    entries = [e for e in C.load_model_registry() if e["task"] == task and e["seed"] == seed]
    assets = [open_modality_asset(R / "cache/line_c/embeddings", e) for e in entries]
    ds = MultimodalEmbeddingDataset(assets, "val", C.LABELS[task]["path"])
    idx = np.arange(min(512, len(ds)))
    feats = {}
    for m, arr in ds.arrays.items():
        x = np.asarray(arr[idx], dtype=np.float32)
        feats[m] = torch.from_numpy((x - ds._mean[m]) / ds._std[m])
    return feats, idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C5-PRE")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = R / out
    out.mkdir(parents=True, exist_ok=True)

    results, failures = [], []
    for task in TASKS:
        for seed in (42, 123, 2026):
            eid = f"LC-C4-LABEL_GATE-IR_Raman_UVVIS-{task}-S{seed}"
            ck = R / "runs/LINE-C-C4/runs" / eid / "best_model.pt"
            obj = torch.load(ck, map_location="cpu", weights_only=False)
            model = FusionModel("label_gate", ["ir", "raman", "uvvis"], LAB[task])
            model.load_state_dict(obj["model_state_dict"])
            model.eval()
            feats, idx = build(task, seed)
            with torch.no_grad():
                base = model(feats, None)
                p_base = torch.sigmoid(base["logits"]).numpy()
                saved = np.load(R / "runs/LINE-C-C4/runs" / eid / "validation_probabilities.npy")[idx]
                no_mask_diff = float(np.abs(p_base - saved).max())
                for mask, mod in (("UVVIS", "uvvis"), ("IR", "ir"), ("Raman", "raman")):
                    f2 = {k: v.clone() for k, v in feats.items()}
                    f2[mod] = torch.randn_like(f2[mod]) * 3.0
                    o2 = model(f2, None, mask=mask)
                    d_logits = float((o2["logits"] - model(feats, None, mask=mask)["logits"]).abs().max())
                    g = o2["gate"]
                    mi = model.modalities.index(mod)
                    rec = {"experiment_id": eid, "mask": mask, "masked_modality": mod,
                           "no_mask_prob_diff_vs_saved": no_mask_diff,
                           "logit_change_when_masked_embedding_perturbed": d_logits,
                           "masked_col_max": float(g[..., mi].abs().max()),
                           "row_sum_max_err": float((g.sum(2) - 1).abs().max()),
                           "leak_free": d_logits <= 1e-5,
                           "column_zero": float(g[..., mi].abs().max()) == 0.0,
                           "normalized": float((g.sum(2) - 1).abs().max()) <= 1e-5}
                    rec["pass"] = (rec["leak_free"] and rec["column_zero"]
                                   and rec["normalized"] and no_mask_diff <= 1e-4)
                    results.append(rec)
                    if not rec["pass"]:
                        failures.append(f"{eid}:{mask}")

    # 随机非零 Gate（chem_label_gate）+ semantic 扰动
    torch.manual_seed(7)
    chem = FusionModel("chem_label_gate", ["ir", "raman", "uvvis"], 14, semantic=True)
    with torch.no_grad():
        for p_ in chem.gate.parameters():
            p_.normal_(0, 0.5)                    # 显式非零，避免零初始化假通过
    chem.eval()
    feats = {k: torch.randn(8, 256) for k in ("ir", "raman", "uvvis")}
    sem1, sem2 = torch.randn(8, 15), torch.randn(8, 15) * 5
    with torch.no_grad():
        a = chem(feats, sem1, mask="UVVIS")
        b = chem(feats, sem2, mask="UVVIS")
        c0 = chem(feats, sem1, mask=None)
        f2 = dict(feats); f2["uvvis"] = torch.randn(8, 256)
        d = chem(f2, sem1, mask="UVVIS")
    rec = {"test": "random_nonzero_gate_chem_label_gate",
           "semantic_invariance_under_mask": float((a["logits"] - b["logits"]).abs().max()),
           "embedding_invariance_under_mask": float((a["logits"] - d["logits"]).abs().max()),
           "mask_changes_output": float((a["logits"] - c0["logits"]).abs().max()),
           "uv_col_zero": float(a["gate"][..., 2].abs().max()) == 0.0,
           "row_sum_err": float((a["gate"].sum(2) - 1).abs().max())}
    rec["pass"] = (rec["semantic_invariance_under_mask"] <= 1e-5
                   and rec["embedding_invariance_under_mask"] <= 1e-5
                   and rec["mask_changes_output"] > 1e-3
                   and rec["uv_col_zero"] and rec["row_sum_err"] <= 1e-5)
    results.append(rec)
    if not rec["pass"]:
        failures.append("random_nonzero_gate")

    # 极端坍缩回退：[0,0,1] masked UV → [0.5,0.5,0]
    torch.manual_seed(11)
    m2 = FusionModel("label_gate", ["ir", "raman", "uvvis"], 14)
    with torch.no_grad():
        m2.gate[-1].weight.zero_(); m2.gate[-1].bias.zero_(); m2.gate[-1].bias[2::3] = 30.0
    f3 = {k: torch.randn(4, 256) for k in ("ir", "raman", "uvvis")}
    with torch.no_grad():
        g = m2(f3, None, mask="UVVIS")["gate"]
    row = g[0, 0].tolist()
    rec = {"test": "extreme_collapse_fallback", "row": row,
           "expected": [0.5, 0.5, 0.0],
           "pass": all(abs(x - y) < 1e-6 for x, y in zip(row, [0.5, 0.5, 0.0]))}
    results.append(rec)
    if not rec["pass"]:
        failures.append("extreme_collapse")

    report = {"schema": "line-c/c5-pre/mask-regression/v1",
              "n_tests": len(results),
              "n_pass": sum(1 for r in results if r["pass"]),
              "failures": failures,
              "status": "PASS" if not failures else "FAIL",
              "results": results}
    p = out / "mask_regression_report.json"
    C.ensure_absent(p)
    p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n_tests": report["n_tests"], "n_pass": report["n_pass"],
                      "failures": failures, "status": report["status"]},
                     ensure_ascii=False, indent=2))
    return 0 if not failures else 2


if __name__ == "__main__":
    sys.exit(main())
