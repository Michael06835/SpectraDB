"""C6-pre：双头梯度边界与 λ=0 语义测试（真实架构 + 真实数据通路）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import (  # noqa: E402
    MultimodalEmbeddingDataset, load_matrix_rows, open_modality_asset)
from training.line_c.models import build_from_row, count_trainable  # noqa: E402

R = C.REPO
RES = []


def rec(name, ok, detail=None):
    RES.append({"test": name, "pass": bool(ok), "detail": detail or {}})


def grad_sum(params):
    return float(sum(0.0 if p.grad is None else p.grad.abs().sum().item() for p in params))


def main_head_params(model):
    if hasattr(model, "head"):
        return list(model.head.parameters())
    return [p for p in (getattr(model, "head_w", None), getattr(model, "head_b", None))
            if p is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C6-PRE")
    args = ap.parse_args()
    out = R / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    matrix = load_matrix_rows()
    val_ri = C.load_split("val")
    for cfg in ("aux_dualhead_concat", "aux_dualhead_chem_label"):
        row = next(r for r in matrix.values()
                   if r["phase"] == "C6" and r["fusion_architecture"] == cfg
                   and r["task"] == "Shared14" and r["seed"] == "42"
                   and float(r["aux_lambda"]) == 0.0)
        model = build_from_row(row).eval()
        n_train = count_trainable(model)
        rec(f"{cfg}_params", n_train == int(row["trainable_params"]),
            {"expected": int(row["trainable_params"]), "actual": n_train})
        # 真实数据通路
        entries = [e for e in C.load_model_registry()
                   if e["task"] == "Shared14" and e["seed"] == 42]
        by = {e["modality"]: e for e in entries}
        assets = [open_modality_asset(R / "cache/line_c/embeddings", by[m])
                  for m in ("IR", "Raman", "UVVIS")]
        ds = MultimodalEmbeddingDataset(assets, "val", C.LABELS["Shared14"]["path"])
        idx = np.arange(64)
        feats = {m: torch.from_numpy((np.asarray(arr[idx], np.float32) - ds._mean[m])
                                     / ds._std[m]) for m, arr in ds.arrays.items()}
        y = torch.from_numpy(np.asarray(ds.labels[ds.row_index[idx]], np.float32))
        y_aux = torch.from_numpy(np.asarray(
            np.load(C.LABELS["UVSPEC15"]["path"])[ds.row_index[idx]], np.float32))
        sem = None
        if cfg == "aux_dualhead_chem_label":
            sem = torch.from_numpy(np.load(
                R / "cache/line_c/conditions/S42/semantic_val.npy")[idx])
        crit = nn.BCEWithLogitsLoss()

        def grads():
            o = model(feats, sem)
            return o, (crit(o["logits"], y), crit(o["aux_logits"], y_aux))

        # main-only
        model.zero_grad(set_to_none=True)
        o, (lm, la) = grads()
        lm.backward()
        g = {"main_head": grad_sum(main_head_params(model)),
             "aux_head": grad_sum(model.aux_head.parameters()),
             "proj": grad_sum(model.proj.parameters()) if hasattr(model, "proj") else 0.0,
             "gate": grad_sum(model.gate.parameters()) if hasattr(model, "gate") else 0.0,
             "trunk": grad_sum(model.trunk.parameters()) if hasattr(model, "trunk") else 0.0}
        rec(f"{cfg}_main_only", g["aux_head"] == 0.0 and g["main_head"] > 0,
            g)
        # aux-only
        model.zero_grad(set_to_none=True)
        o, (lm, la) = grads()
        la.backward()
        g2 = {"main_head": grad_sum(main_head_params(model)),
              "aux_head": grad_sum(model.aux_head.parameters()),
              "proj": grad_sum(model.proj.parameters()) if hasattr(model, "proj") else 0.0,
              "gate": grad_sum(model.gate.parameters()) if hasattr(model, "gate") else 0.0,
              "trunk": grad_sum(model.trunk.parameters()) if hasattr(model, "trunk") else 0.0}
        rec(f"{cfg}_aux_only", g2["aux_head"] > 0 and g2["main_head"] == 0.0
            and g2["gate"] == 0.0, g2)
        # total（λ=0.3）
        model.zero_grad(set_to_none=True)
        o, (lm, la) = grads()
        (lm + 0.3 * la).backward()
        g3 = {"main_head": grad_sum(main_head_params(model)),
              "aux_head": grad_sum(model.aux_head.parameters()),
              "gate": grad_sum(model.gate.parameters()) if hasattr(model, "gate") else 0.0}
        rec(f"{cfg}_total", g3["main_head"] > 0 and g3["aux_head"] > 0, g3)
        # λ=0：loss 相等，辅助分支不提供额外梯度
        model.zero_grad(set_to_none=True)
        o, (lm, la) = grads()
        total0 = lm + 0.0 * la
        rec(f"{cfg}_lambda0_loss_equal", bool(torch.equal(total0, lm)))
        total0.backward()
        g4 = {"aux_head": grad_sum(model.aux_head.parameters()),
              "main_head": grad_sum(main_head_params(model))}
        rec(f"{cfg}_lambda0_no_aux_grad", g4["aux_head"] == 0.0 and g4["main_head"] > 0, g4)
        # optimizer 只含可训练参数
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        n_opt = sum(p.numel() for gp in opt.param_groups for p in gp["params"])
        rec(f"{cfg}_optimizer_match", n_opt == n_train, {"opt": n_opt, "model": n_train})

    report = {"schema": "line-c/c6-pre/dualhead-gradient/v1",
              "n_tests": len(RES), "n_pass": sum(1 for r in RES if r["pass"]),
              "failed": [r["test"] for r in RES if not r["pass"]],
              "status": "PASS" if all(r["pass"] for r in RES) else "FAIL",
              "note": ("AdamW 下辅助分支即使 λ=0 也可能因参数进入 optimizer 而产生"
                       "weight decay/动量更新差异；本报告只声明梯度层面无辅助损失贡献"),
              "results": RES}
    p = out / "dualhead_gradient_boundary_report.json"
    if p.exists():
        p.unlink()
    p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n_tests": report["n_tests"], "n_pass": report["n_pass"],
                      "failed": report["failed"]}, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
