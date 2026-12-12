"""Line C · C2-pre 架构验收（CPU 合成数据）。

对正式矩阵中的每条训练型记录实际实例化模型并检查：
参数量、Tensor 形状、门控 Softmax、BCE 输入、优化器边界、化学条件、
λ 同构、辅助损失梯度边界、UV 遮蔽语义移除、注意力输出投影。

不训练、不使用真实数据评估科学性能。

用法：python training/line_c/c2_pre_acceptance.py --out-dir runs/LINE-C-C2-PRE
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import (  # noqa: E402
    MultimodalEmbeddingDataset, load_matrix_rows, open_modality_asset)
from training.line_c.models import (build_from_row, count_trainable,  # noqa: E402
                                    parse_modalities)

B = 4


def synth_inputs(model):
    feats = {m: torch.randn(B, 256) for m in model.modalities}
    sem = torch.randn(B, 15) if model.needs_sem else None
    return feats, sem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cache-dir", default="cache/line_c/embeddings")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = C.REPO / out
    paths = {k: out / v for k, v in {
        "accept": "architecture_acceptance.json",
        "params": "parameter_count_report.csv",
        "shapes": "tensor_shape_report.json",
        "grad": "gradient_boundary_report.json",
        "data": "dataset_integrity_tests.json",
    }.items()}
    for p in paths.values():
        C.ensure_absent(p)

    matrix = load_matrix_rows()
    rows = [r for r in matrix.values() if r["trained"].startswith("yes")]
    rows.sort(key=lambda r: (r["phase"], r["fusion_architecture"], r["task"],
                             r["modalities"], float(r["aux_lambda"])))
    checks, shape_recs, param_rows, failures = [], [], [], []

    for r in rows:
        eid = r["experiment_id"]
        model = build_from_row(r)
        model.eval()
        want = int(r["trainable_params"])
        got = count_trainable(model)
        rec = {"experiment_id": eid, "config": r["fusion_architecture"],
               "task": r["task"], "modalities": r["modalities"],
               "aux_lambda": r["aux_lambda"], "expected_params": want,
               "actual_params": got, "params_match": got == want}
        feats, sem = synth_inputs(model)
        with torch.no_grad():
            out_d = model(feats, sem)
        logits = out_d["logits"]
        L = 14 if r["task"] == "Shared14" else 15
        rec["logits_shape_ok"] = list(logits.shape) == [B, L]
        rec["logits_finite"] = bool(torch.isfinite(logits).all())
        # gate
        g = out_d["gate"]
        cfg = r["fusion_architecture"]
        if cfg in ("static_weight",):
            rec["gate_shape"] = list(g.shape)
            rec["gate_sum_ok"] = bool(torch.allclose(
                g.sum(dim=1), torch.ones(B), atol=1e-5))
        elif cfg in ("sample_gate", "chem_sample_gate"):
            rec["gate_shape"] = list(g.shape)
            rec["gate_sum_ok"] = bool(torch.allclose(
                g.sum(dim=1), torch.ones(B), atol=1e-5))
        elif cfg in ("label_gate", "label_gate_2m", "chem_label_gate",
                     "chem_label_gate_matched", "chem_label_gate_permuted_train"):
            rec["gate_shape"] = list(g.shape)
            rec["gate_sum_ok"] = bool(torch.allclose(
                g.sum(dim=2), torch.ones(B, L), atol=1e-5))
        elif cfg == "generic_attention":
            rec["gate_shape"] = list(g.shape)
            rec["gate_sum_ok"] = bool(torch.allclose(
                g.sum(dim=-1), torch.ones(B, g.shape[1]), atol=1e-5))
            rec["has_output_projection"] = hasattr(model, "out")
        else:
            rec["gate_shape"] = None
            rec["gate_sum_ok"] = True
        # aux head
        if cfg.startswith("aux_dualhead"):
            auxL = 15 if r["task"] == "Shared14" else 14
            rec["aux_shape_ok"] = list(out_d["aux_logits"].shape) == [B, auxL]
        # BCE
        target = (torch.rand(B, L) > 0.5).float()
        loss = nn.BCEWithLogitsLoss()(logits, target)
        rec["bce_finite"] = bool(torch.isfinite(loss))
        # 化学条件守卫
        if model.needs_sem:
            try:
                model(feats, None)
                rec["requires_semantic"] = False
            except ValueError:
                rec["requires_semantic"] = True
        else:
            rec["requires_semantic"] = True
        # 优化器只含本模型可训练参数
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        n_opt = sum(p.numel() for grp in opt.param_groups for p in grp["params"])
        rec["optimizer_params_match"] = n_opt == got
        checks.append(rec)
        param_rows.append({"experiment_id": eid, "config": cfg, "task": r["task"],
                           "modalities": r["modalities"], "aux_lambda": r["aux_lambda"],
                           "expected": want, "actual": got,
                           "match": "YES" if got == want else "NO"})
        shape_recs.append({"experiment_id": eid,
                           "input": {"modalities": model.modalities,
                                     "batch": B, "dim": 256,
                                     "semantic": model.needs_sem},
                           "logits": list(logits.shape),
                           "gate": rec["gate_shape"],
                           "aux_logits": (list(out_d["aux_logits"].shape)
                                          if out_d["aux_logits"] is not None else None)})
        if not all([rec["params_match"], rec["logits_shape_ok"], rec["logits_finite"],
                    rec["gate_sum_ok"], rec["bce_finite"], rec["requires_semantic"],
                    rec["optimizer_params_match"]]):
            failures.append(eid)

    # ---- λ 同构 ----
    lam_pairs = []
    by_trunk = {}
    for r in rows:
        if r["phase"] != "C6":
            continue
        by_trunk.setdefault((r["fusion_architecture"], r["task"], r["seed"]), []).append(r)
    for key, grp in by_trunk.items():
        sigs = {tuple(sorted(build_from_row(r).state_dict().keys())) for r in grp}
        params = {count_trainable(build_from_row(r)) for r in grp}
        ok = len(sigs) == 1 and len(params) == 1
        lam_pairs.append({"key": "|".join(map(str, key)), "n_lambda": len(grp),
                          "same_architecture": len(sigs) == 1,
                          "same_params": len(params) == 1, "pass": ok})
        if not ok:
            failures.append(f"lambda_parity:{key}")

    # ---- 梯度边界（chem aux）----
    grad_recs = []
    for r in rows:
        if r["fusion_architecture"] != "aux_dualhead_chem_label":
            continue
        model = build_from_row(r)
        model.zero_grad(set_to_none=True)
        feats, sem = synth_inputs(model)
        out_d = model(feats, sem)
        aux = out_d["aux_logits"]
        n_aux = 15 if r["task"] == "Shared14" else 14
        tgt = (torch.rand(B, n_aux) > 0.5).float()
        nn.BCEWithLogitsLoss()(aux, tgt).backward()
        gate_grad = sum(0.0 if p.grad is None else float(p.grad.abs().sum())
                        for p in model.gate.parameters())
        proj_grad = sum(0.0 if p.grad is None else float(p.grad.abs().sum())
                        for p in model.proj.parameters())
        aux_grad = sum(0.0 if p.grad is None else float(p.grad.abs().sum())
                       for p in model.aux_head.parameters())
        head_grad = float(model.head_w.grad.abs().sum()) if hasattr(model, "head_w") \
            and model.head_w.grad is not None else 0.0
        rec = {"experiment_id": r["experiment_id"],
               "gate_grad_sum": gate_grad, "proj_grad_sum": proj_grad,
               "aux_head_grad_sum": aux_grad, "main_head_grad_sum": head_grad,
               "gate_not_updated": gate_grad == 0.0,
               "proj_updated": proj_grad > 0.0,
               "aux_head_updated": aux_grad > 0.0,
               "main_head_not_updated": head_grad == 0.0}
        rec["pass"] = all([rec["gate_not_updated"], rec["proj_updated"],
                           rec["aux_head_updated"], rec["main_head_not_updated"]])
        grad_recs.append(rec)
        if not rec["pass"]:
            failures.append(f"grad_boundary:{r['experiment_id']}")

    # ---- UV 遮蔽移除语义信息 ----
    mask_recs = []
    for r in rows:
        if r["fusion_architecture"] != "chem_label_gate":
            continue
        model = build_from_row(r)
        feats, sem = synth_inputs(model)
        feats2 = dict(feats)
        sem2 = torch.randn_like(sem)
        with torch.no_grad():
            o1 = model(feats, sem, mask="UVVIS")["logits"]
            o2 = model(feats2, sem2, mask="UVVIS")["logits"]
            base = model(feats, sem)["logits"]
        g = model(feats, sem, mask="UVVIS")["gate"]
        uv_idx = model.modalities.index("uvvis") if "uvvis" in model.modalities else None
        rec = {"experiment_id": r["experiment_id"],
               "logits_invariant_to_semantic_under_mask": bool(torch.allclose(o1, o2, atol=1e-6)),
               "output_changes_vs_unmasked": bool(not torch.allclose(o1, base, atol=1e-6)),
               "uv_gate_zero": bool(g[..., uv_idx].abs().max() < 1e-6) if uv_idx is not None else None,
               "gate_renormalized": bool(torch.allclose(g.sum(dim=2), torch.ones(B, g.shape[1]), atol=1e-5))}
        rec["pass"] = all(v for k, v in rec.items()
                          if k not in ("experiment_id",))
        mask_recs.append(rec)
        if not rec["pass"]:
            failures.append(f"uv_mask:{r['experiment_id']}")

    # ---- 数据集完整性（真实缓存，廉价校验）----
    cache = C.REPO / args.cache_dir
    data_recs = []
    models = C.load_model_registry()
    try:
        for task in ("Shared14", "UVSPEC15"):
            assets = [open_modality_asset(cache, e) for e in models
                      if e["task"] == task and e["seed"] == 42]
            ds = MultimodalEmbeddingDataset(assets, "train",
                                            C.LABELS[task]["path"], standardized=True)
            items = [ds[i] for i in (0, 1, 12981)]
            expected_ri = C.load_split("train")[np.array([0, 1, 12981])]
            ok = all(it["row_index"] == int(expected_ri[k])
                     and it["local_index"] == (0, 1, 12981)[k]
                     for k, it in enumerate(items))
            data_recs.append({"task": task, "n_modalities": len(assets),
                              "n_rows": len(ds), "row_mapping_ok": ok,
                              "label_shape": list(items[0]["labels"].shape)})
    except Exception as exc:  # noqa: BLE001
        data_recs.append({"error": f"{type(exc).__name__}: {exc}"})
        failures.append("dataset_integrity")

    summary = {
        "n_trained_rows": len(rows),
        "n_param_match": sum(1 for c in checks if c["params_match"]),
        "n_shape_ok": sum(1 for c in checks if c["logits_shape_ok"]),
        "n_gate_ok": sum(1 for c in checks if c["gate_sum_ok"]),
        "n_lambda_pairs": len(lam_pairs),
        "n_lambda_ok": sum(1 for x in lam_pairs if x["pass"]),
        "n_gradient_records": len(grad_recs),
        "n_gradient_ok": sum(1 for x in grad_recs if x["pass"]),
        "n_mask_records": len(mask_recs),
        "n_mask_ok": sum(1 for x in mask_recs if x["pass"]),
        "n_failures": len(failures),
        "failures": failures[:20],
        "status": "PASS" if not failures else "FAIL",
    }
    acceptance = {"schema": "line-c/c2-pre/architecture-acceptance/v1",
                  "checked_at": datetime.now().astimezone().isoformat(),
                  "device": "cpu", "batch": B,
                  "summary": summary, "checks": checks,
                  "lambda_parity": lam_pairs}
    C.write_json_new(paths["accept"], acceptance)
    with open(paths["params"], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(param_rows[0].keys()))
        w.writeheader(); w.writerows(param_rows)
    C.write_json_new(paths["shapes"], {"schema": "line-c/c2-pre/shapes/v1",
                                       "records": shape_recs})
    C.write_json_new(paths["grad"], {"schema": "line-c/c2-pre/gradient-boundary/v1",
                                     "aux_chem": grad_recs, "uv_mask": mask_recs})
    C.write_json_new(paths["data"], {"schema": "line-c/c2-pre/dataset-integrity/v1",
                                     "records": data_recs})
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
