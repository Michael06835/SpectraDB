"""C2-pre-R1：加强版架构验收（输出到新目录，不覆盖原始 C2-pre 结果）。

相对 C2-pre 的加强项：
  * gate shape 精确断言（不是只看权重和）；
  * aux_logits shape 纳入硬门禁；
  * UV 遮蔽同时扰动 UV Embedding 与语义条件，确认两条通路都被移除；
  * 主头 bias 的梯度边界同样检查；
  * BCE 有限、全部梯度有限、优化器参数集合精确匹配；
  * 验收阶段登记代码哈希。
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
from training.line_c.datasets.multimodal_embedding_dataset import load_matrix_rows  # noqa: E402
from training.line_c.models import build_from_row, count_trainable  # noqa: E402

B = 4
EXPECT_GATE = {
    "static_weight": ("sample", 3), "sample_gate": ("sample", 3),
    "chem_sample_gate": ("sample", 3), "label_gate": ("label", 3),
    "chem_label_gate": ("label", 3), "chem_label_gate_matched": ("label", 3),
    "chem_label_gate_permuted_train": ("label", 3), "label_gate_2m": ("label", 2),
    "generic_attention": ("attention", 3),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C2-PRE-R1")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = C.REPO / out
    out.mkdir(parents=True, exist_ok=True)
    files = {k: out / v for k, v in {
        "accept": "architecture_acceptance_r1.json",
        "params": "parameter_count_report.csv",
        "shapes": "tensor_shape_report.json",
        "grad": "gradient_boundary_report.json",
        "code": "code_hashes.json"}.items()}
    for p in files.values():
        C.ensure_absent(p)

    rows = [r for r in load_matrix_rows().values() if r["trained"].startswith("yes")]
    rows.sort(key=lambda r: (r["phase"], r["fusion_architecture"], r["task"],
                             r["modalities"], float(r["aux_lambda"])))
    checks, shapes, params_rows, failures = [], [], [], []

    for r in rows:
        cfg = r["fusion_architecture"]
        L = 14 if r["task"] == "Shared14" else 15
        model = build_from_row(r).eval()
        got = count_trainable(model)
        want = int(r["trainable_params"])
        feats = {m: torch.randn(B, 256) for m in model.modalities}
        sem = torch.randn(B, 15) if model.needs_sem else None
        with torch.no_grad():
            o = model(feats, sem)
        logits = o["logits"]
        rec = {"experiment_id": r["experiment_id"], "config": cfg,
               "params_match": got == want, "expected": want, "actual": got,
               "logits_shape": list(logits.shape),
               "logits_shape_ok": list(logits.shape) == [B, L],
               "logits_finite": bool(torch.isfinite(logits).all())}
        g = o["gate"]
        kind = EXPECT_GATE.get(cfg)
        if kind is None:
            rec["gate_kind"] = "none"
            rec["gate_shape_ok"] = True
            rec["gate_sum_ok"] = True
        else:
            k, M = kind
            if k == "sample":
                rec["gate_shape_ok"] = list(g.shape) == [B, M]
                rec["gate_sum_ok"] = bool(torch.allclose(g.sum(1), torch.ones(B), atol=1e-5))
            elif k == "label":
                rec["gate_shape_ok"] = list(g.shape) == [B, L, M]
                rec["gate_sum_ok"] = bool(torch.allclose(g.sum(2), torch.ones(B, L), atol=1e-5))
            else:
                rec["gate_shape_ok"] = list(g.shape) == [B, M, M]
                rec["gate_sum_ok"] = bool(torch.allclose(g.sum(-1), torch.ones(B, M), atol=1e-5))
            rec["gate_kind"] = k
        if cfg.startswith("aux_dualhead"):
            auxL = 15 if r["task"] == "Shared14" else 14
            rec["aux_shape_ok"] = list(o["aux_logits"].shape) == [B, auxL]
        else:
            rec["aux_shape_ok"] = True
        target = (torch.rand(B, L) > 0.5).float()
        loss = nn.BCEWithLogitsLoss()(logits, target)
        rec["bce_finite"] = bool(torch.isfinite(loss))
        if model.needs_sem:
            try:
                model(feats, None)
                rec["requires_semantic"] = False
            except ValueError:
                rec["requires_semantic"] = True
        else:
            rec["requires_semantic"] = True
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=1e-3)
        n_opt = sum(p.numel() for grp in opt.param_groups for p in grp["params"])
        rec["optimizer_params_match"] = n_opt == got
        # 反向：全部梯度有限
        model.zero_grad(set_to_none=True)
        loss_grad = nn.BCEWithLogitsLoss()(model(feats, sem)["logits"], target)
        loss_grad.backward()
        rec["grads_finite"] = all(p.grad is None or torch.isfinite(p.grad).all()
                                  for p in model.parameters())
        checks.append(rec)
        shapes.append({"experiment_id": r["experiment_id"], "logits": rec["logits_shape"],
                       "gate": (list(g.shape) if g is not None else None),
                       "aux": (list(o["aux_logits"].shape)
                               if o["aux_logits"] is not None else None)})
        params_rows.append({"experiment_id": r["experiment_id"], "config": cfg,
                            "task": r["task"], "expected": want, "actual": got,
                            "match": "YES" if got == want else "NO"})
        if not all([rec["params_match"], rec["logits_shape_ok"], rec["logits_finite"],
                    rec["gate_shape_ok"], rec["gate_sum_ok"], rec["aux_shape_ok"],
                    rec["bce_finite"], rec["requires_semantic"],
                    rec["optimizer_params_match"], rec["grads_finite"]]):
            failures.append(r["experiment_id"])

    # ---- UV 遮蔽：双通路移除 ----
    mask_recs = []
    for r in rows:
        if r["fusion_architecture"] != "chem_label_gate":
            continue
        model = build_from_row(r)
        feats, sem = {m: torch.randn(B, 256) for m in model.modalities}, torch.randn(B, 15)
        feats2 = dict(feats); feats2["uvvis"] = torch.randn(B, 256)
        sem2 = torch.randn(B, 15)
        with torch.no_grad():
            base = model(feats, sem)["logits"]
            both = model(feats2, sem2, mask="UVVIS")["logits"]
            only_sem = model(feats, sem2, mask="UVVIS")["logits"]
            only_emb = model(feats2, sem, mask="UVVIS")["logits"]
            g = model(feats, sem, mask="UVVIS")["gate"]
        uv = model.modalities.index("uvvis")
        rec = {"experiment_id": r["experiment_id"],
               "invariant_both_perturbed": bool(torch.allclose(both, only_sem, atol=1e-6)
                                                and torch.allclose(both, only_emb, atol=1e-6)),
               "changes_vs_unmasked": bool(not torch.allclose(base, both, atol=1e-6)),
               "uv_gate_zero": bool(g[..., uv].abs().max() < 1e-6),
               "renormalized": bool(torch.allclose(g.sum(2), torch.ones(B, g.shape[1]),
                                                   atol=1e-5))}
        rec["pass"] = all(v for k, v in rec.items() if k != "experiment_id")
        mask_recs.append(rec)
        if not rec["pass"]:
            failures.append(f"uvmask:{r['experiment_id']}")

    # ---- 辅助损失梯度边界（含主头 bias）----
    grad_recs = []
    for r in rows:
        if r["fusion_architecture"] != "aux_dualhead_chem_label":
            continue
        model = build_from_row(r)
        model.zero_grad(set_to_none=True)
        feats, sem = {m: torch.randn(B, 256) for m in model.modalities}, torch.randn(B, 15)
        o = model(feats, sem)
        auxL = 15 if r["task"] == "Shared14" else 14
        nn.BCEWithLogitsLoss()(o["aux_logits"], (torch.rand(B, auxL) > 0.5).float()).backward()
        gate_g = sum(0.0 if p.grad is None else float(p.grad.abs().sum())
                     for p in model.gate.parameters())
        proj_g = sum(0.0 if p.grad is None else float(p.grad.abs().sum())
                     for p in model.proj.parameters())
        aux_g = sum(0.0 if p.grad is None else float(p.grad.abs().sum())
                    for p in model.aux_head.parameters())
        head_w = float(model.head_w.grad.abs().sum()) if model.head_w.grad is not None else 0.0
        head_b = float(model.head_b.grad.abs().sum()) if model.head_b.grad is not None else 0.0
        rec = {"experiment_id": r["experiment_id"], "gate_grad": gate_g,
               "proj_grad": proj_g, "aux_grad": aux_g,
               "main_head_w_grad": head_w, "main_head_b_grad": head_b}
        rec["pass"] = (gate_g == 0.0 and proj_g > 0 and aux_g > 0
                       and head_w == 0.0 and head_b == 0.0)
        grad_recs.append(rec)
        if not rec["pass"]:
            failures.append(f"grad:{r['experiment_id']}")

    summary = {"n_rows": len(rows),
               "n_param_match": sum(c["params_match"] for c in checks),
               "n_shape_ok": sum(c["logits_shape_ok"] for c in checks),
               "n_gate_ok": sum(c["gate_shape_ok"] and c["gate_sum_ok"] for c in checks),
               "n_aux_ok": sum(c["aux_shape_ok"] for c in checks),
               "n_mask_ok": sum(m["pass"] for m in mask_recs),
               "n_grad_ok": sum(g["pass"] for g in grad_recs),
               "n_failures": len(failures), "failures": failures[:20],
               "status": "PASS" if not failures else "FAIL"}
    C.write_json_new(files["accept"], {"schema": "line-c/c2-pre-r1/acceptance/v1",
                                       "checked_at": datetime.now().astimezone().isoformat(),
                                       "device": "cpu", "batch": B, "summary": summary,
                                       "checks": checks})
    with open(files["params"], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(params_rows[0].keys())); w.writeheader()
        w.writerows(params_rows)
    C.write_json_new(files["shapes"], {"schema": "line-c/c2-pre-r1/shapes/v1",
                                       "records": shapes})
    C.write_json_new(files["grad"], {"schema": "line-c/c2-pre-r1/gradient/v1",
                                     "aux_chem": grad_recs, "uv_mask": mask_recs})
    srcs = ["training/line_c/models/fusion.py", "training/line_c/models/__init__.py",
            "training/line_c/metrics.py", "training/line_c/bootstrap_ap.py",
            "training/line_c/c2_pre_r1.py",
            "training/line_c/datasets/multimodal_embedding_dataset.py"]
    C.write_json_new(files["code"], {
        "schema": "line-c/c2-pre-r1/code-hashes/v1",
        "files": {f: {"sha256": C.sha256_file(C.REPO / f),
                      "bytes": (C.REPO / f).stat().st_size} for f in srcs}})
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
