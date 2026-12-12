"""C6-pre 遮蔽回归：极小权重、已训练 C4/C5 checkpoint、双头模型、注意力路径。"""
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
LAB = {"Shared14": 14, "UVSPEC15": 15}
RES = []


def rec(name, ok, detail=None):
    RES.append({"test": name, "pass": bool(ok), "detail": detail or {}})


def val_feats(task, seed, n=256):
    entries = [e for e in C.load_model_registry() if e["task"] == task and e["seed"] == seed]
    assets = [open_modality_asset(R / "cache/line_c/embeddings", e) for e in entries]
    ds = MultimodalEmbeddingDataset(assets, "val", C.LABELS[task]["path"])
    idx = np.arange(min(n, len(ds)))
    return {m: torch.from_numpy((np.asarray(arr[idx], np.float32) - ds._mean[m]) / ds._std[m])
            for m, arr in ds.arrays.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C6-PRE")
    args = ap.parse_args()
    out = R / args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    # 1) _mask_weights 直接数值
    m = FusionModel("label_gate", ["ir", "raman", "uvvis"], 14)
    cases = [([1e-30, 1e-30, 1.0], [0.5, 0.5, 0.0]),
             ([1e-30, 3e-30, 1.0], [0.25, 0.75, 0.0]),
             ([1e-6, 3e-6, 1.0], [0.25, 0.75, 0.0]),
             ([0.0, 0.0, 1.0], [0.5, 0.5, 0.0]),
             ([1.0, 0.0, 0.0], [1.0, 0.0, 0.0])]
    for w, exp in cases:
        got = m._mask_weights(torch.tensor([w], dtype=torch.float32), "UVVIS")[0].tolist()
        rec(f"mask_weights_{w}", all(abs(a - b) <= 1e-6 for a, b in zip(got, exp)),
            {"got": got, "expected": exp})

    # 2) mask=None 数值一致（随机权重，非零）
    torch.manual_seed(3)
    feats = {k: torch.randn(8, 256) for k in ("ir", "raman", "uvvis")}
    g0 = m(feats, None)["gate"]
    rec("mask_none_uniform_weights", bool(torch.allclose(g0.sum(2), torch.ones(8, 14),
                                                         atol=1e-6)))

    # 3) 已训练 C4 / C5 checkpoint：三种遮蔽 + 双通路扰动
    ckpts = [("C4", f"LC-C4-LABEL_GATE-IR_Raman_UVVIS-{t}-S{s}",
              R / "runs/LINE-C-C4/runs", t, s, "label_gate") for t in ("Shared14", "UVSPEC15")
             for s in (42, 123, 2026)]
    ckpts += [("C5", f"LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS-{t}-S{s}",
               R / "runs/LINE-C-C5/runs", t, s, "chem_label_gate")
              for t in ("Shared14", "UVSPEC15") for s in (42, 123, 2026)]
    for tag, eid, base, task, seed, cfg in ckpts:
        obj = torch.load(base / eid / "best_model.pt", map_location="cpu", weights_only=False)
        model = FusionModel(cfg, ["ir", "raman", "uvvis"], LAB[task],
                            semantic=(cfg == "chem_label_gate"))
        model.load_state_dict(obj["model_state_dict"])
        model.eval()
        f = val_feats(task, seed, 128)
        if cfg == "chem_label_gate":
            sem_np = np.load(R / "cache/line_c/conditions" / f"S{seed}" /
                             "semantic_val.npy")[:128]
            sem = torch.from_numpy(np.array(sem_np, dtype=np.float32))
        else:
            sem = None
        with torch.no_grad():
            saved = np.load(base / eid / "validation_probabilities.npy")[:128]
            p0 = torch.sigmoid(model(f, sem)["logits"]).numpy()
            diff_none = float(np.abs(p0 - saved).max())
            ok = diff_none <= 1e-4
            for mask, mod in (("UVVIS", "uvvis"), ("IR", "ir"), ("Raman", "raman")):
                f2 = {k: v.clone() for k, v in f.items()}
                f2[mod] = torch.randn_like(f2[mod]) * 2
                o1 = model(f, sem, mask=mask)
                o2 = model(f2, sem, mask=mask)
                if mask == "UVVIS" and sem is not None:
                    o3 = model(f, torch.randn_like(sem) * 3, mask=mask)
                    o4 = model(f2, torch.randn_like(sem) * 3, mask=mask)
                    same = all(float((a["logits"] - b["logits"]).abs().max()) <= 1e-5
                               for a, b in ((o1, o3), (o1, o4), (o2, o3), (o2, o4)))
                else:
                    same = float((o1["logits"] - o2["logits"]).abs().max()) <= 1e-5
                g = o1["gate"]
                mi = model.modalities.index(mod)
                ok &= same and float(g[..., mi].abs().max()) == 0.0
                ok &= float((g.sum(2) - 1).abs().max()) <= 1e-5
        rec(f"{tag}_checkpoint_{task}_S{seed}", ok,
            {"no_mask_prob_diff": diff_none})

    # 4) 双头化学模型（随机非零 Gate）遮蔽：Embedding 与 semantic 同时扰动
    torch.manual_seed(5)
    dh = FusionModel("aux_dualhead_chem_label", ["ir", "raman", "uvvis"], 14,
                     aux_labels=15, semantic=True)
    with torch.no_grad():
        for p_ in dh.gate.parameters():
            p_.normal_(0, 0.7)
    dh.eval()
    f = {k: torch.randn(16, 256) for k in ("ir", "raman", "uvvis")}
    s1, s2 = torch.randn(16, 15), torch.randn(16, 15) * 4
    f2 = dict(f); f2["uvvis"] = torch.randn(16, 256)
    with torch.no_grad():
        base = dh(f, s1, mask="UVVIS")
        for a, b in ((f, s1), (f2, s1), (f, s2), (f2, s2)):
            o = dh(a, b, mask="UVVIS")
            rec(f"dualhead_mask_invariance_{len(RES)}",
                float((base["logits"] - o["logits"]).abs().max()) <= 1e-5
                and float((base["aux_logits"] - o["aux_logits"]).abs().max()) <= 1e-5)
        rec("dualhead_uv_col_zero", float(base["gate"][..., 2].abs().max()) == 0.0)
        rec("dualhead_row_sum", float((base["gate"].sum(2) - 1).abs().max()) <= 1e-5)

    # 5) generic_attention 遮蔽路径
    torch.manual_seed(7)
    at = FusionModel("generic_attention", ["ir", "raman", "uvvis"], 14).eval()
    fa = {k: torch.randn(8, 256) for k in ("ir", "raman", "uvvis")}
    fa2 = dict(fa); fa2["uvvis"] = torch.randn(8, 256)
    with torch.no_grad():
        o1 = at(fa, None, mask="UVVIS")
        o2 = at(fa2, None, mask="UVVIS")
    rec("attention_mask_invariance",
        float((o1["logits"] - o2["logits"]).abs().max()) <= 1e-5)
    rec("attention_masked_key_zero", float(o1["gate"][:, :, 2].abs().max()) == 0.0)
    rec("attention_row_sum", float((o1["gate"].sum(-1) - 1).abs().max()) <= 1e-5)

    report = {"schema": "line-c/c6-pre/mask-regression/v2",
              "n_tests": len(RES), "n_pass": sum(1 for r in RES if r["pass"]),
              "failed": [r["test"] for r in RES if not r["pass"]],
              "status": "PASS" if all(r["pass"] for r in RES) else "FAIL",
              "results": RES}
    p = out / "mask_regression_report.json"
    if p.exists():
        p.unlink()
    p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n_tests": report["n_tests"], "n_pass": report["n_pass"],
                      "failed": report["failed"]}, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
