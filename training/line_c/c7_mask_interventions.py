"""C7 正式模态遮蔽干预（12 条件）：复用 C5 chem_label_gate checkpoint，不重训。"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c import condition_loader as CL  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import (  # noqa: E402
    MultimodalEmbeddingDataset, load_matrix_rows, open_modality_asset)
from training.line_c.metrics import (apply_thresholds, best_f1_thresholds,  # noqa: E402
                                     f1_scores, full_metrics)
from training.line_c.models import build_from_row  # noqa: E402

R = C.REPO
LAB = {"Shared14": 14, "UVSPEC15": 15}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C7")
    args = ap.parse_args()
    out = R / args.out_dir
    matrix = load_matrix_rows()
    rows = [r for r in matrix.values()
            if r["phase"] == "C7" and not r["trained"].startswith("yes")]
    val_ri = C.load_split("val")
    cache = R / "cache/line_c/embeddings"
    results = []
    for row in rows:
        eid = row["experiment_id"]
        task, seed = row["task"], int(row["seed"])
        mask = "IR" if "MASK-IR" in eid else "UVVIS"
        src_id = f"LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS-{task}-S{seed}"
        ck = R / "runs/LINE-C-C5/runs" / src_id / "best_model.pt"
        obj = torch.load(ck, map_location="cpu", weights_only=False)
        model = build_from_row(matrix[src_id]).cpu()
        model.load_state_dict(obj["model_state_dict"])
        model.eval()
        entries = [e for e in C.load_model_registry()
                   if e["task"] == task and int(e["seed"]) == seed]
        by = {e["modality"]: e for e in entries}
        need = row["modalities"].replace("|", "+").split("+")
        assets = [open_modality_asset(cache, by[m]) for m in need]
        ds = MultimodalEmbeddingDataset(assets, "val", C.LABELS[task]["path"])
        sem = CL.load_split_condition(seed, "val", "semantic")
        outs, gates = [], []
        with torch.inference_mode():
            for st in range(0, len(ds), 4096):
                chunk = np.arange(st, min(st + 4096, len(ds)))
                feats = {m: torch.from_numpy(
                    (np.asarray(arr[chunk], np.float32) - ds._mean[m]) / ds._std[m])
                    for m, arr in ds.arrays.items()}
                o = model(feats, torch.from_numpy(sem[chunk]), mask=mask)
                outs.append(torch.sigmoid(o["logits"]).float().numpy())
                gates.append(o["gate"].float().numpy())
        p = np.concatenate(outs, 0).astype(np.float32)
        g = np.concatenate(gates, 0).astype(np.float32)
        y = np.asarray(np.load(C.LABELS[task]["path"])[val_ri], np.float32)
        # 干预不变性（前 512 行）
        idx = np.arange(512)
        feats0 = {m: torch.from_numpy(
            (np.asarray(arr[idx], np.float32) - ds._mean[m]) / ds._std[m])
            for m, arr in ds.arrays.items()}
        f2 = {k: v.clone() for k, v in feats0.items()}
        f2[model.modalities[model._masked_index(mask)]] = torch.randn_like(
            f2[model.modalities[model._masked_index(mask)]]) * 2
        s1 = torch.from_numpy(sem[idx]); s2 = torch.randn_like(s1) * 3
        with torch.inference_mode():
            a = model(feats0, s1, mask=mask)
            b = model(f2, s1, mask=mask)
            c = model(feats0, s2, mask=mask)
            d = model(f2, s2, mask=mask)
        if mask == "UVVIS":
            inv = max(float((a["logits"] - x["logits"]).abs().max())
                      for x in (b, c, d))
        else:
            # MASK-IR 保留 UV 语义条件，只检验被遮蔽 Embedding 不泄漏
            inv = float((a["logits"] - b["logits"]).abs().max())
        col = float(a["gate"][..., model._masked_index(mask)].abs().max())
        rs = float((a["gate"].sum(2) - 1).abs().max())
        normal = np.load(R / "runs/LINE-C-C5/runs" / src_id
                         / "validation_probabilities.npy")
        thr = json.loads((R / "runs/LINE-C-C5/runs" / src_id / "thresholds.json")
                         .read_text(encoding="utf-8"))["thresholds"]
        thr = {int(k): v for k, v in thr.items()}
        m05 = full_metrics(y, p, 0.5)
        mf = f1_scores(y, apply_thresholds(p, thr))
        mn = full_metrics(y, normal, 0.5)
        nf = f1_scores(y, apply_thresholds(normal, thr))
        dd = out / "conditions" / eid
        dd.mkdir(parents=True, exist_ok=True)
        np.save(dd / "validation_probabilities.npy", p)
        np.save(dd / "gate_validation.npy", g)
        np.save(dd / "validation_row_index.npy", np.asarray(val_ri, np.int64))
        np.save(dd / "validation_labels.npy", y)
        mrec = {"schema": "line-c/c7/intervention-manifest/v1", "experiment_id": eid,
                "created_at": datetime.now().astimezone().isoformat(),
                "source_normal_model": src_id,
                "source_checkpoint_sha256": sha(ck),
                "mask": mask, "task": task, "seed": seed,
                "semantic_sha256": sha(R / "cache/line_c/conditions" / f"S{seed}"
                                       / "semantic_val.npy"),
                "normal_probabilities_sha256": sha(R / "runs/LINE-C-C5/runs" / src_id
                                                   / "validation_probabilities.npy"),
                "invariance": {"max_logit_change": inv, "masked_col_max": col,
                               "row_sum_max_err": rs,
                               "pass": inv <= 1e-5 and col == 0.0 and rs <= 1e-5},
                "metrics_0.5": m05, "metrics_frozen_valf1": mf,
                "normal_metrics_0.5": mn, "normal_metrics_frozen_valf1": nf,
                "threshold_policy": "固定0.5 + 正常模型冻结 Val-F1（不重新拟合）"}
        (dd / "metrics.json").write_text(json.dumps(mrec, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
        results.append({"experiment_id": eid, "mask": mask,
                        "delta_macro_ap_normal_minus_masked": mn["macro_ap"] - m05["macro_ap"],
                        "invariance_pass": mrec["invariance"]["pass"]})
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    (out / "intervention_summary.json").write_text(json.dumps({
        "n": len(results), "results": results,
        "all_invariance_pass": all(r["invariance_pass"] for r in results)},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n": len(results),
                      "all_invariance_pass": all(r["invariance_pass"] for r in results)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
