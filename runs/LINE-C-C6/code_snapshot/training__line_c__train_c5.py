"""Line C · C5 训练（化学语义条件门控）。

与 C3/C4 相同训练条件；额外要求：
  * 同 Task/Seed 的 chem_label_gate / matched / permuted_train 具备**相同初始化**、
    相同 shuffle 序列与相同超参数（初始化哈希登记）；
  * 语义条件从缓存读取（semantic / matched / permuted），标准化后输入 Gate；
  * label_gate_2m 不含 UV，也不接收任何语义条件；
  * 冻结 Encoder 与冻结语义头不进入 optimizer。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import (  # noqa: E402
    MultimodalEmbeddingDataset, load_matrix_rows, open_modality_asset)
from training.line_c.metrics import (apply_thresholds, best_f1_thresholds,  # noqa: E402
                                     f1_scores, full_metrics)
from training.line_c.models import build_from_row, count_trainable  # noqa: E402
from training.line_c.train_fusion import iter_batches, predict  # noqa: E402
from training.line_c.train_c3c4 import diagnostic_index, snapshot_code  # noqa: E402

LABELS = {"Shared14": 14, "UVSPEC15": 15}
COND = {"chem_label_gate": "semantic",
        "chem_label_gate_matched": "matched",
        "chem_label_gate_permuted_train": "permuted",
        "chem_sample_gate": "semantic",
        "label_gate_2m": None}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def state_hash(model) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def load_condition(seed: int, kind: str) -> dict:
    d = C.REPO / "cache" / "line_c" / "conditions" / f"S{seed}"
    out = {}
    if kind == "semantic":
        out["train"] = np.load(d / "semantic_train.npy")
        out["val"] = np.load(d / "semantic_val.npy")
    elif kind == "matched":
        out["train"] = np.load(d / "matched_train.npy")
        out["val"] = np.load(d / "matched_val.npy")
    elif kind == "permuted":
        s_tr = np.load(d / "semantic_train.npy")
        s_va = np.load(d / "semantic_val.npy")
        out["train"] = s_tr[np.load(d / "perm_train.npy")]
        out["val"] = s_va[np.load(d / "perm_val.npy")]
    else:
        return {}
    for k, v in out.items():
        assert np.isfinite(v).all(), f"{kind} {k} non-finite"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C5")
    ap.add_argument("--cache-dir", default="cache/line_c/embeddings")
    ap.add_argument("--experiment-id", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=8)
    args = ap.parse_args()
    out_root = Path(args.out_dir)
    if not out_root.is_absolute():
        out_root = C.REPO / out_root
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if not (out_root / "code_snapshot" / "code_snapshot_manifest.json").exists():
        snapshot_code(out_root)

    matrix = load_matrix_rows()
    if args.all:
        rows = [r for r in matrix.values()
                if r["phase"] == "C5" and r["trained"].startswith("yes")]
        rows.sort(key=lambda r: (r["fusion_architecture"], r["task"], int(r["seed"])))
    else:
        rows = [matrix[args.experiment_id]]
    cache = C.REPO / args.cache_dir

    for row in rows:
        eid = row["experiment_id"]
        run_dir = out_root / "runs" / eid
        if args.skip_existing and run_dir.exists():
            print(f"SKIP {eid}", flush=True)
            continue
        C.ensure_absent(run_dir)
        run_dir.mkdir(parents=True)
        task, L = row["task"], LABELS[row["task"]]
        seed = int(row["seed"])
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        kind = COND[row["fusion_architecture"]]
        models = [m for m in C.load_model_registry() if m["task"] == task and m["seed"] == seed]
        by_mod = {m["modality"]: m for m in models}
        need = row["modalities"].replace("|", "+").split("+")
        assets = [open_modality_asset(cache, by_mod[m]) for m in need]
        ds_tr = MultimodalEmbeddingDataset(assets, "train", C.LABELS[task]["path"])
        ds_va = MultimodalEmbeddingDataset(assets, "val", C.LABELS[task]["path"])
        cond = load_condition(seed, kind) if kind else None
        if kind:
            assert cond["train"].shape == (len(ds_tr), 15)
            assert cond["val"].shape == (len(ds_va), 15)

        model = build_from_row(row).to(device)
        init_hash = state_hash(model)
        n_train = count_trainable(model)
        if n_train != int(row["trainable_params"]):
            raise C.LineCError(f"{eid}: params {n_train} != {row['trainable_params']}")
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=args.lr, weight_decay=args.wd)
        crit = nn.BCEWithLogitsLoss()
        best_ap, best_epoch, bad, best_state = -1.0, 0, 0, None
        log, t0 = [], time.time()
        tr_idx = np.arange(len(ds_tr))
        va_idx = np.arange(len(ds_va))
        diag_idx = diagnostic_index(len(ds_tr))
        sem_train = torch.from_numpy(cond["train"]) if kind else None
        sem_val = torch.from_numpy(cond["val"]) if kind else None
        for epoch in range(1, args.epochs + 1):
            model.train()
            tot, n = 0.0, 0
            order = tr_idx.copy()
            rng.shuffle(order)
            for st in range(0, len(order), args.batch):
                chunk = order[st:st + args.batch]
                feats = {}
                for m, arr in ds_tr.arrays.items():
                    x = np.asarray(arr[chunk], dtype=np.float32)
                    x = (x - ds_tr._mean[m]) / ds_tr._std[m]
                    feats[m] = torch.from_numpy(x).to(device)
                y = torch.from_numpy(
                    np.asarray(ds_tr.labels[ds_tr.row_index[chunk]], dtype=np.float32)).to(device)
                sem = sem_train[chunk].to(device) if kind else None
                opt.zero_grad(set_to_none=True)
                loss = crit(model(feats, sem)["logits"], y)
                if not torch.isfinite(loss):
                    raise C.LineCError(f"{eid}: non-finite loss")
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.grad is not None], 1e9)
                if not torch.isfinite(gn):
                    raise C.LineCError(f"{eid}: non-finite grad")
                opt.step()
                tot += float(loss) * y.shape[0]
                n += y.shape[0]
            # validation
            model.eval()
            outs = []
            with torch.inference_mode():
                for st in range(0, len(va_idx), 4096):
                    chunk = va_idx[st:st + 4096]
                    feats = {}
                    for m, arr in ds_va.arrays.items():
                        x = np.asarray(arr[chunk], dtype=np.float32)
                        x = (x - ds_va._mean[m]) / ds_va._std[m]
                        feats[m] = torch.from_numpy(x).to(device)
                    sem = sem_val[chunk].to(device) if kind else None
                    outs.append(torch.sigmoid(model(feats, sem)["logits"]).float().cpu().numpy())
            p_va = np.concatenate(outs, 0)
            y_va = np.asarray(ds_va.labels[ds_va.row_index], dtype=np.float32)
            m = full_metrics(y_va, p_va)
            ap = m["macro_ap"]
            log.append({"epoch": epoch, "train_loss": tot / max(n, 1),
                        "val_macro_ap": ap, "val_macro_auroc": m["macro_auroc"],
                        "grad_norm": float(gn), "seconds": round(time.time() - t0, 1)})
            if ap is not None and ap > best_ap + 1e-6:
                best_ap, best_epoch, bad = ap, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    break
        model.load_state_dict(best_state)
        model.eval()
        # final predictions + gate
        outs, gates = [], []
        with torch.inference_mode():
            for st in range(0, len(va_idx), 4096):
                chunk = va_idx[st:st + 4096]
                feats = {}
                for mm, arr in ds_va.arrays.items():
                    x = np.asarray(arr[chunk], dtype=np.float32)
                    x = (x - ds_va._mean[mm]) / ds_va._std[mm]
                    feats[mm] = torch.from_numpy(x).to(device)
                sem = sem_val[chunk].to(device) if kind else None
                o = model(feats, sem)
                outs.append(torch.sigmoid(o["logits"]).float().cpu().numpy())
                if o["gate"] is not None:
                    gates.append(o["gate"].detach().float().cpu().numpy())
        p_va = np.concatenate(outs, 0)
        y_va = np.asarray(ds_va.labels[ds_va.row_index], dtype=np.float32)
        thr = best_f1_thresholds(y_va, p_va)
        if not all(v.get("verified") for v in thr.values()):
            raise C.LineCError(f"{eid}: threshold verify failed")
        metrics = full_metrics(y_va, p_va, 0.5)
        f_v = f1_scores(y_va, apply_thresholds(p_va, thr))
        # 诊断
        with torch.inference_mode():
            outs = []
            for st in range(0, len(diag_idx), 4096):
                chunk = diag_idx[st:st + 4096]
                feats = {}
                for mm, arr in ds_tr.arrays.items():
                    x = np.asarray(arr[chunk], dtype=np.float32)
                    x = (x - ds_tr._mean[mm]) / ds_tr._std[mm]
                    feats[mm] = torch.from_numpy(x).to(device)
                sem = sem_train[chunk].to(device) if kind else None
                outs.append(torch.sigmoid(model(feats, sem)["logits"]).float().cpu().numpy())
        p_diag = np.concatenate(outs, 0)
        y_diag = np.asarray(ds_tr.labels[ds_tr.row_index[diag_idx]], dtype=np.float32)

        np.save(run_dir / "validation_probabilities.npy", p_va.astype(np.float32))
        np.save(run_dir / "validation_row_index.npy", np.asarray(ds_va.row_index, np.int64))
        np.save(run_dir / "validation_labels.npy", y_va)
        if gates:
            g = np.concatenate(gates, 0)
            np.save(run_dir / "gate_validation.npy", g)
        torch.save({"model_state_dict": best_state, "config": row}, run_dir / "best_model.pt")
        with open(run_dir / "training_log.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(log[0].keys())); w.writeheader()
            w.writerows(log)
        (run_dir / "best_epoch.json").write_text(json.dumps({
            "best_epoch": best_epoch, "best_val_macro_ap": best_ap,
            "epochs_run": len(log), "reloaded_ap": metrics["macro_ap"],
            "reload_consistent": abs(metrics["macro_ap"] - best_ap) <= 1e-6}, indent=2),
            encoding="utf-8")
        (run_dir / "thresholds.json").write_text(json.dumps({
            "algorithm": "grouped_unique_scores_v2",
            "thresholds": {str(k): v for k, v in thr.items()}}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        (run_dir / "metrics.json").write_text(json.dumps({
            "validation": metrics, "validation_valf1": f_v,
            "train_diagnostic": full_metrics(y_diag, p_diag, 0.5)}, ensure_ascii=False,
            indent=2), encoding="utf-8")
        (run_dir / "config.json").write_text(json.dumps({
            "experiment_id": eid, "matrix_row": row, "semantic_kind": kind,
            "lr": args.lr, "wd": args.wd, "batch": args.batch,
            "epochs": args.epochs, "patience": args.patience, "seed": seed,
            "init_state_sha256": init_hash, "trainable_params": n_train,
            "device": str(device)}, ensure_ascii=False, indent=2), encoding="utf-8")
        gate_meta = None
        if gates:
            g = np.load(run_dir / "gate_validation.npy")
            gate_meta = {"shape": list(g.shape), "finite": bool(np.isfinite(g).all()),
                         "row_sum_ok": bool(np.allclose(
                             g.sum(-2 if g.ndim == 3 else 1), 1.0, atol=1e-5)),
                         "sha256": sha(run_dir / "gate_validation.npy"),
                         "row_index_sha256": sha(run_dir / "validation_row_index.npy"),
                         "aligned_to": "validation_row_index.npy"}
        manifest = {"schema": "line-c/c5/run-manifest/v1", "experiment_id": eid,
                    "created_at": datetime.now().astimezone().isoformat(),
                    "task": task, "seed": seed, "config": row["fusion_architecture"],
                    "semantic_kind": kind, "init_state_sha256": init_hash,
                    "trainable_params": n_train, "params_match": True,
                    "n_train": len(ds_tr), "n_val": len(ds_va),
                    "gate": gate_meta,
                    "outputs": {p.name: sha(p) for p in [
                        run_dir / "best_model.pt", run_dir / "validation_probabilities.npy",
                        run_dir / "validation_labels.npy", run_dir / "thresholds.json",
                        run_dir / "training_log.csv"]},
                    "seconds": round(time.time() - t0, 1)}
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"experiment_id": eid, "best_epoch": best_epoch,
                          "best_ap": best_ap, "epochs": len(log),
                          "seconds": manifest["seconds"], "params": n_train,
                          "init": init_hash[:16], "gate": gate_meta["shape"] if gate_meta else None},
                         ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
