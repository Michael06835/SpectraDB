"""Line C · 融合头训练（C2，仅新增分类头/融合头；Encoder 冻结）。

用法：
    python training/line_c/train_fusion.py --experiment-id LC-C2-CONCAT_MLP-... 
    python training/line_c/train_fusion.py --all-c2

产物（每个 run 独立目录，写前断言不存在）：
    config.json / training_log.csv / best_model.pt / best_epoch.json /
    validation_probabilities.npy / validation_row_index.npy / validation_labels.npy /
    thresholds.json / metrics.json / run_manifest.json
"""
from __future__ import annotations

import argparse
import csv
import json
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
from training.line_c.metrics import best_f1_thresholds, full_metrics  # noqa: E402
from training.line_c.models import build_from_row, count_trainable  # noqa: E402

LABELS = {"Shared14": 14, "UVSPEC15": 15}


def iter_batches(ds, indices, batch, device, shuffle=False, rng=None):
    idx = np.asarray(indices)
    if shuffle:
        idx = idx.copy()
        rng.shuffle(idx)
    for st in range(0, len(idx), batch):
        chunk = idx[st:st + batch]
        feats = {}
        for m, arr in ds.arrays.items():
            x = np.asarray(arr[chunk], dtype=np.float32)
            x = (x - ds._mean[m]) / ds._std[m]
            feats[m] = torch.from_numpy(x).to(device, non_blocking=True)
        y = np.asarray(ds.labels[ds.row_index[chunk]], dtype=np.float32)
        yield feats, torch.from_numpy(y).to(device), chunk


@torch.inference_mode()
def predict(model, ds, indices, batch, device):
    model.eval()
    out = np.zeros((len(indices), model.n_labels), dtype=np.float32)
    pos = 0
    for feats, _, _ in iter_batches(ds, indices, batch, device, shuffle=False):
        sem = None
        logits = model(feats, sem)["logits"]
        p = torch.sigmoid(logits).float().cpu().numpy()
        out[pos:pos + p.shape[0]] = p
        pos += p.shape[0]
    return out


def train_one(row: dict, cache_dir: Path, out_root: Path, device, args) -> dict:
    eid = row["experiment_id"]
    run_dir = out_root / "runs" / eid
    C.ensure_absent(run_dir)
    run_dir.mkdir(parents=True)
    task = row["task"]
    L = LABELS[task]
    seed = int(row["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    matrix = load_matrix_rows()
    models = [m for m in C.load_model_registry() if m["task"] == task
              and m["seed"] == seed]
    by_mod = {m["modality"]: m for m in models}
    need = row["modalities"].replace("|", "+").split("+")
    assets = [open_modality_asset(cache_dir, by_mod[m]) for m in need]
    ds_tr = MultimodalEmbeddingDataset(assets, "train", C.LABELS[task]["path"])
    ds_va = MultimodalEmbeddingDataset(assets, "val", C.LABELS[task]["path"])
    tr_idx = np.arange(len(ds_tr))
    va_idx = np.arange(len(ds_va))

    model = build_from_row(row).to(device)
    n_train = count_trainable(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=args.wd)
    crit = nn.BCEWithLogitsLoss()
    best_ap, best_epoch, bad = -1.0, 0, 0
    best_state = None
    log = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for feats, y, _ in iter_batches(ds_tr, tr_idx, args.batch, device,
                                        shuffle=True, rng=rng):
            opt.zero_grad(set_to_none=True)
            logits = model(feats, None)["logits"]
            loss = crit(logits, y)
            loss.backward()
            if not torch.isfinite(loss):
                raise C.LineCError(f"{eid}: non-finite loss at epoch {epoch}")
            opt.step()
            tot += float(loss.item()) * y.shape[0]
            n += y.shape[0]
        p_va = predict(model, ds_va, va_idx, 4096, device)
        m = full_metrics(np.asarray(ds_va.labels[ds_va.row_index]), p_va)
        ap = m["macro_ap"]
        log.append({"epoch": epoch, "train_loss": tot / max(n, 1),
                    "val_macro_ap": ap, "val_macro_auroc": m["macro_auroc"],
                    "val_micro_f1_0.5": m["micro_f1"],
                    "seconds": round(time.time() - t0, 1)})
        if ap is not None and ap > best_ap + 1e-6:
            best_ap, best_epoch, bad = ap, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    if best_state is None:
        raise C.LineCError(f"{eid}: no finite validation metric")
    model.load_state_dict(best_state)
    model.eval()
    p_va = predict(model, ds_va, va_idx, 4096, device)
    y_va = np.asarray(ds_va.labels[ds_va.row_index], dtype=np.float32)
    thr = best_f1_thresholds(y_va, p_va)
    metrics = full_metrics(y_va, p_va, 0.5)
    # 训练集子样本指标（过拟合诊断）
    sub = rng.choice(len(ds_tr), size=min(20000, len(ds_tr)), replace=False)
    p_tr = predict(model, ds_tr, np.sort(sub), 4096, device)
    y_tr = np.asarray(ds_tr.labels[ds_tr.row_index[np.sort(sub)]], dtype=np.float32)
    tr_metrics = full_metrics(y_tr, p_tr, 0.5)

    np.save(run_dir / "validation_probabilities.npy", p_va.astype(np.float32))
    np.save(run_dir / "validation_row_index.npy",
            np.asarray(ds_va.row_index, dtype=np.int64))
    np.save(run_dir / "validation_labels.npy", y_va.astype(np.float32))
    torch.save({"model_state_dict": best_state,
                "config": row}, run_dir / "best_model.pt")
    with open(run_dir / "training_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader(); w.writerows(log)
    (run_dir / "best_epoch.json").write_text(json.dumps({
        "best_epoch": best_epoch, "best_val_macro_ap": best_ap,
        "epochs_run": len(log), "patience": args.patience}, indent=2), encoding="utf-8")
    (run_dir / "thresholds.json").write_text(json.dumps({
        "policy": "validation_f1_per_label", "thresholds": {str(k): v for k, v in thr.items()}
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps({
        "validation": metrics, "train_subsample": tr_metrics,
        "threshold_optimization_note": "阈值在 Validation 上拟合，非概率校准"},
        ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps({
        "experiment_id": eid, "matrix_row": row, "optimizer": "AdamW",
        "lr": args.lr, "weight_decay": args.wd, "batch_size": args.batch,
        "max_epochs": args.epochs, "patience": args.patience, "seed": seed,
        "loss": "BCEWithLogitsLoss", "selection": "validation_macro_ap",
        "encoder_frozen": True, "trainable_params": n_train,
        "device": str(device)}, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "schema": "line-c/c2/run-manifest/v1",
        "experiment_id": eid, "created_at": datetime.now().astimezone().isoformat(),
        "task": task, "modalities": row["modalities"], "seed": seed,
        "trainable_params": n_train, "matrix_trainable_params": int(row["trainable_params"]),
        "params_match": n_train == int(row["trainable_params"]),
        "n_train": len(ds_tr), "n_val": len(ds_va),
        "assets": [{"experiment_id": a.experiment_id,
                    "row_index_train_sha256": C.sha256_file(
                        a.base / "row_index_train.npy"),
                    "row_index_val_sha256": C.sha256_file(a.base / "row_index_val.npy")}
                   for a in assets],
        "outputs": {p.name: C.sha256_file(p) for p in
                    [run_dir / "best_model.pt", run_dir / "validation_probabilities.npy",
                     run_dir / "validation_labels.npy", run_dir / "thresholds.json",
                     run_dir / "training_log.csv"]},
        "seconds": round(time.time() - t0, 1),
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"experiment_id": eid, "best_epoch": best_epoch, "best_ap": best_ap,
            "epochs": len(log), "seconds": manifest["seconds"],
            "params": n_train, "params_match": manifest["params_match"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C2")
    ap.add_argument("--cache-dir", default="cache/line_c/embeddings")
    ap.add_argument("--experiment-id", default=None)
    ap.add_argument("--all-c2", action="store_true")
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
    cache = Path(args.cache_dir)
    if not cache.is_absolute():
        cache = C.REPO / cache
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    matrix = load_matrix_rows()
    if args.all_c2:
        rows = [r for r in matrix.values()
                if r["trained"].startswith("yes") and r["phase"] == "C2"]
        rows.sort(key=lambda r: (r["task"], r["fusion_architecture"], r["modalities"],
                                 int(r["seed"])))
    elif args.experiment_id:
        rows = [matrix[args.experiment_id]]
    else:
        raise SystemExit("specify --experiment-id or --all-c2")
    results, skipped = [], []
    for i, row in enumerate(rows, 1):
        run_dir = out_root / "runs" / row["experiment_id"]
        if args.skip_existing and run_dir.exists():
            skipped.append(row["experiment_id"])
            print(f"[{i}/{len(rows)}] SKIP {row['experiment_id']}", flush=True)
            continue
        print(f"[{i}/{len(rows)}] {row['experiment_id']}", flush=True)
        rec = train_one(row, cache, out_root, device, args)
        results.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    if args.all_c2:
        summary_path = out_root / "training_summary.json"
        C.ensure_absent(summary_path)
        summary_path.write_text(json.dumps({"n_runs": len(results),
                                            "n_skipped": len(skipped),
                                            "skipped": skipped,
                                            "results": results},
                                           ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n_runs": len(results), "n_skipped": len(skipped)}, indent=2))


if __name__ == "__main__":
    main()
