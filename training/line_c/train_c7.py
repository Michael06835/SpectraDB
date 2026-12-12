"""Line C · C7 训练（concat_proj / capacity_matched_mlp）。

与 C2–C6 相同的训练政策；额外记录初始化哈希与每 epoch 实际 shuffle 序列哈希。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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
    MultimodalEmbeddingDataset, open_modality_asset)
from training.line_c.metrics import (apply_thresholds, best_f1_thresholds,  # noqa: E402
                                     f1_scores, full_metrics)
from training.line_c.models import build_from_row, count_trainable  # noqa: E402
from training.line_c.train_fusion import iter_batches, predict  # noqa: E402
from training.line_c.train_c3c4 import diagnostic_index, snapshot_code  # noqa: E402

LAB = {"Shared14": 14, "UVSPEC15": 15}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def state_hash(model) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C7")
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
    from training.line_c.datasets.multimodal_embedding_dataset import load_matrix_rows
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
                if r["phase"] == "C7" and r["trained"].startswith("yes")]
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
        task, L = row["task"], LAB[row["task"]]
        seed = int(row["seed"])
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        entries = [e for e in C.load_model_registry()
                   if e["task"] == task and int(e["seed"]) == seed]
        by = {e["modality"]: e for e in entries}
        need = row["modalities"].replace("|", "+").split("+")
        assets = [open_modality_asset(cache, by[m]) for m in need]
        ds_tr = MultimodalEmbeddingDataset(assets, "train", C.LABELS[task]["path"])
        ds_va = MultimodalEmbeddingDataset(assets, "val", C.LABELS[task]["path"])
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
        tr_idx = np.arange(len(ds_tr)); va_idx = np.arange(len(ds_va))
        diag_idx = diagnostic_index(len(ds_tr))
        shuffle_hashes = []
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = tr_idx.copy(); rng.shuffle(order)
            shuffle_hashes.append(hashlib.sha256(order.tobytes()).hexdigest())
            tot, n = 0.0, 0
            for feats, y, _ in iter_batches(ds_tr, order, args.batch, device,
                                            shuffle=False):
                opt.zero_grad(set_to_none=True)
                loss = crit(model(feats, None)["logits"], y)
                if not torch.isfinite(loss):
                    raise C.LineCError(f"{eid}: non-finite loss")
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.grad is not None], 1e9)
                if not torch.isfinite(gn):
                    raise C.LineCError(f"{eid}: non-finite grad")
                opt.step()
                tot += float(loss) * y.shape[0]; n += y.shape[0]
            p_va = predict(model, ds_va, va_idx, 4096, device)
            m = full_metrics(np.asarray(ds_va.labels[ds_va.row_index]), p_va)
            ap = m["macro_ap"]
            log.append({"epoch": epoch, "train_loss": tot / max(n, 1),
                        "val_macro_ap": ap, "val_macro_auroc": m["macro_auroc"],
                        "shuffle_sha256": shuffle_hashes[-1],
                        "seconds": round(time.time() - t0, 1)})
            if ap is not None and ap > best_ap + 1e-6:
                best_ap, best_epoch, bad = ap, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    break
        model.load_state_dict(best_state); model.eval()
        p_va = predict(model, ds_va, va_idx, 4096, device)
        y_va = np.asarray(ds_va.labels[ds_va.row_index], np.float32)
        thr = best_f1_thresholds(y_va, p_va)
        if not all(v.get("verified") for v in thr.values()):
            raise C.LineCError(f"{eid}: threshold verify")
        metrics = full_metrics(y_va, p_va, 0.5)
        f_v = f1_scores(y_va, apply_thresholds(p_va, thr))
        p_diag = predict(model, ds_tr, diag_idx, 4096, device)
        y_diag = np.asarray(ds_tr.labels[ds_tr.row_index[diag_idx]], np.float32)
        np.save(run_dir / "validation_probabilities.npy", p_va.astype(np.float32))
        np.save(run_dir / "validation_row_index.npy", np.asarray(ds_va.row_index, np.int64))
        np.save(run_dir / "validation_labels.npy", y_va)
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
            "thresholds": {str(k): v for k, v in thr.items()}}, ensure_ascii=False,
            indent=2), encoding="utf-8")
        (run_dir / "metrics.json").write_text(json.dumps({
            "validation": metrics, "validation_valf1": f_v,
            "train_diagnostic": full_metrics(y_diag, p_diag, 0.5)}, ensure_ascii=False,
            indent=2), encoding="utf-8")
        (run_dir / "config.json").write_text(json.dumps({
            "experiment_id": eid, "matrix_row": row, "lr": args.lr, "wd": args.wd,
            "batch": args.batch, "epochs": args.epochs, "patience": args.patience,
            "seed": seed, "init_state_sha256": init_hash,
            "trainable_params": n_train, "device": str(device),
            "shuffle_policy": "default_rng(seed).shuffle 逐 epoch 记录实际序列哈希"},
            ensure_ascii=False, indent=2), encoding="utf-8")
        manifest = {"schema": "line-c/c7/run-manifest/v1", "experiment_id": eid,
                    "created_at": datetime.now().astimezone().isoformat(),
                    "task": task, "config": row["fusion_architecture"], "seed": seed,
                    "init_state_sha256": init_hash,
                    "shuffle_hashes_sha256": hashlib.sha256(
                        "".join(shuffle_hashes).encode()).hexdigest(),
                    "shuffle_hashes": shuffle_hashes,
                    "trainable_params": n_train, "params_match": True,
                    "n_train": len(ds_tr), "n_val": len(ds_va),
                    "outputs": {p.name: sha(p) for p in [
                        run_dir / "best_model.pt", run_dir / "validation_probabilities.npy",
                        run_dir / "validation_labels.npy", run_dir / "thresholds.json",
                        run_dir / "training_log.csv"]},
                    "seconds": round(time.time() - t0, 1)}
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"experiment_id": eid, "best_epoch": best_epoch,
                          "best_ap": best_ap, "epochs": len(log),
                          "seconds": manifest["seconds"], "params": n_train},
                         ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
