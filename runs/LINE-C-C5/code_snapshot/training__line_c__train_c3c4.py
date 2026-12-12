"""Line C · C3/C4 训练（静态权重 / 样本门控 / 通用注意力 / 标签门控）。

与 C2 训练条件一致：AdamW、lr 1e-3、wd 1e-4、batch 512、max 50 epoch、
patience 8、BCEWithLogitsLoss、Validation Macro-AP 选模、Train-only z-score、冻结 CNN。

额外产物：Validation gate/attention 张量（逐行与 row_index 对齐）、
固定 Train 诊断索引（独立于训练 RNG）、训练前源码快照与哈希。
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

LABELS = {"Shared14": 14, "UVSPEC15": 15}
DIAG_SEED = 20261208
DIAG_N = 20000
SNAP_FILES = [
    "training/line_c/common.py", "training/line_c/metrics.py",
    "training/line_c/bootstrap_ap.py", "training/line_c/validation_stats.py",
    "training/line_c/canonical.py", "training/line_c/models/fusion.py",
    "training/line_c/models/__init__.py", "training/line_c/train_fusion.py",
    "training/line_c/train_c3c4.py",
    "training/line_c/datasets/multimodal_embedding_dataset.py",
    "training/line_c/train_c5.py", "training/line_c/build_c5_conditions.py",
    "training/line_c/mask_regression.py", "training/line_c/c3c4_analysis.py",
]


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def snapshot_code(out_root: Path) -> dict:
    d = out_root / "code_snapshot"
    d.mkdir(parents=True, exist_ok=True)
    rec = {}
    for rel in SNAP_FILES:
        src = C.REPO / rel
        dst = d / rel.replace("/", "__")
        shutil.copyfile(src, dst)
        rec[rel] = {"sha256": sha(src), "snapshot_sha256": sha(dst),
                    "bytes": src.stat().st_size}
    for rel, meta in rec.items():
        assert meta["sha256"] == meta["snapshot_sha256"], rel
    (d / "code_snapshot_manifest.json").write_text(json.dumps({
        "schema": "line-c/c3c4/code-snapshot/v1",
        "created_at": datetime.now().astimezone().isoformat(),
        "note": "训练前复制的实际执行源码；训练后必须与快照一致",
        "files": rec}, ensure_ascii=False, indent=2), encoding="utf-8")
    return rec


def diagnostic_index(n: int) -> np.ndarray:
    rng = np.random.default_rng(DIAG_SEED)
    idx = rng.choice(n, size=min(DIAG_N, n), replace=False)
    return np.sort(idx).astype(np.int64)


@torch.inference_mode()
def collect_gate(model, ds, indices, batch, device):
    model.eval()
    chunks = []
    for feats, _, _ in iter_batches(ds, indices, batch, device, shuffle=False):
        g = model(feats, None)["gate"]
        if g is None:
            continue
        chunks.append(g.detach().float().cpu().numpy())
    if not chunks:
        return None
    return np.concatenate(chunks, 0).astype(np.float32)


def train_one(row: dict, cache: Path, out_root: Path, device, args) -> dict:
    eid = row["experiment_id"]
    run_dir = out_root / "runs" / eid
    C.ensure_absent(run_dir)
    run_dir.mkdir(parents=True)
    task, L = row["task"], LABELS[row["task"]]
    seed = int(row["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    models = [m for m in C.load_model_registry() if m["task"] == task and m["seed"] == seed]
    by_mod = {m["modality"]: m for m in models}
    need = row["modalities"].replace("|", "+").split("+")
    assets = [open_modality_asset(cache, by_mod[m]) for m in need]
    ds_tr = MultimodalEmbeddingDataset(assets, "train", C.LABELS[task]["path"])
    ds_va = MultimodalEmbeddingDataset(assets, "val", C.LABELS[task]["path"])
    tr_idx = np.arange(len(ds_tr))
    va_idx = np.arange(len(ds_va))
    diag_idx = diagnostic_index(len(ds_tr))

    model = build_from_row(row).to(device)
    n_train = count_trainable(model)
    if n_train != int(row["trainable_params"]):
        raise C.LineCError(f"{eid}: params {n_train} != matrix {row['trainable_params']}")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=args.wd)
    crit = nn.BCEWithLogitsLoss()
    best_ap, best_epoch, bad, best_state = -1.0, 0, 0, None
    log, t0 = [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for feats, y, _ in iter_batches(ds_tr, tr_idx, args.batch, device,
                                        shuffle=True, rng=rng):
            opt.zero_grad(set_to_none=True)
            loss = crit(model(feats, None)["logits"], y)
            if not torch.isfinite(loss):
                raise C.LineCError(f"{eid}: non-finite loss at epoch {epoch}")
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.grad is not None], 1e9)
            if not torch.isfinite(gn):
                raise C.LineCError(f"{eid}: non-finite gradient at epoch {epoch}")
            opt.step()
            tot += float(loss.item()) * y.shape[0]
            n += y.shape[0]
        p_va = predict(model, ds_va, va_idx, 4096, device)
        m = full_metrics(np.asarray(ds_va.labels[ds_va.row_index]), p_va)
        ap = m["macro_ap"]
        log.append({"epoch": epoch, "train_loss": tot / max(n, 1),
                    "val_macro_ap": ap, "val_macro_auroc": m["macro_auroc"],
                    "val_micro_f1_0.5": m["micro_f1"],
                    "grad_norm": float(gn), "seconds": round(time.time() - t0, 1)})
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
    if not all(v.get("verified") for v in thr.values()):
        raise C.LineCError(f"{eid}: threshold verification failed")
    metrics = full_metrics(y_va, p_va, 0.5)
    pred_v = apply_thresholds(p_va, thr)
    f_v = f1_scores(y_va, pred_v)
    # 固定诊断索引（Train-only 前向）
    p_diag = predict(model, ds_tr, diag_idx, 4096, device)
    y_diag = np.asarray(ds_tr.labels[ds_tr.row_index[diag_idx]], dtype=np.float32)
    diag_metrics = full_metrics(y_diag, p_diag, 0.5)
    gate = collect_gate(model, ds_va, va_idx, 4096, device)

    np.save(run_dir / "validation_probabilities.npy", p_va.astype(np.float32))
    np.save(run_dir / "validation_row_index.npy", np.asarray(ds_va.row_index, dtype=np.int64))
    np.save(run_dir / "validation_labels.npy", y_va.astype(np.float32))
    if gate is not None:
        np.save(run_dir / "gate_validation.npy", gate)
    torch.save({"model_state_dict": best_state, "config": row},
               run_dir / "best_model.pt")
    with open(run_dir / "training_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys())); w.writeheader()
        w.writerows(log)
    (run_dir / "best_epoch.json").write_text(json.dumps({
        "best_epoch": best_epoch, "best_val_macro_ap": best_ap,
        "epochs_run": len(log), "patience": args.patience,
        "reloaded_ap": metrics["macro_ap"],
        "reload_consistent": abs(metrics["macro_ap"] - best_ap) <= 1e-6}, indent=2),
        encoding="utf-8")
    (run_dir / "thresholds.json").write_text(json.dumps({
        "algorithm": "grouped_unique_scores_v2",
        "policy": "validation_f1_per_label",
        "thresholds": {str(k): v for k, v in thr.items()}}, ensure_ascii=False,
        indent=2), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps({
        "validation": metrics, "validation_valf1": f_v,
        "train_diagnostic": diag_metrics,
        "threshold_optimization_note": "阈值在 Validation 上拟合，非概率校准",
        "diagnostic_note": "固定诊断索引（seed 20261208），与训练 RNG 独立"},
        ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps({
        "experiment_id": eid, "matrix_row": row, "optimizer": "AdamW",
        "lr": args.lr, "weight_decay": args.wd, "batch_size": args.batch,
        "max_epochs": args.epochs, "patience": args.patience, "seed": seed,
        "loss": "BCEWithLogitsLoss", "selection": "validation_macro_ap",
        "encoder_frozen": True, "trainable_params": n_train,
        "semantic_input": False, "aux_loss": False, "device": str(device)},
        ensure_ascii=False, indent=2), encoding="utf-8")
    gate_manifest = None
    if gate is not None:
        kind = "static" if gate.shape[1] == 3 and gate.ndim == 2 and \
            np.allclose(gate, gate[0:1], atol=1e-6) else (
            "sample" if gate.ndim == 2 else ("attention" if gate.ndim == 3 and
                                             gate.shape[1] == 3 and gate.shape[2] == 3
                                             else "label"))
        gate_manifest = {
            "experiment_id": eid, "kind": kind, "shape": list(gate.shape),
            "dtype": str(gate.dtype), "row_index_sha256": sha(run_dir / "validation_row_index.npy"),
            "gate_sha256": sha(run_dir / "gate_validation.npy"),
            "aligned_to": "validation_row_index.npy",
            "n_rows": int(gate.shape[0]),
            "static_check_max_row_diff": (float(np.abs(gate - gate[0:1]).max())
                                          if kind == "static" else None)}
        (run_dir / "gate_manifest.json").write_text(
            json.dumps(gate_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    diag_meta = {"seed": DIAG_SEED, "n": int(len(diag_idx)),
                 "index_sha256": hashlib.sha256(diag_idx.tobytes()).hexdigest(),
                 "independent_of_training_rng": True}
    (run_dir / "diagnostic.json").write_text(json.dumps(diag_meta, indent=2),
                                             encoding="utf-8")
    manifest = {
        "schema": "line-c/c3c4/run-manifest/v1",
        "experiment_id": eid, "created_at": datetime.now().astimezone().isoformat(),
        "task": task, "modalities": row["modalities"], "seed": seed,
        "config": row["fusion_architecture"],
        "trainable_params": n_train, "params_match": True,
        "n_train": len(ds_tr), "n_val": len(ds_va),
        "assets": [{"experiment_id": a.experiment_id,
                    "row_index_train_sha256": sha(a.base / "row_index_train.npy"),
                    "row_index_val_sha256": sha(a.base / "row_index_val.npy")}
                   for a in assets],
        "outputs": {p.name: sha(p) for p in [
            run_dir / "best_model.pt", run_dir / "validation_probabilities.npy",
            run_dir / "validation_labels.npy", run_dir / "thresholds.json",
            run_dir / "training_log.csv"] + (
            [run_dir / "gate_validation.npy"] if gate is not None else [])},
        "gate": gate_manifest, "diagnostic": diag_meta,
        "seconds": round(time.time() - t0, 1),
        "device": str(device),
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"experiment_id": eid, "best_epoch": best_epoch, "best_ap": best_ap,
            "epochs": len(log), "seconds": manifest["seconds"],
            "params": n_train, "gate_shape": list(gate.shape) if gate is not None else None,
            "reload_ok": abs(metrics["macro_ap"] - best_ap) <= 1e-6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["C3", "C4"], required=True)
    ap.add_argument("--out-dir", required=True)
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
    cache = C.REPO / args.cache_dir
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    snap_path = out_root / "code_snapshot" / "code_snapshot_manifest.json"
    if not snap_path.exists():
        snapshot_code(out_root)

    matrix = load_matrix_rows()
    if args.all:
        rows = [r for r in matrix.values()
                if r["phase"] == args.phase and r["trained"].startswith("yes")]
        rows.sort(key=lambda r: (r["fusion_architecture"], r["task"], int(r["seed"])))
    elif args.experiment_id:
        rows = [matrix[args.experiment_id]]
    else:
        raise SystemExit("specify --experiment-id or --all")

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
    if args.all:
        p = out_root / "training_summary.json"
        C.ensure_absent(p)
        p.write_text(json.dumps({"phase": args.phase, "n_runs": len(results),
                                 "n_skipped": len(skipped), "skipped": skipped,
                                 "results": results}, ensure_ascii=False, indent=2),
                     encoding="utf-8")
    print(json.dumps({"n_runs": len(results), "n_skipped": len(skipped)}, indent=2))


if __name__ == "__main__":
    main()
