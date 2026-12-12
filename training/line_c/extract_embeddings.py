"""Line C · C1 Embedding 提取（只读冻结 Encoder；不训练）。

用法（全量）：
    python training/line_c/extract_embeddings.py \
        --cache-dir cache/line_c/embeddings \
        --run-dir runs/LINE-C-C1-EXTRACT

用法（smoke，单模型 + 小样本）：
    python training/line_c/extract_embeddings.py \
        --cache-dir cache/line_c/smoke \
        --run-dir runs/LINE-C-C1-EXTRACT/smoke \
        --models EXP-IR-001-FULL --limit-train 1024 --limit-val 512
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.datasets.qm9s_spectrum_dataset import QM9SSpectrumDataset  # noqa: E402
from training.line_c import common as C  # noqa: E402

PRED_ROOT = C.REPO / "runs" / "LINE-B-PREDICTIONS"


def frozen_paths(entry: dict) -> tuple[Path, Path]:
    p = PRED_ROOT / entry["task"] / entry["modality"] / entry["experiment_id"] / "validation"
    return p / "probabilities.npy", p / "row_index.npy"


def extract_split(model, entry, split, idx, cache_dir, batch_size, device,
                  limit):
    paths = C.cache_paths(cache_dir, entry)
    ds = QM9SSpectrumDataset(C.SPECTRA[entry["modality_key"]],
                             C.LABELS[entry["task"]]["path"], idx,
                             normalization="max")
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=0, pin_memory=True, drop_last=False)
    arr = np.lib.format.open_memmap(paths[split], mode="w+", dtype=np.float32,
                                    shape=(len(idx), C.EMBEDDING_DIM))
    pos = 0
    t0 = time.time()
    with torch.inference_mode():
        for batch in loader:
            x = batch["spectrum"].to(device, non_blocking=True)
            z = model.encoder(x)
            z = z.detach().to("cpu", torch.float32).numpy()
            arr[pos:pos + z.shape[0]] = z
            pos += z.shape[0]
    arr.flush()
    del arr
    elapsed = time.time() - t0
    np.save(paths[f"row_index_{split}"], np.asarray(idx, dtype=np.int64))
    return {"n": int(pos), "seconds": round(elapsed, 3),
            "throughput_samples_per_s": round(pos / max(elapsed, 1e-9), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--models", default=None, help="comma separated experiment ids")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-val", type=int, default=0)
    ap.add_argument("--tol", type=float, default=1e-6)
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    run_dir = Path(args.run_dir)
    if not cache_dir.is_absolute():
        cache_dir = C.REPO / cache_dir
    if not run_dir.is_absolute():
        run_dir = C.REPO / run_dir
    run_manifest = run_dir / "run_manifest.json"
    C.ensure_absent(run_manifest)

    models = C.load_model_registry()
    if args.models:
        keep = {x.strip() for x in args.models.split(",") if x.strip()}
        models = [m for m in models if m["experiment_id"] in keep]
        if not models:
            raise SystemExit("no model matched --models")
    smoke = bool(args.limit_train or args.limit_val)

    device = torch.device(args.device if torch.cuda.is_available() or
                          args.device == "cpu" else "cpu")
    splits = ("train", "val")
    limits = {"train": args.limit_train, "val": args.limit_val}

    # 预检：所有目标目录必须不存在（避免部分覆盖）
    for m in models:
        C.ensure_absent(C.cache_paths(cache_dir, m)["base"])

    results = []
    aborted = None
    for i, entry in enumerate(models, 1):
        print(f"[{i}/{len(models)}] {entry['experiment_id']}", flush=True)
        rec = {"experiment_id": entry["experiment_id"], "task": entry["task"],
               "modality": entry["modality"], "seed": entry["seed"],
               "n_labels": entry["n_labels"]}
        t_model = time.time()
        try:
            rec["checkpoint_sha256_before"] = C.verify_checkpoint(entry)
            model, obj = C.load_frozen_model(entry)
            model = model.to(device)
            rec["strict_load"] = True
            rec["label_order_ok"] = C.check_label_order(obj["label_names"], entry["task"])
            if not rec["label_order_ok"]:
                raise C.LineCError("label order mismatch")
            head_w = obj["model_state_dict"]["feature_head.weight"].numpy()
            head_b = obj["model_state_dict"]["feature_head.bias"].numpy()

            paths = C.cache_paths(cache_dir, entry)
            paths["base"].mkdir(parents=True, exist_ok=False)
            split_stats, row_index = {}, {}
            for split in splits:
                idx = C.load_split(split)
                if limits[split]:
                    idx = idx[:limits[split]]
                row_index[split] = idx
                split_stats[split] = extract_split(model, entry, split, idx,
                                                  cache_dir, args.batch_size,
                                                  device, limits[split])
            # 哈希与形状
            for split in splits:
                p = paths[split]
                a = np.load(p, mmap_mode="r")
                split_stats[split].update({
                    "shape": list(a.shape), "dtype": str(a.dtype),
                    "bytes": p.stat().st_size,
                    "sha256": C.sha256_file(p),
                    "finite": C.check_finite(np.asarray(a)),
                })
                if tuple(a.shape) != (len(row_index[split]), C.EMBEDDING_DIM):
                    raise C.LineCError(f"unexpected shape for {split}: {a.shape}")
            # 标准化（只用 Train）
            tr = np.load(paths["train"], mmap_mode="r")
            n = tr.shape[0]
            s1 = np.zeros(C.EMBEDDING_DIM, dtype=np.float64)
            s2 = np.zeros(C.EMBEDDING_DIM, dtype=np.float64)
            for st in range(0, n, 8192):
                blk = np.asarray(tr[st:st + 8192], dtype=np.float64)
                s1 += blk.sum(0)
                s2 += (blk ** 2).sum(0)
            mean = s1 / n
            var = np.maximum(s2 / n - mean ** 2, 0.0)
            std = np.sqrt(var)
            zero = std < 1e-8
            std_safe = np.where(zero, 1.0, std).astype(np.float32)
            np.savez(paths["standardization"],
                     mean=mean.astype(np.float32), std=std_safe,
                     zero_variance_dim=int(zero.sum()))
            # Head Replay
            probs_path, ri_path = frozen_paths(entry)
            probs = np.load(probs_path)
            frozen_ri = np.load(ri_path)
            val_idx = row_index["val"]
            if smoke:
                probs = probs[:len(val_idx)]
                frozen_ri = frozen_ri[:len(val_idx)]
            rec["row_index_match_val"] = C.check_row_index_equal(
                np.asarray(val_idx), np.asarray(frozen_ri))
            z_val = np.load(paths["val"], mmap_mode="r")
            rec["replay_max_abs_error"] = C.replay_max_abs_error(
                np.asarray(z_val), head_w, head_b, probs, device=str(device))
            rec["replay_pass"] = C.replay_pass(rec["replay_max_abs_error"], args.tol)
            rec["checkpoint_sha256_after"] = C.verify_checkpoint(entry)
            rec["checkpoint_unchanged"] = (
                rec["checkpoint_sha256_after"] == rec["checkpoint_sha256_before"])

            manifest = {
                "schema": "line-c/c1/embedding-manifest/v1",
                "experiment_id": entry["experiment_id"],
                "task": entry["task"], "modality": entry["modality"],
                "modality_key": entry["modality_key"], "seed": entry["seed"],
                "n_labels": entry["n_labels"],
                "encoder_supervision": entry["task"].lower(),
                "checkpoint_path": entry["checkpoint_path"],
                "checkpoint_sha256_before": rec["checkpoint_sha256_before"],
                "checkpoint_sha256_after": rec["checkpoint_sha256_after"],
                "split_path": "processed/qm9s/prepared/multimodal_complete_scaffold_split.npz",
                "split_sha256": "4d37d902a5dc8ab904bf21aa1947f11931772ebea63128becb72a81f3bddc7bb",
                "embedding_dim": C.EMBEDDING_DIM, "dtype": "float32",
                "device": str(device),
                "device_name": (torch.cuda.get_device_name(0)
                                if device.type == "cuda" else "cpu"),
                "batch_size": args.batch_size, "num_workers": 0,
                "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "cudnn_version": torch.backends.cudnn.version(),
                "python_version": sys.version.split()[0],
                "normalization": "per_spectrum_max_abs",
                "smoke": smoke,
                "splits": {s: {"n": split_stats[s]["n"],
                               "shape": split_stats[s]["shape"],
                               "dtype": split_stats[s]["dtype"],
                               "bytes": split_stats[s]["bytes"],
                               "sha256": split_stats[s]["sha256"],
                               "finite": split_stats[s]["finite"],
                               "seconds": split_stats[s]["seconds"],
                               "throughput_samples_per_s":
                                   split_stats[s]["throughput_samples_per_s"]}
                           for s in splits},
                "row_index_train_sha256": C.sha256_file(paths["row_index_train"]),
                "row_index_val_sha256": C.sha256_file(paths["row_index_val"]),
                "standardization": {
                    "path": str(paths["standardization"].relative_to(C.REPO)).replace("\\", "/"),
                    "sha256": C.sha256_file(paths["standardization"]),
                    "n_zero_variance_dims": int(zero.sum()),
                    "zero_variance_dims": [int(x) for x in np.where(zero)[0][:64]],
                    "fitted_on": "train only",
                },
                "head_replay": {
                    "frozen_probabilities_path":
                        str(probs_path.relative_to(C.REPO)).replace("\\", "/"),
                    "frozen_probabilities_sha256": C.sha256_file(probs_path),
                    "max_abs_error": rec["replay_max_abs_error"],
                    "replay_device": str(device),
                    "tolerance": args.tol,
                    "pass": rec["replay_pass"],
                },
                "row_index_match_val": rec["row_index_match_val"],
                "label_order_ok": rec["label_order_ok"],
                "created_at": datetime.now().astimezone().isoformat(),
            }
            C.write_json_new(paths["manifest"], manifest)
            rec["seconds"] = round(time.time() - t_model, 1)
            rec["status"] = "PASS" if (rec["replay_pass"] and rec["row_index_match_val"]
                                       and rec["checkpoint_unchanged"]) else "FAIL"
        except Exception as exc:  # noqa: BLE001
            rec["status"] = "FAIL"
            rec["error"] = f"{type(exc).__name__}: {exc}"
            results.append(rec)
            aborted = rec
            break
        results.append(rec)
        if rec["status"] != "PASS":
            aborted = rec
            break

    run = {
        "schema": "line-c/c1/extract-run/v1",
        "started_run_dir": str(run_dir.relative_to(C.REPO)).replace("\\", "/"),
        "cache_dir": str(cache_dir.relative_to(C.REPO)).replace("\\", "/")
        if cache_dir.is_relative_to(C.REPO) else str(cache_dir),
        "smoke": smoke,
        "models_requested": len(models),
        "models_completed": sum(1 for r in results if r.get("status") == "PASS"),
        "aborted": bool(aborted),
        "abort_reason": aborted.get("error") if aborted else None,
        "batch_size": args.batch_size,
        "device": str(device),
        "environment": {
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
            "python": sys.version.split()[0],
        },
        "results": results,
        "created_at": datetime.now().astimezone().isoformat(),
    }
    C.write_json_new(run_manifest, run)
    print(json.dumps({"models_completed": run["models_completed"],
                      "aborted": run["aborted"],
                      "reason": run["abort_reason"]}, ensure_ascii=False, indent=2))
    return 0 if not run["aborted"] else 2


if __name__ == "__main__":
    sys.exit(main())
