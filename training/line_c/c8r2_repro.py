"""六置换条件 CPU 专项复现 + run-test 未授权拒绝证据。"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c import condition_loader as CL  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import (  # noqa: E402
    MultimodalEmbeddingDataset, load_matrix_rows, open_modality_asset)
from training.line_c.metrics import full_metrics  # noqa: E402
from training.line_c.models import build_from_row  # noqa: E402

R = C.REPO
OUT = R / "runs" / "LINE-C-C8-PRE-R2"
LAB = {"Shared14": 14, "UVSPEC15": 15}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    recs = []
    for task in ("Shared14", "UVSPEC15"):
        for seed in (42, 123, 2026):
            eid = f"LC-C5-CHEM_LABEL_GATE-PERMUTED_INFER-I_R_UV-{task}-S{seed}"
            src = f"LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS-{task}-S{seed}"
            mrow = next(r for r in load_matrix_rows().values()
                        if r["experiment_id"] == src)
            model = build_from_row(mrow).cpu()
            ck = R / "runs/LINE-C-C5/runs" / src / "best_model.pt"
            model.load_state_dict(torch.load(ck, map_location="cpu",
                                             weights_only=False)["model_state_dict"])
            model.eval()
            entries = [e for e in C.load_model_registry()
                       if e["task"] == task and int(e["seed"]) == seed]
            by = {e["modality"]: e for e in entries}
            assets = [open_modality_asset(R / "cache/line_c/embeddings", by[m])
                      for m in ("IR", "Raman", "UVVIS")]
            ds = MultimodalEmbeddingDataset(assets, "val", C.LABELS[task]["path"])
            perm = np.load(R / f"cache/line_c/conditions/S{seed}/perm_val.npy")
            sem = CL.load_conditions(seed, "semantic")["val"][perm]
            outs = []
            with torch.inference_mode():
                for st in range(0, len(ds), 4096):
                    chunk = np.arange(st, min(st + 4096, len(ds)))
                    feats = {m: torch.from_numpy(
                        ((np.asarray(arr[chunk], np.float32) - ds._mean[m]) / ds._std[m]))
                        for m, arr in ds.arrays.items()}
                    outs.append(torch.sigmoid(
                        model(feats, torch.from_numpy(sem[chunk]))["logits"]).numpy())
            p = np.concatenate(outs, 0).astype(np.float32)
            np.save(OUT / f"cpu_repro_{eid}.npy", p)
            hist = np.load(R / "runs/LINE-C-C5/conditions" / eid
                           / "validation_probabilities.npy")
            y = np.asarray(np.load(C.LABELS[task]["path"])[C.load_split("val")], np.float32)
            d = float(np.abs(p - hist).max())
            a_hist = full_metrics(y, hist, 0.5)["macro_ap"]
            a_cpu = full_metrics(y, p, 0.5)["macro_ap"]
            recs.append({"experiment_id": eid, "task": task, "seed": seed,
                         "device": "cpu", "batch": 4096,
                         "checkpoint_sha256": sha(ck),
                         "perm_sha256": sha(R / f"cache/line_c/conditions/S{seed}/perm_val.npy"),
                         "max_abs_diff_vs_history": d,
                         "probs_sha256": hashlib.sha256(p.tobytes()).hexdigest(),
                         "macro_ap_history": a_hist, "macro_ap_cpu": a_cpu,
                         "delta_macro_ap": a_cpu - a_hist})
    json.dump({"schema": "line-c/c8-pre-r2/permuted-cpu-repro/v1", "records": recs,
               "max_diff": max(r["max_abs_diff_vs_history"] for r in recs),
               "all_within_1e6": all(r["max_abs_diff_vs_history"] <= 1e-6 for r in recs)},
              open(OUT / "permuted_cpu_repro.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    # run-test 未授权拒绝
    runs = []
    for name, fz in (("candidate_r2", "runs/LINE-C-C7-FREEZE-CANDIDATE-R2/FREEZE_CANDIDATE.json"),
                     ("candidate_r3",
                      "runs/LINE-C-C7-FREEZE-CANDIDATE-R3/FREEZE_CANDIDATE.json")):
        if not (R / fz).exists():
            continue
        r = subprocess.run([sys.executable, "training/line_c/c8_runner.py", "run-test",
                            "--freeze", fz, "--approval", "nonexistent.json",
                            "--out-dir", str(OUT / "test-refused")],
                           capture_output=True, text=True, cwd=str(R),
                           encoding="utf-8", errors="replace")
        runs.append({"freeze": fz, "rc": r.returncode,
                     "stderr_tail": (r.stderr or "").strip().splitlines()[-1:]})
    json.dump({"schema": "line-c/c8-pre-r2/test-refusal/v1", "runs": runs},
              open(OUT / "test_refusal.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps({"permuted": len(recs),
                      "max_diff": max(r["max_abs_diff_vs_history"] for r in recs),
                      "all_within_1e6": all(r["max_abs_diff_vs_history"] <= 1e-6
                                            for r in recs),
                      "refused": [x["rc"] for x in runs]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
