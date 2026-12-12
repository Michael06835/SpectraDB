"""C-2 数据适配器：18 冻结 Encoder 的 Validation 源谱回放 + 化学条件统计量恢复。

不访问真实 Test；不训练；不修改历史缓存。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c import c8_unit_c_adapter as A  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import open_modality_asset  # noqa: E402

R = C.REPO
OUT = R / "runs/LINE-C-C8-UNIT-C2"
MOD_DIR = {"IR": "IR", "Raman": "Raman", "UVVIS": "UVVis"}


def sha(p: Path) -> str:
    return A.sha(p)


def load_encoder(entry):
    ck = R / "runs" / entry["experiment_id"] / "best_model.pt"
    if not ck.exists():
        for sub in ("LINE-C-C1-EXTRACT", "LINE-B-MODELS"):
            alt = R / "runs" / sub / entry["experiment_id"] / "best_model.pt"
            if alt.exists():
                ck = alt
                break
    if not ck.exists():
        raise SystemExit(f"checkpoint missing for {entry['experiment_id']}")
    from training.models.spectrum_cnn1d import SpectrumStructureModel
    model = SpectrumStructureModel(num_labels=A_TASKS[entry["task"]])
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)[
        "model_state_dict"], strict=True)
    return model, ck


A_TASKS = {"Shared14": 14, "UVSPEC15": 15}


def spectra_matrix(entry):
    key = entry["modality_key"]
    path = C.SPECTRA[key]
    return np.load(path, mmap_mode="r")


def replay_encoders(rows, device):
    recs = []
    full = C.load_split("val").astype(np.int64)
    vpos = {int(r): i for i, r in enumerate(full)}
    pos = np.array([vpos[int(r)] for r in rows], dtype=np.int64)
    for entry in C.load_model_registry():
        eid, task = entry["experiment_id"], entry["task"]
        model, ck = load_encoder(entry)
        spec = spectra_matrix(entry)
        z, p = A.extract_encoder(model, spec, rows, device)
        asset = open_modality_asset(R / "cache/line_c/embeddings", entry,
                                    verify_file_hashes=False)
        raw_hist = np.load(asset.paths["val"])[pos]
        mean32 = np.asarray(asset.mean, np.float32); std32 = np.asarray(asset.std, np.float32)
        std_hist = A.standardized(raw_hist, mean32, std32)
        std_new = A.standardized(z, mean32, std32)
        pred = R / "runs/LINE-B-PREDICTIONS" / task / MOD_DIR[entry["modality"]] \
            / eid / "validation" / "probabilities.npy"
        p_hist = np.load(pred)[pos]
        recs.append({
            "experiment_id": eid, "task": task, "modality": entry["modality"],
            "seed": int(entry["seed"]), "n": int(len(rows)),
            "checkpoint_sha256": sha(ck),
            "raw_max_abs_diff": float(np.abs(z - raw_hist).max()),
            "raw_bitwise": bool(np.array_equal(z, raw_hist)),
            "standardized_max_abs_diff": float(np.abs(std_new - std_hist).max()),
            "probs_max_abs_diff": float(np.abs(p - p_hist).max()),
            "probs_bitwise": bool(np.array_equal(p, p_hist)),
            "row_index_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
            "raw_sha256": hashlib.sha256(z.tobytes()).hexdigest(),
        })
        print(f"  {eid} raw={recs[-1]['raw_max_abs_diff']:.2e} "
              f"prob={recs[-1]['probs_max_abs_diff']:.2e}", flush=True)
    return recs


def recover_conditions():
    recs = []
    cache = R / "cache/line_c/conditions"
    r_fixed = np.load(cache / "R_fixed.npy")
    for seed in (42, 123, 2026):
        uv = next(e for e in C.load_model_registry()
                  if e["task"] == "UVSPEC15" and e["modality"] == "UVVIS"
                  and int(e["seed"]) == seed)
        ck = R / "runs" / uv["experiment_id"] / "best_model.pt"
        sd = torch.load(ck, map_location="cpu", weights_only=False)["model_state_dict"]
        w, b = sd["feature_head.weight"], sd["feature_head.bias"]
        base = cache / f"S{seed}"
        asset = open_modality_asset(R / "cache/line_c/embeddings", uv,
                                    verify_file_hashes=True)
        train_raw = np.load(asset.paths["train"])
        val_raw = np.load(asset.paths["val"])
        sem_train = A.semantic_raw(train_raw, w, b)
        sem_val = A.semantic_raw(val_raw, w, b)
        mat_train = A.matched_raw(train_raw, r_fixed)
        mat_val = A.matched_raw(val_raw, r_fixed)
        hist_sem = np.load(base / "semantic_stats.npz")
        hist_mat = np.load(base / "matched_stats.npz")
        mu_s, sd_s = A.train_moments(sem_train, hist_sem["mean"].astype(np.float32),
                                     hist_sem["std"].astype(np.float32))
        mu_m, sd_m = A.train_moments(mat_train, hist_mat["mean"].astype(np.float32),
                                     hist_mat["std"].astype(np.float32))
        row = {"seed": seed, "r_fixed_sha256": sha(cache / "R_fixed.npy"),
               "semantic_mean_fp64_sha256": hashlib.sha256(mu_s.tobytes()).hexdigest(),
               "semantic_std_fp64_sha256": hashlib.sha256(sd_s.tobytes()).hexdigest(),
               "matched_mean_fp64_sha256": hashlib.sha256(mu_m.tobytes()).hexdigest(),
               "matched_std_fp64_sha256": hashlib.sha256(sd_m.tobytes()).hexdigest()}
        np.savez(OUT / "recovered_train_moments" / f"S{seed}.npz",
                 sem_mean=mu_s, sem_std=sd_s, mat_mean=mu_m, mat_std=sd_m)
        for split, raw_s, raw_m, fname in (
                ("train", sem_train, mat_train, "train"),
                ("val", sem_val, mat_val, "val")):
            calc_s = A.apply_condition(raw_s, (mu_s, sd_s))
            calc_m = A.apply_condition(raw_m, (mu_m, sd_m))
            ref_s = np.load(base / f"semantic_{fname}.npy")
            ref_m = np.load(base / f"matched_{fname}.npy")
            row[f"semantic_{split}_max_abs_diff"] = float(np.abs(calc_s - ref_s).max())
            row[f"matched_{split}_max_abs_diff"] = float(np.abs(calc_m - ref_m).max())
        perm = A.permutation(len(val_raw))
        hist_perm = np.load(base / "perm_val.npy")
        row["permutation_equal"] = bool(np.array_equal(perm, hist_perm))
        recs.append(row)
        print(f"  S{seed} sem={row['semantic_val_max_abs_diff']:.2e} "
              f"mat={row['matched_val_max_abs_diff']:.2e} perm={row['permutation_equal']}",
              flush=True)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    policy = {"torch": torch.__version__, "cuda": torch.version.cuda,
              "cudnn": torch.backends.cudnn.version(),
              "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
              "tf32_cudnn": torch.backends.cudnn.allow_tf32,
              "amp": False, "batch": 512, "device": a.device}
    OUT.mkdir(parents=True, exist_ok=True)
    rows = C.load_split("val").astype(np.int64)
    if a.limit:
        rows = rows[:a.limit]
    (OUT / "recovered_train_moments").mkdir(parents=True, exist_ok=True)
    enc = replay_encoders(rows, a.device)
    with open(OUT / "encoder_validation_replay.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(enc[0].keys()))
        w.writeheader(); w.writerows(enc)
    cond = recover_conditions()
    with open(OUT / "chemical_condition_replay.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cond[0].keys()))
        w.writeheader(); w.writerows(cond)
    manifest = {"schema": "line-c/c8-unit-c2/assets/v1",
                "n_encoders": len(enc), "n_seeds": len(cond),
                "validation_rows": int(len(rows)),
                "max_raw_diff": max(r["raw_max_abs_diff"] for r in enc),
                "max_probs_diff": max(r["probs_max_abs_diff"] for r in enc),
                "max_semantic_diff": max(max(r["semantic_train_max_abs_diff"],
                                              r["semantic_val_max_abs_diff"])
                                         for r in cond),
                "max_matched_diff": max(max(r["matched_train_max_abs_diff"],
                                            r["matched_val_max_abs_diff"])
                                        for r in cond),
                "policy": policy,
                "files": {p.name: sha(p) for p in sorted(OUT.rglob("*")) if p.is_file()}}
    (OUT / "asset_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False,
                                                        indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("n_encoders", "n_seeds", "max_raw_diff",
                                               "max_probs_diff", "max_semantic_diff",
                                               "max_matched_diff")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    import csv
    sys.exit(main() or 0)


# ---------------------------------------------------------------- C-3: 当前 split 资产构建
class AssetsAdapter:
    """显式 split 身份的资产容器（供 run_core 使用）。

    不伪装 synthetic，也不事后修改身份；split 只能由调用方在授权后显式给出。
    """
    def __init__(self, split, row_index, labels, encoders, conditions, label_names):
        import numpy as _np
        if split not in ("val", "test", "synthetic-A", "synthetic-B"):
            raise ValueError(f"unauthorized split identity: {split}")
        n = len(row_index)
        if n == 0 or len(_np.unique(row_index)) != n:
            raise ValueError("invalid current-split rows")
        exp = {(t, m, s) for t in ("Shared14", "UVSPEC15")
               for m in ("ir", "raman", "uvvis") for s in (42, 123, 2026)}
        if set(encoders) != exp:
            raise ValueError("expected 18 encoders")
        for (task, mod, seed), a in encoders.items():
            if (a.split, a.task, a.modality, a.seed) != (split, task, mod, seed):
                raise ValueError("encoder identity mismatch")
            if not _np.array_equal(a.row_index, row_index):
                raise ValueError("encoder row mismatch")
            if a.raw.shape != (n, 256) or a.probs.shape[0] != n:
                raise ValueError("encoder array shape")
        perm = _np.random.default_rng(20261207).permutation(n).astype(_np.int64)
        for s, c in conditions.items():
            if c.split != split or not _np.array_equal(c.row_index, row_index):
                raise ValueError("condition identity mismatch")
            if not _np.array_equal(c.permutation, perm):
                raise ValueError("permutation mismatch")
        self.split, self.row_index = split, _np.asarray(row_index, _np.int64)
        self.labels, self.encoders, self.conditions = labels, encoders, conditions
        self.label_names = label_names

    def features(self, task, seed, mods):
        return {m: self.encoders[task, m, seed].standardized for m in mods}

    def condition(self, seed, kind):
        c = self.conditions[seed]
        return {"semantic": c.semantic, "matched": c.matched,
                "permuted": c.semantic[c.permutation]}[kind]

    def single_probs(self, task, seed, modality):
        return self.encoders[task, modality, seed].probs

    def probavg(self, task, seed, mods):
        import numpy as _np
        return _np.mean(_np.stack([self.single_probs(task, seed, m) for m in mods], 0),
                        axis=0).astype(_np.float32)


def build_assets_from_arrays(split, rows, spectra_by_mod, labels_by_task, device="cuda"):
    """通用数值适配：spectra_by_mod 必须已是与 rows 一一对应的局部数组。"""
    import torch
    from training.line_c import c8_runner as R8
    from training.line_c import c8_unit_c_adapter as A
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    rows = np.asarray(rows, np.int64)
    n = len(rows)
    for m, arr in spectra_by_mod.items():
        if arr.shape[0] != n:
            raise SystemExit(f"spectra rows != current rows: {m}")
    for task, (ri, y) in labels_by_task.items():
        if not np.array_equal(ri, rows) or y.shape[0] != n:
            raise SystemExit(f"labels not aligned: {task}")
    pos = np.arange(n, dtype=np.int64)
    encoders, conds = {}, {}
    for entry in C.load_model_registry():
        if C.verify_checkpoint(entry) != entry["checkpoint_sha256"]:
            raise SystemExit(f"checkpoint identity mismatch: {entry['experiment_id']}")
        model, _meta = C.load_frozen_model(entry)
        z, p = A.extract_encoder(model, spectra_by_mod[entry["modality_key"]], pos, device)
        asset = open_modality_asset(R / "cache/line_c/embeddings", entry,
                                    verify_file_hashes=False)
        mean32 = np.asarray(asset.mean, np.float32)
        std32 = np.asarray(asset.std, np.float32)
        encoders[(entry["task"], entry["modality_key"], int(entry["seed"]))] = \
            R8.EncoderAsset(split, entry["task"], entry["modality_key"],
                            int(entry["seed"]), rows, z,
                            A.standardized(z, mean32, std32), p,
                            entry["experiment_id"])
    r_fixed = np.load(R / "cache/line_c/conditions/R_fixed.npy")
    for seed in (42, 123, 2026):
        mom = np.load(R / f"runs/LINE-C-C8-UNIT-C2/recovered_train_moments/S{seed}.npz")
        key = ("UVSPEC15", "uvvis", seed)
        e = [x for x in C.load_model_registry() if x["task"] == "UVSPEC15"
             and x["modality"] == "UVVIS" and int(x["seed"]) == seed][0]
        model, _meta = C.load_frozen_model(e)
        sd = model.state_dict()
        z = encoders[key].raw
        sem = A.apply_condition(A.semantic_raw(z, sd["feature_head.weight"],
                                               sd["feature_head.bias"]),
                                (mom["sem_mean"], mom["sem_std"]))
        mat = A.apply_condition(A.matched_raw(z, r_fixed),
                                (mom["mat_mean"], mom["mat_std"]))
        conds[seed] = R8.SemanticAsset(split, seed, rows, sem, mat,
                                       A.permutation(n), encoders[key].source_id)
    labels, names = {}, {}
    for task, (ri, y) in labels_by_task.items():
        labels[task] = (np.asarray(ri, np.int64).copy(), np.asarray(y, np.float32))
        names[task] = R8._names(task)
    return AssetsAdapter(split, rows, labels, encoders, conds, names)


def build_split_assets(tag: str, n: int, n_scaf: int = 4, device: str = "cuda"):
    """合成模式包装：生成合成光谱/标签后调用通用数值适配。"""
    rng = np.random.default_rng(20261207 + (0 if tag == "A" else 1))
    dims = {"ir": 3501, "raman": 3501, "uvvis": 701}
    base = 1000 if tag == "A" else 90000
    rows = (np.arange(n) + base).astype(np.int64)
    spectra = {m: rng.standard_normal((n, L)).astype(np.float32)
               for m, L in dims.items()}
    labels = {}
    for task, L in {"Shared14": 14, "UVSPEC15": 15}.items():
        y = (rng.random((n, L)) > 0.5).astype(np.float32)
        for j in range(L):
            if y[:, j].sum() == 0:
                y[0, j] = 1
            elif y[:, j].sum() == n:
                y[0, j] = 0
        labels[task] = (rows.copy(), y)
    return build_assets_from_arrays(f"synthetic-{tag}", rows, spectra,
                                   labels, device)
