"""Line C · C8 生产推断核心（工作单元 A）。

集成上层参考实现：EncoderAsset / SemanticAsset / SplitAdapter / forward_model /
infer_condition / run_core；本地适配器负责真实 Validation 资产核验。
本轮不运行 Bootstrap，不做统计家族，不做授权守卫。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c import condition_loader as CL  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import (  # noqa: E402
    load_matrix_rows, open_modality_asset)
from training.line_c.metrics import (apply_thresholds, f1_scores,  # noqa: E402
                                     full_metrics)
from training.line_c.models import build_from_row, parse_modalities  # noqa: E402

R = C.REPO
TASKS = {"Shared14": 14, "UVSPEC15": 15}
SEEDS = (42, 123, 2026)
MODS = ("ir", "raman", "uvvis")
MOD_DIR = {"IR": "IR", "Raman": "Raman", "UVVIS": "UVVis"}
BASE = {"C2": "LINE-C-C2", "C3": "LINE-C-C3", "C4": "LINE-C-C4",
        "C5": "LINE-C-C5", "C6": "LINE-C-C6", "C7": "LINE-C-C7"}
REG_CSV = R / "runs/LINE-C-C7-VERIFY-R1/c8_threshold_registry.csv"
R4 = R / "runs/LINE-C-C7-FREEZE-CANDIDATE-R4/FREEZE_CANDIDATE.json"


def _names(task):
    return json.loads(Path(C.LABELS[task]["names"]).read_text(encoding="utf-8"))


def sha(p: Path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def check_rows(actual, expected):
    require(isinstance(actual, np.ndarray) and actual.dtype == np.int64
            and actual.ndim == 1 and np.array_equal(actual, expected),
            "row identity mismatch")


def check_array(a, shape, name, probability=False):
    require(isinstance(a, np.ndarray) and a.dtype == np.float32
            and a.shape == shape and np.isfinite(a).all(), f"invalid {name}")
    if probability:
        require(((a >= 0) & (a <= 1)).all(), f"invalid probability: {name}")


@dataclass(frozen=True)
class EncoderAsset:
    split: str
    task: str
    modality: str
    seed: int
    row_index: np.ndarray
    raw: np.ndarray
    standardized: np.ndarray
    probs: np.ndarray
    source_id: str


@dataclass(frozen=True)
class SemanticAsset:
    split: str
    seed: int
    row_index: np.ndarray
    semantic: np.ndarray
    matched: np.ndarray
    permutation: np.ndarray
    source_id: str


class SplitAdapter:
    def __init__(self, split, row_index, labels, encoders, conditions, label_names):
        require(split in ("val", "synthetic-A", "synthetic-B"),
                "unit A: unauthorized split")
        require(row_index.dtype == np.int64 and row_index.ndim == 1
                and len(row_index) > 0 and len(np.unique(row_index)) == len(row_index),
                "invalid authoritative rows")
        n = len(row_index)
        require(set(labels) == set(TASKS) == set(label_names), "task set mismatch")
        for task, L in TASKS.items():
            ri, y = labels[task]
            check_rows(ri, row_index)
            check_array(y, (n, L), f"{task} labels")
            require(np.isin(y, [0, 1]).all(), "nonbinary labels")
            require(len(label_names[task]) == len(set(label_names[task])) == L,
                    "label names mismatch")
        expected = {(t, m, s) for t in TASKS for m in MODS for s in SEEDS}
        require(set(encoders) == expected, "expected 18 exact encoder identities")
        require(len({a.source_id for a in encoders.values()}) == 18, "duplicate encoder source")
        for (t, m, s), a in encoders.items():
            require((a.split, a.task, a.modality, a.seed) == (split, t, m, s),
                    "encoder identity mismatch")
            check_rows(a.row_index, row_index)
            check_array(a.raw, (n, 256), "raw")
            check_array(a.standardized, (n, 256), "standardized")
            check_array(a.probs, (n, TASKS[t]), "frozen head", True)
        require(set(conditions) == set(SEEDS), "missing semantic seeds")
        for s, a in conditions.items():
            require((a.split, a.seed, a.source_id)
                    == (split, s, encoders["UVSPEC15", "uvvis", s].source_id),
                    "condition identity mismatch")
            check_rows(a.row_index, row_index)
            check_array(a.semantic, (n, 15), "semantic")
            check_array(a.matched, (n, 15), "matched")
            require(a.permutation.dtype == np.int64
                    and np.array_equal(a.permutation,
                                       np.random.default_rng(20261207).permutation(n)),
                    "permutation mismatch")
        self.split, self.row_index = split, row_index
        self.labels = labels
        self.encoders, self.conditions = encoders, conditions
        self.label_names = label_names

    def features(self, task, seed, mods):
        return {m: self.encoders[task, m, seed].standardized for m in mods}

    def condition(self, seed, kind):
        a = self.conditions[seed]
        if kind == "semantic":
            return a.semantic
        if kind == "matched":
            return a.matched
        if kind == "permuted":
            return a.semantic[a.permutation]
        raise ValueError(f"unknown condition {kind}")

    def single_probs(self, task, seed, modality):
        return self.encoders[task, modality, seed].probs

    def probavg(self, task, seed, mods):
        return np.mean(np.stack([self.single_probs(task, seed, m) for m in mods], 0),
                       axis=0).astype(np.float32)


def forward_model(model, feats, sem, device):
    require(set(feats) == set(model.modalities), "model modality keys mismatch")
    n = len(next(iter(feats.values())))
    for m, a in feats.items():
        check_array(a, (n, 256), m)
    require((sem is not None) == model.needs_sem, "semantic requirement mismatch")
    if sem is not None:
        check_array(sem, (n, 15), "semantic")
    model = model.to(device).eval()
    ps, auxs, gates = [], [], []
    with torch.inference_mode():
        for st in range(0, n, 4096):
            sl = slice(st, st + 4096)
            x = {m: torch.from_numpy(feats[m][sl].copy()).to(device)
                 for m in model.modalities}
            s = None if sem is None else torch.from_numpy(sem[sl].copy()).to(device)
            o = model(x, s)
            ps.append(torch.sigmoid(o["logits"]).float().cpu().numpy())
            if o["aux_logits"] is not None:
                auxs.append(torch.sigmoid(o["aux_logits"]).float().cpu().numpy())
            if o["gate"] is not None:
                gates.append(o["gate"].float().cpu().numpy())
    p = np.concatenate(ps)
    check_array(p, (n, model.n_labels), "main output", True)
    aux = np.concatenate(auxs) if auxs else None
    if model.aux_labels is not None:
        check_array(aux, (n, model.aux_labels), "aux output", True)
    else:
        require(aux is None, "unexpected auxiliary output")
    gate = np.concatenate(gates) if gates else None
    require(gate is None or np.isfinite(gate).all(), "nonfinite gate")
    return p, aux, gate


def infer_condition(row, matrix, adapter, load_model, device):
    task, seed = row["task"], int(row["seed"])
    mods = parse_modalities(row["modalities"])
    cfg = row["fusion_architecture"]
    if row["trained"].startswith("yes"):
        model = load_model(row)
        kind = {"chem_label_gate_matched": "matched",
                "chem_label_gate_permuted_train": "permuted"}.get(cfg, "semantic")
        sem = adapter.condition(seed, kind) if model.needs_sem else None
        return forward_model(model, adapter.features(task, seed, mods), sem, device)
    if cfg == "best_single":
        require(mods == [{"Shared14": "ir", "UVSPEC15": "raman"}[task]],
                "best single mismatch")
        return adapter.single_probs(task, seed, mods[0]), None, None
    if cfg in ("none_prob_average", "prob_average"):
        return adapter.probavg(task, seed, mods), None, None
    if cfg == "chem_label_gate_permuted_infer":
        src = f"LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS-{task}-S{seed}"
        return forward_model(load_model(matrix[src]),
                             adapter.features(task, seed, mods),
                             adapter.condition(seed, "permuted"), "cpu")
    raise ValueError(f"unsupported condition: {cfg}")


def run_core(matrix, adapter, load_model, consume, device):
    rows = [r for r in matrix.values() if "C8_test_once" in r["evaluation_rule"]]
    require(len(rows) == 180 and len({r["experiment_id"] for r in rows}) == 180,
            "incorrect C8 inventory")
    require(sum(r["trained"].startswith("yes") for r in rows) == 144,
            "incorrect trained inventory")
    for r in rows:
        p, aux, gate = infer_condition(r, matrix, adapter, load_model, device)
        task = r["task"]
        check_array(p, (len(adapter.row_index), TASKS[task]), "probability", True)
        consume(r, p, aux, gate, adapter.row_index,
                adapter.labels[task][1], adapter.label_names[task])


# ---------------------------------------------------------------- thresholds
def parse_thresholds(path: Path, task: str):
    names = _names(task)
    raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_dup)
    raw = raw.get("thresholds", raw)
    require(isinstance(raw, dict) and raw, f"empty thresholds {path.name}")
    out = {}
    for k, v in raw.items():
        val = v.get("threshold") if isinstance(v, dict) else v
        require(val is not None, f"null threshold {k}")
        val = float(val)
        require(0.0 < val < 1.0, f"threshold range {k}")
        if k in names:
            idx = names.index(k)
        elif str(k).isdigit() and int(k) < len(names):
            idx = int(k)
        else:
            raise ValueError(f"unknown label key {k!r}")
        require(idx not in out, f"duplicate label {idx}")
        out[idx] = {"threshold": val}
    require(sorted(out) == list(range(len(names))), "label set incomplete")
    return out


def _no_dup(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate json key {k!r}")
        d[k] = v
    return d


# ---------------------------------------------------------------- adapters
def build_validation_adapter(device="cpu") -> SplitAdapter:
    ri = C.load_split("val").astype(np.int64)
    labels, names = {}, {}
    for task in TASKS:
        y = np.asarray(np.load(C.LABELS[task]["path"])[ri], np.float32)
        labels[task] = (ri.copy(), y)
        names[task] = _names(task)
    enc, conds = {}, {}
    for e in C.load_model_registry():
        task, seed = e["task"], int(e["seed"])
        asset = open_modality_asset(R / "cache/line_c/embeddings", e,
                                    verify_file_hashes=True)
        check_rows(np.asarray(asset.row_index["val"], np.int64), ri)
        raw = np.load(asset.paths["val"], allow_pickle=False).astype(np.float32)
        mean = np.asarray(asset.mean, np.float32)
        std = np.asarray(asset.std, np.float32)
        std_emb = ((raw - mean) / std).astype(np.float32)
        d = R / "runs/LINE-B-PREDICTIONS" / task / MOD_DIR[e["modality"]] \
            / e["experiment_id"] / "validation"
        p = np.load(d / "probabilities.npy").astype(np.float32)
        check_rows(np.load(d / "row_index.npy").astype(np.int64), ri)
        require(p.shape == (len(ri), TASKS[task]), "Line B prob shape")
        enc[(task, e["modality_key"], seed)] = EncoderAsset(
            "val", task, e["modality_key"], seed, ri, raw, std_emb, p,
            e["experiment_id"])
    perm = np.random.default_rng(20261207).permutation(len(ri)).astype(np.int64)
    for seed in SEEDS:
        c = CL.load_seed_conditions(seed)
        sem = np.asarray(c.semantic["val"], np.float32)
        mat = np.asarray(c.matched["val"], np.float32)
        require(np.array_equal(np.asarray(c.perm["val"], np.int64), perm),
                "permutation mismatch")
        conds[seed] = SemanticAsset("val", seed, ri, sem, mat, perm,
                                    enc[("UVSPEC15", "uvvis", seed)].source_id)
    return SplitAdapter("val", ri, labels, enc, conds, names)


def build_synthetic_adapter(tag: str, n=24) -> SplitAdapter:
    g = torch.Generator().manual_seed(20261210)
    base_ri = np.arange(1000 if tag == "A" else 90000,
                        1000 if tag == "A" else 90000, dtype=np.int64)
    rng = np.random.default_rng(20261210 + (0 if tag == "A" else 1))
    ri = (np.arange(n) + (1000 if tag == "A" else 90000)).astype(np.int64)
    labels, names, enc, conds = {}, {}, {}, {}
    for task, L in TASKS.items():
        y = (rng.random((n, L)) > 0.5).astype(np.float32)
        labels[task] = (ri.copy(), y)
        names[task] = _names(task)
    perm = np.random.default_rng(20261207).permutation(n).astype(np.int64)
    for task, L in TASKS.items():
        for m in MODS:
            for s in SEEDS:
                raw = rng.standard_normal((n, 256)).astype(np.float32)
                enc[(task, m, s)] = EncoderAsset(
                    f"synthetic-{tag}", task, m, s, ri, raw, raw,
                    rng.random((n, L)).astype(np.float32),
                    f"SYNTH-{task}-{m}-S{s}-{tag}")
    for s in SEEDS:
        conds[s] = SemanticAsset(
            f"synthetic-{tag}", s, ri,
            rng.standard_normal((n, 15)).astype(np.float32),
            rng.standard_normal((n, 15)).astype(np.float32), perm,
            enc[("UVSPEC15", "uvvis", s)].source_id)
    return SplitAdapter(f"synthetic-{tag}", ri, labels, enc, conds, names)


# ---------------------------------------------------------------- model loading
_R4 = json.loads(R4.read_text(encoding="utf-8"))
_MODELS = {m["experiment_id"]: m for m in _R4["models"]}


def load_model(row, device="cpu"):
    eid = row["experiment_id"]
    reg = _MODELS.get(eid)
    require(reg is not None, f"{eid}: not registered in R4")
    ck = R / reg["checkpoint_path"]
    require(ck.exists(), f"{eid}: checkpoint missing")
    require(sha(ck) == reg["checkpoint_sha256"], f"{eid}: checkpoint hash mismatch")
    if reg.get("config_sha256"):
        cfg = ck.parent / "config.json"
        require(cfg.exists() and sha(cfg) == reg["config_sha256"],
                f"{eid}: config hash mismatch")
    model = build_from_row(row)
    obj = torch.load(ck, map_location="cpu", weights_only=False)
    model.load_state_dict(obj["model_state_dict"], strict=True)
    got = sum(p.numel() for p in model.parameters() if p.requires_grad)
    require(got == int(row["trainable_params"]),
            f"{eid}: parameter mismatch {got} != {row['trainable_params']}")
    return model.to(device).eval()


# ---------------------------------------------------------------- consume
def make_consume(out: Path, adapter: SplitAdapter, device):
    def consume(row, p, aux, gate, row_index, labels, label_names):
        eid = row["experiment_id"]
        task = row["task"]
        d = out / "conditions" / eid
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "probabilities.npy", p.astype(np.float32))
        if aux is not None:
            np.save(d / "aux_probabilities.npy", aux.astype(np.float32))
        if gate is not None:
            np.save(d / "gate.npy", gate.astype(np.float32))
        np.save(d / "row_index.npy", row_index)
        np.save(d / "labels.npy", labels.astype(np.float32))
        (d / "label_names.json").write_text(
            json.dumps(label_names, ensure_ascii=False), encoding="utf-8")
        thr_path = R / _REG[eid]["threshold_source"]
        thr = parse_thresholds(thr_path, task)
        require(sha(thr_path) == _REG[eid]["thresholds_sha256"],
                f"{eid}: threshold file hash mismatch")
        m = full_metrics(labels, p, 0.5)
        f = f1_scores(labels, apply_thresholds(p, thr))
        metrics = {"experiment_id": eid, "task": task,
                   "config": row["fusion_architecture"], "seed": int(row["seed"]),
                   "n": int(len(row_index)),
                   "macro_ap": m["macro_ap"], "macro_auroc": m["macro_auroc"],
                   "micro_f1_0.5": m["micro_f1"], "macro_f1_0.5": m["macro_f1"],
                   "micro_f1_valf1": f["micro_f1"], "macro_f1_valf1": f["macro_f1"],
                   "per_label_ap": m["per_label"]["ap"],
                   "per_label_f1": m["per_label"]["f1"],
                   "support": m["per_label"]["support"],
                   "threshold_source": _REG[eid]["threshold_source"],
                   "thresholds_sha256": _REG[eid]["thresholds_sha256"],
                   "probs_sha256": hashlib.sha256(p.tobytes()).hexdigest(),
                   "row_index_sha256": hashlib.sha256(row_index.tobytes()).hexdigest()}
        (d / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
        aux_sha = (hashlib.sha256(aux.tobytes()).hexdigest()
                   if aux is not None else None)
        gate_sha = (hashlib.sha256(gate.tobytes()).hexdigest()
                    if gate is not None else None)
        src_reg = _MODELS.get(eid)
        if src_reg is not None:
            weights = {"kind": "trained_checkpoint",
                       "checkpoint_path": src_reg["checkpoint_path"],
                       "checkpoint_sha256": src_reg["checkpoint_sha256"],
                       "config_sha256": src_reg.get("config_sha256")}
        elif row["fusion_architecture"] == "best_single":
            mod = "ir" if task == "Shared14" else "raman"
            e = adapter.encoders[(task, mod, int(row["seed"]))]
            weights = {"kind": "frozen_encoder", "encoder": e.source_id,
                       "encoder_modality": mod}
        elif row["fusion_architecture"] in ("prob_average", "none_prob_average"):
            mods = parse_modalities(row["modalities"])
            weights = {"kind": "probavg",
                       "encoders": [adapter.encoders[(task, m, int(row["seed"]))].source_id
                                    for m in mods]}
        else:
            src_id = f"LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS-{task}-S{int(row['seed'])}"
            weights = {"kind": "permuted_infer_source", "source_id": src_id,
                       "checkpoint_path": _MODELS[src_id]["checkpoint_path"],
                       "checkpoint_sha256": _MODELS[src_id]["checkpoint_sha256"]}
        manifest = {"schema": "line-c/c8/condition/v2", "experiment_id": eid,
                    "split": adapter.split, "task": task, "seed": int(row["seed"]),
                    "config": row["fusion_architecture"],
                    "modalities": row["modalities"],
                    "weights": weights,
                    "encoder_sources": {m: adapter.encoders[(task, m, int(row["seed"]))].source_id
                                        for m in parse_modalities(row["modalities"])},
                    "condition_source": {"seed": int(row["seed"])},
                    "row_index_sha256": metrics["row_index_sha256"],
                    "labels_sha256": hashlib.sha256(labels.tobytes()).hexdigest(),
                    "probs_sha256": metrics["probs_sha256"],
                    "aux_sha256": aux_sha, "gate_sha256": gate_sha,
                    "threshold_source": _REG[eid]["threshold_source"],
                    "thresholds_sha256": _REG[eid]["thresholds_sha256"],
                    "device": "cpu" if row["fusion_architecture"] ==
                    "chem_label_gate_permuted_infer" else device,
                    "batch_size": 4096, "dtype": "float32",
                    "amp": False,
                    "created_at": datetime.now().astimezone().isoformat()}
        (d / "source_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return consume


_REG = {r["experiment_id"]: r for r in csv.DictReader(open(REG_CSV, encoding="utf-8"))}


def execute(adapter_factory, out: Path, device):
    require(not out.exists(), f"output dir exists: {out}")
    out.mkdir(parents=True)
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA required for formal validation but unavailable")
    adapter = adapter_factory()
    device = device
    matrix = load_matrix_rows()
    t0 = datetime.now()
    run_core(matrix, adapter, lambda row: load_model(row, device),
             make_consume(out, adapter, device), device)
    n = len(list((out / "conditions").iterdir()))
    (out / "run_manifest.json").write_text(json.dumps({
        "schema": "line-c/c8/run/v1", "split": adapter.split, "n_conditions": n,
        "device": device, "started_at": t0.isoformat(),
        "finished_at": datetime.now().astimezone().isoformat(),
        "note": "unit A: inference + dual-threshold evaluation only"}, indent=2),
        encoding="utf-8")
    return adapter, out


def negative_tests():
    """四项参考负向测试：缺资产、错误行身份、错误 Seed、跨 split 条件。"""
    res = {}
    def run(name, fn):
        try:
            fn()
            res[name] = {"rejected": False}
        except Exception as e:  # noqa: BLE001
            res[name] = {"rejected": True, "msg": str(e)[:80]}
    a = build_synthetic_adapter("A")
    b = build_synthetic_adapter("B")
    enc = dict(a.encoders)
    def missing():
        enc.pop(("Shared14", "ir", 42))
        SplitAdapter(a.split, a.row_index, a.labels, enc, a.conditions, a.label_names)
    run("missing_asset", missing)
    def wrong_rows():
        bad = a.row_index.copy(); bad[0] += 1
        labels = {t: (bad.copy(), y) for t, (_, y) in a.labels.items()}
        SplitAdapter(a.split, a.row_index, labels, a.encoders, a.conditions, a.label_names)
    run("wrong_row_identity", wrong_rows)
    def wrong_seed():
        e = dict(a.encoders)
        src = e[("Shared14", "ir", 42)]
        e[("Shared14", "ir", 42)] = EncoderAsset(src.split, src.task, src.modality,
                                                123, src.row_index, src.raw,
                                                src.standardized, src.probs, src.source_id)
        SplitAdapter(a.split, a.row_index, a.labels, e, a.conditions, a.label_names)
    run("wrong_seed", wrong_seed)
    def cross_split():
        e = dict(a.encoders); e[("Shared14", "ir", 42)] = b.encoders[("Shared14", "ir", 42)]
        SplitAdapter(a.split, a.row_index, a.labels, e, a.conditions, a.label_names)
    run("cross_split", cross_split)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run-synthetic", "run-validation", "run-test"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = R / out
    if args.cmd == "run-test":
        raise SystemExit("run-test disabled: awaiting unit B/C and human approval")
    if args.cmd == "run-validation":
        adapter, o = execute(lambda: build_validation_adapter(), out, args.device)
    else:
        neg = negative_tests()
        ad_a, oa = execute(lambda: build_synthetic_adapter("A"), out / "splitA", args.device)
        ad_b, ob = execute(lambda: build_synthetic_adapter("B"), out / "splitB", args.device)
        require(not np.array_equal(ad_a.row_index, ad_b.row_index), "rows equal")
        (o := out / "splitA").mkdir(exist_ok=True) if False else None
        (out / "negative_tests.json").write_text(
            json.dumps(neg, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"nA": len(list((out / 'splitA/conditions').iterdir())),
                          "nB": len(list((out / 'splitB/conditions').iterdir())),
                          "negatives": neg}, ensure_ascii=False))
        return 0
    print(json.dumps({"split": o.name, "n": len(list((o / "conditions").iterdir()))},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
