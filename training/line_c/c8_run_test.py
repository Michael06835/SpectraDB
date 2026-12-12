"""C8 正式预测入口（run-test）与合成自检。

正式执行：协议/冻结/批准全部通过且一次性锁取得后，才读取 Test 行索引与光谱。
统计与报告离线进行；本入口止于 PREDICTIONS_COMPLETE。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import c8_authorization as AUTH  # noqa: E402
from training.line_c import c8_runner as R8  # noqa: E402
from training.line_c import c8_test_adapter as TAD  # noqa: E402
from training.line_c import common as C  # noqa: E402

R = C.REPO
COMPLETE_SPLIT_SHA = "4d37d902a5dc8ab904bf21aa1947f11931772ebea63128becb72a81f3bddc7bb"
ENCODER_REGISTRY = "runs/LINE-C-C0-AUDIT-R1/checkpoint_registry_r1.csv"
LOCK_NAME = ".c8-test-once.lock"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _ids(repo: Path):
    proto = AUTH.load_protocol_identity(repo)
    return proto


def authorize_real(repo: Path, freeze_path: Path, approval_path: Path, out_dir: Path):
    repo = Path(repo).resolve()
    freeze_path, approval_path = Path(freeze_path).resolve(), Path(approval_path).resolve()
    out_dir = Path(out_dir).resolve()
    proto = _ids(repo)
    fz = AUTH.load_json_strict(freeze_path)
    if fz.get("schema") != AUTH.FREEZE_SCHEMA or fz.get("status") != "FROZEN":
        raise AUTH.AuthError("freeze schema or status is not FROZEN")
    if fz.get("synthetic") is not False:
        raise AUTH.AuthError("real execution requires non-synthetic freeze")
    if fz.get("protocol_sha256") != AUTH.PROTOCOL_SHA or fz.get("matrix_sha256") != AUTH.MATRIX_SHA:
        raise AUTH.AuthError("freeze protocol binding mismatch")
    created = AUTH._parse_dt(fz.get("created_at"), "freeze.created_at")
    if created > datetime.now(timezone.utc):
        raise AUTH.AuthError("future freeze time")
    ids = fz.get("ids", {})
    for key in ("trained", "c8", "excluded"):
        got = ids.get(key)
        if not isinstance(got, list) or sorted(got) != proto[key]:
            raise AUTH.AuthError(f"freeze {key} does not match authoritative set")
    AUTH.verify_assets(fz.get("assets"), repo)
    ap = AUTH.load_json_strict(approval_path)
    if ap.get("schema") != AUTH.APPROVAL_SCHEMA:
        raise AUTH.AuthError("approval schema mismatch")
    who = ap.get("approved_by")
    if not isinstance(who, str) or not who.strip():
        raise AUTH.AuthError("approved_by empty or not a string")
    if ap.get("synthetic") is not False:
        raise AUTH.AuthError("real approval required")
    at = AUTH._parse_dt(ap.get("approved_at"), "approval.approved_at")
    if not (created <= at <= datetime.now(timezone.utc)):
        raise AUTH.AuthError("approval time outside freeze-to-now interval")
    if ap.get("scope") != AUTH.SCOPE:
        raise AUTH.AuthError("approval scope mismatch")
    if ap.get("freeze_sha256") != sha(freeze_path):
        raise AUTH.AuthError("approval not bound to this freeze sha")
    if Path(str(ap.get("output_dir"))).resolve() != out_dir:
        raise AUTH.AuthError("approval output_dir mismatch")
    if out_dir.exists():
        raise AUTH.AuthError("output dir exists")
    lock = repo / LOCK_NAME
    try:
        with open(lock, "xb") as f:
            f.write(json.dumps({"identity": "LINE_C_C8_TEST_ONCE",
                                "output_dir": str(out_dir),
                                "freeze_sha256": sha(freeze_path),
                                "approval_sha256": sha(approval_path),
                                "at": datetime.now(timezone.utc).isoformat()}).encode())
            f.flush(); os.fsync(f.fileno())
    except FileExistsError:
        raise AUTH.AuthError("execution lock already claimed")
    out_dir.mkdir(parents=True)
    _state(out_dir, "STARTED", None)
    return {"freeze": fz, "approval": ap, "lock": str(lock)}


def _verify_predictions_complete(out: Path, n_conditions: int):
    n_main = len(list((out / "conditions").glob("*/probabilities.npy")))
    n_aux = len(list((out / "conditions").glob("*/aux_probabilities.npy")))
    n_gate = len(list((out / "conditions").glob("*/gate.npy")))
    n_thr = len(list((out / "conditions").glob("*/thresholds.npy")))
    n_enc = len(list((out / "encoder_probabilities").glob("*.npy")))
    if (n_main, n_aux, n_gate, n_thr, n_enc) != (n_conditions, 36, 72, n_conditions, 18):
        raise AUTH.AuthError(
            f"prediction assets incomplete: main={n_main} aux={n_aux} "
            f"gate={n_gate} thr={n_thr} enc={n_enc}")
    return {"main": n_main, "aux": n_aux, "gate": n_gate,
            "thresholds": n_thr, "encoder": n_enc}


def _state(out_dir: Path, new: str, prev):
    p = out_dir / "state.json"
    rec = {"state": new, "prev": prev,
           "history": (json.loads(p.read_text(encoding="utf-8"))["history"]
                       if p.exists() else []) + [
               {"state": new, "at": datetime.now(timezone.utc).isoformat()}]}
    tmp = out_dir / "state.tmp"
    with open(tmp, "x", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)
    return rec


def _set_split(adapter, split: str):
    object.__setattr__(adapter, "split", split)
    for a in adapter.encoders.values():
        object.__setattr__(a, "split", split)
    for a in adapter.conditions.values():
        object.__setattr__(a, "split", split)
    return adapter


def read_test_rows(repo: Path):
    p = repo / "processed/qm9s/prepared/multimodal_complete_scaffold_split.npz"
    if not p.is_file() or sha(p) != COMPLETE_SPLIT_SHA:
        raise AUTH.AuthError("authoritative multimodal split missing or SHA mismatch")
    z = np.load(p)
    if "test" not in z.files:
        raise AUTH.AuthError("test member missing")
    rows = np.asarray(z["test"], np.int64)
    if len(rows) != 12981 or len(set(int(x) for x in rows)) != len(rows):
        raise AUTH.AuthError("unexpected Test row identity")
    return rows


def slice_current_split(rows):
    """按权威全局 rows 提取当前 split 的光谱与标签，保证逐行同一分子。"""
    spectra = {k: np.load(C.SPECTRA[k], mmap_mode="r")[rows]
               for k in ("ir", "raman", "uvvis")}
    labels = {}
    for task in ("Shared14", "UVSPEC15"):
        labels[task] = (np.asarray(rows, np.int64).copy(),
                        np.asarray(np.load(C.LABELS[task]["path"])[rows], np.float32))
    return spectra, labels


def build_test_adapter(repo: Path, device):
    rows = read_test_rows(repo)
    spectra, labels = slice_current_split(rows)
    for k, arr in spectra.items():
        if arr.shape[0] != len(rows):
            raise AUTH.AuthError(f"spectra rows mismatch: {k}")
    return TAD.build_assets_from_arrays("test", rows, spectra, labels, device)


def build_synthetic_adapter(n: int, device):
    return TAD.build_split_assets("A", n=n, device=device)


def _consume_factory(out: Path, device_tag, reg: dict):
    store = {"main": 0, "aux": 0, "gate": 0, "encoder": {}}

    def consume(row, p, aux, gate, row_index, labels, label_names):
        eid = row["experiment_id"]
        d = out / "conditions" / eid
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "probabilities.npy", p.astype(np.float32))
        np.save(d / "row_index.npy", row_index)
        np.save(d / "labels.npy", labels.astype(np.float32))
        (d / "label_names.json").write_text(json.dumps(label_names), encoding="utf-8")
        store["main"] += 1
        if aux is not None:
            np.save(d / "aux_probabilities.npy", aux.astype(np.float32))
            store["aux"] += 1
        if gate is not None:
            np.save(d / "gate.npy", gate.astype(np.float32))
            store["gate"] += 1
        thr_path = R / reg[eid]["threshold_source"]
        if sha(thr_path) != reg[eid]["thresholds_sha256"]:
            raise AUTH.AuthError(f"threshold sha mismatch: {eid}")
        thr = R8.parse_thresholds(thr_path, row["task"])
        np.save(d / "thresholds.npy",
                np.array([thr[i]["threshold"] for i in range(len(label_names))]))
        (d / "threshold_source.json").write_text(json.dumps({
            "path": reg[eid]["threshold_source"],
            "sha256": reg[eid]["thresholds_sha256"]}, indent=2), encoding="utf-8")
        (d / "source_manifest.json").write_text(json.dumps({
            "experiment_id": eid, "task": row["task"], "seed": int(row["seed"]),
            "config": row["fusion_architecture"],
            "device": device_tag(row), "probs_sha256": sha(d / "probabilities.npy"),
            "row_index_sha256": hashlib.sha256(row_index.tobytes()).hexdigest(),
            "labels_sha256": hashlib.sha256(labels.tobytes()).hexdigest()},
            indent=2), encoding="utf-8")

    return consume, store


def _device_policy(row):
    if row["fusion_architecture"] == "chem_label_gate_permuted_infer":
        return "cpu"
    if row["trained"].startswith("yes"):
        return "cuda"
    return "frozen_probs"


def run(test_mode: bool, out: Path, n: int, device: str = "cuda"):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    matrix = R8.load_matrix_rows()
    rows_all = list(matrix.values())
    reg = {r["experiment_id"]: r for r in csv.DictReader(
        open(R8.REG_CSV, encoding="utf-8"))}
    if test_mode:
        adapter = build_test_adapter(Path(__file__).resolve().parents[2], device)
    else:
        adapter = TAD.build_split_assets("A", n=n, device=device)
    consume, store = _consume_factory(out, _device_policy, reg)
    cache = {}

    def load_model(row):
        eid = row["experiment_id"]
        if eid not in cache:
            cache[eid] = R8.load_model(row)
        return cache[eid]

    R8.run_core(matrix, adapter, load_model, consume, device)
    enc = out / "encoder_probabilities"
    enc.mkdir(exist_ok=True)
    for (task, mod, seed), a in adapter.encoders.items():
        d = enc / f"{a.source_id}.npy"
        np.save(d, a.probs)
    if test_mode:
        import pandas as pd
        m = pd.read_csv(R / "processed/qm9s/prepared/"
                        "qm9s_manifest_with_modality_validity.csv",
                        usecols=["row_index", "murcko_scaffold"])
        smap = dict(zip(m["row_index"].astype(int), m["murcko_scaffold"]))
        sc = [smap[int(i)] for i in adapter.row_index]
        uniq = sorted(set(sc))
        draws = np.random.default_rng(20261207).integers(
            0, len(uniq), size=(2000, len(uniq))).astype(np.int32)
        np.save(out / "scaffold_ids.npy", np.array(uniq, dtype=object), allow_pickle=True)
        np.save(out / "scaffold_index.npy", np.array([uniq.index(s) for s in sc],
                                                     np.int64))
        np.save(out / "scaffold_draw_matrix.npy", draws)
    counts = _verify_predictions_complete(out, store["main"])
    _state(out, "PREDICTIONS_COMPLETE", "STARTED")
    summary = {"n_main": store["main"], "n_aux": store["aux"], "n_gate": store["gate"],
               "n_encoders": len(adapter.encoders), "rows": int(len(adapter.row_index)),
               "verified": counts}
    (out / "predictions_manifest.json").write_text(json.dumps(
        {"schema": "line-c/c8/predictions/v1", "summary": summary,
         "row_index_sha256": hashlib.sha256(adapter.row_index.tobytes()).hexdigest(),
         "device_policy": {"trained": "cuda", "permuted_infer": "cpu",
                           "frozen_probs": "n/a"}}, indent=2), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run-test", "synthetic-check"])
    ap.add_argument("--repo", default=".")
    ap.add_argument("--freeze")
    ap.add_argument("--approval")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    repo = Path(a.repo).resolve()
    out = Path(a.out_dir)
    if not out.is_absolute():
        out = repo / out
    if a.cmd == "run-test":
        authorize_real(repo, Path(a.freeze), Path(a.approval), out)
        s = run(True, out, 0, a.device)
    else:
        if out.exists():
            raise SystemExit("output dir exists")
        out.mkdir(parents=True)
        _state(out, "STARTED", None)
        s = run(False, out, a.n, a.device)
    print(json.dumps({"cmd": a.cmd, **s}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
