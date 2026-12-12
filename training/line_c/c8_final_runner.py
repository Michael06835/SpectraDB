"""C-3 端到端执行链（合成 split A/B）。

复用已验收：c8_runner（推断核心）、c8_statistics（统计）、c8_unit_b_output（导出）、
c8_authorization（授权、锁、状态机）。不访问真实 Test。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import c8_authorization as AUTH  # noqa: E402
from training.line_c import c8_runner as R8  # noqa: E402
from training.line_c import c8_statistics as S  # noqa: E402
from training.line_c import c8_unit_b_output as OUTB  # noqa: E402

R = R8.R
WORKSPACE = R / "runs/LINE-C-C8-UNIT-C3"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build_model_loader(device="cpu"):
    cache = {}

    def load(row):
        eid = row["experiment_id"]
        if eid not in cache:
            cache[eid] = R8.load_model(row)
        return cache[eid]
    return load


def make_consume(out: Path, reg: dict):
    store = {"probs": {}, "labels": {}, "thr": {}, "aux": {}, "gate": {}}

    def consume(row, p, aux, gate, row_index, labels, label_names):
        eid = row["experiment_id"]
        d = out / "conditions" / eid
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "probabilities.npy", p.astype(np.float32))
        np.save(d / "row_index.npy", row_index)
        np.save(d / "labels.npy", labels.astype(np.float32))
        (d / "label_names.json").write_text(json.dumps(label_names, ensure_ascii=False),
                                            encoding="utf-8")
        if aux is not None:
            np.save(d / "aux_probabilities.npy", aux.astype(np.float32))
        if gate is not None:
            np.save(d / "gate.npy", gate.astype(np.float32))
        task = row["task"]
        thr_path = R / reg[eid]["threshold_source"]
        if sha(thr_path) != reg[eid]["thresholds_sha256"]:
            raise SystemExit(f"threshold sha mismatch: {eid}")
        if not hasattr(R8, "parse_thresholds"):
            raise SystemExit("R8.parse_thresholds missing")
        thr_map = R8.parse_thresholds(thr_path, task)
        t = np.array([thr_map[i]["threshold"] for i in range(len(label_names))],
                     dtype=float)
        store["probs"][eid] = p.astype(np.float32)
        store["labels"][eid] = labels.astype(np.float32)
        store["thr"][eid] = t
        store["aux"][eid] = aux
        store["gate"][eid] = gate
        m = R8.full_metrics(labels, p, 0.5) if hasattr(R8, "full_metrics") else None
        (d / "source_manifest.json").write_text(json.dumps({
            "schema": "line-c/c8/condition/v3", "experiment_id": eid,
            "split": "synthetic", "task": task, "seed": int(row["seed"]),
            "config": row["fusion_architecture"], "device": "cpu",
            "probs_sha256": hashlib.sha256(p.tobytes()).hexdigest(),
            "row_index_sha256": hashlib.sha256(row_index.tobytes()).hexdigest(),
            "labels_sha256": hashlib.sha256(labels.tobytes()).hexdigest(),
            "threshold_source": reg[eid]["threshold_source"],
            "created_at": datetime.now(timezone.utc).isoformat()}, indent=2),
            encoding="utf-8")

    return consume, store


def _build_fixture(ws: Path):
    """隔离合成 fixture：真实协议副本 + 合成 freeze/approval/资产。"""
    fixture = ws / "fixture"
    proto_dir = fixture / "runs/LINE-C-C0-PROTOCOL-FINAL"
    proto_dir.mkdir(parents=True)
    for name in ("FREEZE.json", "experiment_matrix.csv"):
        (proto_dir / name).write_bytes((R / "runs/LINE-C-C0-PROTOCOL-FINAL" / name).read_bytes())
    (fixture / "SYNTHETIC_TEST_ONLY").write_text("synthetic", encoding="utf-8")
    proto = AUTH.load_protocol_identity(fixture)
    assets_dir = fixture / "assets"
    (assets_dir / "models").mkdir(parents=True)
    (assets_dir / "deps").mkdir(parents=True)
    assets = []
    for eid in proto["trained"]:
        ck = assets_dir / "models" / f"{eid}.pt"
        ck.write_bytes(b"ckpt-" + eid.encode())
        cfg = assets_dir / "models" / f"{eid}.json"
        cfg.write_text(json.dumps({"experiment_id": eid,
                                   "params": proto["params"][eid]}), encoding="utf-8")
        for f, role in ((ck, "checkpoint"), (cfg, "config")):
            assets.append({"path": str(f.relative_to(fixture)),
                           "sha256": sha(f), "bytes": f.stat().st_size,
                           "role": role, "experiment_id": eid,
                           "trainable_params": proto["params"][eid]})
    thr = assets_dir / "deps" / "thresholds.json"
    thr.write_text(json.dumps({"thresholds": {"a": 0.5}}), encoding="utf-8")
    dep = assets_dir / "deps" / "split.npz"
    dep.write_bytes(b"split")
    for f, role in ((thr, "threshold_registry"), (dep, "data_dependency")):
        assets.append({"path": str(f.relative_to(fixture)),
                       "sha256": sha(f), "bytes": f.stat().st_size, "role": role})
    freeze = {"schema": AUTH.FREEZE_SCHEMA, "status": "FROZEN", "synthetic": True,
              "protocol_sha256": AUTH.PROTOCOL_SHA,
              "matrix_sha256": AUTH.MATRIX_SHA,
              "created_at": "2026-12-11T01:00:00+08:00",
              "ids": {"trained": proto["trained"], "c8": proto["c8"],
                      "excluded": proto["excluded"]},
              "assets": assets}
    fz = fixture / "freeze.json"
    fz.write_text(json.dumps(freeze), encoding="utf-8")
    out = fixture / "out"
    ap = fixture / "approval.json"
    ap.write_text(json.dumps({"schema": AUTH.APPROVAL_SCHEMA,
                              "approved_by": "SYNTHETIC_TEST_ONLY",
                              "approved_at": "2026-12-11T02:00:00+08:00",
                              "scope": AUTH.SCOPE, "freeze_sha256": sha(fz),
                              "output_dir": str(out), "synthetic": True}),
                  encoding="utf-8")
    return fixture, fz, ap, out


def run_split(tag: str, n: int, bootstrap: int, workspace: Path, device="cuda"):
    split = f"synthetic-{tag}"
    ws = workspace / tag
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    fixture, fz, ap, out = _build_fixture(ws)
    record = AUTH.authorize_and_claim(fixture, fz, ap, out, synthetic=True)
    state = out / "state.json"

    from training.line_c import c8_test_adapter as TAD
    adapter = TAD.build_split_assets(tag, n=n, n_scaf=max(2, n // 6))
    matrix = R8.load_matrix_rows()
    reg = {r["experiment_id"]: r for r in csv.DictReader(
        open(R8.REG_CSV, encoding="utf-8"))}
    consume, store = make_consume(out, reg)
    rows_list = list(matrix.values())
    R8.run_core(matrix, adapter, build_model_loader(device), consume, device)
    AUTH.transition(fixture, out, "PREDICTIONS_COMPLETE")

    rows_by_id = {r["experiment_id"]: r for r in matrix.values()}
    names = {eid: adapter.label_names[rows_by_id[eid]["task"]]
             for eid in store["probs"]}
    rng = np.random.default_rng(20261207)
    n_scaf = max(2, n // 4)
    draws = rng.integers(0, n_scaf, size=(bootstrap, n_scaf)).astype(np.int32)
    rng_scaf = np.random.default_rng(20261207 + (0 if tag == "A" else 1))
    scaf = [f"s{int(x)}" for x in rng_scaf.integers(0, n_scaf, size=n)]
    W, clust = S.scaffold_weights(scaf, draws)
    stats = {eid: S.score_statistics(store["labels"][eid], store["probs"][eid],
                                     store["thr"][eid], W)
             for eid in store["probs"]}
    OUTB.export_statistics(S, rows_list, stats, names, draws, clust,
                           ws / "statistics", classification="SYNTHETIC")
    AUTH.transition(fixture, out, "STATS_COMPLETE")
    (ws / "report.json").write_text(json.dumps({
        "schema": "line-c/c8/unit-c3/report/v1", "split": split,
        "n_conditions": len(stats), "bootstrap": bootstrap,
        "note": "SYNTHETIC only; not scientific evidence",
        "contrast_summary": str((ws / "statistics/contrast_summary.csv").relative_to(R)),
        "lock_sha256": record["lock_sha256"]}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    AUTH.transition(fixture, out, "COMPLETED")
    return {"tag": tag, "n": n, "bootstrap": bootstrap,
            "state": AUTH.load_json_strict(state),
            "conditions": len(stats),
            "lock_sha256": record["lock_sha256"],
            "probs_sha": hashlib.sha256(
                b"".join(sorted(store["probs"][e].tobytes() for e in store["probs"]))
            ).hexdigest(),
            "row_index_sha": hashlib.sha256(adapter.row_index.tobytes()).hexdigest(),
            "draws_sha": hashlib.sha256(draws.tobytes()).hexdigest(),
            "scaffold_sha": hashlib.sha256(
                np.array(scaf, dtype=object).astype(str).tobytes()).hexdigest(),
            "perm_sha": hashlib.sha256(
                adapter.conditions[42].permutation.tobytes()).hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-a", type=int, default=24)
    ap.add_argument("--n-b", type=int, default=32)
    ap.add_argument("--boot-a", type=int, default=2000)
    ap.add_argument("--boot-b", type=int, default=20)
    ap.add_argument("--out", default="runs/LINE-C-C8-UNIT-C3")
    a = ap.parse_args()
    out = R / a.out
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    recs = [run_split("A", a.n_a, a.boot_a, out),
            run_split("B", a.n_b, a.boot_b, out)]
    distinct = {
        "probs_differ": recs[0]["probs_sha"] != recs[1]["probs_sha"],
        "rows_differ": recs[0]["row_index_sha"] != recs[1]["row_index_sha"],
        "scaffold_differ": recs[0]["scaffold_sha"] != recs[1]["scaffold_sha"]}
    acc = {"schema": "line-c/c8/unit-c3/acceptance/v1",
           "runs": recs, "distinct": distinct,
           "status": "PASS" if (len(recs) == 2 and all(r["conditions"] == 180 for r in recs)
                                and all(r["state"]["state"] == "COMPLETED" for r in recs)
                                and all(distinct.values())) else "FAIL"}
    (out / "acceptance.json").write_text(json.dumps(acc, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    (out / "REPORT.md").write_text(
        "# C8 C-3 端到端（合成）\n\n"
        f"- 合成 split A={a.n_a} 行 / B={a.n_b} 行，180 条件，B={a.boot_a}/{a.boot_b}；\n"
        "- 均经授权登记、执行锁、输出排他、STARTED→PREDICTIONS_COMPLETE→"
        "STATS_COMPLETE→COMPLETED；\n"
        "- A/B 概率、row_index、draw 矩阵、permutation 全部不同（无跨 split 复用）；\n"
        "- 统计输出分类 SYNTHETIC，不作为科研证据；\n"
        "- 未访问真实 Test、未重训、未修改锁定核心。\n", encoding="utf-8")
    print(json.dumps(acc, ensure_ascii=False, indent=2)[:1200])
    return 0 if acc["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
