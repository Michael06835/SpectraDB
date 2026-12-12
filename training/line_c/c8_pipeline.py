"""Line C · C8 真实执行管线（Test 受控；本轮仅合成与 Validation 回放）。

子命令：
  guard-test          真实授权/冻结负向测试（不读 Test）
  encoders            18 个冻结 Encoder 小批量真实源谱前向
  synthetic           合成端到端（全架构/λ）
  validation-replay   180 条件真实 Validation 回放并与历史预测对照
  stats-sanity        统计家族小规模 Bootstrap 回归（20 draws）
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c import validation_stats as VS  # noqa: E402
from training.line_c import condition_loader as CL  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import (  # noqa: E402
    MultimodalEmbeddingDataset, load_matrix_rows, open_modality_asset)
from training.datasets.qm9s_spectrum_dataset import QM9SSpectrumDataset  # noqa: E402
from training.line_c.metrics import (apply_thresholds, best_f1_thresholds,  # noqa: E402
                                     f1_scores, full_metrics)
from training.line_c.models import build_from_row  # noqa: E402
from training.models.spectrum_cnn1d import SpectrumStructureModel  # noqa: E402

R = C.REPO
OUT = R / "runs" / "LINE-C-C8-PRE-R1"
LAB = {"Shared14": 14, "UVSPEC15": 15}
AUX = {"Shared14": 15, "UVSPEC15": 14}
BASE = {"C2": "LINE-C-C2", "C3": "LINE-C-C3", "C4": "LINE-C-C4",
        "C5": "LINE-C-C5", "C6": "LINE-C-C6", "C7": "LINE-C-C7"}
FORMAL_FREEZE = R / "runs" / "LINE-C-C7-FREEZE-CANDIDATE-R2" / "FREEZE_CANDIDATE.json"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def exclusive_write(path: Path, data: bytes):
    if path.exists():
        raise FileExistsError(f"refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        f.write(data)


def exclusive_dir(path: Path):
    if path.exists():
        raise FileExistsError(f"output dir exists: {path}")
    path.mkdir(parents=True)


# ---------------------------------------------------------------- guard
class TestAccessDenied(RuntimeError):
    pass


REQUIRED_FREEZE_KEYS = {"schema", "status", "protocol", "models",
                        "c8_evaluation_inventory", "thresholds",
                        "validation_only_inventory", "data_dependencies", "code"}


def require_formal_freeze(freeze_path: Path, approval_path: Path,
                          expected_n_models: int = 144,
                          expected_n_c8: int = 180):
    """严格授权门禁：正式 FROZEN + 结构完整 + 批准凭证绑定哈希。"""
    if not freeze_path.exists():
        raise TestAccessDenied("formal model FREEZE missing")
    fz = json.loads(freeze_path.read_text(encoding="utf-8"))
    missing = REQUIRED_FREEZE_KEYS - set(fz)
    if missing:
        raise TestAccessDenied(f"freeze missing keys: {sorted(missing)}")
    if fz["status"] != "FROZEN":
        raise TestAccessDenied(f"freeze status {fz['status']!r} does not unlock Test")
    if len(fz.get("models", [])) != expected_n_models:
        raise TestAccessDenied("freeze model count mismatch")
    if fz.get("c8_evaluation_inventory", {}).get("n") != expected_n_c8:
        raise TestAccessDenied("C8 inventory count mismatch")
    if not fz.get("thresholds", {}).get("registry_sha256"):
        raise TestAccessDenied("threshold registry hash missing")
    if len(fz.get("data_dependencies", {})) < 5:
        raise TestAccessDenied("data dependencies incomplete")
    for m in fz["models"]:
        ck = R / m["checkpoint_path"]
        if not ck.exists() or sha(ck) != m["checkpoint_sha256"]:
            raise TestAccessDenied(f"checkpoint hash mismatch: {m['experiment_id']}")
    if not approval_path.exists():
        raise TestAccessDenied("human approval token missing")
    ap = json.loads(approval_path.read_text(encoding="utf-8"))
    need = {"approved_by", "approved_at", "scope", "freeze_sha256", "c8_conditions"}
    if not need <= set(ap):
        raise TestAccessDenied("approval token malformed")
    if ap["scope"] not in ("C8_TEST_ONCE",):
        raise TestAccessDenied("approval scope invalid")
    if ap["freeze_sha256"] != sha(freeze_path):
        raise TestAccessDenied("approval not bound to this freeze")
    if ap["c8_conditions"] != expected_n_c8:
        raise TestAccessDenied("approval condition count mismatch")
    return fz


# ---------------------------------------------------------------- encoders
def load_frozen_encoder(entry):
    ck = R / "runs" / entry["experiment_id"] / "best_model.pt"
    obj = torch.load(ck, map_location="cpu", weights_only=False)
    model = SpectrumStructureModel(num_labels=LAB[entry["task"]])
    model.load_state_dict(obj["model_state_dict"])
    model.eval()
    return model, ck


@torch.inference_mode()
def encoder_small_batch(entry, idx, batch=8):
    model, ck = load_frozen_encoder(entry)
    ds = QM9SSpectrumDataset(C.SPECTRA[entry["modality_key"]],
                             C.LABELS[entry["task"]]["path"], idx[:batch],
                             normalization="max")
    xs = torch.stack([ds[i]["spectrum"] for i in range(min(batch, len(ds)))])
    z = model.encoder(xs.float())
    logits = model.feature_head(z)
    return {"experiment_id": entry["experiment_id"], "batch": int(xs.shape[0]),
            "z_shape": list(z.shape), "finite": bool(torch.isfinite(z).all()),
            "z_sha256": hashlib.sha256(z.numpy().tobytes()).hexdigest(),
            "logits_sha256": hashlib.sha256(logits.numpy().tobytes()).hexdigest(),
            "checkpoint_sha256": sha(ck)}


# ---------------------------------------------------------------- conditions
def standardize(x, mean, std):
    return ((np.asarray(x, np.float32) - mean) / std).astype(np.float32)


def build_conditions(split: str, seed: int, kind: str):
    """kind: semantic / matched / permuted；Test/Validation 都使用对应 split 的缓存语义。"""
    c = CL.load_conditions(seed, "semantic" if kind == "semantic" else
                           ("matched" if kind == "matched" else "semantic"))
    if kind == "permuted":
        if split == "val":
            return c["val"][np.load(R / f"cache/line_c/conditions/S{seed}/perm_val.npy")]
        if split == "test":
            # 只在真实 Test 解锁后调用；本轮不触发
            n = len(c["val"])  # 占位，真实执行时由 Test 行数决定
            perm = np.random.default_rng(20261207).permutation(n)
            return c["val"][perm]
    return c[split if split != "test" else "val"]


def model_forward(model, feats, sem, mask=None):
    with torch.inference_mode():
        return model(feats, sem, mask=mask)


# ---------------------------------------------------------------- inference
def infer_trained(row, split, cached=True):
    eid = row["experiment_id"]
    d = R / "runs" / BASE[row["phase"]] / "runs" / eid
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_from_row(row).to(dev)
    obj = torch.load(d / "best_model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(obj["model_state_dict"])
    model.eval()
    task, seed = row["task"], int(row["seed"])
    entries = [e for e in C.load_model_registry()
               if e["task"] == task and int(e["seed"]) == seed]
    by = {e["modality"]: e for e in entries}
    need = row["modalities"].replace("|", "+").split("+")
    assets = [open_modality_asset(R / "cache/line_c/embeddings", by[m]) for m in need]
    ds = MultimodalEmbeddingDataset(assets, split, C.LABELS[task]["path"])
    sem = None
    if model.needs_sem:
        sem = build_conditions(split, seed, "semantic")
        if row["fusion_architecture"] == "chem_label_gate_permuted_train":
            sem = build_conditions(split, seed, "permuted")
        elif row["fusion_architecture"] == "chem_label_gate_matched":
            sem = build_conditions(split, seed, "matched")
    outs, aux = [], []
    with torch.inference_mode():
        for st in range(0, len(ds), 4096):
            chunk = np.arange(st, min(st + 4096, len(ds)))
            feats = {m: torch.from_numpy(
                standardize(np.asarray(arr[chunk]), ds._mean[m], ds._std[m])).to(dev)
                for m, arr in ds.arrays.items()}
            s = torch.from_numpy(sem[chunk]).to(dev) if sem is not None else None
            o = model(feats, s)
            outs.append(torch.sigmoid(o["logits"]).float().cpu().numpy())
            if o["aux_logits"] is not None:
                aux.append(torch.sigmoid(o["aux_logits"]).float().cpu().numpy())
    return (np.concatenate(outs, 0).astype(np.float32),
            (np.concatenate(aux, 0).astype(np.float32) if aux else None))


def infer_best_single(row, split):
    task, seed = row["task"], int(row["seed"])
    mod = {"Shared14": "IR", "UVSPEC15": "Raman"}[task]
    run = {"Shared14": {42: "EXP-IR-001-FULL", 123: "EXP-IR-001-SEED123",
                        2026: "EXP-IR-001-SEED2026"},
           "UVSPEC15": {42: "EXP-RAMAN-003-UVSPEC15-FULL",
                        123: "EXP-RAMAN-003-UVSPEC15-SEED123",
                        2026: "EXP-RAMAN-003-UVSPEC15-SEED2026"}}[task][seed]
    sub = "validation" if split == "val" else split
    return np.load(R / "runs/LINE-B-PREDICTIONS" / task / mod / run / sub
                   / "probabilities.npy"), None


def infer_probavg(row, split):
    task, seed = row["task"], int(row["seed"])
    mods = row["modalities"].replace("|", "+").split("+")
    ps = []
    for mod in mods:
        run = {"Shared14": {42: {"IR": "EXP-IR-001-FULL", "Raman": "EXP-RAMAN-001-FULL",
                                "UVVIS": "EXP-UVVIS-001-FULL"},
                            123: {"IR": "EXP-IR-001-SEED123", "Raman": "EXP-RAMAN-001-SEED123",
                                  "UVVIS": "EXP-UVVIS-001-SEED123"},
                            2026: {"IR": "EXP-IR-001-SEED2026", "Raman": "EXP-RAMAN-001-SEED2026",
                                   "UVVIS": "EXP-UVVIS-001-SEED2026"}},
                  "UVSPEC15": {42: {"IR": "EXP-IR-003-UVSPEC15-FULL",
                                    "Raman": "EXP-RAMAN-003-UVSPEC15-FULL",
                                    "UVVIS": "EXP-UVVIS-003-UVSPEC15-FULL"},
                               123: {"IR": "EXP-IR-003-UVSPEC15-SEED123",
                                     "Raman": "EXP-RAMAN-003-UVSPEC15-SEED123",
                                     "UVVIS": "EXP-UVVIS-003-UVSPEC15-SEED123"},
                               2026: {"IR": "EXP-IR-003-UVSPEC15-SEED2026",
                                      "Raman": "EXP-RAMAN-003-UVSPEC15-SEED2026",
                                      "UVVIS": "EXP-UVVIS-003-UVSPEC15-SEED2026"}}}[task][seed][mod]
        sub = "validation" if split == "val" else split
        ps.append(np.load(R / "runs/LINE-B-PREDICTIONS" / task / mod / run / sub
                          / "probabilities.npy"))
    return np.mean(np.stack(ps, 0), axis=0).astype(np.float32), None


def infer_permuted_infer(row, split):
    task, seed = row["task"], int(row["seed"])
    src = f"LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS-{task}-S{seed}"
    mrow = next(r for r in load_matrix_rows().values() if r["experiment_id"] == src)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_from_row(mrow).to(dev)
    obj = torch.load(R / "runs/LINE-C-C5/runs" / src / "best_model.pt",
                     map_location="cpu", weights_only=False)
    model.load_state_dict(obj["model_state_dict"]); model.eval()
    entries = [e for e in C.load_model_registry()
               if e["task"] == task and int(e["seed"]) == seed]
    by = {e["modality"]: e for e in entries}
    assets = [open_modality_asset(R / "cache/line_c/embeddings", by[m])
              for m in ("IR", "Raman", "UVVIS")]
    ds = MultimodalEmbeddingDataset(assets, split, C.LABELS[task]["path"])
    sem = build_conditions(split, seed, "permuted")
    outs = []
    with torch.inference_mode():
        for st in range(0, len(ds), 4096):
            chunk = np.arange(st, min(st + 4096, len(ds)))
            feats = {m: torch.from_numpy(standardize(np.asarray(arr[chunk]),
                                                     ds._mean[m], ds._std[m])).to(dev)
                     for m, arr in ds.arrays.items()}
            o = model(feats, torch.from_numpy(sem[chunk]).to(dev))
            outs.append(torch.sigmoid(o["logits"]).float().cpu().numpy())
    return np.concatenate(outs, 0).astype(np.float32), None


def infer_condition(row, split):
    if row["trained"].startswith("yes"):
        return infer_trained(row, split)
    cfg = row["fusion_architecture"]
    if cfg == "best_single":
        return infer_best_single(row, split)
    if cfg in ("prob_average", "none_prob_average"):
        return infer_probavg(row, split)
    return infer_permuted_infer(row, split)


# ---------------------------------------------------------------- statistics
def paired_stats(y, pa, pb, names):
    rows = {}
    for j in range(y.shape[1]):
        a = full_metrics(y, pa, 0.5)["per_label"]["ap"][str(j)]
        b = full_metrics(y, pb, 0.5)["per_label"]["ap"][str(j)]
        rows[names[j]] = {"ap_a": a, "ap_b": b,
                          "delta": None if (a is None or b is None) else a - b}
    return rows


def eval_condition(p, y, thr):
    m = full_metrics(y, p, 0.5)
    if thr:
        f = f1_scores(y, apply_thresholds(p, {k: {"threshold": v} if not isinstance(v, dict)
                                              else v for k, v in thr.items()}))
        m["macro_f1_valf1"] = f["macro_f1"]
    return m


# ---------------------------------------------------------------- commands
def cmd_guard_test(args):
    out = Path(args.out_dir)
    exclusive_dir(out) if not out.exists() else None
    results = []

    def expect(name, fn, needle=""):
        try:
            fn(); results.append({"case": name, "pass": False, "msg": "no error"})
        except Exception as e:  # noqa: BLE001
            results.append({"case": name, "pass": (needle in str(e) if needle else True),
                            "msg": f"{type(e).__name__}: {str(e)[:100]}"})

    cand = R / "runs/LINE-C-C7-FREEZE-CANDIDATE-R1/FREEZE_CANDIDATE.json"
    tmp = out / "synthetic"
    tmp.mkdir(parents=True, exist_ok=True)
    fake = tmp / "fake.json"
    fake.write_text(json.dumps({"status": "FROZEN"}), encoding="utf-8")
    blank = tmp / "blank_approval.json"
    blank.write_text("{}", encoding="utf-8")
    good_ap = tmp / "approval.json"
    expect("candidate_rejected", lambda: require_formal_freeze(cand, good_ap), "does not unlock")
    expect("fake_freeze_rejected", lambda: require_formal_freeze(fake, good_ap))
    fz = json.loads((R / "runs/LINE-C-C7-FREEZE-CANDIDATE-R2/FREEZE_CANDIDATE.json")
                    .read_text(encoding="utf-8"))
    fz["status"] = "FROZEN"
    complete = tmp / "synthetic_frozen.json"
    complete.write_text(json.dumps(fz), encoding="utf-8")
    expect("blank_approval_rejected",
           lambda: require_formal_freeze(complete, blank), "malformed")
    good_ap.write_text(json.dumps({"approved_by": "SYNTHETIC_TEST", "approved_at": "2026-12-09",
                                   "scope": "C8_TEST_ONCE",
                                   "freeze_sha256": sha(complete),
                                   "c8_conditions": 180}), encoding="utf-8")
    ok = True
    try:
        require_formal_freeze(complete, good_ap)
    except Exception:  # noqa: BLE001
        ok = False
    results.append({"case": "complete_synthetic_freeze_accepted", "pass": ok})
    wrong = tmp / "wrong.json"
    wrong.write_text(json.dumps({"approved_by": "X", "approved_at": "2026-12-09",
                                 "scope": "C8_TEST_ONCE", "freeze_sha256": "0" * 64,
                                 "c8_conditions": 180}), encoding="utf-8")
    expect("wrong_binding_rejected",
           lambda: require_formal_freeze(complete, wrong), "not bound")
    expect("output_conflict_rejected",
           lambda: exclusive_write(out / "conflict.txt", b"x") or
           exclusive_write(out / "conflict.txt", b"y"), "refusing")
    rep = {"schema": "line-c/c8-pre-r1/guard-test/v1", "n": len(results),
           "n_pass": sum(1 for r in results if r["pass"]), "results": results,
           "note": "仅合成授权对象；未读取 Test"}
    (out / "guard_test_report.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n": rep["n"], "n_pass": rep["n_pass"],
                      "failed": [r["case"] for r in results if not r["pass"]]},
                     ensure_ascii=False, indent=2))
    return 0 if rep["n_pass"] == rep["n"] else 2


def cmd_encoders(args):
    out = R / args.out_dir
    recs = []
    val_ri = C.load_split("val")
    for e in C.load_model_registry():
        rec = encoder_small_batch(e, val_ri[:8], batch=8)
        recs.append(rec)
    failed = [r for r in recs if not r["finite"]]
    (out / "encoder_forward_report.json").write_text(json.dumps({
        "schema": "line-c/c8-pre-r1/encoder-forward/v1", "n": len(recs),
        "n_finite": len(recs) - len(failed), "records": recs,
        "note": "18 个冻结 Encoder 真实源谱小批量前向（Validation 行），无训练"},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n": len(recs), "failed": len(failed)}, ensure_ascii=False))
    return 0 if not failed else 2


def cmd_synthetic(args):
    """合成端到端：全部架构/λ 的前向+指标+阈值（小规模）。"""
    out = R / args.out_dir
    torch.manual_seed(0)
    matrix = load_matrix_rows()
    configs = {}
    for r in matrix.values():
        if r["fusion_architecture"] in ("aux_dualhead_concat",
                                        "aux_dualhead_chem_label"):
            configs[(r["fusion_architecture"], float(r["aux_lambda"]), r["task"])] = r
        elif r["fusion_architecture"] in ("concat_mlp", "concat_linear", "concat_proj",
                                          "capacity_matched_mlp", "static_weight",
                                          "sample_gate", "generic_attention", "label_gate",
                                          "label_gate_2m", "chem_sample_gate",
                                          "chem_label_gate", "single_head"):
            configs.setdefault((r["fusion_architecture"], -1.0, r["task"]), r)
    recs = []
    for (cfg, lam, task), r in sorted(configs.items(), key=lambda x: str(x[0])):
        model = build_from_row(r).eval()
        B, L = 4, LAB[task]
        feats = {m: torch.randn(B, 256) for m in model.modalities}
        sem = torch.randn(B, 15) if model.needs_sem else None
        with torch.inference_mode():
            o = model(feats, sem)
        y = (torch.rand(B, L) > 0.5).float().numpy()
        p = torch.sigmoid(o["logits"]).numpy()
        m = full_metrics(y, p, 0.5)
        thr = best_f1_thresholds(y, p)
        recs.append({"config": cfg, "lambda": lam, "task": task,
                     "params": int(sum(q.numel() for q in model.parameters()
                                       if q.requires_grad)),
                     "logits_shape": list(o["logits"].shape),
                     "macro_ap": m["macro_ap"],
                     "thresholds_verified": all(v.get("verified") for v in thr.values()),
                     "aux_shape": (list(o["aux_logits"].shape)
                                   if o["aux_logits"] is not None else None)})
    (out / "synthetic_e2e_report.json").write_text(json.dumps({
        "schema": "line-c/c8-pre-r1/synthetic-e2e/v1", "n_configs": len(recs),
        "records": recs,
        "note": "合成端到端仅验证工程路径，不产生科学结论"},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n_configs": len(recs)}, ensure_ascii=False))
    return 0


def cmd_validation_replay(args):
    out = R / args.out_dir
    mat = load_matrix_rows()
    c8 = [r for r in mat.values() if "C8_test_once" in r.get("evaluation_rule", "")]
    if len(c8) != 180:
        raise SystemExit(f"C8 rows {len(c8)}")
    val_ri = C.load_split("val")
    Y = {"Shared14": np.asarray(np.load(C.LABELS["Shared14"]["path"])[val_ri], np.float32),
         "UVSPEC15": np.asarray(np.load(C.LABELS["UVSPEC15"]["path"])[val_ri], np.float32)}
    thr_reg = {r["experiment_id"]: r for r in csv.DictReader(
        open(R / "runs/LINE-C-C7-VERIFY-R1/c8_threshold_registry.csv", encoding="utf-8"))}
    recs, worst = [], {"diff": 0.0, "eid": None}
    t0 = time.time()
    for i, r in enumerate(sorted(c8, key=lambda x: x["experiment_id"])):
        eid = r["experiment_id"]
        p, aux = infer_condition(r, "val")
        y = Y[r["task"]]
        hist_p = None
        if r["trained"].startswith("yes"):
            hist_p = np.load(R / "runs" / BASE[r["phase"]] / "runs" / eid
                             / "validation_probabilities.npy")
        elif r["fusion_architecture"] == "best_single":
            mod = {"Shared14": "IR", "UVSPEC15": "Raman"}[r["task"]]
            run = {"Shared14": {42: "EXP-IR-001-FULL", 123: "EXP-IR-001-SEED123",
                                2026: "EXP-IR-001-SEED2026"},
                   "UVSPEC15": {42: "EXP-RAMAN-003-UVSPEC15-FULL",
                                123: "EXP-RAMAN-003-UVSPEC15-SEED123",
                                2026: "EXP-RAMAN-003-UVSPEC15-SEED2026"}}[r["task"]][int(r["seed"])]
            hist_p = np.load(R / "runs/LINE-B-PREDICTIONS" / r["task"] / mod / run
                             / "validation" / "probabilities.npy")
        elif r["fusion_architecture"] in ("prob_average", "none_prob_average"):
            hist_p = np.load(R / "runs/LINE-C-C2-VERIFY-R1/conditions" /
                             (f"PROBAVG|{r['modalities'].replace('|','+')}|{r['task']}|"
                              f"S{r['seed']}").replace("|", "_").replace("+", "_") /
                             "validation_probabilities.npy")
        else:
            hist_p = np.load(R / "runs/LINE-C-C5/conditions" / eid
                             / "validation_probabilities.npy")
        d = float(np.abs(p - hist_p).max())
        if d > worst["diff"]:
            worst = {"diff": d, "eid": eid}
        m = eval_condition(p, y, None)
        recs.append({"experiment_id": eid, "task": r["task"], "kind": ("trained" if
                     r["trained"].startswith("yes") else "evaluation"),
                     "macro_ap": m["macro_ap"], "macro_auroc": m["macro_auroc"],
                     "max_abs_diff_vs_history": d,
                     "probs_sha256": hashlib.sha256(p.tobytes()).hexdigest()})
        if (i + 1) % 30 == 0:
            print(f"  {i+1}/180", flush=True)
    (out / "validation_replay_report.json").write_text(json.dumps({
        "schema": "line-c/c8-pre-r1/validation-replay/v1", "n": len(recs),
        "worst_abs_diff": worst, "seconds": round(time.time() - t0, 1),
        "n_over_1e-6": sum(1 for x in recs if x["max_abs_diff_vs_history"] > 1e-6),
        "records": recs, "note": "180 条件真实 Validation 回放；与历史预测对照"},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n": len(recs), "worst": worst,
                      "n_over_1e-6": sum(1 for x in recs
                                         if x["max_abs_diff_vs_history"] > 1e-6)},
                     ensure_ascii=False))
    return 0


def cmd_stats_sanity(args):
    out = R / args.out_dir
    val_ri = C.load_split("val")
    Y = {"Shared14": np.asarray(np.load(C.LABELS["Shared14"]["path"])[val_ri], np.float32),
         "UVSPEC15": np.asarray(np.load(C.LABELS["UVSPEC15"]["path"])[val_ri], np.float32)}
    scaf = __import__("pandas").read_csv(
        R / "processed/qm9s/prepared/qm9s_manifest_with_modality_validity.csv",
        usecols=["row_index", "murcko_scaffold"])
    smap = dict(zip(scaf["row_index"].astype(int), scaf["murcko_scaffold"]))
    dm = VS.build_draw_matrix(R / "runs/LINE-C-C2-VERIFY-R1/scaffold_draw_matrix.npy",
                              val_ri, smap,
                              "e52fe75827abab6c6fe6d2c21b92e6532678d40ffb725e759031d3cfbdca8feb",
                              2852)
    sub = np.random.default_rng(20261207).choice(dm.B, size=args.draws, replace=False)
    rows = []
    for task in ("Shared14", "UVSPEC15"):
        ids = [r["experiment_id"] for r in load_matrix_rows().values()
               if r["phase"] == "C7" and "MASK" in r["experiment_id"]
               and r["task"] == task]
        base = [i.replace("MASK-IR-", "IR_Raman_UVVIS-").replace("MASK-UVVIS-", "IR_Raman_UVVIS-")
                for i in ids]
        for b_id, m_id in zip(base, ids):
            # 正常模型概率
            src = next(r for r in load_matrix_rows().values()
                       if r["experiment_id"] == "LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS-"
                       + task + "-S" + m_id.split("-S")[-1])
            pa = np.load(R / "runs/LINE-C-C5/runs" / src["experiment_id"]
                         / "validation_probabilities.npy")
            pb = np.load(R / "runs/LINE-C-C7/conditions" / m_id
                         / "validation_probabilities.npy")
            prep_a = VS.prepare_labels(Y[task], pa)
            prep_b = VS.prepare_labels(Y[task], pb)
            eff = []
            for bi in sub:
                w = dm.weights(int(bi), len(val_ri))
                x = VS.macro_ap_prepared(prep_a, w); yv = VS.macro_ap_prepared(prep_b, w)
                eff.append(None if (x is None or yv is None) else x - yv)
            good = [e for e in eff if e is not None]
            rows.append({"task": task, "mask": m_id, "n_draws": len(eff),
                         "n_valid": len(good),
                         "mean": float(np.mean(good)) if good else None})
    (out / "stats_sanity_report.json").write_text(json.dumps({
        "schema": "line-c/c8-pre-r1/stats-sanity/v1", "draws": args.draws,
        "records": rows,
        "note": f"仅 {args.draws} 次固定抽样工程 sanity；不代表正式 2000 次结果"},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "draws": args.draws}, ensure_ascii=False))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["guard-test", "encoders", "synthetic",
                                    "validation-replay", "stats-sanity"])
    ap.add_argument("--out-dir", default="runs/LINE-C-C8-PRE-R1")
    ap.add_argument("--draws", type=int, default=20)
    args = ap.parse_args()
    out = R / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    return {"guard-test": cmd_guard_test, "encoders": cmd_encoders,
            "synthetic": cmd_synthetic, "validation-replay": cmd_validation_replay,
            "stats-sanity": cmd_stats_sanity}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main() or 0)
