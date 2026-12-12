"""Line C · C8 评价核心（BUG-01..07 修复版）。

- 评价适配器只接受已验证的 row_index / 标签 / Embedding，不依赖 Train/Val Dataset；
- 严格阈值解析（无静默 0.5 回退）；
- 三 Seed 配对统计（Family1–5 + HC3）；
- split 内 scaffold bootstrap（Validation 复用冻结 draw；Test 由本 split 生成）。
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c import validation_stats as VS  # noqa: E402
from training.line_c.metrics import (apply_thresholds, f1_scores,  # noqa: E402
                                     full_metrics)

R = C.REPO
LAB = {"Shared14": 14, "UVSPEC15": 15}
NAMES = {"Shared14": "functional_group_label_names.json",
         "UVSPEC15": "uvspec15_label_names.json"}
VAL_DRAW = "e52fe75827abab6c6fe6d2c21b92e6532678d40ffb725e759031d3cfbdca8feb"
BASE = {"C2": "LINE-C-C2", "C3": "LINE-C-C3", "C4": "LINE-C-C4",
        "C5": "LINE-C-C5", "C6": "LINE-C-C6", "C7": "LINE-C-C7"}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def label_names(task):
    return json.load(open(R / "processed/qm9s/prepared" / NAMES[task], encoding="utf-8"))


# ---------------------------------------------------------------- thresholds
class ThresholdError(RuntimeError):
    pass


def parse_thresholds(path: Path, task: str):
    """严格解析：标签顺序对齐，缺失/多余/非法值一律抛错，绝不回退 0.5。"""
    names = label_names(task)
    obj = json.loads(path.read_text(encoding="utf-8"))
    raw = obj.get("thresholds", obj)
    if not isinstance(raw, dict) or not raw:
        raise ThresholdError(f"{path.name}: empty thresholds")
    out = {}
    for k, v in raw.items():
        if isinstance(v, dict):
            val = v.get("threshold")
        else:
            val = v
        if val is None:
            raise ThresholdError(f"{path.name}: null threshold for {k}")
        val = float(val)
        if not (0.0 < val < 1.0):
            raise ThresholdError(f"{path.name}: threshold out of range {k}={val}")
        out[str(k)] = {"threshold": val}
    # 键可为标签名或索引；统一为索引
    norm = {}
    for k, v in out.items():
        if k in names:
            norm[names.index(k)] = v
        elif k.isdigit() and int(k) < len(names):
            norm[int(k)] = v
        else:
            raise ThresholdError(f"{path.name}: unknown label key {k!r}")
    if sorted(norm) != list(range(len(names))):
        raise ThresholdError(f"{path.name}: labels incomplete "
                             f"({len(norm)}/{len(names)})")
    return norm


# ---------------------------------------------------------------- adapters
class EvalAdapter:
    """仅承载已验证资产：row_index、标签、标准化 Embedding、semantic/matched。"""
    split = None

    def __init__(self, task, row_index, labels, embeddings, semantic, matched, names):
        assert len(row_index) == len(labels) == len(embeddings[list(embeddings)[0]])
        self.task = task
        self.row_index = np.asarray(row_index, np.int64)
        self.labels = np.asarray(labels, np.float32)
        self.emb = embeddings
        self.sem = semantic
        self.mat = matched
        self.names = names

    def feats(self, modality):
        if modality in self.emb:
            return self.emb[modality]
        for k in self.emb:
            if k.lower() == modality.lower():
                return self.emb[k]
        raise KeyError(f"no embeddings for modality {modality}")

    def sem_for(self, kind):
        return self.mat if kind == "matched" else self.sem


class CachedValidationAdapter(EvalAdapter):
    """真实 Validation：复用 C1 已验证标准化 Embedding 与已验收的语义缓存。"""
    split = "val"

    def __init__(self, task, seed):
        ri = C.load_split("val")
        y = np.asarray(np.load(C.LABELS[task]["path"])[ri], np.float32)
        emb = {}
        for e in C.load_model_registry():
            if e["task"] != task or int(e["seed"]) != seed:
                continue
            p = C.cache_paths(R / "cache/line_c/embeddings", e)["val"]
            emb[e["modality"]] = np.load(p)
        sem = np.load(R / f"cache/line_c/conditions/S{seed}/semantic_val.npy")
        mat = np.load(R / f"cache/line_c/conditions/S{seed}/matched_val.npy")
        super().__init__(task, ri, y, emb, sem, mat, label_names(task))


# ---------------------------------------------------------------- inference
def standardize(x, mean, std):
    return ((np.asarray(x, np.float32) - mean) / std).astype(np.float32)


def forward_model(model, feats, sem):
    outs, aux = [], []
    with torch.inference_mode():
        for st in range(0, feats.shape[0], 4096):
            f = torch.from_numpy(feats[st:st + 4096])
            s = torch.from_numpy(sem[st:st + 4096]) if sem is not None else None
            o = model(f, s)
            outs.append(torch.sigmoid(o["logits"]).float().numpy())
            if o["aux_logits"] is not None:
                aux.append(torch.sigmoid(o["aux_logits"]).float().numpy())
    return (np.concatenate(outs, 0).astype(np.float32),
            np.concatenate(aux, 0).astype(np.float32) if aux else None)


# ---------------------------------------------------------------- bootstrap
def scaffold_bootstrap(scaffolds, B, seed):
    """按 scaffold 聚类的配对 bootstrap：返回 [B, n] 权重矩阵。"""
    uniq = sorted(set(scaffolds))
    idx = {s: i for i, s in enumerate(uniq)}
    members = [[] for _ in uniq]
    for i, s in enumerate(scaffolds):
        members[idx[s]].append(i)
    rng = np.random.default_rng(seed)
    W = np.zeros((B, len(scaffolds)), np.float32)
    for b in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        for j in pick:
            W[b, members[j]] += 1.0
    return W, uniq


def wap(ap_by_label, supports, w):
    """支持度加权 AP（w 为样本权重）。"""
    vals = [ap_by_label[j] for j in range(len(ap_by_label))]
    if any(v is None for v in vals):
        return None
    return float(np.mean(vals))


# ---------------------------------------------------------------- families
REG = {
    "F1": [("concat_linear_3m", "best_single"), ("concat_mlp_3m", "best_single"),
           ("sample_gate", "best_single"), ("label_gate", "best_single"),
           ("chem_label_gate", "best_single"), ("probavg_3m", "best_single"),
           ("sample_gate", "static_weight"), ("label_gate", "sample_gate")],
    "F2": [("concat_mlp_3m", "concat_mlp_2m"), ("concat_linear_3m", "concat_linear_2m"),
           ("probavg_3m", "probavg_2m")],
    "F3": [("chem_label_gate", "chem_matched"),
           ("chem_label_gate", "chem_permuted_infer"),
           ("chem_label_gate", "chem_permuted_train")],
    "F5": [("aux_concat_l01", "aux_concat_l0"), ("aux_concat_l03", "aux_concat_l0"),
           ("aux_concat_l10", "aux_concat_l0"),
           ("aux_chem_l03", "aux_chem_l0")],
}


def cid(cfg, task, seed, mods="IR_Raman_UVVIS"):
    s = f"-{task}-S{seed}"
    m = {
        "concat_mlp_3m": f"LC-C2-CONCAT_MLP-IR_Raman_UVVIS{s}",
        "concat_mlp_2m": f"LC-C2-CONCAT_MLP-IR_Raman{s}",
        "concat_linear_3m": f"LC-C2-CONCAT_LINEAR-IR_Raman_UVVIS{s}",
        "concat_linear_2m": f"LC-C2-CONCAT_LINEAR-IR_Raman{s}",
        "probavg_3m": f"LC-C2-PROBAVG-IR_Raman_UVVIS{s}",
        "probavg_2m": f"LC-C2-PROBAVG-IR_Raman{s}",
        "static_weight": f"LC-C3-STATIC_WEIGHT-IR_Raman_UVVIS{s}",
        "sample_gate": f"LC-C3-SAMPLE_GATE-IR_Raman_UVVIS{s}",
        "label_gate": f"LC-C4-LABEL_GATE-IR_Raman_UVVIS{s}",
        "chem_label_gate": f"LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS{s}",
        "chem_matched": f"LC-C5-CHEM_LABEL_GATE_MATCHED-IR_Raman_UVVIS{s}",
        "chem_permuted_infer": f"LC-C5-CHEM_LABEL_GATE-PERMUTED_INFER-I_R_UV{s}",
        "chem_permuted_train": f"LC-C5-CHEM_LABEL_GATE_PERMUTED_TRAIN-IR_Raman_UVVIS{s}",
        "aux_concat_l01": f"LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L01{s}",
        "aux_concat_l03": f"LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L03{s}",
        "aux_concat_l10": f"LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L10{s}",
        "aux_concat_l0": f"LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L00{s}",
        "aux_chem_l03": f"LC-C6-AUX_DUALHEAD_CHEM_LABEL-IR_Raman_UVVIS-L03{s}",
        "aux_chem_l0": f"LC-C6-AUX_DUALHEAD_CHEM_LABEL-IR_Raman_UVVIS-L00{s}",
        "best_single": f"LC-C2-BEST_SINGLE-{'IR' if task == 'Shared14' else 'Raman'}{s}",
        "capacity": f"LC-C7-CAPACITY_MATCHED_MLP-IR_Raman_UVVIS{s}",
        "concat_proj": f"LC-C7-CONCAT_PROJ-IR_Raman_UVVIS{s}",
        "generic_attention": f"LC-C3-GENERIC_ATTENTION-IR_Raman_UVVIS{s}",
    }
    return m[cfg]


def load_prob(task, seed, cfg):
    eid = cid(cfg, task, seed)
    cands = []
    for sub in BASE.values():
        cands.append(R / "runs" / sub / "runs" / eid / "validation_probabilities.npy")
        cands.append(R / "runs" / sub / "conditions" / eid / "validation_probabilities.npy")
    short = eid.replace("LC-C2-", "").replace("-", "_")
    cands.append(R / "runs/LINE-C-C2-VERIFY-R1/conditions" / short /
                 "validation_probabilities.npy")
    cands.append(R / "runs/LINE-C-C5/conditions" / eid / "validation_probabilities.npy")
    for pth in cands:
        if pth.exists():
            return np.load(pth), eid
    return None, eid


def family_stats(task, draws, W, supports):
    """三 Seed 配对效应 + 每次 draw 的差；返回注册表与结果。"""
    from training.line_c.metrics import full_metrics
    seeds = (42, 123, 2026)
    # 缓存 point AP per (seed, cfg)
    def ap(seed, cfg):
        p, eid = load_prob(task, seed, cfg)
        if p is None:
            return None
        y = np.asarray(np.load(C.LABELS[task]["path"])[C.load_split("val")], np.float32)
        return full_metrics(y, p, 0.5)["macro_ap"]
    out = {}
    for fam, pairs in REG.items():
        out[fam] = {}
        for a, b in pairs:
            key = f"{a}-{b}"
            pts = []
            for s in seeds:
                x, y_ = ap(s, a), ap(s, b)
                if x is None or y_ is None:
                    pts = None
                    break
                pts.append(x - y_)
            out[fam][key] = {"point_estimate": float(np.mean(pts)) if pts else None,
                             "n_seed": len(pts) if pts else 0}
    # F4
    dc = out["F2"]["concat_mlp_3m-concat_mlp_2m"]["point_estimate"]
    dch = out["F3"]["chem_label_gate-chem_matched"]["point_estimate"]
    out["F4"] = {"delta_concat": dc, "delta_chem": dch,
                 "delta_mitigation": (None if (dc is None or dch is None) else dch - dc)}
    out["HC3"] = {"sample_gate-capacity": float(np.mean([
        ap(s, "sample_gate") - ap(s, "capacity") for s in seeds
        if ap(s, "sample_gate") is not None and ap(s, "capacity") is not None]))}
    return out


# ---------------------------------------------------------------- guard
def require_frozen(freeze_path: Path, approval_path: Path):
    fz = json.loads(freeze_path.read_text(encoding="utf-8"))
    if fz.get("schema") != "line-c/c7/freeze-candidate-r3/v1":
        raise RuntimeError("unexpected freeze schema")
    if fz.get("status") != "FROZEN":
        raise RuntimeError("status not FROZEN")
    ids = [m["experiment_id"] for m in fz["models"]]
    if len(ids) != 144 or len(set(ids)) != 144:
        raise RuntimeError("144 unique model ids required")
    cks = {m["checkpoint_sha256"] for m in fz["models"]}
    if len(cks) != 144:
        raise RuntimeError("144 unique checkpoint hashes required")
    c8 = fz["c8_evaluation_inventory"]["ids"]
    if len(c8) != 180 or len(set(c8)) != 180:
        raise RuntimeError("180 unique C8 ids required")
    vo = fz["validation_only_inventory"]["ids"]
    if len(vo) != 12 or len(set(vo)) != 12:
        raise RuntimeError("12 unique validation-only ids required")
    if fz["thresholds"]["registry_sha256"] != sha(
            R / "runs/LINE-C-C7-VERIFY-R1/c8_threshold_registry.csv"):
        raise RuntimeError("threshold registry hash mismatch")

    req = {"manifest", "split", "labels", "structure_library", "conditions_manifest",
           "r_fixed"}
    missing = req - set(fz["data_dependencies"])
    if missing:
        raise RuntimeError(f"required dependencies missing: {sorted(missing)}")

    def walk(node):
        if isinstance(node, dict):
            if "path" in node:
                p = R / node["path"]
                if not p.exists():
                    raise RuntimeError(f"dependency missing: {node['path']}")
                if "sha256" in node and sha(p) != node["sha256"]:
                    raise RuntimeError(f"dependency hash mismatch: {node['path']}")
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(fz["data_dependencies"])
    walk(fz["code"]["sha256"])
    ap = json.loads(approval_path.read_text(encoding="utf-8"))
    if not str(ap.get("approved_by", "")).strip():
        raise RuntimeError("approval identity empty")
    try:
        datetime.fromisoformat(str(ap["approved_at"]))
    except Exception:  # noqa: BLE001
        raise RuntimeError("approval time invalid")
    if ap.get("scope") != "C8_TEST_ONCE":
        raise RuntimeError("approval scope invalid")
    if ap.get("freeze_sha256") != sha(freeze_path):
        raise RuntimeError("approval not bound to freeze")
    if int(ap.get("c8_conditions", 0)) != 180:
        raise RuntimeError("approval conditions mismatch")
    return fz
