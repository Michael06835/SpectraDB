"""Line C · 融合模型工厂（矩阵行 → 模型实例）。"""
from __future__ import annotations

import torch

from training.line_c.models.fusion import (CHEM, MOD_KEYS, FusionModel)

LABELS = {"Shared14": 14, "UVSPEC15": 15}
AUX_LABELS = {"Shared14": 15, "UVSPEC15": 14}


def parse_modalities(spec: str) -> list[str]:
    return [MOD_KEYS[x] for x in spec.replace("|", "+").split("+")]


def sample_gate_params(M: int, L: int) -> int:
    proj = M * (256 * 128 + 128)
    return (proj + (M * 128) * 128 + 128 + 128 * M + M + 128 * L + L)


def capacity_hidden(M: int, L: int) -> int:
    target = sample_gate_params(M, L)
    return round((target - L) / (M * 256 + 1 + L))


def build_from_row(row: dict) -> FusionModel:
    cfg = row["fusion_architecture"]
    mods = parse_modalities(row["modalities"])
    L = LABELS[row["task"]]
    aux = AUX_LABELS[row["task"]] if cfg.startswith("aux_dualhead") else None
    hidden = capacity_hidden(len(mods), L) if cfg == "capacity_matched_mlp" else None
    semantic = cfg in CHEM and cfg != "aux_dualhead_concat"
    return FusionModel(cfg, mods, L, aux_labels=aux, hidden=hidden,
                       semantic=semantic)


def count_trainable(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def count_all(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))
