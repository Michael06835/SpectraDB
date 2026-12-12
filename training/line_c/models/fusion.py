"""Line C · 融合模型实现（严格对应 architecture_specification.md）。

所有架构参数与正式矩阵 trainable_params 逐一对齐；构建后由 C2-pre 在 CPU 上
实际实例化验收（参数量 / Tensor 形状 / Softmax 维度 / 梯度边界）。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

D = 128
E = 256
SEM = 15
MOD_KEYS = {"IR": "ir", "Raman": "raman", "UVVIS": "uvvis"}
PER_LABEL = {"label_gate", "chem_label_gate", "chem_label_gate_matched",
             "chem_label_gate_permuted_train", "label_gate_2m",
             "aux_dualhead_chem_label"}
CHEM = {"chem_sample_gate", "chem_label_gate", "chem_label_gate_matched",
        "chem_label_gate_permuted_train", "aux_dualhead_chem_label"}
GATED = {"static_weight", "sample_gate", "label_gate", "chem_sample_gate",
         "chem_label_gate", "chem_label_gate_matched",
         "chem_label_gate_permuted_train", "label_gate_2m"}


class FusionModel(nn.Module):
    def __init__(self, config: str, modalities: list[str], n_labels: int,
                 aux_labels: int | None = None, hidden: int | None = None,
                 semantic: bool = False):
        super().__init__()
        if config in ("single_head",) and len(modalities) != 1:
            raise ValueError("single_head requires exactly one modality")
        self.config = config
        self.modalities = list(modalities)
        self.M = len(modalities)
        self.n_labels = n_labels
        self.aux_labels = aux_labels
        self.semantic = semantic
        self.hidden = hidden
        self.needs_sem = config in CHEM and config != "aux_dualhead_concat"

        if config in GATED or config in ("concat_proj", "aux_dualhead_chem_label",
                                         "generic_attention"):
            self.proj = nn.ModuleDict({m: nn.Linear(E, D) for m in modalities})

        # ---- heads ----
        if config == "single_head":
            self.head = nn.Linear(E, n_labels)
        elif config == "concat_linear":
            self.head = nn.Linear(self.M * E, n_labels)
        elif config in ("concat_mlp", "aux_dualhead_concat"):
            self.trunk = nn.Sequential(nn.Linear(self.M * E, 512), nn.ReLU(inplace=True))
            self.head = nn.Linear(512, n_labels)
        elif config == "capacity_matched_mlp":
            h = hidden or 192
            self.trunk = nn.Sequential(nn.Linear(self.M * E, h), nn.ReLU(inplace=True))
            self.head = nn.Linear(h, n_labels)
        elif config == "concat_proj":
            self.head = nn.Linear(self.M * D, n_labels)
        elif config in PER_LABEL:
            self.head_w = nn.Parameter(torch.empty(n_labels, D))
            self.head_b = nn.Parameter(torch.zeros(n_labels))
            nn.init.xavier_uniform_(self.head_w)
        else:  # 其它 gated 架构使用 128→L 线性头
            self.head = nn.Linear(D, n_labels)

        # ---- gates ----
        if config == "static_weight":
            self.gate_w = nn.Parameter(torch.zeros(self.M))
        elif config == "sample_gate":
            self.gate = nn.Sequential(nn.Linear(self.M * D, D), nn.ReLU(inplace=True),
                                      nn.Linear(D, self.M))
        elif config in ("label_gate", "label_gate_2m"):
            self.gate = nn.Sequential(nn.Linear(self.M * D, 256), nn.ReLU(inplace=True),
                                      nn.Linear(256, self.M * n_labels))
        elif config == "chem_sample_gate":
            self.gate = nn.Sequential(nn.Linear(self.M * D + SEM, D), nn.ReLU(inplace=True),
                                      nn.Linear(D, self.M))
        elif config in ("chem_label_gate", "chem_label_gate_matched",
                        "chem_label_gate_permuted_train", "aux_dualhead_chem_label"):
            self.gate = nn.Sequential(nn.Linear(self.M * D + SEM, 256),
                                      nn.ReLU(inplace=True),
                                      nn.Linear(256, self.M * n_labels))
        elif config == "generic_attention":
            self.qkv = nn.Linear(D, 3 * D)
            self.out = nn.Linear(D, D)
        # 门控最后一层零初始化 → 初始权重均匀
        if config in ("sample_gate", "label_gate", "label_gate_2m",
                      "chem_sample_gate", "chem_label_gate", "chem_label_gate_matched",
                      "chem_label_gate_permuted_train", "aux_dualhead_chem_label"):
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

        # ---- auxiliary head ----
        if config == "aux_dualhead_concat":
            self.aux_head = nn.Linear(512, aux_labels)
        elif config == "aux_dualhead_chem_label":
            self.aux_head = nn.Linear(self.M * D, aux_labels)

    # ------------------------------------------------------------------ utils
    def _masked_index(self, mask: str | None) -> int | None:
        if mask is None:
            return None
        key = MOD_KEYS[mask]
        if key not in self.modalities:
            raise ValueError(f"mask modality {mask} not in {self.modalities}")
        return self.modalities.index(key)

    def _mask_weights(self, w: torch.Tensor, mask: str | None) -> torch.Tensor:
        """w: [..., M]；被遮蔽列严格置 0，剩余权重归一化；分母为 0 时仅未遮蔽模态等权。"""
        if mask is None:
            return w
        idx = self._masked_index(mask)
        w = w.clone()
        w[..., idx] = 0.0
        tiny = torch.finfo(w.dtype).tiny
        uni = torch.zeros_like(w)
        if self.M > 1:
            uni[..., [i for i in range(self.M) if i != idx]] = 1.0 / (self.M - 1)
        denom = w.sum(dim=-1, keepdim=True)
        # 只在分母严格 > 0 时做除法；用 dtype 最小正规数兜底，避免 1e-12 下限扭曲
        # 极小但合法权重之间的比例（1e-30:1e-30 必须归一化为 0.5:0.5）。
        out = torch.where(denom > 0, w / denom.clamp_min(tiny), uni)
        out[..., idx] = 0.0
        s = out.sum(dim=-1, keepdim=True)
        out = torch.where(s > 0, out / s.clamp_min(tiny), uni)
        # 再次确保被遮蔽列严格为 0
        out[..., idx] = 0.0
        return out

    def forward(self, feats: dict[str, torch.Tensor], sem: torch.Tensor | None = None,
                mask: str | None = None) -> dict:
        if self.needs_sem and sem is None:
            raise ValueError(f"{self.config} requires a semantic condition")
        if self.semantic and self.config == "aux_dualhead_concat":
            raise ValueError("aux_dualhead_concat must not receive a semantic condition")

        idx = self._masked_index(mask)
        # MASK-UVVIS 同步移除语义条件（标准化后的 15 维）
        if idx is not None and mask == "UVVIS" and self.semantic and sem is not None:
            sem = torch.zeros_like(sem)

        cfg = self.config
        z_raw = {m: feats[m] for m in self.modalities}
        if idx is not None:
            z_raw[self.modalities[idx]] = torch.zeros_like(z_raw[self.modalities[idx]])

        if cfg in ("single_head",):
            return {"logits": self.head(z_raw[self.modalities[0]]), "gate": None,
                    "aux_logits": None, "fused": None}
        if cfg in ("concat_linear", "concat_mlp", "aux_dualhead_concat",
                   "capacity_matched_mlp"):
            x = torch.cat([z_raw[m] for m in self.modalities], dim=1)
            if cfg in ("concat_mlp", "aux_dualhead_concat"):
                hidden = self.trunk(x)
                out = {"logits": self.head(hidden), "gate": None, "fused": hidden}
                out["aux_logits"] = self.aux_head(hidden) if cfg == "aux_dualhead_concat" else None
                return out
            if cfg == "capacity_matched_mlp":
                hidden = self.trunk(x)
                return {"logits": self.head(hidden), "gate": None,
                        "aux_logits": None, "fused": hidden}
            return {"logits": self.head(x), "gate": None, "aux_logits": None, "fused": x}

        # 投影：被遮蔽模态的投影输出在构造 c 之前置零（避免 bias 泄漏）
        zp = {}
        for m in self.modalities:
            v = torch.relu(self.proj[m](z_raw[m]))
            if idx is not None and m == self.modalities[idx]:
                v = torch.zeros_like(v)
            zp[m] = v
        c = torch.cat([zp[m] for m in self.modalities], dim=1)   # [B, M*D]

        if cfg == "concat_proj":
            return {"logits": self.head(c), "gate": None, "aux_logits": None,
                    "fused": c}

        if cfg == "static_weight":
            g = torch.softmax(self.gate_w, dim=0)
            g = self._mask_weights(g, mask)
            h = sum(g[i] * zp[m] for i, m in enumerate(self.modalities))
            return {"logits": self.head(h), "gate": g.expand(zp[self.modalities[0]].shape[0], -1),
                    "aux_logits": None, "fused": h}

        if cfg in ("sample_gate", "chem_sample_gate"):
            u = c if cfg == "sample_gate" else torch.cat([c, sem], dim=1)
            g = torch.softmax(self.gate(u), dim=1)               # [B, M]
            g = self._mask_weights(g, mask)
            h = sum(g[:, i].unsqueeze(-1) * zp[m] for i, m in enumerate(self.modalities))
            return {"logits": self.head(h), "gate": g, "aux_logits": None, "fused": h}

        if cfg == "generic_attention":
            tokens = torch.stack([zp[m] for m in self.modalities], dim=1)  # [B,M,D]
            qkv = self.qkv(tokens).view(tokens.shape[0], self.M, 3, D)
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            scores = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(D)
            attn = torch.softmax(scores, dim=-1)                # [B,M,M] over keys
            if idx is not None:
                # 被遮蔽 key 的注意力质量置零并按行重新归一化
                a = attn.clone()
                a[:, :, idx] = 0.0
                tiny = torch.finfo(a.dtype).tiny
                s = a.sum(dim=-1, keepdim=True)
                uni = torch.zeros_like(a)
                uni[:, :, [i for i in range(self.M) if i != idx]] = 1.0 / (self.M - 1)
                attn = torch.where(s > 0, a / s.clamp_min(tiny), uni)
            u = torch.matmul(attn, v)                           # [B,M,D]
            pooled = u.mean(dim=1)                              # [B,D]
            o = self.out(pooled)
            return {"logits": self.head(o), "gate": attn, "aux_logits": None,
                    "fused": o}
        # label-wise（含 chem 与 2 模态）
        u = c if cfg in ("label_gate", "label_gate_2m") else torch.cat([c, sem], dim=1)
        raw = self.gate(u).view(-1, self.n_labels, self.M)
        g = torch.softmax(raw, dim=2)                           # [B,L,M] over modality
        g = self._mask_weights(g, mask)
        H = torch.stack([zp[m] for m in self.modalities], dim=2)  # [B,D,M]
        h = torch.einsum("blm,bdm->bld", g, H)                   # [B,L,D]
        logits = torch.einsum("bld,ld->bl", h, self.head_w) + self.head_b
        aux = self.aux_head(c) if cfg == "aux_dualhead_chem_label" else None
        return {"logits": logits, "gate": g, "aux_logits": aux, "fused": h}
