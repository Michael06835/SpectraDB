"""Line C · C0-B：生成实验矩阵 experiment_matrix.csv（不训练、不推理）。

矩阵按 (config, task, seed) 展开；每条实验包含任务书 §10 要求的全部字段。
参数为**解析计算**的融合头可训练参数量（不含冻结 Encoder），不涉及任何模型实例化。

用法：
    python runs/LINE-C-C0-PROTOCOL/tools/build_experiment_matrix.py \
        --out-dir runs/LINE-C-C0-PROTOCOL
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TASKS = [("Shared14", 14), ("UVSPEC15", 15)]
SEEDS = [42, 123, 2026]
D = 128  # per-modality projection dim for gated models


def params(config: str, L: int) -> int:
    """融合头可训练参数量（解析式，不含冻结 Encoder）。"""
    proj3 = 3 * (256 * D + D)
    head = D * L + L
    if config == "single_head":
        return 256 * L + L
    if config == "concat_linear_2m":
        return 512 * L + L
    if config == "concat_linear_3m":
        return 768 * L + L
    if config == "concat_mlp_2m":
        return 512 * 512 + 512 + 512 * L + L
    if config == "concat_mlp_3m":
        return 768 * 512 + 512 + 512 * L + L
    if config == "static_weight":
        return proj3 + 3 + head
    if config == "sample_gate":
        return proj3 + (768 * D + D) + (D * 3 + 3) + head
    if config == "label_wise_gate":
        return proj3 + (768 * 256 + 256) + (256 * 3 * L + 3 * L) + head
    if config == "joint_lowrank":
        # 共享样本门控 + 每标签低秩嵌入（r=8），参数量小于 label_wise_gate
        return proj3 + (768 * 256 + 256) + (256 * 3 + 3) + L * 8 + 8 * 3 + head
    if config == "generic_attention":
        qkv = 3 * (768 * D + D)
        out = D * D + D
        return proj3 + qkv + out + head
    if config == "chem_gate":
        return proj3 + ((768 + 15) * D + D) + (D * 3 + 3) + head
    if config == "chem_gate_matched":
        return proj3 + ((768 + 15) * D + D) + (D * 3 + 3) + head
    if config == "concat_proj_3m":
        return proj3 + 3 * D * L + L
    if config == "capacity_matched_mlp":
        target = params("sample_gate", L)
        hidden = round((target - (768 * L + L)) / 768)
        return 768 * hidden + hidden + hidden * L + L
    if config == "aux_multitask" or config.startswith("aux_multitask_l"):
        return params("concat_mlp_3m", L) + (512 * 15 + 15)
    if config in ("none", "none_prob_average"):
        return 0
    raise ValueError(config)


def hidden_of(config: str, L: int) -> int:
    if config == "capacity_matched_mlp":
        target = params("sample_gate", L)
        return round((target - (768 * L + L)) / 768)
    return 0


# (phase, config, modalities, role, comparator, extra_encoder)
CONFIGS = [
    # C2 — 单模态重新训练头（区分"重训头"与"真融合"）
    ("C2", "single_head", "IR", "control", "frozen_best_single_probability", 0),
    ("C2", "single_head", "Raman", "control", "frozen_best_single_probability", 0),
    ("C2", "single_head", "UVVIS", "control", "frozen_best_single_probability", 0),
    # C2 — concat 基线
    ("C2", "concat_linear_2m", "IR+Raman", "primary", "best_single", 0),
    ("C2", "concat_linear_3m", "IR+Raman+UVVIS", "primary", "best_single", 0),
    ("C2", "concat_mlp_2m", "IR+Raman", "primary", "best_single", 0),
    ("C2", "concat_mlp_3m", "IR+Raman+UVVIS", "primary", "best_single", 0),
    # C3 — 通用动态融合
    ("C3", "static_weight", "IR+Raman+UVVIS", "primary", "concat_mlp_3m", 0),
    ("C3", "sample_gate", "IR+Raman+UVVIS", "primary", "static_weight", 0),
    ("C3", "generic_attention", "IR+Raman+UVVIS", "primary", "sample_gate", 0),
    # C4 — 权重粒度
    ("C4", "label_wise_gate", "IR+Raman+UVVIS", "primary", "sample_gate", 0),
    ("C4", "joint_lowrank", "IR+Raman+UVVIS", "secondary", "label_wise_gate", 0),
    # C5 — 化学语义路由（Shared14 需额外 UVSPEC15-UV encoder；UVSPEC15 无需额外 encoder）
    ("C5", "chem_gate", "IR+Raman+UVVIS", "primary", "sample_gate", 1),
    ("C5", "chem_gate_matched", "IR+Raman+UVVIS", "control", "chem_gate", 1),
    # C6 — 辅助监督（λ ∈ {0.1, 0.3, 1.0}；λ=0 对照 = C2 的 concat_mlp_3m）
    ("C6", "aux_multitask_l01", "IR+Raman+UVVIS", "primary", "concat_mlp_3m", 0),
    ("C6", "aux_multitask_l03", "IR+Raman+UVVIS", "primary", "concat_mlp_3m", 0),
    ("C6", "aux_multitask_l10", "IR+Raman+UVVIS", "primary", "concat_mlp_3m", 0),
    # C7 — 公平消融（投影贡献 / 容量匹配）
    ("C7", "concat_proj_3m", "IR+Raman+UVVIS", "control", "concat_mlp_3m", 0),
    ("C7", "capacity_matched_mlp", "IR+Raman+UVVIS", "control", "sample_gate", 0),
]

# 仅评估、不训练（使用冻结概率）
EVAL_ONLY = [
    ("C2", "best_single", "IR|Raman", "primary", "frozen_probabilities"),
    ("C2", "none_prob_average", "IR+Raman", "primary", "best_single"),
    ("C2", "none_prob_average", "IR+Raman+UVVIS", "primary", "best_single"),
    ("C2", "none_prob_average", "IR+UVVIS", "secondary", "best_single"),
    ("C2", "none_prob_average", "Raman+UVVIS", "secondary", "best_single"),
]

ENCODER_FAMILY = {"Shared14": "shared14", "UVSPEC15": "uvspec15"}
BEST_SINGLE = {"Shared14": "IR", "UVSPEC15": "Raman"}
AUX = {"C5": "aux_uvspec15_uv_probs", "C6": "aux_uvspec15_task", "default": "none"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO / out_dir
    if not out_dir.exists():
        raise SystemExit(f"out-dir missing: {out_dir}")
    dst = out_dir / "experiment_matrix.csv"
    if dst.exists():
        raise SystemExit(f"refusing to overwrite: {dst}")

    rows = []
    # 训练型
    for phase, config, mods, role, comp, extra_enc in CONFIGS:
        for task, L in TASKS:
            for seed in SEEDS:
                enc = ENCODER_FAMILY[task]
                extra = 0
                if phase == "C5" and task == "Shared14":
                    extra = 1  # 额外 UVSPEC15-UVVIS encoder（冻结）
                elif phase == "C5" and task == "UVSPEC15":
                    extra = 0  # 语义概率由主干 UV encoder 计算，不新增 encoder
                aux = AUX["C5"] if phase == "C5" else (
                    "aux_uvspec15_uv_probs" if phase == "C6" else "none")
                aux_lambda = {"aux_multitask_l01": 0.1, "aux_multitask_l03": 0.3,
                              "aux_multitask_l10": 1.0}.get(config, 0.0)
                cross_task = "yes" if (phase == "C5" and task == "Shared14") else "no"
                sup = (f"{task.lower()}+uvspec15_aux" if phase == "C6"
                       else task.lower())
                seed_tag = f"S{seed}"
                slug = mods.replace("+", "_").replace("|", "_OR_")
                eid = f"LC-{phase}-{config.upper()}-{slug}-{task}-{seed_tag}"
                rows.append({
                    "experiment_id": eid,
                    "phase": phase,
                    "task": task,
                    "modalities": mods,
                    "encoder_source": enc,
                    "extra_encoders": extra,
                    "aux_semantic_source": aux,
                    "aux_lambda": aux_lambda,
                    "cross_task_aux": cross_task,
                    "seed": seed,
                    "normalization": ("encoder_input:per_spectrum_max_abs;"
                                      "embedding:per_modality_train_zscore"),
                    "fusion_architecture": config,
                    "trainable_params": params(config, L),
                    "mlp_hidden": hidden_of(config, L),
                    "supervision_target": sup,
                    "comparator": comp,
                    "role": role,
                    "trained": "yes",
                    "selection_rule": "validation_macro_ap;epoch_early_stop_patience8",
                    "evaluation_rule": "C8_test_once+scaffold_bootstrap",
                    "hypotheses": ("HC1;HC2" if phase in ("C2",) else
                                   "HC3" if phase in ("C3", "C4") else
                                   "HC4;HC6" if phase == "C5" else
                                   "HC1;HC4" if phase == "C6" else "HC3;HC5;HC6"),
                })
    # 仅评估
    for phase, config, mods, role, comp in EVAL_ONLY:
        for task, L in TASKS:
            for seed in SEEDS:
                if config == "best_single":
                    mods = BEST_SINGLE[task]  # Shared14=IR, UVSPEC15=Raman
                tag = config.upper().replace("NONE_PROB_AVERAGE", "PROBAVG")
                slug = mods.replace("+", "_").replace("|", "_OR_")
                eid = f"LC-{phase}-{tag}-{slug}-{task}-S{seed}"
                rows.append({
                    "experiment_id": eid,
                    "phase": phase,
                    "task": task,
                    "modalities": mods,
                    "encoder_source": ENCODER_FAMILY[task],
                    "extra_encoders": 0,
                    "aux_semantic_source": "none",
                    "aux_lambda": 0.0,
                    "cross_task_aux": "no",
                    "seed": seed,
                    "normalization": "none(probabilities)",
                    "fusion_architecture": config,
                    "trainable_params": 0,
                    "mlp_hidden": 0,
                    "supervision_target": "none",
                    "comparator": comp,
                    "role": role,
                    "trained": "no",
                    "selection_rule": ("best_single_frozen_by_validation_macro_ap"
                                       if config == "best_single" else "not_applicable"),
                    "evaluation_rule": "C8_test_once+scaffold_bootstrap",
                    "hypotheses": "HC1;HC2" if phase == "C2" else "HC3",
                })
    # 化学语义负对照（对已训练 chem_gate 做推断时置换，不新增训练）
    for task, L in TASKS:
        for seed in SEEDS:
            rows.append({
                "experiment_id": f"LC-C5-CHEMGATE_PERMUTED-{task}-S{seed}",
                "phase": "C5",
                "task": task,
                "modalities": "IR+Raman+UVVIS",
                "encoder_source": ENCODER_FAMILY[task],
                "extra_encoders": 1 if task == "Shared14" else 0,
                "aux_semantic_source": "aux_uvspec15_uv_probs_permuted_within_split",
                "aux_lambda": 0.0,
                "cross_task_aux": "yes" if task == "Shared14" else "no",
                "seed": seed,
                "normalization": ("encoder_input:per_spectrum_max_abs;"
                                  "embedding:per_modality_train_zscore"),
                "fusion_architecture": "chem_gate",
                "trainable_params": params("chem_gate", L),
                "mlp_hidden": 0,
                "supervision_target": task.lower(),
                "comparator": "chem_gate",
                "role": "negative_control",
                "trained": "no(inference-time permutation of trained gate)",
                "selection_rule": "reuse_trained_chem_gate_weights",
                "evaluation_rule": "C8_test_once+scaffold_bootstrap",
                "hypotheses": "HC4",
            })

    fields = ["experiment_id", "phase", "task", "modalities", "encoder_source",
              "extra_encoders", "aux_semantic_source", "aux_lambda", "cross_task_aux",
              "seed", "normalization",
              "fusion_architecture", "trainable_params", "mlp_hidden",
              "supervision_target", "comparator", "role", "trained",
              "selection_rule", "evaluation_rule", "hypotheses"]
    ids = [r["experiment_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate experiment_id generated")
    for r in rows:
        for f in fields:
            if r[f] in ("", None):
                raise SystemExit(f"empty field {f} in {r['experiment_id']}")

    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    by_phase, by_role, by_task = {}, {}, {}
    for r in rows:
        by_phase[r["phase"]] = by_phase.get(r["phase"], 0) + 1
        by_role[r["role"]] = by_role.get(r["role"], 0) + 1
        by_task[r["task"]] = by_task.get(r["task"], 0) + 1
    trained = sum(1 for r in rows if r["trained"].startswith("yes"))
    summary = {
        "n_experiments": len(rows),
        "n_trained_runs": trained,
        "n_eval_only": len(rows) - trained,
        "by_phase": dict(sorted(by_phase.items())),
        "by_role": dict(sorted(by_role.items())),
        "by_task": dict(sorted(by_task.items())),
        "n_unique_configs": len({r["fusion_architecture"] for r in rows}),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    (out_dir / "_matrix_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
