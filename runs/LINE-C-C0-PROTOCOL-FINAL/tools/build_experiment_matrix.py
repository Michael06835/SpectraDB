"""Line C · C0-B-R2：生成修订版实验矩阵（draft.2）。

相对 Draft.1 的变更：
  * C5 主模型改为 `chem_label_gate`（B×L×3 门控 + 每标签独立线性头）；
  * 旧 chem_gate 更名 `chem_sample_gate`，降为权重粒度对照；
  * C5 增加 5 类公平对照（generic label gate / chem label gate / matched /
    train-permuted / infer-permuted）；
  * C6 辅助任务与主任务严格相反（Shared14↔UVSPEC15），λ=0 使用同架构双头；
  * HC6 增加 IR+Raman 双模态 label gate 对照；
  * 参数量公式全部重算（C5 输入 399 维；attention 为 3×128 token；aux 头分 14/15）。

仅解析计算参数量，不实例化模型、不训练、不推理。

用法：
    python runs/LINE-C-C0-PROTOCOL-R2/tools/build_experiment_matrix.py \
        --out-dir runs/LINE-C-C0-PROTOCOL-R2
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TASKS = [("Shared14", 14, "UVSPEC15", 15), ("UVSPEC15", 15, "Shared14", 14)]
SEEDS = [42, 123, 2026]
D = 128
E = 256
SEM_DIM = 15
RAND_SHUFFLE_SEED = 20261207
MATCHED_PROJ_SEED = 20261207

# 冻结模型参数量（不含 BN buffer；见 R1 MODEL-04）
FROZEN_PARAMS = {"Shared14": 1_016_110, "UVSPEC15": 1_016_367}
FROZEN_BUFFERS = 2_124


def proj_params(M: int) -> int:
    return M * (E * D + D)


def head_params(L: int) -> int:
    return D * L + L


def params(config: str, M: int, L: int, L_aux: int | None = None) -> int:
    """融合头可训练参数量（解析式）。M=模态数，L=主任务标签数。"""
    p = proj_params(M)
    hd = head_params(L)
    if config == "single_head":
        return E * L + L
    if config == "concat_linear":
        return (M * E) * L + L
    if config == "concat_mlp":
        return (M * E) * 512 + 512 + 512 * L + L
    if config == "static_weight":
        return p + M + hd
    if config == "sample_gate":
        inp = M * D
        return p + (inp * D + D) + (D * M + M) + hd
    if config in ("label_gate", "label_gate_2m"):
        inp = M * D
        return p + (inp * 256 + 256) + (256 * M * L + M * L) + hd
    if config == "generic_attention":
        # 3 个 128 维 token，单头自注意力：qkv 128->384，out 128->128
        qkv = D * (3 * D) + 3 * D
        out = D * D + D
        return p + qkv + out + hd
    if config in ("chem_sample_gate", "chem_sample_gate_matched"):
        inp = M * D + SEM_DIM
        return p + (inp * D + D) + (D * M + M) + hd
    if config in ("chem_label_gate", "chem_label_gate_matched",
                  "chem_label_gate_permuted_train"):
        inp = M * D + SEM_DIM
        return p + (inp * 256 + 256) + (256 * M * L + M * L) + hd
    if config == "concat_proj":
        return p + M * D * L + L
    if config == "capacity_matched_mlp":
        target = params("sample_gate", M, L)
        hidden = round((target - L) / (M * E + 1 + L))
        return (M * E) * hidden + hidden + hidden * L + L
    if config.startswith("aux_dualhead"):
        if config == "aux_dualhead_concat":
            base, aux_in = "concat_mlp", 512
        elif config == "aux_dualhead_chem_label":
            base, aux_in = "chem_label_gate", M * D
        else:
            raise ValueError(config)
        aux_head = aux_in * (L_aux or 0) + (L_aux or 0)
        return params(base, M, L) + aux_head
    raise ValueError(config)


def hidden_of(config: str, M: int, L: int) -> int:
    if config == "capacity_matched_mlp":
        target = params("sample_gate", M, L)
        return round((target - L) / (M * E + 1 + L))
    return 0


def gate_shape(config: str) -> tuple[str, str]:
    return {
        "static_weight": ("3", "modality(dim=0 of a 3-vector)"),
        "sample_gate": ("B x 3", "dim=1 (modality)"),
        "label_gate": ("B x L x 3", "dim=2 (modality)"),
        "label_gate_2m": ("B x L x 2", "dim=2 (modality)"),
        "generic_attention": ("B x M x M", "dim=-1 (key dimension)"),
        "chem_sample_gate": ("B x 3", "dim=1 (modality)"),
        "chem_sample_gate_matched": ("B x 3", "dim=1 (modality)"),
        "chem_label_gate": ("B x L x 3", "dim=2 (modality)"),
        "chem_label_gate_matched": ("B x L x 3", "dim=2 (modality)"),
        "chem_label_gate_permuted_train": ("B x L x 3", "dim=2 (modality)"),
        "concat_proj": ("none", "n/a"),
        "capacity_matched_mlp": ("none", "n/a"),
    }.get(config, ("B x L x 3", "dim=2 (modality)")
            if config == "aux_dualhead_chem_label" else ("none", "n/a"))


# phase, config, modalities, role, comparator, main_model
CONFIGS = [
    ("C2", "single_head", "IR", "control", "frozen_best_single", False),
    ("C2", "single_head", "Raman", "control", "frozen_best_single", False),
    ("C2", "single_head", "UVVIS", "control", "frozen_best_single", False),
    ("C2", "concat_linear", "IR+Raman", "primary", "best_single", False),
    ("C2", "concat_linear", "IR+Raman+UVVIS", "primary", "best_single", False),
    ("C2", "concat_mlp", "IR+Raman", "primary", "best_single", False),
    ("C2", "concat_mlp", "IR+Raman+UVVIS", "primary", "best_single", False),
    ("C3", "static_weight", "IR+Raman+UVVIS", "primary", "concat_mlp", False),
    ("C3", "sample_gate", "IR+Raman+UVVIS", "primary", "static_weight", False),
    ("C3", "generic_attention", "IR+Raman+UVVIS", "primary", "sample_gate", False),
    ("C4", "label_gate", "IR+Raman+UVVIS", "primary", "sample_gate", False),
    ("C5", "chem_sample_gate", "IR+Raman+UVVIS", "control", "sample_gate", False),
    ("C5", "chem_label_gate", "IR+Raman+UVVIS", "primary", "label_gate", True),
    ("C5", "chem_label_gate_matched", "IR+Raman+UVVIS", "control", "chem_label_gate", False),
    ("C5", "chem_label_gate_permuted_train", "IR+Raman+UVVIS", "control",
     "chem_label_gate", False),
    ("C5", "label_gate_2m", "IR+Raman", "control", "chem_label_gate", False),
    ("C6", "aux_dualhead_concat", "IR+Raman+UVVIS", "primary", "concat_mlp", False),
    ("C6", "aux_dualhead_chem_label", "IR+Raman+UVVIS", "primary", "chem_label_gate", True),
    ("C7", "concat_proj", "IR+Raman+UVVIS", "control", "concat_mlp", False),
    ("C7", "capacity_matched_mlp", "IR+Raman+UVVIS", "control", "sample_gate", False),
]

AUX_LAMBDAS = {"aux_dualhead_concat": [0.0, 0.1, 0.3, 1.0],
               "aux_dualhead_chem_label": [0.0, 0.3]}

EVAL_ONLY = [
    ("C2", "best_single", None, "primary", "frozen_probabilities"),
    ("C2", "none_prob_average", "IR+Raman", "primary", "best_single"),
    ("C2", "none_prob_average", "IR+Raman+UVVIS", "primary", "best_single"),
    ("C2", "none_prob_average", "IR+UVVIS", "secondary", "best_single"),
    ("C2", "none_prob_average", "Raman+UVVIS", "secondary", "best_single"),
]

BEST_SINGLE = {"Shared14": "IR", "UVSPEC15": "Raman"}
MODALITY_COUNT = {"IR": 1, "Raman": 1, "UVVIS": 1, "IR+Raman": 2,
                  "IR+UVVIS": 2, "Raman+UVVIS": 2, "IR+Raman+UVVIS": 3}


def config_slug(config: str) -> str:
    return config.upper()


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

    def add_row(**kw):
        kw.setdefault("is_main_model", "no")
        rows.append(kw)

    # ---------------- 训练型 ----------------
    for phase, config, mods, role, comp, is_main in CONFIGS:
        M = MODALITY_COUNT[mods]
        for task, L, aux_task, L_aux in TASKS:
            for seed in SEEDS:
                lambdas = AUX_LAMBDAS.get(config, [None])
                for lam in lambdas:
                    aux_enc, aux_src, aux_tr, shuf_stage, shuf_seed = "none", "none", "none", "none", 0
                    if phase == "C5" and config != "label_gate_2m":
                        if task == "Shared14":
                            aux_enc = "uvspec15_uvvis"
                        else:
                            aux_enc = "backbone_uvvis(uvspec15)"
                        if config in ("chem_sample_gate", "chem_label_gate",
                                      "chem_label_gate_permuted_train"):
                            aux_src = "uvspec15_head_probs"
                            aux_tr = "sigmoid_of_frozen_15label_head"
                            if config.endswith("permuted_train"):
                                shuf_stage, shuf_seed = "train_and_eval_fixed_map", RAND_SHUFFLE_SEED
                        elif config.endswith("_matched"):
                            aux_src = "random_projection_of_aux_embedding"
                            aux_tr = (f"fixed_random_projection_15x256_seed{MATCHED_PROJ_SEED}"
                                      "_then_train_zscore")
                        elif config == "chem_sample_gate":
                            aux_src = "uvspec15_head_probs"
                            aux_tr = "sigmoid_of_frozen_15label_head"
                        else:
                            aux_src = "none"
                    elif phase == "C6" and config == "aux_dualhead_chem_label":
                        # 正式冻结版修正：化学 trunk 的辅助监督模型必须完整继承
                        # 同 Task/Seed 的 chem_label_gate 化学语义输入；
                        # 辅助监督目标由独立的 aux_task 字段登记，二者不得合并。
                        aux_enc = ("uvspec15_uvvis" if task == "Shared14"
                                   else "backbone_uvvis(uvspec15)")
                        aux_src = "uvspec15_head_probs"
                        aux_tr = "sigmoid_of_frozen_15label_head"
                    else:
                        aux_src = "none"
                        aux_tr = "none"
                    if phase == "C6" and config == "aux_dualhead_concat":
                        aux_src = "none"
                        aux_tr = "none"
                        aux_enc = "none"
                    extra = 0
                    chem_trunk = (config in ("chem_sample_gate", "chem_label_gate",
                                             "chem_label_gate_matched",
                                             "chem_label_gate_permuted_train",
                                             "aux_dualhead_chem_label"))
                    if chem_trunk and task == "Shared14":
                        extra = FROZEN_PARAMS["UVSPEC15"]
                    eid_bits = [f"LC-{phase}", config_slug(config), mods.replace("+", "_")]
                    if lam is not None:
                        eid_bits.append(f"L{str(lam).replace('.', '')}")
                    eid_bits += [task, f"S{seed}"]
                    gshape, sdim = gate_shape(config)
                    add_row(
                        experiment_id="-".join(eid_bits),
                        phase=phase,
                        task=task,
                        modalities=mods,
                        encoder_source=task.lower(),
                        aux_encoder_source=aux_enc,
                        aux_semantic_source=aux_src,
                        aux_feature_transform=aux_tr,
                        shuffle_stage=shuf_stage,
                        shuffle_seed=shuf_seed,
                        extra_frozen_params=extra,
                        frozen_backbone_params=M * FROZEN_PARAMS[task],
                        trainable_params=params(config, M, L,
                                                L_aux if lam is not None else None),
                        fusion_architecture=config,
                        gate_output_shape=gshape,
                        softmax_dim=sdim,
                        seed=seed,
                        normalization=("encoder_input:per_spectrum_max_abs;"
                                       "embedding:per_modality_train_zscore;"
                                       "aux_condition:train_zscore"),
                        supervision_target=task.lower(),
                        aux_task=(aux_task.lower() if phase == "C6" else "none"),
                        aux_lambda=(lam if lam is not None else 0.0),
                        comparator=comp,
                        role=role,
                        trained="yes",
                        is_main_model=("yes" if is_main else "no"),
                        selection_rule="validation_macro_ap;epoch_early_stop_patience8",
                        evaluation_rule="C7_validation_freeze;C8_test_once",
                        hypotheses=_hypotheses(phase, config),
                    )

    # ---------------- 仅评估 ----------------
    for phase, config, mods, role, comp in EVAL_ONLY:
        for task, L, _aux_task, _L_aux in TASKS:
            for seed in SEEDS:
                m = BEST_SINGLE[task] if config == "best_single" else mods
                tag = "BEST_SINGLE" if config == "best_single" else "PROBAVG"
                n_frozen = 1 if config == "best_single" else MODALITY_COUNT[mods]
                add_row(
                    experiment_id=f"LC-{phase}-{tag}-{m.replace('+', '_')}-{task}-S{seed}",
                    phase=phase, task=task, modalities=m,
                    encoder_source=task.lower(),
                    aux_encoder_source="none", aux_semantic_source="none",
                    aux_feature_transform="none", shuffle_stage="none", shuffle_seed=0,
                    extra_frozen_params=0,
                    frozen_backbone_params=n_frozen * FROZEN_PARAMS[task],
                    trainable_params=0, fusion_architecture=config,
                    gate_output_shape="none", softmax_dim="n/a", seed=seed,
                    normalization="none(probabilities)",
                    supervision_target="none", aux_task="none", aux_lambda=0.0,
                    comparator=comp, role=role, trained="no", is_main_model="no",
                    selection_rule=("best_single_frozen_by_validation_macro_ap"
                                    if config == "best_single" else "not_applicable"),
                    evaluation_rule="C7_validation_freeze;C8_test_once",
                    hypotheses="HC1;HC2",
                )

    # ---------------- 推断时置换（对已训练 chem_label_gate 的干预） ----------------
    for task, L, _a, _b in TASKS:
        for seed in SEEDS:
            add_row(
                experiment_id=f"LC-C5-CHEM_LABEL_GATE-PERMUTED_INFER-I_R_UV-{task}-S{seed}",
                phase="C5", task=task, modalities="IR+Raman+UVVIS",
                encoder_source=task.lower(),
                aux_encoder_source=("uvspec15_uvvis" if task == "Shared14"
                                    else "backbone_uvvis(uvspec15)"),
                aux_semantic_source="uvspec15_head_probs_permuted_at_inference",
                aux_feature_transform="sigmoid_of_frozen_15label_head",
                shuffle_stage="infer_only", shuffle_seed=RAND_SHUFFLE_SEED,
                extra_frozen_params=(FROZEN_PARAMS["UVSPEC15"] if task == "Shared14" else 0),
                frozen_backbone_params=3 * FROZEN_PARAMS[task],
                trainable_params=params("chem_label_gate", 3, L),
                fusion_architecture="chem_label_gate_permuted_infer",
                gate_output_shape="B x L x 3", softmax_dim="dim=2 (modality)",
                seed=seed,
                normalization=("encoder_input:per_spectrum_max_abs;"
                               "embedding:per_modality_train_zscore;aux_condition:train_zscore"),
                supervision_target=task.lower(), aux_task="none", aux_lambda=0.0,
                comparator="chem_label_gate", role="negative_control",
                trained="no(intervention on trained gate)", is_main_model="no",
                selection_rule="reuse_trained_chem_label_gate",
                evaluation_rule="C7_validation_freeze;C8_test_once",
                hypotheses="HC4",
            )

    # ---------------- 机制诊断：模态遮蔽（推断干预） ----------------
    for task, L, _a, _b in TASKS:
        for seed in SEEDS:
            for mask in ("IR", "UVVIS"):
                add_row(
                    experiment_id=f"LC-C7-MASK-{mask}-CHEM_LABEL_GATE-{task}-S{seed}",
                    phase="C7", task=task, modalities="IR+Raman+UVVIS",
                    encoder_source=task.lower(),
                    aux_encoder_source=("uvspec15_uvvis" if task == "Shared14"
                                        else "backbone_uvvis(uvspec15)"),
                    aux_semantic_source="uvspec15_head_probs",
                    aux_feature_transform="sigmoid_of_frozen_15label_head",
                    shuffle_stage="none", shuffle_seed=0,
                    extra_frozen_params=(FROZEN_PARAMS["UVSPEC15"]
                                         if task == "Shared14" else 0),
                    frozen_backbone_params=3 * FROZEN_PARAMS[task],
                    trainable_params=params("chem_label_gate", 3, L),
                    fusion_architecture="chem_label_gate_masked_at_inference",
                    gate_output_shape="B x L x 3", softmax_dim="dim=2 (modality)",
                    seed=seed,
                    normalization=("encoder_input:per_spectrum_max_abs;"
                                   "embedding:per_modality_train_zscore;aux_condition:train_zscore"),
                    supervision_target=task.lower(), aux_task="none", aux_lambda=0.0,
                    comparator="chem_label_gate", role="diagnostic",
                    trained="no(inference-time masking)", is_main_model="no",
                    selection_rule="reuse_trained_chem_label_gate",
                    evaluation_rule="C7_validation_only_mechanism_analysis",
                    hypotheses="HC5",
                )

    fields = ["experiment_id", "phase", "task", "modalities", "encoder_source",
              "aux_encoder_source", "aux_semantic_source", "aux_feature_transform",
              "shuffle_stage", "shuffle_seed", "extra_frozen_params",
              "frozen_backbone_params", "trainable_params", "fusion_architecture",
              "gate_output_shape", "softmax_dim", "seed", "normalization",
              "supervision_target", "aux_task", "aux_lambda", "comparator",
              "role", "trained", "is_main_model", "selection_rule",
              "evaluation_rule", "hypotheses"]
    ids = [r["experiment_id"] for r in rows]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise SystemExit(f"duplicate experiment_id: {dup[:5]}")
    for r in rows:
        for f in fields:
            if r[f] in ("", None):
                raise SystemExit(f"empty field {f} in {r['experiment_id']}")

    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    trained = [r for r in rows if r["trained"].startswith("yes")]
    summary = {
        "n_experiments": len(rows),
        "n_trained_runs": len(trained),
        "n_eval_only": len(rows) - len(trained),
        "by_phase": {p: sum(1 for r in rows if r["phase"] == p)
                     for p in sorted({r["phase"] for r in rows})},
        "trained_by_phase": {p: sum(1 for r in trained if r["phase"] == p)
                             for p in sorted({r["phase"] for r in trained})},
        "by_role": {x: sum(1 for r in rows if r["role"] == x)
                    for x in sorted({r["role"] for r in rows})},
        "by_task": {x: sum(1 for r in rows if r["task"] == x)
                    for x in sorted({r["task"] for r in rows})},
        "n_unique_configs": len({r["fusion_architecture"] for r in rows}),
        "main_model_rows": sum(1 for r in rows if r["is_main_model"] == "yes"),
    }
    (out_dir / "_matrix_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _hypotheses(phase: str, config: str) -> str:
    if phase == "C2":
        return "HC1;HC2"
    if phase in ("C3", "C4"):
        return "HC3"
    if phase == "C5":
        if config == "label_gate_2m":
            return "HC2;HC6"
        if config == "chem_label_gate":
            return "HC1;HC4;HC5;HC6"
        return "HC4"
    if phase == "C6":
        return "HC1;HC4"
    return "HC3;HC5"


if __name__ == "__main__":
    main()
