# Line C · C8 正式 Test 科研报告（修正版）

> 分类：FORMAL_TEST_EXPLORATORY；B=2000；Scaffold 2853；预测一次性执行。
> 本版修正 Scaffold 索引映射错误（旧版保留于 TEST-ANALYSIS/）。

## T1 逐 Seed 与三 Seed 汇总

| Task | 配置 | modalities | λ | Macro-AP mean ± SD |
|---|---|---|---:|---|
| Shared14 | aux_dualhead_chem_label | IR+Raman+UVVIS | 0.0 | +0.983000 ± +0.004800 |
| Shared14 | aux_dualhead_chem_label | IR+Raman+UVVIS | 0.3 | +0.982136 ± +0.002930 |
| Shared14 | aux_dualhead_concat | IR+Raman+UVVIS | 0.0 | +0.990194 ± +0.000619 |
| Shared14 | aux_dualhead_concat | IR+Raman+UVVIS | 0.1 | +0.990142 ± +0.000627 |
| Shared14 | aux_dualhead_concat | IR+Raman+UVVIS | 0.3 | +0.990414 ± +0.000263 |
| Shared14 | aux_dualhead_concat | IR+Raman+UVVIS | 1.0 | +0.990221 ± +0.000405 |
| Shared14 | best_single | IR | 0.0 | +0.969457 ± +0.005564 |
| Shared14 | capacity_matched_mlp | IR+Raman+UVVIS | 0.0 | +0.989423 ± +0.000615 |
| Shared14 | chem_label_gate | IR+Raman+UVVIS | 0.0 | +0.983000 ± +0.004800 |
| Shared14 | chem_label_gate_matched | IR+Raman+UVVIS | 0.0 | +0.982488 ± +0.002970 |
| Shared14 | chem_label_gate_permuted_infer | IR+Raman+UVVIS | 0.0 | +0.980830 ± +0.003073 |
| Shared14 | chem_label_gate_permuted_train | IR+Raman+UVVIS | 0.0 | +0.981902 ± +0.006776 |
| Shared14 | chem_sample_gate | IR+Raman+UVVIS | 0.0 | +0.986622 ± +0.001211 |
| Shared14 | concat_linear | IR+Raman | 0.0 | +0.983728 ± +0.001893 |
| Shared14 | concat_linear | IR+Raman+UVVIS | 0.0 | +0.986013 ± +0.000749 |
| Shared14 | concat_mlp | IR+Raman | 0.0 | +0.988913 ± +0.000690 |
| Shared14 | concat_mlp | IR+Raman+UVVIS | 0.0 | +0.990194 ± +0.000619 |
| Shared14 | concat_proj | IR+Raman+UVVIS | 0.0 | +0.989239 ± +0.000863 |
| Shared14 | generic_attention | IR+Raman+UVVIS | 0.0 | +0.982455 ± +0.009129 |
| Shared14 | label_gate | IR+Raman+UVVIS | 0.0 | +0.979297 ± +0.005784 |
| Shared14 | label_gate_2m | IR+Raman | 0.0 | +0.983296 ± +0.000767 |
| Shared14 | none_prob_average | IR+Raman | 0.0 | +0.979369 ± +0.002733 |
| Shared14 | none_prob_average | IR+Raman+UVVIS | 0.0 | +0.977050 ± +0.002884 |
| Shared14 | none_prob_average | IR+UVVIS | 0.0 | +0.953280 ± +0.003016 |
| Shared14 | none_prob_average | Raman+UVVIS | 0.0 | +0.935318 ± +0.013841 |
| Shared14 | sample_gate | IR+Raman+UVVIS | 0.0 | +0.978215 ± +0.012049 |
| Shared14 | single_head | IR | 0.0 | +0.963756 ± +0.003974 |
| Shared14 | single_head | Raman | 0.0 | +0.951400 ± +0.004843 |
| Shared14 | single_head | UVVIS | 0.0 | +0.522818 ± +0.004576 |
| Shared14 | static_weight | IR+Raman+UVVIS | 0.0 | +0.989681 ± +0.000342 |
| UVSPEC15 | aux_dualhead_chem_label | IR+Raman+UVVIS | 0.0 | +0.985550 ± +0.002226 |
| UVSPEC15 | aux_dualhead_chem_label | IR+Raman+UVVIS | 0.3 | +0.983995 ± +0.001050 |
| UVSPEC15 | aux_dualhead_concat | IR+Raman+UVVIS | 0.0 | +0.992665 ± +0.000694 |
| UVSPEC15 | aux_dualhead_concat | IR+Raman+UVVIS | 0.1 | +0.992905 ± +0.000771 |
| UVSPEC15 | aux_dualhead_concat | IR+Raman+UVVIS | 0.3 | +0.992828 ± +0.000898 |
| UVSPEC15 | aux_dualhead_concat | IR+Raman+UVVIS | 1.0 | +0.992595 ± +0.000816 |
| UVSPEC15 | best_single | Raman | 0.0 | +0.976011 ± +0.002934 |
| UVSPEC15 | capacity_matched_mlp | IR+Raman+UVVIS | 0.0 | +0.992612 ± +0.000630 |
| UVSPEC15 | chem_label_gate | IR+Raman+UVVIS | 0.0 | +0.985550 ± +0.002226 |
| UVSPEC15 | chem_label_gate_matched | IR+Raman+UVVIS | 0.0 | +0.984993 ± +0.000430 |
| UVSPEC15 | chem_label_gate_permuted_infer | IR+Raman+UVVIS | 0.0 | +0.984606 ± +0.002571 |
| UVSPEC15 | chem_label_gate_permuted_train | IR+Raman+UVVIS | 0.0 | +0.984884 ± +0.001688 |
| UVSPEC15 | chem_sample_gate | IR+Raman+UVVIS | 0.0 | +0.986635 ± +0.004101 |
| UVSPEC15 | concat_linear | IR+Raman | 0.0 | +0.985938 ± +0.000670 |
| UVSPEC15 | concat_linear | IR+Raman+UVVIS | 0.0 | +0.988395 ± +0.000301 |
| UVSPEC15 | concat_mlp | IR+Raman | 0.0 | +0.991009 ± +0.000741 |
| UVSPEC15 | concat_mlp | IR+Raman+UVVIS | 0.0 | +0.992665 ± +0.000694 |
| UVSPEC15 | concat_proj | IR+Raman+UVVIS | 0.0 | +0.991823 ± +0.000996 |
| UVSPEC15 | generic_attention | IR+Raman+UVVIS | 0.0 | +0.987944 ± +0.001041 |
| UVSPEC15 | label_gate | IR+Raman+UVVIS | 0.0 | +0.984479 ± +0.002438 |
| UVSPEC15 | label_gate_2m | IR+Raman | 0.0 | +0.982727 ± +0.001077 |
| UVSPEC15 | none_prob_average | IR+Raman | 0.0 | +0.987055 ± +0.000102 |
| UVSPEC15 | none_prob_average | IR+Raman+UVVIS | 0.0 | +0.984422 ± +0.000733 |
| UVSPEC15 | none_prob_average | IR+UVVIS | 0.0 | +0.954079 ± +0.008064 |
| UVSPEC15 | none_prob_average | Raman+UVVIS | 0.0 | +0.961921 ± +0.002610 |
| UVSPEC15 | sample_gate | IR+Raman+UVVIS | 0.0 | +0.986194 ± +0.004199 |
| UVSPEC15 | single_head | IR | 0.0 | +0.963559 ± +0.003159 |
| UVSPEC15 | single_head | Raman | 0.0 | +0.969742 ± +0.002152 |
| UVSPEC15 | single_head | UVVIS | 0.0 | +0.573694 ± +0.023462 |
| UVSPEC15 | static_weight | IR+Raman+UVVIS | 0.0 | +0.990537 ± +0.000337 |

## T2–T5 正式配对统计（Macro-AP, B=2000）

| Task | Family | 对照 | 效应 | 95% CI | n_valid | valid_ratio | 不稳定 |
|---|---|---|---:|---|---:|---:|---|
| Shared14 | F1 | linear3-best | +0.016556 | [+0.010785, +0.058447] | 1734 | 0.8670 | YES |
| Shared14 | F1 | mlp3-best | +0.020737 | [+0.014834, +0.048350] | 1734 | 0.8670 | YES |
| Shared14 | F1 | sample-best | +0.008758 | [+0.002281, +0.063974] | 1734 | 0.8670 | YES |
| Shared14 | F1 | label-best | +0.009840 | [+0.004609, +0.034660] | 1734 | 0.8670 | YES |
| Shared14 | F1 | chem-best | +0.013543 | [+0.007411, +0.055866] | 1734 | 0.8670 | YES |
| Shared14 | F1 | avg3-best | +0.007593 | [+0.000254, +0.011148] | 1734 | 0.8670 | YES |
| Shared14 | F1 | sample-static | -0.011466 | [-0.014013, +0.023674] | 1734 | 0.8670 | YES |
| Shared14 | F1 | label-sample | +0.001082 | [-0.038526, +0.006602] | 1734 | 0.8670 | YES |
| UVSPEC15 | F1 | linear3-best | +0.012383 | [+0.008174, +0.020361] | 2000 | 1.0000 | no |
| UVSPEC15 | F1 | mlp3-best | +0.016654 | [+0.011537, +0.028358] | 2000 | 1.0000 | no |
| UVSPEC15 | F1 | sample-best | +0.010183 | [+0.006326, +0.018332] | 2000 | 1.0000 | no |
| UVSPEC15 | F1 | label-best | +0.008467 | [+0.004706, +0.015441] | 2000 | 1.0000 | no |
| UVSPEC15 | F1 | chem-best | +0.009539 | [+0.005882, +0.017100] | 2000 | 1.0000 | no |
| UVSPEC15 | F1 | avg3-best | +0.008411 | [+0.004950, +0.015793] | 2000 | 1.0000 | no |
| UVSPEC15 | F1 | sample-static | -0.004343 | [-0.007968, -0.002922] | 2000 | 1.0000 | no |
| UVSPEC15 | F1 | label-sample | -0.001715 | [-0.005546, +0.000497] | 2000 | 1.0000 | no |
| Shared14 | F2 | mlp3-mlp2 | +0.001281 | [-0.038732, +0.003118] | 1734 | 0.8670 | YES |
| Shared14 | F2 | linear3-linear2 | +0.002285 | [-0.000435, +0.005937] | 1734 | 0.8670 | YES |
| Shared14 | F2 | avg3-avg2 | -0.002320 | [-0.007938, +0.000122] | 1734 | 0.8670 | YES |
| UVSPEC15 | F2 | mlp3-mlp2 | +0.001656 | [+0.000786, +0.003348] | 2000 | 1.0000 | no |
| UVSPEC15 | F2 | linear3-linear2 | +0.002457 | [+0.000832, +0.005124] | 2000 | 1.0000 | no |
| UVSPEC15 | F2 | avg3-avg2 | -0.002633 | [-0.006410, -0.000996] | 2000 | 1.0000 | no |
| Shared14 | F3 | chem-matched | +0.000512 | [-0.002168, +0.018976] | 1734 | 0.8670 | YES |
| Shared14 | F3 | chem-perm_infer | +0.002170 | [+0.000590, +0.042307] | 1734 | 0.8670 | YES |
| Shared14 | F3 | chem-perm_train | +0.001098 | [-0.001400, +0.024725] | 1734 | 0.8670 | YES |
| UVSPEC15 | F3 | chem-matched | +0.000557 | [-0.001607, +0.004743] | 2000 | 1.0000 | no |
| UVSPEC15 | F3 | chem-perm_infer | +0.000944 | [+0.000034, +0.001779] | 2000 | 1.0000 | no |
| UVSPEC15 | F3 | chem-perm_train | +0.000666 | [-0.000833, +0.004295] | 2000 | 1.0000 | no |
| Shared14 | F4 | delta_chem | -0.000296 | [-0.003893, +0.032973] | 1734 | 0.8670 | YES |
| Shared14 | F4 | delta_mitigation | -0.001577 | [-0.005402, +0.067705] | 1734 | 0.8670 | YES |
| UVSPEC15 | F4 | delta_chem | +0.002823 | [+0.000130, +0.005382] | 2000 | 1.0000 | no |
| UVSPEC15 | F4 | delta_mitigation | +0.001167 | [-0.002351, +0.003396] | 2000 | 1.0000 | no |
| Shared14 | F5 | aux01-aux0 | -0.000052 | [-0.019880, +0.000577] | 1734 | 0.8670 | YES |
| Shared14 | F5 | aux03-aux0 | +0.000220 | [-0.016716, +0.000854] | 1734 | 0.8670 | YES |
| Shared14 | F5 | aux10-aux0 | +0.000027 | [-0.018491, +0.000660] | 1734 | 0.8670 | YES |
| Shared14 | F5 | auxchem03-auxchem0 | -0.000864 | [-0.031098, +0.002402] | 1734 | 0.8670 | YES |
| UVSPEC15 | F5 | aux01-aux0 | +0.000240 | [-0.000137, +0.000563] | 2000 | 1.0000 | no |
| UVSPEC15 | F5 | aux03-aux0 | +0.000163 | [-0.000354, +0.000520] | 2000 | 1.0000 | no |
| UVSPEC15 | F5 | aux10-aux0 | -0.000070 | [-0.001346, +0.000335] | 2000 | 1.0000 | no |
| UVSPEC15 | F5 | auxchem03-auxchem0 | -0.001555 | [-0.006985, +0.000471] | 2000 | 1.0000 | no |
| Shared14 | HC3 | sample-capacity | -0.011208 | [-0.014304, +0.035856] | 1734 | 0.8670 | YES |
| UVSPEC15 | HC3 | sample-capacity | -0.006418 | [-0.010948, -0.004620] | 2000 | 1.0000 | no |
| Shared14 | EXPLORATORY | capacity-mlp3 | -0.000771 | [-0.015927, +0.000140] | 1734 | 0.8670 | YES |
| Shared14 | EXPLORATORY | capacity-best | +0.019966 | [+0.014041, +0.037721] | 1734 | 0.8670 | YES |
| Shared14 | EXPLORATORY | proj-mlp3 | -0.000956 | [-0.009295, +0.001274] | 1734 | 0.8670 | YES |
| Shared14 | EXPLORATORY | proj-linear3 | +0.003225 | [-0.026131, +0.005813] | 1734 | 0.8670 | YES |
| Shared14 | EXPLORATORY | proj-static | -0.000442 | [-0.022467, +0.000584] | 1734 | 0.8670 | YES |
| Shared14 | EXPLORATORY | proj-sample | +0.011024 | [-0.030090, +0.013791] | 1734 | 0.8670 | YES |
| Shared14 | EXPLORATORY | proj-best | +0.019782 | [+0.014046, +0.044519] | 1734 | 0.8670 | YES |
| Shared14 | EXPLORATORY | attention-best | +0.012998 | [+0.008296, +0.024537] | 1734 | 0.8670 | YES |
| Shared14 | EXPLORATORY | chem_sample-best | +0.017165 | [+0.010879, +0.076994] | 1734 | 0.8670 | YES |
| UVSPEC15 | EXPLORATORY | capacity-mlp3 | -0.000053 | [-0.000591, +0.000229] | 2000 | 1.0000 | no |
| UVSPEC15 | EXPLORATORY | capacity-best | +0.016601 | [+0.011538, +0.028064] | 2000 | 1.0000 | no |
| UVSPEC15 | EXPLORATORY | proj-mlp3 | -0.000842 | [-0.002014, -0.000310] | 2000 | 1.0000 | no |
| UVSPEC15 | EXPLORATORY | proj-linear3 | +0.003428 | [+0.001613, +0.008177] | 2000 | 1.0000 | no |
| UVSPEC15 | EXPLORATORY | proj-static | +0.001286 | [+0.000747, +0.002378] | 2000 | 1.0000 | no |
| UVSPEC15 | EXPLORATORY | proj-sample | +0.005629 | [+0.004042, +0.009891] | 2000 | 1.0000 | no |
| UVSPEC15 | EXPLORATORY | proj-best | +0.015812 | [+0.011029, +0.026675] | 2000 | 1.0000 | no |
| UVSPEC15 | EXPLORATORY | attention-best | +0.011933 | [+0.007440, +0.021216] | 2000 | 1.0000 | no |
| UVSPEC15 | EXPLORATORY | chem_sample-best | +0.010624 | [+0.006602, +0.018863] | 2000 | 1.0000 | no |

## T6 逐标签分析

- 条件逐标签点估计、AP/F1 区间、support、prevalence 及 AP−prevalence：正式引用 `runs/LINE-C-C8-REPORT-SUPPLEMENT/T6_per_label_conditions_complete.csv`。
- 配对逐标签 AP 与 F1 区间：引用 `runs/LINE-C-C8-TEST-ANALYSIS-R1/T6_per_label_contrasts.csv`。
- Shared14 的 nitro 标签因正例及骨架支持度极低，区间标记为极不稳定。
- 原不完整条件表 `T6_per_label_conditions.csv` 仅作为历史资产保留，不再作为完整条件逐标签结果的权威来源。

## T7 Train/Validation/Test 对照

正式引用 `runs/LINE-C-C8-REPORT-SUPPLEMENT/T7_three_point_complete.csv`。

该表包含180个正式条件的 Validation/Test 结果及144个训练型条件的 Train 诊断；36个仅评价条件不具有 Train 诊断值。

Train 诊断不作为独立泛化评价。Validation 与 Test 分开报告，不混合统计口径。

原 `T7_three_point_test.csv` 仅保留为历史输出。

## T8 模型参数量

正式引用 `runs/LINE-C-C8-REPORT-SUPPLEMENT/T8_parameters.csv`。

覆盖144个正式训练模型，区分可训练参数、冻结 Backbone 参数与额外冻结 Encoder 参数。

参数量来自实际冻结资产，不以理论估算替代。

## T9 Gate 描述性分析与结构子群

正式引用：

- `runs/LINE-C-C8-REPORT-SUPPLEMENT/T9_gate_descriptive_complete.csv`；
- `runs/LINE-C-C8-REPORT-SUPPLEMENT/T9_structure_subgroups_verified.csv`；
- `runs/LINE-C-C8-REPORT-SUPPLEMENT/VALIDATION_ONLY_T9_gate_correlations.csv`；
- `runs/LINE-C-C8-REPORT-SUPPLEMENT/VALIDATION_ONLY_T9_subgroups.csv`。

Gate 统计按实际架构与张量形状分别处理。Attention 的两轴平均不等同于逐标签模态权重。

UVSPEC15 芳香结构子群中仅11/15个标签的相应统计量可定义。

Validation-only 分析不得描述为正式 Test 机制评价。

Gate 权重不是因果贡献、不是预测置信度，也不是完整 XAI。

原 `T9_gate_by_architecture.csv` 与 `T9_structure_subgroups.csv` 不再作为上述完整结果的权威来源。

## T10 模态遮蔽干预（Validation-only）

正式引用 `runs/LINE-C-C8-REPORT-SUPPLEMENT/VALIDATION_ONLY_T10_mask_interventions.csv`。

覆盖12个 Validation-only 遮蔽条件。

未开展正式 Test 遮蔽干预，不得将 Validation 遮蔽结果表述为 Test 结果。

## S1 预登记敏感性分析

正式引用：

- `runs/LINE-C-C8-REPORT-SUPPLEMENT/S1_sensitivity_complete.csv`；
- `runs/LINE-C-C8-REPORT-SUPPLEMENT/S1_paired_sensitivity.csv`。

包含180个条件的敏感性结果及90组配对敏感性结果，其中60组为支持度加权 Macro-AP，30组为 Shared14 固定排除 nitro 后的等权 Macro-AP。

敏感性分析使用与正式主分析相同的重采样序列，不替代完整标签主指标。

UVSPEC15 不适用排除 nitro 的分析，记为 N/A。

原 `S1_sensitivity.csv` 仅作为历史输出保留。

## HC 判定

```json
{
  "HC1": {
    "Shared14": {
      "status": "PROVISIONAL_SUPPORTED_UNSTABLE_CI",
      "wins": [
        "linear3-best",
        "mlp3-best",
        "sample-best",
        "label-best",
        "chem-best",
        "avg3-best"
      ],
      "unstable_wins": [
        "linear3-best",
        "mlp3-best",
        "sample-best",
        "label-best",
        "chem-best",
        "avg3-best"
      ],
      "detail": {
        "linear3-best": {
          "delta": 0.01655637023242566,
          "ci": [
            0.010785123492948892,
            0.05844709447337025
          ],
          "n_valid": 1734,
          "valid_ratio": 0.867
        },
        "mlp3-best": {
          "delta": 0.020737358523392573,
          "ci": [
            0.014833923029990237,
            0.04834952508045523
          ],
          "n_valid": 1734,
          "valid_ratio": 0.867
        },
        "sample-best": {
          "delta": 0.008758114002876183,
          "ci": [
            0.002281370581790088,
            0.06397445711817046
          ],
          "n_valid": 1734,
          "valid_ratio": 0.867
        },
        "label-best": {
          "delta": 0.009840322643978308,
          "ci": [
            0.004608745416958923,
            0.03465957204291331
          ],
          "n_valid": 1734,
          "valid_ratio": 0.867
        },
        "chem-best": {
          "delta": 0.013543005066718572,
          "ci": [
            0.007411131414008038,
            0.05586613159825078
          ],
          "n_valid": 1734,
          "valid_ratio": 0.867
        },
        "avg3-best": {
          "delta": 0.007593013752794642,
          "ci": [
            0.00025402379441778186,
            0.01114782640265295
          ],
          "n_valid": 1734,
          "valid_ratio": 0.867
        },
        "sample-static": {
          "delta": -0.011466078870240315,
          "ci": [
            -0.014013028093050594,
            0.02367445571351101
          ],
          "n_valid": 1734,
          "valid_ratio": 0.867
        },
        "label-sample": {
          "delta": 0.0010822086411021263,
          "ci": [
            -0.03852603226414701,
            0.006602431434808203
          ],
          "n_valid": 1734,
          "valid_ratio": 0.867
        }
      }
    },
    "UVSPEC15": {
      "status": "SUPPORTED",
      "wins": [
        "linear3-best",
        "mlp3-best",
        "sample-best",
        "label-best",
        "chem-best",
        "avg3-best"
      ],
      "unstable_wins": [],
      "detail": {
        "linear3-best": {
          "delta": 0.012383257808868545,
          "ci": [
            0.008173691833254651,
            0.020361173163407385
          ],
          "n_valid": 2000,
          "valid_ratio": 1.0
        },
        "mlp3-best": {
          "delta": 0.016653611260561602,
          "ci": [
            0.011537381916657766,
            0.028357679479324608
          ],
          "n_valid": 2000,
          "valid_ratio": 1.0
        },
        "sample-best": {
          "delta": 0.010182571941167192,
          "ci": [
            0.006326303337085146,
            0.018332306531991006
          ],
          "n_valid": 2000,
          "valid_ratio": 1.0
        },
        "label-best": {
          "delta": 0.008467383397229447,
          "ci": [
            0.0047060685690193775,
            0.015440737936702843
          ],
          "n_valid": 2000,
          "valid_ratio": 1.0
        },
        "chem-best": {
          "delta": 0.009538790642430017,
          "ci": [
            0.005882245463206933,
            0.017100037311620592
          ],
          "n_valid": 2000,
          "valid_ratio": 1.0
        },
        "avg3-best": {
          "delta": 0.008410811246982139,
          "ci": [
            0.004949721927445791,
            0.015793089251313234
          ],
          "n_valid": 2000,
          "valid_ratio": 1.0
        },
        "sample-static": {
          "delta": -0.00434343402521468,
          "ci": [
            -0.007968049389943822,
            -0.0029221788956647014
          ],
          "n_valid": 2000,
          "valid_ratio": 1.0
        },
        "label-sample": {
          "delta": -0.0017151885439377439,
          "ci": [
            -0.005545644931159212,
            0.0004971475436440505
          ],
          "n_valid": 2000,
          "valid_ratio": 1.0
        }
      }
    }
  },
  "HC2": {
    "Shared14": {
      "mlp3-mlp2": {
        "delta": 0.0012810684763096363,
        "ci": [
          -0.03873204876424884,
          0.0031184567912926806
        ],
        "n_valid": 1734
      },
      "linear3-linear2": {
        "delta": 0.0022848886306416163,
        "ci": [
          -0.00043537616489287373,
          0.005936998071080897
        ],
        "n_valid": 1734
      },
      "avg3-avg2": {
        "delta": -0.0023195462321021765,
        "ci": [
          -0.00793824436380111,
          0.00012168765905362452
        ],
        "n_valid": 1734
      }
    },
    "UVSPEC15": {
      "mlp3-mlp2": {
        "delta": 0.0016564193150959694,
        "ci": [
          0.0007855073760706793,
          0.0033483254461808523
        ],
        "n_valid": 2000
      },
      "linear3-linear2": {
        "delta": 0.0024565719211467516,
        "ci": [
          0.0008322740832773696,
          0.005123941582085476
        ],
        "n_valid": 2000
      },
      "avg3-avg2": {
        "delta": -0.0026331598050007474,
        "ci": [
          -0.006410140069682307,
          -0.0009962482253040488
        ],
        "n_valid": 2000
      }
    }
  },
  "HC3": {
    "Shared14": {
      "sample-static": {
        "delta": -0.011466078870240315,
        "ci": [
          -0.014013028093050594,
          0.02367445571351101
        ],
        "dir": "insufficient",
        "n_valid": 1734
      },
      "label-sample": {
        "delta": 0.0010822086411021263,
        "ci": [
          -0.03852603226414701,
          0.006602431434808203
        ],
        "dir": "insufficient",
        "n_valid": 1734
      },
      "sample-capacity": {
        "delta": -0.011207944096191635,
        "ci": [
          -0.014303521724620114,
          0.03585556628287017
        ],
        "dir": "insufficient",
        "n_valid": 1734
      }
    },
    "UVSPEC15": {
      "sample-static": {
        "delta": -0.00434343402521468,
        "ci": [
          -0.007968049389943822,
          -0.0029221788956647014
        ],
        "dir": "negative",
        "n_valid": 2000
      },
      "label-sample": {
        "delta": -0.0017151885439377439,
        "ci": [
          -0.005545644931159212,
          0.0004971475436440505
        ],
        "dir": "insufficient",
        "n_valid": 2000
      },
      "sample-capacity": {
        "delta": -0.006417945235718185,
        "ci": [
          -0.010947854767419763,
          -0.004619974176885072
        ],
        "dir": "negative",
        "n_valid": 2000
      }
    }
  },
  "HC4": {
    "Shared14": {
      "chem-matched": {
        "delta": 0.0005121776820592819,
        "ci": [
          -0.0021675521984875425,
          0.01897597223234661
        ],
        "n_valid": 1734
      },
      "chem-perm_infer": {
        "delta": 0.0021695089105438306,
        "ci": [
          0.000590359894675981,
          0.04230726324033374
        ],
        "n_valid": 1734
      },
      "chem-perm_train": {
        "delta": 0.0010978916848222535,
        "ci": [
          -0.0013997737272205555,
          0.024725284677922902
        ],
        "n_valid": 1734
      }
    },
    "UVSPEC15": {
      "chem-matched": {
        "delta": 0.0005570745672839698,
        "ci": [
          -0.0016072649341698007,
          0.004742601727662076
        ],
        "n_valid": 2000
      },
      "chem-perm_infer": {
        "delta": 0.0009439662545593178,
        "ci": [
          3.3705973670167255e-05,
          0.0017792988312571151
        ],
        "n_valid": 2000
      },
      "chem-perm_train": {
        "delta": 0.0006658497180123124,
        "ci": [
          -0.0008334272054350361,
          0.004294540695050253
        ],
        "n_valid": 2000
      }
    }
  },
  "HC5": {
    "status": "DESCRIPTIVE",
    "note": "Gate 权重非因果贡献、非置信度、非完整 XAI"
  },
  "HC6": {
    "Shared14": {
      "delta_concat": {
        "point": 0.0012810684763096363,
        "ci": [
          -0.03873204876424884,
          0.0031184567912926806
        ]
      },
      "delta_chem": {"point": -0.0002956564480161017, "ci": [-0.003893222168553844, 0.03297275043437358], "n_valid": 1734},
      "delta_mitigation": {
        "point": -0.001576724924325738,
        "ci": [
          -0.005402232314766775,
          0.06770476349780792
        ]
      },
      "status": "NOT_APPLICABLE"
    },
    "UVSPEC15": {
      "delta_concat": {
        "point": 0.0016564193150959694,
        "ci": [
          0.0007855073760706793,
          0.0033483254461808523
        ]
      },
      "delta_chem": {"point": 0.0028233118010223177, "ci": [0.0001304914271334871, 0.005382125023810159], "n_valid": 2000},
      "delta_mitigation": {
        "point": 0.001166892485926348,
        "ci": [
          -0.0023513069029156915,
          0.0033958943430049105
        ]
      },
      "status": "NOT_APPLICABLE"
    }
  },
  "C6_AUX": [
    {
      "task": "Shared14",
      "contrast": "aux01-aux0",
      "delta": -5.248067894288629e-05,
      "ci": [
        -0.019879965136158143,
        0.0005768152095224279
      ],
      "n_valid": 1734
    },
    {
      "task": "Shared14",
      "contrast": "aux03-aux0",
      "delta": 0.00021962095756751973,
      "ci": [
        -0.016716437811940696,
        0.000854070203568399
      ],
      "n_valid": 1734
    },
    {
      "task": "Shared14",
      "contrast": "aux10-aux0",
      "delta": 2.6624940108706714e-05,
      "ci": [
        -0.018491423721390274,
        0.000660055085333543
      ],
      "n_valid": 1734
    },
    {
      "task": "Shared14",
      "contrast": "auxchem03-auxchem0",
      "delta": -0.0008635949342791956,
      "ci": [
        -0.031097509245380326,
        0.0024022077234077273
      ],
      "n_valid": 1734
    },
    {
      "task": "UVSPEC15",
      "contrast": "aux01-aux0",
      "delta": 0.00024041480455923767,
      "ci": [
        -0.0001374337931719936,
        0.0005630140355665872
      ],
      "n_valid": 2000
    },
    {
      "task": "UVSPEC15",
      "contrast": "aux03-aux0",
      "delta": 0.00016294396712231615,
      "ci": [
        -0.0003539608347610098,
        0.000520209756304432
      ],
      "n_valid": 2000
    },
    {
      "task": "UVSPEC15",
      "contrast": "aux10-aux0",
      "delta": -7.0264813621231e-05,
      "ci": [
        -0.0013456870882896637,
        0.0003346895543406832
      ],
      "n_valid": 2000
    },
    {
      "task": "UVSPEC15",
      "contrast": "auxchem03-auxchem0",
      "delta": -0.0015546421672545014,
      "ci": [
        -0.006985161036744203,
        0.0004709873805792786
      ],
      "n_valid": 2000
    }
  ],
  "C6_AUX_metrics": [
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L00-Shared14-S42",
      "task": "Shared14",
      "seed": 42,
      "lambda": 0.0,
      "aux_macro_ap": 0.12472249660487053,
      "aux_macro_auroc": 0.5315992141480955,
      "aux_macro_f1_05": 0.1647979841582007
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L01-Shared14-S42",
      "task": "Shared14",
      "seed": 42,
      "lambda": 0.1,
      "aux_macro_ap": 0.9844722610514921,
      "aux_macro_auroc": 0.9991813876367492,
      "aux_macro_f1_05": 0.9490282206174051
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L03-Shared14-S42",
      "task": "Shared14",
      "seed": 42,
      "lambda": 0.3,
      "aux_macro_ap": 0.9884935008907033,
      "aux_macro_auroc": 0.9994391406845778,
      "aux_macro_f1_05": 0.9549883011982021
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L10-Shared14-S42",
      "task": "Shared14",
      "seed": 42,
      "lambda": 1.0,
      "aux_macro_ap": 0.9893499202136559,
      "aux_macro_auroc": 0.999493322361827,
      "aux_macro_f1_05": 0.9581731027570186
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L00-Shared14-S123",
      "task": "Shared14",
      "seed": 123,
      "lambda": 0.0,
      "aux_macro_ap": 0.11265795619375371,
      "aux_macro_auroc": 0.5332452279674658,
      "aux_macro_f1_05": 0.129977904716446
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L01-Shared14-S123",
      "task": "Shared14",
      "seed": 123,
      "lambda": 0.1,
      "aux_macro_ap": 0.9826598811601267,
      "aux_macro_auroc": 0.999015515145848,
      "aux_macro_f1_05": 0.9438810181743819
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L03-Shared14-S123",
      "task": "Shared14",
      "seed": 123,
      "lambda": 0.3,
      "aux_macro_ap": 0.9837869426237574,
      "aux_macro_auroc": 0.9990949541291979,
      "aux_macro_f1_05": 0.9502506619594765
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L10-Shared14-S123",
      "task": "Shared14",
      "seed": 123,
      "lambda": 1.0,
      "aux_macro_ap": 0.9880744329040637,
      "aux_macro_auroc": 0.9992859400556664,
      "aux_macro_f1_05": 0.9572525691678248
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L00-Shared14-S2026",
      "task": "Shared14",
      "seed": 2026,
      "lambda": 0.0,
      "aux_macro_ap": 0.13877817121036828,
      "aux_macro_auroc": 0.5682540923747029,
      "aux_macro_f1_05": 0.153244043203138
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L01-Shared14-S2026",
      "task": "Shared14",
      "seed": 2026,
      "lambda": 0.1,
      "aux_macro_ap": 0.9778059849706157,
      "aux_macro_auroc": 0.9987684668853788,
      "aux_macro_f1_05": 0.9298623358368016
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L03-Shared14-S2026",
      "task": "Shared14",
      "seed": 2026,
      "lambda": 0.3,
      "aux_macro_ap": 0.9866053954872761,
      "aux_macro_auroc": 0.9992602145590479,
      "aux_macro_f1_05": 0.9511002726775959
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L10-Shared14-S2026",
      "task": "Shared14",
      "seed": 2026,
      "lambda": 1.0,
      "aux_macro_ap": 0.9871722967027099,
      "aux_macro_auroc": 0.9993343729415218,
      "aux_macro_f1_05": 0.9507384207019192
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L00-UVSPEC15-S42",
      "task": "UVSPEC15",
      "seed": 42,
      "lambda": 0.0,
      "aux_macro_ap": 0.15871848995105522,
      "aux_macro_auroc": 0.47689135929904364,
      "aux_macro_f1_05": 0.20961071352920982
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L01-UVSPEC15-S42",
      "task": "UVSPEC15",
      "seed": 42,
      "lambda": 0.1,
      "aux_macro_ap": 0.9797205092683948,
      "aux_macro_auroc": 0.996967496840253,
      "aux_macro_f1_05": 0.9357695470808897
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L03-UVSPEC15-S42",
      "task": "UVSPEC15",
      "seed": 42,
      "lambda": 0.3,
      "aux_macro_ap": 0.9847579834290904,
      "aux_macro_auroc": 0.9972529363523205,
      "aux_macro_f1_05": 0.9470575712096327
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L10-UVSPEC15-S42",
      "task": "UVSPEC15",
      "seed": 42,
      "lambda": 1.0,
      "aux_macro_ap": 0.9867435386207682,
      "aux_macro_auroc": 0.9974616261614208,
      "aux_macro_f1_05": 0.9499843358881274
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L00-UVSPEC15-S123",
      "task": "UVSPEC15",
      "seed": 123,
      "lambda": 0.0,
      "aux_macro_ap": 0.1853835335411917,
      "aux_macro_auroc": 0.5533074023037717,
      "aux_macro_f1_05": 0.20629714788620782
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L01-UVSPEC15-S123",
      "task": "UVSPEC15",
      "seed": 123,
      "lambda": 0.1,
      "aux_macro_ap": 0.9811895510356815,
      "aux_macro_auroc": 0.9972834095615262,
      "aux_macro_f1_05": 0.9407591066843333
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L03-UVSPEC15-S123",
      "task": "UVSPEC15",
      "seed": 123,
      "lambda": 0.3,
      "aux_macro_ap": 0.9853930725607153,
      "aux_macro_auroc": 0.9976775701923103,
      "aux_macro_f1_05": 0.9453676479190597
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L10-UVSPEC15-S123",
      "task": "UVSPEC15",
      "seed": 123,
      "lambda": 1.0,
      "aux_macro_ap": 0.987368365144194,
      "aux_macro_auroc": 0.9978249463407736,
      "aux_macro_f1_05": 0.950100897021854
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L00-UVSPEC15-S2026",
      "task": "UVSPEC15",
      "seed": 2026,
      "lambda": 0.0,
      "aux_macro_ap": 0.1703639491996365,
      "aux_macro_auroc": 0.43455814051100855,
      "aux_macro_f1_05": 0.18111071303117615
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L01-UVSPEC15-S2026",
      "task": "UVSPEC15",
      "seed": 2026,
      "lambda": 0.1,
      "aux_macro_ap": 0.9771715320549957,
      "aux_macro_auroc": 0.996808187907163,
      "aux_macro_f1_05": 0.9310080345116291
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L03-UVSPEC15-S2026",
      "task": "UVSPEC15",
      "seed": 2026,
      "lambda": 0.3,
      "aux_macro_ap": 0.9809438028081318,
      "aux_macro_auroc": 0.997214311957565,
      "aux_macro_f1_05": 0.9422914115029277
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L10-UVSPEC15-S2026",
      "task": "UVSPEC15",
      "seed": 2026,
      "lambda": 1.0,
      "aux_macro_ap": 0.983221051580271,
      "aux_macro_auroc": 0.9975073711249497,
      "aux_macro_f1_05": 0.9449065524141222
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CHEM_LABEL-IR_Raman_UVVIS-L00-Shared14-S42",
      "task": "Shared14",
      "seed": 42,
      "lambda": 0.0,
      "aux_macro_ap": 0.1090249937530695,
      "aux_macro_auroc": 0.5416202041793309,
      "aux_macro_f1_05": 0.14913569314768554
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CHEM_LABEL-IR_Raman_UVVIS-L03-Shared14-S42",
      "task": "Shared14",
      "seed": 42,
      "lambda": 0.3,
      "aux_macro_ap": 0.9738602721445574,
      "aux_macro_auroc": 0.9983978140381974,
      "aux_macro_f1_05": 0.9288485549814166
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CHEM_LABEL-IR_Raman_UVVIS-L00-Shared14-S123",
      "task": "Shared14",
      "seed": 123,
      "lambda": 0.0,
      "aux_macro_ap": 0.09399551056757735,
      "aux_macro_auroc": 0.4763611831791921,
      "aux_macro_f1_05": 0.09109161305534963
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CHEM_LABEL-IR_Raman_UVVIS-L03-Shared14-S123",
      "task": "Shared14",
      "seed": 123,
      "lambda": 0.3,
      "aux_macro_ap": 0.9791461515246429,
      "aux_macro_auroc": 0.9986391548438946,
      "aux_macro_f1_05": 0.9364579633500588
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CHEM_LABEL-IR_Raman_UVVIS-L00-Shared14-S2026",
      "task": "Shared14",
      "seed": 2026,
      "lambda": 0.0,
      "aux_macro_ap": 0.0996567382724427,
      "aux_macro_auroc": 0.48785096460942545,
      "aux_macro_f1_05": 0.1326839421714928
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CHEM_LABEL-IR_Raman_UVVIS-L03-Shared14-S2026",
      "task": "Shared14",
      "seed": 2026,
      "lambda": 0.3,
      "aux_macro_ap": 0.9738100669604258,
      "aux_macro_auroc": 0.9982589484083451,
      "aux_macro_f1_05": 0.9267477009453426
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CHEM_LABEL-IR_Raman_UVVIS-L00-UVSPEC15-S42",
      "task": "UVSPEC15",
      "seed": 42,
      "lambda": 0.0,
      "aux_macro_ap": 0.1377106954918383,
      "aux_macro_auroc": 0.41723754913873323,
      "aux_macro_f1_05": 0.1328131716527008
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CHEM_LABEL-IR_Raman_UVVIS-L03-UVSPEC15-S42",
      "task": "UVSPEC15",
      "seed": 42,
      "lambda": 0.3,
      "aux_macro_ap": 0.9770623065512706,
      "aux_macro_auroc": 0.996474197272453,
      "aux_macro_f1_05": 0.9331141906294195
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CHEM_LABEL-IR_Raman_UVVIS-L00-UVSPEC15-S123",
      "task": "UVSPEC15",
      "seed": 123,
      "lambda": 0.0,
      "aux_macro_ap": 0.1654569490471571,
      "aux_macro_auroc": 0.4424663095061878,
      "aux_macro_f1_05": 0.1739199236802253
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CHEM_LABEL-IR_Raman_UVVIS-L03-UVSPEC15-S123",
      "task": "UVSPEC15",
      "seed": 123,
      "lambda": 0.3,
      "aux_macro_ap": 0.9710816290865288,
      "aux_macro_auroc": 0.9961340854234039,
      "aux_macro_f1_05": 0.9199029129588387
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CHEM_LABEL-IR_Raman_UVVIS-L00-UVSPEC15-S2026",
      "task": "UVSPEC15",
      "seed": 2026,
      "lambda": 0.0,
      "aux_macro_ap": 0.188062968575497,
      "aux_macro_auroc": 0.5054480395279085,
      "aux_macro_f1_05": 0.17346318898491356
    },
    {
      "experiment_id": "LC-C6-AUX_DUALHEAD_CHEM_LABEL-IR_Raman_UVVIS-L03-UVSPEC15-S2026",
      "task": "UVSPEC15",
      "seed": 2026,
      "lambda": 0.3,
      "aux_macro_ap": 0.9669533859033388,
      "aux_macro_auroc": 0.9954178375715671,
      "aux_macro_f1_05": 0.9167604924386954
    }
  ]
}
```

所有区间为 exploratory；CI 跨 0 记为证据不足；不使用 p 值或确认性表述。
## 补充资产整合（supplement, 已核验 19/19）

- 包内登记：19 份，SHA 全部一致；分类 FORMAL_TEST_EXPLORATORY；来源 `LINE-C-C8-REPORT-SUPPLEMENT.zip`（1,737,728 B）。
- T1：`T1_seed_summary_complete.csv`（六指标逐 seed/mean/SD）。
- T6：`T6_per_label_conditions_complete.csv`（补 AP−prevalence、nitro 极不稳定）。
- T7：`T7_three_point_complete.csv`（180 Test/Validation + 144 Train 诊断；36 个仅评价条件无 Train 值）。
- T8：`T8_parameters.csv`（144 模型）。
- T9：`T9_gate_descriptive_complete.csv`（按实际 Gate 形状；attention 两轴平均非标签权重）、`T9_structure_subgroups_verified.csv`（UVSPEC15 芳香子群仅 11/15 标签可定义）。
- T10：`VALIDATION_ONLY_T10_mask_interventions.csv`（**Validation-only**，12 条件）。
- S1：`S1_sensitivity_complete.csv`（180 条件）与 `S1_paired_sensitivity.csv`（90 组：60 支持度加权 + 30 固定排除 nitro；同一 draw；不替代主结果）。

### UVSPEC15 原始 Encoder 对照（Test，描述性）

| Seed | Encoder | Macro-AP | AUROC | F1@0.5 |
|---|---|---|---:|---:|
| 42 | EXP-IR-003-UVSPEC15-FULL | 0.975886 | 0.997969 | 0.932048 |
| 123 | EXP-IR-003-UVSPEC15-SEED123 | 0.963850 | 0.997218 | 0.915658 |
| 2026 | EXP-IR-003-UVSPEC15-SEED2026 | 0.972937 | 0.997910 | 0.925823 |
| 42 | EXP-RAMAN-003-UVSPEC15-FULL | 0.972770 | 0.997906 | 0.925337 |
| 123 | EXP-RAMAN-003-UVSPEC15-SEED123 | 0.978484 | 0.998350 | 0.932581 |
| 2026 | EXP-RAMAN-003-UVSPEC15-SEED2026 | 0.976780 | 0.998236 | 0.930663 |

- **Raman − IR（三 Seed 配对，B=2000）**：点估计 **+0.005120**，95% CI [-0.001171, +0.015261]，n_valid 2000；CI 跨 0 → 描述性补充，不进入 60 项主对照。
- 该对照使用正式 Test 冻结 Encoder 概率，**未以历史 Validation 结果代替**；Validation 对应数值另见 Line C 总结报告。

## 归档

- 补充包：`runs/LINE-C-C8-REPORT-SUPPLEMENT/`（19 文件 + 2 个构建脚本 + provenance）；
- 核心统计：`runs/LINE-C-C8-TEST-ANALYSIS-R1/`（未改动）；旧错误版本保留于 `runs/LINE-C-C8-TEST-ANALYSIS/`。

## 引用与历史状态

- T6/T7/T8/T9/T10/S1 的正式正文引用：`runs/LINE-C-C8-REPORT-SUPPLEMENT/` 内对应文件；
- 本报告中早期由本地脚本生成的同名/近似表（若存在）为**历史或被取代状态**，不再作为权威结果；
- T10 保持 Validation-only；UVSPEC15 原始 IR/Raman 的 Validation 与 Test 对照分区独立，不互相替代。
