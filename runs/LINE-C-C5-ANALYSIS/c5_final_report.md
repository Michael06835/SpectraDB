# Line C · C5 化学语义条件路由报告

> 版本：`line-c-v1.0`（冻结协议未修改）
> 日期：2026-12-08
> 范围：C5-pre 工程修复 → C5 30 个正式训练 Run → 6 个推断置换条件 → 联合评价
> **未重训 C3/C4、未访问 Test、未修改冻结协议、未执行 Git 写操作、未进入 C6。**
> 验收：`runs/LINE-C-C5-ANALYSIS/acceptance.json` = **PASS（15/15）**；
> C5-pre：`runs/LINE-C-C5-PRE/c5_pre_acceptance.json` = **PASS（14/14）**

---

## 1. 模态遮蔽缺陷修复及非零权重测试

**缺陷**（上层发现并复现）：旧实现先计算全部模态投影与 `c`、再算 Gate、最后才屏蔽权重，
导致被遮蔽模态的 Embedding 仍通过投影 bias / 特征块改变 IR/Raman 的相对权重。
旧 C2-pre-R1 的 UV 遮蔽测试因为 Gate 最后一层零初始化而**假通过**。

**修复**（`models/fusion.py`，按架构 §10）：

1. 被遮蔽模态的标准化 Embedding 在投影**之前**置零；
2. 该模态的投影输出在构造 `c` **之前**置零（bias 无法泄漏）；
3. `MASK-UVVIS` 同步把标准化 semantic 条件置零；
4. 计算 Gate 后被遮蔽列严格置零；
5. 剩余权重重新归一化；
6. 分母为零时**仅对未遮蔽模态等权**（修复 `[0,0,1]` 遮蔽 UV 时错误输出 `[0.5,0.5,0.5]` 的问题 → 正确为 `[0.5,0.5,0]`）；
7. 注意力分支同时将被遮蔽 key 的注意力质量置零并按行归一化。

**测试**（`runs/LINE-C-C5-PRE/mask_regression_report.json`，20/20 PASS）：

- 6 个**已训练 C4 `label_gate` checkpoint** × {MASK-UVVIS, MASK-IR, MASK-Raman}：
  扰动被遮蔽 Embedding 后 logits 变化 **0.0**；被遮蔽列 **0.0**；行和误差 ≤1e-5；
  且 `mask=None` 时与已保存预测最大差异 ≤1e-4；
- **随机非零 Gate** 的 `chem_label_gate`：语义扰动 / Embedding 扰动在遮蔽下 logits 变化均 **0.0**；
- 极端坍缩（Gate 权重全给 UV）→ `[0.5, 0.5, 0.0]` 精确匹配；
- 全部测试**不依赖零初始化**。

> 本轮只修复干预基础设施，**未执行 C7 的 12 条正式遮蔽条件**。

---

## 2. 语义条件的真实数据来源与冻结头 replay

| 项 | 内容 |
|---|---|
| 来源模型的输入 | `cache/line_c/embeddings/UVSPEC15/UVVIS/<run>/{train,val}.npy`（**未标准化** FP32 原始 256 维 UV Embedding） |
| 冻结头 | `runs/EXP-UVVIS-003-UVSPEC15-*/best_model.pt` 的 `feature_head.weight/bias`（15×256 / 15） |
| 语义构造 | `s_raw = sigmoid(FrozenHead15(raw_z_UV))`，**先算冻结头预测，再做 Train-only z-score** |
| 形状 | Train `[103853,15]`、Validation `[12981,15]` |
| 冻结头 replay | 3/3 seed 的 Validation 原始语义概率与冻结 UVSPEC15 UV 概率**最大差异 0.0（≤1e-6）** |
| 真值隔离 | 未使用任何 Shared14/UVSPEC15 真值标签、SMILES 或结构信息 |
| 额外冻结参数 | Shared14 使用额外 UV Encoder（extra_frozen_params=1,016,367）；UVSPEC15 复用（0） |

Matched 条件：`R_fixed = default_rng(20261207).normal(size=(15,256))`，SHA256
`6d3026c8…`；先用 torch 在原始 Embedding 上投影，再使用**独立**的 Train-only mean/std。

置换条件：Train/Validation 各自独立置换（`perm_train.npy` / `perm_val.npy`），
合法双射、不跨 split、只置换 semantic 行；`permuted_train` 独立训练，
`permuted_infer` 复用正常 `chem_label_gate` 的同一 checkpoint，仅在 Validation 推断时置换。

---

## 3. 30 个训练 Run 与 6 个干预条件完成情况

| 配置 | Run | 参数量 (L=14/15) | Gate 形状 |
|---|---|---|---|
| `chem_sample_gate` | 6 | 152,081 / 152,210 | `[12981,3]` |
| `chem_label_gate` | 6 | 213,688 / 214,588 | `[12981,L,3]` |
| `chem_label_gate_matched` | 6 | 213,688 / 214,588 | `[12981,L,3]` |
| `chem_label_gate_permuted_train` | 6 | 213,688 / 214,588 | `[12981,L,3]` |
| `label_gate_2m` | 6 | 140,586 / 141,229 | `[12981,L,2]`（无 UV） |
| **`chem_label_gate_permuted_infer`** | **6（干预，非训练）** | 复用 checkpoint | `[12981,L,3]` |

- 36/36 ID 与冻结矩阵精确一致；30 个训练 run 的参数量 30/30 一致；
- 三个 chem-label 变体在**同一 Task/Seed** 下初始化 state_dict 哈希**完全相同**（6/6 组），
  shuffle 序列与超参数一致（`matched_initialization_report.json`）；
- 6 个推断条件的 `source_manifest.json` 记录的 checkpoint SHA256 与对应训练 run 一致；
- 未重复计入训练 Run；干预条件单独标记 `permuted_infer`。

---

## 4. 主模型相对普通 Label Gate 与 Concat MLP 的收益或不足

Macro-AP（三 seed mean ± sample SD）：

| 模型 | Shared14 | UVSPEC15 |
|---|---:|---:|
| best_single | 0.9613 ± 0.0063 | 0.9557 ± 0.0005 |
| **chem_label_gate** | **0.9812 ± 0.0045** | **0.9623 ± 0.0059** |
| chem_label_gate_matched | 0.9805 ± 0.0058 | 0.9637 ± 0.0034 |
| chem_label_gate_permuted_train | 0.9796 ± 0.0078 | 0.9630 ± 0.0008 |
| chem_sample_gate | 0.9755 ± 0.0019 | 0.9678 ± 0.0064 |
| label_gate_2m | 0.9748 ± 0.0013 | 0.9612 ± 0.0039 |
| 普通 label_gate（C4） | 0.9801 ± 0.0058 | 0.9658 ± 0.0013 |
| C2 concat MLP 3m | 0.9838 ± 0.0039 | 0.9807 ± 0.0013 |

配对差（共用 draw）：

| Task | 对照 | Δ̄ | 95% CI |
|---|---|---:|---|
| Shared14 | chem_label_gate − label_gate | +0.0011 | [−0.0011, +0.0117] |
| Shared14 | chem_label_gate − concat_mlp_3m | **−0.0026** | [−0.0044, −0.0018] |
| UVSPEC15 | chem_label_gate − label_gate | **−0.0035** | [−0.0061, −0.0009] |
| UVSPEC15 | chem_label_gate − concat_mlp_3m | **−0.0184** | [−0.0248, −0.0104] |
| Shared14 | chem_sample_gate − sample_gate | **+0.0050** | [+0.0028, +0.0092] |
| UVSPEC15 | chem_sample_gate − sample_gate | −0.0005 | [−0.0014, +0.0006] |
| Shared14 | chem_label_gate − chem_sample_gate | +0.0057 | [−0.0013, +0.0102] |
| UVSPEC15 | chem_label_gate − chem_sample_gate | **−0.0055** | [−0.0083, −0.0016] |

**结论**：化学语义条件没有让主模型超过普通 label_gate（Shared14 持平、UVSPEC15 略差），
也没有超过 C2 的 concat MLP（两个 Task 均更低，CI 不含 0）。
`chem_sample_gate` 相对普通 `sample_gate` 在 Shared14 有 +0.0050 的正向差异，
但 UVSPEC15 无差异，跨任务不一致。

---

## 5. HC4 三项完整对照（Family 3，全部报告）

| Task | 对照 | Δ̄ | 95% CI | 解释 |
|---|---|---:|---|---|
| Shared14 | chem_label_gate − matched | +0.0007 | [−0.0007, +0.0025] | 无语义特异性 |
| Shared14 | chem_label_gate − permuted_infer | **+0.0017** | [+0.0002, +0.0029] | 依赖语义行对应关系 |
| Shared14 | chem_label_gate − permuted_train | +0.0015 | [−0.0002, +0.0038] | 与打乱训练无差异 |
| UVSPEC15 | chem_label_gate − matched | −0.0014 | [−0.0036, +0.0009] | 无语义特异性 |
| UVSPEC15 | chem_label_gate − permuted_infer | **+0.0016** | [+0.0009, +0.0027] | 依赖语义行对应关系 |
| UVSPEC15 | chem_label_gate − permuted_train | −0.0007 | [−0.0026, +0.0017] | 与打乱训练无差异 |

**判读**：模型**确实使用了语义条件**（推断期打乱语义行会稳定降分，2/2 Task CI 不含 0），
但**没有证据表明"真实化学语义"优于等维随机投影**（vs matched 的 CI 均跨 0），
也没有优于"训练时就把语义打乱"（vs permuted_train 的 CI 均跨 0）。
因此 **HC4 未获得支持**；推断置换只能证明"语义条件被使用"，不能证明"化学语义更优"。

---

## 6. 语义条件是否减少或加剧门控坍缩

坍缩定义：max weight > 0.99；label 系列以**样本–标签对**为单位，sample 系列以**样本**为单位。

| 模型 | Shared14 | UVSPEC15 |
|---|---:|---:|
| 普通 label_gate（C4） | 47.74% | 67.97% |
| **chem_label_gate** | **43.23%** | **70.21%** |
| chem_label_gate_matched | 46.19% | 65.26% |
| chem_label_gate_permuted_train | 30.23% | 59.38% |
| label_gate_2m | 42.27% | 78.87% |
| 普通 sample_gate（C3） | 34.62%（三 seed 平均） | 34.35% |
| chem_sample_gate | 1.02% | 46.34% |

- Shared14：`chem_label_gate` 的坍缩略低于普通 label_gate（43.2% vs 47.7%），但**低于 permuted_train（30.2%）**——
  真正的语义条件反而比打乱的语义更容易坍缩；
- UVSPEC15：`chem_label_gate` 坍缩**高于**普通 label_gate（70.2% vs 68.0%）；
- `label_gate_2m`（无 UV）在 UVSPEC15 坍缩最高（78.9%），说明坍缩并非 UV 语义造成；
- **不能以熵升高或坍缩下降宣称"门控改善"**；这些是描述性差异。

---

## 7. 权重与化学结构关联（描述性）

- `chem_label_gate` 的逐标签平均权重、逐标签 AP、标签流行度已导出
  （`gate_label_associations.csv`），仅作描述性关联，不做因果解释；
- `chem_label_gate` UV 平均权重在 Shared14 约 0.0–0.1 量级，UVSPEC15 更高；
- 正例/负例与 TP/TN/FP/FN 分层权重见 `gate_diagnostics.json`；
- 推断置换后 Gate 平均绝对变化约 0.009–0.015（最大 0.70），
  说明打乱语义会改变部分样本的模态选择，但整体路由结构保持；
- **权重是学习到的路由系数**，不等同因果贡献、置信度或 XAI 归因；
  HC5 仍为描述性分析，正式遮蔽证据留待 C7。

---

## 8. HC6 三项效应及 NOT_APPLICABLE 边界

| Task | 效应 | 点估计 | 95% CI |
|---|---|---:|---|
| Shared14 | delta_concat = concat3m − concat2m | +0.0029 | [+0.0009, +0.0055] |
| Shared14 | delta_chem = chem_label_gate − label_gate_2m | +0.0055 | [+0.0004, +0.0107] |
| Shared14 | delta_mitigation = delta_chem − delta_concat | +0.0026 | [−0.0009, +0.0061] |
| UVSPEC15 | delta_concat | +0.0037 | [+0.0021, +0.0057] |
| UVSPEC15 | delta_chem | +0.0010 | [−0.0023, +0.0043] |
| UVSPEC15 | delta_mitigation | −0.0027 | [−0.0066, +0.0011] |

**HC6 触发条件不成立**：两个 Task 的 `delta_concat` 均为正（加入 UV 提升 concat 性能），
不存在"UV 负迁移"前提，故 **HC6 记为 NOT_APPLICABLE**；按要求仍完整报告三个效应量及 CI，
且不据此宣称"化学语义缓解了负迁移"。

---

## 9. 实际资源、耗时、WARN

| 项 | 实测 |
|---|---|
| C5 训练 | 30 run，**2,149.2 s**（均值 71.6 s，25.0–137.5 s） |
| 语义缓存构建 | 3 seed ×（103853+12981）前向 + z-score，约 2 分钟 |
| 推断置换 | 6 条件，约 1 分钟 |
| Bootstrap | 2,000 × 2 Task × 13 对照 + Family 4 复合，共用 draw matrix |
| 条件缓存 | `cache/line_c/conditions/`（semantic / matched / perm / R_fixed） |
| GPU | 融合头 < 60 MB；瓶颈为 CPU memmap + z-score |

**WARN**

1. **语义条件未带来收益**：vs matched / permuted_train 的 CI 均跨 0，HC4 未获支持；
2. **坍缩严重**：chem_label_gate 在 UVSPEC15 的样本–标签对坍缩达 70.2%；
3. **Bootstrap 有效重复**：Shared14 1,963/2,000（98.15%），UVSPEC15 2,000/2,000；
4. **容量不匹配**：chem_label_gate（21.4 万）vs label_gate_2m（14.1 万）vs concat MLP（40.1 万），
   模型间差异不能完全归因于语义条件；
5. **C3/C4 报告勘误**（`runs/LINE-C-C5-PRE/c3_c4_errata.md`）：新增阈值数应为 348（非 1044）；
   sample gate 坍缩需按三 seed 平均报告；label gate 统计单位为样本–标签对；
6. **C2-R1 逐标签效应量**：C3/C4 的 `bootstrap_effects.npz` 中 per_label 仅 [1,L]，
   已在 `runs/LINE-C-C5-PRE/c3c4_per_label_bootstrap*` 重算为 [B,L] + 有效标记。

---

## 10. 是否具备 C6 放行条件

**具备（等待人工批准，本轮不启动 C6）。**

- C5-pre 14/14、C5 15/15 严格检查通过；
- 36/36 ID 与冻结矩阵一致；30 训练产物哈希、参数量、Gate 形状与归一化全部通过；
- 6 个干预条件复用同一 checkpoint（SHA256 核验）；
- 语义缓存来源、冻结头 replay、置换双射、随机投影 SHA256 均已登记；
- 历史资产（C1、C2、C2-R1、C3、C4、C5-PRE）未被修改；
- 文档按 §19 更新（CHANGELOG 仅末尾追加，前缀校验通过）。

**放行建议**：人工复核"HC4 未获支持、HC6 NOT_APPLICABLE"的表述与坍缩诊断后，
批准启动 C6（UV 专属辅助监督）。

---

## 11. 产物清单

- `runs/LINE-C-C5-PRE/`：`c5_pre_acceptance.json`、`condition_cache_inventory.csv`、
  `semantic_replay_report.json`、`permutation_manifest.json`、
  `random_projection_manifest.json`、`matched_initialization_report.json`、
  `mask_regression_report.json`、`c3_c4_errata.md`、`diagnostic_index.npy`、
  `c3c4_per_label_bootstrap.json` / `.npz`、`regression/`。
- `runs/LINE-C-C5/`：30 个训练 run 目录 + 6 个 `conditions/<eid>/` + `code_snapshot/`。
- `runs/LINE-C-C5-ANALYSIS/`：`experiment_inventory.csv`、`validation_metrics.csv`、
  `seed_summary.csv`、`paired_deltas.csv`、`per_label_metrics.csv`、
  `bootstrap_report.json`、`bootstrap_effects.npz`、`gate_statistics.csv`、
  `gate_label_associations.csv`、`gate_diagnostics.json`、`sensitivity_analysis.csv`、
  `code_provenance.json`、`acceptance.json`、`thresholds/`。
