# Line C 正式冻结前补正清单（final_errata）

> 版本：`line-c-v1.0`（正式冻结版）
> 日期：2026-12-08（Asia/Shanghai）
> 上游：Draft.2（`runs/LINE-C-C0-PROTOCOL-R2/`，不可变）→ FINAL（`runs/LINE-C-C0-PROTOCOL-FINAL/`）
> 本清单逐项登记本轮**人工批准范围内**的修改；未列入的差异视为缺陷。

---

## E1. C6 `aux_dualhead_chem_label` 丢失化学语义输入（硬性修复）

### 问题

Draft.2 的矩阵生成脚本把"化学语义条件"与"额外 Encoder"的登记限定在 `phase == "C5"`，
并对所有 C6 行写入 `aux_semantic_source = "none(labels_only_as_loss_target)"`。
结果：12 条 `aux_dualhead_chem_label` 记录错误地显示为无化学语义输入、无额外 Encoder、
`gate_output_shape = none`、`softmax_dim = n/a`。

### 修改

| 字段 | 修正后（Shared14 主任务） | 修正后（UVSPEC15 主任务） |
|---|---|---|
| `aux_encoder_source` | `uvspec15_uvvis` | `backbone_uvvis(uvspec15)` |
| `aux_semantic_source` | `uvspec15_head_probs` | `uvspec15_head_probs` |
| `aux_feature_transform` | `sigmoid_of_frozen_15label_head` | `sigmoid_of_frozen_15label_head` |
| `extra_frozen_params` | **1,016,367** | 0 |
| `gate_output_shape` / `softmax_dim` | `B x L x 3` / `dim=2 (modality)` | `B x L x 3` / `dim=2 (modality)` |
| `aux_task`（**损失目标**，独立字段） | `uvspec15` | `shared14` |

- 化学语义输入（路由条件）与辅助监督目标（真实标签）**分属两个字段**，未合并；
- `aux_dualhead_concat` **不**使用化学语义条件：`aux_encoder_source=none`、`aux_semantic_source=none`；
- λ=0 与 λ>0 的架构、输入、初始化政策完全一致，仅辅助损失系数不同。

### 影响范围

- 12 条 `AUX_DUALHEAD_CHEM_LABEL` 行的 6 个字段；
- 24 条 `AUX_DUALHEAD_CONCAT` 行的 `aux_semantic_source` 由 `none(labels_only_as_loss_target)` 改为 `none`
  （原值把"监督目标"写进了"语义来源"字段，属同一处字段误用，一并清理）；
- **实验 ID、行数、训练型/评估型数量均未变化**（192 / 144 / 48）。

### 证据

- `experiment_matrix.csv` 中 `aux_dualhead_chem_label` 行；
- 预检 `PF-25`（C6 与 C5 语义输入一致性）与 `PF-28`（语义输入 vs 监督目标分离）；
- 负向测试 `c6_missing_semantic_source` 必须 FAIL。

---

## E2. C6 梯度边界与预登记评价

### 修改

- 明确辅助损失**直接更新**：新增辅助头、共享投影层 `P_m`；经 384 维拼接特征 `c`
  **间接影响** Gate 的输入分布；**不直接更新 Gate MLP**，**不改变冻结 Encoder**；
- 保留 384 维拼接特征上的辅助头（不做 512 维改造）；
- 预登记 C6 评价：每个非零 λ 与同架构 λ=0 的逐 Task、逐 Seed 配对效应量 + scaffold bootstrap CI；
- C6 **不新增 HC7**，作为"辅助监督研究问题（C6-AUX）"单独报告。

### 证据

- 协议 §8.2、§8.3；架构规格 §2.10；
- 假设注册 `auxiliary_supervision_question`；
- SAP §5.5b（Family 5）；预检 `PF-31`（C6 评价可解析到实验 ID）。

---

## E3. Generic Attention 架构一致性

### 问题

架构文档的参数量已包含 128→128 输出投影，但前向伪代码遗漏该层；矩阵中的
`gate_output_shape` 也未明确注意力权重的形状。

### 修改

```
tokens [B,M,128] → Q,K,V (128→128 each)
A = softmax(QKᵀ/√128, dim=-1)      # [B,M,M]，Softmax 沿 key 维
u = A V                            # [B,M,128]
v = mean_m u                       # [B,128]
o = W_out v + b_out                # [B,128] 输出投影（128→128）
logits = W o + b                   # [B,L]
```

- 注意力权重形状 `B×M×M`，Softmax `dim=-1`；
- 参数量公式不变（`49,536 + 16,512`），与 `PF-29`/`PF-15` 一致；
- C2 前的 CPU 实例化验收必须核对实际形状与参数量。

### 证据

- 架构规格 §2.3、§4 速查表；预检 `PF-29`。

---

## E4. 语义条件的标准化与随机/置换规则

### 修改

| 用途 | Embedding 版本 | 统计量 |
|---|---|---|
| 冻结分类头 / Head Replay | **原始 FP32** | 无 |
| 新增融合头 | **Train-only z-score** | 仅 Train |
| 语义条件 `s` | `sigmoid(frozen_head(raw_z_UV))` 后再 z-score | 仅 Train 的 `s` |
| matched 条件 | `e @ R.T`（原始 256 维）后再 z-score | 仅 Train 的 matched |

- 随机投影矩阵 `R ∈ R^{15×256}`：`default_rng(20261207)`，只生成一次并缓存 + 记录 SHA256；
- 置换索引按 split **分别**生成（`perm_train.npy` / `perm_val.npy`），**禁止跨 split**；
- `permuted_train` 在训练与评估使用**同一固定映射**。

### 证据

- 架构规格 §3.1、§3.2；协议 §6；C1 清单 M7；
- 负向测试 `overwrite_standardized_cache`（若有）/ 人工复核。

---

## E5. 模态遮蔽干预政策

### 修改（固定政策）

1. 被遮蔽模态 `z'_m = 0`（Train-only z-score 后的均值）；
2. `G[:,:,m] = 0`；
3. 剩余模态权重重新归一化（分母为 0 时退化为等权）；
4. **MASK-UVVIS 同步令 `s = 0`**，并确认无其他 UV 通路（含 matched 与 UV 投影）；
5. 不重新训练、不重新校准阈值；
6. 结论表述为"推断期遮蔽下的性能"，**不得**称为因果贡献或缺失模态训练结果。

### 证据

- 协议 §9.5、架构规格 §10；
- 预检 `PF-30`（UV 遮蔽必须覆盖语义分支）；
- 矩阵中 `LC-C7-MASK-*` 诊断行。

---

## E6. HC6 触发条件与敏感性分析

### 修改

- **触发条件（预登记）**：同 Task 下 `concat_mlp_3m − concat_mlp_2m` 的**平均效应为负**；
- 未触发 → HC6 = `NOT_APPLICABLE`，但 `delta_concat` / `delta_chem` / `delta_mitigation`
  **仍全部报告**；
- Shared14 的低支持度敏感性分析**固定排除 `nitro`**，不依据 Test 支持度重新选标签；
- 固定全集 Macro-AP 仍为主指标。

### 证据

- 假设注册 HC6 `decision_rule`；SAP §1.3、§5.5；协议 §9。

---

## E7. 预算与矩阵差异

| 项 | Draft.2 | FINAL | 变化 |
|---|---:|---:|---|
| 矩阵条目 | 192 | 192 | 0 |
| 训练型 | 144 | 144 | 0 |
| 仅评估/干预 | 48 | 48 | 0 |
| 实验 ID 集合 | — | — | **完全相同** |

逐行比对：**42 行发生变化**——
- **36 行**落在 C6（12 条 chem + 24 条 concat）：`aux_semantic_source` / `aux_encoder_source` /
  `aux_feature_transform` / `extra_frozen_params` / `gate_output_shape` / `softmax_dim`；
- **6 行**落在 `generic_attention`：`gate_output_shape` 由 `B x 3 (attention weights)` 改为
  `B x M x M`，`softmax_dim` 由 `dim=1 (modality tokens)` 改为 `dim=-1 (key dimension)`。

**未新增架构、未新增训练 run；实验 ID 集合与行数完全不变。**

---

## E8. 版本与状态

| 项 | Draft.2 | FINAL |
|---|---|---|
| 版本 | `line-c-v1.0-draft.2` | `line-c-v1.0` |
| 状态 | `CANDIDATE_NOT_FROZEN` | **`FROZEN`**（见 `FREEZE.json`） |
| 批准记录 | 无 | `FREEZE.json → approval`（不伪造姓名） |

**历史产物保持不可变**：C0-A（R0）、C0-A-R1、Draft.1、Draft.2 全部文件哈希由
`experiment_dependency_registry.json` 登记并在预检 `PF-34` 中复核。
