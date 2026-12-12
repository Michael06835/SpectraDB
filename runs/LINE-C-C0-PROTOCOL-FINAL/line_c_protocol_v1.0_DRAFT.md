# Line C 实验协议 v1.0（正式冻结版）

> **状态：`FROZEN`**（冻结记录见同目录 `FREEZE.json`）
> 本文件是 Line C 的正式协议 `line-c-v1.0`，取代 draft.2（`runs/LINE-C-C0-PROTOCOL-R2/`，保持不可变）。
> 本轮补正清单见 `final_errata.md`；批准来源与验收条件见 `FREEZE.json`。
>
> - 版本：`line-c-v1.0`
> - 日期：2026-12-07（Asia/Shanghai）
> - 矩阵：`experiment_matrix.csv`（**192 条**：训练型 **144**、仅评估/干预 48）
> - 架构规格：`architecture_specification.md`
> - 假设：`hypothesis_registry.json`；统计：`statistical_analysis_plan.md`
> - C1 门禁：`c1_acceptance_checklist.md`
> - 差异说明：`draft1_to_draft2_diff.md`；依赖链：`experiment_dependency_registry.json`
> - 资产：`asset_resolution_report.md`；C0-A 补正：`c0_a_correction_report.md`
> - 补正：`final_errata.md`；预检：`protocol_preflight.json`；冻结：`FREEZE.json`

---

## 0. 相对 draft.1 的核心修订

| # | draft.1 的问题 | draft.2 的处理 |
|---|---|---|
| 1 | C5 `chem_gate` 只输出 3 维 sample-wise 权重，**未实现"样本 × 结构标签"双重依赖** | 主模型改为 **`chem_label_gate`**：门控 `[B,L,3]`，逐标签融合特征 `[B,L,128]`，逐标签线性头 |
| 2 | 旧 `chem_gate` 被当作主模型 | 更名 `chem_sample_gate`，仅作**权重粒度对照** |
| 3 | C5 公平对照不完整 | 增加 5 类对照：generic label gate / chem label gate / matched 非语义 / **训练置换** / **推断置换** |
| 4 | matched 与 chem 可能共用同一语义输入 | 强制 matched 使用**同一 Encoder 的 256 维嵌入 + 固定随机投影（seed 20261207）+ Train z-score**，与语义头严格区分 |
| 5 | C6 辅助任务与主任务相同（UVSPEC15+UVSPEC15） | 强制**相反任务**：Shared14→UVSPEC15、UVSPEC15→Shared14；λ=0 使用**同架构双头** |
| 6 | HC6 无双模态对照，无法计算缓解量 | 增加 `label_gate_2m`（IR+Raman，无任何 UV 信息），定义 `delta_mitigation` |
| 7 | 参数量公式错误（C5 按 783 维、Attention 按 768、aux 头未分 14/15、额外 Encoder 含 buffer） | 全部重算，见 `architecture_specification.md` §5 |
| 8 | Macro-AP 的 undefined 处理会动态改变分母 | 固定标签全集；整次重复标记 undefined；共享有效重复集合 |
| 9 | C1 把行重复/零方差直接判 FAIL、容量硬门禁错误 | 降级为 WARN 并调查；容量按 `shape×itemsize` 逐文件核验 |
| 10 | TEST-03 硬编码 PASS、预检存在关键词式假 PASS | 语义更正 + 预检重写 + 负向合成测试 |
| 11 | **C6 `aux_dualhead_chem_label` 丢失化学语义输入登记** | 完整继承同 Task/Seed 的 `chem_label_gate` 语义分支；`extra_frozen_params` 正确记账（见 §8.1） |
| 12 | **Generic Attention 前向伪代码缺输出投影** | 补 `W_out`；权重形状 `B×M×M`，Softmax `dim=-1` |
| 13 | 语义条件与融合输入的标准化未分离 | 原始 Embedding 供冻结头；Train-only z-score 供融合头（见 §6 与架构规格 §3.1） |
| 14 | 模态遮蔽政策未规定 | 零值替换 + 门控屏蔽 + 重新归一化；MASK-UV 同步屏蔽语义分支（见 §9.5） |

---

## 1. 文档性质与两次冻结

| 冻结 | 时点 | 冻结对象 |
|---|---|---|
| **协议冻结** | C0-B（本文件） | 问题、矩阵、选择规则、统计口径、Test 纪律 |
| **模型冻结** | C7 结束 | 最终模型权重、超参数、阈值、代码、评估清单 |

C0-B 冻结后，除**经批准的协议修订**（独立文件 + 修订号 + 数值证据）外，不得更改矩阵、主指标、best_single、bootstrap 口径与 Test 导出次数。

**不是盲法确认性实验**：QM9S Test 已在 Line B 之前打开（`test_access_log.json` 18 条，`blind_test_claim=false`）。Line C 的 Test 结论一律为 exploratory/post-hoc。

---

## 2. 研究问题与假设

### 2.1 总问题

1. 融合能否超越 **best_single**（而非只超越最弱模态）？
2. 加入 UV-Vis 是**增量价值**还是**负迁移**？
3. **样本 × 标签**双重依赖的动态权重是否优于固定/样本级/concat？
4. **化学语义表示**是否提供超出普通门控的独立贡献？
5. 权重能否形成与化学证据一致、可解释的**证据分工**？

### 2.2 假设与两阶段判定

| ID | 假设 | 主对照 | 判定时点 |
|---|---|---|---|
| **HC1** | 融合优于 best_single | 各融合模型 − best_single | C7 Validation 暂定；C8 Test 探索性最终 |
| **HC2** | UV 的增量或负迁移 | `*_3m − *_2m`（concat linear/MLP、probavg） | 同上 |
| **HC3** | 动态门控优于固定融合 | `sample_gate − static_weight`、`label_gate − sample_gate`、`sample_gate − capacity_matched_mlp` | 同上 |
| **HC4** | 化学语义的独立贡献 | `chem_label_gate − chem_label_gate_matched`、`chem_label_gate − permuted_infer`、`chem_label_gate − permuted_train` | 同上 |
| **HC5** | 权重形成可解释证据分工 | gate 与真实标签的相关性 + 模态遮蔽干预 | 描述性，不作门槛 |
| **HC6** | 化学路由缓解弱模态负迁移 | `delta_mitigation = delta_chem − delta_concat` | **条件性**：仅当 HC2 在相应配置观察到负迁移方向 |

**判定语义（draft.2 明确）**：

- CI **跨 0 = 证据不足**，不是自动证伪；
- C7 只给出 **Validation 暂定结论**（`PROVISIONAL_*`）；
- C8 才给出 **Test 探索性最终结论**（`EXPLORATORY_*`）；
- **Validation 与 Test 的效应量与 CI 不得混用**，不得并列成"合并证据"。

完整规则见 `hypothesis_registry.json`。

---

## 3. 数据政策

| 项 | 值 |
|---|---|
| 唯一主划分 | `processed/qm9s/prepared/multimodal_complete_scaffold_split.npz` |
| Train / Validation / Test | 103,853 / 12,981 / 12,981 |
| SHA256 | `4d37d902…ddc7bb` |
| 标签 | Shared14 `(129817,14)` uint8；UVSPEC15 `(129817,15)` float32 |
| 内部校准划分 | **当前不设**；如需 Stacking，须另行协议定义 scaffold-aware OOF |

- 所有单/双/三模态对照使用**同一行集合**；不重新划分；
- 低支持度：`nitro` val 11 / train 104，逐标签结论必须带 support，不得单独驱动结论；
- 已知缺口：原始 prepared manifest 缺失（用替代文件 `40d5f029…`）、结构库主表缺失（C7 前必须解决）。

---

## 4. 模型政策

### 4.1 Encoder 池

Line B 的 18 个冻结 checkpoint（2 Task × 3 模态 × 3 seeds = 42/123/2026）。

| Task | 主干 Encoder 家族 | 额外 Encoder |
|---|---|---|
| Shared14 | `EXP-{IR,RAMAN,UVVIS}-001-*` | C5 化学分支：`EXP-UVVIS-003-*`（1 个，冻结） |
| UVSPEC15 | `EXP-{IR,RAMAN,UVVIS}-003-*` | 无（语义条件复用主干 UV） |

### 4.2 冻结方式

`eval()` + `requires_grad_(False)` + `inference_mode()` + FP32 + 原始逐谱 `max(abs)` 归一化；**不重估 BN**；**不平均不同 seed 的 Embedding**；同 seed 三模态配对融合。

### 4.3 跨 Task 与额外 Encoder 记账（强制字段）

每条实验必须登记：

`encoder_source`、`aux_encoder_source`、`aux_semantic_source`、`aux_feature_transform`、
`shuffle_stage`、`shuffle_seed`、`extra_frozen_params`、`frozen_backbone_params`、`trainable_params`。

**禁止**：C2–C4 无控跨 Task；**禁止** chem 与 matched 使用未区分的相同语义输入。

---

## 5. Embedding 缓存与标准化

- 18 个模型全部缓存 **Train + Validation**（不建 Test 缓存）；
- 目录 `cache/line_c/embeddings/{Task}/{Modality}/{Run}/`：`train.npy`、`val.npy`、`row_index_*.npy`、`manifest.json`；
- FP32、mmap（`open_memmap` 写 / `mmap_mode="r"` 读）；
- 标准化统计量**只用 Train** 拟合；
- **零方差维度**（`std < 1e-8`）：`scale = 1`，记录数量与索引；**>1% 记为 WARN 并调查**（不自动判为缓存异常）；
- **行重复**：登记 WARN，调查表征坍缩 / 索引错误 / 提取错误；**真正的索引重复、错位、非有限值、replay 不一致仍为硬 FAIL**；
- 理论容量：`18 × 116,834 × 256 × 4 = 2,153,484,288 bytes`（2.153 GB / 2.006 GiB），按 `shape × itemsize` 逐文件核验，**不设 ±1% 总量硬门禁**。

---

## 6. 融合架构

> 标准化分层（强制）：**冻结分类头与 Head Replay 使用原始 FP32 Embedding**；
> **新增融合头使用 Train-only z-score 版 Embedding**；化学语义条件与 matched 条件
> 各自使用独立的 Train-only 统计量。详见 `architecture_specification.md` §3.1。
> Generic Attention 的 Q/K/V 为 128 维 token，注意力权重 `B×M×M`，Softmax `dim=-1`，
> 之后接 128→128 输出投影。

完整张量形状、Softmax 维度、逐架构参数量见 **`architecture_specification.md`**。摘要：

| 架构 | 门控 | Softmax | 可训练参数 (L=14 / 15) |
|---|---|---|---|
| `static_weight` | `[M]` | 唯一维 | 100,497 / 100,626 |
| `sample_gate` | `[B,M]` | dim=1 | 150,161 / 150,290 |
| `label_gate` | `[B,L,M]` | dim=2 | 209,848 / 210,748 |
| `chem_sample_gate` | `[B,M]` | dim=1 | 152,081 / 152,210 |
| **`chem_label_gate`（主）** | **`[B,L,M]`** | **dim=2** | **213,688 / 214,588** |
| `label_gate_2m` | `[B,L,2]` | dim=2 | 140,586 / 141,229 |
| `generic_attention` | `[B,M,M]` | key 维 | 166,542 / 166,671 |

**主模型 `chem_label_gate`**：

```
z_m → P_m(256→128) → z'_m
c = [z'_IR ; z'_R ; z'_UV]         (384)
s = 15 维化学语义条件             (no_grad)
G = softmax(MLP([c;s])(399→256→3L).view(B,L,3), dim=2)
h_{b,l} = Σ_m G_{b,l,m} z'_{m,b}   → [B,L,128]
logit_{b,l} = w_l·h_{b,l} + b_l    → [B,L]
```

---

## 7. C5 公平对照（5 类，全部必须存在）

| # | 实验 | 角色 | 条件来源 |
|---|---|---|---|
| 1 | `label_gate` | Generic Label-wise Gate（无化学语义） | `c`（384） |
| 2 | **`chem_label_gate`** | Chemistry-aware Label-wise Gate | `[c ; s_semantic]`（399） |
| 3 | `chem_label_gate_matched` | 同额外 Encoder、同输入维、同容量的**非语义** Gate | `[c ; s_matched]`（399） |
| 4 | `chem_label_gate_permuted_train` | **训练期**语义置换的独立训练对照 | 置换映射固定，训练与评估共用 |
| 5 | `chem_label_gate_permuted_infer` | **推断期**语义置换的干预对照（不新训） | 复用 #2 权重，仅推断置换 |

### 7.1 matched 条件构造（非语义）

```
e = FrozenEncoder_aux(x_UV)                    # [B,256]
R = rng(20261207).normal(size=(15,256))        # 固定，缓存
s_matched = zscore_train(e @ R.T)              # [B,15]
```

- 与 semantic **共用同一个 Encoder**（Shared14：`EXP-UVVIS-003-*`；UVSPEC15：主干 UV）；
- 因此二者携带的**光谱信息相同**，唯一差异是"这 15 维是否承载标签语义"；
- `R` 只生成一次，SHA256 写入 manifest，**不得**根据结果重选。

### 7.2 置换规则

- 在**各自 split 内**对行索引做固定置换（`shuffle_seed = 20261207`），**禁止跨 split**；
- `permuted_train`：训练与评估使用**同一固定映射**（模型在其训练条件下被评估）；
- `permuted_infer`：模型正常训练，仅评估时置换；用于**输入条件依赖性**的干预证据；
- **不得**用推断置换单独宣称"化学语义优越"（它只检验"gate 是否真的用了 s"）。

### 7.3 UVSPEC15 的语义归属

UVSPEC15 任务中，语义条件由**已参与融合的同一个 UV Encoder**计算，因此：

> 新增的是**显式化学语义表示与归纳偏置**，不是新的独立光谱信息。

该情形下 `chem_label_gate − matched` 只能解释为"语义空间被显式化"的效应。

---

## 8. C6 辅助监督

| 主任务 | 辅助任务 | 辅助头 | 参数 |
|---|---|---|---|
| Shared14 (14) | **UVSPEC15 (15)** | 512→15 / 384→15 | 7,695 / 5,775 |
| UVSPEC15 (15) | **Shared14 (14)** | 512→14 / 384→14 | 7,182 / 5,390 |

- **禁止** UVSPEC15 + UVSPEC15_aux 被当作跨任务辅助监督；
- 辅助标签**只作为损失目标**，绝不进入门控输入；
- 三种"标签用途"必须分开登记：
  1. 化学语义**预测**作为模型输入（C5 的 `aux_semantic_source`）；
  2. 真实结构标签作为**辅助监督目标**（C6 的 `aux_task`）；
  3. 冻结教师预测作为**蒸馏目标**（当前不启用，留待扩展协议）。
- **λ=0 对照**：使用完全相同的双头架构（同 trunk、同辅助头、同初始化），仅 `λ=0`；
- 保留 `concat` 多任务版本作为"隔离辅助监督机制"的对照；
- **新增** `chem_label_gate + aux`（λ=0 与 λ=0.3），使"动态化学路由 + 专属辅助监督"可被同时检验；
- 主线**仍冻结原始 Encoder**；辅助损失只更新新增模块，**不得**宣称改变了冻结 CNN 的表征。

### 8.1 化学语义输入的继承（正式冻结版修正）

`aux_dualhead_chem_label` 是"chem_label_gate 主干 + 辅助头"，必须**完整继承**
同 Task、同 Seed 的 `chem_label_gate` 化学语义输入：

| 项 | Shared14 主任务 | UVSPEC15 主任务 |
|---|---|---|
| `aux_encoder_source` | `uvspec15_uvvis` | `backbone_uvvis(uvspec15)` |
| `aux_semantic_source` | `uvspec15_head_probs` | `uvspec15_head_probs` |
| `aux_feature_transform` | `sigmoid_of_frozen_15label_head` | `sigmoid_of_frozen_15label_head` |
| `extra_frozen_params` | 1,016,367 | 0 |
| `gate_output_shape` / `softmax_dim` | `B×L×3` / `dim=2` | `B×L×3` / `dim=2` |
| `aux_task`（**损失目标**） | `uvspec15` | `shared14` |

- **化学语义输入**（路由条件）与**辅助监督目标**（真实标签）是不同字段，
  分别登记在 `aux_semantic_source` 与 `aux_task`，不得合并；
- `aux_dualhead_concat` 不继承语义条件（`aux_encoder_source=none`、`aux_semantic_source=none`）。

### 8.2 梯度边界（必须如实陈述）

| 路径 | 是否被辅助损失更新 |
|---|---|
| 新增辅助头 | **是（直接）** |
| 共享投影层 `P_m` | **是（直接，经 384 维拼接特征 `c`）** |
| Gate MLP | **否（仅经 `c` 间接影响其输入分布）** |
| 冻结 Encoder | **否** |

不得写成"辅助损失训练了 Gate"或"辅助损失改变了 Encoder 表征"。

### 8.3 C6 的评价（预登记）

- 对每个**非零 λ** 与**同架构 λ=0** 做逐 Task、逐 Seed 的配对比较；
  对照实验 ID 可由矩阵解析（`...-L00-...` vs `...-Lpp-...`）；
- 效应量与 scaffold bootstrap CI 按 SAP §5.5b 计算；
- C6 不新增假设编号，作为**辅助监督研究问题**单独成节报告。

---

## 9. HC6 的可检验设计

新增 `label_gate_2m`：与 `chem_label_gate` 同架构（label-wise 门控 + 逐标签头），M=2，**不使用任何 UV 概率或 UV Encoder**。

```
delta_concat = M(concat_mlp_3m) − M(concat_mlp_2m)
delta_chem   = M(chem_label_gate_3m) − M(label_gate_2m)
delta_mitigation = delta_chem − delta_concat
```

- 三者都用 **Validation Macro-AP**（C7 暂定）与 **Test**（C8 探索）分别计算，CI 用配对 scaffold bootstrap；
- **必须在 C7 冻结前**把这些模型与对照确定下来；**不得**在 C8 看到 Test 结果后再决定是否新增训练；
- **触发条件（预登记）**：同 Task 下 `concat_mlp_3m − concat_mlp_2m` 的**平均效应为负**；
  未触发 → 标记 `NOT_APPLICABLE`，**不人为制造负迁移**；
  无论是否触发，`delta_concat`、`delta_chem`、`delta_mitigation` 三者**均完整报告**；
  未触发只影响 HC6 状态，不影响模型是否评价或差值是否报告；
- 同时区分两种陈述：
  - **相对负迁移缓解**：`delta_mitigation > 0`（3 模态相对 2 模态的损失更小）；
  - **实际性能是否恢复**：`chem_label_gate_3m` 是否达到或超过 `label_gate_2m`。
  前者成立不蕴含后者。

---

## 9.5 模态遮蔽干预（推断期）

MASK-IR / MASK-UVVIS 是**推断期干预**，不是缺失模态训练结果。固定政策：

1. 对被遮蔽模态，令 `z'_m = 0`（Train-only z-score 后的均值）；
2. 令 `G[:,:,m] = 0`；
3. 剩余模态权重重新归一化 `G ← G / Σ_{m≠mask} G`，分母为 0 时退化为等权；
4. **MASK-UVVIS 同步屏蔽 15 维语义条件**：令 `s = 0`，并确认无其他 UV 通路；
5. 不重新训练、不重新校准阈值；
6. 结论表述为"推断期遮蔽下的性能"，不得称为因果贡献。

---

## 10. 阶段与门禁

| 阶段 | 内容 | 门禁 |
|---|---|---|
| C0-A | 资产审计（R0）+ 补正（R1） | 完成 |
| C0-B | 协议 draft.1 → draft.2 | **本次人工复核** |
| C1 | Embedding + Head Replay | `c1_acceptance_checklist.md` A1–A11 |
| **C2-pre** | **CPU 架构实例化验收** | 参数量/形状/容量匹配与 `architecture_specification.md` 一致 |
| C2 | 基线 | 三 seed 完整 |
| C3 | Generic 动态融合 | 容量对照 |
| C4 | 标签级粒度 | label_gate 完整 |
| C5 | Chemistry-aware Routing | 5 类对照齐备 |
| C6 | 辅助监督 | λ=0 双头对照 + 反向任务 |
| C7 | 消融 + 机制 + Validation 选模 | **模型冻结** |
| C8 | Test 一次性评价 + Bootstrap + 报告 | 独立验收 |

**C1 之前不得训练；C7 冻结之前不得导出 Test。**

---

## 11. 训练协议与预算

统一超参数：AdamW / lr 1e-3 / wd 1e-4 / bs 512 / max 50 epoch / patience 8 / BCE / Validation Macro-AP 选模。

**预算（draft.2）**：训练型 **144** 个 run。

| 阶段 | 训练型 | 说明 |
|---|---:|---|
| C2 | 42 | 18 单模态重训头 + 24 concat |
| C3 | 18 | static / sample / attention |
| C4 | 6 | generic label gate |
| C5 | 30 | chem_label ×2 Task、matched、permuted_train、chem_sample、label_gate_2m |
| C6 | 36 | concat λ∈{0,0.1,0.3,1.0} + chem λ∈{0,0.3} |
| C7 | 12 | concat_proj + capacity_matched |

仅评估/干预 **48** 条（best_single 6、probavg 24、permuted_infer 6、mask 诊断 12）。
合计矩阵条目 **192**。

超参数预算：每个架构只允许一个预注册小网格（≤3 组），不做架构搜索；每个 (config, task, seed) 只训练一次。

---

## 12. 统计

见 `statistical_analysis_plan.md`。关键变更：

- **固定标签全集**：某次 bootstrap 中主指标出现 undefined 标签 → **整次重复**标记 undefined；
  所有配对模型与 seed **共用同一有效重复集合**；报告 `n_valid/B`；<90% 标记区间不稳定；
- undefined 规则按 AP / AUROC / F1 分别定义；
- **删除 Holm 与一切统计显著性表述**（理由见 SAP §7），统一为探索性效应量 + 区间；
- 跨 seed 估计量：先算各 seed 配对差，再取三 seed 算术平均；所有 bootstrap draw 共享；
- best_single 冻结：Shared14 = IR，UVSPEC15 = Raman（Validation Macro-AP）。

---

## 13. Test 纪律

- C1–C7：**禁止**索引 Test 光谱/标签/概率/性能；
- C8：C7 冻结后**导出一次**，写测试访问日志，之后不得改模型/阈值/分析代码；
- 所有 Test 结论标记 exploratory/post-hoc；
- 确认性验证需真正独立、模态匹配的外部数据；单独 NIST IR 或 API-Raman 不足以证明三模态融合收益。

**访问审计的准确表述**：自登记访问日志只能证明"被登记的访问范围"，**不能**声称是系统级访问监控。

---

## 14. 防泄漏与防覆盖

目录隔离（`runs/LINE-C-*/`）、写前断言不存在、训练前后 checkpoint 哈希、划分隔离、标签隔离（gate 只能用预测概率）、选模隔离（Validation-only）、每阶段 manifest 哈希链。

---

## 15. 风险登记

| ID | 风险 | 处置 |
|---|---|---|
| R1 | Encoder 训练内拟合 → 二级过拟合 | Train/Val/Test 三点报告；容量对照 |
| R2 | Test 已开启 | exploratory 标注；确认性留外部域 |
| R3 | UV 劣势被误读为负迁移 | HC2 只由配对 Δ 判定 |
| R4 | `nitro` val 11 不稳定 | support 必报；bootstrap undefined 处理 |
| R5 | UVSPEC15 的 UV seed 方差大 | 三 seed 配对 |
| R6 | 语义条件来自同一 Encoder（UVSPEC15） | 明确表述为"显式语义表示" |
| R7 | 跨 Task 额外 Encoder 被误当公平 | matched 对照 + 参数量记账 |
| R8 | 阈值 ≠ 概率校准 | 报告分开 |
| R9 | 结构库主表缺失 | C7 前恢复，否则结构子群分析 NOT EXECUTED |
| R10 | 144 run 预算 | 只训一次；C2→C7 顺序推进 |
| R11 | 置换对照被误读为"化学语义优越性" | 仅解释为输入条件依赖性干预 |

---

## 16. 变更记录

| 版本 | 日期 | 变更 |
|---|---|---|
| v1.0-draft.1 | 2026-12-07 | 初稿（150 条矩阵，114 训练） |
| v1.0-draft.2 | 2026-12-07 | 主模型改 `chem_label_gate`；5 类 C5 对照；C6 反向任务与 λ=0 双头；HC6 双模态对照；参数量重算；SAP 与 C1 门禁修订；预检重写 |
| **v1.0** | **2026-12-08** | **正式冻结版**：C6 语义输入继承 + 梯度边界 + 预登记评价；Attention 输出投影；标准化分层；模态遮蔽政策；HC6 触发条件；预算保持 192/144/48 |

**待人工批准项**：见 `FREEZE_CANDIDATE.json → pending_human_decisions`。
