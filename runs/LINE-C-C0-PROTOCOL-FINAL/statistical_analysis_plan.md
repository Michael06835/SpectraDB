# Line C 统计分析计划（SAP v1.0 · 正式冻结版）

> 归属：`line_c_protocol_v1.0_DRAFT.md`（line-c-v1.0）§12。状态：**FROZEN**（见 `FREEZE.json`）。
> 本计划冻结后不得修改；任何修改须走协议修订流程（独立文件 + 修订号 + 数值证据）。

---

## 1. 端点

### 1.1 主端点

**Macro-AP**：对**固定的标签全集**（Shared14 的 14 个 / UVSPEC15 的 15 个）取等权平均。

- 标签全集在协议冻结时写死，**不随评估结果增删**；
- AP 的随机基线 ≈ 该标签的正例率 `prevalence_l`；
- 主表同时报告 `AP_l`、`prevalence_l`、`AP_l − prevalence_l`。

### 1.2 次端点

Micro-F1@0.5、Macro-F1@0.5、Macro-F1@Val-F1、Macro-AUROC、逐标签 AP/F1/support。

### 1.3 敏感性与主表分离

- 主表：全部 14 / 15 标签的 Macro；
- 预登记敏感性（**不得替代主指标**、不得用于选择）：
  - 支持度加权 Macro-AP；
  - **固定排除** `very_low` 标签（`very_low`：`min(val_pos, test_pos) < 30`，当前仅 `nitro`）后的 Macro；
    **Shared14 的敏感性分析固定排除 `nitro`**，不依据 Test 支持度重新选择标签集合。
  - 这两个集合在冻结时写死，不因结果改变。

---

## 2. undefined 处理（draft.2 核心修订）

### 2.1 主指标（Macro-AP）

**固定标签全集 + 整次重复判定**：

1. 一次 bootstrap 重复中，若**任一**标签的 AP 未定义（重采样后该标签全正或全负），
   则该次重复的 **Macro-AP 整次标记为 `undefined`**；
2. **不**动态剔除该标签后重算分母（draft.1 的错误做法）；
3. 所有配对模型、所有 seed 在**同一次重复**上共享同一有效/无效判定；
4. 报告 `n_valid / B`（有效重复数 / 总重复数）；
5. 若 `n_valid / B < 0.90`，该对比的区间**标记为不稳定**，并说明条件性重采样的限制；
6. **不得**用 0/1 填补，**不得**改用不同分母重算主指标。

### 2.2 AUROC

- 一次重复中某标签 AUROC 未定义（全正/全负）→ 该次重复的 **Macro-AUROC 整次 undefined**；
- 与主指标**独立**判定（AP 与 AUROC 的有效集合可以不同）；
- 分别报告各自的 `n_valid/B`。

### 2.3 F1

- F1 在标签全正或全负时仍可定义（除非 TP+FP+FN=0 导致 0/0）；
- 若某标签的 `TP+FP+FN = 0`，该标签 F1 记为 undefined，**Macro-F1 整次 undefined**；
- Micro-F1 在扁平化后通常有定义；若全体为空则整次 undefined。

### 2.4 逐标签表

- 每个标签报告 `n_valid_reps`；`< 0.90 × B` 的标签 CI 标注"不稳定"；
- `nitro` 的任何区间都必须标注"极不稳定"。

---

## 3. Seed 聚合

- Seeds 42 / 123 / 2026，与冻结 Encoder 配对；
- 每个 (config, task, seed) 只训练一次；
- 报告逐 seed 值与 mean ± 样本 SD（n=3，描述性）；
- **跨 seed 估计量固定为**：先在每个 seed 内计算配对差 `Δ_s`，再取三 seed 算术平均
  `Δ̄ = (Δ_42 + Δ_123 + Δ_2026)/3`；
- Bootstrap 的每一次 draw 同时作用于三个 seed（**共享 draw**），CI 针对 `Δ̄`；
- 不得对 seed 做 t 检验，不得把 SD 当作标准误，不得合并 SD 与 CI。

---

## 4. Bootstrap 规格

| 项 | 值 |
|---|---|
| 次数 `B` | **2,000** |
| 重采样单元 | 评估 split 内的 **Bemis–Murcko scaffold** |
| RNG | `numpy.random.default_rng(20261207)` |
| 配对 | 所有模型、所有 seed 共享同一套 scaffold 抽样序列 |
| CI | 95% percentile（2.5% / 97.5%） |
| 记录 | 抽样矩阵 SHA256、每次重复的有效标志、`n_valid/B` |

**CI 的估计量**：在固定模型（固定 seed、固定权重）与固定评估样本下，由 scaffold 抽样带来的不确定性。
它**不是**训练随机性 CI，**不能**替代 seed SD。

---

## 5. best_single 与预登记对照

### 5.1 best_single（冻结）

| Task | best_single | Validation Macro-AP（三 seed 均值） |
|---|---|---|
| Shared14 | **IR** | 0.9613 |
| UVSPEC15 | **Raman** | 0.9557（IR 0.9502，差 0.0057） |

不得因 Test 结果变更；UVSPEC15 上 IR/Raman 是否可分由 C8 报告，但不触发更换。

### 5.2 对照家族（Family 1：融合 vs 基线）

每个 Task 独立：

1. `concat_linear_3m − best_single`
2. `concat_mlp_3m − best_single`
3. `sample_gate − best_single`
4. `label_gate − best_single`
5. **`chem_label_gate − best_single`**
6. `probavg_3m − best_single`
7. `sample_gate − static_weight`
8. `label_gate − sample_gate`

### 5.3 Family 2：UV 增量 / 负迁移

1. `concat_mlp_3m − concat_mlp_2m`
2. `concat_linear_3m − concat_linear_2m`
3. `probavg_3m − probavg_2m`

### 5.4 Family 3：化学语义独立贡献（draft.2 修订）

1. **`chem_label_gate − chem_label_gate_matched`**（同 Encoder、同输入维、同容量的非语义对照）
2. **`chem_label_gate − chem_label_gate_permuted_infer`**（推断期干预）
3. **`chem_label_gate − chem_label_gate_permuted_train`**（训练期置换的独立训练对照）

> Family 3 的三条必须**全部**报告；"所有对照都被超过"才可表述为"化学语义的独立贡献"，
> 只超过一部分记为"部分证据"。

### 5.5 Family 4：HC6 缓解量（条件性）

1. `delta_mitigation = (chem_label_gate_3m − label_gate_2m) − (concat_mlp_3m − concat_mlp_2m)`
2. `chem_label_gate_3m − label_gate_2m`（是否恢复至双模态水平）

**触发条件（预登记）**：同 Task 下 `concat_mlp_3m − concat_mlp_2m` 的平均效应为负。
无论是否触发，`delta_concat`、`delta_chem`、`delta_mitigation` 均完整报告；
未触发只影响 HC6 状态（`NOT_APPLICABLE`），不影响配对差与 CI 的报告。

### 5.5b Family 5：C6 辅助监督（正式冻结版新增）

对每个 Task、每个 Seed，配对比较**同架构**的 λ>0 与 λ=0：

1. `aux_dualhead_concat(L=0.1) − aux_dualhead_concat(L=0)`
2. `aux_dualhead_concat(L=0.3) − aux_dualhead_concat(L=0)`
3. `aux_dualhead_concat(L=1.0) − aux_dualhead_concat(L=0)`
4. `aux_dualhead_chem_label(L=0.3) − aux_dualhead_chem_label(L=0)`

- λ=0 与非零 λ 必须共享 trunk、输入、初始化政策与化学语义条件，仅辅助损失系数不同；
- 效应量按 §3 的跨 seed 估计量计算，CI 用同一 scaffold draw；
- C6 不新增假设编号，作为"辅助监督研究问题"单独成节报告。

### 5.6 探索性对照（不进入任何家族）

其他单模态对照、`concat_proj`、`capacity_matched_mlp`、`chem_sample_gate`、C6 各 λ、模态遮蔽诊断。

---

## 6. 多重比较：**不做事后显著性校正**

### 6.1 决定

draft.2 **删除 Holm 校正与一切"显著 / 显著优于 / p 值"表述**。

### 6.2 理由

1. Test 已开启，任何形式化检验都无法恢复确认性地位；
2. n=3 seeds 的抽样分布不足以支撑渐近检验；
3. 预登记家族内若做族错误率校正，需要构造中心化配对 bootstrap 零假设、有限重复修正与零分布假设，这些在探索性框架下容易被误读为确认性推断；
4. Line B 的既有立场是"所有 p 值只作探索性排序，不作确认性推断"。

### 6.3 替代做法

- 全家族**逐条报告**点估计、95% CI、`n_valid/B`；
- 明确声明：**未做族错误率控制**，因此不应从"多数 CI 排除 0"推出族级结论；
- 若未来需要正式检验，必须另立协议修订，完整定义零假设构造（中心化配对 bootstrap）、
  双侧定义、有限重复修正 `p=(1+#{|Δ*−Δ̄|≥|Δ̄|})/(B+1)`、校正家族范围与联合解释，并经人工批准。

---

## 7. 判定语义（HC1–HC6）

| 观察 | C7（Validation，暂定） | C8（Test，探索性最终） |
|---|---|---|
| Δ̄ > 0 且 CI 下界 > 0 | `PROVISIONAL_SUPPORTED` | `EXPLORATORY_SUPPORTED` |
| Δ̄ > 0 但 CI 跨 0 | `PROVISIONAL_INSUFFICIENT` | `EXPLORATORY_INSUFFICIENT` |
| Δ̄ ≤ 0 且 CI 上界 < 0 | `PROVISIONAL_NOT_SUPPORTED` | `EXPLORATORY_NOT_SUPPORTED` |
| Δ̄ ≤ 0 但 CI 跨 0 | `PROVISIONAL_INSUFFICIENT` | `EXPLORATORY_INSUFFICIENT` |

- **CI 跨 0 表示证据不足，不是自动证伪**；
- Validation 与 Test 的效应量与 CI **分别报告、不得混用**、不得拼成"合并证据"；
- 性能未提升是合法结果，不构成工程失败。

---

## 8. 阈值与概率

- 主 F1 政策：固定 0.5；
- 次 F1 政策：逐模型、逐标签在 Validation 上最大化 F1；
- **阈值优化 ≠ 概率校准**：前者改决策边界，后者改概率可靠性；两者分开陈述；
- 校准（若做）只拟合 Validation；禁止用 Test 调阈值或校准参数。

---

## 9. 报告表（预登记）

| 表 | 内容 | 层级 |
|---|---|---|
| T1 | 各模型 Validation 指标（逐 seed + mean±SD） | 主 |
| T2 | Family 1 配对 Δ + CI + `n_valid/B` | 主 |
| T3 | Family 2（UV 增量/负迁移） | 主 |
| T4 | Family 3（化学语义三对照） | 主 |
| T5 | Family 4（HC6 缓解量，条件性） | 主（条件） |
| T6 | 逐标签 AP/F1/support/CI/`n_valid_reps` | 次 |
| T7 | Train / Validation / Test 三点性能 | 必报 |
| T8 | 参数量与容量对照 | 必报 |
| T9 | Gate 与化学标签相关性（描述性） | 探索 |
| T10 | 模态遮蔽干预 | 探索 |
| S1 | 支持度加权 Macro、排除 very_low 的 Macro | 敏感性 |

---

## 10. 禁止行为

1. 用 Test 选择模型/seed/超参/标签/阈值/子群；
2. 看到 Test 后新增或删除对照；
3. 只报告显著或好看的标签/seed；
4. 把 Positive OR / True Oracle 当融合性能；
5. 把 bootstrap CI 说成确认性显著性；
6. 用 SD 冒充推断统计量；
7. 事后改 Macro 定义、undefined 规则或支持度阈值；
8. 用训练内预测冒充 OOF；
9. 把推断期置换的结果单独作为"化学语义优越"的证据。
