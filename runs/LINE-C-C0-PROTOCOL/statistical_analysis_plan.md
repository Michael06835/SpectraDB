# Line C 统计分析计划（SAP v1.0-draft）

> 归属：`line_c_protocol_v1.0_DRAFT.md` 第 8 节的展开。状态：**CANDIDATE_NOT_FROZEN**。
> 本计划在 C0-B 冻结后不得修改；任何修改必须走协议修订流程（独立文件 + 修订号 + 数值证据）。

---

## 1. 端点定义

### 1.1 主端点

| 端点 | 定义 | 理由 |
|---|---|---|
| **Macro-AP** | 每个标签的 average precision 的等权平均（14 或 15 个标签） | 阈值无关；对类别不平衡比 F1 稳健；Line B 已采用同一定义，可对照 |

AP 基线：每个标签的随机基线 ≈ 该标签在评估 split 上的正例率 `prevalence_l`。主表同时报告 `AP_l`、`prevalence_l`、`AP_l − prevalence_l`。

### 1.2 次端点

| 端点 | 定义 | 用途 |
|---|---|---|
| Micro-F1 @0.5 | 汇总全部 (样本,标签) 对的 TP/FP/FN | 操作点指标 |
| Macro-F1 @0.5 | 逐标签 F1 等权平均 | 稀有标签敏感 |
| Macro-F1 @Val-F1 | 逐标签在 Validation 上最大化 F1 的阈值 | 敏感性 |
| Macro-AUROC | 逐标签 AUROC 等权平均 | 与 AP 互补 |
| 逐标签 AP / F1 / support | 逐标签 | 解释差异来源 |

**undefined 规则**：某标签在评估子集内全正或全负时，AP/AUROC 无定义 → 该标签在该次计算中记为 `undefined`，从 Macro 的分子与分母中同时剔除，并记录 `n_defined / n_total`。**不得**用 0 或 1 填补。

### 1.3 主表与敏感性表分离

- 主表：全部 14 / 15 个标签的 Macro 值；
- 敏感性表（预登记、不得用于选择）：支持度加权 Macro-AP、排除 `very_low` 标签后的 Macro；
- `very_low` 定义沿用 Line B：`min(val_pos, test_pos) < 30`。项目内仅 `nitro`（val 11）落入该档；`aryl_carbonyl` / `pi_conjugated_imine` 属 `low`，需单独标注但保留在主表。

---

## 2. Seed 聚合

- Seeds：42 / 123 / 2026（与冻结 Encoder 完全配对：同一 seed 的 IR/Raman/UV 才可融合）；
- 每个 (config, task, seed) 只训练一次；
- 报告：**逐 seed 值 + 三 seed 均值 ± 样本 SD（n=3，ddof=1）**；
- SD 是训练随机性的**描述性**度量，不做显著性检验；
- **不得**用不同 seed 的 Embedding 平均构造新输入；**不得**把 3 个 seed 当作 3 个独立样本做 t 检验；
- 跨 seed 汇总方法固定为：先在每个 seed 内计算指标（及其配对差），再对 3 个 seed 的差取算术平均。CI 估计量见 §4.2。

---

## 3. best_single 与预登记对照

### 3.1 best_single（已冻结）

| Task | best_single | 依据（Validation Macro-AP，三 seed 均值） |
|---|---|---|
| Shared14 | **IR** | IR 0.9613 > Raman 0.9476 > UV-Vis 0.5131 |
| UVSPEC15 | **Raman** | Raman 0.9557 > IR 0.9502 > UV-Vis 0.5014 |

- 由 Validation 决定，**不得**因 Test 结果更改；
- UVSPEC15 上 Raman 与 IR 的差距仅 0.0057（约 1 个 seed 波动），C8 必须报告二者是否统计可分，但**不因此更换 best_single**。

### 3.2 预登记对照族（Family 1：融合 vs 基线）

每个 Task 独立评估以下 8 个对照，家族内 Holm 校正：

1. `concat_linear_3m` − best_single
2. `concat_mlp_3m` − best_single
3. `sample_gate` − best_single
4. `label_wise_gate` − best_single
5. `chem_gate` − best_single
6. `probavg_3m` − best_single
7. `sample_gate` − `static_weight`
8. `label_wise_gate` − `sample_gate`

### 3.3 预登记对照族（Family 2：UV 的增量/负迁移）

每个 Task 独立评估 3 个对照，家族内 Holm 校正：

1. `concat_mlp_3m` − `concat_mlp_2m`
2. `concat_linear_3m` − `concat_linear_2m`
3. `probavg_3m` − `probavg_2m`

### 3.4 预登记对照族（Family 3：化学语义的独立贡献）

每个 Task 独立评估 2 个对照，家族内 Holm 校正：

1. `chem_gate` − `chem_gate_matched`
2. `chem_gate` − `CHEMGATE_PERMUTED`

### 3.5 对照族之外

- 其他单模态对照（vs Raman / vs UV-Vis）、`concat_proj_3m`、`capacity_matched_mlp`、`joint_lowrank`、C6 各 λ、化学先验消融：**探索性**，不做多重比较校正，只报告点估计与 95% CI；
- **不得**在看到结果后把探索性对照加入预登记族。

---

## 4. Scaffold-clustered paired bootstrap

### 4.1 抽样单元

- 以 **Bemis–Murcko scaffold** 为聚类单位；同一 scaffold 的样本必须整体进入/离开；
- scaffold 来自 `qm9s_manifest_with_modality_validity.csv` 的 `murcko_scaffold`（经 R1 核验：28,501 个唯一值，train–val 交集 0，无空值）；
- 缺失 scaffold 归入显式 `__MISSING__` 组并计数（当前为 0）。

### 4.2 流程

1. 在**评估 split 内**（C8 为 Test）取该 split 的 scaffold 列表，按 scaffold 有放回重采样 **2,000** 次；
2. **所有模型、所有 seed 共享同一套抽样序列**（配对）；
3. 每次重采样内，对每个模型重算指标，再算差值与（可选）seed 平均；
4. 报告 **95% percentile CI**（2.5% / 97.5% 分位）；
5. RNG：`numpy.random.default_rng(20261207)`；抽样矩阵的 SHA256 写入 manifest，保证可复现。

### 4.3 CI 的估计量（必须写清）

- CI 描述的是：**在固定模型（固定 seed、固定权重）与固定评估样本下，由 scaffold 抽样带来的不确定性**；
- 它**不是**训练随机性 CI，**不能**替代三 seed SD；
- 二者不得合并成"总不确定性"；
- CI 包含 0 不等于"方向稳定"，排除 0 也不等于确认性显著。

### 4.4 undefined 处理

- 每次重采样内，若某标签全正或全负 → 该标签记为 undefined，从该次 Macro 中剔除；
- 记录 `n_undefined_ap` / `n_undefined_auroc`（总次数）与逐标签 `n_valid_reps`；
- 若某标签的有效重复 < 1,800（90%），该标签的 CI 标注为"不稳定"，并在表中单独标注；
- 绝不补 0/1，绝不因为 CI 不漂亮而减少重复次数。

### 4.5 低支持度标签

- `nitro`（val 11 / test 15）：任何涉及它的 CI 都必须标注"极不稳定"；
- 低支持度标签不得单独支撑模态或融合结论；
- 支持度必须在每一张逐标签表中出现。

---

## 5. 阈值与概率

- **主 F1 政策**：固定 0.5，所有模型一致；
- **次 F1 政策**：逐模型、逐标签在 Validation 上最大化 F1 得到阈值；同一代码路径；保存阈值文件（含 checkpoint SHA、label 顺序、`source=validation only`、`frozen_before_test=true`）；
- 阈值优化 ≠ 概率校准：前者改变决策边界，后者改变概率可靠性；报告中必须分开陈述；
- 若做概率校准（可选），只在 Validation 拟合，且不得与阈值优化混为一谈；
- **禁止**用 Test 调整阈值或校准参数。

---

## 6. 报告结构（预登记表）

| 表 | 内容 | 是否主表 |
|---|---|---|
| T1 | 各模型 Validation Macro-AP / Macro-AUROC / Micro-F1@0.5 / Macro-F1，逐 seed + 均值 ± SD | 主 |
| T2 | 与 best_single 的配对 Δ 及 bootstrap 95% CI（Family 1） | 主 |
| T3 | 3 模态 vs 2 模态的配对 Δ（Family 2） | 主 |
| T4 | 化学语义对照（Family 3） | 主 |
| T5 | 逐标签 AP/F1/support/CI | 次 |
| T6 | Train / Validation / Test 三点性能（过拟合诊断） | 次（必报） |
| T7 | 参数量与容量对照 | 次（必报） |
| T8 | Gate 权重与化学标签相关性（描述性） | 探索 |
| T9 | 模态遮蔽/移除干预结果 | 探索 |
| S1 | 支持度加权 Macro、排除 very_low 的 Macro | 敏感性 |

---

## 7. 禁止的分析行为

1. 用 Test 选择模型 / seed / 超参数 / 标签子集 / 阈值 / 结构子群；
2. 在看到 Test 后新增或删除对照；
3. 只报告显著的标签或 seed；
4. 把 Positive OR / True Oracle 当作融合性能；
5. 把 bootstrap CI 说成确认性显著性；
6. 用三 seed 的 SD 冒充推断统计量；
7. 事后更改 Macro 定义、undefined 处理或支持度阈值；
8. 用训练内预测冒充 out-of-fold。

---

## 8. 样本量与检出能力（定性说明）

- Validation n = 12,981，Test n = 12,981；scaffold 数约 2,852 / 2,853；
- 对 Macro-AP 的差异检出能力受 14/15 个标签的平均与低支持度标签限制；`nitro` 的方差会显著抬高 Macro 的抽样波动；
- 因此本计划**不做**"非劣效/优效"的形式化样本量论证，只报告点估计与区间，并把所有推断限定为探索性。
