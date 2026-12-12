# Line C 实验协议 v1.0 — DRAFT（C0-B 冻结候选）

> **状态：`DRAFT / CANDIDATE — NOT FROZEN`**
> 本文件是 **C0-B 的协议冻结候选**，须经人工复核后才能改为 `FROZEN`。在人工批准前，
> **不得**启动 C1 及之后任何阶段，不得据此执行训练或推理。
>
> - 协议版本：`line-c-v1.0-draft.1`
> - 日期：2026-12-07（Asia/Shanghai）
> - 上游：`runs/LINE-C-C0-AUDIT/`（R0，原始，不可变）+ `runs/LINE-C-C0-AUDIT-R1/`（R1，补正）
> - 机器可读矩阵：`experiment_matrix.csv`（150 条，其中训练型 114、仅评估 36）
> - 假设登记：`hypothesis_registry.json`；统计方案：`statistical_analysis_plan.md`
> - 资产处置：`asset_resolution_report.md`；C0-A 补正：`c0_a_correction_report.md`
> - C1 验收：`c1_acceptance_checklist.md`
> - 预检：`protocol_preflight.json`；冻结候选：`FREEZE_CANDIDATE.json`

---

## 0. 文档性质

### 0.1 这是"协议冻结"，不是"模型冻结"

Line C 有**两次独立冻结**，不得混用：

| 冻结 | 时点 | 冻结对象 | 产物 |
|---|---|---|---|
| **协议冻结** | C0-B（本文件） | 研究问题、实验矩阵、选择规则、统计口径、Test 纪律 | `FREEZE_CANDIDATE.json` → 人工批准后 `FROZEN` |
| **模型冻结** | C7 结束 | 最终模型权重、超参数、分类阈值、代码、评估清单 | `runs/LINE-C-C7-FREEZE/` |

C0-B 冻结之后，**除经批准的协议修订（单独文件 + 修订编号 + 数值证据）外，不得更改**实验矩阵、主指标、best_single、bootstrap 口径与 Test 导出次数。

### 0.2 不是盲法确认性实验

QM9S 的 Test 已在 Line B 之前被打开（`runs/LINE-B-MANIFESTS/test_access_log.json` 记录 18 条 Test 导出，`blind_test_claim=false`）。因此：

- Line C 的 Test 结果一律标记 **exploratory / post-hoc**；
- 不得使用"盲测""预注册确认性""独立确认"等表述；
- 3 Seed 的 Mean±SD 是训练稳定性描述，不是显著性检验；
- Scaffold Bootstrap CI 是 scaffold 抽样不确定性描述，不是训练随机性 CI，也不是确认性推断；
- 确认性收益必须来自真正独立的外部域评估（见 §9.4）。

### 0.3 本轮（C0-B）禁止事项

不训练、不推理、不提取 Embedding、不修改原始数据、不覆盖任何历史资产、不修改 Line B 冻结结果、不安装/升级依赖、不执行 Git 写操作。

---

## 1. 研究问题与假设

### 1.1 总问题

在**同一冻结 Encoder 池、同一划分、同一评价口径**下：

1. 多模态融合能否超越 **best_single**（而不是只超越"最弱模态"）？
2. 加入 UV-Vis 带来的是**增量价值**还是**负迁移**？
3. 样本/标签依赖的**动态权重**是否优于固定权重与 concat？
4. **化学语义表示**（UV 专属结构语义的预测概率）是否提供超出普通门控的独立贡献？
5. 学到的权重能否形成与化学证据一致的、可解释的**证据分工**？

### 1.2 假设（预登记）

| ID | 假设 | 主要操作化 | 判定规则（预登记） |
|---|---|---|---|
| **HC1** | 融合相对 best_single 有增益 | 各融合模型 vs best_single 的 Validation Macro-AP 配对差 | 三 seed 均值 Δ>0 且 C8 bootstrap 95% CI 下界 >0，视为"有增益证据"；否则记为"未观察到增益" |
| **HC2** | 引入 UV-Vis 有增量价值，或存在负迁移 | `concat_*_3m` vs `concat_*_2m`、`probavg_3m` vs `probavg_2m` 的配对差 | Δ 的 95% CI 全 >0 = 增量证据；全 <0 = 该配置下负迁移证据；跨 0 = 未定 |
| **HC3** | 动态门控优于固定融合与 concat | `sample_gate` / `label_wise_gate` vs `static_weight` / `concat_*` | 同上；并报告参数量差 |
| **HC4** | 化学语义表示有独立贡献 | `chem_gate` vs `chem_gate_matched`（同维同容量无语义）与 `chem_gate` vs 置换负对照 | 两个对照都必须被超过，才可称"独立贡献" |
| **HC5** | 权重形成可解释的证据分工 | gate 权重与**真实标签**（非预测）在 Validation 上的相关方向/幅度 | 描述性；方向须与化学预期一致且三 seed 稳定；**不作为验收门槛** |
| **HC6** | Chemistry-aware 方法能缓解弱模态负迁移 | 若 HC2 观察到负迁移，比较 chem_gate 与 concat 的负迁移幅度 | 条件性假设：仅在 HC2 出现负迁移证据时评估 |

> **重要**：性能没有提升是合法研究结果，不是工程 FAIL。不得把"优于上一阶段"设为继续研究的必要条件。HC5 的方向是待验证假设，不是必须满足的验收指标；gate 权重不能直接当作因果贡献或 XAI 结论。

---

## 2. 数据与划分政策

### 2.1 唯一主划分

| 项 | 值 |
|---|---|
| 文件 | `processed/qm9s/prepared/multimodal_complete_scaffold_split.npz` |
| Train | **103,853** |
| Validation | **12,981** |
| Test | 12,981（保留，C7 前不得用于开发） |
| SHA256 | `4d37d902a5dc8ab904bf21aa1947f11931772ebea63128becb72a81f3bddc7bb` |

- 所有单模态、双模态、三模态对照**使用同一行集合**；
- 不重新随机划分 Train/Val/Test；
- 内部校准划分：**当前不设**。若后续需要（例如概率 Stacking），必须采用 scaffold-aware 的 out-of-fold 方案，在协议修订中写明规则与低频标签处理，且不得破坏主划分。

### 2.2 标签

| 任务 | 矩阵 | 维度 | dtype | 顺序权威 |
|---|---|---|---|---|
| Shared14 | `functional_group_labels.npy` | 14 | uint8 | `functional_group_label_names.json` |
| UVSPEC15 | `uvspec15_labels.npy` | 15 | float32 | `uvspec15_label_names.json` |

- 低支持度：`nitro` Validation 仅 **11** 个正例（train 104）；`c_f_bond` val 230；`aryl_carbonyl` val 155；`pi_conjugated_imine` val 214；
- 逐标签结果必须带 support；`nitro` 不得单独驱动任何模态/融合结论；
- 不允许事后删除不利标签、改变 Macro 定义或更换指标。

### 2.3 已知缺口

- `qm9s_manifest_prepared.csv` 缺失 → 使用 `qm9s_manifest_with_modality_validity.csv`（字段已核验，SHA256 `40d5f029…`）；
- `qm9s_structure_library.csv` 缺失 → C1/C2 不需要；**C7 结构子群分析前必须恢复**；
- 详见 `asset_resolution_report.md`。

---

## 3. 模型政策

### 3.1 使用哪些 Encoder

使用 Line B 的 **18 个冻结 checkpoint**（2 Task × 3 模态 × 3 seeds），Seeds = 42 / 123 / 2026。

| Task | Encoder 家族 | 允许的跨 Task 使用 |
|---|---|---|
| Shared14 | `EXP-{IR,RAMAN,UVVIS}-001-*` | **仅 C5 的 UV 语义分支**可显式登记使用 `EXP-UVVIS-003-*` |
| UVSPEC15 | `EXP-{IR,RAMAN,UVVIS}-003-*` | 不需要跨 Task |

**硬规则**：C2–C4 的普通融合**禁止**无控制的跨 Task Encoder 混用；跨 Task 只允许出现在 C5 且必须：
1. 登记额外 Encoder 的数量（Shared14-C5 为 **1** 个）、参数量（1,018,491）、输入来源（UV 光谱）、监督信息（UVSPEC15 标签）；
2. 提供"相同额外 Encoder"条件下的公平对照（`chem_gate_matched`）。

### 3.2 冻结方式（全程）

```python
model.eval()
for p in model.parameters(): p.requires_grad_(False)
with torch.inference_mode(): ...
```

- **FP32**（关闭 autocast/TF32 之外的差异），与 Line B 导出口径一致；
- 输入归一化：**原始逐谱 `max(abs(x))`**，不得替换为其他归一化；
- **不进行 BN 重估**；不平均不同 Seed 的 Embedding；相同 Seed 的 IR/Raman/UV 才配对融合。

### 3.3 不修改冻结资产

- 不写入 `runs/EXP-*`、`runs/LINE-B-*`、`processed/`、`metadata/`；
- 训练前后对 18 个 checkpoint 做 SHA256 比对，不一致即中止并作废该次运行。

---

## 4. Embedding 缓存与标准化

### 4.1 缓存范围

**18 个模型全部缓存 Train + Validation**（不给 Test 建缓存）。

```
cache/line_c/embeddings/{Task}/{Modality}/{RunName}/
    train.npy          # [103853, 256] float32
    val.npy            # [12981, 256] float32
    row_index_train.npy / row_index_val.npy   # int64
    manifest.json      # 来源 checkpoint sha256、dtype、device、batch、归一化、哈希、replay 结果
```

- `cache/` 已被 `.gitignore` 覆盖；
- 写入用 `np.lib.format.open_memmap`，读取用 `np.load(..., mmap_mode="r")`；
- 单模型约 114 MB；18 模型约 2.05 GB。

### 4.2 标准化

- 每个模态的标准化统计量（mean/std）**只用 Train Embedding** 拟合；
- **禁止**使用 Validation 或 Test 拟合任何统计量；
- **零方差维度**：若 `std < 1e-8`，令 `scale = 1`（不放大噪声），并在 manifest 记录该维度的数量与索引；若零方差维度 > 1% 则视为缓存异常并中止。

### 4.3 质量门（全部通过才进入 C2）

每次提取前后校验 checkpoint SHA256；检查：`dtype == float32`、`shape == (N,256)`、`np.isfinite(z).all()`、`row_index` 唯一且与冻结 split 逐元素一致、无跨行重复。

---

## 5. 阶段划分与门禁

| 阶段 | 内容 | 冻结/门禁 |
|---|---|---|
| **C0-A** | 资产审计（R0） | 已完成；R1 补正 |
| **C0-B** | 协议制定与冻结（本文件） | **本次提交人工复核** |
| **C1** | Embedding 提取、数据对齐、Head Replay | `c1_acceptance_checklist.md` 全项通过 |
| **C2** | 固定权重 / 概率平均 / concat / MLP 基线 | 三 seed 完整；best_single 与 prob-avg 可复现 |
| **C3** | Generic Gating / Attention | 参数量与 C2 对照可比 |
| **C4** | Sample-wise 与 Label-wise 动态权重 | 两者均有三 seed 结果 |
| **C5** | Chemistry-aware Routing | 四类对照（generic / chem / matched / permuted）齐备 |
| **C6** | UV-specific Auxiliary Supervision | λ=0 对照与单任务匹配对照齐备 |
| **C7** | 关键消融、机制分析、Validation-only 最终选模 | **模型冻结**（权重+阈值+代码+清单） |
| **C8** | 冻结后的 Test 评价、Bootstrap、报告与独立验收 | Test 只导出一次 |

**C1 之前不得训练任何融合头；C7 冻结之前不得导出 Test。**

---

## 6. 融合架构规格

### 6.1 共同约定

- `z_m ∈ R^256` = 冻结 Encoder 输出（post-ReLU）；
- 可学习投影 `P_m: 256 → 128`（仅门控/加权类模型使用），用于**模态坐标对齐**；
- 门控类：`g = softmax(...)`，`h = Σ_m g_m ⊙ (P_m z_m)`，`logits = W h + b`；
- 不使用跨模态共享参数（除显式说明）；
- 所有新增模块放在 `training/line_c/`，**不修改** `training/models/spectrum_cnn1d.py`。

> 不假定三个独立 CNN 的 256 个特征坐标具有一一对应语义；因此所有加权融合都先做可学习投影（concat 基线除外，作为对照）。

### 6.2 C2 — 基线与对照（矩阵中 42 个训练型 + 30 个仅评估）

| 配置 | 说明 | 训练参数（L=14 / 15） |
|---|---|---|
| `single_head` | 单模态 Embedding + 新分类头（区分"重训头"与"真融合"） | 3,598 / 3,855 |
| `concat_linear_2m` | `[z_IR;z_R]` → Linear | 7,182 / 7,695 |
| `concat_linear_3m` | `[z_IR;z_R;z_UV]` → Linear | 10,766 / 11,535 |
| `concat_mlp_2m` | 512→512→L | 269,838 / 270,351 |
| `concat_mlp_3m` | 768→512→L | 400,910 / 401,423 |
| `best_single`（仅评估） | Shared14 = IR，UVSPEC15 = Raman 的冻结概率 | 0 |
| `probavg_2m / 3m / IR+UV / Raman+UV`（仅评估） | 等权概率平均，零训练 | 0 |

### 6.3 C3 / C4 — 动态融合

| 配置 | 结构 |
|---|---|
| `static_weight` | `g = softmax(w)`，`w ∈ R^3` 可学习（不依赖样本） |
| `sample_gate` | `g = softmax(MLP_128([z_IR;z_R;z_UV]))` |
| `generic_attention` | 单层多头自注意力（3 token），`d=128` |
| `label_wise_gate` | `G ∈ R^{L×3}`，每个标签一个模态权重 |
| `joint_lowrank`（次级） | 共享样本门控 + 每标签低秩嵌入（r=8） |

**容量匹配原则**：`static_weight` 与 `sample_gate` 的对比是"是否依赖样本"；`sample_gate` vs `concat_*` 的参数量差异**允许存在**，但必须另设 `capacity_matched_mlp`（C7，参数量与 `sample_gate` 差 ≤5%）作为容量对照。Linear 基线不要求强行匹配到 ±10%。

### 6.4 C5 — Chemistry-aware Routing（本阶段核心）

#### 6.4.1 结构

```
z_m (256) → P_m → z'_m (128)
c = [z'_IR ; z'_R ; z'_UV]  (384)
s = 15 维 UV 专属化学语义预测（冻结、无梯度）
g = softmax(MLP([c ; s]))    → 3 维模态权重
h = Σ g_m z'_m → Linear(128 → L)
```

#### 6.4.2 化学语义来源（严格限定）

- `s` **只能**来自光谱派生预测：`sigmoid(frozen_UVSPEC15_UV_head(z_UV))`；
- **禁止**使用真实结构标签、真实 SMILES、Morgan fingerprint 或任何待测分子真实结构信息；
- **特殊情况必须说明**：在 UVSPEC15 任务中，`s` 由已输入 Gate 的同一个 UV Encoder 确定性计算得到，因此新增的是**显式语义表示与归纳偏置**，而不是新的独立光谱信息。该情形下 `chem_gate` vs `chem_gate_matched` 的差异只能解释为"语义空间的显式化"，不能解释为"新增了 UV 信息"；
- 在 Shared14 任务中，`s` 来自**另一个 Task 的 UV Encoder**（`EXP-UVVIS-003-*`），属于登记的跨 Task 辅助分支，额外 Encoder = 1、参数量 1,018,491、输入 = UV 光谱、监督 = UVSPEC15 标签。

#### 6.4.3 四类必须对照

| 对照 | 作用 |
|---|---|
| `sample_gate`（Generic Gate） | 不含化学语义的动态门控下界 |
| `chem_gate`（Chemistry-aware Gate） | 主研究对象 |
| `chem_gate_matched`（容量与输入匹配、无语义） | 排除"多 15 维输入 + 多参数"的假增益 |
| `CHEMGATE_PERMUTED`（随机置换化学语义概率） | 排除"任何 15 维随机信号都有效" |

**置换策略**：在**同一 split 内**对样本做固定 RNG 的行置换（Validation 内置换、Test 内置换，各自独立），**不得跨 split 交换样本信息**；置换后的 `s` 与真实样本解耦，但保留同一经验分布。置换种子写入 manifest。

#### 6.4.4 化学先验

化学先验矩阵（模态×标签的专家先验）作为**独立消融**（次级），必须与 `chem_gate` 在同一条件下对比；**不得**预先硬编码"某模态必须占主导"。

### 6.5 C6 — 辅助监督

| 形式 | 状态 |
|---|---|
| **冻结原 Encoder，仅训练新增投影层、辅助头与融合模块** | **主线**（本协议） |
| 解冻 Encoder 的端到端联合微调 | **扩展项目**，需另行协议；不得覆盖 Line B / Line C 的冻结 checkpoint |

- 主线：`concat_mlp_3m` + 辅助头（Shared14 任务加 UVSPEC15 辅助头，反之亦然），损失 `L_main + λ · L_aux`；
- λ ∈ {0.1, 0.3, 1.0}，**λ=0 对照**即 `concat_mlp_3m`（已含于 C2）；
- 辅助头参数量 7,695，必须报告"含辅助头"的总可训练参数；
- 联合多任务模型必须与**同等架构、同等输入的单任务对照**比较（即 C2 的 `concat_mlp_3m`），以隔离辅助监督的独立贡献。

### 6.6 C7 — 关键消融与机制分析

- 化学监督开/关（C5 vs C3）；随机置换对照；容量匹配对照（`capacity_matched_mlp`）；投影贡献（`concat_proj_3m` vs `concat_mlp_3m`）；
- 单模态 → 双模态 → 三模态的增量定位；
- **机制分析必须包含干预**：模态遮蔽（inference-time masking，置零/替换为训练均值）、模态移除（重训去掉某模态），并明确区分二者含义；训练时 modality dropout 与推断时遮蔽不得混为一谈；
- Gate 与化学标签的相关分析：描述性，不作因果结论；
- **鲁棒性主实验留待 Line F**，Line C 不引入噪声/缺失的额外变量。

---

## 7. 训练协议与预算

### 7.1 统一超参数

| 项 | 值 |
|---|---|
| 优化器 | AdamW |
| learning rate | 1e-3 |
| weight decay | 1e-4 |
| batch size | 512 |
| max epochs | 50 |
| early stopping patience | 8 |
| 损失 | `BCEWithLogitsLoss`（`use_pos_weight=False`） |
| 选模 | **Validation Macro-AP** |
| 阈值 | 训练后逐模型在 Validation 上做逐标签 F1 优化；同时报告固定 0.5 |
| 随机种子 | 42 / 123 / 2026 |

### 7.2 公平且有限的超参数预算

- 每个架构只允许一个预注册的小网格（≤3 组：lr {1e-3}、wd {1e-4}、hidden {512}），**不进行大规模架构搜索**；
- 所有选择在 Train/Validation 内完成；Test 不参与；
- 每个 (config, task, seed) 只训练一次，不做"多试几次挑最好"。

### 7.3 阈值 ≠ 概率校准

- 阈值优化（F1 最大化）只改变决策边界，不改变概率的可靠性；
- 概率校准（如 temperature scaling / isotonic）若使用，必须单独说明，且同样只能拟合在 Validation；
- 报告中必须区分"F1 提升来自阈值"与"AP 提升来自排序能力"。

### 7.4 训练内拟合与二级过拟合

Encoder 已在 Train 上监督训练，Train Embedding 会比 Validation 更可分。因此：

- 必须同时报告 **Train / Validation / Test(C8)** 三点性能；
- 若 Train 与 Validation 差距随融合头容量增大而扩大，必须在报告中量化；
- **不得**把 Train Embedding 上的性能当作泛化证据；
- 若未来使用概率 Stacking：必须使用 scaffold-aware out-of-fold 预测；**不得**把"在完整 Train 上训练过的模型的训练内预测"称为 OOF。

---

## 8. 评价与统计

详见 `statistical_analysis_plan.md`。要点：

- 主指标 **Macro-AP**；次指标 Micro-F1、Macro-F1、Macro-AUROC、逐标签 AP/F1；
- best_single 由三 Seed **Validation** Macro-AP 均值预先冻结：Shared14 = **IR**，UVSPEC15 = **Raman**；
- 同时报告与其他单模态、以及"相同架构下双模态模型"的配对差值；
- Bootstrap：**2,000 次 scaffold-clustered paired bootstrap**，RNG = **20261207**，同一 split 内所有模型共享同一套 scaffold 抽样序列；
- 报告逐 Seed 指标、三 Seed mean ± sample SD；明确跨 Seed 汇总方法与 CI 估计量；
- undefined 指标（重采样后某标签全正/全负）必须计数并跳过，不得补 0/1；
- 预登记有限数量的主要对照，多重比较用 Holm（在预定义家族内）；
- **不得**根据 Test 选择模型、Seed、超参数、标签、阈值或分析子群。

---

## 9. Test 使用纪律

### 9.1 开发阶段（C1–C7）

禁止索引 Test 光谱、Test 标签、Test 预测概率或 Test 性能数据用于**任何**实验决策。代码层面：训练/选择脚本只接受 `train`/`val` 索引；读取 Test 需要显式开关，且该开关在 C1–C7 的脚本中不存在。

### 9.2 导出阶段（C8）

- Test 只在 **C7 模型冻结之后**导出**一次**；
- 导出前校验 `FREEZE`（模型/阈值/代码哈希）；
- 写 `test_access_log`（时间、模型、checkpoint SHA、split SHA、概率 SHA、命令）；
- 导出后不得再改模型、阈值或分析代码。

### 9.3 解释边界

- QM9S Test 已接触 → 所有 Test 结论为 exploratory/post-hoc；
- Bootstrap CI 只描述 scaffold 抽样不确定性；
- 不得用 Test 结果反向定义假设或挑选子群。

### 9.4 确认性验证

必须具备**真正独立、与目标任务及模态相匹配**的评估数据。单独的 NIST IR 或 API-Raman 数据**不能**直接证明三模态融合的确认性收益（模态不匹配）。确认性验证另立 Line G 协议。

---

## 10. 防泄漏与防覆盖机制

| 机制 | 规则 |
|---|---|
| 目录隔离 | 所有 Line C 产物写入 `runs/LINE-C-*/`；禁止写 `runs/EXP-*`、`runs/LINE-B-*` |
| 写前检查 | 每个输出目录/文件写前断言不存在；存在即失败退出 |
| 资产只读 | 训练前后 18 个 checkpoint SHA256 比对；不一致即作废该 run |
| 划分隔离 | 只用 `multimodal_complete_scaffold_split.npz`；Test 索引在训练脚本中断言禁止 |
| 标签隔离 | 标签只作监督目标；C5 的 gate 输入只能用**预测概率**，不能用真实标签 |
| 选模隔离 | 早停/选模/阈值只用 Validation |
| 哈希链 | 每阶段输出 `manifest.json`：输入哈希、代码哈希、输出哈希、种子、环境 |

---

## 11. 风险登记

| ID | 风险 | 处置 |
|---|---|---|
| R1 | 冻结 Encoder 训练内拟合导致二级过拟合 | 报告 Train/Val gap；容量匹配对照；C7 显式分析 |
| R2 | Test 已开启 | 全程 exploratory 标注；确认性留外部域 |
| R3 | UV 的相对劣势被误读为"已证实负迁移" | HC2 只由 C2 配对 Δ 判定 |
| R4 | 低支持度标签（nitro val 11）不稳定 | 带 support 报告；不驱动结论；bootstrap 计 undefined |
| R5 | UVSPEC15 的 UV 模型 seed 方差大（macro-AP 0.446–0.541） | 三 seed 配对；不报单 seed |
| R6 | 化学语义概率来自同一 Encoder（UVSPEC15） | 明确表述为"显式语义表示"而非"新信息" |
| R7 | 跨 Task 辅助分支被误当公平比较 | 强制 `matched` 对照 + 额外 Encoder 记账 |
| R8 | 阈值优化被当作概率校准 | 报告中明确区分 |
| R9 | 结构库主表缺失 | C7 前必须恢复，否则结构子群分析降级为"未执行" |
| R10 | 计算预算（114 个训练 run） | 每个 run 只训练一次；按 C2→C7 顺序推进，不并行扩张架构 |

---

## 12. 与 Line B 的关系

- Line B 是**单模态信息画像**，不是融合模型；其 Test 结论为 exploratory/post-hoc；
- Line B 的 H2 被拒绝**不表示** UV 无结构信息，也不证明"UV 一定负迁移"；
- Line B 的 best_single（Test 口径）与 Line C 的 best_single（Validation 口径）是两套定义，**以 Line C 的 Validation 冻结值为准**；
- Line C **不修改** Line B 任何资产；所有引用通过归档分支只读获取。

---

## 13. 变更记录

| 版本 | 日期 | 变更 |
|---|---|---|
| v1.0-draft.1 | 2026-12-07 | 初稿：C0–C8 路线、150 条实验矩阵、HC1–HC6、统计方案、Test 纪律、资产处置 |

**待人工批准项**：见 `protocol_preflight.json → pending_human_decisions`。
