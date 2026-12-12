# Line C · C3+C4 联合报告（通用动态门控与标签级动态权重）

> 版本：`line-c-v1.0`（冻结协议未修改）
> 日期：2026-12-08
> 范围：C3-pre 统计/工程补正 → C3（18 run）→ C4（6 run）→ 联合 Validation 评价
> **未访问 Test、未重训 C2、未修改冻结协议、未执行 Git 写操作、未进入 C5。**
> 验收：`runs/LINE-C-C3-C4-ANALYSIS/acceptance.json` = **PASS（14/14）**

---

## 1. C3-PRE 修复与验证结果

| 项 | 结果 |
|---|---|
| per-label `point` 字段勘误 | 新增 `point_estimate`（原始配对差）与 `bootstrap_mean` 两字段；替代关系已登记（`c2_r1_statistical_errata.json`） |
| nitro 参考值核对 | point_estimate **0.127686429**（参考 0.127686429）；bootstrap_mean **0.147909537**（参考 0.147909537） |
| 支持度加权 Macro-AP | 改为**完整 14/15 标签**；Shared14：0.985130178 / 0.991630258 / 0.993350034（与参考逐位一致） |
| 统一统计模块 | `training/line_c/validation_stats.py`（唯一 AP/Bootstrap 实现）；旧 `evaluate_fusion.py`、`finalize_c2.py` 已加**显式弃用守卫**（默认拒绝执行，保留源码） |
| Line B 资产 | FREEZE SHA256 `65a84959…` 一致；18 份概率/标签/row_index 文件哈希全部通过 |
| 24 个概率平均 | 由冻结源概率重算，与 C2-R1 保存值**最大差异 0.0** |
| C1 Embedding | 18/18 资产实际重放开+哈希校验 + mean/std 重算（排除近零方差维）全部通过 |
| 共用抽样 | draw matrix SHA `e52fe758…` 一致；2,000×2,852；scaffold 顺序哈希 `a3f50cd6…`、映射哈希 `bdf1deac…` 已登记 |
| 回归 | C1-R1 负向 22/22、C2-pre-R1 144/144、AP/阈值 16/16、新增共用模块负向 20/20 |

**门禁结论**：C3-PRE PASS（17/17 检查），自动进入 C3。

---

## 2. C3 18 个与 C4 6 个 Run 完成情况

| 阶段 | 配置 | Run 数 | 参数量 | Gate 形状 |
|---|---|---|---|---|
| C3 | `static_weight` | 6 | 100,497 / 100,626 | `[12981, 3]`（全局，逐行相同） |
| C3 | `sample_gate` | 6 | 150,161 / 150,290 | `[12981, 3]` |
| C3 | `generic_attention` | 6 | 166,542 / 166,671 | `[12981, 3, 3]` |
| C4 | `label_gate` | 6 | **209,848 / 210,748** | `[12981, L, 3]` |

- 24/24 与冻结矩阵 ID 精确一致；参数量 24/24 与矩阵一致；
- 最优权重重新加载后 Macro-AP 与训练记录一致（`reload_ok` 24/24）；
- 每 run 均保存概率、row_index、标签、阈值（回验通过）、gate 张量、manifest 与哈希；
- 训练前已保存源码快照（`runs/LINE-C-C3/code_snapshot/`、`runs/LINE-C-C4/code_snapshot/`），**不再出现训练期源码不可恢复**。

---

## 3. 四种模型的性能与跨 Seed 稳定性

### 3.1 Macro-AP（Validation，三 seed mean ± sample SD）

| 模型 | Shared14 | UVSPEC15 |
|---|---:|---:|
| best_single（IR / Raman 冻结） | 0.9613 ± 0.0063 | 0.9557 ± 0.0005 |
| **static_weight** | **0.9803 ± 0.0025** | **0.9765 ± 0.0015** |
| **sample_gate** | 0.9705 ± 0.0102 | 0.9684 ± 0.0056 |
| **generic_attention** | 0.9764 ± 0.0028 | 0.9714 ± 0.0016 |
| **label_gate** | 0.9801 ± 0.0058 | 0.9658 ± 0.0013 |
| C2 concat MLP 3m | 0.9838 ± 0.0039 | 0.9807 ± 0.0013 |
| C2 concat MLP 2m | 0.9807 ± 0.0023 | 0.9770 ± 0.0022 |
| C2 概率平均 3m | 0.9704 ± 0.0049 | 0.9664 ± 0.0019 |
| C2 单模态重训头（IR / Raman） | 0.9508 / 0.9419 | 0.9341 / 0.9428 |

### 3.2 逐 Seed Macro-AP

| 模型 | Shared14 (42/123/2026) | UVSPEC15 (42/123/2026) |
|---|---|---|
| static_weight | 0.9789 / 0.9832 / 0.9788 | 0.9775 / 0.9748 / 0.9771 |
| sample_gate | 0.9780 / 0.9589 / 0.9746 | 0.9741 / 0.9631 / 0.9679 |
| generic_attention | 0.9757 / 0.9794 / 0.9739 | 0.9702 / 0.9709 / 0.9732 |
| label_gate | 0.9824 / 0.9845 / 0.9735 | 0.9671 / 0.9645 / 0.9658 |

- **static_weight 最稳定**（SD 0.0015–0.0025）；
- **sample_gate 最不稳定**（Shared14 SD 0.0102；Seed123 单次塌缩到纯 Raman，见 §7）；
- label_gate 在 UVSPEC15 上三个 seed 一致偏低（0.9645–0.9671），不是单次波动。

---

## 4. 样本级动态权重相对静态权重的收益

| Task | sample_gate − static_weight | 95% CI | 逐 seed |
|---|---|---:|---|
| Shared14 | **−0.0098** | [−0.0150, −0.0069] | −0.001 / −0.024 / −0.004 |
| UVSPEC15 | **−0.0081** | [−0.0136, −0.0038] | −0.003 / −0.012 / −0.009 |

**结论：样本级动态门控没有带来收益，反而稳定低于全局静态权重**（两个 Task 的 CI 均不含 0）。
主因之一是 seed123 的权重塌缩（Shared14 全部样本 100% 给 Raman），以及 UVSPEC15 有
45.4% 的样本把 >0.99 权重压到单一模态。

---

## 5. 标签级动态权重相对样本级权重的收益

| Task | label_gate − sample_gate | 95% CI | 逐 seed |
|---|---|---:|---|
| Shared14 | +0.0097 | [−0.0055, +0.0161] | +0.004 / +0.026 / −0.001 |
| UVSPEC15 | −0.0026 | [−0.0050, +0.0013] | −0.007 / +0.001 / −0.002 |

**结论：标签级相对样本级没有可分辨的稳定收益**——Shared14 点估计为正但 CI 跨 0，
UVSPEC15 点估计为负且 CI 跨 0。不能据此宣称"标签级路由更优"。

（label_gate 相对 static_weight：Shared14 +0.000 级别持平、UVSPEC15 −0.011；
与 sample_gate 的对比同样不足以支持"更细粒度更好"。）

---

## 6. 相对 C2 Concat MLP 与 best_single 的收益或不足

### 6.1 相对 best_single（SAP 家族）

| Task | 对照 | Δ̄ | 95% CI |
|---|---|---:|---|
| Shared14 | static_weight − best_single | +0.0189 | [+0.0087, +0.0667] |
| Shared14 | sample_gate − best_single | +0.0091 | [−0.0022, +0.0551] |
| Shared14 | generic_attention − best_single | +0.0150 | [+0.0060, +0.0398] |
| Shared14 | label_gate − best_single | +0.0188 | [+0.0074, +0.0496] |
| UVSPEC15 | static_weight − best_single | +0.0208 | [+0.0127, +0.0302] |
| UVSPEC15 | sample_gate − best_single | +0.0126 | [+0.0071, +0.0180] |
| UVSPEC15 | generic_attention − best_single | +0.0157 | [+0.0091, +0.0230] |
| UVSPEC15 | label_gate − best_single | +0.0101 | [+0.0044, +0.0170] |

所有门控模型名义上高于 best_single；**Shared14 的 sample_gate 的 CI 跨 0**，不能视为稳定增益。

### 6.2 相对 C2 concat MLP 3m（SAP 家族）

| Task | 对照 | Δ̄ | 95% CI |
|---|---|---:|---|
| Shared14 | static_weight − concat_mlp_3m | −0.0036 | [−0.0068, −0.0001] |
| Shared14 | sample_gate − concat_mlp_3m | −0.0133 | [−0.0197, −0.0079] |
| Shared14 | generic_attention − concat_mlp_3m | −0.0075 | [−0.0195, −0.0017] |
| Shared14 | label_gate − concat_mlp_3m | −0.0037 | [−0.0147, −0.0020] |
| UVSPEC15 | static_weight − concat_mlp_3m | −0.0042 | [−0.0057, −0.0024] |
| UVSPEC15 | sample_gate − concat_mlp_3m | −0.0124 | [−0.0186, −0.0068] |
| UVSPEC15 | generic_attention − concat_mlp_3m | −0.0093 | [−0.0136, −0.0048] |
| UVSPEC15 | label_gate − concat_mlp_3m | −0.0149 | [−0.0201, −0.0084] |

**结论：四种门控/注意力模型在两个 Task 上都低于简单的三模态 concat MLP**，
CI 均不含 0。即在本阶段（无化学语义输入、无辅助监督）**动态门控没有超过朴素拼接**。

### 6.3 其他背景对照

- `label_gate − probavg_3m`：Shared14 +0.0097 [+0.0047,+0.0241]；UVSPEC15 −0.0006 [−0.0046,+0.0028]。
- `label_gate − single_head_best`：+0.0294 / +0.0230（均显著为正）。
- `label_gate − concat_mlp_2m`：Shared14 −0.0005（CI 跨 0）；UVSPEC15 −0.0112（CI 不含 0）。

> **HC3 状态**：HC3 涉及 `sample_gate − capacity_matched_mlp`，而 `capacity_matched_mlp`
> 属 C7（未训练）。因此 **HC3 标记为 NOT EXECUTED / 待完成**，不得宣称支持或证伪。

---

## 7. Gate / Attention 权重分布

### 7.1 Static Weight（全局 3 维，逐行完全相同，max row diff = 0.0）

| Task | Seed | IR | Raman | UV-Vis | Entropy |
|---|---|---:|---:|---:|---:|
| Shared14 | 42 | 0.390 | 0.476 | 0.134 | 0.990 |
| Shared14 | 123 | 0.578 | 0.294 | 0.129 | — |
| Shared14 | 2026 | 0.381 | 0.453 | 0.166 | — |
| UVSPEC15 | 42 | 0.586 | 0.306 | 0.107 | 0.915 |
| UVSPEC15 | 123 | 0.301 | 0.556 | 0.143 | — |
| UVSPEC15 | 2026 | 0.554 | 0.354 | 0.092 | — |

- **不同样本确实使用同一组权重**（逐行差 0.0），符合 static 定义；
- 跨 seed 主模态在 IR/Raman 间摆动（跨 seed SD 0.10–0.16），**静态权重本身不稳定**；
- UV 权重始终最低（0.09–0.17），但**这是学到的路由系数，不是"UV 无用"的证据**。

### 7.2 Sample Gate（12981×3，逐样本）

| Task | IR mean±SD | Raman mean±SD | UV mean±SD | 熵均值 | 塌缩比例（max>0.99） |
|---|---|---|---:|---:|---:|
| Shared14 | 0.585 ± 0.221 | 0.415 ± 0.221 | 0.0003 ± 0.0044 | 0.565 | 1.9% |
| UVSPEC15 | 0.517 ± 0.428 | 0.239 ± 0.341 | 0.244 ± 0.398 | 0.252 | **45.4%** |

- Shared14：UV 权重几乎恒为 0（**权重坍缩**），模型退化为 IR+Raman；
- UVSPEC15：近一半样本把 ~100% 权重压到单一模态，熵远低于 log3=1.099；
- **seed123 Shared14 完全塌缩为纯 Raman（1.0/0.0/0.0）**，与其最低 AP（0.9589）一致。

### 7.3 Generic Attention（12981×3×3，沿 key 维 softmax）

Shared14 平均注意力矩阵（seed42）：

```
[[0.760, 0.196, 0.044],
 [0.163, 0.760, 0.076],
 [0.433, 0.443, 0.125]]
```

UVSPEC15 平均注意力矩阵（seed42）：

```
[[0.532, 0.388, 0.079],
 [0.502, 0.398, 0.100],
 [0.545, 0.432, 0.023]]
```

- 行和为 1；Shared14 近似"对角自注意力"，UVSPEC15 更接近均匀混合；
- **注意力矩阵不是三模态贡献比例**，不能解释为贡献度、因果效应或 XAI 归因。

### 7.4 Label Gate（12981×L×3）

| Task | 标签内熵均值 | 标签内跨样本 SD | 标签间均值 SD |
|---|---:|---:|---:|
| Shared14 | 0.191 | 0.282 | 0.165 |
| UVSPEC15 | 0.115 | 0.353 | 0.198 |

- 标签级门控高度集中（熵 0.115–0.191，上限 1.099）；
- **标签内的样本间差异（0.28–0.35）大于标签间均值差异（0.17–0.20）**，
  说明"每个标签一套权重"的收益被样本级波动主导，这与 §5 的无增益结论一致；
- 权重跨 seed 的主模态同样摆动（IR 0.48–0.59、Raman 0.26–0.50）。

> 全部权重均通过有限性、范围 [0,1]、行和=1、形状、行索引对齐检查。

---

## 8. 容量差异造成的解释局限

| 模型 | 参数量 (L=14) | 相对 best_single 头 |
|---|---:|---|
| 单模态重训头 | 3,598 | — |
| static_weight | 100,497 | 28× |
| sample_gate | 150,161 | 42× |
| generic_attention | 166,542 | 46× |
| label_gate | 209,848 | 58× |
| concat MLP 3m | 400,910 | 111× |

- 门控模型之间的比较**并非容量匹配**：label_gate 比 sample_gate 多约 6 万参数，
  static_weight 比 sample_gate 少约 5 万；
- `capacity_matched_mlp`（C7）与 `concat_proj`（C7）未训练，**本阶段无法把
  "动态路由的收益"与"参数量差异"分离**；
- concat MLP 3m 参数量约为 label_gate 的 1.9 倍，其优势可能部分来自容量；
  反之 sample_gate 的劣势也可能部分来自容量较小。

---

## 9. 实际运行耗时及资源

| 项 | 实测 |
|---|---|
| C3 训练 | 18 run，约 **981 s**（15 个批量 run 895.9 s + 3 个 pilot 85.3 s） |
| C4 训练 | 6 run，**188.7 s**（22.7–39.3 s） |
| 单 run 范围 | 18.2 s – 304.1 s（后者为包含多次早停评估的慢 run） |
| GPU | 与 C2 同级（融合头 < 50 MB 峰值），瓶颈为 CPU memmap + z-score |
| Bootstrap | 2,000 次 × 2 Task × 14 对照，共用 C2-R1 draw matrix |
| 诊断前向 | 每 run 固定 20,000 Train 行（seed 20261208，索引哈希已登记） |

---

## 10. 科学结果边界

1. 全部为 **Validation-only、exploratory**；未访问 Test，不构成确认性证据。
2. **动态门控未超过静态权重、也未超过 concat MLP**：这是本阶段在"无化学语义输入、
   无辅助监督、无容量匹配"条件下的结果，**不能推断"chemistry-aware routing 无效"**——
   真正的化学条件路由在 C5（`chem_label_gate`）才检验。
3. 权重塌缩（sample_gate UV≈0、seed123 纯 Raman；UVSPEC15 45.4% 单模态塌缩）说明
   **门控在当前目标下容易退化为模态选择**，但这不证明某模态无信息。
4. 权重是**学习到的路由系数**，不是因果贡献、置信度或 XAI 归因；attention 矩阵同理。
5. 参数量不匹配（§8）限制了模型间比较的因果解释。
6. **HC3 待完成**（`capacity_matched_mlp` 属 C7）；不得宣称 HC3 已支持或证伪。
7. nitro 区间（Shared14，13 个 Validation 正例）**极不稳定**，其逐标签区间仅作诊断。
8. Train/Val gap 使用固定诊断索引（seed 20261208）计算，不与训练 RNG 共享；
   不用于选模或调参，也不把差距简单归因于融合头过拟合。

---

## 11. 是否具备 C5 人工放行条件

**具备（等待人工批准，本轮不启动 C5）。**

- 24/24 新条件与冻结矩阵 ID 精确一致、参数量一致、概率/阈值/gate 全部通过校验；
- 共用 draw matrix 与统一统计模块复用，未出现第二套 AP 实现；
- 28 条对照（含 10 条指定对照）全部给出点估计、CI、逐次效应量与有效重复标记；
- 历史产物（C1、C2、C2-R1、C3-PRE）未被修改；
- 文档按 §19 规则更新（CHANGELOG 仅追加、历史前缀校验）。

**放行建议**：人工复核"动态门控未超过静态/拼接"的结论表述与容量局限后，
批准启动 C5（chemistry-aware routing，`chem_label_gate` 族）。

---

## 12. 产物清单

`runs/LINE-C-C3-PRE/`：`c3_pre_acceptance.json`、`c2_r1_statistical_errata.json`、
`asset_verification.json`、`regression_report.json`、`code_provenance.json`、
`sensitivity_analysis_corrected.csv`。

`runs/LINE-C-C3/`：18 run 目录 + `code_snapshot/` + `training_summary.json`。
`runs/LINE-C-C4/`：6 run 目录 + `code_snapshot/` + `training_summary.json`。

`runs/LINE-C-C3-C4-ANALYSIS/`：`experiment_inventory.csv`、`validation_metrics.csv`、
`seed_summary.csv`、`per_label_metrics.csv`、`paired_deltas.csv`、
`bootstrap_report.json`、`bootstrap_effects.npz`、`gate_statistics.csv`、
`gate_diagnostics.json`、`gate_cross_seed.json`、`attention_diagnostics.json`、
`sensitivity_analysis.csv`、`code_provenance.json`、`acceptance.json`、`thresholds/`。
