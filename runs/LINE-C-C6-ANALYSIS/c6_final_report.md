# Line C · C6 辅助化学监督报告

> 版本：`line-c-v1.0`（冻结协议未修改）
> 日期：2026-12-09
> 范围：C6-pre 补正 → C6 36 个正式训练 Run → 联合 Validation 评价
> **未重训 C2–C5、未访问 Test、未修改冻结协议、未执行 Git 写操作、未进入 C7。**
> 验收：`runs/LINE-C-C6-PRE/c6_pre_acceptance.json` = **PASS（10/10）**；
> `runs/LINE-C-C6-ANALYSIS/acceptance.json` = **PASS（13/13）**

---

## 1. C6-pre 修正结果

| 项 | 结果 |
|---|---|
| Family4 点估计 | 改为原始逐 seed 配对差均值；与参考值**逐位一致**（Shared14：0.0031438224 / 0.0063915558 / 0.0032477334；UVSPEC15：0.0037239681 / 0.0010660301 / −0.0026579380）；Bootstrap 均值单列保存 |
| C5 Gate 坍缩 | 程序化生成逐 seed 表与三 seed mean±SD，与参考逐项一致（chem_label_gate 45.71%/66.01%、matched 43.43%/70.80%、permuted_train 30.05%/70.39%、label_gate_2m 52.77%/73.16%、chem_sample_gate 0.74%/30.95%；普通 label_gate 47.74%/67.97%、sample_gate 34.57%/34.35%）；**HC4 改为"部分证据、独立贡献未获充分支持"** |
| 极小权重遮蔽 | `_mask_weights` 弃用 `clamp_min(1e-12)`，改用 dtype 最小正规数：`[1e-30,1e-30,1]`→`[0.5,0.5,0]`、`[1e-30,3e-30,1]`→`[0.25,0.75,0]`；27/27 遮蔽回归通过（12 个已训练 C4/C5 checkpoint × 3 mask、双头模型、注意力、极端坍缩） |
| 干预阈值政策 | 三口径：0.5 / 正常模型冻结阈值（正式次政策）/ 干预后重拟合（oracle-like 诊断）；与参考一致（Shared14 0.962201 / 0.960196 / 0.955095；UVSPEC15 0.940008 / 0.938488 / 0.935997） |
| 条件资产严格核验 | 3/3 seed：UV checkpoint SHA、原始 Embedding SHA、row_index 对齐、语义/匹配/置换 SHA、统计量、std>0 全部通过；replay batch4096 与 512 一致（1.79e-7 / 2.68e-7 / 3.58e-7，均 <1e-6，非 0） |
| 回归 | C1-R1 22/22、C2-pre 144/144、AP/阈值 16/16、共用模块 20/20、遮蔽 27/27、双头梯度 14/14 |

---

## 2. 36 个 Run 是否完整

**完整。** 24 个 `aux_dualhead_concat`（λ=0/0.1/0.3/1.0）+ 12 个 `aux_dualhead_chem_label`（λ=0/0.3），
36/36 ID 与冻结矩阵一致；参数量 36/36 一致（concat 408,605；chem 219,463 / 219,978）；
每 run 保存主/辅任务概率与真实标签、阈值、metrics、manifest 与哈希；chem 模型另存 Gate 张量。

**初始化公平性**：12 个 (Task, Seed, trunk) 组内不同 λ 的初始化 state_dict 哈希**完全相同**
（`dualhead_initialization_report.json`：12/12 组全等）。

---

## 3. 8 组 Family 5 正式对照

| Task | 对照 | 点估计 | Bootstrap 均值 | 95% CI | 有效重复 |
|---|---|---:|---:|---|---:|
| Shared14 | concat λ0.1 − λ0 | −0.0001 | +0.0001 | [−0.0013, +0.0011] | 98.15% |
| Shared14 | concat λ0.3 − λ0 | +0.0002 | −0.0005 | [−0.0115, +0.0017] | 98.15% |
| Shared14 | concat λ1.0 − λ0 | +0.0003 | +0.0000 | [−0.0058, +0.0021] | 98.15% |
| Shared14 | chem λ0.3 − λ0 | +0.0010 | +0.0003 | [−0.0068, +0.0031] | 98.15% |
| UVSPEC15 | concat λ0.1 − λ0 | +0.0010 | +0.0009 | **[+0.0001, +0.0018]** | 100% |
| UVSPEC15 | concat λ0.3 − λ0 | +0.0009 | +0.0008 | [−0.0002, +0.0018] | 100% |
| UVSPEC15 | concat λ1.0 − λ0 | +0.0005 | +0.0005 | [−0.0006, +0.0016] | 100% |
| UVSPEC15 | chem λ0.3 − λ0 | −0.0017 | −0.0017 | [−0.0047, +0.0010] | 100% |

**8 组中仅 1 组（UVSPEC15 concat λ0.1）的 CI 不含 0**，幅度约 +0.001；
其余 7 组 CI 均跨 0。辅助监督在两个 Task 上**没有可分辨的稳定主任务收益**。

---

## 4. 主任务、辅助任务分别表现

| 模型 | Shared14 主任务 | Shared14 辅助 | UVSPEC15 主任务 | UVSPEC15 辅助 |
|---|---:|---:|---:|---:|
| concat λ0 | 0.9838 ± 0.0039 | 0.10–0.16* | 0.9807 ± 0.0013 | 0.16–0.19* |
| concat λ0.1 | 0.9838 ± 0.0032 | 0.958–0.971 | 0.9817 ± 0.0010 | 0.968–0.969 |
| concat λ0.3 | 0.9840 ± 0.0050 | 0.968–0.977 | 0.9816 ± 0.0012 | 0.970–0.972 |
| concat λ1.0 | 0.9841 ± 0.0021 | 0.976–0.979 | 0.9812 ± 0.0013 | 0.972–0.973 |
| chem λ0 | 0.9812 ± 0.0045 | 0.10–0.16* | 0.9623 ± 0.0059 | 0.16–0.20* |
| chem λ0.3 | 0.9822 ± 0.0019 | 0.96–0.97 | 0.9606 ± 0.0065 | 0.96–0.97 |

\* λ=0 时辅助头从未被优化，辅助 AP 接近随机基率——这是 λ=0 设计的预期结果。

辅助任务在 λ>0 时达到 0.96–0.98，说明双头**确实在学习辅助任务**；主任务并未因此提升。

---

## 5. 同构 λ0 对照的公平性

- `concat λ0` 与 C2 `concat_mlp_3m` 的预测**逐元素完全相同**（配对差 0.0000，CI [0,0]）；
- `chem λ0` 与 C5 `chem_label_gate` 同样完全相同（0.0000）；
- 说明同一 Task/Seed 下的初始化、数据顺序、超参与训练路径完全一致，
  λ0 是严格的同架构双头对照，而不是"重训一个单头模型"。

---

## 6. 化学辅助监督是否带来可分辨收益

**没有。** Family 5 的 8 组对照中 7 组 CI 跨 0，唯一显著的 UVSPEC15 `concat λ0.1 − λ0`
仅 +0.0010（[+0.0001,+0.0018]）。`chem λ0.3` 在 Shared14 +0.0010（CI 跨 0）、UVSPEC15 −0.0017（CI 跨 0）。

探索性比较（跨架构，不能替代 Family 5）：

| Task | 对照 | 点估计 | 95% CI |
|---|---|---:|---|
| Shared14 | concat λ1.0 − C2 concat MLP | +0.0003 | [−0.0058,+0.0021] |
| UVSPEC15 | concat λ0.1 − C2 concat MLP | +0.0010 | [+0.0001,+0.0018] |
| Shared14 | chem λ0.3 − C5 chem_label_gate | +0.0010 | [−0.0068,+0.0031] |
| UVSPEC15 | chem λ0.3 − C5 chem_label_gate | −0.0017 | [−0.0047,+0.0010] |

---

## 7. 辅助监督对 Gate 坍缩的影响

chem 双头（样本–标签对，max weight>0.99）：

| Task | λ0 | λ0.3 | 变化 |
|---|---:|---:|---:|
| Shared14 | 43.23% / 62.67% / 31.22%（三 seed） | 32.65% / 46.18% / 31.95% | 平均 45.71% → 36.93% |
| UVSPEC15 | 70.21% / 66.59% / 61.23% | 67.54% / 49.94% / 56.69% | 平均 66.01% → 58.06% |

辅助监督**降低了样本–标签对坍缩比例**（两个 Task 平均下降约 8–9 个百分点），
但这是否代表"更好的化学证据分工"**不能由此推断**——辅助损失通过共享投影间接影响 Gate，
并未直接更新 Gate MLP，也不保证权重更符合化学语义。

---

## 8. 逐标签变化及 Train/Val gap

- 逐标签 AP 与 support 见 `per_label_metrics.csv`；Family 5 的 [B,L] 逐标签效应与有效标记保存在
  `bootstrap_effects.npz`（键 `<task>|<contrast>` 与其 `|valid`）；
- 主任务增益/下降主要集中在哪些标签：见 `sensitivity_analysis.csv` 与逐标签表；
- Train/Val gap：诊断采用固定 20,000 行（seed 20261208，索引 SHA `ed7e976a…`），
  双头模型训练主任务损失持续下降而 Validation 主任务 Macro-AP 在 0.98 附近饱和，
  gap 与 C2/C5 同级；**不将 gap 简单归因于辅助监督**。

---

## 9. 实际耗时及资源

| 项 | 实测 |
|---|---|
| C6 训练 | 36 run，**1,944.0 s**（均值 54.0 s，19.7–158.7 s） |
| concat 双头 | 约 20–40 s/run |
| chem 双头 | 约 76–159 s/run（含语义加载） |
| 语义条件 | 复用 C5 缓存（未重建） |
| Bootstrap | 2,000 × 2 Task × 10 对照，共用 draw matrix |
| GPU | 与 C5 同级（融合头 < 60 MB） |

---

## 10. 工程与科学局限

1. **辅助监督未带来稳定收益**：8 组中 7 组 CI 跨 0；不得据此宣称辅助监督有效或无效。
2. **辅助头在 λ=0 时接近随机**：这是设计使然，不能作为"辅助任务难"的证据。
3. **容量差异**：concat 双头 40.9 万参数、chem 双头 21.9 万，与单头模型不完全可比；
   跨架构比较仅作探索性。
4. **λ 网格有限**：只覆盖预登记的 4 个 / 2 个 λ，不能推断最优 λ。
5. **C6 未新增 HC 编号**；HC1–HC6 注册表未修改。
6. **C7 前置依赖**：`qm9s_structure_library.csv` 的来源与完整性仍需恢复（本轮仅登记状态，未启动 C7）。

---

## 11. 是否具备 C7 人工放行条件

**具备（等待人工批准，本轮不启动 C7）。**

- C6-pre 10/10、C6 13/13 严格检查通过；
- 36/36 ID、参数量、产物哈希、主/辅标签与索引对齐、阈值回验、初始化公平性全部通过；
- 历史资产（C1–C5、C5-PRE、C6-PRE）未被修改；
- CHANGELOG 仅末尾追加并通过字节前缀校验。

**放行建议**：人工复核"辅助监督无稳定收益"与"坍缩下降不等于机制改善"的表述，
并在 C7 前恢复结构库主表后，再批准启动 C7（正式遮蔽评价与模型冻结）。

---

## 12. 产物清单

- `runs/LINE-C-C6-PRE/`：`c6_pre_acceptance.json`、`c5_statistical_errata.json`、
  `condition_asset_verification.json`、`mask_regression_report.json`、
  `dualhead_gradient_boundary_report.json`、`dualhead_initialization_report.json`、
  `regression_report.json`。
- `runs/LINE-C-C6/`：36 run 目录 + `code_snapshot/`。
- `runs/LINE-C-C6-ANALYSIS/`：`experiment_inventory.csv`、`validation_metrics.csv`、
  `auxiliary_metrics.csv`、`seed_summary.csv`、`per_label_metrics.csv`、
  `paired_deltas.csv`、`bootstrap_report.json`、`bootstrap_effects.npz`、
  `gate_statistics.csv`、`gate_diagnostics.json`、`sensitivity_analysis.csv`、
  `code_provenance.json`、`acceptance.json`、`thresholds/`。
