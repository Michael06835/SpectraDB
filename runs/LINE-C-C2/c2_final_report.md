# Line C · C2 基础融合实验报告（Validation-only）

> 版本：`line-c-v1.0`（协议已冻结，未修改矩阵/协议）
> 日期：2026-12-08
> 范围：C1-R1 补强 → C2-pre 架构验收 → C2 基础融合（42 训练 run + 30 评价条件）
> 边界：**仅 Validation**；未访问 Test；不做确认性推断。

---

## 0. 结论摘要

| 项 | 结果 |
|---|---|
| C1-R1 | **PASS**（18/18；负向测试 22/22） |
| C2-pre | **PASS**（144/144 参数量与矩阵一致；0 失败） |
| C2 条件数 | **72**（42 训练 + 30 基线），`c2_acceptance.json` = PASS |
| Shared14 | concat MLP 三模态 Macro-AP **0.9838±0.0039** vs best_single(IR) **0.9613±0.0063**（+0.0225） |
| UVSPEC15 | concat MLP 三模态 **0.9807±0.0013** vs best_single(Raman) **0.9557±0.0005**（+0.0250） |
| 加入 UV（学习型 concat） | 3m−2m **为正**：Shared14 +0.0031 [0.0009, 0.0055]；UVSPEC15 +0.0037 [0.0021, 0.0057] |
| 加入 UV（固定概率平均） | 3m−2m **为负**：Shared14 −0.0026 [−0.0082, −0.0010]；UVSPEC15 −0.0067 [−0.0105, −0.0017] |
| Train/Val | concat MLP 训练子样本 AP 达 1.0000，Val 0.98 → 过拟合信号明确 |

---

## 1. C1-R1 补强

见 `runs/LINE-C-C1-VERIFY-R1/c1_verification_r1_report.md`。要点：

1. **行对齐**：每个模态的 `row_index` 与权威 split 逐元素一致、彼此一致、int64/唯一/范围合法；
   manifest↔缓存交叉校验；局部位置 i 与全局 `row_index[i]` 显式区分；Test 两处拒绝。
2. **Replay 数值安全**：形状/有限性/[0,1]/输出有限性全部前置校验，异常抛错而非返回 0。
3. **独立验收**：36 个 Embedding + 36 个索引 + 18 个统计量文件哈希与 manifest 一致；
   mean/std 由原始 Train 独立重算（偏差 < 5e-7）；replay **0.0**；A10/A11 由证据生成。
4. **负向测试 22/22**：错位、混 Task/Seed、篡改、std 0/NaN、NaN 参考概率、NaN head、
   形状不符、非法 split、缓存不完整、已存在输出、manifest replay=false 等。

---

## 2. C2-pre 架构验收

见 `runs/LINE-C-C2-PRE/c2_pre_report.md`。要点：

- 144 条训练型记录逐条实例化，参数量 **144/144** 与正式矩阵一致；
- logits `[B,L]`、门控 `[B,M]` / `[B,L,M]` / `[B,M,M]`、Softmax 维、行和=1 全部正确；
- λ 同构 12/12；辅助损失梯度边界 12/12（Gate 梯度为 0、投影与辅助头被更新）；
- MASK-UVVIS 同步移除 15 维语义条件（输出对语义输入不变）；
- 两处实现缺陷被拦下并修正（attention 缺投影、aux-chem 头类型），矩阵数字未改。

---

## 3. 实验规模与完整性

| 项 | 值 |
|---|---|
| 训练 run | **42**（2 Task × 3 Seed × 7 配置） |
| 评价条件 | **30**（best_single 6 + 四类概率平均 24） |
| 合计 | **72** |
| 训练总耗时 | 1,394.8 s（均值 33.2 s，13.7–75.8 s） |
| 失败 run | 0（每个 run 均有独立目录、manifest 与哈希） |

---

## 4. 主指标（Validation，三 seed mean ± SD）

### 4.1 Shared14（L=14）

| 条件 | Macro-AP | Macro-AUROC | Micro-F1@0.5 | Macro-F1@0.5 | Macro-F1@ValF1 |
|---|---:|---:|---:|---:|---:|
| best_single（IR 冻结） | 0.9613 ± 0.0063 | 0.9959 | 0.9471 | 0.9167 | 0.9268 |
| single_head IR（重训头） | 0.9508 ± 0.0035 | — | — | — | — |
| single_head Raman | 0.9419 ± 0.0040 | — | — | — | — |
| single_head UV-Vis | 0.5234 ± 0.0029 | — | — | — | — |
| probavg IR+Raman | 0.9730 ± 0.0046 | — | — | — | — |
| probavg IR+Raman+UV | 0.9704 ± 0.0049 | — | — | — | — |
| concat linear IR+Raman | 0.9768 ± 0.0028 | — | — | — | — |
| concat linear 3m | 0.9805 ± 0.0048 | — | — | — | — |
| concat MLP IR+Raman | 0.9807 ± 0.0023 | 0.9974 | 0.9660 | 0.9501 | 0.9584 |
| **concat MLP 3m** | **0.9838 ± 0.0039** | **0.9979** | **0.9696** | **0.9555** | **0.9645** |

### 4.2 UVSPEC15（L=15）

| 条件 | Macro-AP | Macro-AUROC | Micro-F1@0.5 | Macro-F1@0.5 | Macro-F1@ValF1 |
|---|---:|---:|---:|---:|---:|
| best_single（Raman 冻结） | 0.9557 ± 0.0005 | 0.9963 | 0.9352 | 0.9009 | 0.9107 |
| single_head Raman（重训头） | 0.9428 ± 0.0014 | — | — | — | — |
| single_head IR | 0.9341 ± 0.0035 | — | — | — | — |
| single_head UV-Vis | 0.5452 ± 0.0145 | — | — | — | — |
| probavg IR+Raman | 0.9731 ± 0.0017 | — | — | — | — |
| probavg IR+Raman+UV | 0.9664 ± 0.0019 | — | — | — | — |
| concat linear IR+Raman | 0.9693 ± 0.0010 | — | — | — | — |
| concat linear 3m | 0.9739 ± 0.0007 | — | — | — | — |
| concat MLP IR+Raman | 0.9770 ± 0.0022 | 0.9980 | 0.9604 | 0.9377 | 0.9433 |
| **concat MLP 3m** | **0.9807 ± 0.0013** | **0.9983** | **0.9643** | **0.9428** | **0.9490** |

**关键观察**：在冻结 Embedding 上**重新训练单模态头**（0.9508 / 0.9428）**低于**冻结 best_single
（0.9613 / 0.9557）。因此"融合是否超过 best_single"不能只与重训单模态头比较——两种基线都报告。

---

## 5. 配对差与 scaffold bootstrap

2000 次 scaffold-clustered paired bootstrap（RNG 20261207，共享抽样，整次 undefined，
AP 实现与 sklearn 偏差 5.6e-17；Shared14 有效重复 98.15%，UVSPEC15 100%）。

### 5.1 融合 − best_single（Macro-AP）

| Task | 对比 | Δ̄ | 95% CI |
|---|---|---:|---|
| Shared14 | concat MLP 3m − best_single | **+0.0225** | [+0.0113, +0.0667] |
| Shared14 | concat MLP 2m − best_single | +0.0193 | [+0.0091, +0.0652] |
| Shared14 | concat linear 3m − best_single | +0.0191 | [+0.0088, +0.0510] |
| Shared14 | concat linear 2m − best_single | +0.0155 | [+0.0066, +0.0394] |
| UVSPEC15 | concat MLP 3m − best_single | **+0.0250** | [+0.0153, +0.0355] |
| UVSPEC15 | concat MLP 2m − best_single | +0.0213 | [+0.0124, +0.0311] |
| UVSPEC15 | concat linear 3m − best_single | +0.0181 | [+0.0109, +0.0265] |
| UVSPEC15 | concat linear 2m − best_single | +0.0136 | [+0.0075, +0.0206] |

### 5.2 融合 − 重训单模态头

| Task | 对比 | Δ̄ | 95% CI |
|---|---|---:|---|
| Shared14 | concat MLP 3m − single_head(best) | +0.0331 | [+0.0159, +0.0814] |
| Shared14 | concat MLP 2m − single_head(best) | +0.0299 | [+0.0134, +0.0801] |
| UVSPEC15 | concat MLP 3m − single_head(best) | +0.0379 | [+0.0236, +0.0502] |
| UVSPEC15 | concat MLP 2m − single_head(best) | +0.0342 | [+0.0210, +0.0459] |

### 5.3 三模态 − 双模态（UV 增量 / 负迁移）

| Task | 对比 | Δ̄ | 95% CI | 方向 |
|---|---|---:|---|---|
| Shared14 | concat MLP 3m − 2m | +0.0031 | [+0.0009, +0.0055] | 正 |
| Shared14 | concat linear 3m − 2m | +0.0037 | [+0.0009, +0.0093] | 正 |
| Shared14 | probavg 3m − 2m | **−0.0026** | [−0.0082, −0.0010] | **负** |
| UVSPEC15 | concat MLP 3m − 2m | +0.0037 | [+0.0021, +0.0057] | 正 |
| UVSPEC15 | concat linear 3m − 2m | +0.0045 | [+0.0021, +0.0069] | 正 |
| UVSPEC15 | probavg 3m − 2m | **−0.0067** | [−0.0105, −0.0017] | **负** |

> 结论：**UV 的增量价值依赖融合方式**。学习型 concat 能从 UV 获得小幅但方向稳定的增量；
> 固定概率平均加入 UV 会稳定降分。**不能笼统称"UV 有益"或"UV 有害"**，也不能把
> Line B 的单模态劣势直接当作负迁移证据。

### 5.4 MLP − Linear

| Task | 对比 | Δ̄ | 95% CI |
|---|---|---:|---|
| Shared14 | concat MLP 3m − linear 3m | +0.0034 | [+0.0015, +0.0114] |
| Shared14 | concat MLP 2m − linear 2m | +0.0039 | [+0.0012, +0.0189] |
| UVSPEC15 | concat MLP 3m − linear 3m | +0.0069 | [+0.0035, +0.0099] |
| UVSPEC15 | concat MLP 2m − linear 2m | +0.0077 | [+0.0038, +0.0116] |

---

## 6. UV 增量的逐标签变化（3m − 2m，concat MLP，三 seed 平均）

**UVSPEC15**（化学上最相关）——最大正增量集中在共轭/发色团语义：

| 标签 | ΔAP |
|---|---:|
| `donor_acceptor_same_conjugated_system` | **+0.0119** |
| `pi_conjugated_carbonyl` | +0.0095 |
| `has_acceptor_substituted_pi_system` | +0.0070 |
| `pi_conjugated_imine` | +0.0063 |
| `pi_conjugated_nitrile` | −0.0011 |
| `acyclic_conjugated_system` | −0.0008 |

**Shared14**：`nitro` +0.0198（val 仅 11 正例，**极不稳定，不可作为结论**）、`amine` +0.0086、
`ester` +0.0065、`ketone` +0.0061；`c_f_bond` −0.0022。

> 这是**描述性**观察：UV 的增量主要落在 UV 专属共轭标签上，与"UV 承担电子结构证据"的
> 预期一致；但尚未做 gate 分析（C5），不能据此推断机制。

---

## 7. Train/Val 差距（二级过拟合诊断）

| Task | 配置 | Val AP | Train 子样本 AP | Gap |
|---|---|---:|---:|---:|
| Shared14 | concat MLP 3m | 0.9838 | 1.0000 | +0.0162 |
| Shared14 | concat MLP 2m | 0.9807 | 1.0000 | +0.0193 |
| Shared14 | single_head IR | 0.9508 | 0.9854 | +0.0346 |
| Shared14 | single_head UV-Vis | 0.5234 | 0.6259 | +0.1025 |
| UVSPEC15 | concat MLP 3m | 0.9807 | 1.0000 | +0.0193 |
| UVSPEC15 | concat MLP 2m | 0.9770 | 1.0000 | +0.0230 |
| UVSPEC15 | single_head Raman | 0.9428 | 0.9950 | +0.0522 |

- 融合头在训练集上完全拟合（AP=1.0），而 Val 约 0.98 → **二级过拟合确实存在**；
- 但 Val 仍显著高于 best_single，说明增益不是纯训练内拟合；
- C7 必须继续监控，并考虑更强正则/更小容量。

---

## 8. 资源占用

| 项 | 实测 |
|---|---|
| 训练总耗时 | 1,394.8 s（42 run，均值 33.2 s） |
| 单 run 范围 | 13.7 s – 75.8 s |
| 最大 epoch 数 | 50（single head 与 concat linear 常跑满；concat MLP 多早停于 7–30 epoch） |
| 融合头 GPU 峰值 | 28.6 MB allocated / 46.0 MB reserved（batch 512，3m MLP） |
| 瓶颈 | CPU 侧 memmap 读取 + z-score（非 GPU 计算） |
| Bootstrap | 617.9 s（2,000 draws × 2 Task × 7 对照） |

---

## 9. 失败、WARN 与科学边界

**失败**：C2 无失败 run；2 处 C2-pre 架构实现缺陷在验收阶段被拦下并修正（未影响矩阵）。

**WARN**
1. **Validation 乐观偏差**：同一批 Validation 既用于早停/选模，又用于评价与阈值拟合；
   因此上表数值偏乐观，不构成泛化估计。
2. **重训单模态头低于冻结 best_single**：说明 best_single 的优势部分来自其原分类头，
   比较融合时必须同时报告两类基线。
3. **`nitro` 仅 11 个 Validation 正例**：其 ΔAP 不可作为结论。
4. **Train/Val gap 明显**（见 §7）。
5. **环境**：numpy BLAS matmul 仍不可用（0xC06D007F），全部矩阵运算使用 torch。
6. **`c2_acceptance.json` 由 `finalize_c2.py` 重建**：`evaluate_fusion.py` 的计数表达式
   曾把 30 个基线误计为训练 run；已修正脚本并从既有产物重建验收文件，未重跑 bootstrap。

**科学边界**
- 全部为 **Validation-only 阶段性结论**，不是 Test 结论，更不是确认性证据；
- 不得据此修改 C3–C7 的预登记模型或对照；
- 不得把 UV 的"平均为正/为负"表述为普遍结论——它依赖融合方式与标签；
- Positive OR / True Oracle 未参与本阶段判断。

---

## 10. 产物清单

| 文件 | 内容 |
|---|---|
| `c2_experiment_inventory.csv` | 72 条条件清单 |
| `c2_validation_metrics.csv` | 逐条件 × 逐 seed 指标 |
| `c2_seed_summary.csv` | 三 seed mean ± SD |
| `c2_per_label_metrics.csv` | 逐标签 AP/AUROC/F1/support/prevalence/阈值 |
| `c2_paired_deltas.csv` | 11 类配对差 × 2 Task（逐 seed + 均值 + SD） |
| `c2_bootstrap_report.json` | 2,000 次 scaffold bootstrap CI |
| `c2_uv_increment_per_label.csv` | UV 增量的逐标签变化 |
| `c2_acceptance.json` | 72/42/30 计数与自检（PASS） |
| `runs/<experiment_id>/` | 每 run 的 config/log/best_model/probs/thresholds/metrics/manifest |

---

## 11. 是否具备独立验收条件

**具备。**

- 72/72 条件齐全、42 个训练 run 全部成功且参数量与矩阵一致；
- bootstrap 与 AP 实现自检通过（5.6e-17）；
- 所有产物含哈希与 manifest，写前防覆盖；
- 未访问 Test、未修改冻结协议、未改动 Line A/B 模型与 C1 缓存。

**建议人工验收重点**：Validation 乐观偏差的量级、UV 增量依赖融合方式的解释、
Train/Val gap 对 C7 的影响。**C3 未启动，等待人工批准。**
