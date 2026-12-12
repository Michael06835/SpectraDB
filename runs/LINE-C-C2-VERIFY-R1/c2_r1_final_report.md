# Line C · C2-R1 独立验收补正报告

> 版本：`line-c-v1.0`（冻结协议未修改）
> 日期：2026-12-08
> 范围：统计评价补正（tied-score AP、阈值）、30 个零训练条件核验、全量统计重算、
> 回归测试、资产门禁、文档时间顺序修复。
> **未重训任何模型、未访问 Test、未修改冻结协议、未修改 C2 原始权重/预测/评价产物、未执行 Git 写操作。**
> 判定：**PASS**（`c2_r1_acceptance.json` 12/12 检查通过）

---

## 0. 结论摘要

| 项 | 结果 |
|---|---|
| Bootstrap AP tied-score 缺陷 | 已修复；与 sklearn 两种口径误差 ≤ 1e-10（16/16 测试），真实数据自检 5.6e-17 |
| 阈值缺陷 | 已修复；1,044/1,044 个标签阈值回验通过；598/609 个原保存阈值被修正 |
| 30 个零训练条件 | 全部资产生成并核验（6 best_single + 24 概率平均） |
| 预登记对照 | 26 条（13 对照 × 2 Task），含新增 `probavg_3m − best_single` |
| Bootstrap | 2,000 次、2,852 个 scaffold、共享 draw、draw matrix 22.8 MB 已落盘 |
| 敏感性（排除 nitro） | 0.976303 / 0.988833 / 0.990697，与上层参考一致 |
| 回归测试 | 负向 22/22、C2-pre-R1 144/144、算法 16/16、阈值 5/5 |
| 点估计变化 | AP / AUROC / F1@0.5 与 C2 原始值差异 **0.0** |
| CHANGELOG | 历史前缀 blob `417a6cbc…` 保持不变；新区块已移至末尾；C2-R1 记录追加在末尾 |
| C3 放行 | **具备条件**（等待人工验收批准，本轮不启动 C3） |

---

## 1. 修正前后的 Bootstrap CI

修复点：`fast_ap` / `weighted_ap` / `_macro_w` 原先按**样本**更新 Precision–Recall，
在大量 tied scores（含概率饱和至 1.0）时与 sklearn AP 不等价。C2-R1 改为
**按唯一预测分数分组、仅在组末更新 P/R** 的加权 AP（`training/line_c/bootstrap_ap.py`），
保持重采样多重集等价、固定标签全集、整次 undefined 政策。

**算法核验**：`bootstrap_algorithm_tests.json` 16/16 通过，覆盖全同概率、0/1 饱和、
tie 内混合正负、tie 内顺序交换、零权重/重复权重、无正例/无负例、稀有标签、
真实 C2 概率 + 真实 scaffold draw；与 sklearn 的 `sample_weight` 与"显式重复样本"
两种口径误差均 ≤ 1e-10。

| Task | 对照 | 旧 CI（已作废） | 新 CI（正式） | 点估计 |
|---|---|---|---|---|
| Shared14 | concat MLP 3m − best_single | [+0.0113, +0.0667] | **[+0.0113, +0.0668]** | +0.0225 |
| Shared14 | concat MLP 2m − best_single | [+0.0091, +0.0652] | **[+0.0091, +0.0652]** | +0.0193 |
| Shared14 | concat MLP 3m − 2m | [+0.0009, +0.0055] | **[+0.0009, +0.0055]** | +0.0031 |
| Shared14 | probavg 3m − 2m | [−0.0082, −0.0010] | **[−0.0082, −0.0010]** | −0.0026 |
| UVSPEC15 | concat MLP 3m − best_single | [+0.0153, +0.0355] | **[+0.0153, +0.0355]** | +0.0250 |
| UVSPEC15 | concat MLP 3m − 2m | [+0.0021, +0.0057] | **[+0.0021, +0.0057]** | +0.0037 |
| UVSPEC15 | probavg 3m − 2m | [−0.0105, −0.0017] | **[−0.0105, −0.0017]** | −0.0067 |

- **CI 最大变化 1.1e-4**，方向与显著性表述均未改变；
- 新增两条对照：
  - `single_head_best − best_single` = **−0.0106** [−0.0298, −0.0015]（Shared14）、
    **−0.0129** [−0.0182, −0.0066]（UVSPEC15）；
  - `probavg_3m − best_single` = **+0.0091** [+0.0018, +0.0226]（Shared14）、
    **+0.0106** [+0.0055, +0.0177]（UVSPEC15）。
- 有效重复比例：Shared14 98.15%、UVSPEC15 100%（整次 undefined 规则）；
- **旧 CI 不再作为正式证据**；正式证据为 `c2_r1_bootstrap_report.json`。

---

## 2. 阈值修正数量及指标变化

修复点：`best_f1_thresholds` 改为**唯一分数分组搜索**、并列取较小阈值、
返回前用 `p >= threshold` 回验实际 F1。

| 项 | 数值 |
|---|---|
| 回验标签阈值 | **1,044 / 1,044 通过**（72 条件） |
| 原保存阈值与修正阈值不同的标签 | **598 / 609**（训练条件） |
| 原保存阈值未达真实最优 F1 的条件 | **42 / 42**（训练条件） |
| 以原保存阈值复算 Macro-F1 的最大提升 | **+0.00290590** |
| 汇总表 Macro-F1 与修正阈值的一致性 | 差异 **0.0**（原汇总表本就是评估期重新拟合） |

- 修正阈值资产：`corrected_thresholds/<condition>.json`（72 份），
  记录算法版本、输入预测哈希、原阈值/原实际 F1/修正阈值/修正实际 F1/差值；
- 汇总表 `c2_r1_validation_metrics.csv` 的 `macro_f1_valf1` **引用并使用修正阈值**，
  不在评价时临时重新拟合另一份阈值；
- **未修改 C2 原始 `thresholds.json`**。

---

## 3. 预登记对照是否完整

**完整：26 条 = 13 对照 × 2 Task**，与 C2 阶段适用对照集合一致，并新增
`probavg_3m − best_single`。分组：

| 组 | 对照数 | 内容 |
|---|---|---|
| 融合 − best_single | 6 | concat MLP 3m/2m、concat linear 3m/2m、single_head_best、probavg_3m |
| 融合 − 重训单模态头 | 2 | concat MLP 3m/2m |
| 三模态 − 双模态 | 3 | concat MLP、concat linear、概率平均 |
| MLP − Linear | 2 | 3m、2m |

每条件均给出逐 seed 差值、三 seed 均值与 sample SD（`c2_r1_paired_deltas.csv`），
逐重复有效标记与效应量存于 `bootstrap_effects.npz`，逐标签 CI 与有效重复数存于
`c2_r1_bootstrap_report.json → per_label_ci`。

---

## 4. 30 个零训练条件的实际资产

| 类型 | 数量 | 来源 | 核验 |
|---|---|---|---|
| best_single | 6 | Shared14=IR、UVSPEC15=Raman（**固定，未重新选择**） | 冻结概率 SHA256、row_index、标签顺序、有限性、[0,1] |
| 概率平均（IR+Raman） | 6 | 两模态冻结概率**等权平均** | 同上 + 源文件哈希清单 |
| 概率平均（IR+UVVIS） | 6 | 同上 | 同上 |
| 概率平均（Raman+UVVIS） | 6 | 同上 | 同上 |
| 概率平均（三模态） | 6 | 三模态等权平均 | 同上 |

- 每条件目录：`conditions/<condition>/`，含 `validation_probabilities.npy`、
  `validation_row_index.npy`、`validation_labels.npy`、`thresholds.json`（修正后）、
  `metrics.json`、`source_manifest.json`（源文件哈希、平均方式、创建时间）；
- **平均概率而非 logits**（`source_manifest.json` 显式登记 `average: probabilities (not logits)`）。

---

## 5. 全部回归测试结果

| 测试 | 结果 | 说明 |
|---|---|---|
| C1-R1 负向测试 | **22/22 PASS** | 测试脚本仍用大写键 `features['IR']`，与 Dataset 小写键不一致 → 已改为 `'ir'` 并完整重跑 |
| C2-pre-R1 架构验收 | **PASS** | 144/144 参数量；gate/aux 形状硬门禁；UV 双通路遮蔽 6/6；辅助梯度含主头 bias 12/12 |
| 算法测试（AP） | **16/16 PASS** | 与 sklearn 两种口径 ≤ 1e-10 |
| 阈值测试 | **5/5 PASS** | 全同概率、饱和、tie 混合、稀有标签、真实 C2 |

- C2-pre-R1 输出到 **新目录** `runs/LINE-C-C2-PRE-R1/`，未覆盖原始 C2-pre；
- 验收阶段登记代码哈希（`code_hashes.json`、`code_provenance.json`）；
- `code_provenance.json` 明确标注 **C2 训练期实际代码字节不可恢复 → `unknown`**，
  不以当前源码冒充历史执行版本。

---

## 6. CHANGELOG 历史内容完整性与时间顺序

| 项 | 值 |
|---|---|
| 重排前 SHA256 | `056f6407…`（两区块在顶部） |
| 重排后 SHA256 | `af3e4013…`（历史在前、区块在末尾） |
| 旧历史重建 LF-blob（前/后） | `417a6cbc12d4efc7b663b58f782e0ffe2ce38289` / 同 |
| 追加 C2-R1 记录后 LF-blob | `04ea66a566771acb0d9aa07e1aafc2102ba5647b` |
| 追加后 SHA256 | `c9f1cc26043ac1d164ba8b6abf30ed0930670a0c5e47ce61e9d63d01c044c301` |

- 现在的顺序：`2026-06-13 … 2026-11-20` → `2026-12-08`（协议冻结/C1）→
  `2026-12-08（C1-R1 / C2-pre / C2）` → `2026-12-08（C2-R1 统计补正与文档修复）`；
- 历史条目逐字未改，前缀 blob 与上层给定值完全一致；
- 新增 §19 维护规范：CHANGELOG 只追加、禁置顶/重排/重写/删除/合并/压缩、前后做最小 diff 与
  前缀完整性检查；AGENTS/TODO/README 只允许定点修改；改共享代码必须重跑回归；
  未经授权不得 `git restore/reset/add/commit/push`；
- **已知局限（如实登记）**：首次重排前未保存文件副本，仅有 SHA256 记录；
  因此"块内容未变"由前缀 blob 一致 + 机械行区间搬移共同保证，缺少重排前字节快照。
  另外 C1-R1 负向测试报告因接口修复被原地重跑（22 项、22/22 不变），已登记在
  `document_change_audit.md`。

---

## 7. 科学结论是否改变

**主结论不变，表述被纠正**（全部仍为 Validation-only、exploratory）：

1. **三模态 MLP 相对 best_single 在两个任务上均为 3/3 Seed 正增益**：
   Shared14 +0.0176 / +0.0273 / +0.0225（均值 +0.0225）；
   UVSPEC15 +0.0270 / +0.0237 / +0.0242（均值 +0.0250）。
2. **Shared14 的 UV 增量并非三个 Seed 均为正**：
   Seed42 +0.007317、Seed123 +0.002641、**Seed2026 −0.000527**；
   UVSPEC15 三个 Seed 均为正（+0.002875 / +0.005118 / +0.003179）。
   原先"学习型 concat 的 UV 增量为正"的表述已收敛为"多数 Seed 为正、Shared14 存在
   一个 Seed 的小幅负值"。
3. **固定概率平均加入 UV 稳定降分**（Shared14 −0.0026、UVSPEC15 −0.0067，CI 不含 0）。
4. **训练子样本 Macro-AP 为 0.9995–1.0000（接近 1.0，非严格等于 1.0）**；
   Train/Val gap 存在（约 +0.016–0.023），但**不能仅凭该差距确定二级过拟合的程度与来源**
   ——训练诊断子样本受训练期 RNG 状态影响，已登记该局限，不改变既有训练结果。
5. **重训单模态头 −0.0106 / −0.0129**：best_single 的优势部分来自其原分类头，
   融合比较必须同时报告两类基线。
6. **C2 未验证动态门控或 chemistry-aware routing**（C3–C6 才涉及）。
7. 敏感性（固定排除 `nitro`）：best_single 0.976303、concat_mlp_2m 0.988833、
   concat_mlp_3m 0.990697；3m−best_single +0.014394、3m−2m +0.001864，
   **与上层独立参考值逐位一致**；support-weighted Macro-AP 同向。
8. 点估计未变：AP/AUROC/F1@0.5 与 C2 原始值差异 **0.0**（`original_vs_corrected_metrics.csv`）。

---

## 8. 是否具备 C3 放行条件

**具备（待人工批准，本轮不启动 C3）。**

- 12/12 严格验收检查通过：条件 ID 与冻结矩阵精确对应（不是数量相同即通过）、
  训练/评价分类正确、预测哈希/对齐/FP32/有限性/范围、阈值回验、bootstrap 自检、
  2,852 scaffold、draw matrix 落盘、26 条预登记对照、30 个基线资产完整；
- 原 C2 资产未被修改（只读引用；`source_prediction_inventory.csv` 登记全部哈希）；
- 旧 CI 已作废，正式统计证据齐备；
- 回归测试全部通过，文档时间顺序与历史完整性已修复。

**放行建议**：人工复核本报告第 7 节的表述修正与第 1 节 CI 变化后，批准启动 C3
（generic gating / attention，含容量匹配对照）。在此之前 C3 保持未启动。

---

## 9. 产物清单（`runs/LINE-C-C2-VERIFY-R1/`）

| 文件 | 内容 |
|---|---|
| `c2_r1_acceptance.json` | 12 项严格验收（PASS） |
| `source_prediction_inventory.csv` | 72 条件来源与哈希清单 |
| `corrected_threshold_inventory.csv` | 原始/修正阈值、实际 F1、差值 |
| `corrected_thresholds/*.json` | 72 份修正阈值资产 |
| `conditions/*/` | 30 个零训练条件完整资产 |
| `c2_r1_validation_metrics.csv` | 72 条件指标（使用修正阈值） |
| `c2_r1_seed_summary.csv` | 三 seed mean ± sample SD |
| `c2_r1_per_label_metrics.csv` | 逐标签 AP/AUROC/F1/support/prevalence/阈值回验 |
| `c2_r1_paired_deltas.csv` | 26 条配对差（逐 seed + 均值 + SD） |
| `c2_r1_bootstrap_report.json` | 2,000 次 bootstrap CI + 逐标签 CI |
| `scaffold_draw_matrix.npy` | 2,000 × 2,852 共享 draw（22.8 MB） |
| `bootstrap_draw_manifest.json` | draw 矩阵 SHA256 与口径 |
| `bootstrap_effects.npz` | 逐重复有效标记与效应量 |
| `bootstrap_algorithm_tests.json` | 16 项 AP/阈值算法测试 |
| `threshold_algorithm_tests.json` | 5 项阈值测试 |
| `original_vs_corrected_metrics.csv` | 原/新指标差异表 |
| `sensitivity_analysis.csv` | 排除 nitro、support-weighted |
| `regression_test_report.json` | 回归测试汇总（PASS） |
| `code_provenance.json` | 代码哈希 + C2 训练期代码 unknown |
| `document_change_audit.md` | 文档前后哈希、diff、局限登记 |
