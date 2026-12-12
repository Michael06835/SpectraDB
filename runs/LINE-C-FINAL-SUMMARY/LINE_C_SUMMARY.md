# Line C 总结报告：Chemistry-aware 多模态融合（C0–C8）

> 日期：2026-12-12 ｜ 分类：**FORMAL_TEST_EXPLORATORY**
> 正式预测一次性执行；Bootstrap B=2000；Scaffold 2853（Test）/ 2852（Validation）
> 本报告不因 Test 结果改变模型角色或研究假设。

---

## 1. 研究目标与假设

Line C 检验「按化学证据分工动态融合 IR / Raman / UV-Vis」是否优于固定融合与单模态基线，并在冻结协议下检验六个预登记假设：

| ID | 内容 |
|---|---|
| HC1 | 至少一种多模态融合相对 best_single 有方向稳定的增益 |
| HC2 | UV-Vis 的增量（或负迁移） |
| HC3 | 动态门控优于静态权重与容量匹配 MLP |
| HC4 | 化学语义（UVSPEC15 语义条件）具有独立贡献 |
| HC5 | Gate 与化学标签/结构的一致性（描述性） |
| HC6 | 化学语义缓解 UV 负迁移（负迁移缓解） |
| C6-AUX | 双头辅助监督是否带来主任务收益 |

## 2. 实验设计

- **数据**：QM9S 原始 129,817 分子，完整三模态有效子集 **129,815**；Bemis–Murcko scaffold split（train 103,853 / val 12,981 / test 12,981，scaffold 零重叠）；
- **冻结 Encoder**：18 个 Line B 模型（2 Task × 3 模态 × 3 Seed），256 维 raw embedding + 冻结分类头；
- **融合矩阵**：192 条件 = **144 训练型** + 48 评价/干预；C2 42、C3 18、C4 6、C5 30、C6 36、C7 12；
- **评价条件**：Validation 192（含 12 个 Validation-only 遮蔽）；Test 正式评价 **180**（144 训练 + 6 best_single + 24 probavg + 6 permuted_infer），12 个遮蔽条件不进入 Test；
- **训练政策**：AdamW、lr 1e-3、wd 1e-4、batch 512、≤50 epochs、patience 8、BCE、Val Macro-AP 选模、Train-only z-score、CNN 全冻结；
- **统计**：scaffold-clustered paired bootstrap；Validation 与 Test 各自独立 draw；B=2000；AP/AUROC/F1 的 undefined 政策固定；三 Seed 先配对后平均。

## 3. 模型性能与容量控制（Validation；Test 见 §4）

Validation 三 Seed 平均 Macro-AP（Shared14 / UVSPEC15；参数来自实际冻结 T8）：

| 配置 | 参数量 | Shared14 | UVSPEC15 |
|---|---:|---:|---:|
| concat_mlp_3m | 400,910 / 401,423 | **0.9838** | **0.9807** |
| aux_dualhead_concat λ=1.0 / 0.1 | 408,605 / 408,605 | **0.9841** | **0.9817** |
| concat_proj | 104,078 / 104,463 | 0.9830 | 0.9787 |
| capacity_matched_mlp | 150,350 / 150,543 | 0.9821 | 0.9800 |
| chem_label_gate（研究主模型） | 213,688 / 214,588 | 0.9812 | 0.9623 |
| static_weight | 100,497 / 100,626 | 0.9803 | 0.9765 |
| sample_gate | 150,161 / 150,290 | 0.9705 | 0.9684 |

- **容量对照**：cap/sample 参数量比 1.0013 / 1.0017（合规），但架构在投影、非线性与融合压缩上仍不同，比较不构成单因素因果证据；
- **研究主模型**：`chem_label_gate`（预登记，未因性能替换）；
- **Validation 性能候选**：Shared14 `aux_dualhead_concat λ=1.0`、UVSPEC15 `aux_dualhead_concat λ=0.1`（描述性，非确认性优越）。

## 4. Validation 与 Test 分开评价

- **Validation**（C2–C7，2000 draws）：HC1 方向性支持、HC2 依赖架构、HC3 未支持、HC4 部分证据、HC6 不适用；
- **Test**（C8，一次性）：180 条件、B=2000、2853 scaffolds，Shared14 Macro-AP 有效 1734/2000（**UNSTABLE**），UVSPEC15 2000/2000；
- 两者不混合 CI；Test 结果未用于选择模型、阈值、Seed 或对照。

Test 关键结果（Macro-AP 三 Seed 平均差，95% CI）：

| Task | 对照 | 效应 | CI | n_valid |
|---|---|---|---:|---:|
| Shared14 | mlp3 − best_single | +0.0207 | [+0.0148, +0.0483] | 1734 |
| Shared14 | chem_label_gate − best_single | +0.0135 | [+0.0074, +0.0559] | 1734 |
| Shared14 | sample − capacity | -0.0112 | [-0.0143, +0.0359] | 1734 |
| UVSPEC15 | mlp3 − best_single | +0.0167 | [+0.0115, +0.0284] | 2000 |
| UVSPEC15 | chem_label_gate − best_single | +0.0095 | [+0.0059, +0.0171] | 2000 |
| UVSPEC15 | sample − capacity | -0.0064 | [-0.0109, -0.0046] | 2000 |

## 5. 化学语义三项对照（HC4）

`chem_label_gate − matched`、`− permuted_infer`、`− permuted_train` 三项全部报告：方向不一致、多数 CI 跨 0；Test 上仅少量对照达正向下界。结论：**存在部分独立信息价值，但不足以证明化学语义融合架构整体优越**。

## 6. UV 增量与负迁移（HC2 / HC6）

- 3m−2m：concat MLP 与 concat linear 为正、概率平均为负 → **增益依赖融合架构**；
- `delta_concat > 0`（两 Task）→ 负迁移缓解条件未触发，**HC6 = NOT_APPLICABLE**；`delta_chem`、`delta_mitigation` 及 CI 完整保留。

## 7. 辅助监督（C6-AUX）

- 双头辅助任务确实被学习（λ>0 时辅助 AP 0.96–0.98）；
- Family5 四项 λ 对照多数 CI 跨 0，未获稳定主任务增益；Shared14 敏感性分析存在微小正向证据；
- Gate 坍缩比例下降不等于化学证据分工改善。

## 8. Gate 解释边界（HC5）

- Gate 权重与遮蔽损失相关弱、跨 Seed 方向不一致；
- 遮蔽同时改变输入与路由，UV 遮蔽还删除语义条件；
- **Gate 权重不是因果贡献、不是置信度、不是完整 XAI**；推断期遮蔽不等于重训双模态模型。

## 9. 敏感性分析（S1）

- 支持度加权 Macro-AP（完整 14/15 标签）；
- Shared14 固定排除 nitro 的等权 Macro-AP：主区间不稳定时提供方向性支持；
- UVSPEC15 不适用「排除 nitro」，记为 N/A；
- nitro 逐标签区间标记**极不稳定**。

## 10. UVSPEC15 原始 Encoder 对照（描述性）

**Validation（Line B 冻结 Encoder，IR − Raman）**：
Seed42 −0.0012 [−0.0121, +0.0081]；Seed123 −0.0144 [−0.0268, −0.0041]；Seed2026 −0.0010 [−0.0119, +0.0082]。

**Test（正式预测的冻结 Encoder，Raman − IR，B=2000，supplement 核验）**：
点估计 **+0.00512**，95% CI **[−0.00117, +0.01526]**，n_valid 2000 → CI 跨 0，无方向性结论；
逐 Seed Macro-AP 见 `UVSPEC15_original_encoder_metrics.csv`。

- 两者分区明确区分，未互相替代；
- 该对照为描述性补充，不替代 best_single（Raman），不进入 180 条件或 60 项主对照；
- 使用冻结 Encoder 原始概率，非 single_head 重训。

## 11. 局限性

1. 单一计算数据源（QM9S），未覆盖实验域迁移；
2. Shared14 Test 主区间不稳定（有效重复 1734/2000），结论需谨慎；
3. 容量匹配只控参数量，非单因素因果设计；
4. 6 个 UVSPEC15 IR/Raman Encoder 历史 config 缺失（仅权重）；
5. 三个原始光谱矩阵为本轮首次建立完整性基线（非历史 SHA 恢复）；
6. C6 历史训练入口与 Shuffle 序列不可完全恢复（unknown / reconstructed）；
7. 全部结论为 exploratory，未做多重比较校正，不使用确认性表述。

## 12. 对后续研究的启示

- 固定融合（concat MLP）在 Test 上方向为正（Shared14 +0.0207，UVSPEC15 +0.0167），但 Shared14 主区间不稳定（1734/2000），预登记 S1 敏感性分析支持该方向；
- 动态门控在当前容量与训练预算下未显示优势，容量匹配对照应作为标准配置；
- 化学语义需要更强条件化设计（而非后置拼接）才可能体现独立贡献；
- 辅助监督需与主任务更强的梯度耦合或独立容量，才有望转化为主任务收益；
- 下一步路线（Line D 或外部域迁移）待人工确定，不自动启动训练。

## 13. 归档与可追溯性

- 补充包已导入并核验 19/19：`runs/LINE-C-C8-REPORT-SUPPLEMENT/`（T1/T6/T7/T8/T9/T10/S1/原始 Encoder 对照）。

- 正式预测：`runs/LINE-C-C8-TEST-PREDICTIONS`（一次性锁保留）；
- 修正统计：`runs/LINE-C-C8-TEST-ANALYSIS-R1`（29 份资产 SHA 登记）；
- 旧错误版本：`runs/LINE-C-C8-TEST-ANALYSIS`（保留）；
- 冻结资产：`runs/LINE-C-C8-FINAL-FREEZE/FROZEN.json`（`584b4151…`）；
- 依赖清单：中间版 562 项（`runs/LINE-C-C8-UNIT-C4/dependency_manifest.json`）；**最终冻结版 616 项**（`runs/LINE-C-C8-FINAL-FREEZE/FROZEN.json`），0 blocked / 0 missing；
- 补充包：`LINE-C-C8-REPORT-SUPPLEMENT.zip` 已导入 `runs/LINE-C-C8-REPORT-SUPPLEMENT/`，**19/19 文件 SHA 核验通过**；此前 `BLOCKED_MISSING_ARCHIVE` 状态已解除（保留为历史记录）。

- 归档清单：`runs/LINE-C-ARCHIVE-INVENTORY/archive_inventory.md`。
