# Line C · C7 正式实验与冻结候选报告

> 日期：2026-12-09
> 范围：结构库恢复、工程补强、12 个正式训练 Run、12 个模态遮蔽干预、联合 Validation 评价、机制分析、HC1–HC6 暂定判定、冻结候选
> **未访问 Test、未写入正式 FREEZE、未启动 C8、未重训 C2–C6、未执行 Git 写操作。**
> 验收：`runs/LINE-C-C7-ANALYSIS/acceptance.json` = **PASS（17/17）**；
> 冻结候选状态：`CANDIDATE_PENDING_INDEPENDENT_REVIEW`

---

## 1. 结构库恢复及身份核验

| 项 | 结果 |
|---|---|
| 来源 | Git `ab1e85d`（只读 `git show`，排他创建 `xb`） |
| 大小 / SHA256 | 28,788,269 B / **`cfd5950d…627a`**（与预期一致） |
| 行数 / 列数 | 129,818（表头 + 129,817）/ 26 |
| row_index | 0…129,816 完整双射 |
| 身份对照 | 与权威 manifest 的 `canonical_smiles` **0 处不一致** |
| 标签重建 | `functional_group_types`（`;` 分隔）重建 14 维标签，**Train / Validation 逐元素完全一致** |
| scaffold | 原表无 `murcko_scaffold` 列；scaffold 由权威 manifest 提供，仅用于 row_index/SMILES 身份对齐 |

报告：`structure_library_restore_report.json`、`structure_library_identity_verification.json`、
`structure_library_provenance.json`。

## 2. 剩余工程缺陷修复

- **验收防覆盖**：`c5_acceptance.py`、`c6_acceptance.py` 移除 `LINE_C_ALLOW_REBUILD_ACCEPTANCE`
  绕过路径，目标存在即拒绝；实测 5 个入口均非零退出，历史 `acceptance.json` 哈希不变
  （`acceptance_overwrite_protection_report.json`）。
- **条件加载器全量重建**：从原始未标准化 Embedding 重算 semantic 与 matched，
  独立重算 Train-only 统计量；三个 Seed 的 Train/Val **逐元素差异 0.0**，统计量差异 0.0，
  permutation 双射、Test 拒绝（`condition_full_reconstruction.json`）。
- **生产路径**：`train_c6.py` 已接入加载器；C7 训练与干预均通过严格资产加载器读取。

## 3. 12 个正式训练 Run

| 配置 | Run | 参数量（Shared14 / UVSPEC15） | Macro-AP（mean±SD） |
|---|---|---|---|
| `concat_proj` | 6 | 104,078 / 104,463 | 0.9830 ± 0.0034 / 0.9787 ± 0.0005 |
| `capacity_matched_mlp` | 6 | 150,350 / 150,543 | 0.9821 ± 0.0034 / 0.9800 ± 0.0009 |

12/12 与冻结矩阵 ID 一致、参数量一致；checkpoint 重载后预测复现；
保存初始化哈希与每 epoch 实际 shuffle 序列哈希（`run_manifest.json`）。

## 4. 容量匹配及投影对照结果

| Task | 对照 | Δ̄ | 95% CI | 判定 |
|---|---|---:|---|---|
| Shared14 | **sample_gate − capacity_matched_mlp（HC3）** | **−0.0116** | [−0.0177, −0.0002] | 动态门控更差 |
| UVSPEC15 | **sample_gate − capacity_matched_mlp（HC3）** | **−0.0117** | [−0.0172, −0.0066] | 动态门控更差 |
| Shared14 | capacity_mlp − concat_mlp_3m | −0.0017 | [−0.0085, +0.0002] | 不可分辨 |
| UVSPEC15 | capacity_mlp − concat_mlp_3m | −0.0007 | [−0.0016, +0.0001] | 不可分辨 |
| Shared14 | concat_proj − concat_mlp_3m | −0.0008 | [−0.0021, −0.0001] | 略低 |
| UVSPEC15 | concat_proj − concat_mlp_3m | −0.0020 | [−0.0030, −0.0008] | 略低 |
| Shared14 | concat_proj − static_weight | +0.0027 | [−0.0003, +0.0049] | 不可分辨 |
| UVSPEC15 | concat_proj − static_weight | +0.0022 | [+0.0013, +0.0032] | 略高 |
| Shared14 | concat_proj − sample_gate | +0.0125 | [+0.0076, +0.0181] | 更高 |
| UVSPEC15 | concat_proj − sample_gate | +0.0103 | [+0.0053, +0.0166] | 更高 |
| Shared14 | concat_proj − best_single | +0.0216 | [+0.0106, +0.0665] | 更高 |
| UVSPEC15 | concat_proj − best_single | +0.0229 | [+0.0142, +0.0332] | 更高 |

容量比：capacity_matched_mlp / sample_gate = **1.0013 / 1.0017**（在 [0.95,1.05] 内）；
但两者在投影、非线性与融合压缩上仍不同，**不构成单因素因果对照**。

## 5. 12 个正式遮蔽条件

| Task | 遮蔽 | 正常 − 遮蔽 Macro-AP | 95% CI |
|---|---|---|---|
| Shared14 | MASK-IR | **+0.2766** | [+0.2618, +0.2918] |
| Shared14 | MASK-UVVIS | **+0.0502** | [+0.0412, +0.0636] |
| UVSPEC15 | MASK-IR | **+0.2850** | [+0.2635, +0.3036] |
| UVSPEC15 | MASK-UVVIS | **+0.0886** | [+0.0797, +0.0979] |

- 12/12 干预来源 checkpoint SHA 与 C5 `chem_label_gate` 一致；
- 遮蔽后扰动被遮蔽 Embedding（UV 另加语义扰动）logits/Gate 变化 **0.0**；
  被遮蔽列权重 0、行和 1、数值有限；
- `mask=None` 与已保存 C5 预测一致；
- 阈值只使用固定 0.5 与正常模型冻结 Val-F1，**未重新拟合**。

## 6. Gate 与真实化学证据的关联

- 逐标签 Gate 权重与逐标签 AP 见 `gate_label_associations.csv`；
- Gate 权重与遮蔽损失的相关（描述性）：
  - Shared14：IR Pearson 0.191 / Spearman 0.213；UV Pearson −0.038 / Spearman 0.515；
  - UVSPEC15：IR Pearson 0.046 / Spearman 0.112；UV Pearson 0.034 / Spearman 0.447；
- 方向不一致、幅度弱，**不支持"高权重=更大遮蔽损失"的稳定结论**；
- 必须注意：遮蔽同时改变输入与路由；UV 遮蔽还删除语义条件；
  推断期遮蔽 **不等于** 重训双模态模型，也不构成真实缺失模态鲁棒性验证。

## 7. 结构子群分析（探索性）

| Task | 子群 | n | 正常−MASK-IR | 正常−MASK-UVVIS |
|---|---|---:|---:|---:|
| Shared14 | heavy_atoms≥8 | 12,603 | 0.276 | 0.050 |
| Shared14 | aromatic_ring≥1 | 2,037 | 0.284 | 0.055 |
| UVSPEC15 | heavy_atoms≥8 | 12,603 | 0.285 | 0.088 |
| UVSPEC15 | aromatic_ring≥1 | 2,037 | 0.240 | 0.126 |

- 子群定义基于恢复结构库的静态字段（重原子数 1–9、芳环数），**非 C0 预登记**，标记探索性；
- `heavy_atoms≤5` 仅 18 行 Validation，样本不足，未分析；
- 未使用全局 scaffold draw 作为子群内抽样；未做子群 Bootstrap。

## 8. HC1–HC6 Validation 暂定判定

| ID | 判定 | 依据 |
|---|---|---|
| HC1 | **部分支持** | concat_proj − best_single 两 Task CI 下界 > 0；多种融合配置方向为正 |
| HC2 | **部分支持** | 3m−2m 在 concat MLP 为正、概率平均为负，依赖融合方式 |
| HC3 | **NOT SUPPORTED** | sample_gate − capacity_matched_mlp = −0.0116 / −0.0117，两 Task CI 均不含 0 |
| HC4 | **部分证据**，独立贡献未获充分支持 | vs matched / permuted_train CI 跨 0，vs permuted_infer 为正 |
| HC5 | **NOT VERIFIED（描述性）** | Gate 与遮蔽损失相关弱且方向不一致 |
| HC6 | **NOT_APPLICABLE** | 两 Task delta_concat 均为正（+0.0029 / +0.0037），负迁移前提不成立 |

## 9. C6-AUX 独立结论

Family5 八组中 7/8 的 95% CI 跨 0，仅 UVSPEC15 concat λ0.1−λ0 约 +0.0010；
辅助任务在 λ>0 时达 0.96–0.98（确实学到辅助任务），但**未获稳定主任务增益**。
Gate 坍缩下降（45.71%→36.93%、66.01%→58.06%）不等于化学证据分工改善。

## 10. 全部主要模型性能及容量比较

Validation Macro-AP（三 Seed 均值）排序：

| Rank | Shared14 | UVSPEC15 |
|---|---|---|
| 1 | concat_mlp_3m 0.9838 | concat_mlp_3m 0.9807 |
| 2 | concat_proj 0.9830 | capacity_matched_mlp 0.9800 |
| 3 | capacity_matched_mlp 0.9821 | concat_proj 0.9787 |
| 4 | chem_label_gate 0.9812 | static_weight 0.9765 |
| 5 | static_weight 0.9803 | · |

参数量：concat_proj 10.4 万、capacity_matched_mlp 15.0 万、sample_gate 15.0 万、
static_weight 10.0 万、chem_label_gate 21.4 万、concat_mlp_3m 40.1 万。

## 11. 预登记研究主模型与性能最佳候选

- **research_primary_model**：C5 `chem_label_gate`（预登记，未替换）；
- **validation_best_performance_candidate**：`concat_mlp_3m`（两 Task 均为 Validation 第一），
  但与前几名差距小、部分配对 CI 接近 0，**不能宣称已证明优越**；
- 两个角色分别登记于冻结候选 `roles` 字段。

## 12. C8 的 180 条评价清单

- 来源：冻结矩阵 `evaluation_rule` 含 `C8_test_once` → **180 条**（144 训练 + 6 best_single +
  24 probavg + 6 permuted_infer）；
- 12 条 `C7_validation_only_mechanism_analysis`（MASK-IR / MASK-UVVIS）**排除**；
- 清单：`c8_expected_evaluation_inventory.csv`（180/180 ID 唯一）；排除清单：
  `c7_validation_only_inventory.csv`（12 条）；
- 本轮未访问任何 Test 数据。

## 13. 候选冻结完整性及已知溯源局限

`runs/LINE-C-C7-FREEZE-CANDIDATE/FREEZE_CANDIDATE.json`：
144/144 训练 checkpoint 路径与 SHA256、config/thresholds 哈希、最佳 Epoch、
协议与 Line B FREEZE 哈希、18 个冻结 Encoder 引用、条件/标签/结构库依赖哈希、C8 180 条清单、
模型角色与阈值政策。

已知局限（已登记）：

- `historical_training_entrypoint_status = unknown`（C6 训练入口字节不可恢复）；
- `shuffle_history_status = reconstructed`（非历史执行记录）；
- 容量匹配仅为近似；全部结论 Validation-only。

## 14. 实际耗时、资源及剩余问题

- C7 训练：12 Run **236.0 s**（13.4–31.0 s），均值 19.7 s；
- 12 个遮蔽干预：约 1 分钟；bootstrap 2,000×2 Task×10 对照；
- 剩余问题：C6 历史源码溯源 unknown、C8 未执行、正式 FREEZE 未写入。

## 15. 四份主文档同步结果

- `CHANGELOG.md`：仅在 2026-12-09 区块增补 C7 工作与结果（单日唯一标题，共 28 个日期、升序）；
- `AGENTS.md`：§2/§16 更新为 C7 完成、144/144、候选冻结待验收、C8 未启动；
- `TODO.md`：C7 标记完成、新增「正式 FREEZE」待办、修正过时推荐顺序、HC3 结论同步；
- `README.md`：状态、Line C C7 结果与边界、下一步更新，HC4 表述修正。

审计：`document_audit/c7_final_document_audit.json`（修改前后快照、SHA256、diff 行数）；
历史前缀 blob `417a6cbc…` 校验 **PASS**。

---

## 产物目录

- `runs/LINE-C-C7/`：12 训练 run（config/log/best_model/best_epoch/probs/labels/row_index/
  thresholds/metrics/manifest/初始化与 shuffle 哈希）+ `conditions/` 12 个干预 + `code_snapshot/`。
- `runs/LINE-C-C7-ANALYSIS/`：结构库三份报告、`final_preflight_acceptance.json`、
  `condition_asset_verification.json`、`condition_full_reconstruction.json`、
  `acceptance_overwrite_protection_report.json`、`experiment_inventory.csv`、
  `validation_metrics.csv`、`seed_summary.csv`、`parameter_comparison.csv`、
  `per_label_metrics.csv`、`paired_deltas.csv`、`bootstrap_report.json`、
  `bootstrap_effects.npz`、`sensitivity_analysis.csv`、`mask_intervention_metrics.csv`、
  `gate_statistics.csv`、`gate_label_associations.csv`、`gate_intervention_consistency.csv`、
  `gate_intervention_correlation.json`、`structure_subgroup_metrics.csv`、
  `hypothesis_evidence_status.csv`、`c6_aux_evidence_summary.md`、
  `train_validation_comparison.csv`、`validation_model_ranking.csv`、
  `c8_expected_evaluation_inventory.csv`、`c7_validation_only_inventory.csv`、
  `code_provenance.json`、`document_change_audit.md`、`acceptance.json`、本报告。
- `runs/LINE-C-C7-FREEZE-CANDIDATE/`：`FREEZE_CANDIDATE.json`、
  `freeze_candidate_inventory.csv`。
