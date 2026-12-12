# Line C · C7-R1 评价补正与 C8-PRE 报告

> 日期：2026-12-09
> 范围：192 条件统一评价、阈值来源修正、排名/参数/统计补充、HC 判定、防覆盖硬化、C8-PRE 管线、候选冻结 R1
> **未访问 Test、未写入正式 FREEZE、未启动 C8、未重训、未执行 Git 写操作。**
> 验收：`runs/LINE-C-C7-VERIFY-R1/acceptance.json` = **PASS（19/19）**；
> C8-PRE：`runs/LINE-C-C8-PRE/c8_pre_acceptance.json` = **PASS（7/7）**

---

## 1. 192 条件统一评价

| 项 | 结果 |
|---|---|
| 条件数 | **192**（144 训练 + 6 best_single + 24 probavg + 6 permuted_infer + 12 MASK） |
| 指标行 | 192；逐标签 **2,784** 行 |
| 解析器 | 按 canonical ID 逐条解析；BEST_SINGLE / PROBAVG 使用 C2-R1 历史目录名映射 |
| 一致性 | 每条预测与权威 Validation row_index、标签逐元素一致；行/列/标签顺序校验通过 |

产物：`experiment_inventory.csv`、`validation_metrics.csv`、`per_label_metrics.csv`、
`seed_summary.csv`、`threshold_source_inventory.csv`、`parameter_comparison.csv`。

## 2. 阈值来源修正（硬门禁）

| 条件类 | 来源 |
|---|---|
| C2 训练型（42） | **C2-R1 修正阈值**（`runs/LINE-C-C2-VERIFY-R1/corrected_thresholds/`） |
| C3–C7 训练型 | 各自模型 `thresholds.json`（Val-F1，已回验） |
| best_single（6） | **Line B 冻结阈值**（`runs/LINE-B-THRESHOLDS/...`） |
| probavg（24） | C2-R1 修正阈值 |
| permuted_infer（6） | 正常 `chem_label_gate` 冻结阈值 |
| MASK（12） | **仅 0.5 + 正常模型冻结阈值，不重拟合** |

- `c8_threshold_registry.csv`：180 条，逐条件记录来源、策略、阈值文件 SHA256；
- `best_single_threshold_diff.csv`：Line B 冻结阈值与 C2-R1 修正阈值的逐 Seed 差异已登记
  （用于人工裁定，不自行择优）；
- 遮蔽 Macro-F1 与上层参考**逐位一致**：Shared14 0.516335 / 0.849361；
  UVSPEC15 0.537980 / 0.702782。

## 3. 性能最佳候选修正

候选范围：正常未干预多模态融合训练配置（排除 single_head、matched、permuted_train、干预）。
**114 个训练 Run，每 Task 19 种配置 × 3 Seed**。

| Task | 排名 | 配置 | Macro-AP |
|---|---|---|---|
| Shared14 | 1 | `aux_dualhead_concat λ=1.0` | **0.984088** |
| Shared14 | 2 | `aux_dualhead_concat λ=0.3` | 0.984040 |
| Shared14 | 3 | `concat_mlp_3m` / `aux_dualhead_concat λ=0`（预测相同） | 0.983834 |
| UVSPEC15 | 1 | `aux_dualhead_concat λ=0.1` | **0.981687** |
| UVSPEC15 | 2 | `aux_dualhead_concat λ=0.3` | 0.981586 |
| UVSPEC15 | 3 | `aux_dualhead_concat λ=1.0` | 0.981248 |

`research_primary_model` 仍为 C5 `chem_label_gate`；
`validation_best_performance_candidate` 分 Task 登记。排名为描述性，不构成确认性优越。

## 4. 参数量修正

严格按 Task + architecture + modalities + λ 解析：

| 配置 | Shared14 | UVSPEC15 |
|---|---:|---:|
| concat_mlp_3m | **400,910** | **401,423** |
| concat_linear_3m | **10,766** | **11,535** |
| concat_proj | 104,078 | 104,463 |
| sample_gate | 150,161 | 150,290 |
| capacity_matched_mlp | 150,350 | 150,543 |

## 5. 统计补充

- 补齐 C7 **20 组**正式对照的 `[B,L]` 逐标签效应、有效标记、support、CI、n_valid
  （`c7_per_label_bootstrap_effects.npz`、`c7_per_label_bootstrap_report.json`），
  复用共用 draw `e52fe758…`，未重算已验收 Macro-AP CI；
- `point_estimate` 与 `bootstrap_mean` 分列；Shared14 有效重复 1963、UVSPEC15 2000；
  nitro 区间标记极不稳定；
- Family1–5 既有正式证据整合于 `hypothesis_evidence_status.csv`。

## 6. HC1–HC6 判定修正

| ID | 判定 | 依据 |
|---|---|---|
| HC1 | **PROVISIONAL_SUPPORTED**（两 Task） | concat_proj − best_single CI 下界 > 0 |
| HC2 | 三配置分别报告 | concat MLP 正、linear 正、probavg 负 |
| HC3 | **NOT SUPPORTED** | sample_gate − capacity_matched_mlp −0.0116 / −0.0117 |
| HC4 | 部分证据，独立贡献未获充分支持 | vs matched/permuted_train 跨 0；permuted_infer 为正 |
| HC5 | 描述性证据，非门槛 | 逐 Seed 相关弱且方向不一致 |
| HC6 | NOT_APPLICABLE | delta_concat 两 Task 均为正 |
| C6-AUX | 未获稳定主增益 | Family5 7/8 CI 跨 0 |

## 7. HC5 与结构子群补充

- 逐 Seed 相关（`gate_per_seed_correlations.csv`）：6 组，不再以汇集 n 冒充独立样本；
- 子群补充（`structure_subgroup_supplement.csv`）：heavy_atoms≥8（n=12,603）、
  aromatic_ring≥1（n=2,037）；heavy_atoms≤5 仅 18 行，未分析；
- UVSPEC15 芳香子群部分标签 AP 未定义，已在逐标签表中如实登记（不填 0）。

## 8. 三点表

`train_validation_test_table.csv`：144 条训练条件，Violation/诊断 20,000 行口径；
Test 列统一 **NOT EXECUTED**。

## 9. 防覆盖与溯源

- 移除 `c3c4_finalize.py` 的环境变量绕过；`c7_acceptance.py` 改为排他创建；
- 5 个入口实测拒绝，历史验收哈希全部不变（`overwrite_protection_report.json`）；
- C6 `historical_training_entrypoint_status=unknown`、`shuffle_history_status=reconstructed` 保留；
- `c7_analysis.py` 历史哈希与当前源码不一致已登记（旧候选不改写）。

## 10. C8-PRE 执行管线

`runs/LINE-C-C8-PRE/`：受控 Test 入口 `require_formal_freeze()` 要求
**正式 FREEZE 状态 = FROZEN + 人工批准凭证 + 输出目录不存在**；
候选状态被拒绝（实测）。180 条件与阈值登记核验；训练入口仍拒绝 Test。
本轮**未读取任何 Test 数据**。

C8 执行方案见 `c8_execution_plan.md`（C8.0 预检 → C8.1 冻结 Encoder 推断 →
C8.2 一次性导出 → C8.3 统计）。

## 11. 候选冻结 R1

`runs/LINE-C-C7-FREEZE-CANDIDATE-R1/FREEZE_CANDIDATE.json`
（状态 `CANDIDATE_PENDING_INDEPENDENT_REVIEW`）冻结：144 checkpoint 与 config、
180 阈值登记及 SHA、C8 清单、Validation-only 排除清单、结构库/manifest/split/标签、
条件缓存 manifest、R_fixed、共用 draw、代码哈希、排名与角色、溯源局限。
原候选保持不变。

## 12. 主文档

CHANGELOG 仅增补 2026-12-09 区块（28 个日期唯一升序，历史 blob `417a6cbc…` PASS）；
AGENTS §2/§16、TODO、README 定点更新为 C7-R1/C8-PRE 完成、候选 R1 待验收、C8 未启动。
审计：`runs/LINE-C-C7-VERIFY-R1/document_audit/c7r1_document_audit.json`。

## 13. 是否具备 C8 启动条件

**尚不具备。** 需：
1. 上层独立验收 C7-R1 与候选冻结 R1；
2. 人工批准写入正式模型 FREEZE（`status=FROZEN`）；
3. 提供人工批准凭证文件；
4. 确认 180 条件、阈值登记与依赖哈希；
5. 批准后 C8 一次性执行，不得中途改模型/阈值/统计代码。

## 14. 剩余硬门禁与待决事项

- best_single 的 Line B 冻结阈值与 C2-R1 修正阈值存在差异，需人工裁定正式口径；
- `heavy_atoms≤5` 子群样本不足（18），未分析；
- C6/C7 历史训练入口源码不可完全恢复（unknown）；
- 候选状态不解锁 Test；正式 FREEZE 需下一次人工批准。

---

## 产物

- `runs/LINE-C-C7-VERIFY-R1/`：本报告、`acceptance.json`、192 条件指标与逐标签、
  `c8_threshold_registry.csv` + manifest、`best_single_threshold_diff.csv`、
  `validation_model_ranking.csv`、`parameter_comparison.csv`、
  `train_validation_test_table.csv`、`gate_per_seed_correlations.csv`、
  `structure_subgroup_supplement.csv`、`hypothesis_evidence_status.csv`、
  `c7_per_label_bootstrap_effects.npz` + report、`overwrite_protection_report.json`、
  `document_audit/`。
- `runs/LINE-C-C7-FREEZE-CANDIDATE-R1/`：`FREEZE_CANDIDATE.json`、库存 CSV。
- `runs/LINE-C-C8-PRE/`：`c8_pre_acceptance.json`、`test_access_guard_report.json`、
  `c8_execution_plan.md`。
