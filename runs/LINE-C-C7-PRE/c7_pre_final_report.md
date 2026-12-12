# Line C · C7-PRE 报告（文档整理 · C6 补正 · C7 准备）

> 日期：2026-12-09
> 范围：四份主文档整理、C6 统计/溯源补强、严格条件加载器、遮蔽边界与验收防覆盖、结构库调查、C7 方案准备
> **未启动 C7 正式实验、未执行正式遮蔽干预、未生成最终 FREEZE、未访问 Test、未执行 Git 写操作。**
> 验收：`runs/LINE-C-C7-PRE/c7_pre_acceptance.json` = **PASS（10/10）**

---

## 1. 四份主文档整理及长期规范

| 文档 | 整理内容 | 行数（前→后） |
|---|---|---|
| `CHANGELOG.md` | 五个 2026-12-08 区块合并为唯一 `## 2026-12-08`；`2026-12-09（C6-pre / C6）` 恢复为 `## 2026-12-09` 并并入 C7-PRE；恢复「完成内容 / 当前进度 / 下一步计划」结构 | 407 → 396 |
| `AGENTS.md` | §2 阶段状态结构化（已完成/进行中/未启动/关键状态）；§12 工作方式精简；§16 只保留当前优先级与科研约束；§18/§19 统一文档维护规范 | 616 → 599 |
| `TODO.md` | 合并两条重复 C7 待办为一条完整任务（含前置调查、容量匹配与投影对照、模态遮蔽、机制与子群分析、选模、冻结）；同步 HC4/HC6/C6-AUX 表述与 132/144 进度 | 202 → 199 |
| `README.md` | C6 成果从文件末尾移入 Line C 小节；Line C 按 C0–C6 组织；更新状态、C7 计划与过时边界；时间戳改为 2026-12-09 | 186 → 185 |

长期规范（已写入 AGENTS §19）：

- CHANGELOG 按**自然日**（UTC+8）维护，每日唯一 `## YYYY-MM-DD`；当日可增补，自然日结束后冻结；
- 历史勘误写入**当前**日期区块，不改写旧日期；新日期只追加到末尾；
- AGENTS 仅在阶段/规范/约束变化时定点更新；TODO 随任务状态更新；README 仅在里程碑或状态实质变化时更新；
- 详细数据留在 `runs/` 或 `docs/`，不复制进主文档。

修改前后快照、SHA256、行数/字节数与最小 diff 见 `runs/LINE-C-C7-PRE/document_audit/`，
汇总见 `document_change_audit.md`。

## 2. CHANGELOG 是否恢复按自然日维护

**是。** 当前日期标题为 28 个唯一日期、严格升序（`2026-06-13 … 2026-12-08, 2026-12-09`），
不存在同日多区块；本次合并后 2026-12-08 只保留一个标题。

## 3. 12 月 8 日之前历史内容是否逐字节不变

**是。** 历史前缀重建文件的 LF 规范化 blob SHA-1 = `417a6cbc12d4efc7b663b58f782e0ffe2ce38289`，
与目标一致（`regression_test_report.json` 与 `document_change_summary.json` 双重记录）。

## 4. C6 缺失统计资产是否补齐

| 资产 | 内容 |
|---|---|
| `c6_per_label_bootstrap_effects.npz` | 8 组 Family5 正式对照的 `[2000, L]` 逐标签效应 + 有效标记 |
| `c6_per_label_bootstrap_report.json` | 逐标签 point_estimate / bootstrap_mean / CI / n_valid / support / unstable |
| `c6_exploratory_bootstrap_effects.npz` | 12 组 Task×探索性对照的 `[2000]` Macro-AP 效应 + 有效标记 |
| `c6_exploratory_bootstrap_report.json` | 上述 12 组的点估计、Bootstrap 均值、CI 与有效重复 |
| `c6_statistical_supplement.json` | 缺陷说明、资产哈希、有效重复政策 |

复用原共用 draw（`e52fe758…`，B=2000，2852 scaffold，RNG 20261207）；
主指标有效重复 Shared14=1963、UVSPEC15=2000；未重算已验收的 Macro-AP CI。

## 5. 历史源码与 Shuffle 证据的真实状态

- **训练入口源码**：C6 训练前快照未包含 `train_c6.py`，真实历史执行字节不可恢复 →
  `historical_training_entrypoint_status = "unknown"`；当前源码单独登记，**不冒充历史版本**。
- **Shuffle**：无历史实际记录；按当前源码与 seed 重建的首 epoch 顺序标记为
  `reconstructed`（含 SHA256），不伪造历史 Shuffle 哈希。
- 36 个 Run 的 Gate、row_index、主/辅标签、阈值、辅助预测、诊断索引已补充哈希清单
  （`c6_supplementary_asset_inventory.csv`），未修改历史 Run manifest。

## 6. 严格加载器是否真正接入生产路径

**是。** `training/line_c/condition_loader.py` 逐 Seed 实际核验源 checkpoint、原始 UV Embedding、
权威 row_index、冻结头、replay（≤1e-6）、缓存哈希（对照 `cache/line_c/conditions/manifest.json`）、
统计量、dtype/shape/finite/正标准差、置换双射、Test 拒绝。

`train_c6.py` 已改为经 `load_semantic_conditions()` → `condition_loader.load_conditions()` 读取，
集成测试证明调用链生效且源码中不再存在直接 `np.load(.../semantic_train.npy)`。

## 7. 遮蔽边界及历史验收防覆盖

- **数值边界**：`_mask_weights` 与 attention 归一化改用 dtype 最小正规数；
  `[1e-30,1e-30,1]→[0.5,0.5,0]`、`[1e-30,3e-30,1]→[0.25,0.75,0]`、`[1e-38,0,1]→[1,0,0]`；
  attention 在极端 logits 下被遮蔽 key 严格为 0、行和为 1、无 NaN/Inf；
  C4/C5/C6 实训练 checkpoint 遮蔽扰动测试通过。
- **防覆盖**：`evaluate_fusion.py`、`finalize_c2.py`、`c3c4_finalize.py` 保留显式守卫；
  `c5_acceptance.py`、`c6_acceptance.py` 新增「目标已存在则拒绝」守卫，修订必须输出到新目录；
  实测执行后历史 `acceptance.json` 哈希不变。

## 8. 实际回归测试结果

| 测试 | 结果 |
|---|---|
| C1-R1 负向 | 22/22 |
| C2-pre-R1 架构 | 144/144 参数量一致 |
| AP/阈值算法 | 16/16 |
| 统一统计模块负向 | 20/20 |
| 双头梯度边界 | 14/14 |
| 遮蔽回归（C4/C5/C6） | 27/27 |
| 严格加载器（正/负向） | 29/29 |
| 生产入口集成 | PASS（调用链实际生效） |
| 文档一致性 / CHANGELOG 唯一性与历史完整性 | PASS |
| 总回归 | **PASS** |

## 9. 结构库调查及恢复方案

- 工作区 `processed/qm9s/structures/qm9s_structure_library.csv` **缺失**；
- 但可从 Git 历史 commit `ab1e85d` 恢复：**28,788,269 字节**，
  SHA256 `cfd5950dd290c6f31ad09d12056ba328cd98a76f8cd2ad2528a68a159c20627a`，
  129,818 行（表头 + 129,817），26 列（含 `canonical_smiles`、`functional_group_types`、
  `valid_ir/raman/uvvis/multimodal_complete` 等）；
- 与构建报告（requested/valid = 129817、invalid = 0）一致；配套 atom/bond/groups 标注均在位；
- **恢复方案未执行**：`git show ab1e85d:… > 目标路径`，随后核验 SHA256、行数/`row_index` 双射、
  与 manifest 的 SMILES/scaffold 一致、14 维标签重建一致、仅 Train/Val 参与子群分析；
- 未恢复时结构子群分析标记 **NOT EXECUTED**；C7 的容量匹配与遮蔽干预不依赖该资产。

## 10. C7 正式矩阵及机制分析方案

- 训练型 **12**：`concat_proj` 6（104,078 / 104,463）、`capacity_matched_mlp` 6（150,350 / 150,543）；
- 干预型 **12**：`MASK-IR` 6、`MASK-UVVIS` 6（复用 `chem_label_gate` checkpoint，不重训）；
- 机制分析：HC3 容量匹配比较、HC5 Gate 与标签/子群关联、正负例与 TP/TN/FP/FN 分层、
  跨 Seed 稳定性、遮蔽与标签性能变化、Gate 与干预效应一致性；
- 统计：复用统一统计模块、共用 draw、三阈值口径（0.5 / 冻结 Val-F1 / 重拟合诊断）；
- 明确不做：矩阵外模型、新 λ/损失/正则、提前 C8、提前 FREEZE。

## 11. HC1–HC6 尚未完成的证据

| ID | 暂定结论 | 尚缺 |
|---|---|---|
| HC1 | 部分支持（Validation-only） | C7 容量匹配、C8 Test |
| HC2 | 部分支持，依赖融合方式 | C7 遮蔽干预 |
| HC3 | **NOT EXECUTED** | `capacity_matched_mlp` 训练与比较 |
| HC4 | 部分证据，独立贡献未获充分支持 | C7/C8 |
| HC5 | **NOT EXECUTED** | C7 机制分析 |
| HC6 | **NOT_APPLICABLE** | 条件不成立，无需补做 |
| C6-AUX | 未获稳定主任务增益 | C8（如进入） |

## 12. 最终选模及冻结政策的歧义

登记于 `protocol_ambiguity_register.json`（5 项）：

1. `capacity_matched_mlp` 的探索性定位与 HC3 判定要求是否冲突；
2. 「研究主模型」与「Validation 性能最佳模型」在 C8 的优先次序；
3. 辅助监督 λ 是否可进入最终模型；
4. 是否允许跨架构选模；
5. 结构库缺失时，NOT EXECUTED 是否阻塞整个 C7 还是仅阻塞子群部分。

以上均**未自行决定**，等待人工审批。

## 13. C7 是否具备放行条件

**工程上具备（待人工审核）。** C7-PRE 10/10 通过；训练与干预方案、容量说明、统计口径、
硬门禁与不做清单已准备；历史资产未改动；文档一致。

**但 C7 启动前仍需人工确认**：结构库是否恢复（影响子群分析）、上述 5 项协议歧义、
以及 C7 的正式执行授权。

## 14. 仍需用户决定的事项

1. 是否批准从 `ab1e85d` 恢复 `qm9s_structure_library.csv`（含核验门禁）；
2. 5 项协议歧义的裁定（尤其 HC3 与 `capacity_matched_mlp` 定位、模型角色、λ）；
3. 是否授权启动 C7 正式实验（12 训练 + 12 干预）；
4. C6 历史训练入口 unknown 的接受方式，以及最终 FREEZE 中如何登记该局限。

---

## 产物清单（`runs/LINE-C-C7-PRE/`）

`c7_pre_acceptance.json`、`c6_statistical_supplement.json`、
`c6_per_label_bootstrap_effects.npz`、`c6_per_label_bootstrap_report.json`、
`c6_exploratory_bootstrap_effects.npz`、`c6_exploratory_bootstrap_report.json`、
`c6_code_provenance_supplement.json`、`c6_shuffle_provenance.json`、
`c6_supplementary_asset_inventory.csv`、`condition_asset_verification.json`、
`condition_source_manifest.json`、`semantic_light_assets/`、
`mask_numeric_regression_report.json`、`strict_condition_loader_tests.json`、
`production_loader_integration_report.json`、`acceptance_overwrite_protection_report.json`、
`regression_test_report.json`、`code_change_manifest.json`、
`structure_library_investigation.md`、`structure_library_asset_inventory.csv`、
`structure_library_recovery_plan.md`、`c7_expected_experiment_inventory.csv`、
`c7_execution_plan.md`、`hypothesis_evidence_status.csv`、`c6_aux_evidence_summary.md`、
`c7_model_selection_and_freeze_plan.md`、`protocol_ambiguity_register.json`、
`document_change_audit.md`、`document_audit/`。
