# Draft.1 → Draft.2 差异说明

> 版本：`line-c-v1.0-draft.1` → `line-c-v1.0-draft.2`
> 目录：`runs/LINE-C-C0-PROTOCOL/`（Draft.1，**不可变**）→ `runs/LINE-C-C0-PROTOCOL-R2/`（Draft.2）
> 日期：2026-12-07

---

## 1. 修订项与修复位置

| # | Draft.1 的问题 | Draft.2 的修复 | 修复位置 | 如何验证 |
|---|---|---|---|---|
| R1 | C5 主模型 `chem_gate` 只输出 `[B,3]`，**未实现"样本 × 结构标签"双重依赖** | 主模型改为 `chem_label_gate`：门控 `[B,L,3]`、融合特征 `[B,L,128]`、逐标签线性头 | `architecture_specification.md` §2.6；`line_c_protocol_v1.0_DRAFT.md` §6 | 架构文档的 Tensor 形状表；C2-pre CPU 实例化验收 |
| R2 | 旧 `chem_gate` 被当作主模型 | 更名 `chem_sample_gate`，降为**权重粒度对照** | §2.5、§4 速查表；矩阵 `fusion_architecture` 列 | 预检 `PF-08`（主模型唯一性） |
| R3 | C5 公平对照不足 | 5 类对照：generic label gate / chem label gate / matched / **train 置换** / **infer 置换** | 协议 §7；矩阵 C5 行 | 预检 `PF-10`（对照完整性） |
| R4 | matched 可能与 chem 共用语义输入 | matched = 同一 Encoder 的 256 维嵌入 + 固定随机投影（seed 20261207）+ Train z-score | 协议 §7.1；架构 §3 | 预检 `PF-11`（条件来源必须不同） |
| R5 | C6 辅助任务 = 主任务（UVSPEC15+UVSPEC15） | 强制相反任务；λ=0 用同架构双头；新增 chem+aux | 协议 §8；矩阵 `aux_task` 列 | 预检 `PF-12`（aux_task ≠ task；λ=0 存在） |
| R6 | HC6 无双模态对照，无法计算缓解量 | 新增 `label_gate_2m`；定义 `delta_mitigation` | 协议 §9；假设注册 HC6 | 预检 `PF-13`（HC6 对照存在） |
| R7 | 参数量公式错误（783 维、768 token、aux 未分 14/15、额外 Encoder 含 buffer） | 全部重算：399 维、3×128 token、aux 7,695/7,182、额外 Encoder 1,016,367 | 架构 §5；矩阵 `trainable_params` | 预检 `PF-15`（公式重算一致性）；C2-pre |
| R8 | Macro-AP undefined 会动态改分母 | 固定标签全集；整次重复 undefined；共享有效集合 | SAP §2 | 预检 `PF-16`（SAP 关键词与规则） |
| R9 | C1 把行重复/零方差判 FAIL、容量硬门禁 2.05 GB±1% | 降为 WARN 并调查；容量按 `shape×itemsize` 逐文件核验；理论值 2,153,484,288 B | C1 清单 §4.1/§4.2 | 预检 `PF-17`（C1 门禁语义） |
| R10 | TEST-03 硬编码 PASS、预检存在关键词式假 PASS | 语义更正 + 预检重写 + 负向合成测试 | `test_boundary_statement_v2.json`；`tools/protocol_preflight.py` | `negative_test_results.json` |
| R11 | 统计显著性用语（Holm） | **删除** Holm 与显著性表述，统一为探索性效应量 + 区间 | SAP §6 | 预检 `PF-18`（不得出现显著/Holm） |
| R12 | Validation 与 Test 结论可能混用 | 两阶段判定：C7 `PROVISIONAL_*` / C8 `EXPLORATORY_*` | 假设注册 `status_vocabulary`；SAP §7 | 预检 `PF-19`（两阶段词表） |
| R13 | 预算 150/114/36 被硬编码在预检 | 预算从矩阵实时计算，不硬编码 | 预检 `PF-06` | 负向测试：篡改矩阵后预算检查失败 |
| R14 | 空集合 `all()` 可能假 PASS | 所有集合检查先断言非空 | 预检工具函数 `_nonempty()` | 负向测试 `empty_matrix` |

---

## 2. 矩阵层面的变化

| 项 | Draft.1 | Draft.2 |
|---|---:|---:|
| 矩阵条目 | 150 | **192** |
| 训练型 | 114 | **144** |
| 仅评估/干预 | 36 | **48** |
| C2 | 42 | 42 |
| C3 | 18 | 18 |
| C4 | 12 | **6**（删除 joint_lowrank 次级项） |
| C5 | 12 | **30** |
| C6 | 18 | **36** |
| C7 | 12 | 12 |

**新增训练项（36）**：`chem_label_gate`（6）、`chem_label_gate_matched`（6）、
`chem_label_gate_permuted_train`（6）、`label_gate_2m`（6）、
`aux_dualhead_chem_label` λ∈{0,0.3}（12）；
**移除（12）**：`joint_lowrank`（6）、`chem_sample_gate_matched`（6）；
**C6 重构（+6）**：λ=0 从"复用 concat"改为独立同架构双头行；
**净变化**：36 − 12 + 6 = **+30**（114 → 144）。

**仅评估/干预（36 → 48）**：`chem_label_gate` 推断置换沿用 draft.1 的 6 条，
新增模态遮蔽诊断 **12** 条（mask IR / mask UV × 2 task × 3 seed）。

---

## 3. 假设层面的变化

| 假设 | Draft.1 | Draft.2 |
|---|---|---|
| HC1 | 单一判定 | C7 暂定 / C8 探索性最终，两阶段分离 |
| HC2 | 3 个配对对照 | 同，但明确"CI 跨 0 = 证据不足" |
| HC3 | 3 个对照 | 同 |
| HC4 | 2 个对照（matched、permuted） | **3 个对照**（+ train 置换） |
| HC5 | 描述性 | 同，增加模态遮蔽干预 |
| HC6 | 未定义双模态对照 | 新增 `label_gate_2m` + `delta_mitigation` + "相对缓解 vs 实际恢复"区分 |

---

## 4. 文档与产物的对应关系

| Draft.1 文件 | Draft.2 对应 | 状态 |
|---|---|---|
| `line_c_protocol_v1.0_DRAFT.md` | 同名（draft.2） | 重写 |
| `experiment_matrix.csv` | 同名 | 重建（192 行） |
| `hypothesis_registry.json` | 同名（schema v2） | 重写 |
| `statistical_analysis_plan.md` | 同名 | 重写 |
| `c1_acceptance_checklist.md` | 同名 | 重写 |
| `asset_resolution_report.md` | 同名 | 更新 |
| `c0_a_correction_report.md` | 同名 | 更新（TEST-03） |
| `protocol_preflight.json` | 同名 | 重建（更强） |
| `FREEZE_CANDIDATE.json` | 同名 | 重建（完整依赖链） |
| — | `architecture_specification.md` | 新增 |
| — | `test_boundary_statement_v2.json` | 新增 |
| — | `experiment_dependency_registry.json` | 新增 |
| — | `draft1_to_draft2_diff.md` | 新增 |

**Draft.1 全部文件未被修改**（SHA256 可在 `experiment_dependency_registry.json` 中核对）。

---

## 5. 未变化的部分

- QM9S 数据、划分（103853/12981）、标签定义、best_single 映射；
- 18 个冻结 Encoder、seeds、FP32/eval/no-grad 政策；
- bootstrap 规模（2000）、RNG（20261207）、scaffold 聚类；
- Test 一次性导出的纪律。
