# Line C · C8-PRE-R2 报告：正式执行程序与全链路回归

> 日期：2026-12-09
> **未访问 Test、未写 FROZEN、未重训、未执行 Git 写操作。**
> 验收：`runs/LINE-C-C8-PRE-R2/acceptance.json` = **PASS（8/8）**

---

## 1. 正式执行命令（已实现，未授权不读 Test）

```bash
# 正式 Test（本轮未执行；需正式 FROZEN + 批准凭证）
python training/line_c/c8_runner.py run-test \
  --freeze runs/LINE-C-C7-FREEZE-CANDIDATE-R3/FREEZE_CANDIDATE.json \
  --approval <approval.json> --out-dir runs/LINE-C-C8

# 同一核心程序的 Validation 全链路（本轮实际执行）
python training/line_c/c8_runner.py run-validation \
  --out-dir runs/LINE-C-C8-PRE-R2/validation-run --bootstrap 20
```

`run-test` 在 `require_frozen()` 通过前不构造 `TestAdapter`：实际拒绝记录
`test_refusal.json`（rc=1，candidate/missing approval）。

## 2. 完整调用链（实际代码）

`c8_runner.py`：

1. `require_frozen()`：schema、FROZEN、**144 唯一 ID**、**180 唯一 C8 ID**、**12 唯一排除 ID**、
   阈值 registry 哈希、依赖路径、逐 checkpoint 哈希、批准人/时间/范围/绑定 SHA；
2. `TestAdapter`：`multimodal_complete_scaffold_split.npz` 的 Test 行（12981）、标签、
   18 个冻结 Encoder 全量 FP32 推断（batch 4096，eval/inference_mode）；
3. semantic = `sigmoid(FrozenHead15(raw_uv))` + Train-only mean/std；
   matched = 同源 raw UV × `R_fixed` + matched 统计量；
   permutation = `default_rng(20261207)` 在**当前 split 内**生成；
4. 180 条件推断（144 训练 + 6 best_single + 24 probavg + 6 permuted_infer）；
5. 每条件保存概率、`probs_sha256`、`row_index_sha256`、正式阈值来源与哈希、双阈值指标；
6. `run_families()`：Family1（8）、Family2（3）、Family3（3）、Family4（2）、
   Family5（3 λ 对照）、HC3 容量对照，逐 Seed 配对后三 Seed 平均，20-draw 工程回归；
7. 排他创建输出目录与文件。

Validation 与 Test 仅通过数据适配器切换；推断、统计、落盘同一核心代码。

## 3. 本轮实际执行结果

| 项 | 实际结果 |
|---|---|
| `run-validation` | **180/180 条件**，20 draws，输出 `conditions_metrics.json`、`families.json`、`run_manifest.json` |
| 统计家族条目 | **40/40 computed**（两 Task 各 20） |
| Family1 | 8/8（concat_mlp、concat_linear、concat_proj、static、sample_gate、generic_attention、label_gate、chem_label_gate vs best_single） |
| Family2 | 3/3（concat_mlp、concat_linear、probavg 的 3m−2m） |
| Family3 | 3/3（vs matched / permuted_train / permuted_infer） |
| Family4 | delta_concat、delta_chem |
| Family5 | λ0.1/0.3/1.0 vs λ0 |
| HC3 | sample_gate − capacity_matched_mlp |

## 4. 六个 permuted_infer 专项复现

按历史路径 **CPU + batch 4096** 重跑 6 个条件：

- **最大绝对差 = 0.0**（逐元素完全一致）；
- 保存 6 个真实概率数组（`cpu_repro_*.npy`）、checkpoint/permutation 哈希、
  AP 历史值与复现值（delta 0.0）。

结论：此前 GPU 回放的 5.04e-6 属**跨设备差异**，CPU 历史路径可精确复现；
正式 Test 将固定设备/batch/数值策略，在评价前冻结。

## 5. 授权负向测试（实际执行）

| 用例 | 结果 |
|---|---|
| 候选状态 | 拒绝 |
| 伪造完整 FROZEN + 144 重复 ID | 拒绝 |
| 空批准人/时间 | 拒绝 |
| 缺失批准凭证 | 拒绝 |
| 输出目录已存在 | 拒绝（排他创建） |

## 6. 冻结候选 R3

`runs/LINE-C-C7-FREEZE-CANDIDATE-R3/FREEZE_CANDIDATE.json`
（`CANDIDATE_PENDING_INDEPENDENT_REVIEW`）绑定：

- 144 checkpoint/config 与实际哈希；**历史训练阈值单列溯源**；
- 180 C8 ID 列表 + 阈值 registry SHA；12 排除 ID 列表；
- `model_threshold_provenance.csv`（唯一评价权威来源）；
- 数据依赖：结构库、manifest、scaffold split、**multimodal complete split**、
  标签与顺序、条件缓存、R_fixed、共用 draw、C2 统一诊断补充表；
- 代码 7 份实际哈希（含 `c8_runner.py`、`c8_pipeline.py`、Encoder、统计、融合、指标）；
- 回归资产 5 份哈希（180 条件、家族、运行清单、置换复现、拒绝记录）；
- 恢复政策：排他目录、已完成条件不重推、失败后不得自动二次 Test。

## 7. 完成度

| 交付 | 状态 |
|---|---|
| `run-test` / `run-validation` 完整程序 | **完成** |
| 180 条件同核心 Validation 全链路 | **完成**（180/180） |
| 六置换 CPU 精确复现 | **完成**（0.0） |
| 正式统计家族 20-draw 回归 | **完成**（40/40） |
| 授权负向测试 | **完成**（5 类） |
| 阈值无歧义登记 | **完成** |
| 候选冻结 R3 | **完成** |
| 真实 Test 执行 | **NOT EXECUTED**（未授权） |
| 正式 2000 次 Test Bootstrap | **NOT EXECUTED**（需 Test） |
| T7 Test 列 | **NOT EXECUTED** |

**Test Bootstrap 的 `run_families` 分支在 TestAdapter 下会拒绝执行**，直到正式批准；
本轮所有 2000 次 Test 统计均为 NOT EXECUTED。
