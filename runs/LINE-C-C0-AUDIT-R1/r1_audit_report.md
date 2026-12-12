# LINE-C C0-A 补正审计报告（R1）

> **性质**：C0-A 原始产物保持不可变；本目录为独立补正，不覆盖、不修改 `runs/LINE-C-C0-AUDIT/`。
> **执行**：2026-12-07（Asia/Shanghai），仓库 `main`，HEAD `7697f5d3d7007cf17e9217ac68cbcc5e1f36df69`。
> **脚本**：`runs/LINE-C-C0-AUDIT-R1/tools/audit_line_c_c0_r1.py`（只读；唯一写入是本目录）。
> **结果**：41 项检查 — **PASS 35 / WARN 3 / FAIL 0 / NOT VERIFIED 3**；合成自检 **10/10 通过**。

---

## 1. R0 的缺陷与本次修正

| ID | R0 缺陷 | 证据 | R1 修正 |
|---|---|---|---|
| D1 | 多项判定为硬编码，未由条件生成 | `GIT-05` 只有 `{"self_attested": true}`；`DATA-15` 只有 `{"test_key_touched": false}`；`MODEL-09` 为常量断言；`DATA-07` / `MODEL-05` 的结论文本写死 | 全部改为 `rule + observed + reason` 三元组；每个检查包在 fail-closed 包装器中，异常即 FAIL |
| D2 | 输出可被覆盖 | R0 脚本 `out_dir.mkdir(..., exist_ok=True)` | 产物逐项 `ensure_absent()`；已存在即 `OutputExistsError`，进程非零退出；合成自检第 5 项验证 |
| D3 | Test 边界声明过强 | R0 声称"未对 Test 做任何新的分析"，但实际对**全库**标签矩阵做了 `unique` 取值、对**全库** manifest 做了 split 计数与重复 SMILES 分组（覆盖 test 行） | 改为 A/B 分类登记（§4）；R1 把标签统计限制到 `train+val` 行，并记录真实访问日志 |
| D4 | CRLF→LF 归一化无登记范围 | R0 对任意"未字节匹配"的 side-car 都尝试归一化 | 只有 `TEXT_SIDECAR_SUFFIX = {.json, .csv}` 且传入 `allow_eol=True` 的登记文件才归一化；二进制永不归一化；合成自检第 6 项验证 `.txt` 不被归一化 |
| D5 | 参数量定义混淆 | R0 报告"参数量 1,018,234"，实为 `state_dict` 全部张量元素（含 2,124 个 BN buffer） | 分别记录 `model.parameters()` = **1,016,110**、state_dict 参数元素 = 1,016,110、含 buffer 总元素 = **1,018,234**、buffers = 2,124，并断言前三者关系自洽 |
| D6 | 复用判定越级 | R0 `reusable_for_line_c = YES` 仅基于文件存在 + 哈希 + shape，未做 `strict=True` 加载、未做前向、未做 head replay | 拆为 6 级（§3）；stage4–6 明确标为 **NOT VERIFIED / DEFERRED_C1** |
| D7 | 归档交叉验证未逐项留痕 | R0 只在报告文字中写"54/54 一致"，机器产物未保存 blob 证据 | 逐文件记录 `raw_sha256 / normalized_sha256 / archive_sha256 / git_blob_object`（§5），并断言 FREEZE 字节哈希 |
| D8 | 无负向自检 | 无 | 新增 10 项 CPU 合成测试（§6） |
| D9 | 缺失资产未形成派生链 | 只标注"config 缺失" | 生成 6 份 derived config + `derived_configs_manifest.json`，标注 `DERIVED / NOT_HISTORICAL`（§5.2） |

> 说明：R1 首次运行曾因"D7 的 blob 比较写错（用 git SHA-1 object id 去比 FREEZE 的 SHA-256）"触发 `MODEL-11 FAIL`，被 fail-closed 机制拦下；修正后重跑通过。该事件本身证明判定链确实由观测驱动，而非硬编码。

---

## 2. 修正后的判定总表

| 类别 | 检查 | PASS | WARN | FAIL | NOT VERIFIED |
|---|---|---:|---:|---:|---:|
| Git / 工作区 | GIT-01…04 | 4 | 0 | 0 | 0 |
| 归档提取 | ARCH-01…02 | 2 | 0 | 0 | 0 |
| 数据资产 | DATA-01…17 | 15 | 2 | 0 | 0 |
| 模型资产 | MODEL-01…14 | 11 | 1 | 0 | 3（C1 执行） |
| Test 边界 | TEST-01…03 | 3 | 0 | 0 | 0 |
| 合成自检 | SELFTEST-01 | 1 | 0 | 0 | 0 |
| **合计** | **41** | **35** | **3** | **0** | **3** |

**WARN（3）**

| ID | 内容 | 条件放行理由 |
|---|---|---|
| DATA-16 | FREEZE 记录的 `qm9s_manifest_prepared.csv` 本地与归档均不存在 | 替代文件 `qm9s_manifest_with_modality_validity.csv`（SHA256 `40d5f029…`）含 C1 所需全部字段（`row_index / qm9_number / canonical_smiles / murcko_scaffold / split`），无缺字段 |
| DATA-17 | 结构库主表 `qm9s_structure_library.csv` 缺失 | C1/C2 不依赖该表；4 个补充资产（atom/bond/functional_group jsonl.gz + build report）均在。**C7 结构子群分析前必须恢复** |
| MODEL-08 | 6 份历史 `config.json` 缺失（IR-003 ×3、RAMAN-003 ×3），归档分支亦无 | 已生成派生配置并登记来源 checkpoint SHA256；历史 config 哈希标为 `MISSING_UNRECOVERABLE`，**未宣称已验证** |

**NOT VERIFIED（3）**：`MODEL-05`（strict 加载）、`MODEL-06`（Embedding 前向）、`MODEL-07`（Head Replay）——按要求留待 C1 实际执行，C0-B 不做也不声称。

---

## 3. 模型兼容性的六级判定

| 级别 | 内容 | R1 状态 | 依据 |
|---|---|---|---|
| stage1 | checkpoint 文件存在 | PASS 18/18 | `checkpoint_exists` |
| stage2 | checkpoint 字节级 SHA256 与 FREEZE 一致 | PASS 18/18 | 流式哈希 |
| stage3 | state_dict 键集合与形状与当前源码一致 | PASS 18/18 | 与 `SpectrumStructureModel(num_labels, 256).state_dict()` 逐键比对 |
| stage4 | `load_state_dict(strict=True)` 实际成功 | **NOT VERIFIED** | C1 |
| stage5 | Embedding 前向提取成功 | **NOT VERIFIED** | C1 |
| stage6 | Head Replay 数值复现（max\|Δ\| ≤ 1e-6） | **NOT VERIFIED** | C1 |

参数口径（以 `EXP-IR-001-FULL` 为例）：

```
model.parameters()            = 1,016,110
state_dict 参数元素            = 1,016,110   （.weight/.bias）
state_dict 全部元素（含 buffer）= 1,018,234
buffers（BN running_mean/var/num_batches_tracked）= 2,124
param_count_consistent        = True
```

> R0 报告中写作"参数量 1,018,234"不准确：该数字是含 BN buffer 的 state_dict 元素总数，不是可训练参数量。

---

## 4. Test 边界（修正后的准确表述）

### 4.1 A / B 的定义

- **A 类**：全库文件完整性、哈希、格式与样本身份检查（文件级，不产生任何性能结论）。
- **B 类**：Test 样本的模型推理、性能分析、阈值拟合与模型选择。

### 4.2 R0（C0-A）实际访问范围

| 类别 | 内容 |
|---|---|
| A | 三模态光谱、两套标签、名称文件、split、mask、manifest 的全文件 SHA256 |
| A | 标签矩阵 dtype/形状与**全矩阵** `unique` 取值（覆盖 test 行） |
| A | manifest 全库行身份（`row_index` 连续性、`qm9_number` 唯一性） |
| A | 全库 canonical SMILES 重复分组（实际分组结果只落在 train / val 内） |
| A | split 行数统计（含 test = 12,981） |
| **B** | **无** |

> **必须修正的表述**：R0 不能声称"未读取任何 Test 相关信息"。准确说法是：**R0 未执行任何 Test 推理、Test 性能计算、Test 阈值拟合或基于 Test 的模型/seed 选择；但确实读取了覆盖 test 行的全库标签取值与全库行统计。**

### 4.3 R1 实际访问范围

| 类别 | 内容 |
|---|---|
| A | 三模态光谱 / 标签 / 名称 / manifest 的文件级哈希与身份检查 |
| 限制 | 标签统计只用 `train+val` 行（`nontest` 索引，n = 116,834） |
| 限制 | 重复 SMILES 与 scaffold 分析只限 `train/val` |
| 限制 | split 只索引 `train` / `val` 键 |
| 限制 | 未打开任何 `runs/LINE-B-TEST-*` 文件（访问日志断言，`TEST-01` PASS） |
| **B** | **无** |

### 4.4 Line B 的 Test 访问事实（归档依据）

`runs/LINE-B-MANIFESTS/test_access_log.json`（归档 blob，SHA256 `e7b0bd49…`）记录了 **18 条** Test 导出条目，`blind_test_claim = false`，`result_classification = exploratory/post-hoc`。Line C 继承这一边界。

### 4.5 对 C1–C7 的硬约束

1. 不得索引 Test 光谱、标签、预测概率或性能数据用于任何实验决策；
2. Test 只在 C8 按冻结协议导出一次；
3. 任何基于 Test 的模型 / 阈值 / seed / 子群选择均视为协议违规。

---

## 5. 归档提取与派生资产

### 5.1 只读提取（12 个文件）

从 `archive/line-b-2026-11-20`（commit `ab1e85dd…`）用 `git show` 按字节提取到 `sources/`，逐文件记录：

- `sha256`（内容字节）
- `git_blob_sha`（Git 对象 ID）
- `blob_matches_extracted`（用 `sha1("blob <len>\0"+data)` 复算并与对象 ID 比对）

关键校验：`FREEZE.json` 字节 SHA256 = `65a84959356a9a1f7a6e1d6434449f607c75a4c224a17450f3345ba25bb92a0c`，与 `test_access_log.json` 中记录的冻结哈希**完全一致**（`ARCH-01` PASS）。

提取清单：FREEZE、test_access_log、B3 code_provenance、B3 b3_export_audit、B3 b3_5b_manifest_verification、B0 protocol draft、B0 asset audit、Line B final report、`training/line_b/{common,metrics,export_line_b_predictions,evaluate_line_b_multilabel}.py`。

> 未提取、未运行任何可能覆盖历史结果的脚本（`evaluate_raman_*`、`calibrate_*_thresholds`、`finalize_*`）。

### 5.2 派生配置（6 份）

| 项 | 值 |
|---|---|
| 对象 | `EXP-IR-003-UVSPEC15-{FULL,SEED123,SEED2026}`、`EXP-RAMAN-003-UVSPEC15-{FULL,SEED123,SEED2026}` |
| 来源 | 各 checkpoint 内 `["config"]` |
| 位置 | `derived_configs/<run>/config.json`（**不写入 `runs/EXP-*`**） |
| 标记 | `"DERIVED": true`, `"NOT_HISTORICAL": true`, `historical_config_sha256_unavailable: true` |
| 记录 | `derived_configs_manifest.json` 保存 checkpoint 路径、checkpoint SHA256、派生方式、派生文件 SHA256 |
| 边界 | **不声称**历史 `config.json` 哈希已验证；该 6 份的历史哈希仍为 `MISSING_UNRECOVERABLE` |

### 5.3 未恢复项（明确缺口）

- `processed/qm9s/prepared/qm9s_manifest_prepared.csv` — 缺失（用替代 manifest，条件放行）；
- `processed/qm9s/structures/qm9s_structure_library.csv` — 缺失（C7 前恢复）；
- `runs/LINE-B-ANALYSIS/`（62 文件）与 `runs/LINE-B-MANIFESTS/` 的其余 19 个文件 — 未恢复到工作区，需要时用 `git show` 读取。

---

## 6. 合成自检（10 项，全部通过）

| # | 场景 | 期望 | 观测 |
|---|---|---|---|
| 1 | 篡改前对照 | `True`（match） | match = True |
| 2 | 单字节篡改 | `HASH_MISMATCH` | HASH_MISMATCH |
| 3 | 文件缺失 | `MISSING` | MISSING |
| 4 | row_index 错位（roll 1） | `False`（不等） | False |
| 5 | row_index 相同（对照） | `True` | True |
| 6 | 标签列置换 | `False`（support 不等） | False |
| 7 | 标签原样（对照） | `True` | True |
| 8 | 输出目录/文件已存在 | 抛出 `OutputExistsError` | raised |
| 9 | 未登记 `.txt`（CRLF） | `mismatch`（不得归一化） | mismatch |
| 10 | 登记 `.json`（CRLF） | `eol_normalized` | eol_normalized |

产物：`self_test_report.json`。

---

## 7. 与 R0 结论的差异

| 项 | R0 | R1 |
|---|---|---|
| 判定方式 | 部分硬编码 | 全部条件驱动 + fail-closed |
| 检查数 | 31 | 41（新增 ARCH、MODEL-05/06/07 分级、TEST、SELFTEST） |
| PASS/WARN/FAIL/NV | 25 / 5 / 0 / 1 | **35 / 3 / 0 / 3** |
| 参数量 | 1,018,234（口径含 buffer） | 参数 1,016,110；含 buffer 1,018,234；buffer 2,124 |
| 复用结论 | "18/18 可复用" | "18/18 通过 stage1–3；stage4–6 待 C1" |
| Test 表述 | "未对 Test 做任何新的分析"（过强） | A/B 分类 + 明确承认读取了覆盖 test 行的全库统计 |
| 归档验证 | 文字描述 | 逐文件 `sha256/archive_sha256/git_blob` 留痕 |
| 派生 config | 无 | 6 份 + 来源清单 |
| 负向测试 | 无 | 10 项 |

**R1 结论：C0-A 判定在数据与模型层面成立（无 FAIL），但"18/18 可直接复用"应改述为"18/18 通过静态兼容与哈希核验，运行时兼容性待 C1 验证"；Test 边界表述已按实际访问范围更正。**
