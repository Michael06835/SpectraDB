# C0-A 审计补正报告（C0-B 交付件）

> 归属：`line_c_protocol_v1.0_DRAFT.md` 的前置条件。状态：**CANDIDATE_NOT_FROZEN**。
> 原始产物 `runs/LINE-C-C0-AUDIT/` **保持不变**；本报告的所有结论以补正产物
> `runs/LINE-C-C0-AUDIT-R1/` 为准。

---

## 1. 补正结论摘要

| 项 | R0（原始） | R1（补正） |
|---|---|---|
| 检查数 | 31 | **41** |
| PASS / WARN / FAIL / NOT VERIFIED | 25 / 5 / 0 / 1 | **35 / 3 / 0 / 3** |
| 判定来源 | 部分硬编码 | **全部由观测值计算，异常即 FAIL** |
| 覆盖保护 | `exist_ok=True` | **写前逐项断言不存在，存在即拒绝** |
| Test 表述 | "未对 Test 做任何新的分析"（过强） | **A/B 分类 + 实际访问登记** |
| 复用判定 | "18/18 可复用" | **18/18 通过 stage1–3；stage4–6 待 C1** |
| 参数量 | 1,018,234（口径不明） | **参数 1,016,110 / 含 buffer 1,018,234 / buffer 2,124** |
| 归档验证 | 文字描述 | **逐文件 sha256 + archive_sha256 + git blob 留痕** |
| 负向测试 | 无 | **10 项合成自检全部通过** |

---

## 2. 逐项缺陷与修正

### D1 判定硬编码 → 条件驱动

**R0 证据**：`GIT-05` 的 evidence 只有 `{"self_attested": true}`；`DATA-15` 只有 `{"test_key_touched": false}`；`MODEL-09` 为常量断言。

**R1 修正**：所有检查统一为 `{id, category, stage, status, rule, observed, reason}`；`Auditor.guarded()` 捕获异常并记为 `FAIL`（fail-closed）。首次运行时 `MODEL-11` 因比对逻辑错误（用 Git SHA-1 对象 ID 去比 SHA-256）触发 FAIL 并被拦下，修正后重跑通过——该事件本身证明判定链确实由观测驱动。

### D2 覆盖风险 → 写前断言

**R0 证据**：`out_dir.mkdir(parents=True, exist_ok=True)`。

**R1 修正**：`ensure_absent()` 对每个产物与子目录逐一断言；存在则 `OutputExistsError` 并非零退出。已实测：第二次运行会被拒绝（合成自检第 8 项）。

### D3 Test 边界表述 → A/B 分类

**R0 原文（过强）**：`DATA-15` "未对 Test 做任何新的分析：split 只读取 train/val 键，未索引 test，未计算任何 Test 指标"。

**事实**：R0 对**全库**标签矩阵做过 `np.unique`（覆盖 test 行）、对**全库** manifest 做过 split 计数与重复 SMILES 分组（覆盖 test 行）。这些属于 A 类（完整性/格式/身份），不属于 B 类（推理/性能/阈值/选模），但**不能**因此声称"未读取任何 Test 相关信息"。

**R1 修正**：

| 类别 | 定义 | R0 是否发生 | R1 是否发生 |
|---|---|---|---|
| A | 全库文件完整性、哈希、格式、样本身份 | 是 | 是（文件级哈希 + 身份） |
| B | Test 推理、性能分析、阈值拟合、模型选择 | **否** | **否** |

R1 进一步把标签统计限制到 `train+val` 行（n=116,834），并把实际打开的文件写入 `access_log`；`TEST-01/02` 断言未打开任何 `runs/LINE-B-TEST-*`、未索引 `test` 键。

### D4 CRLF 归一化 → 登记表

**R0**：任何未字节匹配的 side-car 都尝试归一化。

**R1**：仅 `TEXT_SIDECAR_SUFFIX = {.json, .csv}` 且显式 `allow_eol=True` 的文件可归一化；二进制永不归一化；同时保存 `raw_sha256 / normalized_sha256 / archive_sha256 / git_blob_sha`。合成自检第 9/10 项分别验证"未登记 `.txt` 不得归一化"与"登记 `.json` 归一化后匹配"。

### D5 参数量定义

| 口径 | Shared14 | UVSPEC15 |
|---|---:|---:|
| `model.parameters()` | **1,016,110** | **1,016,367** |
| `state_dict` 参数元素（.weight/.bias） | 1,016,110 | 1,016,367 |
| `state_dict` 全部元素（含 BN buffer） | 1,018,234 | 1,018,491 |
| buffer 元素（running_mean/var/num_batches_tracked） | 2,124 | 2,124 |
| **Line C 政策下的可训练参数（Encoder 冻结）** | **0** | **0** |

R0 报告中的"参数量 1,018,234 / 1,018,491"是**含 buffer 的 state_dict 元素总数**，不是可训练参数量。Line C 协议中的"可训练参数量"指融合头新增参数，与上述 Encoder 参数量无关；Encoder 参数量在预算表中单列。

### D6 兼容性分级

| 级 | 内容 | R1 状态 |
|---|---|---|
| stage1 | checkpoint 文件存在 | PASS 18/18 |
| stage2 | 字节级 SHA256 与 FREEZE 一致 | PASS 18/18 |
| stage3 | state_dict 键与形状与当前源码一致 | PASS 18/18 |
| stage4 | `load_state_dict(strict=True)` 实际成功 | **NOT VERIFIED（C1）** |
| stage5 | Embedding 前向成功 | **NOT VERIFIED（C1）** |
| stage6 | Head Replay `max|Δ| ≤ 1e-6` | **NOT VERIFIED（C1）** |

### D7 归档交叉验证

逐文件记录 `sha256`、`archive_sha256`、`git_blob_sha`，并用 `sha1("blob <len>\0"+data)` 复算对象 ID；`FREEZE.json` 内容哈希 = `65a84959…692a0c`，与 `test_access_log` 记录一致（`ARCH-01` PASS）。

**附带发现**：FREEZE 对文本资产使用了两套 EOL 口径——54 个 side-car 记录 LF，B0 protocol 记录 CRLF。证据：`archive_text_hash_convention.json`（55 条）。复核脚本必须按类别处理，不能一刀切。

### D8 合成自检（10 项）

篡改、缺失、row_index 错位、标签列置换、相同输入对照、已存在输出拒绝、未登记文本不归一化、登记文本可归一化——**10/10 按预期**（`self_test_report.json`）。

### D9 派生配置

6 份缺失 `config.json` → 派生副本 + `derived_configs_manifest.json`，标注 `DERIVED / NOT_HISTORICAL`，记录来源 checkpoint SHA256 与派生文件 SHA256。历史哈希记为 `MISSING_UNRECOVERABLE`，**未宣称已验证**。

---

## 3. 修正后的判定表

### 3.1 PASS（35）

Git 4 项（分支/HEAD、无跟踪修改、无预期外未跟踪、冻结 commit 与远端）、归档 2 项、数据 15 项（形状、字节哈希、谱轴、split 规模、val 对齐、两行差异、mask 计数、三模态完整、标签格式、标签哈希、标签正例、样本身份、manifest-split 一致、重复 SMILES、scaffold）、模型 11 项（存在、哈希、静态结构、参数口径、Validation 数组、文本 side-car、标签顺序、跨模一致性、与 split 对齐、派生配置、stage 记录）、Test 3 项、自检 1 项。

### 3.2 WARN（3）

| ID | 内容 | 条件 |
|---|---|---|
| DATA-16 | 原始 prepared manifest 缺失 | 替代文件字段完备（`40d5f029…`），C1 可用 |
| DATA-17 | 结构库主表缺失 | C1/C2 不需要；C7 前恢复 |
| MODEL-08 | 6 份历史 `config.json` 缺失 | 已派生并登记 |

### 3.3 NOT VERIFIED（3）

`MODEL-05` / `MODEL-06` / `MODEL-07`：strict 加载、Embedding 前向、Head Replay，留待 C1。**在 C1 通过前，任何"18/18 可直接复用"的表述都应改为"18/18 通过静态兼容与哈希核验"。**

### 3.4 FAIL（0）

无。所有 WARN/NV 均已定位到具体文件或具体未执行动作。

---

## 4. 对 C0-A 原始结论的修订

| 原始表述 | 修订后表述 |
|---|---|
| "18/18 具备直接复用条件" | "18/18 通过 stage1–3；stage4–6 待 C1 验证" |
| "未对 Test 做任何新的分析" | "未执行 B 类 Test 操作；但 R0 读取了覆盖 test 行的 A 类全库统计" |
| "参数量 1,018,234" | "参数 1,016,110；含 BN buffer 的 state_dict 元素 1,018,234" |
| "54/54 side-car 归档 blob 一致" | 成立，但需补充"protocol 的 FREEZE 哈希为 CRLF 口径" |
| "PASS 25 / WARN 5 / FAIL 0 / NV 1" | "PASS 35 / WARN 3 / FAIL 0 / NV 3"（检查集合扩大） |

---

## 5. 对 C0-B 协议的影响

1. best_single、实验矩阵、统计方案**不依赖**被修正的项（它们依赖 Validation 概率与标签顺序，二者在 R0/R1 中均通过）；
2. C1 的验收清单必须包含 stage4–6（见 `c1_acceptance_checklist.md`）；
3. C1 不得使用 `derived_configs` 冒充历史配置；
4. 任何资产校验脚本必须遵守 EOL 口径规则（§D7）；
5. Test 纪律沿用 A/B 分类：C1–C7 只允许 A 类文件级检查，禁止 B 类。

**结论：C0-A 在数据与模型层面成立（无 FAIL）；补正后的审计可作为 C0-B 的资产依据。**
