# 历史资产缺口处置报告（draft.2）

> 归属：`line_c_protocol_v1.0_DRAFT.md`（line-c-v1.0）。状态：**FROZEN**（见 `FREEZE.json`）。
> 证据来源：`runs/LINE-C-C0-AUDIT-R1/`（机器产物，保持不变）。本报告不重复 R1 的完整哈希表，
> 只登记 draft.2 相关的处置结论与冻结依赖。

---

## 1. 从归档只读恢复（12 文件，R1 已执行）

`git show archive/line-b-2026-11-20:<path>` 按字节提取到 `runs/LINE-C-C0-AUDIT-R1/sources/`，
逐文件记录 `sha256`、`archive_sha256`、`git_blob_sha`，并用 `sha1("blob <len>\0"+data)` 复算对象 ID。

- `FREEZE.json` 内容 SHA256 = `65a84959356a9a1f7a6e1d6434449f607c75a4c224a17450f3345ba25bb92a0c`
  （与 `test_access_log.json` 记录一致）；
- 12/12 的 blob 自洽（`ARCH-01/02` PASS）；
- 未恢复、未运行任何可能覆盖历史结果的脚本。

> **未恢复**：`runs/LINE-B-ANALYSIS/`（62 文件）与 `runs/LINE-B-MANIFESTS/` 其余 19 文件；
> 需要时按同一方式临时读取，不落盘。

---

## 2. 派生配置（6 份）

| 项 | 值 |
|---|---|
| 对象 | `EXP-IR-003-UVSPEC15-{FULL,SEED123,SEED2026}`、`EXP-RAMAN-003-UVSPEC15-{FULL,SEED123,SEED2026}` |
| 来源 | 各 checkpoint 的 `["config"]` |
| 位置 | `runs/LINE-C-C0-AUDIT-R1/derived_configs/<run>/config.json` |
| 标记 | `DERIVED=true`、`NOT_HISTORICAL=true`、`historical_config_sha256_unavailable=true` |
| 登记 | `derived_configs_manifest.json`：来源 checkpoint 路径 / SHA256、派生方式、派生文件 SHA256 |
| 边界 | 历史 `config.json` 哈希状态 = `MISSING_UNRECOVERABLE`；**不宣称已验证**；**不写入** `runs/EXP-*` |

---

## 3. 未恢复 / 已确认缺失

| 资产 | 本地 | 归档 | 处置 |
|---|---|---|---|
| `qm9s_manifest_prepared.csv` | 缺失 | 不存在 | 已知缺口；替代文件 `qm9s_manifest_with_modality_validity.csv`（SHA256 `40d5f0293c3b3259017783cf618867e8d909a0e77f7ef58dade822020e944cf2`）字段完备，**条件放行** |
| `qm9s_structure_library.csv` | 缺失 | 不存在 | 已知缺口；C1/C2 不需要；**C7 前必须恢复**，否则结构子群分析标记 `NOT EXECUTED` |
| 6 份 `config.json` | 缺失 | 不存在 | 派生（§2） |
| `runs/LINE-B-ANALYSIS/` | 0 文件 | 62 文件 | 按需只读 |

**替代 manifest 的字段**：`row_index, qm9_number, canonical_smiles, murcko_scaffold, split` 全部具备；
与冻结 split 一致性：`val` 完全一致，`train` 仅差 `row_index=13998/14000`。

---

## 4. EOL 哈希口径（冻结依赖，必须随协议登记）

FREEZE 对文本资产使用**两套口径**：

| 类别 | FREEZE 记录 | 数量 | 校验方式 |
|---|---|---|---|
| 模型文本 side-car（prediction_manifest / thresholds / calibration_manifest） | **LF（git blob）** | 54 | `git show` 字节 SHA256 直接匹配 |
| B0 protocol draft | **CRLF（工作区 checkout）** | 1 | 仅 CRLF 归一化后匹配 `713fa92f…` |

- 证据：`runs/LINE-C-C0-AUDIT-R1/archive_text_hash_convention.json`（55 条）；
- **规则**：校验器必须按类别选择口径；二进制资产**永不**做 EOL 归一化；
- 该规则已写入 `FREEZE_CANDIDATE.json → eol_hash_rules`。

---

## 5. 依赖链（`experiment_dependency_registry.json`）

冻结候选必须能解析以下依赖（全部登记哈希）：

1. 协议产物（协议 / 矩阵 / 假设 / SAP / C1 / 资产报告 / 补正报告 / 差异说明 / 架构规格）；
2. 矩阵生成脚本与预检脚本；
3. R1 审计代码与审计结果（`asset_audit_r1.json`、`checkpoint_registry_r1.csv`、`self_test_report.json`）；
4. Line B FREEZE（`65a84959…`）与冻结 commit `ab1e85dd…`；
5. 18 个 checkpoint 的逐模型可解析登记（路径 + SHA256 + label 数 + seed）；
6. 替代 manifest 完整哈希；
7. 6 份派生配置及 provenance；
8. 标签矩阵与名称文件；
9. 三模态光谱矩阵、split、mask；
10. 分类后的 EOL 哈希规则。

任何一项无法解析 → 预检 FAIL → **不得生成可供批准的冻结候选**。

---

## 6. C1 前置条件

| 条件 | 状态 |
|---|---|
| 18 checkpoint 存在 + 哈希匹配 | ✅ |
| state_dict 静态结构兼容 | ✅ |
| Validation 概率/row_index/labels 可读且哈希匹配 | ✅ |
| 标签顺序权威文件可读 | ✅ |
| 多模态 split 可读（103853/12981） | ✅ |
| 6 份派生配置可用 | ✅ |
| 结构库主表 | ❌（不阻塞 C1，阻塞 C7 结构子群） |
| 原始 prepared manifest | ❌（替代满足字段） |

---

## 7. 结论

- C1 在协议冻结后可启动；C2–C6 不受缺口影响；
- C7 前必须解决结构库主表；
- 所有缺口已登记，未用推测填补，未修改原始数据。
