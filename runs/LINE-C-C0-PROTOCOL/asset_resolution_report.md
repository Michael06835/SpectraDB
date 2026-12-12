# 历史资产缺口处置报告（C0-B）

> 归属：`line_c_protocol_v1.0_DRAFT.md` §2.3 / §3。状态：**CANDIDATE_NOT_FROZEN**。
> 机器可读证据：`runs/LINE-C-C0-AUDIT-R1/archive_extraction.json`、
> `runs/LINE-C-C0-AUDIT-R1/derived_configs_manifest.json`、
> `runs/LINE-C-C0-AUDIT-R1/archive_text_hash_convention.json`。

---

## 1. 处置原则

1. **只读获取**：所有历史资产通过 `git show archive/line-b-2026-11-20:<path>` 读取，不 checkout、不切换分支、不修改归档。
2. **按需恢复**：只恢复当前阶段（C0-B / C1）实际需要的文件；不恢复、不运行任何可能覆盖历史结果的脚本。
3. **派生必登记**：缺失的配置只能以"派生副本"形式存在，必须记录来源 checkpoint、SHA256、派生方式与新文件哈希，**不得伪装为历史原件**。
4. **缺口的缺口**：无法恢复的文件记录为已知资产缺口，条件放行仅限不影响 C1/C2 的情况。
5. **不重建原始数据**：不重建、不覆盖 `processed/` 下任何文件。

---

## 2. 从归档只读恢复的资产（12 个）

| # | 归档路径 | 字节 | SHA256（内容） | 用途 |
|---|---|---:|---|---|
| 1 | `runs/LINE-B-MANIFESTS/FREEZE.json` | 111,024 | `65a84959…692a0c` | 冻结清单与哈希权威 |
| 2 | `runs/LINE-B-MANIFESTS/test_access_log.json` | 31,434 | `e7b0bd49…740580a` | Test 访问事实（18 条） |
| 3 | `runs/LINE-B-MANIFESTS/B3/code_provenance.json` | 47,769 | `b1c5d2eb…e20e90` | B3 期代码溯源 |
| 4 | `runs/LINE-B-MANIFESTS/B3/b3_export_audit.json` | 1,266 | `07db923f…bd575f` | B3 导出审计 |
| 5 | `runs/LINE-B-MANIFESTS/B3/b3_5b_manifest_verification.json` | 56,398 | `747bb90f…41d114` | B3.5-B manifest 校验 |
| 6 | `docs/experiments/line_b_protocol_draft.md` | 47,769 | `e7f3d97d…755d740`（LF） | B0 v0.2 协议 |
| 7 | `docs/experiments/line_b_b0_asset_audit.md` | 49,585 | `461fe93a…11accd` | B0 资产审计 |
| 8 | `runs/LINE-B-FINAL/line_b_final_report.md` | 15,133 | `286b169b…c4ac6afa` | Line B 最终报告 |
| 9 | `training/line_b/common.py` | 15,007 | `5738a057…a1665e8` | C1 复用的公共模块 |
| 10 | `training/line_b/metrics.py` | 4,147 | `e773f52d…a105ac9` | 指标口径 |
| 11 | `training/line_b/export_line_b_predictions.py` | 39,371 | `a5a7d15f…c8fc26` | 导出器（C1 参考实现） |
| 12 | `training/line_b/evaluate_line_b_multilabel.py` | 23,308 | `c0589397…59cfd` | 评估器（C1 参考实现） |

**完整性校验**：`git show` 得到的字节与 `git rev-parse archive:<path>` 给出的 Git blob 对象 ID 用 `sha1("blob <len>\0"+data)` 复算一致（`ARCH-02` PASS，12/12）。

**关键校验**：`FREEZE.json` 内容 SHA256 = `65a84959356a9a1f7a6e1d6434449f607c75a4c224a17450f3345ba25bb92a0c`，与 `test_access_log.json` 内记录的冻结哈希完全一致（`ARCH-01` PASS）。

> 未恢复：`runs/LINE-B-ANALYSIS/`（62 文件）、`runs/LINE-B-MANIFESTS/` 其余 19 个文件。需要时按同一 `git show` 方式临时读取，不落盘。

---

## 3. 派生配置（6 份）

| 实验 ID | 派生文件 SHA256（前 16） | 来源 checkpoint SHA256（前 16） |
|---|---|---|
| `EXP-IR-003-UVSPEC15-FULL` | `ac171cd4ba75775a` | `68c976d92b1b5f82` |
| `EXP-IR-003-UVSPEC15-SEED123` | `ce388b4d755c0244` | `7a977c63a8d52315` |
| `EXP-IR-003-UVSPEC15-SEED2026` | `c7db330c9adbb7ff` | `410c41d1413f2d1c` |
| `EXP-RAMAN-003-UVSPEC15-FULL` | `5265d46c9ac087f5` | `20e0264f5411dbef` |
| `EXP-RAMAN-003-UVSPEC15-SEED123` | `9db076a229b2ebd3` | `0c693d360c55345f` |
| `EXP-RAMAN-003-UVSPEC15-SEED2026` | `1ac239caf9819179` | `781b47422630899f` |

- 位置：`runs/LINE-C-C0-AUDIT-R1/derived_configs/<run>/config.json`；
- 内容：`checkpoint["config"]` 的 UTF-8 JSON 重序列化（indent=2, LF），外加派生元数据；
- 标记：`"DERIVED": true`、`"NOT_HISTORICAL": true`、`"historical_config_sha256_unavailable": true`；
- 清单：`derived_configs_manifest.json` 记录来源路径、checkpoint SHA256、派生方式、派生文件 SHA256；
- **禁止**：写入 `runs/EXP-*/`；作为"历史原件"引用；声称其哈希等于 FREEZE 记录的 `config.json` 哈希（该哈希当前为 `MISSING_UNRECOVERABLE`）。

---

## 4. 未恢复 / 已确认缺失的资产

| 资产 | FREEZE 记录 | 本地 | 归档分支 | 处置 |
|---|---|---|---|---|
| `processed/qm9s/prepared/qm9s_manifest_prepared.csv` | SHA `e5fd1710…`，13.8 MB | **缺失** | **不存在** | 已知缺口；用替代 manifest，条件放行 |
| `processed/qm9s/structures/qm9s_structure_library.csv` | SHA `945d6308…`，28.9 MB | **缺失** | **不存在** | 已知缺口；C1/C2 不需要，**C7 前必须恢复** |
| 6 份 `runs/EXP-*-003-*/config.json` | 各自 SHA | **缺失** | **不存在** | 已派生（§3），历史哈希标为不可恢复 |
| `runs/LINE-B-ANALYSIS/`（62 文件） | 不在 FREEZE 资产表 | 0 文件 | 存在 | 需要时只读读取 |
| `runs/LINE-B-MANIFESTS/` 其余 19 文件 | 部分在 FREEZE | 仅 1 个 log | 存在 | 需要时只读读取 |

### 4.1 prepared manifest 的条件放行依据

替代文件：`processed/qm9s/prepared/qm9s_manifest_with_modality_validity.csv`

- SHA256：`40d5f0293c3b3259017783cf618867e8d909a0e77f7ef58dade822020e944cf2`（16.7 MB）
- 字段：`row_index, qm9_number, smiles, num_atoms, ir_csv_row, raman_csv_row, uvvis_csv_row, source, data_domain, canonical_smiles, murcko_scaffold, valid_smiles, split, valid_ir, valid_raman, valid_uvvis, valid_multimodal_complete, available_modality_count`
- C1 所需字段全部具备（`row_index / qm9_number / canonical_smiles / murcko_scaffold / split`）；
- 与冻结 split 的一致性已核验：`val` 完全一致；`train` 仅差 `row_index=13998/14000`；
- **限制**：该文件不是 FREEZE 记录的原件，不能用于替代 freeze 哈希校验；报告中必须标注"替代资产"。

### 4.2 结构库缺口的影响

- C1（Embedding 提取与 head replay）完全不依赖结构库；
- C2–C6（融合训练与评价）不依赖结构库；
- **C7 的结构子群分析依赖它**；若届时仍缺失，则结构子群分析必须标记为 `NOT EXECUTED`，不得用 jsonl.gz 临时拼凑后声称等价（除非另立数据重建协议并记录哈希）。

---

## 5. 一个必须记录的哈希口径问题

Line B `FREEZE.json` 对不同类型的文本资产使用了**不同的 EOL 口径**：

| 资产类别 | FREEZE 记录的是 | 数量 | 验证方式 |
|---|---|---|---|
| 模型文本 side-car（prediction_manifest / thresholds / calibration_manifest） | **LF（git blob）** | 54 | `git show` 字节 SHA256 直接匹配 |
| B0 protocol draft | **CRLF（工作区 checkout）** | 1 | 仅 CRLF 归一化后匹配 `713fa92f…` |

- protocol 的 `git show` 原始字节 SHA256 = `e7f3d97d69620eb7fc255f2cf977334dbfcffbec9f4797834cd3caa74755d740`；
- LF→CRLF 归一化后 = `713fa92f5fd1f2134c1512bd2e49f689433a2158d120e41c9460ff5c287dd46a`，与 FREEZE 的 `protocol_sha256` 一致；
- 因此**不能**用单一口径校验所有文本资产；校验器必须按类别分别使用 LF / CRLF / 归一化后哈希；
- 证据：`archive_text_hash_convention.json`（55 条记录）。

---

## 6. C1 前置条件检查

| 条件 | 状态 |
|---|---|
| 18 个 checkpoint 存在且哈希匹配 | ✅ |
| state_dict 静态结构兼容 | ✅ |
| Validation 概率/row_index/labels 可读且哈希匹配 | ✅ |
| 标签顺序权威文件可读 | ✅ |
| 多模态 split 可读（103853/12981） | ✅ |
| Embedding 缓存目录可写（`cache/` 已 gitignore） | ✅（磁盘可用性待 C1 实测） |
| 6 份派生配置可用 | ✅ |
| 结构库主表 | ❌（不阻塞 C1） |
| 原始 prepared manifest | ❌（替代资产满足字段，不阻塞 C1） |

---

## 7. 结论

- **C1 可以启动（在协议冻结后）**：所有阻塞 C1 的资产均存在且可校验；
- **C2–C6 不受缺口影响**；
- **C7 前必须解决结构库主表**，否则结构子群分析降级为未执行；
- 所有缺口均已登记，未用推测填补，未修改任何原始数据。
