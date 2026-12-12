# Line C · C0-A 只读资产审计报告

> **阶段**：Line C / C0-A（只读审计）
> **日期**：2026-12-07（Asia/Shanghai）
> **仓库**：`E:\Projects\曦源计划\数据\SpectraDB`，分支 `main`，HEAD `7697f5d3d7007cf17e9217ac68cbcc5e1f36df69`
> **机器可读产物**：`asset_audit.json`、`checkpoint_registry.csv`、`data_alignment_audit.json`、`embedding_feasibility.md`
> **复现脚本**：`tools/audit_line_c_c0.py`（只读）

---

## 0. 只读声明

本轮**只做读取**，未执行以下任何一项：

- 训练、微调、BN 重估、阈值重拟合；
- 任何新的 forward / 推理（18 个 checkpoint 只读取 `state_dict` 形状与元数据）；
- 任何 Test 样本、Test 标签、Test 预测、Test 指标的读取或计算（split 只索引 `train` / `val` 两个 key）；
- 对 `runs/`、`processed/`、`metadata/`、`docs/` 的写入（唯一写入是新建的 `runs/LINE-C-C0-AUDIT/`）；
- Git `add` / `commit` / `push` / `checkout` / 分支切换 / 工作区清理。

校验口径：二进制资产用文件 SHA256 对比 Line B `FREEZE.json`；文本 side-car 额外做 CRLF→LF 归一化后比对（原因见 §4.5）。

---

## 1. 结论摘要

| 维度 | 判定 | 一句话依据 |
|---|---|---|
| Git 与工作区 | **PASS（有 WARN）** | 工作区干净；冻结 commit `ab1e85dd` 存在且为归档分支 tip 并已推送；但 Line B 代码与部分 manifest 不在 `main` |
| 数据资产 | **PASS（有 WARN）** | 三模态光谱、两套标签、split、mask 的 SHA256 全部与 FREEZE 一致；两个 Freeze 引用的文件本地缺失 |
| 18 个冻结模型 | **PASS** | 18/18 checkpoint SHA256 完全匹配；18/18 可直接复用；6 份 `config.json` 缺失（配置内嵌于 checkpoint） |
| Embedding 提取 | **PASS** | `forward()` 直接返回 256 维 embedding，位于分类头之前、无 Dropout，无需改源码 |
| 标签泄漏 | **PASS** | scaffold train–val 交集 = 0；train–val SMILES 交集 = 0；83 组重复 SMILES 全部落在单一 split 内 |
| Test 边界 | **WARN（不可消除）** | Test 已在 Line B 之前被打开；Line C 的 Test 结果只能是 exploratory/post-hoc |

审计项总计：**PASS 25 / WARN 5 / FAIL 0 / NOT VERIFIED 1**（共 31 项，明细见 `asset_audit.json.checks`）。

---

## 2. 仓库与归档状态

| 项 | 值 | 判定 |
|---|---|---|
| 当前分支 | `main` | PASS |
| HEAD | `7697f5d3d7007cf17e9217ac68cbcc5e1f36df69`（`Update AGENTS.md`） | PASS |
| 工作区 | clean（`git status --porcelain` 为空） | PASS |
| Line B 冻结 commit | `ab1e85dd0274e803bae074fc19acce47f6feb142`，2026-11-20 06:59:23 +0800，`chore(line-b): archive finalized B0-B5 research assets` | PASS |
| 冻结 commit 是否为归档分支 tip | 是（`archive/line-b-2026-11-20` → `ab1e85dd`） | PASS |
| 远端归档 | `origin/archive/line-b-2026-11-20` = `ab1e85dd`（已推送） | PASS |
| 本地 Line B 资产恢复 | **不完整** | WARN |
| Line B 源码在 `main` | `training/line_b/*.py` **0 个文件**（仅剩 `__pycache__`） | WARN |
| Line B 源码在归档分支 | 30 个 `.py` 文件 | 依据 |

### 2.1 本地恢复情况（实测）

| 资产组 | 本地文件数 | 字节 | 备注 |
|---|---:|---:|---|
| `runs/LINE-B-FINAL` | 388 | 12.7 MB | 完整（B5 报告、19 表、11 图、88 案例） |
| `runs/LINE-B-METRICS` | 15 | 0.09 MB | 存在 |
| `runs/LINE-B-PREDICTIONS` | 72 | 18.9 MB | 18 模型 × 4 文件（validation） |
| `runs/LINE-B-THRESHOLDS` | 84 | 0.66 MB | 18 模型 × 4 文件 + 汇总 |
| `runs/LINE-B-TEST-PREDICTIONS` | 72 | 19.0 MB | 存在（本轮未读取内容） |
| `runs/LINE-B-TEST-ANALYSIS` | 405 | 39.5 MB | 存在（本轮未读取内容） |
| `runs/LINE-B-ANALYSIS` | **0** | 0 | **缺失**（B3.5-C1/C2/D1/D2 分析树，归档分支有 62 个文件） |
| `runs/LINE-B-MANIFESTS` | **1** | 0.8 KB | **缺失**（仅剩 `B1/cpu_tests.log`；`FREEZE.json`、B3 manifest 均不在本地） |

> `runs/LINE-B-FINAL`、`-METRICS`、`-PREDICTIONS`、`-THRESHOLDS`、`-TEST-*` 被写在 `.git/info/exclude` 中（本地恢复资产，故意不进 Git）；归档分支是这些资产的权威副本。
> **不影响** Line C 的模型复用与 Embedding 提取，但影响"本地即可完整复核 Line B freeze 链"。

---

## 3. 数据资产审计

### 3.1 光谱矩阵与谱轴

| 资产 | 形状 / dtype | SHA256 vs FREEZE | 判定 |
|---|---|---|---|
| `ir_float32.npy` | (129817, 3501) float32 | 一致 | PASS |
| `raman_float32.npy` | (129817, 3501) float32 | 一致 | PASS |
| `uvvis_float32.npy` | (129817, 701) float32 | 一致 | PASS |
| `ir_axis.npy` / `raman_axis.npy` | (3501,) 500–4000 cm⁻¹，1 cm⁻¹ 等距 | — | PASS |
| `uvvis_axis.npy` | (701,) 1–15 eV，约 0.02 eV 等距 | — | PASS |
| `functional_group_labels.npy` | (129817, 14) uint8 {0,1} | 一致 | PASS |
| `uvspec15_labels.npy` | (129817, 15) float32 {0,1} | 一致 | PASS |
| `scaffold_split_80_10_10.npz` | train 103855 / val 12981 / test 12981 | 一致 | PASS |
| `multimodal_complete_scaffold_split.npz` | train 103853 / val 12981 / test 12981 | 一致 | PASS |
| `modality_valid_masks.npz` | 见 §3.3 | 一致 | PASS |
| `qm9s_manifest_prepared.csv` | **本地缺失** | 无法校验 | **WARN** |
| `structures/qm9s_structure_library.csv` | **本地缺失**（29 MB 主表） | 无法校验 | **WARN** |

> 结构库的补充文件仍在：`qm9s_atom_annotations.jsonl.gz`、`qm9s_bond_annotations.jsonl.gz`、`qm9s_functional_groups.jsonl.gz`、`build_structure_library_report.json`（后者 SHA256 与 FREEZE 一致）。
> 等价 manifest（`qm9s_manifest_with_modality_validity.csv`，含 `row_index / qm9_number / canonical_smiles / murcko_scaffold / split / valid_*`）存在且字段完整，本轮以其为对齐依据。

### 3.2 split、对齐与 103855/103853

| 比较（Train） | 顺序一致 | 集合一致 | 仅 A 有 | 仅 B 有 |
|---|---|---|---|---|
| IR valid vs Raman valid | 是 | 是 | 0 | 0 |
| IR valid vs UV valid | 否 | 否 | **2** | 0 |
| UV valid vs multimodal | 是 | 是 | 0 | 0 |
| canonical vs IR valid | 是 | 是 | 0 | 0 |

| 比较（Validation） | 顺序一致 | 集合一致 |
|---|---|---|
| IR vs Raman | 是 | 是 |
| IR vs UV | 是 | 是 |
| UV vs multimodal | 是 | 是 |

- 差异行定位为 `row_index = 13998, 14000`（两条全零 UV 谱），只出现在 IR/Raman 的 **train** 侧；
- Validation 与 Test 的行索引在三个模态之间**逐元素相同且顺序相同**，可直接按行位置做配对分析；
- **结论**：跨模态配对评估无需 CID/SMILES 匹配；但融合训练必须使用 103853 的多模态 split。

Scaffold：全库 28,501 个唯一 Bemis–Murcko scaffold；train 22,796 / val 2,852；**train–val 交集 = 0**（PASS）。

### 3.3 模态有效性（仅 Train / Validation）

| 范围 | 样本数 | IR 有效 | Raman 有效 | UV 有效 | IR+Raman | 三模态完整 |
|---|---:|---:|---:|---:|---:|---:|
| Train（多模态 split） | 103,853 | 103,853 | 103,853 | 103,853 | 103,853 | **103,853（100%）** |
| Validation（多模态 split） | 12,981 | 12,981 | 12,981 | 12,981 | 12,981 | **12,981（100%）** |
| Train（IR/Raman 官方 split） | 103,855 | 103,855 | 103,855 | 103,853 | **103,855** | **103,853** |

- 全库 mask：`valid_ir = 129,817`、`valid_raman = 129,817`、`valid_uvvis = 129,815`、`valid_multimodal_complete = 129,815`；
- **Train/Validation 中双模态与三模态有效样本数完全相同**（因为 2 条全零 UV 谱已在 split 层被排除，且它们都在 train 侧）；
- 唯一的"双模态多于三模态"出现在 IR/Raman 官方 train（103,855 vs 103,853），差值为 2 条。

### 3.4 标签资产

| 项 | Shared14 | UVSPEC15 |
|---|---|---|
| 形状 | (129,817, 14) | (129,817, 15) |
| dtype | uint8 | float32 |
| 取值 | {0, 1} | {0.0, 1.0} |
| 名称/顺序权威文件 | `functional_group_label_names.json` | `uvspec15_label_names.json` |
| SHA256 vs FREEZE | 一致 | 一致 |
| train 正例 | 14/14 个标签均有 | 15/15 个标签均有 |
| 最低支持度 | `nitro` train 104 / **val 11** | `aryl_carbonyl` train 1,694 / val 155；`pi_conjugated_imine` val 214 |

标签顺序（唯一权威，输出头顺序）：

- Shared14：`aldehyde, alkene, alkyne, amide, amine, c_f_bond, carbonyl, ester, ether, hydroxyl, imine, ketone, nitrile, nitro`
- UVSPEC15：`has_conjugation, has_nonaromatic_conjugation, acyclic_conjugated_system, cyclic_conjugated_system, has_aromatic_system, heteroaromatic, mixed_aromatic_nonaromatic_conjugation, pi_conjugated_carbonyl, alpha_beta_unsaturated_carbonyl, aryl_carbonyl, pi_conjugated_imine, pi_conjugated_nitrile, has_donor_substituted_pi_system, has_acceptor_substituted_pi_system, donor_acceptor_same_conjugated_system`

18 个 checkpoint 内的 `label_names` 与上述 JSON **逐一相同**（`ckpt_label_names_match_json = True` × 18）。`UVSPEC15_v1_final_decision.md` 第 1 节的字母序列举**不是**列顺序。

各标签 train / val 正例数见 `data_alignment_audit.json → label_assets.positive_counts`。

### 3.5 样本 ID、重复与错位

| 检查 | 结果 | 判定 |
|---|---|---|
| `row_index` 0..129816 连续且唯一 | 是 | PASS |
| `qm9_number` 唯一 | 是（0 重复） | PASS |
| `row_index` 直接索引光谱/标签 | 是（无排序/过滤错位） | PASS |
| 重复 `canonical_smiles` 组 | 83 组（166 行） | PASS（见下） |
| └ 仅落在 train 组 | 25 组 | — |
| └ 仅落在 val 组 | 58 组 | — |
| └ **跨 split 重复组** | **0** | PASS |
| train–val SMILES 交集 | **0** | PASS |

> 58 组 val 内部重复意味着 Validation 的 12,981 行中有 116 行是两两相同的分子（同一 split 内），这对配对比较无影响，但 **bootstrap 必须按 scaffold 聚类**，不能按行重采样。

### 3.6 泄漏风险结论

未发现样本级泄漏，依据：

1. scaffold train–val 交集 = 0；
2. train–val SMILES 交集 = 0，重复 SMILES 全部在单一 split 内；
3. 归一化是逐谱 `max(|x|)`，不使用任何跨 split 统计量；
4. 标签来自 RDKit 结构标注，不是光谱派生；
5. 冻结 BN 的 `num_batches_tracked` = 最优 epoch × 203，与 train 103853/103855、batch 512 一致（BN 统计量只来自 train）；
6. 阈值只在 Validation 拟合（`test_split_accessed = false` 写在每个阈值文件内）。

**仍需承认的统计边界**：v1/Line B 已在 Test 上看过数值并据此做过配置决策，因此 Test 不是未开封的盲集。

---

## 4. 18 个冻结模型资产

### 4.1 总览

| Task | Modality | Seeds | 模型数 | Checkpoint | 损失 | BN | 输入长度 |
|---|---|---|---|---:|---|---|---:|
| Shared14 | IR / Raman / UV-Vis | 42, 123, 2026 | 9 | 9/9 存在 | BCEWithLogits | Original | 3501 / 3501 / 701 |
| UVSPEC15 | IR / Raman / UV-Vis | 42, 123, 2026 | 9 | 9/9 存在 | BCEWithLogits | Original | 3501 / 3501 / 701 |

- **18/18 checkpoint SHA256 与 FREEZE 完全一致**（逐个比对，见 `checkpoint_registry.csv`）；
- **12/18** `config.json` 存在且哈希一致；**6/18 缺失**（IR-003 ×3、RAMAN-003 ×3，即 Line B B2 新训的 UVSPEC15 振动模型）；
- 缺失的 6 份 config 内容**完整内嵌**于 `checkpoint["config"]`（`train_size = 103853`、`loss = BCEWithLogitsLoss`、`normalization = max`、`seed`、`threshold = 0.5` 等），但**其文件级冻结哈希无法复核**（NOT VERIFIED）；
- 18/18 的 Validation 概率 / row_index / labels 与 FREEZE **逐字节一致**；
- 18/18 的 `optimal_thresholds.json` / `calibration_manifest.json` 内容与 FREEZE 一致（见 §4.5 的 EOL 说明）。

### 4.2 逐模型登记（完整版见 `checkpoint_registry.csv`）

| 实验 ID | Task | 模态 | Seed | 最优 epoch | best val mAP | val macro AP | val macro AUROC | val micro-F1@0.5 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| EXP-IR-001-FULL | Shared14 | IR | 42 | 21 | 0.9680 | 0.9686 | 0.9960 | 0.9482 |
| EXP-IR-001-SEED123 | Shared14 | IR | 123 | 30 | 0.9568 | 0.9587 | 0.9960 | 0.9481 |
| EXP-IR-001-SEED2026 | Shared14 | IR | 2026 | 15 | 0.9566 | 0.9568 | 0.9956 | 0.9451 |
| EXP-RAMAN-001-FULL | Shared14 | Raman | 42 | 28 | 0.9458 | 0.9465 | 0.9883 | 0.9124 |
| EXP-RAMAN-001-SEED123 | Shared14 | Raman | 123 | 21 | 0.9503 | 0.9506 | 0.9882 | 0.9076 |
| EXP-RAMAN-001-SEED2026 | Shared14 | Raman | 2026 | 22 | 0.9454 | 0.9457 | 0.9884 | 0.9104 |
| EXP-UVVIS-001-FULL | Shared14 | UV-Vis | 42 | 12 | 0.5161 | 0.5139 | 0.8497 | 0.4971 |
| EXP-UVVIS-001-SEED123 | Shared14 | UV-Vis | 123 | 14 | 0.5138 | 0.5158 | 0.8481 | 0.5062 |
| EXP-UVVIS-001-SEED2026 | Shared14 | UV-Vis | 2026 | 17 | 0.5098 | 0.5097 | 0.8489 | 0.5038 |
| EXP-IR-003-UVSPEC15-FULL | UVSPEC15 | IR | 42 | 34 | 0.9508 | 0.9540 | 0.9969 | 0.9381 |
| EXP-IR-003-UVSPEC15-SEED123 | UVSPEC15 | IR | 123 | 17 | 0.9416 | 0.9418 | 0.9960 | 0.9217 |
| EXP-IR-003-UVSPEC15-SEED2026 | UVSPEC15 | IR | 2026 | 28 | 0.9536 | 0.9548 | 0.9968 | 0.9367 |
| EXP-RAMAN-003-UVSPEC15-FULL | UVSPEC15 | Raman | 42 | 21 | 0.9535 | 0.9552 | 0.9960 | 0.9299 |
| EXP-RAMAN-003-UVSPEC15-SEED123 | UVSPEC15 | Raman | 123 | 30 | 0.9536 | 0.9562 | 0.9963 | 0.9385 |
| EXP-RAMAN-003-UVSPEC15-SEED2026 | UVSPEC15 | Raman | 2026 | 22 | 0.9545 | 0.9558 | 0.9967 | 0.9372 |
| EXP-UVVIS-003-UVSPEC15-FULL | UVSPEC15 | UV-Vis | 42 | 6 | 0.5175 | 0.5169 | 0.9212 | 0.6089 |
| EXP-UVVIS-003-UVSPEC15-SEED123 | UVSPEC15 | UV-Vis | 123 | 4 | 0.4504 | 0.4459 | 0.8900 | 0.4980 |
| EXP-UVVIS-003-UVSPEC15-SEED2026 | UVSPEC15 | UV-Vis | 2026 | 10 | 0.5372 | 0.5413 | 0.9230 | 0.6124 |

> 上表 metric 由**冻结 Validation 概率**重新计算（无新推理、无 Test）：
> macro AP/AUROC = 逐标签 AP/AUROC 的等权平均；micro-F1@0.5 = 全部 (样本, 标签) 对的 micro-F1。
> **Validation-only best_single 预登记规则**（见 §7.2）：Shared14 → **IR**（macro AP 0.9613 ± 0.0063），UVSPEC15 → **Raman**（0.9557 ± 0.0005，对 IR 0.9502 ± 0.0073 的优势仅 0.0057，需注意 seed 波动）。

### 4.3 架构与配置（18/18 一致）

| 项 | 值 | 依据 |
|---|---|---|
| 模型类 | `SpectrumStructureModel`（`training/models/spectrum_cnn1d.py`） | 源码；`strict=True` 可加载 |
| Encoder | `SpectrumEncoder1D`，stem 32 + 4 个 ResBlock（32/64/128/128），k=7，AdaptiveAvgPool1d(16) | state_dict 形状 |
| Encoder 输出 | `Linear(2048 → 256) → ReLU`，**256 维** | `encoder.projection.1.weight = [256, 2048]` |
| 分类头 | `Linear(256 → 14/15)` + bias，sigmoid 多标签 | `feature_head.weight = [14|15, 256]` |
| BatchNorm | 12 层 BatchNorm1d，**Original**（训练统计量，未重估） | 12 个 `running_mean` |
| 参数量 | 1,018,234（14 头）/ 1,018,491（15 头） | state_dict |
| Dropout | **0 层** | state_dict 无 dropout key |
| Loss | `BCEWithLogitsLoss`（`use_pos_weight = False`） | checkpoint config |
| 输入归一化 | 逐谱 `max(abs(x))`（Dataset 层，非模型层） | 源码 + config |
| 选模 | **Validation mAP**（阈值无关） | config `selection_metric` |
| 阈值校准 | Validation-F1 逐标签阈值（14/15 条/模型）+ 固定 0.5 参考 | 阈值文件内容 |
| 推理口径 | FP32、`model.eval()`、关闭 autocast | Line B B0 R14 决议 |

### 4.4 复用条件

| 条件 | 要求 |
|---|---|
| 加载 | `load_state_dict(..., strict=True)`，`num_labels` 与 `embedding_dim=256` 必须正确 |
| 冻结 | `model.eval()`、`requires_grad_(False)`、`torch.inference_mode()` |
| 归一化 | 必须复现 Dataset 的逐谱 max 归一化 |
| 配对 | **同一 Task 内**三模态成对使用；不得跨 Task 混用 Encoder |
| 输入长度 | IR/Raman 3501，UV 701（Encoder 与长度无关） |
| 训练集 | 融合训练统一用 103,853（多模态 split） |
| 禁止 | 不得覆盖、重训、重估 BN、重写任何 `runs/` 历史文件 |

### 4.5 一个需要解释的字节级差异：CRLF

- 18 份 `prediction_manifest.json`、18 份 `optimal_thresholds.json`、18 份 `calibration_manifest.json`（共 **54** 个文本 side-car）在本地工作区的文件 SHA256 **不等于** FREEZE 记录；
- 原因：仓库 `core.autocrlf = true` 且**没有 `.gitattributes`**，Git 以 LF 存储、检出为 CRLF。54 个文件的差额分别为 +101 / +51 / +198 字节，恰好等于行数；
- 验证：CRLF→LF 归一化后 54/54 哈希与 FREEZE 一致；`git show archive/line-b-2026-11-20:<path>` 的 blob 哈希 **54/54 与 FREEZE 逐字节一致**；
- 语义验证：阈值数值、`validation_best_f1`、label 顺序逐项相同；
- **判定：PASS（内容一致）**。但任何"按文件字节校验"的脚本必须先归一化，否则会误报 FAIL。

---

## 5. Embedding 提取方案（摘要）

详见 `embedding_feasibility.md`。要点：

- `SpectrumStructureModel.forward()` **已返回** `{"embedding": z, "logits": logits}`，`z` 即分类头输入、256 维、**post-ReLU**、无 Dropout；
- 无需修改任何已有源码；只需新增 `training/line_c/extract_embeddings.py` 与 `verify_embedding_cache.py`；
- 缓存：`cache/line_c/embeddings/{Task}/{Modality}/{Run}/train.npy|val.npy`（float32，mmap，写入用 `np.lib.format.open_memmap`）；
- 容量：train+val 单模型 114.1 MB，18 模型约 2.05 GB；仅 val 则 228 MB；
- **C1 验收门**：`sigmoid(feature_head(cached_val_z))` 必须复现冻结 Validation 概率（`max|Δ| ≤ 1e-6`），否则禁止进入 C2；
- 主要风险：Encoder 在 train 上已拟合标签 → train Embedding 偏乐观，必须靠 Validation 选模并显式报告 train/val gap。

---

## 6. 风险与阻塞

| ID | 风险 | 严重度 | 现状 | 处置 |
|---|---|---|---|---|
| R1 | 6 份 B2 `config.json` 缺失，冻结哈希无法复核 | 中 | NOT VERIFIED | C0-B 开头从 `checkpoint["config"]` 重建只读副本并记录"来源=checkpoint"；不得声称哈希已验证 |
| R2 | Line B 代码不在 `main`（仅归档分支有 30 个 `.py`） | 中 | WARN | C0-B 从归档分支只读导出所需模块（export/metrics/bootstrap），**不要**用 `__pycache__` |
| R3 | `runs/LINE-B-MANIFESTS`（含 FREEZE）与 `runs/LINE-B-ANALYSIS` 本地缺失 | 中 | WARN | 复核时用 `git show archive/...`；如需本地副本，从归档分支恢复后再校验 |
| R4 | `qm9s_manifest_prepared.csv`、结构库主表 `qm9s_structure_library.csv` 本地缺失 | 低-中 | WARN | 不阻塞 Embedding/融合；结构子群分析前需恢复或改用 jsonl.gz 重建 |
| R5 | 54 个文本 side-car 的 CRLF 与 FREEZE 的 LF 不一致 | 低 | WARN（已解释） | 校验脚本统一做 EOL 归一化；不要"修复"这些文件（会改变冻结字节） |
| R6 | Encoder 已在 train 上拟合 → 二级融合过拟合 | **高（方法学）** | 设计风险 | Validation-only 选模；报告 train/val/test 三元组；融合头正则化；不做 test-driven 调参 |
| R7 | Test 已被打开，非盲集 | **高（统计）** | 不可消除 | Line C 的 Test 结果标记 exploratory/post-hoc；确认性结论留给外部域（NIST/API-Raman） |
| R8 | 误跑历史脚本会原地覆盖冻结结果 | 高（运维） | 已知 | 禁止运行 `evaluate_raman_*.py`、`calibrate_*_thresholds.py`、`finalize_*.py`；Line C 只写新目录 |
| R9 | 把 UV 的相对劣势当成"已证实的融合负迁移" | **高（解释）** | 认知风险 | negative transfer 只能由 C2 的 IR+Raman vs IR+Raman+UV 实验判定，不得先验假定 |
| R10 | 低支持度标签（`nitro` val 11；`aryl_carbonyl` val 155） | 中 | 已知 | 逐标签结论必须带 support；不得用 `nitro` 驱动模态排序 |
| R11 | UVSPEC15 的 UV 模型 seed 方差大（macro AP 0.446–0.541） | 中 | 已知 | 三 seed 配对 + scaffold bootstrap；不得只报单 seed |
| R12 | 103855 与 103853 混用 | 中 | 已知 | 融合训练统一 103853；Embedding 缓存也按 103853 建 |

**阻塞判断**：R1–R4 是"可修复的资产缺口"，不构成 C0-B 的硬阻塞；R6/R7 是必须在协议里写死的边界，不是资产问题。**当前无 FAIL 级阻塞。**

---

## 7. Line C 实验矩阵建议（C0–C7）

### 7.0 总览

| 阶段 | 名称 | 是否训练 | 核心问题 | 进入下一阶段的验收门 |
|---|---|---|---|---|
| C0-A | 资产审计 | 否 | 资产是否可用 | 本报告 |
| C0-B | 协议冻结 | 否 | 规则是否先于数据写死 | `line_c_protocol_v1.0.md` + FREEZE 清单 + 代码哈希 |
| C1 | Embedding 提取与接口校验 | 否（仅前向） | 缓存是否忠实 | 18/18 head-replay `max|Δ| ≤ 1e-6` |
| C2 | 固定权重与 naive concat 基线 | 是（仅新融合头） | concat 是否打败 best_single；加 UV 是否负迁移 | 三 seed 完整；Δ vs best_single 带 CI |
| C3 | Generic gating / attention | 是 | 无化学监督的门控能否优于 concat | 参数量匹配；优于 C2 最佳 |
| C4 | Sample-wise vs Label-wise 动态权重 | 是 | 谁更有效、是否互补 | 两者都有三 seed 结果 |
| C5 | Chemistry-aware routing | 是 | 化学证据驱动的路由是否更优且可解释 | gate 与化学证据相关性显著且方向正确 |
| C6 | UV-specific 辅助监督 | 是 | 辅助任务是否提升融合 | 与 C5 的对照消融完整 |
| C7 | 公平消融 + 最终判定 | 是 | 收益是否稳健、是否只是容量 | 冻结资产 + 报告 + 独立复核 |

**所有阶段共同约束**：冻结 Encoder 不动；只训练新增融合头；所有选择只看 Validation；Test 只在 C7 之后按冻结协议导出一次。

### 7.1 C2：固定权重与 naive concatenation 基线

| 编号 | 模型 | 训练？ | 定义 |
|---|---|---|---|
| C2-0 | `best_single` | 否 | Shared14 用 IR、UVSPEC15 用 Raman 的冻结概率（验证集上最高 macro AP） |
| C2-1 | `prob_avg_fixed` | **否** | 三模态冻结概率等权平均（1/3）；固定权重、零参数、零训练 |
| C2-2 | `prob_avg_fixed_2m` | 否 | IR+Raman 等权平均（对照 C2-1，用于隔离 UV 的作用） |
| C2-3 | `concat_2m` | 是 | `[z_IR ; z_Raman]`（512 维）→ Linear(→14/15) |
| C2-4 | `concat_3m` | 是 | `[z_IR ; z_Raman ; z_UV]`（768 维）→ Linear(→14/15) |
| C2-5 | `concat_3m_std` | 是 | 每模态先用 **train** z-score 再 concat（尺度对齐版本） |

- **关键对照**：C2-3 vs C2-4 与 C2-1 vs C2-2 是"IR+Raman 与 IR+Raman+UV"的正式对照，用来**检验**（而不是假定）加入 UV 是否带来负迁移；
- 训练配置：AdamW，lr 1e-3，wd 1e-4，batch 512，最多 50 epoch，早停 patience 8，**选择指标 = Validation macro AP**，损失 BCE；
- 只训练融合头；Encoder 全程 `eval()` + 冻结；
- 输出：每 seed 的 Validation/Test 概率、逐标签 AP/AUROC/F1、Δ vs best_single。

> **明确禁止的推断**：不得因为 Line B 中 UV 的 macro AP 低就预先宣称"加 UV 一定负迁移"。Line B 的结论只是"在当前单模态配置下 UV 较弱"，且其 Test 结果是 post-hoc。负迁移必须由 C2 的配对 Δ 给出。

### 7.2 best_single 选择规则（预登记）

1. 只在 **Validation** 上比较 6 个单模态配置（2 Task × 3 模态，各 3 seed 平均）；
2. 主排序键：**macro AP**（阈值无关）；并列时看 macro AUROC，再并列看 micro-F1@0.5；
3. 选定后**写死**，C2 之后不得因为 Test 结果更换 best_single；
4. 当前值（Validation，seed 均值）：

| Task | IR | Raman | UV-Vis | best_single |
|---|---|---|---|---|
| Shared14 | **0.9613 ± 0.0063** | 0.9476 ± 0.0026 | 0.5131 ± 0.0031 | **IR** |
| UVSPEC15 | 0.9502 ± 0.0073 | **0.9557 ± 0.0005** | 0.5014 ± 0.0496 | **Raman** |

5. UVSPEC15 上 Raman 对 IR 的优势只有 0.0057（约 1 个 seed 波动），因此该 Task 的 `best_single` 需在 C7 用配对 bootstrap 复核"IR 与 Raman 是否统计可分"。

### 7.3 C3：Generic Gating / Attention（无化学监督）

| 编号 | 结构 | 说明 |
|---|---|---|
| C3-1 | `gated_sum` | `g = softmax(MLP([z_IR;z_R;z_UV]))`，`h = Σ g_m ⊙ z_m` |
| C3-2 | `se_gate` | 逐维通道门控（squeeze-excitation 风格），模态级 + 维度级 |
| C3-3 | `cross_attn` | 以 IR 为 query，Raman/UV 为 key/value 的单层 cross-attention |
| C3-4 | `moe` | 2–4 个 expert + 样本级 router（top-1 或 soft） |

验收：三 seed 完整；与 C2-4 在**参数量 ±10%** 内比较；报告 gate 分布与模态使用率。

### 7.4 C4：Sample-wise 与 Label-wise 动态权重

| 编号 | 粒度 | 形式 |
|---|---|---|
| C4-1 | sample-wise | 每个样本一个 3 维模态权重 |
| C4-2 | label-wise | 每个样本 × 每个标签一个 3 维权重（输出 `14×3` / `15×3`） |
| C4-3 | 联合 | `W = softmax(f(z) + g(z) ⊗ e_label)`（低秩分解，控制参数量） |

- 假设：振动标签（carbonyl/alkyne/nitrile 等）应更依赖 IR/Raman，共轭/芳香标签应更依赖 UV；
- 检验方式：把 gate 权重与**真实标签**做相关性（不是与预测），并在 C7 做 gate–化学子群分析；
- 注意：label-wise 参数更多，必须与 sample-wise 做**参数量匹配**对照。

### 7.5 C5：Chemistry-aware Routing

核心思想：路由信号 = 共享光谱证据 + UV 专属化学证据；**不是**把标签当输入。

| 编号 | 路由输入 | 说明 |
|---|---|---|
| C5-1 | `[z_IR;z_R;z_UV]` + 冻结 UVSPEC15 头输出的 **UV 专属语义概率**（15 维，无梯度） | 用"预测出的化学语义"作为路由条件，标签只在训练融合头时作为监督目标 |
| C5-2 | 上述 + 共享 14 标签概率（无梯度） | 检验共享证据是否也有用 |
| C5-3 | 上述 + 化学先验矩阵（模态×标签的专家先验，固定不学） | 检验"化学先验"本身是否带来增益 |

- C5-1 的概率来自**冻结** UVSPEC15 UV 模型（`EXP-UVVIS-003-*`），推理时 `no_grad`，不参与反传；
- 关键消融：把 UV 语义概率替换为**随机置换**版本（同分布、无信息），若性能不降 → 说明"化学感知"只是参数量效应；
- 可解释性验收：gate 权重与 `has_conjugation` / `has_aromatic_system` / `pi_conjugated_carbonyl` 等标签的相关方向必须符合化学预期，且在三 seed 下稳定。

### 7.6 C6：UV-specific 辅助监督

| 编号 | 形式 | 说明 |
|---|---|---|
| C6-1 | 多任务硬共享 | 共享 trunk，两个头（Shared14 + UVSPEC15），总损失 `L14 + λ·L15` |
| C6-2 | 辅助头仅 UV 分支 | 只给 UV 分支加 UVSPEC15 辅助损失，IR/Raman 不变 |
| C6-3 | 蒸馏式 | 用冻结 UVSPEC15 教师对 UV 分支做特征/概率蒸馏 |

- λ 只在 Validation 上选（网格 0.1/0.3/1.0），且必须在看 Test 前写死；
- 对照：同等参数量的"无辅助任务"版本，用于排除容量效应。

### 7.7 公平消融（C7 必做）

| 消融 | 目的 |
|---|---|
| 去掉化学监督（C5 → C3） | 化学证据是否真的有用 |
| 随机置换路由条件 | 排除"多几个输入维度"的假增益 |
| 参数量匹配（±10%） | 排除容量效应 |
| 单模态 → 双模态 → 三模态 | 定位增益来源 |
| 去掉标签级权重（C4-3 → C4-1） | 精细粒度是否值得 |
| 去掉 UV 分支 | 复现/否定负迁移 |
| modality dropout（训练时随机丢模态） | 鲁棒性 + 是否学到"该听谁" |
| 三 seed 全跑 | 稳定性 |

### 7.8 统计口径

1. **三随机种子**：42 / 123 / 2026，与冻结模型一致；报告每 seed 值与 mean ± SD（n=3，描述性）。
2. **Scaffold Bootstrap**：2,000 次重采样，**按 Validation/Test 的 Bemis–Murcko scaffold 聚类**，配对（同一 draw 同时作用于所有模型），固定 RNG（建议 `20261207`），报告 Δ = Model − best_single 的 95% CI。
3. **主指标**：macro AP（阈值无关）；次指标：macro AUROC、micro-F1@0.5、macro-F1@Val-F1。
4. **显著性**：不做"多模型 × 多指标"的全域显著性搜索；只对预登记的少数对照做 CI，必要时 Holm 校正。
5. **禁止**：用 Positive OR / True Oracle 代替融合性能；用 Test 选择 seed / 阈值 / 结构。

### 7.9 Validation-only 选择、概率与阈值校准

- 早停与选模：Validation macro AP；
- 阈值：在 Validation 上逐标签最大化 F1（与 Line B 相同代码路径），主表同时报 0.5 与 Val-F1；
- 概率：FP32、`eval()`、固定 batch/device、保存 SHA256；
- **不得**复用 Line B 的阈值文件给 Line C 的新模型（标签相同但模型不同）；
- Validation 同时承担早停、选模、阈值拟合 → 存在乐观偏差，报告中必须写明。

### 7.10 原 Test 已接触的统计边界

- Line B 的 Test 结果已被查看并用于 B3/B4 的方法学决策；**Line C 不可能回到盲测**；
- 因此 Line C 的 Test 结果一律标记 **exploratory / post-hoc**，不得写成 confirmatory evidence；
- 任何"融合优于 best_single"的确认性主张，必须来自**未参与过任何选择的外部域**（NIST IR / API-Raman）或新的锁定量；
- Test 只在 C7 协议冻结后导出一次，导出脚本与参数哈希写入 manifest。

### 7.11 防止标签泄漏与冻结资产覆盖

| 机制 | 做法 |
|---|---|
| 目录隔离 | 所有 Line C 产物写入 `runs/LINE-C-*/`，禁止写入 `runs/EXP-*`、`runs/LINE-B-*` |
| 只读校验 | 训练前后对 18 个 checkpoint 做 SHA256 对比，写入 manifest |
| 标签隔离 | UVSPEC15/Shared14 标签只作为监督目标；不得作为 gate 输入（C5 用**预测概率**，不用真值） |
| 划分隔离 | 只用 `multimodal_complete_scaffold_split.npz`；Test 索引在训练脚本中被显式断言禁止 |
| 选模隔离 | 早停/选模/阈值只用 Validation；Test 访问需显式开关 + 日志 |
| 防覆盖 | 每个输出目录写前检查存在性，存在即失败退出（Line B 的 `freeze_line_b.py` 模式） |
| 哈希链 | 每个阶段输出 `manifest.json`：输入哈希、代码哈希、输出哈希、随机种子 |

---

## 8. C0-A 最终判定

| 审计域 | 判定 |
|---|---|
| Git / 归档 | **PASS（WARN：代码与部分 manifest 不在 main，需要时从归档分支只读提取）** |
| 数据资产 | **PASS（WARN：2 个 Freeze 引用文件本地缺失；54 个文本 side-car 存在 CRLF 归一化差异，内容已核验）** |
| 冻结模型 | **PASS（18/18 哈希一致、18/18 可复用；6/18 config 文件缺失，哈希 NOT VERIFIED，内容可从 checkpoint 恢复）** |
| Embedding 可行性 | **PASS（接口干净，无需改源码）** |
| 泄漏检查 | **PASS** |
| Test 边界 | **WARN（不可消除，必须写进协议）** |

**总结论：C0-A = PASS WITH WARNINGS（条件性通过）。**
不存在 FAIL，也不存在需要训练/推理才能解决的未知项。所有 WARN 都已被定位到具体文件、具体字节或具体机制，并给出了处置方式。

---

## 9. 是否具备进入 C0-B（实验协议冻结）的条件

**具备，但有 4 个前置动作必须在 C0-B 开工时完成（不阻塞协议起草，只阻塞"freeze 声明"）：**

1. 从 `archive/line-b-2026-11-20` 只读导出 Line B 的 `training/line_b/{common,metrics,export_line_b_predictions,...}.py` 到 Line C 工作副本（不要 checkout 分支，用 `git show`）；
2. 为 6 个缺失 config 的 B2 模型生成"来源=checkpoint['config']"的只读配置副本，并在 manifest 中标注"派生，非冻结原件"；
3. 明确 `qm9s_manifest_prepared.csv` 与 `qm9s_structure_library.csv` 的处置（重建 / 从备份恢复 / 在 C0-B 中声明为可选项）；
4. 在协议中写死：Test 只导出一次、exploratory 定位、best_single 规则、bootstrap 口径、防覆盖机制。

**可以开始 C0-B**：把本报告的 §7 固化为 `line_c_protocol_v1.0.md` + Line C 的 FREEZE 清单（协议哈希、代码哈希、输入资产哈希），**不启动任何训练**。

**不建议**在 C0-B 之前做任何融合原型试跑：一旦在 Test 上试跑，Line C 的 exploratory 定位会进一步退化。

---

### 附：产物清单

| 文件 | 内容 |
|---|---|
| `asset_audit.json` | 31 项检查（PASS 25 / WARN 5 / NV 1）、git 状态、本地恢复状态、模型汇总、哈希策略 |
| `checkpoint_registry.csv` | 18 行 × 35 列：路径、大小、SHA256、config、架构维度、损失、BN、归一化、阈值、best epoch、Validation 参考指标、复用判定 |
| `data_alignment_audit.json` | split 规模、train/val 对齐、diff 行、mask 计数、标签矩阵与正例、样本 ID 与重复、泄漏检查、数据哈希 |
| `embedding_feasibility.md` | 接口位置、提取方式、冻结要求、公平复用、过拟合风险、mmap 缓存设计、最小实现清单 |
| `tools/audit_line_c_c0.py` | 只读复现脚本（`--freeze <FREEZE.json> --out-dir runs/LINE-C-C0-AUDIT`） |
