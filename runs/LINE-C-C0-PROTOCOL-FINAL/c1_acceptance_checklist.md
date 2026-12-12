# C1 验收清单（line-c-v1.0 正式版）

> 归属：`line_c_protocol_v1.0_DRAFT.md`（line-c-v1.0）§5 / §10。状态：**FROZEN**（见 `FREEZE.json`）。
> C1 不训练；只做冻结 Encoder 前向与数值复现。

---

## 1. 目标

1. 为 18 个冻结模型建立 Train + Validation 的 256 维 Embedding 缓存（mmap、FP32）；
2. 用 Head Replay 证明缓存忠实复现冻结 Validation 概率；
3. 证明行对齐、标签顺序、归一化、dtype 正确；
4. 为 C2 提供可直接 mmap 读取的输入。

---

## 2. 前置条件

| # | 条件 |
|---|---|
| P1 | C0-B（draft.2）已人工批准并置为 FROZEN |
| P2 | 18 个 checkpoint SHA256 与 FREEZE 一致（R1 stage2） |
| P3 | 输出目录 `cache/line_c/embeddings/` 不存在或为空 |
| P4 | 磁盘可用 ≥ 3 GB（理论需要 2.153 GB + 索引/manifest） |
| P5 | 设备、dtype、batch、TF32 开关已写入 run manifest |
| P6 | 代码哈希（extractor / verifier / dataset / model）已记录 |

---

## 3. 环境与口径（硬约束）

| 项 | 值 |
|---|---|
| dtype | **FP32**（关闭 autocast） |
| batch size | 512 |
| 模型状态 | `eval()` + `requires_grad_(False)` + `inference_mode()` |
| 归一化 | 原始逐谱 `max(abs(x))` |
| 随机性 | 无（前向确定性）；记录 `torch.backends.cuda.matmul.allow_tf32` 实际值 |
| 设备 | 单设备，不得中途更换 |

---

## 4. 逐模型验收（18 × 8）

| # | 检查 | 通过标准 | 失败等级 |
|---|---|---|---|
| 1 | checkpoint SHA256（前） | == FREEZE | **HARD FAIL** |
| 2 | `load_state_dict(strict=True)` | 无 missing/unexpected key | **HARD FAIL** |
| 3 | Validation Embedding | `(12981,256)`、`float32`、全部 finite | **HARD FAIL** |
| 4 | **Head Replay** | `max|sigmoid(head(z_val)) − frozen_prob| ≤ 1e-6` | **HARD FAIL** |
| 5 | row_index 唯一性 | 无重复、与冻结 `row_index.npy` 逐元素相同 | **HARD FAIL** |
| 6 | 标签顺序 | checkpoint `label_names` == 权威 JSON | **HARD FAIL** |
| 7 | checkpoint SHA256（后） | 不变 | **HARD FAIL** |
| 8 | 缓存文件 SHA256 | 写入后回读哈希一致 | **HARD FAIL** |

### 4.1 WARN 级（必须调查，不自动判失败）

| 现象 | 处理 |
|---|---|
| Embedding 中存在**完全相同的整行** | **WARN**：登记重复行数与样例 row_index；调查是否为①表征坍缩 ②索引复制错误 ③提取/写入错误。若与"索引重复/错位"同时出现则升级为 HARD FAIL。注意：Validation 本身有 58 组同分子重复，其 Embedding 相同是**预期行为**，须按 `row_index` 区分。 |
| 零方差维度 `std < 1e-8` 的比例 **> 1%** | **WARN**：登记维度数与索引；调查表征坍缩或投影异常。标准化时 `scale=1`，不放大噪声。 |
| 绝对值异常（如 `max|z|` 远超历史量级） | **WARN**：登记并与冻结概率的 replay 结果交叉检查。 |

> 只有"索引重复 / 错位 / 非有限值 / replay 不一致"才是 HARD FAIL。

### 4.2 逐文件容量核验（替换 draft.1 的总量硬门禁）

- 对每个 `train.npy` / `val.npy`：`size_on_disk ≥ shape[0]*shape[1]*dtype.itemsize`，且数据类型区大小**精确等于** `shape[0]*shape[1]*4`；
- 文件头（`.npy` header）、`row_index_*.npy`、标准化统计量文件、`manifest.json` **单独登记**大小与 SHA256；
- 理论数据总量：`18 × (103,853 + 12,981) × 256 × 4 = 2,153,484,288 bytes`（2.153 GB / 2.006 GiB）；
- **不设** `2.05 GB ± 1%` 之类的总量硬门禁（draft.1 的错误）；
- 若实际数据区总量与理论值不一致 → 逐文件定位差异，报告但不自动 FAIL（除非某文件形状不符）。

---

## 5. 标准化统计量

- 只用 **Train** Embedding 拟合 `mean/std`；
- 零方差维度 `std < 1e-8` → `scale = 1`，记录数量与索引；
- 统计量文件：`cache/line_c/embeddings/{Task}/{Modality}/{Run}/standardization.npz`（`mean`,`std`），
  写入后记录 SHA256；
- 再次核验：统计量不得由 Validation/Test 数据参与拟合（代码级断言）。

---

## 6. 权威映射核验（新增）

| # | 检查 | 通过标准 |
|---|---|---|
| M1 | Train 行集合 | 与 `multimodal_complete_scaffold_split.npz['train']` 逐元素一致（103,853） |
| M2 | Validation 行集合 | 与 `['val']` 逐元素一致（12,981） |
| M3 | 标签矩阵行对齐 | 用 `row_index` 取标签，与冻结 `labels.npy`（Validation）逐元素一致 |
| M4 | 标签名称 | 18 个模型的 `label_names` 与 `functional_group_label_names.json` / `uvspec15_label_names.json` 一致 |
| M5 | 缓存 manifest | 18 份齐全，含 checkpoint 前后哈希、代码哈希、环境、replay 误差、`n_valid` |
| M6 | **源谱抽查** | 每模型随机抽 Train/Val 各 ≥8 行，按 `row_index` 重新读取原始光谱并前向，与缓存逐元素比对，`max|Δ| ≤ 1e-6` |
| M7 | 原始缓存不被覆盖 | 原始 Embedding 与标准化统计量分开存放；原始文件 SHA256 在标准化后不变 |

---

## 7. Head Replay 失败调查顺序（禁止事后放宽阈值）

1. dtype / autocast 是否与冻结导出一致；
2. TF32 开关；
3. batch size（512）；
4. 归一化（逐谱 max；零谱不除）；
5. `row_index` 是否一一对应；
6. 是否遗漏 `eval()`；
7. 权重加载是否 `strict=True`；
8. 对照 `prediction_manifest.json` 的 `inference` 字段（device/dtype/autocast/torch 版本）。

**任何放宽阈值的做法都必须走独立协议修订**（含数值证据、影响范围、是否影响既有冻结结果），并经人工批准。

---

## 8. 汇总门禁（A1–A11）

| # | 条件 |
|---|---|
| A1 | 18/18 checkpoint 前后哈希一致 |
| A2 | 18/18 `strict=True` 加载成功 |
| A3 | 18/18 Embedding shape/dtype/finite 通过 |
| A4 | **18/18 Head Replay `max|Δ| ≤ 1e-6`** |
| A5 | 18/18 row_index 唯一且与冻结 split 逐元素一致 |
| A6 | 18/18 标签顺序正确 |
| A7 | 同一 Task 内三模态行数一致（103,853 / 12,981） |
| A8 | 18 份 manifest + 18 份 standardization 统计量齐全，哈希记录完整 |
| A9 | 逐文件数据区大小 = `shape×itemsize`；总量 = 2,153,484,288 bytes |
| A10 | WARN 级现象（行重复 / 零方差维）已登记并给出调查结论 |
| A11 | 未访问 Test（访问日志 + 代码断言） |

任一 HARD FAIL → C1 标记 `BLOCKED`，不得进入 C2；WARN 不阻塞，但必须在 `acceptance.json` 中写明调查结论。

---

## 9. 产物

| 文件 | 内容 |
|---|---|
| `runs/LINE-C-C1-EXTRACT/run_manifest.json` | 环境、代码哈希、参数、时间戳 |
| `runs/LINE-C-C1-EXTRACT/embedding_inventory.csv` | 18 模型 × 路径/shape/哈希/replay 误差 |
| `runs/LINE-C-C1-EXTRACT/head_replay_report.json` | 逐模型 `max|Δ|`、均值、通过标志 |
| `runs/LINE-C-C1-EXTRACT/row_alignment_report.json` | M1–M4 核验 |
| `runs/LINE-C-C1-EXTRACT/warnings.json` | 行重复、零方差维、异常幅值 |
| `runs/LINE-C-C1-EXTRACT/acceptance.json` | A1–A11 判定 |
| `cache/line_c/embeddings/**` | mmap 缓存（不进 Git） |

---

## 10. 预计资源

| 项 | 估计 |
|---|---|
| 前向样本数 | 18 × 116,834 ≈ 2.10M |
| 单模型耗时（FP32, batch 512） | 40–80 秒 |
| 总耗时 | 15–30 分钟 |
| 数据区磁盘 | 2,153,484,288 bytes |
| 峰值内存 | < 2 GB（分块前向 + mmap 写入） |
