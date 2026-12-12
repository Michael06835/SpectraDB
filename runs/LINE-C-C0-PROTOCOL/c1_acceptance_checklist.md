# C1 验收清单（Embedding 提取、数据对齐与 Head Replay）

> 归属：`line_c_protocol_v1.0_DRAFT.md` §4 / §5。状态：**CANDIDATE_NOT_FROZEN**。
> C1 **不训练任何模型**；只做冻结 Encoder 的前向与数值复现。协议冻结后方可执行。

---

## 1. 目标

1. 为 18 个冻结模型建立 Train + Validation 的 256 维 Embedding 缓存（mmap、FP32）；
2. 证明缓存**忠实复现**冻结模型的 Validation 概率（Head Replay）；
3. 证明行对齐、标签顺序、归一化、dtype 全部正确；
4. 为 C2 提供可直接 mmap 读取的输入。

---

## 2. 前置条件（缺一不得开始）

| # | 条件 | 判定 |
|---|---|---|
| P1 | C0-B 协议已由人工批准并置为 `FROZEN`（`FREEZE_CANDIDATE.json` → 批准） | 必须 |
| P2 | 18 个 checkpoint 的 SHA256 与 FREEZE 一致（R1 stage2） | 必须 |
| P3 | 输出目录 `cache/line_c/embeddings/` 不存在或为空 | 必须 |
| P4 | 磁盘可用空间 ≥ 5 GB | 必须 |
| P5 | 设备、dtype、batch size 已写入 run manifest | 必须 |
| P6 | 代码哈希（extractor / verifier / dataset / model）已记录 | 必须 |

---

## 3. 环境与口径（硬约束）

| 项 | 值 |
|---|---|
| 设备 | 单 GPU（记录型号）或 CPU（记录线程数），**不得中途更换** |
| dtype | **FP32**（关闭 autocast） |
| batch size | 512 |
| num_workers | 0（提取）/ 4（训练，C2 起） |
| 归一化 | Dataset 原始逐谱 `max(abs(x))` |
| 模型状态 | `eval()` + `requires_grad_(False)` + `inference_mode()` |
| 随机性 | 无（前向确定性）；记录 `torch.backends.cuda.matmul.allow_tf32` 实际值 |
| 环境 | Python / torch / CUDA / cuDNN 版本写入 manifest |

---

## 4. 逐模型验收项（18 × 7）

对每个 `(task, modality, seed)`：

| # | 检查 | 通过标准 | 失败处理 |
|---|---|---|---|
| 1 | checkpoint SHA256（前） | == FREEZE | 中止 |
| 2 | `load_state_dict(strict=True)` | 无 missing / unexpected key | 中止，报告键差异 |
| 3 | Validation Embedding | shape `(12981, 256)`、dtype `float32`、全部 finite | 中止 |
| 4 | **Head Replay** | `max|sigmoid(feature_head(z_val)) − frozen_prob|` **≤ 1e-6** | 见 §6 |
| 5 | row_index 对齐 | 与冻结 `row_index.npy` 逐元素相同 | 中止 |
| 6 | 标签顺序 | checkpoint `label_names` == 权威 JSON | 中止 |
| 7 | checkpoint SHA256（后） | 不变 | 中止并作废该模型缓存 |

### 4.1 额外检查

- **Embedding 数值**：`np.isfinite(z).all()`；`|z|` 最大值记录；若出现 `inf/nan` 立即中止；
- **零方差维度**（标准化前）：统计 Train Embedding 中 `std < 1e-8` 的维度数；> 1% 视为异常；
- **重复行**：Train/Validation Embedding 不得出现完全相同的整行（除已知 58 组 val 重复分子外，需按 row_index 区分并记录）；
- **shape 一致性**：同一 Task 内三模态的 Train/Val 行数必须相同（103,853 / 12,981）。

---

## 5. 缓存与 manifest 规格

```
cache/line_c/embeddings/{Task}/{Modality}/{RunName}/
    train.npy            # (103853, 256) float32
    val.npy              # (12981, 256) float32
    row_index_train.npy  # int64
    row_index_val.npy    # int64
    manifest.json
```

`manifest.json` 必须包含：

- `source_checkpoint_path`、`source_checkpoint_sha256_before/after`
- `encoder_supervision`（shared14 / uvspec15）
- `dtype`、`device`、`batch_size`、`normalization`、`tf32_allowed`
- `shape`、`n_finite`、`abs_max`
- `head_replay_max_abs_error`、`head_replay_pass`
- `row_index_sha256`
- 代码哈希：extractor / dataset / model
- 环境：python / torch / cuda / cudnn
- `created_at`

---

## 6. Head Replay 失败时的调查顺序（禁止直接放宽阈值）

若某模型 `max|Δ| > 1e-6`，**不得**修改阈值以获得 PASS。按以下顺序排查并记录证据：

1. **设备与 dtype**：是否误用 FP16/BF16 或 autocast；是否与冻结导出时的 device 一致；
2. **TF32**：`torch.backends.cuda.matmul.allow_tf32` / `cudnn.allow_tf32` 是否与冻结导出时一致（Line B 导出记录为 FP32 + autocast=false，但 TF32 开关需实测）；
3. **batch size**：冻结导出为 512；不同 batch 在数值上可能有 1e-7 级差异，需确认是否放大；
4. **归一化**：是否复现 `max(abs(x))`；零谱是否被除；
5. **行顺序**：`row_index` 是否与冻结概率数组一一对应；
6. **模型状态**：是否遗漏 `eval()`（BN 用 batch 统计会显著改变输出）；
7. **权重加载**：是否 `strict=True`、是否有键被静默替换；
8. **历史推理口径**：核对 `prediction_manifest.json` 内的 `inference` 字段（device/dtype/autocast/torch 版本）。

只有在**定位到具体原因并复现**后，才允许：
- 修正代码后重跑；或
- 提交**独立的协议修订**（含数值证据、影响范围、是否影响既有冻结结果），经人工批准后调整阈值。

**任何形式的"事后放宽以获得 PASS"都视为协议违规。**

---

## 7. 汇总验收（全部满足才进入 C2）

| # | 条件 |
|---|---|
| A1 | 18/18 checkpoint 哈希前后一致 |
| A2 | 18/18 `strict=True` 加载成功 |
| A3 | 18/18 Embedding shape/dtype/finite 通过 |
| A4 | **18/18 Head Replay `max|Δ| ≤ 1e-6`** |
| A5 | 18/18 row_index 与冻结 split 逐元素一致 |
| A6 | 18/18 标签顺序与权威 JSON 一致 |
| A7 | 同一 Task 内三模态行数一致（103,853 / 12,981） |
| A8 | 18 份 manifest 齐全，代码与环境哈希完整 |
| A9 | 缓存总量与预期一致（约 2.05 GB ± 1%） |
| A10 | 未访问 Test（访问日志 + 代码断言） |

任一项不满足 → C1 标记 `BLOCKED`，不得进入 C2。

---

## 8. 产物

| 文件 | 内容 |
|---|---|
| `runs/LINE-C-C1-EXTRACT/run_manifest.json` | 环境、代码哈希、参数、时间戳 |
| `runs/LINE-C-C1-EXTRACT/embedding_inventory.csv` | 18 模型 × 路径/shape/哈希/replay 误差 |
| `runs/LINE-C-C1-EXTRACT/head_replay_report.json` | 逐模型 `max|Δ|`、均值、通过标志 |
| `runs/LINE-C-C1-EXTRACT/row_alignment_report.json` | 行对齐与标签顺序核验 |
| `runs/LINE-C-C1-EXTRACT/acceptance.json` | A1–A10 的逐项判定 |
| `cache/line_c/embeddings/**` | mmap 缓存（不进 Git） |

---

## 9. 预计资源

| 项 | 估计 |
|---|---|
| 前向次数 | 18 模型 × (103,853 + 12,981) ≈ 2.1M 样本 |
| 单模型耗时（RTX 5070 Laptop, batch 512, FP32） | 约 40–80 秒 |
| 总耗时 | 约 15–30 分钟 |
| 磁盘 | 约 2.05 GB（train+val）+ manifest |
| 峰值内存 | < 2 GB（mmap 写入 + 分块前向） |

---

## 10. 与其他阶段的接口

- **输出给 C2**：`cache/line_c/embeddings/**` + 标准化统计量（只用 Train 拟合）；
- **输出给 C7**：replay 报告作为"Encoder 未被改动"的证据；
- **禁止**：C1 期间训练任何分类头；C1 期间访问 Test。
