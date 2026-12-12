# Line C · C1 最终报告（Embedding 提取与 Head Replay）

> 版本：`line-c-v1.0`（协议已冻结，见 `runs/LINE-C-C0-PROTOCOL-FINAL/FREEZE.json`）
> 日期：2026-12-08（Asia/Shanghai）
> 范围：C1-A（基础设施 + smoke）与 C1-B（18 模型全量 Train/Validation 提取）
> **未训练任何融合模型；未访问 Test；未修改冻结 Encoder。**

---

## 0. 结论

| 项 | 结果 |
|---|---|
| 合成自检 | **15/15 PASS** |
| smoke（单模型 1,024 train / 512 val） | PASS，Head Replay = **0.0** |
| 18 模型全量提取 | **18/18 完成**，无中断 |
| Head Replay（18/18） | **max abs error = 0.0**（逐位一致） |
| 源谱抽查（M6，每模型每 split 512 行） | **max abs error = 0.0** |
| 数据区总量 | **2,153,484,288 bytes**（与理论值精确相等） |
| 权威 row_index 对齐 | 18/18 PASS |
| 标签顺序 | 18/18 PASS |
| 缓存文件 SHA256 | 18×2 全部记录并可复算 |
| **C1 最终判定** | **PASS（A1–A11 + M6 全部通过）** |

---

## 1. 基础设施（C1-A）

新增（**未修改任何已有 CNN / Dataset 源码**）：

| 文件 | 作用 |
|---|---|
| `training/line_c/common.py` | 常量、模型注册表、只读工具、hash、split 守卫（拒绝 test）、replay |
| `training/line_c/extract_embeddings.py` | 分批前向 → mmap 写入 → 即时 Head Replay → manifest |
| `training/line_c/verify_embedding_cache.py` | 独立验收（A1–A11 + M6） |
| `training/line_c/datasets/multimodal_embedding_dataset.py` | C2 用的多模态 Embedding Dataset（mmap） |
| `training/line_c/synthetic_tests.py` | CPU 合成自检 |

### 1.1 合成自检（15 项，全部通过）

| 场景 | 期望 | 结果 |
|---|---|---|
| 输出路径冲突 | 抛错 | PASS |
| 样本顺序错位 / 正常对照 | 检出 / 通过 | PASS |
| 标签顺序错位 / 长度不符 / 正常对照 | 检出 / 检出 / 通过 | PASS |
| checkpoint 哈希不符 | 抛错 | PASS |
| 非有限值检出 / 有限对照 | 检出 / 通过 | PASS |
| Head Replay 不一致检出 / 精确对照 | 检出 / 通过 | PASS |
| Test 访问请求 | 抛错拒绝 | PASS |
| 冻结模型 BN 不更新 / 无梯度 / 确定性 | 均满足 | PASS |

### 1.2 smoke 结果（单模型，小样本）

- 模型：`EXP-IR-001-FULL`；train 1,024 / val 512；
- Replay **0.0**；row_index 对齐 PASS；标签顺序 PASS；
- 吞吐：train 2,050 样本/秒（含 I/O 冷启动）、val 7,866 样本/秒；
- 结论：小规模工程验证通过，**不作研究结论**。

---

## 2. 全量提取（C1-B）

### 2.1 运行配置

| 项 | 值 |
|---|---|
| split | `multimodal_complete_scaffold_split.npz`（train 103,853 / val 12,981） |
| 设备 | NVIDIA GeForce RTX 5070 Laptop GPU（CUDA 12.8, cuDNN 9.19） |
| dtype / 精度 | FP32，autocast 关闭；`tf32_matmul=False`，`tf32_cudnn=True`（与冻结导出一致） |
| batch size | 512，num_workers 0，pin_memory |
| 归一化 | 原始逐谱 `max(abs)` |
| 模型状态 | `eval()` + `requires_grad_(False)` + `inference_mode()` |
| 加载 | `load_state_dict(strict=True)` |

### 2.2 逐模型结果

| 实验 ID | Task | 模态 | 耗时 s | Replay max\|Δ\| | 抽查 max\|Δ\| | 零方差维 |
|---|---|---:|---:|---:|---:|---:|
| EXP-IR-001-FULL | Shared14 | IR | 25.9 | 0.0 | 0.0 | 118 |
| EXP-IR-001-SEED123 | Shared14 | IR | 27.4 | 0.0 | 0.0 | 125 |
| EXP-IR-001-SEED2026 | Shared14 | IR | 31.2 | 0.0 | 0.0 | 124 |
| EXP-RAMAN-001-FULL | Shared14 | Raman | 29.0 | 0.0 | 0.0 | 136 |
| EXP-RAMAN-001-SEED123 | Shared14 | Raman | 29.5 | 0.0 | 0.0 | 127 |
| EXP-RAMAN-001-SEED2026 | Shared14 | Raman | 27.6 | 0.0 | 0.0 | 120 |
| EXP-UVVIS-001-FULL | Shared14 | UV-Vis | 12.6 | 0.0 | 0.0 | 144 |
| EXP-UVVIS-001-SEED123 | Shared14 | UV-Vis | 12.2 | 0.0 | 0.0 | 131 |
| EXP-UVVIS-001-SEED2026 | Shared14 | UV-Vis | 12.0 | 0.0 | 0.0 | 134 |
| EXP-IR-003-UVSPEC15-FULL | UVSPEC15 | IR | 28.2 | 0.0 | 0.0 | 129 |
| EXP-IR-003-UVSPEC15-SEED123 | UVSPEC15 | IR | 28.5 | 0.0 | 0.0 | 127 |
| EXP-IR-003-UVSPEC15-SEED2026 | UVSPEC15 | IR | 30.0 | 0.0 | 0.0 | 123 |
| EXP-RAMAN-003-UVSPEC15-FULL | UVSPEC15 | Raman | 28.9 | 0.0 | 0.0 | 123 |
| EXP-RAMAN-003-UVSPEC15-SEED123 | UVSPEC15 | Raman | 28.7 | 0.0 | 0.0 | 124 |
| EXP-RAMAN-003-UVSPEC15-SEED2026 | UVSPEC15 | Raman | 28.8 | 0.0 | 0.0 | 130 |
| EXP-UVVIS-003-UVSPEC15-FULL | UVSPEC15 | UV-Vis | 16.1 | 0.0 | 0.0 | 130 |
| EXP-UVVIS-003-UVSPEC15-SEED123 | UVSPEC15 | UV-Vis | 16.2 | 0.0 | 0.0 | 125 |
| EXP-UVVIS-003-UVSPEC15-SEED2026 | UVSPEC15 | UV-Vis | 9.2 | 0.0 | 0.0 | 125 |

- 总耗时 **422 秒**（约 7 分钟），平均 ≈ 5,630 样本/秒（含 I/O）；
- 稳态吞吐（独立探针）：IR 7,286 样本/秒；UV-Vis 10,345 样本/秒；
- GPU 峰值显存：IR 789 MB allocated / 904 MB reserved；UV-Vis 169 / 204 MB；
- 进程峰值 RSS ≈ 1.08 GB；机器内存 31.3 GB；
- 所有 18 个模型的 replay 与抽查误差均为 **0.0**（逐位一致）。

### 2.3 缓存结构

```
cache/line_c/embeddings/{Task}/{Modality}/{Run}/
    train.npy             (103853, 256) float32
    val.npy               (12981, 256) float32
    row_index_train.npy   (103853,) int64
    row_index_val.npy     (12981,) int64
    standardization.npz   mean/std（仅 Train 拟合）+ zero_variance_dim
    manifest.json         checkpoint 前后哈希、replay、哈希、环境、配置
```

数据区总量：`18 × (103853 + 12981) × 256 × 4 = 2,153,484,288 bytes`，**精确匹配**。

---

## 3. 硬门禁与调查记录（重要）

### 3.1 首次全量运行在模型 2 被拦下

- `EXP-IR-001-SEED123` 的 replay `max|Δ| = 1.7285e-6 > 1e-6` → **HARD FAIL**，批次立即中止；
- 未放宽阈值，按协议顺序排查。

### 3.2 根因

- 冻结概率由 Line B 的导出器在 **batch 512** 下、GPU FP32 计算；
- C1 首版 replay 把 12,981×256 与 256×14 **一次性 GEMM**，cuBLAS 的 tile/split 策略与 batch 512 不同，产生约 1e-6 的累加顺序差异；
- 验证：同一模型下，整矩阵 GEMM `max|Δ| = 1.73e-6`，按 512 分批 `max|Δ| = 0.0`。

### 3.3 处置

- 修正 **replay 的分批方式**（按冻结导出的 batch size 512），**容差保持 1e-6 不变**；
- 该修正属于协议中列明的"batch size 排查"，不是阈值放宽；
- 重跑后 18/18 均为 **0.0**。

### 3.4 smoke 抽查的同类问题

- 首版 M6 抽查以 batch 8 前向，`cudnn.allow_tf32=True` 下 cuDNN 选择不同卷积算法，出现约 3e-3 的**假差异**；
- 修正为"每模型每 split 取一段连续 512 行、按 batch 512 重新前向"，`max|Δ| = 0.0`。

---

## 4. WARN 调查

| 类型 | 数量 | 说明 | 结论 |
|---|---:|---|---|
| 零方差维度 | 18/18 | 118–144 / 256 维在 Train 上 `std < 1e-8` | **表征中大量 ReLU 单元恒为零**（冻结模型的固有特性）；标准化置 `scale=1`，C2 需注意有效维度约 112–138 |
| 完全相同的整行 | 6（均为 UV-Vis 模型） | train 6 行、val 17 行重复 | 与已知的重复分子组一致（UV 谱对同分子完全相同）；**已按 row_index 区分，不是索引错误** |

两类 WARN 均已登记在 `warnings.json`，不影响 A1–A11 的硬门禁。

---

## 5. 环境问题（记录）

- **numpy 的 BLAS matmul 在本环境会直接崩溃**（Windows 异常 `0xC06D007F`，连 2×2 矩阵都失败）；`torch` 的 CPU/GPU matmul 正常；
- 因此 C1 全部矩阵运算改用 torch（`F.linear`），未使用 `numpy @` / `np.dot`；
- 该问题不影响本次结果，但后续脚本必须避免 numpy matmul，或先修复 BLAS 运行库。

---

## 6. 产物清单

| 文件 | 内容 |
|---|---|
| `run_manifest.json` | 运行环境、配置、18 模型结果、耗时 |
| `embedding_inventory.csv` | 每模型 shape/dtype/finite/row_index/哈希/replay/抽查/零方差 |
| `head_replay_report.json` | 逐模型 replay 与抽查误差 |
| `row_alignment_report.json` | row_index 对齐与唯一性 |
| `warnings.json` | 24 条 WARN（零方差 + 重复行）及调查说明 |
| `acceptance.json` | A1–A11 + M6 判定（全部 true） |
| `synthetic_test_report.json` | 15 项合成自检 |
| `c1_final_report.md` | 本文件 |
| `smoke/run_manifest.json` | smoke 记录 |

缓存：`cache/line_c/embeddings/**`（2.15 GB，未纳入 Git）。

---

## 7. 边界声明

- 本报告不含任何模型训练或融合性能结论；
- 未访问 Test（C1 全程只索引 train / val；`load_split("test")` 会抛错）；
- 18 个冻结 checkpoint 在提取前后哈希一致，未被修改；
- C2 及之后阶段未启动。
