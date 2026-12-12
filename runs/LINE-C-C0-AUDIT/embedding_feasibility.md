# Line C · Embedding 提取可行性审计（C0-A）

> **结论：PASS（可直接提取 256 维 Embedding，无需修改任何已有模型源码）**
>
> 审计对象：`training/models/spectrum_cnn1d.py`、`training/datasets/qm9s_spectrum_dataset.py`、
> 18 个冻结 Line B checkpoint（只读 shape / metadata，未做 forward）。
>
> 审计日期：2026-12-07（Asia/Shanghai）。本文件不含任何新训练、新推理或 Test 结果。

---

## 1. 结论摘要

| 问题 | 结论 | 依据 |
|---|---|---|
| 能否直接提取 256 维 Embedding | **PASS** | `SpectrumStructureModel.forward()` 已显式返回 `{"embedding": z, "logits": logits}`（`spectrum_cnn1d.py:138-145`） |
| Embedding 在网络中的准确位置 | **PASS** | `encoder.projection` 的最后一层 ReLU 输出，即 `encoder` 的返回值（`spectrum_cnn1d.py:99-111`） |
| 是否位于分类头 / Dropout 之前 | **PASS** | `feature_head = nn.Linear(256, num_labels)` 在 `z` 之后（`L133-136`）；全模型 **0 个 Dropout 层**（源码与 18 份 state_dict 均无 dropout key） |
| 如何确保 Encoder 在 eval 模式冻结 | **PASS** | `model.eval()` + `torch.inference_mode()` + `requires_grad_(False)`；BN 使用冻结的 running statistics |
| 是否需要新增独立特征提取接口 | **不需要改源码**，只需新增只读提取脚本 | `out["embedding"]` 或 `model.encoder(x)` 均可 |
| 两种结构任务的 Encoder 能否公平复用 | **PASS（有约束）** | 同一 Task 内三模态架构、参数量、训练配方完全一致；**跨 Task 不可混用**（标签集不同） |
| 是否存在训练样本拟合 / 二级融合过拟合风险 | **WARN（真实存在，需协议约束）** | Encoder 在 train 上已拟合标签；train Embedding 会比 val 更可分 |
| 如何建立支持 mmap 的 Embedding 缓存 | **可行，见 §7** | `np.lib.format.open_memmap` 写入 + `np.load(mmap_mode="r")` 读取；单模型约 114 MB（train+val） |

---

## 2. 接口事实（源码级）

### 2.1 Encoder 结构

`SpectrumEncoder1D`（`spectrum_cnn1d.py:61-111`）：

```
stem:   Conv1d(1→32, k=15, stride=2) → BatchNorm1d(32) → ReLU
blocks: ResBlock(32→32) → ResBlock(32→64,s2) → ResBlock(64→128,s2) → ResBlock(128→128,s2)
pool:   AdaptiveAvgPool1d(16)            # 保留粗粒度谱位信息，非全局平均
project: Flatten → Linear(128*16 = 2048 → 256) → ReLU
return z                                 # 形状 [B, 256]
```

- 卷积核 k=7，残差块 2 层 Conv+BN（`ResidualBlock1D`，`L5-58`）。
- BatchNorm1d 共 **12 层**：stem 1 + blocks 8 + 三个 shortcut 3（block0 的 32→32 stride1 走 `Identity`）。
- 与 18 份冻结 checkpoint 的 state_dict 完全对应（实测：`n_batchnorm_layers=12`，`proj=[256,2048]`，`feature_head=[14|15,256]+bias`）。
- 全模型参数量 **1,018,234**（Shared14）/ **1,018,491**（UVSPEC15），差异仅来自 head 的 14 vs 15 行。

### 2.2 Embedding 的准确位置与语义

```
spectrum [B,1,L] → encoder → z [B,256] → feature_head(Linear) → logits [B,num_labels]
```

- **位置**：`encoder.projection`（Flatten + Linear + ReLU）的输出，即分类头输入。
- **维度**：256（`embedding_dim` 参数，config 与 checkpoint 一致）。
- **激活**：**post-ReLU**，因此 z 的所有分量 ≥ 0，**不是**零均值、也不是 L2 归一化向量。
- **Dropout**：模型内不存在任何 Dropout；`z` 与 `logits` 之间也无其他层。
- **位置编码**：`AdaptiveAvgPool1d(16)` 保留了 16 个粗粒度位置 bin，故 Embedding 隐含谱峰位置信息，而非纯强度直方图。

> 对 Line C 的直接含义：三模态 concat 得到 768 维、全非负、尺度依赖模态（IR/Raman 长度 3501 vs UV 701）。
> 融合头**不应**直接吃原始 concat 而不做标准化；建议按模态做 train 统计量的标准化或 LayerNorm（见 §6）。

### 2.3 冻结模型的可加载性

```python
import torch
from training.models.spectrum_cnn1d import SpectrumStructureModel

ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
model = SpectrumStructureModel(num_labels=ckpt["config"]["n_labels"]
                               if "n_labels" in ckpt["config"] else len(ckpt["label_names"]),
                               embedding_dim=256)
model.load_state_dict(ckpt["model_state_dict"], strict=True)   # strict 必须为 True
model.eval()
for p in model.parameters():
    p.requires_grad_(False)
```

- `state_dict` 键名与当前源码 1:1 对应（`encoder.*`、`feature_head.*`），`strict=True` 可直接通过 —— 说明**冻结 checkpoint 与当前模型源码是同一版本**，不存在架构漂移。
- checkpoint 内部保存了 `config`、`label_names`、`epoch`、`best_val_mAP`、`val_metrics`，可用于身份自校验（C1 应强制校验 label 顺序）。

### 2.4 输入归一化位置

归一化**不在模型里**，而在 Dataset：`QM9SSpectrumDataset._normalize()`（`qm9s_spectrum_dataset.py:66-78`），逐谱 `x / max(|x|)`，零谱不除。

- 该操作是**逐样本**的，不含任何跨 split 统计量，因此不构成泄漏；
- 提取 Embedding 时必须复现同一归一化（`normalization="max"`），否则 Embedding 与冻结概率不一致；
- 该归一化对三模态一致，是跨模态公平比较的前提之一。

---

## 3. 提取方式（三选一，均无需改源码）

| 方式 | 代码 | 说明 |
|---|---|---|
| A. 复用 forward 字典 | `z = model(x)["embedding"]` | 最稳，顺带得到 logits 便于做一致性校验 |
| B. 只调 encoder | `z = model.encoder(x)` | 省掉 head 计算，语义等价 |
| C. 注册 hook | `model.feature_head.register_forward_hook(...)` | 仅在需要验证"head 输入==encoder 输出"时使用 |

**推荐 A**：C1 的强制校验正是"用缓存 z 过 `feature_head` 后应逐元素复现冻结 Validation 概率"。

### 3.1 冻结与确定性要求（强制）

1. `model.eval()` —— 关闭 BN 的 batch 统计更新与（本例不存在的）Dropout。
2. `torch.inference_mode()`（或 `torch.no_grad()`）—— 不建图、不改参数。
3. `p.requires_grad_(False)` —— 防止误入优化器。
4. **FP32**：Line B 的冻结概率导出为 FP32（B0 R14 决议），提取 Embedding 必须同口径，否则"缓存 z → head → 概率"复现校验会出现 1e-3 量级差异。
5. 固定 `batch_size`、`num_workers`（建议 512 / 0，与冻结导出脚本一致），并记录 device。
6. 提取前后各算一次 checkpoint SHA256，写入缓存 manifest（证明未改动）。

---

## 4. 两种结构任务的 Encoder 复用公平性

Line B 冻结的是 **两套独立 Encoder**：

| Task | 标签集 | 每个模态的 Encoder | 训练标签数 |
|---|---|---|---|
| Shared14 | 14 类官能团 | `EXP-{IR,RAMAN,UVVIS}-001-*` | 14 |
| UVSPEC15 | 15 类 UV 专属语义 | `EXP-{IR,RAMAN,UVVIS}-003-*` | 15 |

结论与约束：

- **同 Task 内公平**：三模态的架构（1,018,234 / 1,018,491 参数）、损失（BCE）、BN 策略（Original）、归一化（max）、优化器与 epoch 预算完全一致，差异只有模态输入（3501 vs 701）。因此 Shared14 内的 IR/Raman/UV Embedding 可直接横向比较与融合。
- **跨 Task 不可混用**：`EXP-IR-001-*`（14 头）与 `EXP-IR-003-*`（15 头）是两次独立训练，Encoder 权重不同（SHA256 不同）。若在 UVSPEC15 融合里用 Shared14 的 IR Encoder，等于用不同监督信号训出的表征做对照，会把"监督任务差异"误读为"模态差异"。
- **规则**：Line C 的每条融合实验必须声明 `(task, encoder_supervision)` 二元组，且三个模态取自同一 Task。
- **UV 输入长度 701 不是不公平**：`AdaptiveAvgPool1d(16)` 使 Encoder 与输入长度无关，三个模态进入同一 2048→256 投影；长度差异是物理分辨率差异，不是模型容量差异。
- **一个不对称项**：Shared14 的 IR/Raman 训练集是 103,855，UV 是 103,853（多 2 条全零 UV 谱）。对 Encoder 质量影响可忽略，但**所有 Line C 融合训练必须用 103,853**（`multimodal_complete_scaffold_split.npz`），否则融合头会看到 2 条没有 UV 的样本。

---

## 5. 过拟合与泄漏风险（必须写进协议）

1. **训练样本拟合（最主要风险）**：Encoder 是在 train split 上监督训练的，因此 train Embedding 对 14/15 个标签已高度可分，而 val Embedding 不是。若融合头只在 train Embedding 上训练、用 train 内部划分选模，会系统性高估融合效果。
   - 约束：融合头的**所有**模型选择、早停、超参、阈值只能在 **Validation** 上做；Test 只在协议冻结后评估一次。
   - 约束：必须同时报告 `train-embedding 性能 / validation 性能 / test 性能` 三元组，量化二级过拟合幅度。
2. **二级融合过拟合**：768 维输入 + 104k 样本，容量本身不是问题；风险来自"Encoder 已拟合 + 融合头再拟合"的复合。缓解：weight decay、早停（Validation）、dropout 只加在**新融合头**（不改冻结模型）、modality dropout。
3. **不得在 Embedding 上做任何跨 split 拟合**：标准化统计量只能用 train Embedding 计算；PCA/白化若使用，也只用 train 拟合。
4. **标签泄漏**：UVSPEC15 标签来自结构标注，不是光谱输入；作为辅助监督目标是合法的多任务学习，不构成泄漏。但**不得**把 UVSPEC15 标签作为 gate 的输入特征（那会把"答案"喂给路由）——gate 只能用光谱派生的 Embedding 或预测概率。
5. **BN 状态**：缓存提取必须 `eval()`；若未来解冻微调，必须重新声明 BN 策略，且不得在 val/test 上更新 BN 统计量。
6. **确定性**：同 device、同 dtype、同 batch size 下 Embedding 应逐位可复现（Line B 已记录重复推理 bitwise 一致）；跨进程 FP16 曾有微小差异，故强制 FP32。

---

## 6. 融合头的输入构造建议（最小实现）

| 方案 | 维度 | 说明 |
|---|---|---|
| 原始 concat | 768 | 最简单，但三模态尺度不同、全非负 |
| 模态标准化后 concat | 768 | 每个模态用 **train** Embedding 的 mean/std 做 z-score，再 concat（推荐基线） |
| LayerNorm(concat) | 768 | 等价于可学习的逐维标准化，参数极少 |
| 投影到共享空间 | 3×d | 每个模态一个 `Linear(256→d)`（d=128/256），再 concat 或做 attention |

明确边界：**上述任何一层都是"新增模块"，不得修改 `spectrum_cnn1d.py`**；新增代码放在 `training/line_c/`。

---

## 7. Embedding 缓存设计（mmap）

### 7.1 目录布局

```
cache/line_c/embeddings/{Task}/{Modality}/{RunName}/
    train.npy          # [103853, 256] float32, C-order
    val.npy            # [12981, 256] float32
    row_index_train.npy# [103853] int64
    row_index_val.npy  # [12981] int64
    manifest.json      # 来源 checkpoint sha256、dtype、device、batch、归一化、耗时、哈希
```

（`cache/` 已被 `.gitignore` 覆盖，不进 Git。）

### 7.2 写入

```python
arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n, 256))
for start in range(0, n, chunk):          # chunk=8192，控制显存/内存峰值
    x = batch_of_spectra(start, chunk)     # 与训练一致的 max 归一化
    with torch.inference_mode():
        arr[start:start+len(x)] = model(x).cpu().numpy()
arr.flush(); del arr
```

### 7.3 读取

```python
z = np.load(path, mmap_mode="r")          # 不占常驻内存
batch = torch.from_numpy(np.asarray(z[idx]))   # idx 来自冻结 split
```

### 7.4 容量估算

| 范围 | 行数 | 单模型 | 18 模型 |
|---|---:|---:|---:|
| train + val | 116,834 | 114.1 MB | **2.05 GB** |
| 仅 val | 12,981 | 12.7 MB | 228 MB |

- float32 是必须的；float16 可把 2.05 GB 降到 1.02 GB，但会破坏"缓存 z → head → 冻结概率"的逐位校验，**不建议**。
- 若磁盘紧张，可先只缓存 **9 个 Task 对齐模型**（每个 Task 3 模态 × 3 seed），或**只缓存 val 做接口校验**，train 在训练时即时前向（代价是每 epoch 重复计算，104k×3 模态约 1–2 分钟/epoch，可接受）。

### 7.5 缓存一致性校验（C1 的验收门）

对每个模型：

```
sigmoid(feature_head(cached_val_z))  ==?  runs/LINE-B-PREDICTIONS/.../validation/probabilities.npy
```

要求 `max|Δ| <= 1e-6`（理想为 0），并记录到 `embedding_manifest.json`。这一步同时验证了：checkpoint 加载正确、归一化复现正确、行顺序正确、Embedding 位置正确。**只有该门通过，才允许进入 C2。**

---

## 8. 最小实现清单（不修改任何已有源码）

| 项 | 文件 | 性质 |
|---|---|---|
| 1 | `training/line_c/extract_embeddings.py` | 新增；只读加载 18 个 checkpoint，写 mmap 缓存 + manifest |
| 2 | `training/line_c/verify_embedding_cache.py` | 新增；缓存 → head → 冻结概率的一致性门 |
| 3 | `training/line_c/datasets/multimodal_embedding_dataset.py` | 新增；按 row_index 读取多模态 Embedding（mmap） |
| 4 | `training/line_c/models/fusion_*.py` | 新增；concat / gating / routing 头 |
| 5 | `training/line_c/metrics.py` | 新增；复用 Line B 的 AP/AUROC/F1 口径（从归档分支恢复） |

**不改动**：`training/models/spectrum_cnn1d.py`、`training/datasets/qm9s_spectrum_dataset.py`、18 个 checkpoint、任何 `runs/` 历史资产。

---

## 9. 待确认事项（提交 C0-B 协议时定稿）

1. Embedding 缓存范围：train+val 全量（2.05 GB）还是仅 val + 训练时即时前向？
2. 融合训练时 Encoder 是否**始终冻结**（建议：是；解冻只作为后期消融，且必须单独声明）。
3. 模态标准化统计量是否使用 train Embedding（建议：是）。
4. 是否允许"3 seed Embedding 平均"作为输入（建议：主表按 seed 报告，不做 Ensemble 输入）。

---

**一句话结论**：Encoder 与分类头之间的接口是干净的、显式的、无需改源码的；真正的风险不在"能否提取"，而在"提取出来之后如何避免把 Encoder 在 train 上的拟合当成融合收益"。
