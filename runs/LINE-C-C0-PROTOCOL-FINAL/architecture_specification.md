# Line C 融合架构规格（line-c-v1.0 · 正式冻结版）

> 归属：`line_c_protocol_v1.0_DRAFT.md`（draft.2）§6。
> 版本：`line-c-v1.0`；状态：**FROZEN**（见同目录 `FREEZE.json`）。
> 参数量均为**解析计算**（不含冻结 Encoder），与 `experiment_matrix.csv` 的 `trainable_params` 一一对应；
> C2 训练前须由 CPU 实例化验收核对（见 §9）。

---

## 0. 记号

| 记号 | 含义 | 值 |
|---|---|---|
| `B` | batch size | 512 |
| `L` | 主任务标签数 | Shared14 = 14；UVSPEC15 = 15 |
| `L_aux` | 辅助任务标签数 | Shared14 主任务时 = 15；UVSPEC15 主任务时 = 14 |
| `M` | 模态数 | 2（IR+Raman）或 3（IR+Raman+UV-Vis） |
| `E` | Encoder 输出维度 | 256（冻结） |
| `D` | 共享投影维度 | 128 |
| `S` | 化学语义条件维度 | 15 |
| `z_m` | 冻结 Encoder 输出 | `[B, 256]` |
| `z'_m` | 共享空间投影 | `[B, 128]`，`z'_m = ReLU(P_m z_m + b_m)` |

**冻结参数口径**（R1 实测，不含 BN buffer）：

| 项 | Shared14 模型 | UVSPEC15 模型 |
|---|---:|---:|
| `model.parameters()` | **1,016,110** | **1,016,367** |
| BN buffer 元素 | 2,124 | 2,124 |
| `state_dict` 全元素 | 1,018,234 | 1,018,491 |
| Line C 可训练（Encoder 冻结） | **0** | **0** |

---

## 1. 共用前端

```
z_m = FrozenEncoder_m(x_m)              # [B,256]，eval + no_grad + FP32
z'_m = ReLU(Linear_m(256 → 128)(z_m))   # [B,128]
c    = concat_m z'_m                    # [B, M*128]
```

- `P_m` 为每模态独立的可学习投影（参数 `256*128 + 128 = 32,896`/模态）；
- 不对三个 Encoder 的 256 维坐标作"一一对应"假设（投影就是为了对齐）；
- `c` 的维度：M=2 → 256；M=3 → 384。

---

## 2. 门控与分类头（逐架构）

### 2.1 `static_weight`（C3）

```
w ∈ R^M                       # 可学习，初始化 0
g = softmax(w)                # [M]
h = Σ_m g_m · z'_m            # [B,128]
logits = W h + b              # [B,L]
```

- Softmax 维度：模态维（唯一维）。
- 参数：`M*32,896 + M + (128L + L)`。

### 2.2 `sample_gate`（C3）

```
g = softmax( MLP(c) )          # MLP: M*128 → 128 → M；softmax over M
h = Σ_m g_m ⊙ z'_m             # [B,128]
logits = W h + b               # [B,L]
```

- `g`：`[B, M]`，softmax `dim=1`。
- 参数：`M*32,896 + (M*128*128 + 128) + (128M + M) + (128L + L)`。

### 2.3 `generic_attention`（C3）

```
tokens = stack([z'_1, ..., z'_M])          # [B, M, 128]
Q,K,V = Linear_qkv(tokens)                 # 128 -> 3*128，各 [B,M,128]
A = softmax(Q Kᵀ / sqrt(128), dim=-1)      # [B,M,M]
u = A V                                    # [B,M,128]
v = mean_m u                               # [B,128]
o = W_out v + b_out                        # [B,128] 输出投影（128→128）
logits = W o + b                           # [B,L]
```

- Softmax 维度：key 维（`dim=-1`）。
- 参数：`M*32,896 + (128*384 + 384) + (128*128 + 128) + (128L + L)`
  = `M*32,896 + 49,536 + 16,512 + 128L + L`。
- 说明：Draft.1 的公式按 768 维输入计算，与"3 个 128 维 token"的描述不一致，draft.2 已修正为 128 维 token。

### 2.4 `label_gate`（C4，Generic Label-wise Gate）

```
G = softmax( MLP(c) )          # MLP: M*128 → 256 → M*L；softmax over M
                               # 重排为 [B, L, M]
h_{b,l} = Σ_m G_{b,l,m} · z'_{m,b}     # [B, L, 128]
logit_{b,l} = w_l · h_{b,l} + b_l      # 每标签独立线性头 → [B, L]
```

- `G`：`[B, L, M]`，softmax `dim=2`（模态维）。
- 融合特征 `h`：`[B, L, 128]`。
- 分类头：**每标签一个** `Linear(128 → 1)`，等价于参数 `[L,128] + [L]`。
- 参数：`M*32,896 + (M*128*256 + 256) + (256*M*L + M*L) + (128L + L)`。

### 2.5 `chem_sample_gate`（C5，权重粒度对照，原 `chem_gate`）

```
s = chemistry_condition(...)   # [B,15]
g = softmax( MLP([c ; s]) )    # [B, M]，softmax over M
h = Σ_m g_m ⊙ z'_m             # [B,128]
logits = W h + b               # [B,L]
```

- 输入 `[c ; s]`：`[B, M*128 + 15]`；M=3 时为 **399 维**（不是 Draft.1 公式里的 783）。
- 参数：`M*32,896 + ((M*128+15)*128 + 128) + (128M + M) + (128L + L)`。

### 2.6 `chem_label_gate`（C5，**主模型**）

```
s = chemistry_condition(...)            # [B,15]
u = [c ; s]                             # [B, M*128 + 15]  (M=3 → 399)
G = softmax( MLP(u) )                   # MLP: (M*128+15) → 256 → M*L
                                        # 重排为 [B, L, M]，softmax dim=2
h_{b,l} = Σ_m G_{b,l,m} · z'_{m,b}      # [B, L, 128]
logit_{b,l} = w_l · h_{b,l} + b_l       # [B, L]
loss = BCEWithLogitsLoss(logits, y)     # y: [B, L]
```

- 门控输出：**`[B, L, M]`**，`softmax(dim=2)` —— 样本 × 标签 × 模态三重依赖；
- 融合特征：`[B, L, 128]`（每标签一个 128 维向量）；
- 分类头：`L` 个独立的 `Linear(128 → 1)`；
- 参数：`M*32,896 + ((M*128+15)*256 + 256) + (256*M*L + M*L) + (128L + L)`。

**M=3 时的具体值**：

| L | `G` 形状 | `h` 形状 | 门控 MLP 参数 | 头参数 | 总可训练 |
|---:|---|---|---:|---:|---:|
| 14 | `[B,14,3]` | `[B,14,128]` | 102,400 + 10,794 | 1,806 | **213,688** |
| 15 | `[B,15,3]` | `[B,15,128]` | 102,400 + 11,565 | 1,935 | **214,588** |

### 2.7 `label_gate_2m`（C5，HC6 双模态对照）

```
M=2，无化学语义条件，无任何 UV 派生输入
G = softmax(MLP(c: 256 → 256 → 2L))     # [B,L,2]，softmax dim=2
h_{b,l} = Σ_{m∈{IR,R}} G · z'_{m,b}     # [B,L,128]
logit_{b,l} = w_l · h_{b,l} + b_l       # [B,L]
```

- 参数：`2*32,896 + (256*256 + 256) + (256*2L + 2L) + (128L + L)`
  = L=14：**140,586**；L=15：**141,229**。
- 与 `chem_label_gate` 的差异：少 1 个模态（−32,896 投影）、无 15 维语义条件（−15*256）。

### 2.8 `concat_proj`（C7）

```
c = concat_m z'_m                 # [B, M*128]
logits = Linear(M*128 → L)(c)     # [B,L]
```

- 参数：`M*32,896 + M*128*L + L`。M=3, L=14：**104,078**。

### 2.9 `capacity_matched_mlp`（C7）

```
logits = Linear(M*256 → h → L)    # h 选取使总参数 ≈ sample_gate
h = round((P_sample_gate − L) / (M*256 + 1 + L))
```

- L=14：h=192，参数 **150,350**（sample_gate = 150,161，比 1.0013）；
- L=15：h=192，参数 **150,543**（sample_gate = 150,290，比 1.0017）。
- 注意：该模型直接吃原始 `[z_1..z_M]`（M*256），不含投影，属于"容量匹配但不含对齐投影"的对照。

### 2.10 `aux_dualhead_*`（C6）

```
主任务头：logits_main = Head_main(...)          # L 维
辅助头：  logits_aux  = Head_aux(rep)           # L_aux 维
loss = BCE(logits_main, y_main) + λ · BCE(logits_aux, y_aux)
```

| 变体 | 主 trunk | 辅助头输入 `rep` | 辅助头参数 |
|---|---|---|---|
| `aux_dualhead_concat` | `concat_mlp`（768→512→L） | 512 维隐层 | 512→15：**7,695**；512→14：**7,182** |
| `aux_dualhead_chem_label` | `chem_label_gate` | 投影后拼接 `c`（384） | 384→15：**5,775**；384→14：**5,390** |

- **λ=0 对照必须使用完全相同的双头架构**（同一 trunk、同一辅助头、同一初始化政策），仅 `λ=0`；
  因此 C6 矩阵中每个 trunk 都含 `L00` 行。
- `aux_dualhead_concat`：Shared14 主任务（L=14, aux=15）与 UVSPEC15 主任务（L=15, aux=14）的
  总可训练参数均为 **408,605**（对称）；
- `aux_dualhead_chem_label`：Shared14 主任务 **219,463**；UVSPEC15 主任务 **219,978**；
- 辅助标签**只作为损失目标**，绝不进入门控输入。

**C6 的化学语义输入继承（正式冻结版修正）**：
`aux_dualhead_chem_label` 是 `chem_label_gate` 主干 + 辅助头的组合模型，因此必须
**完整继承**同 Task、同 Seed 的 `chem_label_gate` 化学语义输入：

| 项 | Shared14 主任务 | UVSPEC15 主任务 |
|---|---|---|
| `aux_encoder_source` | `uvspec15_uvvis`（额外冻结 Encoder） | `backbone_uvvis(uvspec15)` |
| `aux_semantic_source` | `uvspec15_head_probs` | `uvspec15_head_probs` |
| `aux_feature_transform` | `sigmoid_of_frozen_15label_head` | `sigmoid_of_frozen_15label_head` |
| `extra_frozen_params` | 1,016,367 | 0 |
| `gate_output_shape` / `softmax_dim` | `B×L×3` / `dim=2` | `B×L×3` / `dim=2` |
| `aux_task`（损失目标） | `uvspec15`（15 类真实标签） | `shared14`（14 类真实标签） |

**梯度边界**：辅助损失直接更新①新增辅助头、②共享投影层 `P_m`；经由 384 维拼接特征
`c` **间接影响** Gate 的学习。辅助损失**不直接更新 Gate MLP**，也**不改变冻结 CNN 的
任何参数**。不得把该模型描述为"辅助损失训练了门控"或"辅助损失改变了 Encoder 表征"。

`aux_dualhead_concat` 不使用化学语义条件（`aux_encoder_source=none`、
`aux_semantic_source=none`），其辅助头接在 512 维隐层上。

### 2.11 纯基线（零训练）

| 配置 | 定义 |
|---|---|
| `best_single` | 冻结概率（Shared14=IR，UVSPEC15=Raman），三 seed 各自评估 |
| `none_prob_average` | 冻结概率等权平均（2 或 3 模态，或指定模态对） |

---

## 3. 化学语义条件 `s` 的三种来源

| 名称 | 构造 | 使用场景 |
|---|---|---|
| **semantic** | `s = sigmoid(FrozenHead15(z_UV))`，`z_UV` 来自冻结 UVSPEC15 模型 | `chem_label_gate`、`chem_sample_gate` |
| **matched（非语义）** | `e = FrozenEncoder_UV(x_UV) ∈ R^256`；`s = zscore_train(R_fixed · e)`，`R_fixed ∈ R^{15×256}` 由 `numpy.random.default_rng(20261207)` 生成并冻结；标准化用 **Train** 统计量 | `chem_label_gate_matched` |
| **permuted** | 对 semantic 条件在 split 内做固定行置换（`shuffle_seed=20261207`） | `*_permuted_train`（训练+评估同一映射）、`*_permuted_infer`（仅推断） |

约束：

1. **matched 与 semantic 必须来自不同构造**，禁止共用同一 15 维语义输入；
2. matched 使用与 semantic **同一个额外 Encoder**（Shared14）或**同一主干 UV Encoder**（UVSPEC15），
   因此"额外光谱信息"完全相同，唯一差异是"这 15 维是否承载标签语义"；
3. 随机投影矩阵 `R_fixed` 只生成一次并缓存（路径与 SHA256 写入 manifest），
   **不得**根据结果重新生成或挑选；
4. 置换只在各自 split 内进行，**禁止跨 split 交换样本**；置换索引数组缓存并记录 SHA256；
5. **UVSPEC15 任务**：semantic 条件由已参与融合的同一个 UV Encoder 计算，
   因此新增的是**显式化学语义表示与归纳偏置**，不是新的独立光谱信息；
6. **Shared14 任务**：semantic 条件来自另一个 Task 的 UV Encoder（额外冻结模型，1,016,367 参数），
   属于显式登记的跨 Task 辅助分支。

### 3.1 标准化：原始 Embedding 与融合输入分离

| 用途 | 使用哪一版 Embedding | 统计量来源 |
|---|---|---|
| 冻结分类头 / Head Replay | **原始 FP32 Embedding**（`train.npy` / `val.npy`） | 无（不标准化） |
| 新增融合头（投影、门控、分类头） | **Train-only z-score 版** | 仅 Train Embedding |
| 化学语义条件 `s` | 先 `sigmoid(frozen_head(raw_z_UV))`，再 z-score | 仅 Train 的 `s` |
| matched 条件 | 先 `e @ R.T`（e=原始 256 维 UV 嵌入），再 z-score | 仅 Train 的对应条件 |

- **冻结 UVSPEC15 分类头必须使用原始 Embedding**；若用 z-score 版会导致 Head Replay 失败；
- semantic 与 matched 各自使用**独立的** Train-only 标准化统计量（两张表，各自记录 SHA256）；
- 标准化统计量**禁止**使用 Validation 或 Test 拟合；
- 原始 Embedding 缓存文件**不得**被标准化版本覆盖，两种版本按文件名区分。

### 3.2 固定随机投影与置换规则

- 随机投影矩阵 `R`：`numpy.random.default_rng(20261207).normal(size=(15,256))`，
  只生成一次并缓存为 `cache/line_c/conditions/random_projection_15x256_seed20261207.npy`，
  记录 SHA256；**不得**依据任何结果重新生成或挑选；
- 置换索引：对每个 split（train / val）**分别**用 `default_rng(20261207)` 生成
  `perm = rng.permutation(n_split)`，缓存为 `perm_train.npy` / `perm_val.npy` 并记录 SHA256；
  **禁止跨 split 交换样本**（不得用 train 的置换去索引 val）；
- `permuted_train` 模型在**训练与评估使用同一固定映射**（即在其训练条件下被评估）；
- `permuted_infer` 只对评估期生效，复用正常训练的权重。


---

## 4. 门控语义速查表

| 架构 | 门控形状 | Softmax 维 | 依赖样本 | 依赖标签 | 依赖化学语义 |
|---|---|---|---|---|---|
| `static_weight` | `[M]` | 唯一维 | 否 | 否 | 否 |
| `sample_gate` | `[B,M]` | dim=1 | 是 | 否 | 否 |
| `label_gate` | `[B,L,M]` | dim=2 | 是 | 是 | 否 |
| `chem_sample_gate` | `[B,M]` | dim=1 | 是 | 否 | 是 |
| **`chem_label_gate`** | **`[B,L,M]`** | **dim=2** | **是** | **是** | **是** |
| `label_gate_2m` | `[B,L,2]` | dim=2 | 是 | 是 | 否（且无 UV） |
| `generic_attention` | `[B,M,M]` | `dim=-1`（key） | 是 | 否 | 否 |

---

## 5. 参数量总表（可训练，不含冻结 Encoder）

| 架构 | L=14 (Shared14) | L=15 (UVSPEC15) |
|---|---:|---:|
| `single_head` | 3,598 | 3,855 |
| `concat_linear` (M=2 / M=3) | 7,182 / 10,766 | 7,695 / 11,535 |
| `concat_mlp` (M=2 / M=3) | 269,838 / 400,910 | 270,351 / 401,423 |
| `static_weight` | 100,497 | 100,626 |
| `sample_gate` | 150,161 | 150,290 |
| `generic_attention` | 166,542 | 166,671 |
| `label_gate` | 209,848 | 210,748 |
| `chem_sample_gate` | 152,081 | 152,210 |
| **`chem_label_gate`** | **213,688** | **214,588** |
| `chem_label_gate_matched` | 213,688 | 214,588 |
| `chem_label_gate_permuted_train` | 213,688 | 214,588 |
| `label_gate_2m` | 140,586 | 141,229 |
| `concat_proj` | 104,078 | 104,463 |
| `capacity_matched_mlp` | 150,350 | 150,543 |
| `aux_dualhead_concat` (λ 任意) | 408,605 | 408,605 |
| `aux_dualhead_chem_label` | 219,463 | 219,978 |

**冻结侧参数量**：

| 场景 | 参与前向的冻结参数 | 其中额外 Encoder |
|---|---:|---:|
| Shared14，2 模态 | 2,032,220 | 0 |
| Shared14，3 模态 | 3,048,330 | 0 |
| Shared14，C5 化学分支 | 4,064,697 | **1,016,367**（1 个） |
| UVSPEC15，2 模态 | 2,032,734 | 0 |
| UVSPEC15，3 模态 | 3,049,101 | 0 |
| UVSPEC15，C5 化学分支 | 3,049,101 | 0（复用主干 UV） |

---

## 6. 前向伪代码（主模型）

```python
# 冻结部分
with torch.inference_mode():
    z = {m: frozen[m](x[m]) for m in modalities}            # [B,256] each
z = {m: detach(z[m]) for m in z}

# 可训练部分
zp = {m: relu(P[m](z[m])) for m in modalities}              # [B,128]
c = torch.cat([zp[m] for m in modalities], dim=1)           # [B,384]

s = semantic_condition(x_uv)                                # [B,15]，no_grad
u = torch.cat([c, s], dim=1)                                # [B,399]

G = torch.softmax(gate_mlp(u).view(B, L, M), dim=2)         # [B,L,3]
H = torch.stack([zp[m] for m in modalities], dim=2)         # [B,128,3]
H = H.permute(0, 2, 1)                                      # [B,3,128]
h = torch.einsum('blm,bmd->bld', G, H)                      # [B,L,128]

logits = torch.einsum('bld,ld->bl', h, W) + b               # [B,L]
loss = BCEWithLogitsLoss()(logits, y_labels)
```

---

## 7. 训练配置（全部融合头一致）

| 项 | 值 |
|---|---|
| 优化器 | AdamW |
| lr | 1e-3 |
| weight decay | 1e-4 |
| batch size | 512 |
| max epochs | 50 |
| early stopping | patience 8，监控 Validation Macro-AP |
| 损失 | BCEWithLogitsLoss（`use_pos_weight=False`） |
| 初始化 | 门控 MLP 最后一层零初始化（使初始 `g` 均匀）；投影与头使用默认初始化 |
| 随机种子 | 42 / 123 / 2026 |

---

## 8. 与 Draft.1 的架构差异

| 项 | Draft.1 | Draft.2 |
|---|---|---|
| C5 主模型 | `chem_gate`（`[B,3]`） | **`chem_label_gate`（`[B,L,3]`）** |
| 旧 `chem_gate` | 主模型 | 更名 `chem_sample_gate`，降为粒度对照 |
| C5 输入维 | 公式按 783 计 | **399** |
| Attention | 768 维 token | **128 维 token × 3** |
| C6 辅助头 | 未分 14/15 | **512→15=7,695；512→14=7,182** |
| 额外 Encoder 计数 | 1,018,491（含 buffer） | **1,016,367（不含 buffer）** |
| matched 条件 | 未定义 | 固定随机投影 + Train z-score，种子 20261207 |

---

## 9. CPU 实例化验收（C2 前必须执行）

对每个架构、每个 (L, M) 组合：

1. 构造模块，打印每层输出形状，核对本文档表格；
2. `sum(p.numel() for p in model.parameters() if p.requires_grad)` 必须等于 `trainable_params`；
3. `gate_output_shape` 与 `softmax_dim` 必须与 §4 一致；
4. `capacity_matched_mlp / sample_gate` 参数量比必须在 [0.95, 1.05]；
5. 一次随机前向（CPU、`torch.inference_mode`）验证输出 `[B,L]` 且有限；
6. 结果写入 `runs/LINE-C-C2-PREFLIGHT/architecture_conformance.json`。

任一项不符 → 停止 C2，先修协议。

---

## 10. 模态遮蔽干预政策（推断期）

MASK-IR 与 MASK-UVVIS 是**推断期干预**，不是缺失模态训练结果，也不是因果归因。
固定政策（实现必须与本文一致，并在 manifest 中记录实际实现）：

1. **标准化 Embedding 零值替换**：对被遮蔽模态，令 `z'_m = 0`（即替换为 Train 均值，
   因为融合输入使用 Train-only z-score）；不得用随机噪声或 batch 统计量替代；
2. **门控屏蔽**：令 `G[:,:,m] = 0`；
3. **剩余模态权重重新归一化**：`G ← G / Σ_{m≠mask} G`；若分母为 0（极端情形），
   退化为剩余模态等权；
4. **MASK-UVVIS 必须同步屏蔽 UV 派生的 15 维语义条件**：令 `s = 0`（z-score 后的均值），
   并禁止任何其他 UV 信息通路（包括 matched 条件与 UV 投影）；
5. 遮蔽后重新计算 logits，不重新训练、不重新校准阈值；
6. 报告为 `P(性能 | 推断期遮蔽)`，不得表述为"去掉 UV 后的真实性能"或"UV 的因果贡献"。
