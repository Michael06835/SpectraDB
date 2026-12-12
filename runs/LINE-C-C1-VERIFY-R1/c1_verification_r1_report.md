# C1-R1 缓存读取与验收补强报告

> 版本：`line-c-v1.0`（协议已冻结，未修改）
> 日期：2026-12-08
> 范围：修复上层复核发现的三项缺陷并重新独立验收；**未重新提取缓存**。
> 判定：**PASS（18/18 模型；B1–B12 + A10/A11 全部通过；负向测试 22/22）**

---

## 1. 三项缺陷与修复

### 1.1 `MultimodalEmbeddingDataset` 接受"行数相同但顺序错位"的模态缓存

**修复**：重写为严格加载器（`training/line_c/datasets/multimodal_embedding_dataset.py`）。

- 每个模态的 `row_index` 必须与**权威 split 逐元素一致**（不是只比行数）；
- 所有模态的 `row_index` 必须彼此逐元素一致（错位即 `AssetError: row_index differs`）；
- 同一数据集内 Task 必须一致、Seed 必须一致（新增 seed 守卫）；
- manifest 与实际资产交叉校验：`experiment_id / task / modality / seed / n_labels /
  checkpoint_sha256_before / row_index_sha256 / splits.sha256 / standardization.sha256`；
- `row_index` 必须 int64、1-D、唯一、范围合法；
- **局部位置 i 与全局 `row_index[i]` 显式区分**：特征按 `i` 读取，标签按 `row_index[i]` 读取，
  返回项同时给出 `local_index` 与 `row_index`；
- 标准化统计量必须为 256 维、有限、`std` 严格 > 0；
- 文件损坏（无法解析）统一转换为 `AssetError`；
- Test split 在 `load_split` 与 Dataset 两处均被拒绝。

### 1.2 `replay_max_abs_error` 对全 NaN 参考概率返回 0.0

**修复**：计算前强制校验并抛错（`training/line_c/common.py`）。

校验项：embedding 2-D；head 权重/偏置形状与 embedding/标签数匹配；参考概率形状等于
`(N, L)`；四类输入全部 finite；参考概率 ∈ [0,1]（容差 −1e-6/+1e-6）；输出概率 finite；
误差 finite；`batch_size > 0`。任一异常抛 `LineCError`，**不再有默认返回值**。
仍按 512 分批、容差 1e-6（口径不变）。

### 1.3 `verify_embedding_cache` 未比对重算哈希，A10/A11 硬编码 True

**修复**：新建 `training/line_c/verify_cache_r1.py` 重新验收（不改动 C1 原始记录）：

- 36 个 Embedding 文件、36 个索引文件、18 个标准化文件：**实际重算 SHA256 并与提取 manifest 比较**；
- manifest 的 Task/modality/seed/标签数/split/来源 checkpoint；checkpoint 当前哈希；
- 数据区 `nbytes` 与实际文件布局（`nbytes = rows × 256 × 4`，文件大小 = nbytes + npy header）；
- **Train-only mean/std 由原始 Train 缓存独立重算**（float64 累加）并与保存值比较；
- Head Replay 重新验证（严格版）＋源谱抽查（连续 512 行、batch 512）；
- 参考预测资产（概率、row_index）的实际哈希、有限性、[0,1] 范围；
- **A10 由 WARN 证据生成**：重复组数、涉及行数、组内 canonical SMILES 是否相同；
- **A11 由受控 split 访问生成**：记录实际 split 调用（仅 train/val）、验证 test 请求被拒绝；
  证明力声明为 `self_registered_scope_only`（自登记，非系统级监控）。

---

## 2. 复核结果（18/18 PASS）

| 检查 | 结果 |
|---|---|
| B1 36 个 Embedding 文件 SHA256 | PASS |
| B2 36 个索引文件 SHA256 | PASS |
| B3 18 个标准化文件 SHA256 | PASS |
| B4 manifest 身份（Task/modality/seed/labels/split） | PASS |
| B5 checkpoint 哈希与正式依赖注册表 | PASS |
| B6 参考预测资产（哈希/有限性/范围） | PASS |
| B7 数据区 nbytes | **2,153,484,288**（与理论精确相等） |
| B8 mean/std 独立重算 | PASS（最大偏差均值 4.8e-7、std 4.7e-7） |
| B9 Head Replay | **max\|Δ\| = 0.0** |
| B10 源谱抽查 | **0.0** |
| B11 split 访问受控 | PASS（仅 train/val） |
| B12 test 请求被拒绝 | PASS |
| A10 WARN 证据 | PASS（24 条 WARN 有证据） |
| A11 受控访问证据 | PASS |

**重复 Embedding 证据（A10）**：6 个 UV-Vis 模型共 **138 个重复组**，
`groups_same_molecule = 138`、`different_molecule = 0`、`unknown = 0`
（按 canonical SMILES 核验）→ 可解释为同分子重复，**不是索引错位**。

**近零方差**：118–144 / 256 维 `std < 1e-8`。报告只陈述"数值近零"，
**不宣称**"全部神经元恒为零"；同时记录 4096 行样本的恒零维数作为描述性诊断。

---

## 3. 负向测试（22/22 PASS）

`training/line_c/negative_tests_r1.py` 直接调用生产加载/校验代码：

| 场景 | 期望 | 结果 |
|---|---|---|
| 正常资产打开 / Dataset 取值 | 通过 | PASS |
| 单模态 row_index 顺序错位 | 拒绝 | PASS |
| 多模态 row_index 不一致 | 拒绝 | PASS |
| 混用不同 Task | 拒绝 | PASS |
| 混用不同 Seed | 拒绝 | PASS |
| Embedding 文件篡改 | 拒绝（哈希） | PASS |
| 索引文件损坏 | 拒绝（不可读） | PASS |
| 索引值与 manifest 哈希不符 | 拒绝（哈希） | PASS |
| 统计量被篡改 | 拒绝（哈希） | PASS |
| `std = 0` / `std = NaN` | 拒绝 | PASS |
| 参考概率含 NaN | 抛错 | PASS |
| head 权重含 NaN | 抛错 | PASS |
| Replay 形状不一致 | 抛错 | PASS |
| 参考概率越界 | 抛错 | PASS |
| 非法 split（`test`） | 拒绝 | PASS |
| 缓存不完整（缺 val.npy） | 拒绝 | PASS |
| 已存在输出目录 | 拒绝 | PASS |
| manifest 声称 replay 失败 | 拒绝 | PASS |

---

## 4. 代码变更留痕

- 变更前副本：`runs/LINE-C-C1-VERIFY-R1/code_before/`；哈希：`code_before_hashes.json`；
- 变更后哈希：`code_change_manifest.json`（`changed` 为 `common.py` 与
  `datasets/multimodal_embedding_dataset.py`）；
- 全部当前代码清单：`code_inventory_r1.json`（10 个文件）；
- `training/models/spectrum_cnn1d.py` 与 `training/datasets/qm9s_spectrum_dataset.py`
  哈希未变（与 Line B 冻结溯源一致）。

---

## 5. 未改动项与边界

- 未重新提取任何 Embedding；未删除、未覆盖 C1 原始缓存；
- 未修改 `runs/LINE-C-C1-EXTRACT/` 下任何原始验收记录；
- 未修改冻结协议、Line A/B 模型、实验矩阵；
- 未访问 Test；
- 结论仅覆盖"缓存读取与验收"，不涉及任何融合性能。

**放行结论：C1-R1 通过，允许进入 C2-pre。**
