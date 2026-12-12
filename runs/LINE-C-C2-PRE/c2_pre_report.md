# C2-pre 融合模型实施与架构验收报告

> 版本：`line-c-v1.0`（协议已冻结）
> 日期：2026-12-08
> 判定：**PASS**（144/144 训练型记录参数量一致；形状、门控、λ 同构、梯度边界、
> UV 遮蔽、数据集完整性全部通过；0 失败）
> 边界：**仅 CPU 合成数据**，未用真实数据训练、未评价任何科学性能。

---

## 1. 新增代码

| 文件 | 作用 |
|---|---|
| `training/line_c/models/fusion.py` | 融合模型（门控 / 逐标签头 / 注意力 / 双头） |
| `training/line_c/models/__init__.py` | 模型工厂（矩阵行 → 模型）与参数计数 |
| `training/line_c/metrics.py` | Macro-AP / AUROC / F1 / 逐标签 / Val-F1 阈值 |
| `training/line_c/c2_pre_acceptance.py` | 本报告的验收脚本 |

未修改 `training/models/spectrum_cnn1d.py` 与 `training/datasets/qm9s_spectrum_dataset.py`
（哈希与 Line B 冻结溯源一致）。

---

## 2. 参数量验收（144/144 完全一致）

对每条训练型记录实际实例化并计数，与矩阵 `trainable_params` 逐条比较：

| 架构 | Shared14 (L=14) | UVSPEC15 (L=15) | 矩阵一致 |
|---|---:|---:|---|
| `single_head` | 3,598 | 3,855 | ✅ |
| `concat_linear` (2m / 3m) | 7,182 / 10,766 | 7,695 / 11,535 | ✅ |
| `concat_mlp` (2m / 3m) | 269,838 / 400,910 | 270,351 / 401,423 | ✅ |
| `static_weight` | 100,497 | 100,626 | ✅ |
| `sample_gate` | 150,161 | 150,290 | ✅ |
| `generic_attention` | 166,542 | 166,671 | ✅ |
| `label_gate` | 209,848 | 210,748 | ✅ |
| `chem_sample_gate` | 152,081 | 152,210 | ✅ |
| **`chem_label_gate`** | **213,688** | **214,588** | ✅ |
| `chem_label_gate_matched` | 213,688 | 214,588 | ✅ |
| `chem_label_gate_permuted_train` | 213,688 | 214,588 | ✅ |
| `label_gate_2m` | 140,586 | 141,229 | ✅ |
| `concat_proj` | 104,078 | 104,463 | ✅ |
| `capacity_matched_mlp` | 150,350 | 150,543 | ✅ |
| `aux_dualhead_concat` | 408,605 | 408,605 | ✅ |
| `aux_dualhead_chem_label` | 219,463 | 219,978 | ✅ |

> 发现并修正两处实现缺陷（未改动矩阵数字）：
> 1. `generic_attention` 初始实现遗漏 `proj`（3×32,896），导致 67,854 ≠ 166,542 → 补上模态投影；
> 2. `aux_dualhead_chem_label` 使用线性头而非逐标签头 → 改为 per-label 头（参数量不变）。
> 修正前均被验收脚本以"参数量不一致"拦下，未进入训练。

---

## 3. Tensor 形状与门控

| 架构 | logits | 门控形状 | Softmax 维 | 校验 |
|---|---|---|---|---|
| `single_head` / `concat_*` / `capacity_matched_mlp` / `concat_proj` | `[4,L]` | — | — | ✅ |
| `static_weight` | `[4,L]` | `[4,3]` | dim=1 | 行和 = 1 ✅ |
| `sample_gate` / `chem_sample_gate` | `[4,L]` | `[4,3]` | dim=1 | 行和 = 1 ✅ |
| `label_gate` / `label_gate_2m` / `chem_label_gate*` | `[4,L]` | `[4,L,3]`（2m 为 `[4,L,2]`） | dim=2 | 每标签行和 = 1 ✅ |
| `generic_attention` | `[4,L]` | `[4,3,3]` | dim=-1（key） | 行和 = 1 ✅；含 128→128 输出投影 ✅ |
| `aux_dualhead_*` | `[4,L]` | 视 trunk | — | aux logits `[4,L_aux]` ✅ |

- 144/144 logits 形状正确且有限；BCEWithLogitsLoss 输入正确（loss 有限）。
- 优化器参数总数 = 模型可训练参数（**冻结 Encoder 不在优化器内**）。

---

## 4. λ 同构（12/12）

每个 (trunk, task, seed) 内，λ=0 与全部非零 λ 的 `state_dict` 键集合与参数量完全一致
（C6 共 12 组：2 trunk × 2 task × 3 seed 的分组中，λ 行同构）。

---

## 5. 梯度边界（12/12，`aux_dualhead_chem_label`）

对辅助损失单独反传后：

| 量 | 观测 | 结论 |
|---|---|---|
| 辅助头梯度之和 | > 0 | 辅助头被直接更新 ✅ |
| 共享投影 `P_m` 梯度之和 | > 0 | 投影被直接更新 ✅ |
| Gate MLP 梯度之和 | **0.0** | 不被辅助损失直接更新 ✅ |
| 主任务逐标签头梯度之和 | **0.0** | 主头不被辅助损失更新 ✅ |

与正式协议 §8.2 的梯度边界完全一致。

---

## 6. UV 遮蔽（6/6）

对 `chem_label_gate` 在推理期 `mask="UVVIS"`：

- 改变 15 维语义条件输入 → 输出 logits **完全不变**（`allclose`）；
- 输出与未遮蔽时不同（遮蔽生效）；
- UV 门控列严格为 0；
- 门控沿模态维重新归一化为 1。

即 **MASK-UVVIS 同时移除了 UV 的 Embedding 与语义信息通路**。

---

## 7. 数据集完整性（真实缓存，廉价校验）

| Task | 模态数 | 行数 | row_index→标签映射 | 标签维度 |
|---|---:|---:|---|---|
| Shared14 | 3 | 103,853 | 正确（抽查 0/1/12981） | 14 |
| UVSPEC15 | 3 | 103,853 | 正确 | 15 |

未做全量 2 GB 哈希（该工作已在 C1-R1 完成并登记）；此处只验证加载器与行映射。

---

## 8. 产物

| 文件 | 内容 |
|---|---|
| `architecture_acceptance.json` | 144 条验收记录 + λ 同构 + 汇总 |
| `parameter_count_report.csv` | 每条记录的期望/实际参数量 |
| `tensor_shape_report.json` | 输入/输出/门控/aux 形状 |
| `gradient_boundary_report.json` | 辅助损失梯度边界 + UV 遮蔽 |
| `dataset_integrity_tests.json` | 两个 Task 的数据集加载与行映射 |

**结论：C2-pre 通过，允许进入 C2 正式训练。**
