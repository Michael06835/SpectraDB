# C7 正式执行方案（仅准备，未执行）

> 依据：`runs/LINE-C-C0-PROTOCOL-FINAL/experiment_matrix.csv`（权威）
> 训练型 12 条、干预型 12 条；**本轮未启动任何 C7 正式实验**。

## 1. 训练型条件

| 配置 | Run | 每 Task/Seed 参数量 |
|---|---|---|
| `concat_proj` | 6（2 Task × 3 Seed） | 104,078 / 104,463 |
| `capacity_matched_mlp` | 6（2 Task × 3 Seed） | 150,350 / 150,543 |

- 训练条件与 C2–C6 一致：AdamW、lr 1e-3、wd 1e-4、batch 512、max 50 epoch、
  patience 8、BCEWithLogitsLoss、Validation 主任务 Macro-AP 选模、Train-only z-score、冻结 CNN。
- `concat_proj`：三模态各经 256→128 投影后拼接（384 维）再接线性头，用于检验"投影降维"的作用。
- `capacity_matched_mlp`：三模态拼接 768 维 → MLP（hidden 192）→ 主头，
  用于与 `sample_gate` 做容量近似匹配对照（HC3）。

## 2. 容量与差异说明

- `capacity_matched_mlp` 150,350 参数 vs `sample_gate` 150,161 参数：容量接近，
  但两者差异**不只有动态路由**——前者无门控、后者有门控与投影，且特征压缩方式不同；
- 容量相近不代表单一变量对照，HC3 判读必须以此局限为前提。

## 3. 推断型干预

- `MASK-IR`：6 条件（2 Task × 3 Seed），复用对应 `chem_label_gate` checkpoint；
- `MASK-UVVIS`：6 条件（2 Task × 3 Seed），复用同一 checkpoint；
- 干预只改变推理期输入（被遮蔽模态 Embedding 与 UV 派生语义条件置零），不重训；
- 三套阈值口径：固定 0.5、正常模型冻结 Val-F1、干预后重拟合（oracle-like 诊断，不用于正式决策）。

## 4. 机制与统计

- HC5：Gate 权重与标签/结构子群关联、正负例与 TP/TN/FP/FN 分层、跨 Seed 稳定性；
- 结构子群分析依赖 `qm9s_structure_library.csv`（见调查：可从 `ab1e85d` 恢复）；
- 全部对照复用统一统计模块（tied-score AP、共用 scaffold draw `e52fe758…`、B=2000、RNG 20261207）；
- 预登记对照、敏感性与逐标签统计资产按 SAP §5.5b Family 5 之后的新家族要求执行。

## 5. 硬门禁

1. 24/24 ID 与冻结矩阵一致；
2. 所有训练 run 参数量与矩阵一致；
3. 干预条件 checkpoint SHA 与对应训练 run 一致；
4. 遮蔽后 logits/Gate 不变性测试通过；
5. 历史资产哈希不变；
6. Test 不访问（受控加载器 + 自登记访问日志）。

## 6. 明确不做

- 不训练矩阵之外的模型；
- 不新增 λ、正则化、损失或融合结构；
- 不提前执行 C8，不生成最终 FREEZE。
