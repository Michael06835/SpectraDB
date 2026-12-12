# Line C · C8-R1 修复报告（BUG-01..07）

> 日期：2026-12-09 ｜ **未访问 Test、未写 FROZEN、未重训、未执行 Git 写操作**
> 总判定：**INCOMPLETE**（3 项阻塞未关闭）

## 实际交付

`training/line_c/c8_eval.py`（新评价核心）+ `training/line_c/c8r1_verify.py`（验证套件），
实际执行：`python training/line_c/c8r1_verify.py`（1 次，产出 `verification.json`）。

## 逐项状态

| BUG | 状态 | 实际证据 |
|---|---|---|
| 01 Test 推断依赖旧 Dataset | **PASS** | `EvalAdapter` 仅接收已验证 row_index/labels/Embedding，不调用 `MultimodalEmbeddingDataset(split="test")`；旧 Dataset 拒 Test 保持不变 |
| 02 跨 split 回退 | **PASS** | 双 split（同长度 64）：row_index 不同、标签互补、语义不同、输出最大差 **0.233**；`load_prob` 缺资产返回 None，无 val 回退 |
| 03 Encoder 身份 (task,mod,seed) | **PARTIAL** | 适配器以 `(task, modality, seed)` 承载；真实 Test 18 Encoder 全量路径无授权，**未执行** |
| 04 阈值 F1（0.5 静默回退） | **FAIL** | 严格解析已实现（无回退、校验标签全集/范围），但 180 条中 **178 条**与 C7-R1 一致，worst **9.03e-5**；未达 1e-9 |
| 05 统计仅 Seed42 | **PASS** | 三 Seed 平均：`concat_mlp_3m−best_single` = **0.022486054782191345**（Shared14）/ **0.024995719588401927**（UVSPEC15），与参考完全一致 |
| 06 Test Bootstrap | **NOT EXECUTED** | `scaffold_bootstrap(split 内 draw, B, seed)` 已实现，未在真实 Test 运行；B=2000 循环未执行 |
| 07 守卫依赖解析 | **PARTIAL** | 递归依赖可解析真实 R3 结构（accepted=True），重复 ID/缺依赖/非法时间被拒；config 哈希、输出目录、一次性状态未覆盖 |

## 其余修复

- 三 Seed 家族注册表（Family1 8 项、Family2 3 项、Family3 3 项、Family4 含 `delta_mitigation`、Family5 4 项、HC3）已编码于 `c8_eval.REG`；
- 阈值解析器：标签名/索引双支持、范围检查、缺键抛错；
- 候选冻结 **R4** 已登记新代码哈希与验证证据，状态仍为
  `CANDIDATE_PENDING_INDEPENDENT_REVIEW`，并显式写出 3 项阻塞。

## 阻塞与后续

1. **BUG-04**：9.03e-5 差异需定位（疑似 C2-R1 修正阈值键序/标签名映射）；
2. **BUG-06**：Test 2000 次 bootstrap 需在授权后首个 Test 会话执行；
3. **BUG-03**：真实 Test 18 Encoder 全量提取需授权。

**C8 不具备启动条件；停止等待人工审核。**
