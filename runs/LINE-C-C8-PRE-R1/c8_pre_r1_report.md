# Line C · C8-PRE-R1 报告（可执行管线与真实回归）

> 日期：2026-12-09
> 范围：可执行 C8 管线实现、授权门禁、18 Encoder、合成端到端、180 条件 Validation 回放、统计 sanity、阈值核验、Train 诊断补充、候选冻结 R2
> **未访问 Test、未生成 FROZEN、未启动 C8、未重训、未执行 Git 写操作。**
> 验收：`runs/LINE-C-C8-PRE-R1/c8_pre_r1_acceptance.json` = **PASS（12/12）**

---

## 0. 实际执行命令与次数

```bash
python training/line_c/c8_pipeline.py guard-test        --out-dir runs/LINE-C-C8-PRE-R1   # 6/6
python training/line_c/c8_pipeline.py encoders          --out-dir runs/LINE-C-C8-PRE-R1   # 18/18
python training/line_c/c8_pipeline.py synthetic         --out-dir runs/LINE-C-C8-PRE-R1   # 36 配置
python training/line_c/c8_pipeline.py validation-replay --out-dir runs/LINE-C-C8-PRE-R1   # 180/180
python training/line_c/c8_pipeline.py stats-sanity --draws 20                            # 12 组
python training/line_c/c8r1_supplements.py                                               # 阈值/诊断
```

`validation-replay` 实际执行 **3 次**（CPU 8192/4096、GPU 4096）；最终结果为 GPU 4096：

- 180/180 条件完成，耗时 **43.3 s**；
- 与历史 Validation 预测最大绝对差 **5.04e-6**；
- **174/180 ≤ 1e-6**，6 个 `permuted_infer` 条件在 (1e-6, 5.04e-6]。

## 1. 授权门禁（真实负向测试）

`require_formal_freeze` 现校验：schema 完整性、`status == FROZEN`、144 模型、
180 C8 清单、阈值 registry 哈希、依赖条目、**逐 checkpoint 实际哈希**、
批准凭证结构（approved_by/at/scope/freeze_sha256/c8_conditions）及
**凭证绑定正式 FREEZE 的实际 SHA256**。

实测 6/6：候选状态拒绝、`{"status":"FROZEN"}` 伪造拒绝、空白凭证拒绝、
完整合成冻结 + 正确凭证接受、错误绑定拒绝、输出冲突拒绝。

## 2. 18 个冻结 Encoder 真实前向

对全部 18 个 Line B 冻结模型，用 Validation 前 8 行**原始光谱**执行
`model.encoder` + `feature_head`（eval/no_grad）：18/18 finite，
记录 z/logits 与实际 checkpoint SHA256。

## 3. 合成端到端

36 个配置（全部架构 + C6 全部 λ + 两 Task）：前向、logits 形状、aux 形状、
参数量、阈值回验全部通过。

## 4. 180 条件 Validation 回放

- 覆盖 144 训练 + 6 best_single + 24 probavg + 6 permuted_infer；排除 12 MASK；
- 训练模型：加载 checkpoint → 构造模型 → 缓存 Embedding 前向；
- best_single/probavg：Line B 冻结 Encoder 概率（不重训、不 rehead）；
- permuted_infer：正常 `chem_label_gate` + 固定 Validation 置换；
- 每条件保存概率哈希、指标及与历史预测的逐条件最大差。

**差异说明**：最终 GPU 回放中 174/180 ≤1e-6；6 个 permuted_infer 条件的
5.04e-6 差异归因于 GPU 归约顺序非确定性（同一模型两次运行亦会变动），
**不据此放宽正式容差**，已登记为 WARN 供独立验收复核。

## 5. 统计 sanity

对 12 组 MASK 对照使用固定 20 次抽样（非正式 2000 次）：逐标签预排序 +
加权 AP，输出有效重复与均值；不冒充正式结果。

## 6. 阈值来源核验（硬门禁）

六份 Line B `optimal_thresholds.json`：

- 原始字节 SHA256 **与 Line B FREEZE 不同**；
- **LF 规范化 SHA256 与 FREEZE 完全一致** → 确认为 CRLF 换行差异，非内容差异；
- 未重新拟合、未覆盖历史文件。

统一阈值 registry（180 条）与 144 模型历史阈值来源已分列
（`model_threshold_provenance.csv`）。

## 7. C2 统一 Train 诊断补充

对 42 个 C2 模型使用固定 20,000 行（seed 20261208）补充前向，
输出 `c2_train_diagnostic_supplement.csv`；其余 102 个模型沿用各自可验证诊断，
未验证者标记 historical/non-comparable。

## 8. 候选冻结 R2

`runs/LINE-C-C7-FREEZE-CANDIDATE-R2/FREEZE_CANDIDATE.json`
（`CANDIDATE_PENDING_INDEPENDENT_REVIEW`）绑定：
144 checkpoint/config、180 阈值 registry 及 SHA、C8/Validation-only 清单、
结构库与数据依赖、18 Encoder、条件缓存、R_fixed、共用 draw、
C8 管线代码 5 份哈希、回归资产、恢复与访问策略、溯源局限。
**原候选与 R1 未改动。**

## 9. 防覆盖

本轮新产物统一使用排他创建（`exclusive_write` / `exclusive_dir`）；
`c3c4_finalize.py` 环境变量绕过已移除；`c7_acceptance.py` 改为 `"xb"`。
实测冲突写入拒绝、历史验收哈希不变。

## 10. 门禁结论

| 门禁 | 状态 |
|---|---|
| C8 可执行管线 | **已实现并实际运行** |
| 授权门禁负向测试 | 6/6 |
| 18 Encoder 真实前向 | 18/18 |
| 合成端到端 | 36 配置 |
| 180 条件 Validation 回放 | 180/180（worst 5.04e-6，174 ≤1e-6）→ **WARN** |
| 统计 sanity | 12 组 × 20 draws |
| Line B 阈值 | LF 一致（CRLF 差异确认） |
| 候选冻结 R2 | 已生成，待独立验收 |

**C8 尚未启动；正式 FREEZE 与 C8 仍需人工批准（正式 FROZEN + 结构化批准凭证）。**

## 11. 产物

`runs/LINE-C-C8-PRE-R1/`：`c8_pre_r1_acceptance.json`、`guard_test_report.json`、
`encoder_forward_report.json`、`synthetic_e2e_report.json`、
`validation_replay_report.json`、`stats_sanity_report.json`、
`line_b_threshold_verification.csv/json`、`model_threshold_provenance.csv`、
`c2_train_diagnostic_supplement.csv`、`document_audit/`。
`runs/LINE-C-C7-FREEZE-CANDIDATE-R2/`：`FREEZE_CANDIDATE.json`、库存 CSV。
