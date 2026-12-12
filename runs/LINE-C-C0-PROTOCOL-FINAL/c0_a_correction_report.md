# C0-A 审计补正报告（draft.2 版）

> 归属：`line_c_protocol_v1.0_DRAFT.md`（line-c-v1.0）。状态：**FROZEN**（见 `FREEZE.json`）。
> 原始产物 `runs/LINE-C-C0-AUDIT/`（R0）与 `runs/LINE-C-C0-AUDIT-R1/`（R1）均**保持不变**。
> 本文件只记录 draft.2 阶段对审计语义的进一步更正，不重跑 C0-A。

---

## 1. R1 结论回顾

| 项 | 值 |
|---|---|
| 检查数 | 41 |
| PASS / WARN / FAIL / NOT VERIFIED | **35 / 3 / 0 / 3** |
| 合成自检 | **10/10** |
| 独立复核（上层） | 8/8 协议产物哈希一致、FREEZE 一致、12/12 归档文件一致、6/6 派生配置一致、自检 10/10、矩阵 150/114/36 一致 |

WARN：原始 prepared manifest 缺失（替代条件放行）、结构库主表缺失（C7 前恢复）、6 份历史 config 缺失（已派生）。
NOT VERIFIED：`MODEL-05/06/07`（strict 加载 / Embedding 前向 / Head Replay）→ 留待 C1。

---

## 2. 本轮更正：TEST-03 的语义

### 2.1 问题

R1 的 `TEST-03` 状态为 **硬编码 PASS**，其规则表述为
"必须准确登记 R0 与 R1 的实际访问范围，禁止使用'未读取任何 Test 信息'的表述"。
该检查只验证了**登记文本的存在**，并未验证任何可观测事实，且容易被误读为
"访问范围已被系统级监控并验证"。

### 2.2 更正后的语义

1. **自登记访问日志只能验证"被登记的访问范围"**，不能声称是系统级访问监控；
2. 该日志的证明力限于：`本项目在此次运行中打开过的文件清单 + 是否索引过 split 的 test 键`；
   它**不能**证明进程从未以其他方式读取 Test 数据；
3. 因此所有涉及 Test 边界的表述必须写成：
   - "本次运行**登记**的访问范围不包含 Test 推理/性能/阈值/选模"（可验证）；
   - **不得**写成"未读取任何 Test 相关信息"或"已证明未访问 Test"（不可验证）；
4. 该更正**不改变** R1 的判定结果（R1 确实未执行任何 B 类操作），只修正表述强度。

### 2.3 证据与产物

- `test_boundary_statement_v2.json`：机器可读的 A/B 分类、R0/R1 实际登记范围、证明力声明；
- 预检项 `PF-14c` 验证该文件的 `proof_scope` 字段明确为 `self_registered_scope_only`。

---

## 3. 其他需要在 draft.2 中保持的更正

| 项 | 更正 |
|---|---|
| Test 边界 | A 类（完整性/哈希/格式/身份）与 B 类（推理/性能/阈值/选模）严格分开；R0 读过覆盖 test 行的 A 类全库统计 |
| 参数量 | 参数 1,016,110 / 1,016,367；BN buffer 2,124；state_dict 全元素 1,018,234 / 1,018,491；Line C 可训练 Encoder 参数 = 0 |
| 兼容性分级 | stage1 存在 / stage2 哈希 / stage3 静态结构 → PASS；stage4–6 留待 C1 |
| EOL 口径 | side-car = LF、protocol = CRLF，分类处理 |
| 派生配置 | `DERIVED / NOT_HISTORICAL`，历史哈希 `MISSING_UNRECOVERABLE` |
| 归档验证 | 逐文件 `sha256 / archive_sha256 / git_blob` 留痕 |

---

## 4. 对 draft.2 的影响

1. C1 门禁维持 stage4–6（replay ≤1e-6），不放宽；
2. 协议 §13 已按 §2.2 改写 Test 表述；
3. 预检新增 `PF-14c`，校验 `test_boundary_statement_v2.json` 的证明力声明；
4. 不重跑 C0-A；R0/R1 产物哈希已进入 `FREEZE_CANDIDATE.json` 的依赖链。

---

## 5. 结论

C0-A 在数据与模型层面成立（无 FAIL）；R1 的 WARN/NV 均已登记并给出处置。
TEST-03 的表述强度已更正为"自登记范围"，不再暗示系统级监控。
