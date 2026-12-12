# C8 一次性 Test 评价执行方案（仅准备）

## 前置门禁
1. 正式模型 FREEZE 状态 `FROZEN`（候选状态不解锁 Test）；
2. 人工批准凭证文件存在；
3. 协议与 Line B FREEZE 哈希复核；
4. 输出目录不存在（排他创建）；
5. 180 条件清单与阈值登记 SHA256 一致。

## 顺序
- **C8.0 预检**：上述五项 + 依赖哈希 + 评价源码哈希。
- **C8.1 冻结 Encoder 推断**：18 个 Encoder eval/无梯度；Train-only 统计量冻结；
  semantic 由原始 UV Embedding + 冻结 head 生成；matched 用 R_fixed；
  Test 置换按 split 内固定 RNG 生成并登记索引哈希；best_single/probavg 使用冻结 Encoder 概率。
- **C8.2 一次性导出**：180 条件（144 训练 + 6 best_single + 24 probavg + 6 permuted_infer）；
  排除 12 个 MASK；每条件保存预测/标签/row_index/阈值/来源哈希；记录访问日志。
- **C8.3 统计**：冻结 SAP Family1–5、Test scaffold bootstrap（独立 draw，不与 Validation 混用）、
  双阈值、逐标签、T7 三点表、HC1–HC6 exploratory 结论。

## 禁止
- 看到结果后重新推理/替换文件/调整模型或阈值；
- 以 Test 结果反向选择模型；
- 声称独立盲测或确认性证据。

## 当前状态
未执行；`c8_pre_acceptance.json` 仅验证守卫与清单，不读取 Test。
