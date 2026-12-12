# C6-AUX 证据摘要（非 HC 编号）

- 目的：检验辅助化学监督（反向任务双头）是否改善主任务。
- 设计：`aux_dualhead_concat` λ=0/0.1/0.3/1.0、`aux_dualhead_chem_label` λ=0/0.3，各 2 Task × 3 Seed。
- 公平性：12 个 (Task, Seed, trunk) 组内不同 λ 初始化完全相同；λ=0 与对应单头模型预测逐元素一致。
- 结果：Family5 八组中仅 UVSPEC15 concat λ0.1−λ0 的 95% CI 位于 0 以上（约 +0.0010）；
  其余七组 CI 跨 0。辅助任务在 λ>0 时达 0.96–0.98，说明双头确实在学习辅助任务。
- Gate：chem 双头坍缩比例下降（Shared14 45.71%→36.93%，UVSPEC15 66.01%→58.06%），
  但辅助损失只通过共享投影间接影响 Gate，不能据此声称化学证据分工改善。
- 结论：C6 辅助监督**尚未获得稳定主任务增益**；结论为 Validation-only、exploratory。
