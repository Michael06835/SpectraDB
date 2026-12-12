# C8 C-3 端到端（合成）

- 合成 split A=24 行 / B=24 行，180 条件，B=20/20；
- 均经授权登记、执行锁、输出排他、STARTED→PREDICTIONS_COMPLETE→STATS_COMPLETE→COMPLETED；
- A/B 概率、row_index、draw 矩阵、permutation 全部不同（无跨 split 复用）；
- 统计输出分类 SYNTHETIC，不作为科研证据；
- 未访问真实 Test、未重训、未修改锁定核心。
