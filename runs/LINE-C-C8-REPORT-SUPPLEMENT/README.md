# C8 终稿报告补充（独立核验）

本目录不替代 TEST-ANALYSIS-R1 的已验收核心效应数组，也不修改预测资产。仅补齐导出表及已预定的原始 Encoder 对照。

- T7：按 experiment_id 一对一连接 R1 Test、B-R2 T1 Validation、B-R2 T7 Train diagnostic。180 个 Test/Validation、144 个 Train；36 个仅评价条件不填造 Train 值。Train 为历史固定20000行诊断，不是全量或OOF。
- T1：包含六个指标的逐 seed、均值及样本 SD。
- T6：逐标签条件表补 AP-prevalence、nitro 极不稳定标记；沿用 R1 原始 CI。
- S1：条件点估计来自 R1；从已经保存的逐标签 AP 配对数组计算90组敏感性效应（60支持度加权、30固定排除 nitro），同一 draw 与固定支持度权重。索引0为原始点，1..2000为抽样。敏感性不能替代主结果。
- T8、VALIDATION_ONLY_T9、VALIDATION_ONLY_T10：历史 B-R2 实际文件原字节复制。T10 仅 Val。
- T9：实际 Gate 数组按形状导出；attention 两轴的平均权重不是标签权重或因果贡献；子群仅描述，明确有效标签数，UVSPEC15 芳香子群仅11/15可定义标签。
- C6AUX：实际36个辅助头指标复算误差≤1.12e-16，原 R1 表保留。
- 原始 UVSPEC15 IR/Raman：不是重新训练的 single_head。六个已保存原始 Encoder 概率计算 Macro-AP/AUROC/F1@0.5；使用已保存的2000 draws 计算 Raman-IR 三 seed 配对 Macro-AP 对照，CI 跨0。此对照是描述性补充，不进入冻结60项主对照。

`build_supplement.py` 与 `build_encoder_contrast.py` 为核心补充计算的 repo 路径适配版本，已语法检查；实际数据结果由同一计算逻辑在独立审阅环境生成，未在用户 Windows 环境复跑。无需运行脚本即可使用已生成 CSV/NPZ。T1 与 T9 子群核对表为另行计算导出。

原 R1 run.log 在全部180条件统计落盘后出现 Gate 维度 IndexError；后续报告补写过程的完整源码未提供。保留真实日志，不把它描述为一次无错退出。不得重新推断、改阈值或重跑全量统计。
