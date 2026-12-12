# C8 C-2 报告（数据适配器）

- 18 个冻结 Encoder 全量 Validation 回放（12,981 行，batch 512，最后一 batch 181 行）；
- 数值政策：torch 2.11.0+cu128 / CUDA 12.8 / cuDNN 91900 / tf32_matmul=False / tf32_cudnn=True / AMP off；
- raw embedding 与 C1 缓存最大差 **0.0**（逐位一致）；
- frozen_head 概率与 Line B 最大差 **0.0**；
- Semantic/Matched 历史条件复现最大差 **0.0** / **0.0**（FP64 统计量恢复后复现）；
- Permutation 与 rng 20261207 一致；
- 三个 A/B 锁定核心与 C-1 授权模块 SHA 未变；
- 未访问真实 Test、未重训、未修改历史缓存与冻结协议、未执行 Git 写操作。
