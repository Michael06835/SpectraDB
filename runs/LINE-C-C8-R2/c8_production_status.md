# Line C · C8 生产集成状态（2026-12-10）

## 结论：**FAIL / NOT EXECUTED**

正式生产入口尚未完成与评价核心的集成，因此本轮不满足“生产调用链实际回归”的完成标准。
按用户规则，生产入口未接入修复模块即判定 FAIL，故不生成候选、不写 FREEZE。

## 实际完成

1. `training/line_c/c8_eval.py`（上轮）：严格阈值解析（无 0.5 回退）、三 Seed 家族点估计
   （`concat_mlp_3m−best_single` = 0.022486054782191345 / 0.024995719588401927，与参考一致）、
   递归依赖守卫（真实 R3 结构可解析，重复 ID/缺依赖/非法时间被拒）。
2. `training/line_c/c8_runner.py` 已重写为载体：`SplitAdapter`（row_index/labels/标准化
   Embedding/semantic/matched/scaffold 显式校验）、`forward_model(model, feats, sem, device)`、
   阈值解析、`run_core`、Family1/2/3/5 注册与 `make_draws` scaffold bootstrap。
3. 六个 permuted_infer 的 CPU/batch4096 政策已写入生产路径（`forward_model(..., "cpu")`）。
4. 本轮已定位并接受上层诊断：阈值差异来自 GPU 概率与阈值边界相交（2 个样本 FN→TP），
   不涉及 C2-R1 键序；生产入口固定 CPU 后应与历史一致。

## 未完成（阻塞）

- `run_core` 尚未接通 best_single / probavg / permuted_infer 的当前 split 概率接口
  （`adapter.single_probs` / `probavg` / `permuted` 未实现），CLI `main()` 未接回；
- 因此 **合成双 split B=2000 生产回归未执行**；
- **180 条件 Validation 生产回归未执行**（上轮 178/180 为独立脚本结果，非生产链）；
- **Family4 `label_gate_2m` 差中之差未在生产链验证**；
- 授权负向测试仅覆盖上轮 3 类，本轮的虚构 checkpoint/config/依赖映射/输出冲突未测；
- 统计族 20-draw 未在生产链运行。

## 明确未做

未访问真实 Test；未重训；未修改冻结协议；未改动历史资产；未执行 Git 写操作；
未创建冻结候选（R4 保持不变）。

## 下一步（供人工决定）

1. 补齐 adapter 三接口与 CLI，再接 `run_core`；
2. 跑合成双 split（B=2000）与 Validation（B=20）两套生产回归；
3. 复算 180 条件双阈值指标并对齐历史（1e-16 级）；
4. 补齐授权负向测试后，再评估冻结候选。
