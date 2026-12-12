# C8 工作单元 C-2 — 状态：PARTIAL / FAIL（Encoder 回放未逐位一致）

> 2026-12-11 ｜ 未访问真实 Test、未重训、未改历史缓存、未执行 Git 写操作

## 已实现

- `training/line_c/c8_unit_c_adapter.py`：上层参考实现原样接入（`extract_encoder`
  batch512 / max-abs 归一化、`semantic_raw`、`matched_raw`、`train_moments`、
  `apply_condition`、`permutation`）。
- `training/line_c/c8_test_adapter.py`：18 Encoder Validation 源谱回放 +
  化学条件统计量恢复 + 产物落盘。
- 编译通过；64 行 smoke 实际运行成功。

## 实际数值（64 行 smoke，Validation 前 64 行）

| 项 | 结果 |
|---|---|
| 化学条件 semantic（Train/Val） | **0.0**（逐元素一致） |
| 化学条件 matched（Train/Val） | **0.0**（逐元素一致） |
| Permutation | **True**（rng 20261207 一致） |
| Encoder raw_embedding vs C1 缓存（TF32 关闭） | 最大差 **1.71e-3**，非逐位一致 |
| Encoder frozen_head_probs vs Line B | 最大差 **2.49e-4**，非逐位一致 |
| 同上（TF32 开启） | raw **1.10e-2**、probs **2.06e-3**（更差） |

## 结论

- **化学条件恢复：PASS**（6 套 FP64 统计量可由 Train raw 精确重建，缓存复现 0.0，置换一致）。
- **Encoder 回放：FAIL**（未达到与历史 C1 缓存/Line B 概率逐位一致；小批量 smoke 已出现 1e-3 量级差异）。
- 全量 12,981 行 18 模型回放**未执行**（smoke 已暴露数值不一致，先定位再跑全量）。

## 未完成/阻塞

1. 定位 C1 历史提取的数值政策差异（batch、TF32/cuDNN、归一化 dtype、模型 strict load 来源）；
2. 全量 18 × 12,981 回放与 6 套统计量的全量验证；
3. `encoder_validation_replay.csv`、`chemical_condition_replay.csv`、`asset_manifest.json`、
   `acceptance.json` 的全量版本（当前 smoke 产物仅覆盖 64 行、未写为正式产物）。

## 说明

`asset_manifest.json`/`acceptance.json` 未生成，避免把 64 行 smoke 结果冒充全量验收。
C-2 未通过，不进入 C-3。
