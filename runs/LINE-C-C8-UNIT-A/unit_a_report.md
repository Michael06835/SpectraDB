# C8 工作单元 A 结果（2026-12-10）

## 实际执行

```
python -m py_compile training/line_c/c8_runner.py         # OK (494 行)
python training/line_c/c8_runner.py --help                 # CLI 正常
python training/line_c/c8_runner.py run-synthetic --out-dir runs/LINE-C-C8-UNIT-A/synthetic
python training/line_c/c8_runner.py run-validation --out-dir runs/LINE-C-C8-UNIT-A/validation
python training/line_c/c8_runner.py run-test ...           # 明确禁用（等待 B/C 与人工批准）
```

## 集成内容

- 参考实现原样集成：`EncoderAsset` / `SemanticAsset` / `SplitAdapter` /
  `forward_model` / `infer_condition` / `run_core`；
- 模态键统一 `ir/raman/uvvis`（`parse_modalities`），修复原 `KeyError: 'ir'`；
- `build_validation_adapter`：18 个 Encoder 全量构建，`open_modality_asset(verify_file_hashes=True)`
  核验 row_index/mean/std，raw 与 standardized 分开保存；Line B 冻结概率 + row_index 校验；
  semantic/matched 复用 `condition_loader`，permutation 与 `rng(20261207)` 逐元素一致；
- `load_model`：R4 只读登记 → checkpoint/config SHA 核验 → `build_from_row` →
  strict load → 参数量核验 → eval；
- `consume`：每条件保存 probabilities/row_index/labels/label_names/source_manifest
  /aux/gate + metrics（双阈值、逐标签、support、阈值来源与 SHA）；
- `parse_thresholds`：拒绝重复 JSON 键、重复/缺失/未知标签、越界阈值，无 0.5 回退。

## 回归结果

| 项 | 结果 |
|---|---|
| 合成双 split A/B | 180/180、180/180，各自独立 |
| 负向测试 | 4/4 拒绝（缺资产、错行身份、错 Seed、跨 split） |
| Validation 180 条件 | 180/180 实际推断与落盘 |
| 概率复现（有历史路径可解析的 30 条） | 最大差 **0.0** |
| Macro-AP vs C7-R1 | 最大差 ~1e-9（180 条全部一致量级） |
| 两个边界样本 | 概率 **0.8016852736473083** / **0.7474280595779419**，均低于冻结阈值 → 判 0，与 CPU 历史一致 |
| 双阈值 Macro-F1 | **FAIL**：144 条与 C7-R1 不一致，最大差 **4.93e-3** |
| 历史路径解析 | 150 条未解析（对照脚本未覆盖 C3-C4-ANALYSIS 等目录），非管线失败 |

## 未关闭问题

1. **F1 差异**：概率与 AP 一致，但 Val-F1 系统性差 ~5e-3，指向阈值键序映射
   （`C.LABELS[task]["names"]` 与阈值文件标签顺序不一致）或标签→索引映射错误；
   需在下一单元定位并复算，不放宽容差。
2. 对照脚本需补齐 C3-C4-ANALYSIS / C5-ANALYSIS 历史目录，完成 180/180 概率对照。

## 未做

未运行 Bootstrap；未改统计家族；未改正式守卫；未生成候选；未访问 Test；
未重训；未改冻结协议；未执行 Git 写操作。
