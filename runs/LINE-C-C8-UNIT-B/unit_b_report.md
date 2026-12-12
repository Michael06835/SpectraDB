# C8 工作单元 B 报告（统计与报告核心）

## 实际执行命令

```bash
python -m py_compile training/line_c/c8_statistics.py            # OK
python -m py_compile training/line_c/c8_stats_runner.py          # OK
python training/line_c/c8_stats_runner.py real \
    --out runs/LINE-C-C8-UNIT-B/real --bootstrap 20 \
    --reference runs/LINE-C-C8-UNIT-B/reference_test.json
python training/line_c/c8_stats_runner.py synthetic \
    --out runs/LINE-C-C8-UNIT-B/synthetic --bootstrap 2000
```

## 集成

- `training/line_c/c8_statistics.py`：参考实现原样落地（register / scaffold_weights /
  score_statistics / sensitivities / contrast / summarize）；未修改算法。
- `training/line_c/c8_stats_runner.py`：资产加载（A-R1 180 条件、逐条件 SHA 校验、
  冻结阈值文件 SHA 校验）、matrix 注册、draw matrix 校验（文件 SHA
  `e52fe758…`）、统计调用、落盘（contrast_summary / registry / condition 点指标 /
  逐标签 / 敏感性 / bootstrap_effects.npz / draw_manifest）。
- 工作单元 A 生产文件 `c8_runner.py` **SHA256 未变**：
  `1d947368ae30944ba2e2ce4dc5c17c3afba2e7cbfaeddcc7c4f78ba21383bc4b`。

## 实际结果

| 项 | 结果 |
|---|---|
| 真实 Validation | 180 条件 × **20 draws**（冻结矩阵前 20 行） |
| 对照 | **60 项**（42 核心 + 18 探索） |
| 合成 | 180 条件 × **2000 draws**（含 ties、全正/全负、F1 0/0、稀有标签） |
| 关键点估计 vs 参考 | 最大差 **0.0** |
| 关键 CI 下界 vs 参考 | 最大差 **0.0** |
| Shared14 mlp3−best | **0.022486054782191418** |
| UVSPEC15 mlp3−best | **0.024995719588401782** |
| Shared14 delta_mitigation | **0.0032477334015711032** |
| UVSPEC15 delta_mitigation | **−0.002657937992189422** |
| 支持度加权测试 AP=[0.2,0.8]、support=[1,9] | **0.74**（PASS） |
| n_valid | Shared14 主要对照 19/20，UVSPEC15 20/20（与参考一致） |

## 状态

`runs/LINE-C-C8-UNIT-B/summary.json` 判定 **PASS**。

## 未做

未运行真实 Test；未生成候选冻结；未执行正式 2000 次 Test Bootstrap；
未重跑任何模型前向；未修改工作单元 A；未更新四份主文档；未执行 Git 写操作。
