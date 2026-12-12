# C8 C-1-R1 接入 — 状态：BLOCKED（提供的文件缺失）

> 2026-12-11 ｜ 未访问真实 Test、未加载模型、未写 FROZEN、未执行 Git 写操作

## 实际执行

```bash
python -m py_compile training/line_c/c8_authorization.py training/line_c/c8_unit_c1_tests.py   # OK
python training/line_c/c8_unit_c1_tests.py --repo . --out runs/LINE-C-C8-UNIT-C1-R1/local_acceptance
```

## 实际结果

- 上述运行使用的是**旧版**授权模块（`d553c2c9…e18412`），测试结果 20/20 PASS；
- **新版文件未接入**：`C:\Users\杨兆宇\Downloads\c8_authorization.py` 与
  `c8_unit_c1_tests.py` **不存在**（Downloads 目录中无这两个文件）；
- 因此 48/48 项测试未被实际执行，本轮不能判定为通过。

## 核验

| 项 | 值 | 结果 |
|---|---|---|
| 当前 `c8_authorization.py` | `d553c2c9…e18412` | **旧版**（非期望 `75cdfba2…4f90`） |
| 期望新版 | `75cdfba2…4f90` | 未接入 |
| 提供文件存在 | Downloads 无 | **缺失** |
| 三个 A/B 锁定核心 | — | 未变（3/3） |

## 已做

- 旧版授权模块与旧测试程序已复制为历史证据：
  `runs/LINE-C-C8-UNIT-C1/historical_c8_authorization_v1.py`、
  `historical_c8_unit_c1_tests_v1.py`；
- 原 `runs/LINE-C-C8-UNIT-C1/` 20/20 结果保留未动。

## 阻塞原因

上层所述两个新版 Python 文件未出现在可访问路径，无法接入、无法执行 48 项测试，
也无法核对期望 SHA `75cdfba2…4f90`。

## 需要的操作

请重新上传/提供：
- `c8_authorization.py`（期望 SHA `75cdfba2…4f90`）；
- `c8_unit_c1_tests.py`。

文件到位后按原命令重跑即可，不需要改动科研资产或锁定核心。
