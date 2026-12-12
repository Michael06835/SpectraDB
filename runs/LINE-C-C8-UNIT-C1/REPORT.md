# C8 工作单元 C-1 报告（授权守卫与一次性执行保护）

> 2026-12-11 ｜ **未访问真实 Test、未加载模型、未写 FROZEN、未执行 Git 写操作**

## 实际执行

```bash
python -m py_compile training/line_c/c8_authorization.py \
                       training/line_c/c8_unit_c1_tests.py \
                       training/line_c/_c1_lock_worker.py
python training/line_c/c8_unit_c1_tests.py
```

## 交付

- `training/line_c/c8_authorization.py`：`load_json_strict`（重复键拒绝）、`sha256_file`（分块）、
  `load_protocol_identity`（C0 协议 + 矩阵 SHA 实际核验，提取 144/180/12 权威集合）、
  `validate_freeze`（schema/status/协议绑定/ID 精确集合/资产）、`validate_approval`
  （批准人、时区时间、非未来、scope、绑定 FREEZE SHA、输出目录、合成批准隔离）、
  `verify_assets`（路径逃逸/尺寸/SHA）、`prepare_output_root`（排他）、
  `claim_execution`（`O_CREAT|O_EXCL` 原子锁）、`transition`（严格状态机，原子替换）。
- `training/line_c/_c1_lock_worker.py`：并发测试子进程。
- `training/line_c/c8_unit_c1_tests.py`：合成资产测试程序。

## 结果

| 项 | 结果 |
|---|---|
| 授权负向 + 正向用例 | **20/20 PASS** |
| 状态机 | PASS（含 FAILED 不可自动重启、COMPLETED 终态） |
| 并发锁（2 进程） | `["ok","rejected"]`，**恰好 1 个成功** |
| 协议身份 | `120a27cc…` / `84a4e1a7…` 实际核验通过 |
| 锁定文件 | 三个 A/B 文件 SHA 未变 |

负向用例覆盖：批准缺失、空批准人、非法时间、错误 FREEZE 绑定、非 FROZEN、
144 虚构 ID、180 集合错误、12 排除集合错误、checkpoint/config/阈值 SHA、
依赖缺失、空依赖、矩阵 SHA 损坏、输出目录冲突、重复执行锁、合成批准进真实命名空间、
重复 JSON 键、路径逃逸、非法状态转换。

## 说明

- 批准 JSON 是项目操作门禁，不声称密码学签名或防篡改安全边界。
- 真实 Test 执行入口仍禁用；本轮全部资产为临时合成，测试根与科研资产隔离。
- 未实现 C-2/C-3/C-4（Test 适配器、最终入口、统计报告、依赖闭合与候选）。
- 四份主文档未更新。
