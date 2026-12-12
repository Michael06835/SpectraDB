# C8 C-1-R1 接入报告

- 新版 c8_authorization.py SHA 75cdfba2...4f90 已接入并编译通过；
- 实际执行：python training/line_c/c8_unit_c1_tests.py --repo . --out runs/LINE-C-C8-UNIT-C1-R1/local_acceptance；
- 结果：47/48 PASS，1 SKIPPED（SKIPPED = symlink escape，Windows WinError 1314 权限限制，如实登记）；
- 协议 120a27cc... 与矩阵 84a4e1a7... SHA 实际核验通过；
- 三个 A/B 锁定核心 SHA 未变；
- 旧版模块与原 C1 结果保留为历史证据（runs/LINE-C-C8-UNIT-C1/historical_*）。
