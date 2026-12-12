# 结构库最小恢复方案



```bash
git show ab1e85d:processed/qm9s/structures/qm9s_structure_library.csv \
  > processed/qm9s/structures/qm9s_structure_library.csv
```

核验门禁：

1. 恢复文件 SHA256 == `cfd5950dd290c6f31ad09d12056ba328cd98a76f8cd2ad2528a68a159c20627a`；
2. 行数 129,818（含表头），`row_index` 为 0…129,816 的完整双射；
3. 与权威 manifest 的 `row_index` / `canonical_smiles` / `murcko_scaffold` 逐行一致；
4. 由 `functional_group_types` 重建的 14 维标签与 `functional_group_labels.npy` 一致；
5. 仅使用 Train/Validation 行做结构子群分析；Test 不得参与子群定义或统计；
6. 恢复后再启动 C7 的结构子群分析；否则该分析标记 **NOT EXECUTED**。

## 影响范围

- C7 的容量匹配/投影对照训练与模态遮蔽干预**不依赖**该 CSV，可独立执行；
- C7 的**结构子群分析**依赖该 CSV：未恢复时按正式协议标记 NOT EXECUTED；
- C7-PRE 不重新生成、不覆盖、不移动该资产。
