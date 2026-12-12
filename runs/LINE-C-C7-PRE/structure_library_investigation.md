# C7 结构库依赖调查

> 日期：2026-12-09
> 目标资产：`processed/qm9s/structures/qm9s_structure_library.csv`

## 结论

**工作区缺失，但可从 Git 历史完整恢复（未执行恢复）。**

| 项 | 值 |
|---|---|
| 工作区路径 | `processed/qm9s/structures/qm9s_structure_library.csv`（不存在） |
| Git 来源 | commit `ab1e85d`（`chore(line-b): archive finalized B0-B5 research assets`） |
| 对象大小 | **28788269** 字节 |
| SHA256 | `cfd5950dd290c6f31ad09d12056ba328cd98a76f8cd2ad2528a68a159c20627a` |
| 行数 | **129818**（表头 + 129,817 数据行） |
| 列数 | 26 |
| 字段 | row_index, qm9_number, canonical_smiles, molecular_formula, exact_mol_wt, heavy_atom_count, bond_count, carbon_count, nitrogen_count, oxygen_count, fluorine_count, formal_charge, ring_count, aromatic_ring_count, rotatable_bond_count, h_bond_donor_count, h_bond_acceptor_count, tpsa, fraction_csp3, functional_group_types, functional_group_instance_count, numbering_scheme, valid_ir, valid_raman, valid_uvvis, valid_multimodal_complete |

## 一致性

- 行数与本项目 QM9S 样本数 129,817 完全一致；
- 列包含 `row_index`、`canonical_smiles`、`murcko_scaffold` 之外的结构描述字段，以及
  `valid_ir` / `valid_raman` / `valid_uvvis` / `valid_multimodal_complete` 模态有效性列；
- 生成脚本为 `scripts/qm9s_structure_tools.py`，构建报告
  `processed/qm9s/structures/build_structure_library_report.json` 记录 `requested_rows=129817`、
  `valid_rows=129817`、`invalid_rows=0`，与本对象一致；
- 与之配套的 `qm9s_atom_annotations.jsonl.gz`、`qm9s_bond_annotations.jsonl.gz`、
  `qm9s_functional_groups.jsonl.gz`、`functional_group_definitions.json` 均在位；
- `qm9s_functional_groups.jsonl.gz` 覆盖 129,817 行、`row_index` 唯一且为 0…129816。

## 恢复方案（未执行，待人工批准）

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
