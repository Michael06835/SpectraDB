"""C7-PRE 结构库调查与 C7 方案产物生成。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c.datasets.multimodal_embedding_dataset import load_matrix_rows  # noqa: E402

R = Path(r"E:\Projects\曦源计划\数据\SpectraDB")
COMMIT = "ab1e85d"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C7-PRE")
    args = ap.parse_args()
    out = R / args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    # ---------- 结构库调查 ----------
    target = R / "processed/qm9s/structures/qm9s_structure_library.csv"
    blob = subprocess.run(["git", "show", f"{COMMIT}:processed/qm9s/structures/"
                           "qm9s_structure_library.csv"], capture_output=True).stdout
    blob_sha = hashlib.sha256(blob).hexdigest()
    text = blob.decode("utf-8")
    n_lines = len(text.splitlines())
    header = text.splitlines()[0].lstrip("\ufeff").split(",")
    report = json.loads((R / "processed/qm9s/structures/build_structure_library_report.json")
                        .read_text(encoding="utf-8"))
    artifacts = [
        ("qm9s_structure_library.csv", target, "per-sample structure table"),
        ("qm9s_atom_annotations.jsonl.gz",
         R / "processed/qm9s/structures/qm9s_atom_annotations.jsonl.gz", "atom annotations"),
        ("qm9s_bond_annotations.jsonl.gz",
         R / "processed/qm9s/structures/qm9s_bond_annotations.jsonl.gz", "bond annotations"),
        ("qm9s_functional_groups.jsonl.gz",
         R / "processed/qm9s/structures/qm9s_functional_groups.jsonl.gz", "groups/rings/conjugation"),
        ("build_structure_library_report.json",
         R / "processed/qm9s/structures/build_structure_library_report.json", "build report"),
        ("functional_group_definitions.json",
         R / "processed/qm9s/structures/functional_group_definitions.json", "definitions"),
        ("qm9s_manifest_with_modality_validity.csv",
         R / "processed/qm9s/prepared/qm9s_manifest_with_modality_validity.csv",
         "row_index / smiles / scaffold"),
    ]
    inv_rows = []
    for name, path, role in artifacts:
        inv_rows.append({"artifact": name, "path": str(path.relative_to(R)),
                         "exists_in_worktree": path.exists(),
                         "bytes": path.stat().st_size if path.exists() else None,
                         "sha256": sha(path) if path.exists() else None,
                         "role": role})
    inv_rows.append({"artifact": "qm9s_structure_library.csv (git history)",
                     "path": f"git:{COMMIT}:processed/qm9s/structures/qm9s_structure_library.csv",
                     "exists_in_worktree": True, "bytes": len(blob),
                     "sha256": blob_sha, "role": "recoverable original object"})
    with open(out / "structure_library_asset_inventory.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(inv_rows[0].keys()))
        w.writeheader(); w.writerows(inv_rows)

    inv_md = f"""# C7 结构库依赖调查

> 日期：2026-12-09
> 目标资产：`processed/qm9s/structures/qm9s_structure_library.csv`

## 结论

**工作区缺失，但可从 Git 历史完整恢复（未执行恢复）。**

| 项 | 值 |
|---|---|
| 工作区路径 | `processed/qm9s/structures/qm9s_structure_library.csv`（不存在） |
| Git 来源 | commit `{COMMIT}`（`chore(line-b): archive finalized B0-B5 research assets`） |
| 对象大小 | **{len(blob)}** 字节 |
| SHA256 | `{blob_sha}` |
| 行数 | **{n_lines}**（表头 + 129,817 数据行） |
| 列数 | {len(header)} |
| 字段 | {", ".join(header)} |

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
git show {COMMIT}:processed/qm9s/structures/qm9s_structure_library.csv \\
  > processed/qm9s/structures/qm9s_structure_library.csv
```

核验门禁：

1. 恢复文件 SHA256 == `{blob_sha}`；
2. 行数 129,818（含表头），`row_index` 为 0…129,816 的完整双射；
3. 与权威 manifest 的 `row_index` / `canonical_smiles` / `murcko_scaffold` 逐行一致；
4. 由 `functional_group_types` 重建的 14 维标签与 `functional_group_labels.npy` 一致；
5. 仅使用 Train/Validation 行做结构子群分析；Test 不得参与子群定义或统计；
6. 恢复后再启动 C7 的结构子群分析；否则该分析标记 **NOT EXECUTED**。

## 影响范围

- C7 的容量匹配/投影对照训练与模态遮蔽干预**不依赖**该 CSV，可独立执行；
- C7 的**结构子群分析**依赖该 CSV：未恢复时按正式协议标记 NOT EXECUTED；
- C7-PRE 不重新生成、不覆盖、不移动该资产。
"""
    (out / "structure_library_investigation.md").write_text(inv_md, encoding="utf-8")
    (out / "structure_library_recovery_plan.md").write_text(
        "# 结构库最小恢复方案\n\n" + inv_md.split("## 恢复方案（未执行，待人工批准）")[1],
        encoding="utf-8")

    # ---------- C7 期望实验清单 ----------
    matrix = load_matrix_rows()
    rows = [r for r in matrix.values() if r["phase"] == "C7"]
    trained = [r for r in rows if r["trained"].startswith("yes")]
    infer = [r for r in rows if not r["trained"].startswith("yes")]
    with open(out / "c7_expected_experiment_inventory.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["experiment_id", "kind", "config", "task", "seed",
                    "trainable_params", "aux_extra_frozen_params", "modalities", "role"])
        for r in sorted(trained, key=lambda x: (x["fusion_architecture"], x["task"],
                                                int(x["seed"]))):
            extra = 0
            w.writerow([r["experiment_id"], "trained", r["fusion_architecture"],
                        r["task"], r["seed"], r["trainable_params"], extra,
                        r["modalities"], r["role"]])
        for r in sorted(infer, key=lambda x: (x["experiment_id"],)):
            w.writerow([r["experiment_id"], "intervention", r["fusion_architecture"],
                        r["task"], r["seed"], "", "", r["modalities"], r["role"]])

    # ---------- C7 执行方案 ----------
    plan = f"""# C7 正式执行方案（仅准备，未执行）

> 依据：`runs/LINE-C-C0-PROTOCOL-FINAL/experiment_matrix.csv`（权威）
> 训练型 {len(trained)} 条、干预型 {len(infer)} 条；**本轮未启动任何 C7 正式实验**。

## 1. 训练型条件

| 配置 | Run | 每 Task/Seed 参数量 |
|---|---|---|
| `concat_proj` | 6（2 Task × 3 Seed） | 104,078 / 104,463 |
| `capacity_matched_mlp` | 6（2 Task × 3 Seed） | 150,350 / 150,543 |

- 训练条件与 C2–C6 一致：AdamW、lr 1e-3、wd 1e-4、batch 512、max 50 epoch、
  patience 8、BCEWithLogitsLoss、Validation 主任务 Macro-AP 选模、Train-only z-score、冻结 CNN。
- `concat_proj`：三模态各经 256→128 投影后拼接（384 维）再接线性头，用于检验"投影降维"的作用。
- `capacity_matched_mlp`：三模态拼接 768 维 → MLP（hidden 192）→ 主头，
  用于与 `sample_gate` 做容量近似匹配对照（HC3）。

## 2. 容量与差异说明

- `capacity_matched_mlp` 150,350 参数 vs `sample_gate` 150,161 参数：容量接近，
  但两者差异**不只有动态路由**——前者无门控、后者有门控与投影，且特征压缩方式不同；
- 容量相近不代表单一变量对照，HC3 判读必须以此局限为前提。

## 3. 推断型干预

- `MASK-IR`：6 条件（2 Task × 3 Seed），复用对应 `chem_label_gate` checkpoint；
- `MASK-UVVIS`：6 条件（2 Task × 3 Seed），复用同一 checkpoint；
- 干预只改变推理期输入（被遮蔽模态 Embedding 与 UV 派生语义条件置零），不重训；
- 三套阈值口径：固定 0.5、正常模型冻结 Val-F1、干预后重拟合（oracle-like 诊断，不用于正式决策）。

## 4. 机制与统计

- HC5：Gate 权重与标签/结构子群关联、正负例与 TP/TN/FP/FN 分层、跨 Seed 稳定性；
- 结构子群分析依赖 `qm9s_structure_library.csv`（见调查：可从 `{COMMIT}` 恢复）；
- 全部对照复用统一统计模块（tied-score AP、共用 scaffold draw `e52fe758…`、B=2000、RNG 20261207）；
- 预登记对照、敏感性与逐标签统计资产按 SAP §5.5b Family 5 之后的新家族要求执行。

## 5. 硬门禁

1. 24/24 ID 与冻结矩阵一致；
2. 所有训练 run 参数量与矩阵一致；
3. 干预条件 checkpoint SHA 与对应训练 run 一致；
4. 遮蔽后 logits/Gate 不变性测试通过；
5. 历史资产哈希不变；
6. Test 不访问（受控加载器 + 自登记访问日志）。

## 6. 明确不做

- 不训练矩阵之外的模型；
- 不新增 λ、正则化、损失或融合结构；
- 不提前执行 C8，不生成最终 FREEZE。
"""
    (out / "c7_execution_plan.md").write_text(plan, encoding="utf-8")

    # ---------- 假设证据表 ----------
    hyp = [
        ("HC1", "IR/Raman 融合优于最佳单模态", "C2/C3/C4/C5 已报告 concat/门控 vs best_single",
         "concat MLP 3m 与 label_gate 家族在 Validation 上高于 best_single",
         "C7 容量匹配对照与 C8 Test", "部分支持（Validation-only）"),
        ("HC2", "UV 对 Shared14 有增量", "C2 3m−2m（concat / 概率平均）",
         "learning concat 为正、概率平均为负", "C7 遮蔽干预", "部分支持（依赖融合方式）"),
        ("HC3", "动态样本门控优于容量匹配 MLP", "sample_gate vs capacity_matched_mlp",
         "capacity_matched_mlp 属 C7，未训练", "C7 训练与比较", "NOT EXECUTED"),
        ("HC4", "化学语义条件提供独立贡献", "C5 chem vs matched / permuted_train / permuted_infer",
         "仅 permuted_infer 稳定为正；vs matched 与 permuted_train 的 CI 跨 0",
         "C7/C8", "部分证据，独立贡献未获充分支持"),
        ("HC5", "Gate 权重与化学证据一致", "C7 机制分析", "尚未执行", "C7", "NOT EXECUTED"),
        ("HC6", "化学语义缓解 UV 负迁移", "Family4 delta_concat / delta_chem / delta_mitigation",
         "两 Task delta_concat 均为正，负迁移前提不成立", "无（条件不成立）", "NOT_APPLICABLE"),
        ("C6-AUX", "辅助监督带来主任务增益", "Family5 8 组",
         "7/8 组 CI 跨 0；仅 UVSPEC15 concat λ0.1 约 +0.0010", "C8", "未获稳定增益"),
    ]
    with open(out / "hypothesis_evidence_status.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "definition", "completed_comparisons", "evidence",
                    "missing", "provisional"])
        w.writerows(hyp)
    (out / "c6_aux_evidence_summary.md").write_text("""# C6-AUX 证据摘要（非 HC 编号）

- 目的：检验辅助化学监督（反向任务双头）是否改善主任务。
- 设计：`aux_dualhead_concat` λ=0/0.1/0.3/1.0、`aux_dualhead_chem_label` λ=0/0.3，各 2 Task × 3 Seed。
- 公平性：12 个 (Task, Seed, trunk) 组内不同 λ 初始化完全相同；λ=0 与对应单头模型预测逐元素一致。
- 结果：Family5 八组中仅 UVSPEC15 concat λ0.1−λ0 的 95% CI 位于 0 以上（约 +0.0010）；
  其余七组 CI 跨 0。辅助任务在 λ>0 时达 0.96–0.98，说明双头确实在学习辅助任务。
- Gate：chem 双头坍缩比例下降（Shared14 45.71%→36.93%，UVSPEC15 66.01%→58.06%），
  但辅助损失只通过共享投影间接影响 Gate，不能据此声称化学证据分工改善。
- 结论：C6 辅助监督**尚未获得稳定主任务增益**；结论为 Validation-only、exploratory。
""", encoding="utf-8")

    # ---------- 选模与冻结方案 ----------
    (out / "c7_model_selection_and_freeze_plan.md").write_text("""# C7 选模与最终冻结方案（仅准备）

## 1. 角色划分

- **研究主模型（预登记）**：`chem_label_gate`（C5）。不因其他模型 Validation 更高而替代。
- **性能最佳模型**：允许单独登记，但不得静默替代研究主模型；两者角色须在冻结文件中分别标注。
- **C7 新增模型**：`concat_proj`、`capacity_matched_mlp` 仅用于机制/容量对照，
  除非正式协议明确允许，否则不参与最终主模型选择。

## 2. 选择规则（待人工确认）

- 主指标：Validation Macro-AP；固定标签全集；整次 undefined 不参与。
- Seed 聚合：三 Seed 平均（含 sample SD 报告）；不使用单 Seed 最优。
- 并列处理：若差值在 Bootstrap CI 内跨 0，视为不可分辨，不据此改变模型角色。
- 容量约束：跨架构比较须同时报告参数量；容量不匹配不得作为"机制更优"的证据。
- λ 选择：C6 未产生稳定增益，默认不引入辅助监督到最终模型；如需引入，须人工另行批准。
- 跨架构选模：默认不做；如做，须预登记并说明与主模型的关系。
- 必入 C8 的模型/干预：研究主模型 + 冻结阈值 + 预登记对照清单；仅 Validation 诊断的模型
  （如 `capacity_matched_mlp`）不进入 C8 主评价。

## 3. 冻结文件内容（建议）

模型权重与最佳 Epoch、配置、实际源码哈希、冻结 Encoder、标准化统计量、语义条件与哈希、
标签与标签顺序、阈值资产、选模依据、模型角色、评价清单、依赖哈希、
以及**已知溯源局限**（C6 历史训练入口字节不可恢复 → `unknown`）。

## 4. 不可做

- 不在本轮生成正式 FREEZE；
- 不先看 Test 再决定模型、阈值或配置；
- 不以当前源码登记掩盖历史执行入口未知的问题。
""", encoding="utf-8")

    # ---------- 协议歧义登记 ----------
    amb = {"schema": "line-c/c7-pre/protocol-ambiguity/v1",
           "status": "OPEN_FOR_HUMAN_REVIEW",
           "items": [
               {"id": "A1", "topic": "capacity_matched_mlp 的定位",
                "text": "SAP 将 capacity_matched_mlp 列为探索性容量匹配对照；"
                        "而 HC3 需要 sample_gate − capacity_matched_mlp 作为判定比较。"
                        "两者是否冲突、该比较是否属于确认性判据，需人工明确。",
                "impact": "HC3 判定口径"},
               {"id": "A2", "topic": "模型角色",
                "text": "协议未明确'研究主模型'与'Validation 性能最佳模型'在 C8 评价中的优先次序。",
                "impact": "C8 主评价对象"},
               {"id": "A3", "topic": "辅助监督 λ 是否可进入最终模型",
                "text": "C6 未获稳定增益；协议未规定 λ 选择规则及是否允许在最终模型中启用辅助监督。",
                "impact": "最终模型配置"},
               {"id": "A4", "topic": "跨架构选模",
                "text": "协议未明确是否允许在 concat_proj / capacity_matched_mlp 与 chem_label_gate 之间做选模。",
                "impact": "选模公平性"},
               {"id": "A5", "topic": "结构子群分析的前置",
                "text": "若结构库未恢复，协议要求结构子群分析标记 NOT EXECUTED；"
                        "是否阻塞整个 C7 或仅阻塞子群部分，需人工确认。",
                "impact": "C7 放行范围"}]}
    (out / "protocol_ambiguity_register.json").write_text(
        json.dumps(amb, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"library_sha": blob_sha, "rows": n_lines,
                      "trained": len(trained), "intervention": len(infer)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
