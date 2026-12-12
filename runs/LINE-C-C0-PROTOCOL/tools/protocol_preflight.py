"""Line C · C0-B：协议预检 + 冻结候选生成（只读校验，不训练/不推理）。

校验对象：本目录下 8 份协议产物 + R1 补正审计产物。
输出：protocol_preflight.json、FREEZE_CANDIDATE.json（均写前断言不存在）。

用法：
    python runs/LINE-C-C0-PROTOCOL/tools/protocol_preflight.py \
        --dir runs/LINE-C-C0-PROTOCOL
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

REQUIRED = {
    "protocol": "line_c_protocol_v1.0_DRAFT.md",
    "matrix": "experiment_matrix.csv",
    "hypotheses": "hypothesis_registry.json",
    "sap": "statistical_analysis_plan.md",
    "asset_resolution": "asset_resolution_report.md",
    "correction": "c0_a_correction_report.md",
    "c1_checklist": "c1_acceptance_checklist.md",
}
MATRIX_FIELDS = [
    "experiment_id", "phase", "task", "modalities", "encoder_source",
    "extra_encoders", "aux_semantic_source", "aux_lambda", "cross_task_aux",
    "seed", "normalization", "fusion_architecture", "trainable_params",
    "mlp_hidden", "supervision_target", "comparator", "role", "trained",
    "selection_rule", "evaluation_rule", "hypotheses",
]
PHASES = ["C2", "C3", "C4", "C5", "C6", "C7"]
SEEDS = {42, 123, 2026}
TASKS = {"Shared14", "UVSPEC15"}
BEST_SINGLE = {"Shared14": "IR", "UVSPEC15": "Raman"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    d = Path(args.dir)
    if not d.is_absolute():
        d = REPO / d
    out_pre = d / "protocol_preflight.json"
    out_freeze = d / "FREEZE_CANDIDATE.json"
    for p in (out_pre, out_freeze):
        if p.exists():
            raise SystemExit(f"refusing to overwrite: {p}")

    checks = []

    def add(cid, status, rule, observed, reason=""):
        checks.append({"id": cid, "status": status, "rule": rule,
                       "observed": observed, "reason": reason})

    # PF-01 文件存在
    present = {k: (d / v).exists() for k, v in REQUIRED.items()}
    add("PF-01", "PASS" if all(present.values()) else "FAIL",
        "8 份协议产物必须全部存在（本脚本自身输出除外）",
        present, "" if all(present.values()) else "缺少协议产物")

    # PF-02/03 矩阵
    rows = []
    try:
        with open(d / REQUIRED["matrix"], encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        cols = list(rows[0].keys()) if rows else []
        missing_cols = [c for c in MATRIX_FIELDS if c not in cols]
        empty = [r["experiment_id"] for r in rows
                 if any(r.get(c, "") == "" for c in MATRIX_FIELDS)]
        ids = [r["experiment_id"] for r in rows]
        dup = [k for k, v in Counter(ids).items() if v > 1]
        add("PF-02", "PASS" if rows and not missing_cols and not empty and not dup else "FAIL",
            "矩阵必须可解析、列齐全、每行非空、experiment_id 唯一",
            {"n_rows": len(rows), "missing_columns": missing_cols,
             "rows_with_empty": empty[:5], "duplicate_ids": dup[:5]})
    except Exception as exc:  # noqa: BLE001
        add("PF-02", "FAIL", "矩阵必须可解析", {"exception": str(exc)})
        rows = []

    # PF-04/05 取值域
    phases = Counter(r["phase"] for r in rows) if rows else {}
    tasks = Counter(r["task"] for r in rows) if rows else {}
    seeds = sorted({int(r["seed"]) for r in rows}) if rows else []
    add("PF-04", "PASS" if set(phases) == set(PHASES) else "FAIL",
        "矩阵必须且只能包含 C2–C7 六个阶段", {"by_phase": dict(phases)})
    add("PF-05", "PASS" if (set(tasks) == TASKS and set(seeds) == SEEDS) else "FAIL",
        "task 必须为 {Shared14, UVSPEC15}，seed 必须为 {42,123,2026}",
        {"tasks": dict(tasks), "seeds": seeds})

    # PF-06 预算
    if rows:
        trained = [r for r in rows if r["trained"].startswith("yes")]
        eval_only = len(rows) - len(trained)
        by_phase_trained = Counter(r["phase"] for r in trained)
        add("PF-06", "PASS" if (len(rows) == 150 and len(trained) == 114
                                and eval_only == 36) else "WARN",
            "预登记的矩阵规模：150 条、训练型 114、仅评估 36",
            {"n_rows": len(rows), "n_trained": len(trained), "n_eval_only": eval_only,
             "trained_by_phase": dict(sorted(by_phase_trained.items()))})
    else:
        add("PF-06", "FAIL", "预登记矩阵规模", {"n_rows": 0})

    # PF-07 best_single
    bs = [r for r in rows if r["fusion_architecture"] == "best_single"]
    ok_bs = bool(bs) and all(r["modalities"] == BEST_SINGLE[r["task"]] for r in bs)
    add("PF-07", "PASS" if ok_bs else "FAIL",
        "best_single 行必须与冻结映射一致（Shared14=IR, UVSPEC15=Raman）",
        {"n_best_single_rows": len(bs),
         "observed": sorted({(r["task"], r["modalities"]) for r in bs})})

    # PF-08 假设引用
    reg = json.loads((d / REQUIRED["hypotheses"]).read_text(encoding="utf-8"))
    hyp_ids = [h["id"] for h in reg["hypotheses"]]
    refs = set()
    for r in rows:
        for x in r["hypotheses"].split(";"):
            if x:
                refs.add(x)
    unknown = sorted(refs - set(hyp_ids))
    unreferenced = sorted(set(hyp_ids) - refs)
    add("PF-08", "PASS" if (set(hyp_ids) == {"HC1", "HC2", "HC3", "HC4", "HC5", "HC6"}
                            and not unknown and not unreferenced) else "FAIL",
        "假设必须为 HC1–HC6，矩阵引用合法且每个假设至少被一条实验引用",
        {"hypotheses": hyp_ids, "unknown_refs": unknown,
         "unreferenced": unreferenced, "n_distinct_refs": len(refs)})

    # PF-09 假设字段完整性
    need = {"id", "title", "statement", "operationalization", "decision_rule",
            "falsification", "supports"}
    missing = [h.get("id") for h in reg["hypotheses"] if not need <= set(h)]
    add("PF-09", "PASS" if not missing else "FAIL",
        "每个假设必须包含 statement/operationalization/decision_rule/falsification/supports",
        {"missing_fields_for": missing,
         "registry_status": reg.get("status")})

    # PF-10 状态声明
    proto = (d / REQUIRED["protocol"]).read_text(encoding="utf-8")
    claims_frozen = "状态：`FROZEN`" in proto or '"status": "FROZEN"' in proto
    declares_draft = "NOT FROZEN" in proto and "DRAFT" in proto
    add("PF-10", "PASS" if (declares_draft and not claims_frozen) else "FAIL",
        "协议必须明确声明 DRAFT / NOT FROZEN，且不得自称 FROZEN",
        {"declares_draft_not_frozen": declares_draft, "claims_frozen": claims_frozen,
         "registry_status": reg.get("status")})

    # PF-11 统计方案关键参数
    sap = (d / REQUIRED["sap"]).read_text(encoding="utf-8")
    keys = {"2000": "2,000" in sap or "2000" in sap,
            "rng": "20261207" in sap,
            "scaffold": "scaffold" in sap.lower(),
            "undefined": "undefined" in sap.lower() or "无定义" in sap,
            "holm": "Holm" in sap}
    add("PF-11", "PASS" if all(keys.values()) else "FAIL",
        "SAP 必须写明 2000 次 bootstrap、RNG 20261207、scaffold 聚类、undefined 处理、Holm 校正",
        keys)

    # PF-12 资产缺口登记
    asset = (d / REQUIRED["asset_resolution"]).read_text(encoding="utf-8")
    keys = {"prepared_manifest": "qm9s_manifest_prepared.csv" in asset,
            "structure_library": "qm9s_structure_library.csv" in asset,
            "derived": "派生" in asset,
            "not_reconstructed": "不重建" in asset or "未用推测填补" in asset}
    add("PF-12", "PASS" if all(keys.values()) else "FAIL",
        "资产报告必须登记 prepared manifest 与结构库缺口、派生配置、不重建承诺",
        keys)

    # PF-13 C1 门禁
    c1 = (d / REQUIRED["c1_checklist"]).read_text(encoding="utf-8")
    gate_ok = all(x in c1 for x in ("A1", "A4", "A10", "1e-6", "strict=True"))
    add("PF-13", "PASS" if gate_ok else "FAIL",
        "C1 清单必须包含 strict 加载、head replay ≤1e-6、A1–A10 汇总门禁",
        {"has_A1": "A1" in c1, "has_A4": "A4" in c1, "has_A10": "A10" in c1,
         "has_tolerance": "1e-6" in c1, "has_strict": "strict=True" in c1})

    # PF-14 R1 依赖
    r1 = REPO / "runs" / "LINE-C-C0-AUDIT-R1" / "asset_audit_r1.json"
    if r1.exists():
        ra = json.loads(r1.read_text(encoding="utf-8"))
        add("PF-14", "PASS" if ra["summary"]["FAIL"] == 0 else "FAIL",
            "C0-A R1 补正审计必须存在且 FAIL = 0",
            {"summary": ra["summary"], "n_checks": len(ra["checks"])})
    else:
        add("PF-14", "FAIL", "C0-A R1 补正审计必须存在", {"path": str(r1), "exists": False})

    # PF-15 跨 Task 额外 Encoder 记账
    if rows:
        bad = [r["experiment_id"] for r in rows
               if r["phase"] == "C5" and r["task"] == "Shared14"
               and r["fusion_architecture"].startswith("chem")
               and int(r["extra_encoders"]) != 1]
        bad2 = [r["experiment_id"] for r in rows
                if r["phase"] == "C5" and r["task"] == "UVSPEC15"
                and r["fusion_architecture"].startswith("chem")
                and int(r["extra_encoders"]) != 0]
        bad3 = [r["experiment_id"] for r in rows
                if r["phase"] != "C5" and int(r["extra_encoders"]) != 0]
        add("PF-15", "PASS" if not (bad or bad2 or bad3) else "FAIL",
            "C5 跨 Task 额外 Encoder 必须仅出现在 Shared14 且计数为 1；其余实验为 0",
            {"shared14_missing_extra": bad, "uvspec15_should_be_zero": bad2,
             "non_c5_with_extra": bad3})

    # PF-16 Test 纪律
    if rows:
        bad = [r["experiment_id"] for r in rows
               if "test" in r["selection_rule"].lower()
               and "not_applicable" not in r["selection_rule"].lower()]
        add("PF-16", "PASS" if not bad else "FAIL",
            "任何实验的 selection_rule 都不得包含 test",
            {"violations": bad})
    else:
        add("PF-16", "FAIL", "矩阵为空", {})

    # PF-17 容量匹配
    if rows:
        sg = {r["task"]: int(r["trainable_params"]) for r in rows
              if r["fusion_architecture"] == "sample_gate" and r["seed"] == "42"}
        cm = {r["task"]: int(r["trainable_params"]) for r in rows
              if r["fusion_architecture"] == "capacity_matched_mlp" and r["seed"] == "42"}
        ratios = {t: round(cm[t] / sg[t], 4) for t in sg if t in cm}
        ok = all(abs(v - 1) <= 0.05 for v in ratios.values())
        add("PF-17", "PASS" if ok else "FAIL",
            "capacity_matched_mlp 相对 sample_gate 的参数量偏差必须 ≤5%",
            {"ratio": ratios})

    # PF-18 (config, task, seed, aux_lambda, modalities, aux_source) 唯一
    if rows:
        keys = Counter((r["fusion_architecture"], r["task"], r["seed"],
                        r["aux_lambda"], r["modalities"],
                        r["aux_semantic_source"]) for r in rows)
        dup = [k for k, v in keys.items() if v > 1]
        add("PF-18", "PASS" if not dup else "FAIL",
            "(fusion_architecture, task, seed, aux_lambda, modalities, aux_source) 组合必须唯一",
            {"duplicates": [list(x) for x in dup][:5]})

    summary = Counter(c["status"] for c in checks)
    pending = [
        "批准 line_c_protocol_v1.0_DRAFT.md 为 FROZEN（或提出修订）",
        "确认 114 个训练型 run 的计算预算与执行顺序（C2→C7）",
        "确认 C5 允许 Shared14 使用 1 个额外 UVSPEC15-UVVIS Encoder（跨 Task 辅助分支）",
        "确认 6 份派生 config 仅用于 C1 加载、不作历史原件",
        "确认结构库主表须在 C7 前恢复，否则结构子群分析标记 NOT EXECUTED",
        "确认 EOL 哈希口径规则（side-car=LF，protocol=CRLF）写入后续校验脚本",
        "确认 Test 仅在 C8 导出一次，且结论标注 exploratory/post-hoc",
    ]
    preflight = {
        "schema": "line-c/c0-b/preflight/v1",
        "protocol_version": "line-c-v1.0-draft.1",
        "status": "CANDIDATE_NOT_FROZEN",
        "checked_at": __import__("datetime").datetime.now().astimezone().isoformat(),
        "summary": dict(summary),
        "n_checks": len(checks),
        "checks": checks,
        "matrix_summary": {
            "n_rows": len(rows),
            "n_trained": sum(1 for r in rows if r["trained"].startswith("yes")),
            "n_eval_only": sum(1 for r in rows if not r["trained"].startswith("yes")),
            "by_phase": dict(sorted(Counter(r["phase"] for r in rows).items())),
            "by_role": dict(sorted(Counter(r["role"] for r in rows).items())),
        },
        "pending_human_decisions": pending,
        "frozen": False,
    }
    out_pre.write_text(json.dumps(preflight, ensure_ascii=False, indent=2),
                       encoding="utf-8")

    # FREEZE_CANDIDATE
    files = {k: {"path": v, "sha256": sha256(d / v), "bytes": (d / v).stat().st_size}
             for k, v in REQUIRED.items()}
    files["protocol_preflight"] = {
        "path": out_pre.name, "sha256": sha256(out_pre),
        "bytes": out_pre.stat().st_size}
    r1a = json.loads(r1.read_text(encoding="utf-8"))
    candidate = {
        "schema": "line-c/c0-b/freeze-candidate/v1",
        "status": "CANDIDATE_NOT_FROZEN",
        "protocol_version": "line-c-v1.0-draft.1",
        "created_at": __import__("datetime").datetime.now().astimezone().isoformat(),
        "line_b_freeze": {
            "commit": "ab1e85dd0274e803bae074fc19acce47f6feb142",
            "freeze_sha256": "65a84959356a9a1f7a6e1d6434449f607c75a4c224a17450f3345ba25bb92a0c",
        },
        "inputs": {
            "checkpoints": "18 frozen Line B checkpoints (see runs/LINE-C-C0-AUDIT-R1/checkpoint_registry_r1.csv)",
            "split": {"path": "processed/qm9s/prepared/multimodal_complete_scaffold_split.npz",
                      "sha256": "4d37d902a5dc8ab904bf21aa1947f11931772ebea63128becb72a81f3bddc7bb"},
            "labels_shared14": {"path": "processed/qm9s/prepared/functional_group_labels.npy",
                                "sha256": "a44323a3e8f4f3ef5bf75cf555f1b3996004844fc5ba22a8078e0fd1f73419a4"},
            "labels_uvspec15": {"path": "processed/qm9s/prepared/uvspec15_labels.npy",
                                "sha256": "f08170df62972828076b4cfdb1136b2890b86a4eec36f280466180f5c64f1705"},
        },
        "artifacts": files,
        "c0_a_audit": {
            "r0": "runs/LINE-C-C0-AUDIT/ (immutable)",
            "r1_summary": r1a["summary"],
        },
        "budget": {
            "n_trained_runs": sum(1 for r in rows if r["trained"].startswith("yes")),
            "n_eval_only": sum(1 for r in rows if not r["trained"].startswith("yes")),
            "n_total": len(rows),
        },
        "pending_human_decisions": pending,
        "next_step_after_approval": "C1 (embedding extraction + head replay)",
        "frozen": False,
        "note": ("本文件是冻结候选，不是冻结记录。人工批准后应复制为 "
                 "FREEZE.json 并追加 approved_by / approved_at，状态改为 FROZEN。"),
    }
    out_freeze.write_text(json.dumps(candidate, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    print(json.dumps({"summary": dict(summary), "n_checks": len(checks),
                      "preflight": str(out_pre), "freeze_candidate": str(out_freeze)},
                     ensure_ascii=False, indent=2))
    return 0 if summary.get("FAIL", 0) == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
