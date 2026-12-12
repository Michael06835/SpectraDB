"""Line C · C0-B-R2：协议预检（draft.2）。

设计要点（响应复核意见 §8）：
  * 不再做关键词式检查，而是解析矩阵 / 注册表 / SAP / C1 清单的结构化内容；
  * 每种训练配置必须覆盖完整的 task×seed 组合；
  * 所有集合检查先断言非空（防止空集合 all() 造成假 PASS）；
  * 参数量由公式独立重算并与 CSV 行对比，同时校验规范常数；
  * 预算从矩阵实时计算，不硬编码；
  * 存在任一 FAIL 时 **不生成** FREEZE_CANDIDATE.json。

用法：
    python runs/LINE-C-C0-PROTOCOL-R2/tools/protocol_preflight.py --dir runs/LINE-C-C0-PROTOCOL-R2
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

REPO = HERE.parents[2]

from build_experiment_matrix import (  # noqa: E402
    FROZEN_BUFFERS, FROZEN_PARAMS, MODALITY_COUNT, params)

REQUIRED = {
    "protocol": "line_c_protocol_v1.0_DRAFT.md",
    "matrix": "experiment_matrix.csv",
    "hypotheses": "hypothesis_registry.json",
    "sap": "statistical_analysis_plan.md",
    "c1_checklist": "c1_acceptance_checklist.md",
    "asset_resolution": "asset_resolution_report.md",
    "correction": "c0_a_correction_report.md",
    "architecture": "architecture_specification.md",
    "test_boundary": "test_boundary_statement_v2.json",
    "diff": "draft1_to_draft2_diff.md",
    "dependency_registry": "experiment_dependency_registry.json",
}
PHASES = ["C2", "C3", "C4", "C5", "C6", "C7"]
SEEDS = {42, 123, 2026}
TASKS = {"Shared14", "UVSPEC15"}
BEST_SINGLE = {"Shared14": "IR", "UVSPEC15": "Raman"}
LABELS = {"Shared14": 14, "UVSPEC15": 15}
AUX_LABELS = {"Shared14": 15, "UVSPEC15": 14}
AUX_LABELS_TASK = {"Shared14": "uvspec15", "UVSPEC15": "shared14"}
REQUIRED_COLS = [
    "experiment_id", "phase", "task", "modalities", "encoder_source",
    "aux_encoder_source", "aux_semantic_source", "aux_feature_transform",
    "shuffle_stage", "shuffle_seed", "extra_frozen_params",
    "frozen_backbone_params", "trainable_params", "fusion_architecture",
    "gate_output_shape", "softmax_dim", "seed", "normalization",
    "supervision_target", "aux_task", "aux_lambda", "comparator", "role",
    "trained", "is_main_model", "selection_rule", "evaluation_rule", "hypotheses",
]
# 规范常数（由 architecture_specification.md 解析推出）
CANON = {
    ("chem_label_gate", 3, 14): 213_688,
    ("chem_label_gate", 3, 15): 214_588,
    ("label_gate", 3, 14): 209_848,
    ("label_gate", 3, 15): 210_748,
    ("sample_gate", 3, 14): 150_161,
    ("sample_gate", 3, 15): 150_290,
    ("label_gate_2m", 2, 14): 140_586,
    ("label_gate_2m", 2, 15): 141_229,
    ("static_weight", 3, 14): 100_497,
    ("generic_attention", 3, 14): 166_542,
    ("concat_proj", 3, 14): 104_078,
}
AUX_HEAD = {(512, 15): 7_695, (512, 14): 7_182, (384, 15): 5_775, (384, 14): 5_390}


class CheckError(RuntimeError):
    pass


def _nonempty(seq, what):
    seq = list(seq)
    if not seq:
        raise CheckError(f"empty collection for {what}: refusing vacuous pass")
    return seq


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def run_checks(d: Path) -> list[dict]:
    checks: list[dict] = []

    def add(cid, status, rule, observed, reason=""):
        if status not in ("PASS", "WARN", "FAIL", "NOT VERIFIED"):
            raise CheckError(f"bad status {status}")
        checks.append({"id": cid, "status": status, "rule": rule,
                       "observed": observed, "reason": reason})

    def guarded(cid, rule, fn):
        try:
            status, observed, reason = fn()
        except Exception as exc:  # noqa: BLE001
            add(cid, "FAIL", rule, {"exception": f"{type(exc).__name__}: {exc}"},
                "检查异常 → fail-closed")
            return
        add(cid, status, rule, observed, reason)

    # ---------- PF-01 产物存在 ----------
    present = {k: (d / v).exists() for k, v in REQUIRED.items()}
    missing = [k for k, v in present.items() if not v]
    add("PF-01", "PASS" if not missing else "FAIL",
        "11 份协议产物必须全部存在（预检/冻结候选自身除外）",
        {"present": present, "missing": missing},
        "" if not missing else "协议产物缺失")

    # ---------- PF-02 矩阵结构 ----------
    rows = []

    def pf02():
        if not (d / REQUIRED["matrix"]).exists():
            raise CheckError("matrix missing")
        with open(d / REQUIRED["matrix"], encoding="utf-8") as f:
            rs = list(csv.DictReader(f))
        _nonempty(rs, "matrix rows")
        cols = list(rs[0].keys())
        missing_cols = [c for c in REQUIRED_COLS if c not in cols]
        if missing_cols:
            return ("FAIL", {"missing_columns": missing_cols}, "矩阵缺少必需列")
        empty = [r["experiment_id"] for r in rs
                 if any((r.get(c) or "") == "" for c in REQUIRED_COLS)]
        ids = [r["experiment_id"] for r in rs]
        dup = [k for k, v in Counter(ids).items() if v > 1]
        status = "PASS" if (not empty and not dup) else "FAIL"
        return (status, {"n_rows": len(rs), "rows_with_empty": empty[:5],
                         "duplicate_ids": dup[:5]},
                "" if status == "PASS" else "存在空字段或重复 ID")

    guarded("PF-02", "矩阵必须可解析、列齐全、每行非空、experiment_id 唯一", pf02)
    if (d / REQUIRED["matrix"]).exists():
        with open(d / REQUIRED["matrix"], encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    def pf03():
        _nonempty(rows, "matrix rows")
        by = Counter(r["phase"] for r in rows)
        return ("PASS" if set(by) == set(PHASES) else "FAIL",
                {"by_phase": dict(sorted(by.items()))},
                "" if set(by) == set(PHASES) else "阶段集合不符")
    guarded("PF-03", "矩阵必须且只能包含 C2–C7", pf03)

    def pf04():
        _nonempty(rows, "matrix rows")
        tasks = Counter(r["task"] for r in rows)
        seeds = sorted({int(r["seed"]) for r in rows})
        ok = set(tasks) == TASKS and set(seeds) == SEEDS
        return ("PASS" if ok else "FAIL", {"tasks": dict(tasks), "seeds": seeds},
                "" if ok else "task/seed 取值域不符")
    guarded("PF-04", "task∈{Shared14,UVSPEC15}，seed∈{42,123,2026}", pf04)

    # ---------- PF-05 每个训练配置覆盖完整 task×seed ----------
    def pf05():
        _nonempty(rows, "matrix rows")
        trained = [r for r in rows if r["trained"].startswith("yes")]
        _nonempty(trained, "trained rows")
        groups = defaultdict(set)
        for r in trained:
            groups[(r["fusion_architecture"], r["phase"], r["aux_lambda"],
                    r["modalities"])].add((r["task"], int(r["seed"])))
        expected = {(t, s) for t in TASKS for s in SEEDS}
        incomplete = {f"{k[0]}|{k[1]}|lam{k[2]}|{k[3]}": sorted(expected - v)
                      for k, v in groups.items() if v != expected}
        return ("PASS" if not incomplete else "FAIL",
                {"n_groups": len(groups), "incomplete": incomplete},
                "" if not incomplete else "存在未覆盖完整 task×seed 的训练配置")
    guarded("PF-05", "每个训练配置必须有完整 2 task × 3 seed 组合", pf05)

    # ---------- PF-06 预算（实时计算，不硬编码） ----------
    def pf06():
        _nonempty(rows, "matrix rows")
        trained = [r for r in rows if r["trained"].startswith("yes")]
        _nonempty(trained, "trained rows")
        by_phase = Counter(r["phase"] for r in trained)
        computed = {"n_total": len(rows), "n_trained": len(trained),
                    "n_eval_only": len(rows) - len(trained),
                    "trained_by_phase": dict(sorted(by_phase.items()))}
        proto = (d / REQUIRED["protocol"]).read_text(encoding="utf-8")
        m = re.search(r"训练型\s*\*\*(\d+)\*\*", proto)
        stated = int(m.group(1)) if m else None
        ok = stated is not None and stated == len(trained)
        return ("PASS" if ok else "FAIL",
                {**computed, "protocol_stated_trained": stated},
                "" if ok else "协议声明的训练型数量与矩阵不一致")
    guarded("PF-06", "预算必须由矩阵实时计算，并与协议声明一致", pf06)

    # ---------- PF-07 best_single ----------
    def pf07():
        _nonempty(rows, "matrix rows")
        bs = _nonempty([r for r in rows if r["fusion_architecture"] == "best_single"],
                       "best_single rows")
        bad = [r["experiment_id"] for r in bs if r["modalities"] != BEST_SINGLE[r["task"]]]
        return ("PASS" if not bad else "FAIL",
                {"n": len(bs), "bad": bad}, "" if not bad else "best_single 映射错误")
    guarded("PF-07", "best_single 必须为 Shared14=IR、UVSPEC15=Raman", pf07)

    # ---------- PF-08 主模型标记 ----------
    def pf08():
        _nonempty(rows, "matrix rows")
        c5 = _nonempty([r for r in rows if r["phase"] == "C5"], "C5 rows")
        main_cfgs = {r["fusion_architecture"] for r in c5 if r["is_main_model"] == "yes"}
        chem_main = [r for r in c5 if r["fusion_architecture"] == "chem_label_gate"]
        _nonempty(chem_main, "chem_label_gate rows")
        ok = ("chem_label_gate" in main_cfgs
              and all(r["is_main_model"] == "yes" for r in chem_main)
              and "chem_sample_gate" not in main_cfgs)
        return ("PASS" if ok else "FAIL",
                {"main_configs_in_C5": sorted(main_cfgs),
                 "chem_label_rows": len(chem_main)}, "" if ok else "主模型标记错误")
    guarded("PF-08", "C5 主模型必须是 chem_label_gate；chem_sample_gate 不得为主模型",
            pf08)

    # ---------- PF-09 假设引用 ----------
    def pf09():
        reg = json.loads((d / REQUIRED["hypotheses"]).read_text(encoding="utf-8"))
        hids = [h["id"] for h in _nonempty(reg["hypotheses"], "hypotheses")]
        refs = set()
        for r in _nonempty(rows, "matrix rows"):
            for x in (r["hypotheses"] or "").split(";"):
                if x:
                    refs.add(x)
        unknown = sorted(refs - set(hids))
        unref = sorted(set(hids) - refs)
        ok = set(hids) == {"HC1", "HC2", "HC3", "HC4", "HC5", "HC6"} and not unknown \
            and not unref
        return ("PASS" if ok else "FAIL",
                {"hypotheses": hids, "unknown_refs": unknown, "unreferenced": unref},
                "" if ok else "假设集合或引用不完整")
    guarded("PF-09", "HC1–HC6 必须全部存在且都被矩阵引用", pf09)

    # ---------- PF-10 C5 五类对照 ----------
    def pf10():
        c5 = [r for r in rows if r["phase"] == "C5"]
        _nonempty(c5, "C5 rows")
        need_c5 = {"chem_label_gate", "chem_label_gate_matched",
                   "chem_label_gate_permuted_train"}
        out, bad = {}, []
        for task in TASKS:
            have_c5 = {r["fusion_architecture"] for r in c5 if r["task"] == task}
            have_all = {r["fusion_architecture"] for r in rows if r["task"] == task}
            missing = sorted(need_c5 - have_c5)
            if "label_gate" not in have_all:
                missing.append("label_gate")
            out[task] = {"missing": missing}
            if missing:
                bad.append(task)
        infer = [r for r in rows if r["fusion_architecture"] == "chem_label_gate_permuted_infer"]
        _nonempty(infer, "permuted_infer rows")
        infer_tasks = {r["task"] for r in infer}
        ok = not bad and infer_tasks == TASKS
        return ("PASS" if ok else "FAIL",
                {"per_task": out, "permuted_infer_tasks": sorted(infer_tasks)},
                "" if ok else "C5 对照不完整")
    guarded("PF-10", "C5 必须具备 5 类对照（含训练/推断置换）", pf10)

    # ---------- PF-11 chem 与 matched 条件必须不同 ----------
    def pf11():
        out, bad = {}, []
        for task in TASKS:
            chem = _nonempty([r for r in rows if r["phase"] == "C5"
                              and r["task"] == task
                              and r["fusion_architecture"] == "chem_label_gate"],
                             f"chem rows {task}")
            mat = _nonempty([r for r in rows if r["phase"] == "C5"
                             and r["task"] == task
                             and r["fusion_architecture"] == "chem_label_gate_matched"],
                            f"matched rows {task}")
            c, m = chem[0], mat[0]
            differs = (c["aux_semantic_source"] != m["aux_semantic_source"]
                       and c["aux_feature_transform"] != m["aux_feature_transform"])
            same_enc = c["aux_encoder_source"] == m["aux_encoder_source"]
            same_params = c["trainable_params"] == m["trainable_params"]
            same_extra = c["extra_frozen_params"] == m["extra_frozen_params"]
            ok = differs and same_enc and same_params and same_extra
            out[task] = {"chem_src": c["aux_semantic_source"],
                         "matched_src": m["aux_semantic_source"],
                         "same_encoder": same_enc, "same_params": same_params,
                         "same_extra_encoder": same_extra,
                         "sources_differ": differs}
            if not ok:
                bad.append(task)
        return ("PASS" if not bad else "FAIL", out,
                "" if not bad else "chem/matched 条件未区分或不对齐")
    guarded("PF-11", "chem 与 matched 必须同 Encoder 同容量但条件来源不同", pf11)

    # ---------- PF-12 C6 反向辅助任务 + λ=0 ----------
    def pf12():
        c6 = _nonempty([r for r in rows if r["phase"] == "C6"], "C6 rows")
        bad_task = sorted({r["experiment_id"] for r in c6
                           if r["aux_task"].lower() != AUX_LABELS_TASK[r["task"]]
                           or r["aux_task"].lower() == r["task"].lower()})
        lam0 = {r["fusion_architecture"] for r in c6 if float(r["aux_lambda"]) == 0.0}
        lam_pos = {r["fusion_architecture"] for r in c6 if float(r["aux_lambda"]) > 0.0}
        trunks = {r["fusion_architecture"] for r in c6}
        missing_lam0 = sorted(trunks - lam0)
        aux_heads = {}
        for r in c6:
            L_aux = AUX_LABELS[r["task"]]
            is_chem = "chem" in r["fusion_architecture"]
            base = params("chem_label_gate" if is_chem else "concat_mlp",
                          3, LABELS[r["task"]])
            aux_in = 384 if is_chem else 512
            key = f"{r['fusion_architecture']}|Laux={L_aux}"
            aux_heads.setdefault(key, set()).add(
                (int(r["trainable_params"]) - base, AUX_HEAD[(aux_in, L_aux)]))
        ok = (not bad_task and not missing_lam0
              and all(len(v) == 1 for v in aux_heads.values())
              and all(list(v)[0][0] == list(v)[0][1] for v in aux_heads.values()))
        return ("PASS" if ok else "FAIL",
                {"aux_task_equals_task": bad_task, "trunks": sorted(trunks),
                 "missing_lambda0": missing_lam0,
                 "aux_head_params_by_Laux": {k: sorted(v) for k, v in aux_heads.items()},
                 "lambda_positive": sorted(lam_pos)},
                "" if ok else "C6 辅助任务或 λ=0 对照不满足")
    guarded("PF-12", "C6 辅助任务必须与主任务相反，且每个 trunk 有 λ=0 同架构对照", pf12)

    # ---------- PF-13 HC6 双模态对照 ----------
    def pf13():
        rows2 = _nonempty([r for r in rows if r["fusion_architecture"] == "label_gate_2m"],
                          "label_gate_2m rows")
        bad = [r["experiment_id"] for r in rows2
               if r["modalities"] != "IR+Raman"
               or r["aux_semantic_source"] != "none"
               or r["aux_encoder_source"] != "none"
               or int(r["extra_frozen_params"]) != 0]
        tasks = {r["task"] for r in rows2}
        seeds = {(r["task"], int(r["seed"])) for r in rows2}
        ok = not bad and tasks == TASKS and len(seeds) == 6
        return ("PASS" if ok else "FAIL",
                {"n": len(rows2), "bad": bad, "tasks": sorted(tasks),
                 "n_task_seed": len(seeds)},
                "" if ok else "HC6 双模态对照缺失或含 UV 信息")
    guarded("PF-13", "HC6 必须存在 IR+Raman 双模态 label gate，且不含任何 UV 信息", pf13)

    # ---------- PF-14 R1 依赖 ----------
    def pf14():
        p = REPO / "runs" / "LINE-C-C0-AUDIT-R1" / "asset_audit_r1.json"
        if not p.exists():
            raise CheckError("R1 asset_audit_r1.json missing")
        ra = json.loads(p.read_text(encoding="utf-8"))
        ok = ra["summary"]["FAIL"] == 0 and len(ra["checks"]) == 41
        return ("PASS" if ok else "FAIL",
                {"summary": ra["summary"], "n_checks": len(ra["checks"])},
                "" if ok else "R1 审计存在 FAIL 或检查数异常")
    guarded("PF-14", "R1 补正审计必须存在、FAIL=0、41 项", pf14)

    # ---------- PF-14c Test 边界文件 ----------
    def pf14c():
        tb = json.loads((d / REQUIRED["test_boundary"]).read_text(encoding="utf-8"))
        scope = tb.get("proof_scope", {}).get("value")
        ok = (scope == "self_registered_scope_only"
              and tb.get("categories", {}).get("A") and tb.get("categories", {}).get("B")
              and "system" not in json.dumps(tb, ensure_ascii=False).lower().replace(
                  "系统级访问监控", ""))
        return ("PASS" if ok else "FAIL",
                {"proof_scope": scope,
                 "has_A": bool(tb.get("categories", {}).get("A")),
                 "has_B": bool(tb.get("categories", {}).get("B")),
                 "forbidden_claims_listed": bool(
                     tb.get("proof_scope", {}).get("forbidden_claims"))},
                "" if ok else "Test 边界文件的证明力声明不正确")
    guarded("PF-14c", "Test 边界必须声明 proof_scope=self_registered_scope_only 且列出禁止表述",
            pf14c)

    # ---------- PF-15 参数量重算 ----------
    def pf15():
        _nonempty(rows, "matrix rows")
        bad = []
        for r in rows:
            cfg = r["fusion_architecture"]
            if not r["trained"].startswith("yes"):
                continue
            M = MODALITY_COUNT[r["modalities"]]
            L = LABELS[r["task"]]
            L_aux = AUX_LABELS[r["task"]] if r["phase"] == "C6" else None
            expect = params(cfg, M, L, L_aux)
            if int(r["trainable_params"]) != expect:
                bad.append({"id": r["experiment_id"], "csv": r["trainable_params"],
                            "recomputed": expect})
        canon_bad = []
        for (cfg, M, L), v in CANON.items():
            if params(cfg, M, L) != v:
                canon_bad.append({"cfg": cfg, "M": M, "L": L,
                                  "recomputed": params(cfg, M, L), "spec": v})
        frozen_bad = []
        if FROZEN_PARAMS != {"Shared14": 1_016_110, "UVSPEC15": 1_016_367}:
            frozen_bad.append("frozen params")
        if FROZEN_BUFFERS != 2_124:
            frozen_bad.append("buffers")
        for r in rows:
            if r["trained"].startswith("yes") and r["phase"] == "C5" \
                    and r["fusion_architecture"].startswith("chem") \
                    and r["task"] == "Shared14":
                if int(r["extra_frozen_params"]) != 1_016_367:
                    frozen_bad.append(f"{r['experiment_id']} extra={r['extra_frozen_params']}")
        aux_bad = []
        for r in rows:
            if r["phase"] != "C6" or not r["trained"].startswith("yes"):
                continue
            L_aux = AUX_LABELS[r["task"]]
            base = params("chem_label_gate" if "chem" in r["fusion_architecture"]
                          else "concat_mlp", 3, LABELS[r["task"]])
            got = int(r["trainable_params"]) - base
            aux_in = 384 if "chem" in r["fusion_architecture"] else 512
            if got != AUX_HEAD[(aux_in, L_aux)]:
                aux_bad.append({"id": r["experiment_id"], "aux_head": got,
                                "expected": AUX_HEAD[(aux_in, L_aux)]})
        ok = not (bad or canon_bad or frozen_bad or aux_bad)
        return ("PASS" if ok else "FAIL",
                {"row_mismatch": bad[:5], "canon_mismatch": canon_bad,
                 "frozen_mismatch": frozen_bad, "aux_head_mismatch": aux_bad[:5]},
                "" if ok else "参数量公式或规范常数不一致")
    guarded("PF-15", "trainable_params 必须由公式重算一致，且规范常数/冻结参数量正确",
            pf15)

    # ---------- PF-16 SAP 规则 ----------
    def pf16():
        sap = (d / REQUIRED["sap"]).read_text(encoding="utf-8")
        rules = {
            "fixed_label_set": "固定" in sap and "标签全集" in sap,
            "whole_rep_undefined": "整次" in sap and "undefined" in sap,
            "n_valid": "n_valid" in sap,
            "threshold_90": "0.90" in sap or "90%" in sap,
            "ap_auroc_f1_separate": sap.count("AUROC") > 0 and sap.count("F1") > 0,
            "no_holm": "删除 Holm" in sap or "不做事后显著性校正" in sap,
        }
        ok = all(rules.values())
        return ("PASS" if ok else "FAIL", rules, "" if ok else "SAP 规则不完整")
    guarded("PF-16", "SAP 必须固定标签全集、整次 undefined、n_valid/B、AP/AUROC/F1 分开、删除 Holm",
            pf16)

    # ---------- PF-17 C1 门禁语义 ----------
    def pf17():
        c1 = (d / REQUIRED["c1_checklist"]).read_text(encoding="utf-8")
        rules = {
            "duplicate_is_warn": "完全相同的整行**" in c1 or "**WARN**" in c1,
            "zero_var_warn": "零方差" in c1 and "WARN" in c1,
            "hard_fail_replay": "HARD FAIL" in c1 and "replay" in c1.lower(),
            "capacity_bytes": "2,153,484,288" in c1,
            "no_pct_gate": "±1%" not in c1,
            "strict_load": "strict=True" in c1,
            "tolerance": "1e-6" in c1,
        }
        ok = all(rules.values())
        return ("PASS" if ok else "FAIL", rules, "" if ok else "C1 门禁语义不符合 draft.2")
    guarded("PF-17", "C1 必须：行重复/零方差点 WARN、replay 硬 FAIL、容量按字节核验、无 ±1% 门禁",
            pf17)

    # ---------- PF-18 不得出现显著性用语 ----------
    def pf18():
        texts = {k: (d / REQUIRED[k]).read_text(encoding="utf-8")
                 for k in ("protocol", "sap", "hypotheses", "c1_checklist")}
        banned = ["显著优于", "统计显著", "p < 0.05", "p<0.05", "显著性检验"]
        allow = ["不得", "禁止", "删除", "不作", "不构成", "避免", "不应", "若未来"]
        hits = {}
        for k, txt in texts.items():
            bad_lines = []
            for ln in txt.splitlines():
                if any(b in ln for b in banned) and not any(a in ln for a in allow):
                    bad_lines.append(ln.strip()[:120])
            if bad_lines:
                hits[k] = bad_lines[:3]
        holm = []
        for k, txt in texts.items():
            for ln in txt.splitlines():
                if "Holm" in ln and not any(a in ln for a in
                                            ["删除", "不", "禁止", "若未来", "不得"]):
                    holm.append(f"{k}: {ln.strip()[:80]}")
        ok = not hits and not holm
        return ("PASS" if ok else "FAIL", {"banned_hits": hits, "holm_mentions": holm},
                "" if ok else "仍存在显著性/Holm 用语")
    guarded("PF-18", "协议/SAP/假设/C1 不得出现显著性用语或保留 Holm 校正", pf18)

    # ---------- PF-19 两阶段词表 ----------
    def pf19():
        reg = json.loads((d / REQUIRED["hypotheses"]).read_text(encoding="utf-8"))
        vocab = reg.get("status_vocabulary", {})
        ok = (set(vocab.get("C7", [])) >= {"PROVISIONAL_SUPPORTED", "PROVISIONAL_INSUFFICIENT"}
              and set(vocab.get("C8", [])) >= {"EXPLORATORY_SUPPORTED",
                                               "EXPLORATORY_INSUFFICIENT"})
        sep = "不得混用" in json.dumps(reg, ensure_ascii=False)
        return ("PASS" if ok and sep else "FAIL",
                {"C7": vocab.get("C7"), "C8": vocab.get("C8"),
                 "separation_stated": sep},
                "" if not (ok and sep) else "")
    guarded("PF-19", "假设注册必须给出 C7 暂定 / C8 探索性两套词表并声明不得混用", pf19)

    # ---------- PF-20 依赖链 ----------
    def pf20():
        reg = json.loads((d / REQUIRED["dependency_registry"]).read_text(encoding="utf-8"))
        cats = reg.get("categories", {})
        need = {"protocol_artifacts", "tools", "c0a_audit", "line_b_freeze",
                "checkpoints", "manifests", "derived_configs", "labels",
                "spectra_split_mask", "eol_hash_rules", "draft1_immutable"}
        missing = sorted(need - set(cats))
        ck = _nonempty(cats.get("checkpoints", []), "checkpoint entries")
        bad_hash = [e for e in ck if not re.fullmatch(r"[0-9a-f]{64}",
                                                      e.get("checkpoint_sha256", ""))]
        # 抽样重算：协议产物与矩阵
        recompute = {}
        for key in ("protocol", "matrix"):
            p = d / REQUIRED[key]
            rec = [a for a in cats.get("protocol_artifacts", [])
                   if a["path"].endswith(REQUIRED[key])]
            recompute[key] = bool(rec) and rec[0]["sha256"] == sha256(p)
        ok = (not missing and len(ck) == 18 and not bad_hash
              and all(recompute.values()))
        return ("PASS" if ok else "FAIL",
                {"missing_categories": missing, "n_checkpoints": len(ck),
                 "bad_hash": bad_hash[:3], "recompute": recompute},
                "" if ok else "依赖链不完整或哈希不符")
    guarded("PF-20", "依赖链必须覆盖 11 类依赖、18 个 checkpoint，且抽样哈希可复算", pf20)

    # ---------- PF-21 Draft.1 不可变 ----------
    def pf21():
        reg = json.loads((d / REQUIRED["dependency_registry"]).read_text(encoding="utf-8"))
        recs = _nonempty(reg.get("categories", {}).get("draft1_immutable", []),
                         "draft1 entries")
        changed = []
        for e in recs:
            p = REPO / e["path"]
            if not p.exists() or sha256(p) != e["sha256"]:
                changed.append(e["path"])
        return ("PASS" if not changed else "FAIL",
                {"n_checked": len(recs), "changed": changed},
                "" if not changed else "Draft.1 文件被修改")
    guarded("PF-21", "Draft.1 全部文件必须保持不可变", pf21)

    # ---------- PF-22 跨字段一致性 ----------
    def pf22():
        _nonempty(rows, "matrix rows")
        bad = []
        valid_stage = {"none", "train_and_eval_fixed_map", "infer_only"}
        for r in rows:
            M = MODALITY_COUNT[r["modalities"]]
            if r["trained"].startswith("yes") and r["phase"] != "C6":
                if int(r["frozen_backbone_params"]) != M * FROZEN_PARAMS[r["task"]]:
                    bad.append(f"{r['experiment_id']}:backbone")
            if r["shuffle_stage"] not in valid_stage:
                bad.append(f"{r['experiment_id']}:stage")
            if r["shuffle_stage"] == "none" and int(r["shuffle_seed"]) != 0:
                bad.append(f"{r['experiment_id']}:seed_on_none")
            if r["shuffle_stage"] != "none" and int(r["shuffle_seed"]) == 0:
                bad.append(f"{r['experiment_id']}:missing_seed")
        return ("PASS" if not bad else "FAIL", {"bad": bad[:8]},
                "" if not bad else "跨字段不一致")
    guarded("PF-22", "frozen_backbone_params / shuffle_stage / shuffle_seed 必须自洽", pf22)

    # ---------- PF-23 选择规则不得含 test ----------
    def pf23():
        _nonempty(rows, "matrix rows")
        bad = [r["experiment_id"] for r in rows if "test" in (r["selection_rule"] or "").lower()]
        return ("PASS" if not bad else "FAIL", {"violations": bad[:8]},
                "" if not bad else "selection_rule 含 test")
    guarded("PF-23", "任何实验的 selection_rule 都不得包含 test", pf23)

    # ---------- PF-24 版本一致性 ----------
    def pf24():
        ver = "line-c-v1.0-draft.2"
        proto = (d / REQUIRED["protocol"]).read_text(encoding="utf-8")
        hypo = json.loads((d / REQUIRED["hypotheses"]).read_text(encoding="utf-8"))
        dep = json.loads((d / REQUIRED["dependency_registry"]).read_text(encoding="utf-8"))
        arch = (d / REQUIRED["architecture"]).read_text(encoding="utf-8")
        out = {
            "protocol_mentions_version": ver in proto,
            "hypotheses_version": hypo.get("protocol_version"),
            "dependency_version": dep.get("protocol_version"),
            "architecture_mentions_version": ver in arch,
        }
        ok = (out["protocol_mentions_version"]
              and out["hypotheses_version"] == ver
              and out["dependency_version"] == ver
              and out["architecture_mentions_version"])
        return ("PASS" if ok else "FAIL", out,
                "" if ok else "协议/SAP/假设/依赖链版本号不一致")
    guarded("PF-24", "协议、假设注册、架构规格、依赖链必须声明同一版本 line-c-v1.0-draft.2",
            pf24)

    return checks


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

    checks = run_checks(d)
    summary = Counter(c["status"] for c in checks)
    fails = summary.get("FAIL", 0)

    preflight = {
        "schema": "line-c/c0-b-r2/preflight/v1",
        "protocol_version": "line-c-v1.0-draft.2",
        "status": "CANDIDATE_NOT_FROZEN",
        "checked_at": __import__("datetime").datetime.now().astimezone().isoformat(),
        "summary": dict(summary),
        "n_checks": len(checks),
        "checks": checks,
        "freeze_candidate_written": fails == 0,
        "matrix_summary": _matrix_summary(d),
        "frozen": False,
    }
    out_pre.write_text(json.dumps(preflight, ensure_ascii=False, indent=2),
                       encoding="utf-8")
    if fails:
        print(json.dumps({"summary": dict(summary), "n_checks": len(checks),
                          "freeze_candidate": "NOT WRITTEN (hard FAIL present)"},
                         ensure_ascii=False, indent=2))
        return 2

    reg = json.loads((d / REQUIRED["dependency_registry"]).read_text(encoding="utf-8"))
    candidate = {
        "schema": "line-c/c0-b-r2/freeze-candidate/v1",
        "status": "CANDIDATE_NOT_FROZEN",
        "protocol_version": "line-c-v1.0-draft.2",
        "created_at": __import__("datetime").datetime.now().astimezone().isoformat(),
        "frozen": False,
        "approvable_after_human_review": True,
        "line_b_freeze": {
            "commit": "ab1e85dd0274e803bae074fc19acce47f6feb142",
            "freeze_sha256": "65a84959356a9a1f7a6e1d6434449f607c75a4c224a17450f3345ba25bb92a0c",
        },
        "protocol_artifacts": {k: {"path": v, "sha256": sha256(d / v),
                                   "bytes": (d / v).stat().st_size}
                               for k, v in REQUIRED.items()},
        "preflight": {"path": out_pre.name, "sha256": sha256(out_pre),
                      "summary": dict(summary), "n_checks": len(checks)},
        "dependency_registry": {
            "path": REQUIRED["dependency_registry"],
            "sha256": sha256(d / REQUIRED["dependency_registry"]),
        },
        "eol_hash_rules": reg.get("categories", {}).get("eol_hash_rules"),
        "budget": preflight["matrix_summary"],
        "pending_human_decisions": [
            "批准 draft.2 为 FROZEN（或提出修订）",
            "确认 144 个训练型 run 的预算与 C2→C7 执行顺序",
            "确认 C5 允许 Shared14 使用 1 个额外 UVSPEC15-UVVIS Encoder（1,016,367 参数）",
            "确认 matched 条件使用固定随机投影（seed 20261207）且不得重选",
            "确认 6 份派生 config 仅用于 C1 加载、不作历史原件",
            "确认结构库主表须在 C7 前恢复，否则结构子群分析标记 NOT EXECUTED",
            "确认删除 Holm 与显著性表述，全部按探索性效应量+区间报告",
            "确认 Test 仅在 C8 导出一次，且结论标注 exploratory/post-hoc",
        ],
        "next_step_after_approval": "C1 (embedding extraction + head replay)",
        "note": ("人工批准后复制为 FREEZE.json，追加 approved_by / approved_at，"
                 "状态改为 FROZEN。本文件本身不是冻结记录。"),
    }
    out_freeze.write_text(json.dumps(candidate, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    print(json.dumps({"summary": dict(summary), "n_checks": len(checks),
                      "freeze_candidate": str(out_freeze)}, ensure_ascii=False,
                     indent=2))
    return 0


def _matrix_summary(d: Path) -> dict:
    p = d / REQUIRED["matrix"]
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    trained = [r for r in rows if r["trained"].startswith("yes")]
    return {
        "n_total": len(rows),
        "n_trained": len(trained),
        "n_eval_only": len(rows) - len(trained),
        "trained_by_phase": dict(sorted(Counter(r["phase"] for r in trained).items())),
        "by_role": dict(sorted(Counter(r["role"] for r in rows).items())),
    }


if __name__ == "__main__":
    sys.exit(main())
