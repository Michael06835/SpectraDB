"""Line C · C0-B-R2：预检的合成负向测试（CPU，无需 GPU/数据/模型）。

对协议目录的临时副本注入 10 类缺陷，断言预检必须给出 FAIL，且任一 FAIL 时
不得生成 FREEZE_CANDIDATE.json。

输出：negative_test_results.json（写前断言不存在）。
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[2]

from protocol_preflight import run_checks  # noqa: E402

COPY_IGNORE = shutil.ignore_patterns("protocol_preflight.json", "FREEZE_CANDIDATE.json",
                                     "negative_test_results.json", "__pycache__")


def clone(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst, ignore=COPY_IGNORE)
    return dst


def read_rows(p: Path) -> tuple[list[dict], list[str]]:
    with open(p, encoding="utf-8") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
        return rows, list(rd.fieldnames or [])


def write_rows(p: Path, rows: list[dict], fields: list[str]) -> None:
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def fails_of(d: Path) -> tuple[list[str], dict]:
    checks = run_checks(d)
    fails = [c["id"] for c in checks if c["status"] == "FAIL"]
    return fails, {c["id"]: c for c in checks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    src = Path(args.dir)
    if not src.is_absolute():
        src = REPO / src
    out = src / "negative_test_results.json"
    if out.exists():
        raise SystemExit(f"refusing to overwrite: {out}")

    results = []
    tmp = Path(tempfile.mkdtemp(prefix="c0b_r2_neg_"))

    def case(name: str, expect: str, mutate):
        d = clone(src, tmp / name)
        mutate(d)
        fails, by_id = fails_of(d)
        observed = by_id.get(expect, {}).get("status")
        results.append({
            "test": name,
            "expected_fail_check": expect,
            "expected_status": "FAIL",
            "observed_status": observed,
            "all_fails": fails,
            "pass": observed == "FAIL",
        })
        return d

    # 1) 空矩阵
    def m_empty(d):
        p = d / "experiment_matrix.csv"
        rows, fields = read_rows(p)
        write_rows(p, [], fields)
    case("empty_matrix", "PF-02", m_empty)

    # 2) 缺一个 task×seed 组合
    def m_missing_combo(d):
        p = d / "experiment_matrix.csv"
        rows, fields = read_rows(p)
        target = next(r for r in rows if r["fusion_architecture"] == "chem_label_gate"
                      and r["task"] == "Shared14" and r["seed"] == "123")
        rows = [r for r in rows if r["experiment_id"] != target["experiment_id"]]
        write_rows(p, rows, fields)
    case("missing_task_seed_combo", "PF-05", m_missing_combo)

    # 3) matched 使用与 chem 相同的条件
    def m_same_condition(d):
        p = d / "experiment_matrix.csv"
        rows, fields = read_rows(p)
        for r in rows:
            if r["fusion_architecture"] == "chem_label_gate_matched":
                r["aux_semantic_source"] = "uvspec15_head_probs"
                r["aux_feature_transform"] = "sigmoid_of_frozen_15label_head"
        write_rows(p, rows, fields)
    case("matched_equals_chem_condition", "PF-11", m_same_condition)

    # 4) 辅助任务 = 主任务
    def m_same_task(d):
        p = d / "experiment_matrix.csv"
        rows, fields = read_rows(p)
        for r in rows:
            if r["phase"] == "C6":
                r["aux_task"] = r["task"].lower()
        write_rows(p, rows, fields)
    case("aux_task_equals_main", "PF-12", m_same_task)

    # 5) 删除 λ=0 对照
    def m_no_lambda0(d):
        p = d / "experiment_matrix.csv"
        rows, fields = read_rows(p)
        rows = [r for r in rows if not (r["phase"] == "C6"
                                        and float(r["aux_lambda"]) == 0.0)]
        write_rows(p, rows, fields)
    case("missing_lambda0_control", "PF-12", m_no_lambda0)

    # 6) 篡改参数量
    def m_tamper_params(d):
        p = d / "experiment_matrix.csv"
        rows, fields = read_rows(p)
        for r in rows:
            if r["fusion_architecture"] == "chem_label_gate" and r["task"] == "Shared14":
                r["trainable_params"] = str(int(r["trainable_params"]) + 1)
                break
        write_rows(p, rows, fields)
    case("tampered_trainable_params", "PF-15", m_tamper_params)

    # 7) 重复 ID
    def m_dup_id(d):
        p = d / "experiment_matrix.csv"
        rows, fields = read_rows(p)
        rows[1]["experiment_id"] = rows[0]["experiment_id"]
        write_rows(p, rows, fields)
    case("duplicate_experiment_id", "PF-02", m_dup_id)

    # 8) 删除 HC6 双模态对照
    def m_no_2m(d):
        p = d / "experiment_matrix.csv"
        rows, fields = read_rows(p)
        rows = [r for r in rows if r["fusion_architecture"] != "label_gate_2m"]
        write_rows(p, rows, fields)
    case("missing_hc6_bimodal", "PF-13", m_no_2m)

    # 9) 篡改协议文本（依赖链哈希失配）
    def m_tamper_protocol(d):
        p = d / "line_c_protocol_v1.0_DRAFT.md"
        p.write_text(p.read_text(encoding="utf-8") + "\n<!-- tampered -->\n",
                     encoding="utf-8")
    case("tampered_protocol_hash", "PF-20", m_tamper_protocol)

    # 10) 注入显著性用语
    def m_significance(d):
        p = d / "statistical_analysis_plan.md"
        p.write_text(p.read_text(encoding="utf-8") + "\n该差异统计显著。\n",
                     encoding="utf-8")
    case("injected_significance_language", "PF-18", m_significance)

    # 11) 存在 FAIL 时不得写出冻结候选（子进程真实执行）
    d11 = clone(src, tmp / "hard_fail_no_freeze")
    m_empty(d11)
    proc = subprocess.run([sys.executable, str(HERE / "protocol_preflight.py"),
                           "--dir", str(d11)], capture_output=True, text=True)
    wrote = (d11 / "FREEZE_CANDIDATE.json").exists()
    results.append({
        "test": "hard_fail_blocks_freeze_candidate",
        "expected": {"exit_code": 2, "freeze_candidate_written": False},
        "observed": {"exit_code": proc.returncode, "freeze_candidate_written": wrote},
        "pass": proc.returncode == 2 and not wrote,
    })

    # 12) 正常目录（对照）：全部 PASS 且会写冻结候选
    d12 = clone(src, tmp / "healthy")
    fails12, _ = fails_of(d12)
    results.append({
        "test": "healthy_control_no_fail",
        "expected_fail_check": None,
        "observed_status": "PASS" if not fails12 else "FAIL",
        "all_fails": fails12,
        "pass": not fails12,
    })

    report = {
        "schema": "line-c/c0-b-r2/negative-tests/v1",
        "n_tests": len(results),
        "n_pass": sum(1 for r in results if r["pass"]),
        "results": results,
    }
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps({"n_tests": report["n_tests"], "n_pass": report["n_pass"],
                      "failed": [r["test"] for r in results if not r["pass"]]},
                     ensure_ascii=False, indent=2))
    return 0 if report["n_pass"] == report["n_tests"] else 2


if __name__ == "__main__":
    sys.exit(main())
