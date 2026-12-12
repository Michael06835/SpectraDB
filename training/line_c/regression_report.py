"""C2-R1 回归测试汇总：负向测试、C2-pre-R1、算法测试、阈值测试。"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402

OUT = C.REPO / "runs" / "LINE-C-C2-VERIFY-R1"


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main():
    neg = load(C.REPO / "runs" / "LINE-C-C1-VERIFY-R1" / "synthetic_test_report_r1.json")
    pre = load(C.REPO / "runs" / "LINE-C-C2-PRE-R1" / "architecture_acceptance_r1.json")
    algo = load(OUT / "bootstrap_algorithm_tests.json")

    # 拆分阈值测试
    thr = {"schema": "line-c/c2-r1/threshold-algorithm-tests/v1",
           "tolerance": algo["tolerance"] if algo else None,
           "results": [r for r in (algo or {}).get("results", [])
                       if r["test"].startswith("threshold_")]}
    thr["n_tests"] = len(thr["results"])
    thr["n_pass"] = sum(1 for r in thr["results"] if r["pass"])
    p_thr = OUT / "threshold_algorithm_tests.json"
    C.ensure_absent(p_thr)
    p_thr.write_text(json.dumps(thr, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "schema": "line-c/c2-r1/regression-tests/v1",
        "checked_at": datetime.now().astimezone().isoformat(),
        "negative_tests_c1r1": {
            "n_tests": (neg or {}).get("n_tests"),
            "n_pass": (neg or {}).get("n_pass"),
            "forced_fix": ("测试脚本仍使用大写键 item['features']['IR']，与 Dataset 的 "
                           "小写模态键不一致；已改为 'ir' 并完整重跑"),
        },
        "c2_pre_r1": {
            "status": (pre or {}).get("summary", {}).get("status"),
            "n_rows": (pre or {}).get("summary", {}).get("n_rows"),
            "n_param_match": (pre or {}).get("summary", {}).get("n_param_match"),
            "n_mask_ok": (pre or {}).get("summary", {}).get("n_mask_ok"),
            "n_grad_ok": (pre or {}).get("summary", {}).get("n_grad_ok"),
        },
        "algorithm_tests": {"n_tests": (algo or {}).get("n_tests"),
                            "n_pass": (algo or {}).get("n_pass")},
        "threshold_tests": {"n_tests": thr["n_tests"], "n_pass": thr["n_pass"]},
        "code_hashes": {
            f: C.sha256_file(C.REPO / f) for f in [
                "training/line_c/bootstrap_ap.py", "training/line_c/metrics.py",
                "training/line_c/negative_tests_r1.py",
                "training/line_c/c2_pre_r1.py", "training/line_c/algorithm_tests.py",
                "training/line_c/c2_r1_pipeline.py"]},
    }
    def ok(n_t, n_p):
        return isinstance(n_t, int) and n_t > 0 and n_t == n_p
    all_ok = (ok(report["negative_tests_c1r1"]["n_tests"],
                 report["negative_tests_c1r1"]["n_pass"])
              and report["c2_pre_r1"]["status"] == "PASS"
              and ok(report["algorithm_tests"]["n_tests"],
                     report["algorithm_tests"]["n_pass"])
              and ok(report["threshold_tests"]["n_tests"],
                     report["threshold_tests"]["n_pass"]))
    report["status"] = "PASS" if all_ok else "FAIL"
    p = OUT / "regression_test_report.json"
    C.ensure_absent(p)
    p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if all_ok else 2


if __name__ == "__main__":
    sys.exit(main())
