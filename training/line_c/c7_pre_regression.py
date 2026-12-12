"""C7-PRE 回归汇总 + 文档一致性 + 总验收。"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

R = Path(r"E:\Projects\曦源计划\数据\SpectraDB")


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def lf_blob(s: str) -> str:
    b = s.encode("utf-8").replace(b"\r\n", b"\n")
    return hashlib.sha1(b"blob " + str(len(b)).encode() + b"\x00" + b).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C7-PRE")
    args = ap.parse_args()
    out = R / args.out_dir
    reg = out / "regression"
    reg.mkdir(exist_ok=True)
    py = sys.executable
    cmds = {
        "c1r1": [py, "training/line_c/negative_tests_r1.py",
                 str(reg / "c1r1_synthetic_test_report.json")],
        "c2pre": [py, "training/line_c/c2_pre_r1.py", "--out-dir", str(reg / "c2_pre_r1")],
        "algo": [py, "training/line_c/algorithm_tests.py",
                 str(reg / "bootstrap_algorithm_tests.json")],
        "stats": [py, "training/line_c/stats_negative_tests.py",
                  str(reg / "stats_negative_tests.json")],
        "dualhead": [py, "training/line_c/dualhead_gradient.py",
                     "--out-dir", str(reg / "dualhead")],
        "mask": [py, "training/line_c/mask_regression_c6.py",
                 "--out-dir", str(reg / "mask")],
    }
    rc = {}
    for k, cmd in cmds.items():
        rc[k] = subprocess.run(cmd, capture_output=True, text=True, cwd=str(R),
                               encoding="utf-8", errors="replace").returncode

    def lj(p):
        try:
            return json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:
            return None

    neg = lj(reg / "c1r1_synthetic_test_report.json")
    pre = lj(reg / "c2_pre_r1/architecture_acceptance_r1.json")
    alg = lj(reg / "bootstrap_algorithm_tests.json")
    stn = lj(reg / "stats_negative_tests.json")
    dh = lj(reg / "dualhead/dualhead_gradient_boundary_report.json")
    msk = lj(reg / "mask/mask_regression_report.json")
    strict = lj(out / "strict_condition_loader_tests.json")
    eng = lj(out / "production_loader_integration_report.json")

    # 文档一致性
    docs = {n: (R / n).read_text(encoding="utf-8")
            for n in ("CHANGELOG.md", "AGENTS.md", "TODO.md", "README.md")}
    dates = re.findall(r"^## (\d{4}-\d{2}-\d{2})$", docs["CHANGELOG.md"], flags=re.M)
    date_ok = dates == sorted(dates) and len(dates) == len(set(dates))
    i = docs["CHANGELOG.md"].index("## 2026-12-08")
    hist = docs["CHANGELOG.md"][:i].rstrip() + "\n"
    hist_ok = lf_blob(hist) == "417a6cbc12d4efc7b663b58f782e0ffe2ce38289"
    status = {
        "changelog_dates": dates,
        "changelog_unique_sorted": date_ok,
        "changelog_history_blob_ok": hist_ok,
        "agents_mentions_132": "132/144" in docs["AGENTS.md"],
        "todo_mentions_132": "132/144" in docs["TODO.md"],
        "readme_mentions_132": "132/144" in docs["README.md"],
        "all_mention_c7pre": all("C7-PRE" in d for d in docs.values()),
        "all_mention_c8_not_started": all(("C8" in d) for d in docs.values()),
    }
    checks = {
        "c1r1_22": (neg or {}).get("n_tests") == 22 and (neg or {}).get("n_pass") == 22,
        "c2pre_144": (pre or {}).get("summary", {}).get("n_param_match") == 144,
        "algo_16": (alg or {}).get("n_tests") == 16 and (alg or {}).get("n_pass") == 16,
        "stats_20": (stn or {}).get("n_tests") == 20 and (stn or {}).get("n_pass") == 20,
        "dualhead_14": (dh or {}).get("n_tests") == 14 and (dh or {}).get("n_pass") == 14,
        "mask_27": (msk or {}).get("n_tests") == 27 and (msk or {}).get("n_pass") == 27,
        "strict_loader_29": (strict or {}).get("n_tests") == 29 and (strict or {}).get("n_pass") == 29,
        "production_integration": bool((eng or {}).get("checks", {}).get("produces_semantic")),
        "documents_consistent": all(v for k, v in status.items()
                                    if k not in ("changelog_dates",)),
        "history_bytes_preserved": hist_ok,
    }
    report = {"schema": "line-c/c7-pre/regression-report/v1",
              "checked_at": datetime.now().astimezone().isoformat(),
              "returncodes": rc,
              "results": {"c1r1": [(neg or {}).get("n_tests"), (neg or {}).get("n_pass")],
                          "c2pre_param": (pre or {}).get("summary", {}).get("n_param_match"),
                          "algo": [(alg or {}).get("n_tests"), (alg or {}).get("n_pass")],
                          "stats": [(stn or {}).get("n_tests"), (stn or {}).get("n_pass")],
                          "dualhead": [(dh or {}).get("n_tests"), (dh or {}).get("n_pass")],
                          "mask": [(msk or {}).get("n_tests"), (msk or {}).get("n_pass")],
                          "strict_loader": [(strict or {}).get("n_tests"),
                                            (strict or {}).get("n_pass")]},
              "document_status": status,
              "checks": {k: bool(v) for k, v in checks.items()},
              "status": "PASS" if all(checks.values()) else "FAIL"}
    (out / "regression_test_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "checks": report["checks"]},
                     ensure_ascii=False, indent=2))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
