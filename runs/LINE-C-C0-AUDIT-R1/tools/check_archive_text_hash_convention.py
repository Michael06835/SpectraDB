"""C0-A R1 附录：归档文本资产的 hash 口径核查（只读）。

背景：Line B FREEZE.json 对不同类型的文本资产使用了**不同的 EOL 口径**：
  - 54 个 prediction/threshold/calibration side-car：记录的是 LF（git blob）哈希；
  - B0 protocol draft：记录的是 CRLF（工作区 checkout）哈希。
本脚本对每个登记文本资产同时计算 LF 与 CRLF 两种字节序列的 SHA256，
判定 FREEZE 记录对应哪一种，从而避免"按单一口径校验"造成误报。

用法（仓库根目录）：
    python runs/LINE-C-C0-AUDIT-R1/tools/check_archive_text_hash_convention.py \
        --out runs/LINE-C-C0-AUDIT-R1/archive_text_hash_convention.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ARCHIVE = "archive/line-b-2026-11-20"


def blob(path: str) -> bytes:
    p = subprocess.run(["git", "show", f"{ARCHIVE}:{path}"], cwd=str(REPO),
                       capture_output=True)
    if p.returncode != 0:
        raise SystemExit(f"git show failed: {path}")
    return p.stdout


def variants(data: bytes) -> dict:
    lf = data.replace(b"\r\n", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")
    return {"lf": hashlib.sha256(lf).hexdigest(),
            "crlf": hashlib.sha256(crlf).hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO / out
    if out.exists():
        raise SystemExit(f"refusing to overwrite: {out}")

    freeze = json.loads(blob("runs/LINE-B-MANIFESTS/FREEZE.json")
                        .decode("utf-8-sig"))

    entries = []
    # 1) protocol
    p = "docs/experiments/line_b_protocol_draft.md"
    v = variants(blob(p))
    entries.append({
        "kind": "protocol", "path": p,
        "freeze_recorded_sha256": freeze.get("protocol_sha256"),
        "lf_sha256": v["lf"], "crlf_sha256": v["crlf"],
        "freeze_matches": ("lf" if freeze.get("protocol_sha256") == v["lf"] else
                           "crlf" if freeze.get("protocol_sha256") == v["crlf"] else
                           "neither"),
    })

    # 2) 54 个模型文本 side-car
    kinds = ("prediction_manifest", "threshold", "calibration_manifest")
    counts = {k: {"lf": 0, "crlf": 0, "neither": 0} for k in kinds}
    for m in freeze["models"]:
        for k in kinds:
            e = m[k]
            vv = variants(blob(e["path"]))
            which = ("lf" if e["sha256"] == vv["lf"] else
                     "crlf" if e["sha256"] == vv["crlf"] else "neither")
            counts[k][which] += 1
            entries.append({"kind": k, "path": e["path"],
                            "freeze_recorded_sha256": e["sha256"],
                            "lf_sha256": vv["lf"], "crlf_sha256": vv["crlf"],
                            "freeze_matches": which})

    summary = {
        "schema": "line-c/c0-a-r1/archive-text-hash-convention/v1",
        "archive": ARCHIVE,
        "note": ("FREEZE 记录的是工作区文件字节（CRLF）或 git blob 字节（LF），"
                 "两者内容等价；校验必须按文件类别使用对应口径，或统一做 EOL 归一化。"),
        "protocol": entries[0],
        "model_sidecars": counts,
        "n_sidecars": sum(v for d in counts.values() for v in d.values()),
        "entries": entries,
    }
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"protocol": summary["protocol"]["freeze_matches"],
                      "model_sidecars": counts,
                      "n_entries": len(entries)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
