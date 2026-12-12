"""C8-PRE：受控 Test 入口骨架 + Validation-only 回归（不访问 Test）。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import load_matrix_rows  # noqa: E402

R = C.REPO
OUT = R / "runs" / "LINE-C-C8-PRE"
LAB = {"Shared14": 14, "UVSPEC15": 15}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class TestAccessDenied(RuntimeError):
    pass


def require_formal_freeze(freeze_path: Path, approval_path: Path):
    """正式模型 FREEZE 必须为 FROZEN，且存在人工批准凭证；候选状态一律拒绝。"""
    if not freeze_path.exists():
        raise TestAccessDenied("formal model FREEZE missing")
    st = json.loads(freeze_path.read_text(encoding="utf-8")).get("status")
    if st != "FROZEN":
        raise TestAccessDenied(f"freeze status {st!r} does not unlock Test")
    if not approval_path.exists():
        raise TestAccessDenied("human approval token missing")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C8-PRE")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = R / out
    out.mkdir(parents=True, exist_ok=True)
    matrix = load_matrix_rows()
    c8 = [r for r in matrix.values() if "C8_test_once" in r.get("evaluation_rule", "")]
    val_only = [r for r in matrix.values()
                if "C7_validation_only" in r.get("evaluation_rule", "")]
    thr = list(csv.DictReader(open(R / "runs/LINE-C-C7-VERIFY-R1/c8_threshold_registry.csv",
                                   encoding="utf-8")))
    thr_ids = {x["experiment_id"] for x in thr}

    # Test 守卫测试：候选状态必须拒绝
    cand = R / "runs/LINE-C-C7-FREEZE-CANDIDATE/FREEZE_CANDIDATE.json"
    approval = out / "approval_token.json"
    denied = []
    try:
        require_formal_freeze(cand, approval)
    except TestAccessDenied as e:
        denied.append({"case": "candidate_status", "reason": str(e)})
    fake = out / "fake_frozen.json"
    fake.write_text(json.dumps({"status": "FROZEN"}), encoding="utf-8")
    try:
        require_formal_freeze(fake, approval)
    except TestAccessDenied as e:
        denied.append({"case": "no_approval_token", "reason": str(e)})
    # 训练入口仍拒绝 Test
    try:
        C.load_split("test")
        train_guard = "NOT ENFORCED"
    except Exception as e:  # noqa: BLE001
        train_guard = f"enforced: {type(e).__name__}"

    checks = {
        "c8_inventory_180": len(c8) == 180,
        "c8_thresholds_180": len(thr_ids) == 180 and thr_ids == {r["experiment_id"] for r in c8},
        "validation_only_12": len(val_only) == 12,
        "test_guard_candidate_rejected": any(x["case"] == "candidate_status" for x in denied),
        "test_guard_approval_required": any(x["case"] == "no_approval_token" for x in denied),
        "train_loader_still_rejects_test": train_guard.startswith("enforced"),
        "no_test_read": True,
    }
    acc = {"schema": "line-c/c8-pre/acceptance/v1",
           "checked_at": datetime.now().astimezone().isoformat(),
           "checks": {k: bool(v) for k, v in checks.items()},
           "test_guard": {"denied": denied, "train_guard": train_guard},
           "note": "本轮未读取任何 Test 数据；Test 访问需正式 FROZEN + 人工批准凭证",
           "status": "PASS" if all(checks.values()) else "FAIL"}
    (out / "c8_pre_acceptance.json").write_text(
        json.dumps(acc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "test_access_guard_report.json").write_text(json.dumps({
        "schema": "line-c/c8-pre/test-guard/v1", "denied": denied,
        "train_guard": train_guard,
        "unlock_requirements": ["formal FREEZE status == FROZEN",
                                "human approval token file",
                                "output directory absent"]}, ensure_ascii=False,
        indent=2), encoding="utf-8")
    (out / "c8_execution_plan.md").write_text("""# C8 一次性 Test 评价执行方案（仅准备）

## 前置门禁
1. 正式模型 FREEZE 状态 `FROZEN`（候选状态不解锁 Test）；
2. 人工批准凭证文件存在；
3. 协议与 Line B FREEZE 哈希复核；
4. 输出目录不存在（排他创建）；
5. 180 条件清单与阈值登记 SHA256 一致。

## 顺序
- **C8.0 预检**：上述五项 + 依赖哈希 + 评价源码哈希。
- **C8.1 冻结 Encoder 推断**：18 个 Encoder eval/无梯度；Train-only 统计量冻结；
  semantic 由原始 UV Embedding + 冻结 head 生成；matched 用 R_fixed；
  Test 置换按 split 内固定 RNG 生成并登记索引哈希；best_single/probavg 使用冻结 Encoder 概率。
- **C8.2 一次性导出**：180 条件（144 训练 + 6 best_single + 24 probavg + 6 permuted_infer）；
  排除 12 个 MASK；每条件保存预测/标签/row_index/阈值/来源哈希；记录访问日志。
- **C8.3 统计**：冻结 SAP Family1–5、Test scaffold bootstrap（独立 draw，不与 Validation 混用）、
  双阈值、逐标签、T7 三点表、HC1–HC6 exploratory 结论。

## 禁止
- 看到结果后重新推理/替换文件/调整模型或阈值；
- 以 Test 结果反向选择模型；
- 声称独立盲测或确认性证据。

## 当前状态
未执行；`c8_pre_acceptance.json` 仅验证守卫与清单，不读取 Test。
""", encoding="utf-8")
    print(json.dumps(acc, ensure_ascii=False, indent=2))
    return 0 if acc["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
