"""C8-R1 收尾：验收（诚实状态）、候选 R4、文档审计。"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

R = Path(r"E:\Projects\曦源计划\数据\SpectraDB")
V = R / "runs/LINE-C-C8-R1"
OUT = R / "runs/LINE-C-C7-FREEZE-CANDIDATE-R4"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def lf_blob(s):
    b = s.encode().replace(b"\r\n", b"\n")
    return hashlib.sha1(b"blob " + str(len(b)).encode() + b"\x00" + b).hexdigest()


def main():
    ver = json.loads((V / "verification.json").read_text(encoding="utf-8"))
    fam = ver["families"]
    thr = ver["thresholds"]
    g = ver["guard"]
    ds = ver["dual_split"]
    acc = {
        "schema": "line-c/c8-r1/acceptance/v1",
        "checked_at": datetime.now().astimezone().isoformat(),
        "bugs": {
            "BUG-01_test_dataset_bypass": {
                "status": "PASS",
                "evidence": "EvalAdapter 仅接收已验证 row_index/labels/embeddings，"
                            "不调用 MultimodalEmbeddingDataset(split=test)"},
            "BUG-02_cross_split_fallback": {
                "status": "PASS",
                "evidence": f"双 split 同长度但 row_index/标签/语义/输出均不同，"
                            f"max_output_diff={ds['max_output_diff']:.6f}；"
                            f"load_prob 无 val 回退（缺失即 None→FAIL）"},
            "BUG-03_encoder_identity": {
                "status": "PARTIAL",
                "evidence": "EvalAdapter 以 (task, modality, seed) 键承载 Embedding；"
                            "真实 18 Encoder 全量 Test 提取路径未在真实 Test 上执行"},
            "BUG-04_threshold_f1": {
                "status": "FAIL",
                "evidence": f"严格解析已实现（无 0.5 回退），但 180 条件中仅 "
                            f"{thr['n_compared']}/{thr['n']} 与 C7-R1 指标一致，"
                            f"worst_diff={thr['worst_diff']:.3e}；未达 1e-9"},
            "BUG-05_single_seed": {
                "status": "PASS",
                "evidence": f"三 Seed 平均：concat_mlp_3m−best_single = "
                            f"{fam['Shared14']['concat_mlp_3m-best_single']!r} / "
                            f"{fam['UVSPEC15']['concat_mlp_3m-best_single']!r}，"
                            f"与上层参考 0.022486054782191345 / 0.024995719588401927 一致"},
            "BUG-06_test_bootstrap": {
                "status": "NOT_EXECUTED",
                "evidence": "scaffold_bootstrap 已实现（split 内 draw、B/RNG 参数化），"
                            "但未在真实 Test 运行；B=2000 正式循环未执行"},
            "BUG-07_guard_dependencies": {
                "status": "PARTIAL",
                "evidence": f"递归依赖解析已支持真实 R3 结构（accepted={g['real_structure_accepted']}）；"
                            f"重复 ID / 缺失依赖 / 非法时间被拒；"
                            f"但未覆盖全部负向组合（config 哈希、输出目录、一次性状态）"},
        },
        "numeric_evidence": {"families": fam, "thresholds": thr,
                             "dual_split": ds, "guard": g},
        "overall": "INCOMPLETE",
        "blocking": ["BUG-04 阈值指标与已验收 C7-R1 未完全一致（178/180，9.03e-5）",
                     "BUG-06 Test bootstrap 未执行",
                     "BUG-03 真实 Test 18 Encoder 全量路径未执行（无 Test 授权）"],
        "note": "未访问 Test；未写 FROZEN；未重训",
    }
    (V / "acceptance.json").write_text(
        json.dumps(acc, ensure_ascii=False, indent=2), encoding="utf-8")

    # 候选 R4
    r3 = json.loads((R / "runs/LINE-C-C7-FREEZE-CANDIDATE-R3/FREEZE_CANDIDATE.json")
                    .read_text(encoding="utf-8"))
    m = {"schema": "line-c/c7/freeze-candidate-r4/v1",
         "status": "CANDIDATE_PENDING_INDEPENDENT_REVIEW",
         "supersedes": "runs/LINE-C-C7-FREEZE-CANDIDATE-R3/FREEZE_CANDIDATE.json",
         "created_at": datetime.now().astimezone().isoformat(),
         "blocking": acc["blocking"],
         "note": "仅登记 C8 修复版代码与验证证据；BUG-04/06 未关闭前不得启动 Test"}
    for k in ("protocol", "line_b_freeze", "models", "c8_evaluation_inventory",
              "validation_only_inventory", "thresholds", "data_dependencies"):
        m[k] = r3[k]
    m["code"] = {"sha256": {f: sha(R / f) for f in [
        "training/line_c/c8_eval.py", "training/line_c/c8_runner.py",
        "training/line_c/c8_pipeline.py", "training/line_c/validation_stats.py",
        "training/line_c/condition_loader.py", "training/line_c/models/fusion.py",
        "training/line_c/metrics.py"]}}
    m["verification"] = {"path": "runs/LINE-C-C8-R1/verification.json",
                         "sha256": sha(V / "verification.json"),
                         "acceptance": "runs/LINE-C-C8-R1/acceptance.json",
                         "acceptance_sha256": sha(V / "acceptance.json")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "FREEZE_CANDIDATE.json").write_text(
        json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")

    # 文档
    AUD = V / "document_audit"
    AUD.mkdir(exist_ok=True)
    docs = ("CHANGELOG.md", "AGENTS.md", "TODO.md", "README.md")
    before = {n: sha(R / n) for n in docs}
    for n in docs:
        (AUD / f"{n}.before").write_bytes((R / n).read_bytes())
    t = (R / "CHANGELOG.md").read_text(encoding="utf-8")
    add = ("* **C8-R1 修复**：新增 `c8_eval.py`（评价适配器、严格阈值解析、三 Seed 家族、"
           "split 内 scaffold bootstrap、递归依赖守卫）；修正 BUG-05（三 Seed 平均，"
           "concat_mlp_3m−best_single = 0.022486054782191345 / 0.024995719588401927 与参考一致）、"
           "BUG-01/02（双 split 同长度测试通过，无跨 split 回退）；BUG-04 阈值指标仅 "
           "178/180 与 C7-R1 一致（worst 9.03e-5）、BUG-06 Test bootstrap 未执行，"
           "**C8 暂不具备启动条件**。\n")
    i = t.index("## 2026-12-09")
    blk = t[i:]
    j = blk.index("### 当前进度")
    blk = blk[:j] + add + blk[j:]
    t = t[:i] + blk
    t = t.replace("C7-R1 与 C8-PRE-R2 完成（C8 程序与全链路回归就绪）；正式训练 144/144；候选冻结 R3 待独立验收；真实 Test 未执行。",
                  "C7-R1 与 C8-PRE-R2 完成；C8-R1 修复已交付但 BUG-04/06 未关闭；"
                  "正式训练 144/144；候选冻结 R4 待独立验收；真实 Test 未执行。")
    (R / "CHANGELOG.md").write_text(t, encoding="utf-8")
    a = (R / "AGENTS.md").read_text(encoding="utf-8")
    a = a.replace("C7-R1 评价补正与 C8-PRE-R2（正式执行程序与全链路回归）完成，等待最终人工批准。",
                  "C7-R1 评价补正、C8-PRE-R2 与 C8-R1 修复完成，但 C8 仍有 BUG-04/06 未关闭，"
                  "暂不具备 Test 启动条件。")
    (R / "AGENTS.md").write_text(a, encoding="utf-8")
    after = {n: sha(R / n) for n in docs}
    cl = (R / "CHANGELOG.md").read_text(encoding="utf-8")
    hist = cl[:cl.index("## 2026-12-08")].rstrip() + "\n"
    audit = {"schema": "line-c/c8-r1/document-audit/v1", "before": before, "after": after,
             "history_ok": lf_blob(hist) == "417a6cbc12d4efc7b663b58f782e0ffe2ce38289",
             "subheads": [l for l in cl[cl.index("## 2026-12-09"):].splitlines()
                          if l.startswith("###")]}
    (AUD / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    print(json.dumps({"overall": acc["overall"], "blocking": acc["blocking"],
                      "history_ok": audit["history_ok"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
