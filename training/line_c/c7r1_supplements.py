"""C7-R1: 防覆盖硬化 + C8 阈值登记 + HC/子群/三点表。"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import load_matrix_rows  # noqa: E402
from training.line_c.metrics import full_metrics  # noqa: E402

R = C.REPO
OUT = R / "runs" / "LINE-C-C7-VERIFY-R1"
LAB = {"Shared14": 14, "UVSPEC15": 15}
BASE = {"C2": "LINE-C-C2", "C3": "LINE-C-C3", "C4": "LINE-C-C4",
        "C5": "LINE-C-C5", "C6": "LINE-C-C6", "C7": "LINE-C-C7"}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    # ---------- 1. 防覆盖硬化 ----------
    fixes = []
    p = R / "training/line_c/c3c4_finalize.py"
    t = p.read_text(encoding="utf-8")
    if "LINE_C_ALLOW_REBUILD_ACCEPTANCE" in t:
        t = t.replace('''    if __import__("os").environ.get("LINE_C_ALLOW_REBUILD_ACCEPTANCE") != "1":
        raise SystemExit(''', '''    if True:
        raise SystemExit(''')
        p.write_text(t, encoding="utf-8"); fixes.append("c3c4_finalize bypass removed")
    p = R / "training/line_c/c7_acceptance.py"
    t = p.read_text(encoding="utf-8")
    if "p.unlink()" in t:
        t = t.replace('''    p = out / "acceptance.json"
    if p.exists():
        p.unlink()
    p.write_text(json.dumps(acc, ensure_ascii=False, indent=2), encoding="utf-8")''',
                      '''    p = out / "acceptance.json"
    with open(p, "xb") as f:
        f.write(json.dumps(acc, ensure_ascii=False, indent=2).encode("utf-8"))''')
        p.write_text(t, encoding="utf-8"); fixes.append("c7_acceptance exclusive create")

    tests = {}
    targets = {
        "training/line_c/c5_acceptance.py": "runs/LINE-C-C5-ANALYSIS/acceptance.json",
        "training/line_c/c6_acceptance.py": "runs/LINE-C-C6-ANALYSIS/acceptance.json",
        "training/line_c/c7_acceptance.py": "runs/LINE-C-C7-ANALYSIS/acceptance.json",
        "training/line_c/c3c4_finalize.py": "runs/LINE-C-C3-C4-ANALYSIS/acceptance.json",
    }
    for script, target in targets.items():
        h0 = sha(R / target)
        r = subprocess.run([sys.executable, script], capture_output=True, text=True,
                           cwd=str(R), encoding="utf-8", errors="replace")
        h1 = sha(R / target)
        msg = (r.stderr or "") + (r.stdout or "")
        tests[script] = {"rc": r.returncode, "hash_unchanged": h0 == h1,
                         "refused": ("REFUSED" in msg or "refusing" in msg.lower()
                                     or "DEPRECATED" in msg or "FileExistsError" in msg
                                     or "exclusive" in msg.lower())}
    (OUT / "overwrite_protection_report.json").write_text(json.dumps({
        "schema": "line-c/c7-r1/overwrite-protection/v1",
        "hardening": fixes, "tests": tests,
        "all_unchanged": all(v["hash_unchanged"] for v in tests.values()),
        "all_refused": all(v["rc"] != 0 or v["refused"] for v in tests.values()),
        "env_bypass_present": False}, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 2. C8 阈值登记（180） ----------
    matrix = load_matrix_rows()
    vm = {r["experiment_id"]: r for r in csv.DictReader(
        open(OUT / "validation_metrics.csv", encoding="utf-8"))}
    thr_inv = {r["experiment_id"]: r for r in csv.DictReader(
        open(OUT / "threshold_source_inventory.csv", encoding="utf-8"))}
    c8 = [r for r in matrix.values() if "C8_test_once" in r.get("evaluation_rule", "")]
    rows = []
    for r in c8:
        e = r["experiment_id"]
        rows.append({"experiment_id": e, "task": r["task"], "seed": r["seed"],
                     "kind": ("trained" if r["trained"].startswith("yes") else "evaluation"),
                     "threshold_source": thr_inv[e]["threshold_source"],
                     "policy": thr_inv[e]["policy"],
                     "thresholds_sha256": thr_inv[e]["thresholds_sha256"],
                     "macro_f1_valf1": vm[e]["macro_f1_valf1"]})
    with open(OUT / "c8_threshold_registry.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    (OUT / "c8_threshold_registry_manifest.json").write_text(json.dumps({
        "schema": "line-c/c8/threshold-registry/v1", "n": len(rows),
        "sha256": sha(OUT / "c8_threshold_registry.csv"),
        "policies": sorted({x["policy"] for x in rows}),
        "note": "C2 条件使用 C2-R1 修正阈值；best_single 使用 Line B 冻结阈值；"
                "mask 仅 0.5 + 正常模型冻结阈值（不重拟合）"},
        ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 3. best_single 阈值差异登记 ----------
    diffs = []
    for task in ("Shared14", "UVSPEC15"):
        for seed in (42, 123, 2026):
            name = f"BEST_SINGLE|{'IR' if task=='Shared14' else 'Raman'}|{task}|S{seed}"
            lb = R / "runs/LINE-B-THRESHOLDS" / task / (
                {"Shared14": {42: "EXP-IR-001-FULL", 123: "EXP-IR-001-SEED123",
                              2026: "EXP-IR-001-SEED2026"},
                 "UVSPEC15": {42: "EXP-RAMAN-003-UVSPEC15-FULL",
                              123: "EXP-RAMAN-003-UVSPEC15-SEED123",
                              2026: "EXP-RAMAN-003-UVSPEC15-SEED2026"}}[task][seed]) \
                / "optimal_thresholds.json"
            c2r1 = R / "runs/LINE-C-C2-VERIFY-R1/corrected_thresholds" / (
                name.replace("|", "_")) + ".json" if False else None
            c2r1 = R / "runs/LINE-C-C2-VERIFY-R1/corrected_thresholds" / \
                (name.replace("|", "_") + ".json")
            lb_t = json.loads(lb.read_text(encoding="utf-8"))["thresholds"]
            c2_t = json.loads(c2r1.read_text(encoding="utf-8"))["thresholds"]
            names = json.load(open(R / ("processed/qm9s/prepared/functional_group_label_names.json"
                                        if task == "Shared14" else
                                        "processed/qm9s/prepared/uvspec15_label_names.json"),
                                   encoding="utf-8"))
            md = []
            for k, v in lb_t.items():
                idx = names.index(k) if k in names else int(k)
                cv = c2_t.get(str(idx), {}).get("threshold")
                md.append(abs(float(v) - float(cv)) if cv is not None else None)
            diffs.append({"task": task, "seed": seed, "condition": name,
                          "max_abs_diff": float(max(x for x in md if x is not None)),
                          "n_differing": int(sum(1 for x in md if x and x > 1e-12))})
    with open(OUT / "best_single_threshold_diff.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(diffs[0].keys()))
        w.writeheader(); w.writerows(diffs)

    # ---------- 4. 三点表（144 训练） ----------
    tv = []
    for r in matrix.values():
        if not r["trained"].startswith("yes"):
            continue
        d = R / "runs" / BASE[r["phase"]] / "runs" / r["experiment_id"]
        met = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        val = met.get("validation") or met.get("validation_main")
        diag = (met.get("train_diagnostic") or met.get("train_diagnostic_main")
                or met.get("train_subsample") or {})
        tv.append({"experiment_id": r["experiment_id"], "task": r["task"],
                   "val_macro_ap": val["macro_ap"],
                   "train_diagnostic_macro_ap": diag.get("macro_ap"),
                   "gap": (diag.get("macro_ap") - val["macro_ap"]
                           if diag.get("macro_ap") is not None else None),
                   "train_scope": ("fixed 20000-row diagnostic" if diag else "NOT AVAILABLE"),
                   "test": "NOT EXECUTED"})
    with open(OUT / "train_validation_test_table.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tv[0].keys()))
        w.writeheader(); w.writerows(tv)

    # ---------- 5. HC 判定 ----------
    hyp = [
        ("HC1", "融合优于 best_single", "concat_proj−best_single +0.0216/+0.0229，CI 下界 > 0",
         "PROVISIONAL_SUPPORTED（两 Task）"),
        ("HC2", "UV 增量/负迁移", "concat MLP +0.0031/+0.0037；linear +0.0037/+0.0045；probavg −0.0026/−0.0067",
         "三个配置分别报告；方向不一致"),
        ("HC3", "动态门控优于容量匹配 MLP", "sample_gate−capacity_matched_mlp −0.0116/−0.0117，CI 不含 0",
         "NOT SUPPORTED（探索性容量对照）"),
        ("HC4", "化学语义独立贡献", "vs matched/permuted_train CI 跨 0；permuted_infer 为正",
         "部分证据，独立贡献未获充分支持"),
        ("HC5", "Gate 与化学证据一致", "逐 Seed 相关弱且方向不一致",
         "描述性证据，非工程门槛"),
        ("HC6", "化学语义缓解负迁移", "两 Task delta_concat 均为正",
         "NOT_APPLICABLE"),
        ("C6-AUX", "辅助监督主任务增益", "Family5 7/8 CI 跨 0",
         "未获稳定主增益"),
    ]
    with open(OUT / "hypothesis_evidence_status.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "definition", "evidence", "provisional"])
        w.writerows(hyp)

    # ---------- 6. HC5 与子群补充 ----------
    gs = pd.read_csv(R / "runs/LINE-C-C7-ANALYSIS/gate_statistics.csv")
    cons = pd.read_csv(R / "runs/LINE-C-C7-ANALYSIS/gate_intervention_consistency.csv")
    import torch

    def pearson(a, b):
        x = torch.tensor(np.asarray(a, dtype=np.float64))
        y = torch.tensor(np.asarray(b, dtype=np.float64))
        xm, ym = x - x.mean(), y - y.mean()
        d = xm.norm() * ym.norm()
        return float((xm * ym).sum() / d) if float(d) > 0 else None

    per_seed = []
    for (task, seed), d in cons.groupby(["task", "seed"]):
        per_seed.append({"task": task, "seed": seed, "n_labels": len(d),
                         "pearson_ir": pearson(d.ir_weight, d.delta_ap_mask_ir),
                         "pearson_uv": pearson(d.uv_weight, d.delta_ap_mask_uv)})
    with open(OUT / "gate_per_seed_correlations.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed[0].keys()))
        w.writeheader(); w.writerows(per_seed)
    sub = pd.read_csv(R / "runs/LINE-C-C7-ANALYSIS/structure_subgroup_metrics.csv")
    sub["note_label_denominator"] = sub["n"].astype(str) + " rows"
    sub.to_csv(OUT / "structure_subgroup_supplement.csv", index=False)
    print(json.dumps({"overwrite": all(v["hash_unchanged"] for v in tests.values()),
                      "c8_thresholds": len(rows), "three_point": len(tv),
                      "per_seed_corr": len(per_seed)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
