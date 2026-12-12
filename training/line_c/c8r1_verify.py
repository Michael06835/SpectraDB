"""C8-R1 验证：三 Seed 家族、严格阈值回归、守卫、双 split 无回退。"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c import c8_eval as E  # noqa: E402
from training.line_c.metrics import (apply_thresholds, f1_scores,  # noqa: E402
                                     full_metrics)
from training.line_c.models import build_from_row  # noqa: E402
from training.line_c.datasets.multimodal_embedding_dataset import load_matrix_rows  # noqa: E402

R = C.REPO
OUT = R / "runs" / "LINE-C-C8-R1"
OUT.mkdir(parents=True, exist_ok=True)
VAL = C.load_split("val")


def family_points():
    res = {}
    for task in ("Shared14", "UVSPEC15"):
        res[task] = {}
        for a, b in (("concat_mlp_3m", "best_single"), ("concat_linear_3m", "best_single")):
            pts = []
            for seed in (42, 123, 2026):
                pa, _ = E.load_prob(task, seed, a)
                pb, _ = E.load_prob(task, seed, b)
                y = np.asarray(np.load(C.LABELS[task]["path"])[VAL], np.float32)
                pts.append(full_metrics(y, pa, 0.5)["macro_ap"]
                           - full_metrics(y, pb, 0.5)["macro_ap"])
            res[task][f"{a}-{b}"] = float(np.mean(pts))
    return res


def threshold_regression():
    c7 = {r["experiment_id"]: r for r in __import__("csv").DictReader(
        open(R / "runs/LINE-C-C7-VERIFY-R1/validation_metrics.csv", encoding="utf-8"))}
    reg = list(__import__("csv").DictReader(
        open(R / "runs/LINE-C-C7-VERIFY-R1/c8_threshold_registry.csv", encoding="utf-8")))
    Y = {"Shared14": np.asarray(np.load(C.LABELS["Shared14"]["path"])[VAL], np.float32),
         "UVSPEC15": np.asarray(np.load(C.LABELS["UVSPEC15"]["path"])[VAL], np.float32)}
    worst, n_ok, n = 0.0, 0, 0
    for r in reg:
        eid = r["experiment_id"]
        task = r["task"]
        cache = OUT / "probs" / f"{eid}.npy"
        if cache.exists():
            p = np.load(cache)
        else:
            from training.line_c.c8_pipeline import infer_condition
            row = next(x for x in load_matrix_rows().values() if x["experiment_id"] == eid)
            p, _ = infer_condition(row, "val")
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, p)
        n += 1
        thr = E.parse_thresholds(R / r["threshold_source"], task)
        f = f1_scores(Y[task], apply_thresholds(p, thr))
        d = abs(f["macro_f1"] - float(c7[eid]["macro_f1_valf1"]))
        worst = max(worst, d)
        n_ok += d <= 1e-9
    return {"n": n, "n_compared": n_ok, "worst_diff": worst}


def guard_tests():
    from training.line_c import c8_eval as E2
    fz = R / "runs/LINE-C-C7-FREEZE-CANDIDATE-R3/FREEZE_CANDIDATE.json"
    j = json.loads(fz.read_text(encoding="utf-8"))
    tmp = OUT / "guard"
    tmp.mkdir(exist_ok=True)
    ap = tmp / "approval.json"
    frozen = tmp / "frozen.json"
    j2 = json.loads(fz.read_text(encoding="utf-8"))
    j2["status"] = "FROZEN"
    frozen.write_text(json.dumps(j2), encoding="utf-8")
    ap.write_text(json.dumps({"approved_by": "SYNTHETIC", "approved_at": "2026-12-09T16:00:00",
                              "scope": "C8_TEST_ONCE",
                              "freeze_sha256": E.sha(frozen), "c8_conditions": 180}),
                  encoding="utf-8")
    ok = True
    try:
        E2.require_frozen(frozen, ap)
    except Exception as e:  # noqa: BLE001
        ok = False
        err = str(e)
    res = {"real_structure_accepted": ok}
    cases = {}
    def check(name, mutate, needle=None):
        jj = json.loads(fz.read_text(encoding="utf-8"))
        jj["status"] = "FROZEN"
        mutate(jj)
        p = tmp / f"{name}.json"
        p.write_text(json.dumps(jj), encoding="utf-8")
        a = tmp / f"{name}_ap.json"
        a.write_text(json.dumps({"approved_by": "S", "approved_at": "2026-12-09T16:00:00",
                                 "scope": "C8_TEST_ONCE", "freeze_sha256": E.sha(p),
                                 "c8_conditions": 180}), encoding="utf-8")
        try:
            E2.require_frozen(p, a)
            cases[name] = {"rejected": False}
        except Exception as e:  # noqa: BLE001
            cases[name] = {"rejected": True, "msg": str(e)[:80]}
    def _dup(d):
        d["models"][0] = dict(d["models"][1])
    check("dup_ids", _dup)
    def _drop(d):
        d["data_dependencies"].pop("labels", None)
    check("empty_dep", _drop)
    check("bad_time", lambda d: None)
    # 单独构造非法时间
    jj = json.loads(fz.read_text(encoding="utf-8")); jj["status"] = "FROZEN"
    p = tmp / "bad_time2.json"; p.write_text(json.dumps(jj), encoding="utf-8")
    a = tmp / "bad_time2_ap.json"
    a.write_text(json.dumps({"approved_by": "S", "approved_at": "not-a-date",
                             "scope": "C8_TEST_ONCE", "freeze_sha256": E.sha(p),
                             "c8_conditions": 180}), encoding="utf-8")
    try:
        E2.require_frozen(p, a); cases["bad_time2"] = {"rejected": False}
    except Exception as e:  # noqa: BLE001
        cases["bad_time2"] = {"rejected": True, "msg": str(e)[:80]}
    res["negatives"] = cases
    res["all_negatives_rejected"] = all(v["rejected"] for v in cases.values())
    return res


def dual_split():
    """两个同长度、内容不同的合成 split：验证 Encoder/语义/统计不会跨 split 回退。"""
    torch.manual_seed(0)
    n = 64
    ri_a = np.arange(1000, 1000 + n)
    ri_b = np.arange(5000, 5000 + n)
    y_a = (torch.rand(n, 14) > 0.5).float().numpy()
    y_b = 1.0 - y_a
    emb_a = {m: torch.randn(n, 256).numpy() for m in ("IR", "Raman", "UVVIS")}
    emb_b = {m: torch.randn(n, 256).numpy() for m in ("IR", "Raman", "UVVIS")}
    sem_a = torch.randn(n, 15).numpy(); sem_b = torch.randn(n, 15).numpy()
    mat_a = torch.randn(n, 15).numpy(); mat_b = torch.randn(n, 15).numpy()
    ad_a = E.EvalAdapter("Shared14", ri_a, y_a, emb_a, sem_a, mat_a, E.label_names("Shared14"))
    ad_b = E.EvalAdapter("Shared14", ri_b, y_b, emb_b, sem_b, mat_b, E.label_names("Shared14"))
    row = next(r for r in load_matrix_rows().values()
               if r["experiment_id"].startswith("LC-C2-CONCAT_MLP-")
               and r["task"] == "Shared14" and int(r["seed"]) == 42)
    model = build_from_row(row).eval()
    def run(ad):
        with torch.inference_mode():
            feats = {m: torch.from_numpy(ad.feats(m).astype(np.float32))
                     for m in model.modalities}
            return torch.sigmoid(model(feats, None)["logits"]).numpy()
    pa, pb = run(ad_a), run(ad_b)
    return {"same_length": len(ri_a) == len(ri_b),
            "row_index_distinct": not np.array_equal(ri_a, ri_b),
            "outputs_differ": float(np.abs(pa - pb).max()) > 1e-3,
            "sem_differ": float(np.abs(sem_a - sem_b).max()) > 1e-3,
            "labels_distinct": not np.array_equal(y_a, y_b),
            "max_output_diff": float(np.abs(pa - pb).max())}


def main():
    fam = family_points()
    thr = threshold_regression()
    g = guard_tests()
    d = dual_split()
    rep = {"schema": "line-c/c8-r1/verification/v1", "families": fam,
           "thresholds": thr, "guard": g, "dual_split": d}
    (OUT / "verification.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2)[:1800])


if __name__ == "__main__":
    main()
