"""C7-PRE 工程补强：严格加载器测试、生产集成、遮蔽数值、验收防覆盖、溯源与补充资产。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c import condition_loader as CL  # noqa: E402
from training.line_c.models.fusion import FusionModel  # noqa: E402

R = C.REPO
OUT = R / "runs" / "LINE-C-C7-PRE"
C6 = R / "runs" / "LINE-C-C6"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/LINE-C-C7-PRE")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = R / out
    out.mkdir(parents=True, exist_ok=True)
    results = []

    def rec(name, ok, detail=None):
        results.append({"test": name, "pass": bool(ok), "detail": detail or {}})

    # ---------- 1. 严格加载器正/负向 ----------
    manifests = {}
    for seed in (42, 123, 2026):
        sc = CL.load_seed_conditions(seed)
        manifests[str(seed)] = sc.manifest
        rec(f"loader_seed_{seed}", sc.semantic["val"].shape == (12981, 15))
    rec("loader_replay_under_1e6",
        all(m["replay_error_batch512"] <= 1e-6 for m in manifests.values()))

    def expect_error(name, fn, needle=""):
        try:
            fn()
            rec(name, False, {"expected": "raise"})
        except Exception as exc:  # noqa: BLE001
            ok = (needle in str(exc)) if needle else True
            rec(name, ok, {"msg": f"{type(exc).__name__}: {str(exc)[:100]}"})

    expect_error("loader_unknown_seed", lambda: CL.load_seed_conditions(9999), "unknown seed")
    expect_error("loader_test_split_rejected",
                 lambda: CL.load_split_condition(42, "test"), "not allowed")
    expect_error("loader_unknown_kind", lambda: CL.load_conditions(42, "labels"), "unknown condition")
    expect_error("loader_verify_required",
                 lambda: CL.load_seed_conditions(42, verify_hashes=False), "requires hash")
    # 混 Seed 身份
    orig_reg = C.load_model_registry
    def wrong_reg():
        regs = orig_reg()
        out_ = []
        for e in regs:
            if e["task"] == "UVSPEC15" and e["modality"] == "UVVIS" and int(e["seed"]) == 42:
                e = dict(e); e["experiment_id"] = "EXP-UVVIS-003-UVSPEC15-SEED123"
            out_.append(e)
        return out_
    C.load_model_registry = wrong_reg
    CL._CACHE.clear()
    expect_error("loader_mixed_seed_rejected",
                 lambda: CL.load_seed_conditions(42), "seed")
    C.load_model_registry = orig_reg
    CL._CACHE.clear()
    # 缓存篡改 / 统计量篡改 / 跨 split permutation
    tmp = Path(tempfile.mkdtemp(prefix="cond_"))
    src = CL.COND / "S42"
    dst = tmp / "S42"
    shutil.copytree(src, dst)
    old_cond = CL.COND
    CL.COND = tmp
    for fname in ("semantic_val.npy", "matched_val.npy", "perm_train.npy",
                  "semantic_stats.npz"):
        p = dst / fname
        if fname.endswith(".npy"):
            a = np.load(p)
            a.reshape(-1)[0] = (a.reshape(-1)[0] + 1e-3).astype(a.dtype)
            np.save(p, a)
        else:
            np.savez(p, mean=np.zeros(15, np.float32), std=np.zeros(15, np.float32))
        CL._CACHE.clear()
        expect_error(f"loader_tamper_{fname}", lambda: CL.load_seed_conditions(42))
        shutil.copyfile(src / fname, p)
    CL.COND = old_cond
    CL._CACHE.clear()
    # 真值输入：API 不接受外部数组
    expect_error("loader_no_external_input",
                 lambda: CL.load_conditions(42, "semantic", labels=np.zeros((1, 15))),
                 "unexpected keyword")
    # 冻结头 replay 与缓存一致性
    rec("loader_cache_recompute_under_1e5",
        all(m["cache_recompute_error"] <= 1e-5 for m in manifests.values()))

    # ---------- 2. 生产入口集成 ----------
    import training.line_c.train_c6 as T
    called = {"n": 0}
    orig = CL.load_conditions
    def spy(seed, kind, verify=True):
        called["n"] += 1
        return orig(seed, kind, verify)
    CL.load_conditions = spy
    sem = T.load_semantic_conditions(42)
    CL.load_conditions = orig
    rec("production_entry_uses_loader", called["n"] == 1 and
        sem["train"].shape == (103853, 15) and sem["val"].shape == (12981, 15),
        {"calls": called["n"]})
    src_txt = (R / "training/line_c/train_c6.py").read_text(encoding="utf-8")
    rec("production_entry_no_direct_np_load",
        "conditions/S{seed}/semantic_train.npy" not in src_txt)

    # ---------- 3. 遮蔽数值（含 attention 次正规数） ----------
    m = FusionModel("label_gate", ["ir", "raman", "uvvis"], 14)
    cases = [([1e-30, 1e-30, 1.0], [0.5, 0.5, 0.0]),
             ([1e-30, 3e-30, 1.0], [0.25, 0.75, 0.0]),
             ([1e-38, 0.0, 1.0], [1.0, 0.0, 0.0]),
             ([0.0, 0.0, 1.0], [0.5, 0.5, 0.0])]
    for w, exp in cases:
        got = m._mask_weights(torch.tensor([w], dtype=torch.float32), "UVVIS")[0].tolist()
        rec(f"mask_numeric_{w}", all(abs(a - b) <= 1e-6 for a, b in zip(got, exp)),
            {"got": got})
    at = FusionModel("generic_attention", ["ir", "raman", "uvvis"], 14).eval()
    f = {k: torch.randn(8, 256) for k in ("ir", "raman", "uvvis")}
    with torch.no_grad():
        for mask, idx in (("UVVIS", 2), ("IR", 0), ("Raman", 1)):
            o = at(f, None, mask=mask)
            g = o["gate"]
            rec(f"attention_mask_{mask}",
                float(g[:, :, idx].abs().max()) == 0.0
                and float((g.sum(-1) - 1).abs().max()) <= 1e-5
                and torch.isfinite(o["logits"]).all().item())
    # 极端 logits（softmax 次正规数）
    with torch.no_grad():
        at.qkv.weight.mul_(0)
        at.qkv.bias.zero_()
        at.qkv.bias[2::3] = 50.0
        o = at(f, None, mask="UVVIS")
        rec("attention_extreme_logits",
            float(o["gate"][:, :, 2].abs().max()) == 0.0
            and float((o["gate"].sum(-1) - 1).abs().max()) <= 1e-5)
    # 已训练 checkpoint 遮蔽不变性（C4/C5/C6 各一）
    for tag, path, cfg, task, semantic in (
            ("C4", R / "runs/LINE-C-C4/runs/LC-C4-LABEL_GATE-IR_Raman_UVVIS-Shared14-S42/best_model.pt",
             "label_gate", "Shared14", False),
            ("C5", R / "runs/LINE-C-C5/runs/LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS-Shared14-S42/best_model.pt",
             "chem_label_gate", "Shared14", True),
            ("C6", C6 / "runs/LC-C6-AUX_DUALHEAD_CHEM_LABEL-IR_Raman_UVVIS-L03-Shared14-S42/best_model.pt",
             "aux_dualhead_chem_label", "Shared14", True)):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        model = FusionModel(cfg, ["ir", "raman", "uvvis"], 14,
                            aux_labels=(15 if cfg.startswith("aux") else None),
                            semantic=semantic)
        model.load_state_dict(obj["model_state_dict"]); model.eval()
        ff = {k: torch.randn(8, 256) for k in ("ir", "raman", "uvvis")}
        ff2 = dict(ff); ff2["uvvis"] = torch.randn(8, 256)
        s1 = torch.randn(8, 15); s2 = torch.randn(8, 15) * 3
        with torch.no_grad():
            base = model(ff, s1, mask="UVVIS")
            o2 = model(ff2, s2, mask="UVVIS")
        same = float((base["logits"] - o2["logits"]).abs().max()) <= 1e-5
        rec(f"checkpoint_mask_{tag}", same and
            float(base["gate"][..., 2].abs().max()) == 0.0)

    # ---------- 4. 验收防覆盖 ----------
    protect = {}
    for rel, env in (("training/line_c/evaluate_fusion.py", "LINE_C_ALLOW_LEGACY_EVAL"),
                     ("training/line_c/finalize_c2.py", "LINE_C_ALLOW_LEGACY_EVAL"),
                     ("training/line_c/c3c4_finalize.py", "LINE_C_ALLOW_REBUILD_ACCEPTANCE"),
                     ("training/line_c/c5_acceptance.py", None),
                     ("training/line_c/c6_acceptance.py", None)):
        p = R / rel
        txt = p.read_text(encoding="utf-8")
        guarded = ("SystemExit" in txt and ("允许" in txt or "DEPRECATED" in txt
                                            or "refus" in txt.lower()
                                            or "exists()" in txt and "unlink" in txt))
        protect[rel] = {"has_guard": bool(guarded),
                        "mentions_unlink": "unlink" in txt}
    # 实际执行：默认应拒绝或输出到新目录，且不改动历史验收
    hist = R / "runs/LINE-C-C6-ANALYSIS/acceptance.json"
    h_before = sha(hist)
    pr = subprocess.run([sys.executable, "training/line_c/c5_acceptance.py"],
                        capture_output=True, text=True, cwd=str(R),
                        encoding="utf-8", errors="replace")
    pr2 = subprocess.run([sys.executable, "training/line_c/c6_acceptance.py"],
                         capture_output=True, text=True, cwd=str(R),
                         encoding="utf-8", errors="replace")
    rec("overwrite_protection_c5c6",
        sha(hist) == h_before and (pr.returncode != 0 or "refus" in (pr.stderr or "").lower()
                                   or "deprecated" in (pr.stderr or "").lower()),
        {"c5_rc": pr.returncode, "c6_rc": pr2.returncode, "hist_unchanged": sha(hist) == h_before})
    (out / "acceptance_overwrite_protection_report.json").write_text(json.dumps({
        "schema": "line-c/c7-pre/overwrite-protection/v1",
        "entries": protect,
        "runtime_check": {"c6_acceptance_sha_before": h_before,
                          "c6_acceptance_sha_after": sha(hist),
                          "unchanged": sha(hist) == h_before}}, ensure_ascii=False,
        indent=2), encoding="utf-8")

    # ---------- 5. 溯源与补充资产 ----------
    prov = {"schema": "line-c/c7-pre/code-provenance-supplement/v1",
            "historical_training_entrypoint_status": "unknown",
            "note": ("C6 训练前快照（runs/LINE-C-C6/code_snapshot）未包含 train_c6.py，"
                     "真实历史执行字节不可恢复；当前源码另行登记，不冒充历史版本。"),
            "current_hashes": {f: sha(R / f) for f in [
                "training/line_c/train_c6.py", "training/line_c/condition_loader.py",
                "training/line_c/dualhead_gradient.py", "training/line_c/models/fusion.py",
                "training/line_c/c6_analysis.py"]}}
    (out / "c6_code_provenance_supplement.json").write_text(
        json.dumps(prov, ensure_ascii=False, indent=2), encoding="utf-8")
    shuffle = {"schema": "line-c/c7-pre/shuffle-provenance/v1",
               "historical_actual_record": None,
               "status": "unknown_for_history",
               "reconstruction": {
                   "note": "按当前源码 + 指定 seed 重建的 shuffle 顺序，标记 reconstructed，非历史执行记录",
                   "method": "np.random.default_rng(seed).shuffle(arange(103853)) 逐 epoch 调用",
                   "reconstructed_seed42_first_epoch_head": None},
               "integrity": "不伪造历史 shuffle 哈希"}
    rng = np.random.default_rng(42)
    idx = np.arange(103853); rng.shuffle(idx)
    shuffle["reconstruction"]["reconstructed_seed42_first_epoch_head"] = idx[:8].tolist()
    shuffle["reconstruction"]["reconstructed_seed42_first_epoch_sha256"] = \
        hashlib.sha256(idx.tobytes()).hexdigest()
    (out / "c6_shuffle_provenance.json").write_text(
        json.dumps(shuffle, ensure_ascii=False, indent=2), encoding="utf-8")

    rows = []
    for r in json.loads((C6 / "code_snapshot/code_snapshot_manifest.json")
                        .read_text(encoding="utf-8"))["files"]:
        pass
    for p in sorted((C6 / "runs").glob("*/run_manifest.json")):
        eid = p.parent.name
        d = p.parent
        man = json.loads(p.read_text(encoding="utf-8"))
        for name in ("gate_validation.npy", "validation_row_index.npy",
                     "validation_labels.npy", "aux_validation_labels.npy",
                     "aux_validation_probabilities.npy", "thresholds.json",
                     "best_epoch.json", "config.json"):
            f = d / name
            if f.exists():
                rows.append({"experiment_id": eid, "file": name,
                             "sha256": sha(f), "bytes": f.stat().st_size})
        diag = d / "diagnostic.json"
        if diag.exists():
            rows.append({"experiment_id": eid, "file": "diagnostic.json",
                         "sha256": sha(diag), "bytes": diag.stat().st_size})
    with open(out / "c6_supplementary_asset_inventory.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # ---------- 6. 汇总 ----------
    strict = {"schema": "line-c/c7-pre/strict-condition-loader/v1",
              "n_tests": len(results), "n_pass": sum(1 for x in results if x["pass"]),
              "failed": [x["test"] for x in results if not x["pass"]],
              "status": "PASS" if all(x["pass"] for x in results) else "FAIL",
              "manifests": manifests, "results": results}
    (out / "strict_condition_loader_tests.json").write_text(
        json.dumps(strict, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "condition_asset_verification.json").write_text(json.dumps({
        "schema": "line-c/c7-pre/condition-assets/v1",
        "seeds": manifests, "all_pass": all(
            m["replay_error_batch512"] <= 1e-6 for m in manifests.values())},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n_tests": strict["n_tests"], "n_pass": strict["n_pass"],
                      "failed": strict["failed"]}, ensure_ascii=False, indent=2))
    return 0 if strict["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
