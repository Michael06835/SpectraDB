"""Line C · C1-R1 负向测试：直接调用生产加载/校验代码。

覆盖上层复核提出的真实缺陷：
  * 同长度但行顺序错位的模态缓存必须被拒绝；
  * replay 对全 NaN 参考概率必须抛错（不得返回 0.0）；
  * 篡改缓存/索引/统计量必须被发现；
  * 不完整缓存、非法 split、已存在输出必须被拒绝；
  * 正常对照必须通过。

用法：python training/line_c/negative_tests_r1.py runs/LINE-C-C1-VERIFY-R1/synthetic_test_report_r1.json
"""
from __future__ import annotations

import json
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c.datasets import multimodal_embedding_dataset as D  # noqa: E402

N, L = 20, 14
RESULTS = []


def record(name, expected, observed, detail=None):
    RESULTS.append({"test": name, "expected": expected, "observed": observed,
                    "pass": expected == observed, "detail": detail or {}})


def expect_error(name, fn, needle=""):
    try:
        fn()
        record(name, "raised", "not_raised")
    except D.AssetError as exc:
        ok = needle in str(exc) if needle else True
        record(name, "raised", "raised", {"msg": str(exc)[:160], "needle_ok": ok})
        if not ok:
            RESULTS[-1]["pass"] = False
    except C.LineCError as exc:
        ok = needle in str(exc) if needle else True
        record(name, "raised", "raised", {"msg": str(exc)[:160], "needle_ok": ok})
        if not ok:
            RESULTS[-1]["pass"] = False


@contextmanager
def fake_split(ri):
    orig = C.load_split
    C.load_split = lambda s: np.array(ri, dtype=np.int64, copy=True)
    try:
        yield
    finally:
        C.load_split = orig


def sha(p):
    return C.sha256_file(p)


def build_cache(root: Path, eid="EXP-IR-001-FULL", task="Shared14", mod_dir="IR",
                modality="IR", seed=42, n_labels=L, n=N, ri=None):
    base = root / task / mod_dir / eid
    base.mkdir(parents=True, exist_ok=True)
    ri = np.arange(1000, 1000 + n, dtype=np.int64) if ri is None else np.asarray(ri)
    rng = np.random.default_rng(1)
    for split in ("train", "val"):
        np.save(base / f"{split}.npy", rng.normal(size=(n, 256)).astype(np.float32))
        np.save(base / f"row_index_{split}.npy", ri.copy())
    np.savez(base / "standardization.npz",
             mean=np.zeros(256, dtype=np.float32),
             std=np.ones(256, dtype=np.float32), zero_variance_dim=0)
    man = {
        "schema": "line-c/c1/embedding-manifest/v1",
        "experiment_id": eid, "task": task, "modality": modality,
        "seed": seed, "n_labels": n_labels,
        "checkpoint_sha256_before": "a" * 64, "checkpoint_sha256_after": "a" * 64,
        "head_replay": {"pass": True, "max_abs_error": 0.0, "tolerance": 1e-6},
        "splits": {s: {"sha256": sha(base / f"{s}.npy")} for s in ("train", "val")},
        "row_index_train_sha256": sha(base / "row_index_train.npy"),
        "row_index_val_sha256": sha(base / "row_index_val.npy"),
        "standardization": {"sha256": sha(base / "standardization.npz")},
    }
    (base / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return base, man, ri


def rehash_manifest(base: Path, man: dict):
    (base / "manifest.json").write_text(json.dumps(man), encoding="utf-8")


def entry_for(eid="EXP-IR-001-FULL", task="Shared14", modality="IR", seed=42, n=L):
    return {"experiment_id": eid, "task": task, "modality": modality,
            "modality_key": modality.lower(), "seed": seed, "n_labels": n,
            "checkpoint_path": "x", "checkpoint_sha256": "a" * 64}


def matrix_row_for(eid, task="Shared14", modality="IR", seed=42):
    return {"experiment_id": eid, "task": task, "modality": modality, "seed": str(seed)}


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        C.REPO / "runs" / "LINE-C-C1-VERIFY-R1" / "synthetic_test_report_r1.json"
    C.ensure_absent(out)
    tmp = Path(tempfile.mkdtemp(prefix="c1r1_"))

    # 正常对照：加载、数据集、replay
    root = tmp / "ok"
    base, man, ri = build_cache(root)
    with fake_split(ri):
        asset = D.open_modality_asset(root, entry_for(), matrix_row_for("EXP-IR-001-FULL"),
                                      verify_file_hashes=True)
        record("normal_asset_open", True, True)
        labels_path = tmp / "labels.npy"
        rng = np.random.default_rng(2)
        lab = (rng.random((129817, L)) < 0.3).astype(np.float32)
        np.save(labels_path, lab)
        ds = D.MultimodalEmbeddingDataset([asset], "train", labels_path)
        item = ds[3]
        record("normal_dataset_item",
               {"feat": [256], "labels": [L],
                "row_index": int(ri[3]), "local": 3},
               {"feat": list(item["features"]["ir"].shape),
                "labels": list(item["labels"].shape),
                "row_index": int(item["row_index"]), "local": int(item["local_index"])})

    # 1) 单模态 row_index 顺序错位（manifest 同步更新，仍须被权威 split 拒绝）
    b2, man2, ri2 = build_cache(tmp / "misorder")
    shuffled = np.roll(ri2, 1)
    np.save(b2 / "row_index_train.npy", shuffled)
    man2["row_index_train_sha256"] = sha(b2 / "row_index_train.npy")
    rehash_manifest(b2, man2)
    with fake_split(ri2):
        expect_error("row_index_misorder_rejected",
                     lambda: D.open_modality_asset(tmp / "misorder",
                                                   entry_for(), matrix_row_for("EXP-IR-001-FULL"),
                                                   verify_file_hashes=False),
                     "authoritative split")

    # 2-4) 数据集层面的对齐/任务/种子守卫（直接构造 ModalityAsset，绕过加载器，
    #      用于验证 Dataset 自身的防御；加载器另有权威 split 校验）
    labels_path = tmp / "labels_small.npy"
    np.save(labels_path, np.zeros((129817, L), dtype=np.float32))

    def fake_asset(base, task, modality, seed, ri, n_labels=L):
        man = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
        z = np.load(base / "standardization.npz")
        return D.ModalityAsset(task=task, modality=modality, experiment_id="FAKE",
                               seed=seed, n_labels=n_labels, base=base, manifest=man,
                               row_index={"train": np.asarray(ri), "val": np.asarray(ri)},
                               paths={"train": base / "train.npy",
                                      "val": base / "val.npy"},
                               standardization=base / "standardization.npz",
                               mean=np.asarray(z["mean"]), std=np.asarray(z["std"]))

    b3, man3, ri3 = build_cache(tmp / "multi", mod_dir="Raman", modality="Raman")
    a1 = fake_asset(b3, "Shared14", "Raman", 42, ri3)
    a2 = fake_asset(b3, "Shared14", "UVVIS", 42, np.roll(ri3, 1))
    expect_error("modality_row_misalignment_rejected",
                 lambda: D.MultimodalEmbeddingDataset([a1, a2], "train", labels_path),
                 "row_index differs")

    b5, man5, ri5 = build_cache(tmp / "task", task="UVSPEC15", eid="EXP-IR-003-UVSPEC15-FULL",
                                modality="IR", n_labels=15)
    a_t = fake_asset(b5, "UVSPEC15", "IR", 42, ri3, n_labels=15)
    expect_error("mixed_task_rejected",
                 lambda: D.MultimodalEmbeddingDataset([a1, a_t], "train", labels_path),
                 "mixed tasks")

    a_seed = fake_asset(b3, "Shared14", "IR", 123, ri3)
    expect_error("mixed_seed_rejected",
                 lambda: D.MultimodalEmbeddingDataset([a1, a_seed], "train", labels_path),
                 "mixed seeds")

    # 5) Embedding 文件被篡改
    b7, man7, ri7 = build_cache(tmp / "tamper_emb")
    arr = np.load(b7 / "train.npy")
    arr[0, 0] += 1.0
    np.save(b7 / "train.npy", arr)
    with fake_split(ri7):
        expect_error("embedding_tampered_rejected",
                     lambda: D.open_modality_asset(tmp / "tamper_emb", entry_for(),
                                                   matrix_row_for("EXP-IR-001-FULL"),
                                                   verify_file_hashes=True),
                     "hash mismatch")

    # 6) 索引文件被篡改
    b8, man8, ri8 = build_cache(tmp / "tamper_idx")
    (b8 / "row_index_val.npy").write_bytes(b"garbage")
    with fake_split(ri8):
        expect_error("row_index_tampered_rejected",
                     lambda: D.open_modality_asset(tmp / "tamper_idx", entry_for(),
                                                   matrix_row_for("EXP-IR-001-FULL"),
                                                   verify_file_hashes=False))

    # 6b) 索引文件本身可读，但 manifest 记录的哈希不符
    b8b, man8b, ri8b = build_cache(tmp / "tamper_idx_hash")
    man8b["row_index_train_sha256"] = "0" * 64
    rehash_manifest(b8b, man8b)
    with fake_split(ri8b):
        expect_error("row_index_manifest_hash_mismatch",
                     lambda: D.open_modality_asset(tmp / "tamper_idx_hash", entry_for(),
                                                   matrix_row_for("EXP-IR-001-FULL"),
                                                   verify_file_hashes=False),
                     "row_index hash mismatch")

    # 7) 统计量被篡改
    b9, man9, ri9 = build_cache(tmp / "tamper_std")
    np.savez(b9 / "standardization.npz", mean=np.zeros(256, dtype=np.float32),
             std=np.ones(256, dtype=np.float32), zero_variance_dim=7)
    with fake_split(ri9):
        expect_error("standardization_tampered_rejected",
                     lambda: D.open_modality_asset(tmp / "tamper_std", entry_for(),
                                                   matrix_row_for("EXP-IR-001-FULL"),
                                                   verify_file_hashes=False),
                     "standardization hash mismatch")

    # 8) std = 0（manifest 同步）
    b10, man10, ri10 = build_cache(tmp / "std_zero")
    z = np.zeros(256, dtype=np.float32)
    np.savez(b10 / "standardization.npz", mean=np.zeros(256, dtype=np.float32),
             std=z, zero_variance_dim=1)
    man10["standardization"]["sha256"] = sha(b10 / "standardization.npz")
    rehash_manifest(b10, man10)
    with fake_split(ri10):
        expect_error("zero_std_rejected",
                     lambda: D.open_modality_asset(tmp / "std_zero", entry_for(),
                                                   matrix_row_for("EXP-IR-001-FULL"),
                                                   verify_file_hashes=False),
                     "strictly positive")

    # 9) std = NaN
    b11, man11, ri11 = build_cache(tmp / "std_nan")
    zz = np.ones(256, dtype=np.float32)
    zz[5] = np.nan
    np.savez(b11 / "standardization.npz", mean=np.zeros(256, dtype=np.float32),
             std=zz, zero_variance_dim=0)
    man11["standardization"]["sha256"] = sha(b11 / "standardization.npz")
    rehash_manifest(b11, man11)
    with fake_split(ri11):
        expect_error("nan_std_rejected",
                     lambda: D.open_modality_asset(tmp / "std_nan", entry_for(),
                                                   matrix_row_for("EXP-IR-001-FULL"),
                                                   verify_file_hashes=False),
                     "non-finite")

    # 10) 参考概率含 NaN
    rng = np.random.default_rng(3)
    z = rng.normal(size=(64, 256)).astype(np.float32)
    w = rng.normal(size=(L, 256)).astype(np.float32)
    b = rng.normal(size=(L,)).astype(np.float32)
    with torch.inference_mode():
        probs = torch.sigmoid(torch.nn.functional.linear(
            torch.from_numpy(z), torch.from_numpy(w), torch.from_numpy(b))).numpy()
    record("replay_sane_control", True, C.replay_pass(
        C.replay_max_abs_error(z, w, b, probs, device="cpu"), 1e-6))
    bad = probs.copy()
    bad[0, 0] = np.nan
    expect_error("nan_reference_probs_rejected",
                 lambda: C.replay_max_abs_error(z, w, b, bad, device="cpu"),
                 "non-finite")

    # 11) head 输出 NaN（权重 NaN）
    w_nan = w.copy()
    w_nan[0, 0] = np.nan
    expect_error("nan_head_weight_rejected",
                 lambda: C.replay_max_abs_error(z, w_nan, b, probs, device="cpu"),
                 "non-finite")

    # 12) Replay 形状不一致
    expect_error("replay_shape_mismatch_rejected",
                 lambda: C.replay_max_abs_error(z, w, b, probs[:10], device="cpu"),
                 "shape")

    # 13) 参考概率越界
    out_of_range = probs.copy()
    out_of_range[0, 0] = 1.5
    expect_error("reference_probs_range_rejected",
                 lambda: C.replay_max_abs_error(z, w, b, out_of_range, device="cpu"),
                 "[0,1]")

    # 14) 非法 split
    with fake_split(ri3):
        a = D.open_modality_asset(tmp / "multi", entry_for(modality="Raman"),
                                  matrix_row_for("EXP-IR-001-FULL", modality="Raman"))
        expect_error("test_split_rejected",
                     lambda: D.MultimodalEmbeddingDataset([a], "test", labels_path),
                     "not allowed")
    expect_error("load_split_test_rejected", lambda: C.load_split("test"), "not allowed")

    # 15) 缓存不完整
    b12, man12, ri12 = build_cache(tmp / "incomplete")
    (b12 / "val.npy").unlink()
    with fake_split(ri12):
        expect_error("incomplete_cache_rejected",
                     lambda: D.open_modality_asset(tmp / "incomplete", entry_for(),
                                                   matrix_row_for("EXP-IR-001-FULL"),
                                                   verify_file_hashes=False),
                     "incomplete")

    # 16) 已存在输出目录
    (tmp / "exists").mkdir()
    expect_error("existing_output_rejected",
                 lambda: C.ensure_absent(tmp / "exists"), "refusing to overwrite")

    # 17) 归一化错误捕获：manifest 声称失败 replay
    b13, man13, ri13 = build_cache(tmp / "replay_fail")
    man13["head_replay"]["pass"] = False
    rehash_manifest(b13, man13)
    with fake_split(ri13):
        expect_error("manifest_replay_fail_rejected",
                     lambda: D.open_modality_asset(tmp / "replay_fail", entry_for(),
                                                   matrix_row_for("EXP-IR-001-FULL"),
                                                   verify_file_hashes=False),
                     "replay pass")

    report = {"schema": "line-c/c1-r1/negative-tests/v1",
              "n_tests": len(RESULTS),
              "n_pass": sum(1 for r in RESULTS if r["pass"]),
              "results": RESULTS}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n_tests": report["n_tests"], "n_pass": report["n_pass"],
                      "failed": [r["test"] for r in RESULTS if not r["pass"]]},
                     ensure_ascii=False, indent=2))
    return 0 if report["n_pass"] == report["n_tests"] else 2


if __name__ == "__main__":
    sys.exit(main())
