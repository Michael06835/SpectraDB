"""Line C · C1 CPU 合成自检（不依赖 GPU / 真实数据 / 冻结权重）。

覆盖 8 类必须被阻断或正确判定的情形：
1. 输出路径冲突
2. 样本顺序错位
3. 标签顺序错位
4. checkpoint 哈希不符
5. 非有限值
6. Head Replay 不一致
7. Test 访问请求被拒绝
8. 冻结模型无梯度且 BN 不更新
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402

RESULTS = []


def record(name, expected, observed, detail=None):
    RESULTS.append({"test": name, "expected": expected, "observed": observed,
                    "pass": expected == observed, "detail": detail or {}})


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        C.REPO / "runs" / "LINE-C-C1-EXTRACT" / "synthetic_test_report.json"
    C.ensure_absent(out)
    tmp = Path(tempfile.mkdtemp(prefix="linec_c1_"))

    # 1) 输出路径冲突
    (tmp / "exists").mkdir()
    try:
        C.ensure_absent(tmp / "exists")
        record("output_conflict", "raised", "not_raised")
    except C.LineCError:
        record("output_conflict", "raised", "raised")

    # 2) 样本顺序错位
    idx = np.arange(10, dtype=np.int64)
    record("sample_misorder_detected", False,
           C.check_row_index_equal(idx, np.roll(idx, 1)))
    record("sample_order_control", True, C.check_row_index_equal(idx, idx.copy()))

    # 3) 标签顺序错位
    good14 = json.loads(C.LABELS["Shared14"]["names"].read_text(encoding="utf-8"))
    record("label_order_ok", True, C.check_label_order(good14, "Shared14"))
    swapped = list(good14)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    record("label_misorder_detected", False, C.check_label_order(swapped, "Shared14"))
    record("label_length_mismatch_detected", False,
           C.check_label_order(good14[:13], "Shared14"))

    # 4) checkpoint 哈希不符
    fake = tmp / "fake.pt"
    fake.write_bytes(b"not-a-checkpoint")
    entry = {"experiment_id": "FAKE", "checkpoint_path": str(fake),
             "checkpoint_sha256": "0" * 64}
    try:
        C.verify_checkpoint(entry)
        record("checkpoint_hash_mismatch", "raised", "not_raised")
    except C.LineCError:
        record("checkpoint_hash_mismatch", "raised", "raised")

    # 5) 非有限值
    bad = np.zeros((2, 4), dtype=np.float32)
    bad[0, 0] = np.inf
    record("nonfinite_detected", False, C.check_finite(bad))
    record("finite_control", True, C.check_finite(np.zeros((2, 4), dtype=np.float32)))

    # 6) Head Replay 不一致
    rng = np.random.default_rng(0)
    z = rng.normal(size=(64, 256)).astype(np.float32)
    w = rng.normal(size=(14, 256)).astype(np.float32)
    b = rng.normal(size=(14,)).astype(np.float32)
    # 本环境 numpy BLAS matmul 会崩溃，故用 torch 生成参考概率
    with torch.inference_mode():
        logits = torch.from_numpy(z) @ torch.from_numpy(w).T + torch.from_numpy(b)
        probs = torch.sigmoid(logits).numpy()
    err0 = C.replay_max_abs_error(z, w, b, probs)
    record("replay_exact_control", True, C.replay_pass(err0, 1e-6))
    record("replay_mismatch_detected", False,
           C.replay_pass(C.replay_max_abs_error(z, w, b, probs + 1e-3), 1e-6))

    # 7) Test 访问被拒绝
    try:
        C.load_split("test")
        record("test_access_refused", "raised", "not_raised")
    except C.LineCError:
        record("test_access_refused", "raised", "raised")

    # 8) 冻结模型无梯度 + BN 不更新
    from training.models.spectrum_cnn1d import SpectrumStructureModel
    model = SpectrumStructureModel(num_labels=14, embedding_dim=256)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    nbt_before = [int(m.num_batches_tracked) for m in model.modules()
                  if isinstance(m, torch.nn.BatchNorm1d)]
    x = torch.randn(4, 1, 3501)
    with torch.inference_mode():
        z1 = model.encoder(x)
        z2 = model.encoder(x)
    nbt_after = [int(m.num_batches_tracked) for m in model.modules()
                 if isinstance(m, torch.nn.BatchNorm1d)]
    record("frozen_bn_not_updated", nbt_before, nbt_after)
    record("frozen_no_grad", False, z1.requires_grad)
    record("frozen_deterministic", True, bool(torch.equal(z1, z2)))

    report = {"schema": "line-c/c1/synthetic-tests/v1",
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
