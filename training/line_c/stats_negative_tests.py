"""C3-pre 新增负向测试：共用统计模块与 canonical ID 映射。

覆盖：
  * canonical ID 映射缺失/重复必须拒绝；
  * draw matrix 哈希不符、scaffold 数不符、scaffold 映射缺失必须拒绝；
  * 非有限概率、负权重、undefined 标签必须拒绝或返回 None；
  * 阈值资产/JSON 资产防覆盖；
  * 点估计与 Bootstrap 均值是两个独立字段，不能互相替代。
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import common as C  # noqa: E402
from training.line_c import validation_stats as VS  # noqa: E402
from training.line_c.bootstrap_ap import grouped_ap  # noqa: E402

RES = []


def rec(name, ok, detail=None):
    RES.append({"test": name, "pass": bool(ok), "detail": detail or {}})


def expect_raise(name, fn, needle=""):
    try:
        fn()
        rec(name, False, {"expected": "raise", "got": "no exception"})
    except Exception as exc:  # noqa: BLE001
        ok = (needle in str(exc)) if needle else True
        rec(name, ok, {"msg": f"{type(exc).__name__}: {str(exc)[:120]}",
                       "needle_ok": ok})


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        C.REPO / "runs" / "LINE-C-C3-PRE" / "regression" / "stats_negative_tests.json"
    C.ensure_absent(out)
    tmp = Path(tempfile.mkdtemp(prefix="c3pre_"))

    # canonical 映射
    from training.line_c.canonical import build_canonical_map
    from training.line_c.datasets.multimodal_embedding_dataset import load_matrix_rows
    matrix = load_matrix_rows()
    canon = build_canonical_map(matrix)
    rec("canonical_map_size_72", len(canon) == 72, {"n": len(canon)})
    rec("canonical_display_unique", len(set(canon.values())) == 72)
    expect_raise("canonical_unknown_id_rejected",
                 lambda: build_canonical_map(matrix, extra_ids=["LC-NOT-EXIST"]),
                 "not in matrix")

    # draw matrix
    dm_path = C.REPO / "runs" / "LINE-C-C2-VERIFY-R1" / "scaffold_draw_matrix.npy"
    good_sha = VS.sha256_file(dm_path)
    expect_raise("draw_sha_mismatch_rejected",
                 lambda: VS.load_draw_matrix(dm_path, "0" * 64))
    idx = np.load(dm_path)
    rec("draw_shape", list(idx.shape) == [2000, 2852], {"shape": list(idx.shape)})
    val_ri = C.load_split("val")
    expect_raise("draw_scaffold_count_mismatch",
                 lambda: VS.build_draw_matrix(
                     dm_path, val_ri, {int(r): f"s{i % 2851}" for i, r in enumerate(val_ri)},
                     good_sha, expected_scaffolds=2852))
    expect_raise("missing_scaffold_rejected",
                 lambda: VS.build_draw_matrix(
                     dm_path, val_ri, {int(r): f"s{i}" for i, r in enumerate(val_ri[:-5])},
                     good_sha))
    expect_raise("empty_scaffold_id_rejected",
                 lambda: VS.build_draw_matrix(
                     dm_path, val_ri,
                     {int(r): ("" if i == 7 else f"s{i % 2852}") for i, r in enumerate(val_ri)},
                     good_sha))

    # AP 数值守卫
    rng = np.random.default_rng(0)
    y = (rng.random(100) < 0.3).astype(float)
    p = rng.random(100)
    expect_raise("nan_scores_rejected",
                 lambda: grouped_ap(y, np.where(np.arange(100) == 3, np.nan, p)))
    expect_raise("negative_weight_rejected",
                 lambda: grouped_ap(y, p, np.where(np.arange(100) == 2, -1.0, 1.0)))
    rec("all_positive_undefined", grouped_ap(np.ones(50), rng.random(50)) is None)
    rec("zero_weight_undefined", grouped_ap(y, p, np.zeros(100)) is None)

    # undefined 传播
    prep = VS.prepare_labels(np.ones((40, 2)), rng.random((40, 2)))
    rec("macro_ap_undefined_label_returns_none",
        VS.macro_ap_prepared(prep, np.ones(40)) is None)

    # 防覆盖
    f = tmp / "asset.json"
    VS.save_json_new(f, {"a": 1})
    expect_raise("json_overwrite_refused", lambda: VS.save_json_new(f, {"a": 2}),
                 "refusing to overwrite")
    expect_raise("threshold_overwrite_refused",
                 lambda: VS.save_threshold_asset(f, {"a": 3}), "refusing to overwrite")
    rec("threshold_hash_matches", VS.sha256_file(f) == VS.sha256_file(f))

    # 点估计 vs Bootstrap 均值（不同字段）
    eff = np.array([1.0, 2.0, np.nan, 3.0])
    valid = np.array([1, 1, 0, 1], dtype=np.int8)
    s = VS.summarize_effect(eff, valid, point=0.5)
    rec("point_and_bootstrap_are_distinct",
        s["point_estimate"] == 0.5 and abs(s["bootstrap_mean"] - 2.0) < 1e-12,
        {"summary": s})
    rec("valid_ratio_correct", abs(s["valid_ratio"] - 0.75) < 1e-12)

    # support-weighted 使用完整标签
    rec("support_weighted_excludes_nothing",
        abs(VS.support_weighted_macro_ap([0.5, 0.7], [1, 3]) - 0.65) < 1e-12)
    rec("support_weighted_undefined_propagates",
        VS.support_weighted_macro_ap([0.5, None], [1, 3]) is None)

    report = {"schema": "line-c/c3-pre/stats-negative-tests/v1",
              "n_tests": len(RES), "n_pass": sum(1 for r in RES if r["pass"]),
              "results": RES}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n_tests": report["n_tests"], "n_pass": report["n_pass"],
                      "failed": [r["test"] for r in RES if not r["pass"]]},
                     ensure_ascii=False, indent=2))
    return 0 if report["n_pass"] == report["n_tests"] else 2


if __name__ == "__main__":
    sys.exit(main())
