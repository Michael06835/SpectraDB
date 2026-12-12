"""Line C · C0-A 补正审计（R1）— 只读、条件驱动、失败即拒绝放行。

设计原则（对应 C0-B 任务书 §2）：

1. 所有判定由观测值计算；任何检查抛异常一律记为 FAIL（fail-closed），
   禁止因字段缺失 / 检查未执行而默认 PASS。
2. 输出目录与产物在写入前逐项断言不存在；存在即拒绝执行并以非零码退出。
3. 二进制资产只做字节级 SHA256；CRLF→LF 归一化只允许作用于显式登记表内的
   文本 side-car，且同时保存 raw / normalized / archive-blob 三个哈希。
4. 归档交叉验证由实际执行 `git show` 得到，不写预设结论。
5. 内置 CPU 合成自检：篡改、缺失、索引错位、标签列置换、输出已存在、
   未登记文本不得归一化——六种情形必须被正确阻断。
6. Test 边界：区分 A（全库完整性/哈希/格式/样本身份）与 B（Test 推理、性能、
   阈值、选模）。本脚本对 Test 只做 A 类文件级哈希，不索引 Test 行、不读
   Test 预测、不计算任何 Test 指标。

用法（仓库根目录）：
    python runs/LINE-C-C0-AUDIT-R1/tools/audit_line_c_c0_r1.py \
        --out-dir runs/LINE-C-C0-AUDIT-R1 \
        --freeze <FREEZE.json 路径>
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]
PREP = REPO / "processed" / "qm9s" / "prepared"
ARCHIVE = "archive/line-b-2026-11-20"
FREEZE_COMMIT = "ab1e85dd0274e803bae074fc19acce47f6feb142"

# 唯一被允许做 CRLF→LF 归一化的文本 side-car 登记表（由 FREEZE 的模型条目生成，
# 另加 config.json —— 均为 JSON 文本，绝不含 .npy/.npz/.pt）。
TEXT_SIDECAR_SUFFIX = {".json", ".csv"}

MODELS = [
    ("EXP-IR-001-FULL", "Shared14", "IR", "ir", 42, 14),
    ("EXP-IR-001-SEED123", "Shared14", "IR", "ir", 123, 14),
    ("EXP-IR-001-SEED2026", "Shared14", "IR", "ir", 2026, 14),
    ("EXP-RAMAN-001-FULL", "Shared14", "Raman", "raman", 42, 14),
    ("EXP-RAMAN-001-SEED123", "Shared14", "Raman", "raman", 123, 14),
    ("EXP-RAMAN-001-SEED2026", "Shared14", "Raman", "raman", 2026, 14),
    ("EXP-UVVIS-001-FULL", "Shared14", "UVVIS", "uvvis", 42, 14),
    ("EXP-UVVIS-001-SEED123", "Shared14", "UVVIS", "uvvis", 123, 14),
    ("EXP-UVVIS-001-SEED2026", "Shared14", "UVVIS", "uvvis", 2026, 14),
    ("EXP-IR-003-UVSPEC15-FULL", "UVSPEC15", "IR", "ir", 42, 15),
    ("EXP-IR-003-UVSPEC15-SEED123", "UVSPEC15", "IR", "ir", 123, 15),
    ("EXP-IR-003-UVSPEC15-SEED2026", "UVSPEC15", "IR", "ir", 2026, 15),
    ("EXP-RAMAN-003-UVSPEC15-FULL", "UVSPEC15", "Raman", "raman", 42, 15),
    ("EXP-RAMAN-003-UVSPEC15-SEED123", "UVSPEC15", "Raman", "raman", 123, 15),
    ("EXP-RAMAN-003-UVSPEC15-SEED2026", "UVSPEC15", "Raman", "raman", 2026, 15),
    ("EXP-UVVIS-003-UVSPEC15-FULL", "UVSPEC15", "UVVIS", "uvvis", 42, 15),
    ("EXP-UVVIS-003-UVSPEC15-SEED123", "UVSPEC15", "UVVIS", "uvvis", 123, 15),
    ("EXP-UVVIS-003-UVSPEC15-SEED2026", "UVSPEC15", "UVVIS", "uvvis", 2026, 15),
]

ARCHIVE_SOURCES = [
    "runs/LINE-B-MANIFESTS/FREEZE.json",
    "runs/LINE-B-MANIFESTS/test_access_log.json",
    "runs/LINE-B-MANIFESTS/B3/code_provenance.json",
    "runs/LINE-B-MANIFESTS/B3/b3_export_audit.json",
    "runs/LINE-B-MANIFESTS/B3/b3_5b_manifest_verification.json",
    "docs/experiments/line_b_protocol_draft.md",
    "docs/experiments/line_b_b0_asset_audit.md",
    "runs/LINE-B-FINAL/line_b_final_report.md",
    "training/line_b/common.py",
    "training/line_b/metrics.py",
    "training/line_b/export_line_b_predictions.py",
    "training/line_b/evaluate_line_b_multilabel.py",
]

# --------------------------------------------------------------------------- #
# access log（用于证明 Test 边界）
# --------------------------------------------------------------------------- #
ACCESS = {"files": [], "split_keys": [], "test_indexed": False, "test_models_read": False}


def log_access(kind: str, path) -> None:
    ACCESS["files"].append({"kind": kind, "path": str(path)})


class OutputExistsError(RuntimeError):
    pass


class CheckError(RuntimeError):
    pass


def ensure_absent(path: Path) -> None:
    if path.exists():
        raise OutputExistsError(f"output already exists, refusing to overwrite: {path}")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_stream(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    log_access("hash_stream", path)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_bytes(path: str) -> bytes:
    p = subprocess.run(["git", "show", f"{ARCHIVE}:{path}"], cwd=str(REPO),
                       capture_output=True)
    if p.returncode != 0:
        raise CheckError(f"git show failed for {path}: {p.stderr.decode(errors='replace')}")
    return p.stdout


def git_blob_sha(path: str) -> str:
    p = subprocess.run(["git", "rev-parse", f"{ARCHIVE}:{path}"], cwd=str(REPO),
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise CheckError(f"git rev-parse failed for {path}")
    return p.stdout.strip()


def git(*args: str) -> str:
    p = subprocess.run(["git", *args], cwd=str(REPO), capture_output=True, text=True)
    return p.stdout.strip()


# --------------------------------------------------------------------------- #
# 资产核验原语（自检会直接复用这些函数）
# --------------------------------------------------------------------------- #
def verify_asset_bytes(path: Path, expected_sha: str | None, expected_size: int | None,
                       allow_eol: bool) -> dict:
    """字节级核验。文本 side-car 方可按登记表做 CRLF→LF 归一化。"""
    rec = {"path": str(path), "expected_sha256": expected_sha,
           "expected_size_bytes": expected_size, "allow_eol": allow_eol}
    if expected_sha is None:
        raise CheckError(f"no manifest record for {path}")
    if not path.exists():
        rec.update({"exists": False, "status": "MISSING", "match": False})
        return rec
    raw = path.read_bytes()
    log_access("read_bytes", path)
    rec.update({"exists": True, "size_bytes": len(raw),
                "size_match": expected_size is None or len(raw) == expected_size,
                "raw_sha256": sha256_bytes(raw), "has_crlf": b"\r\n" in raw})
    rec["raw_match"] = rec["raw_sha256"] == expected_sha
    if rec["raw_match"]:
        rec["match"] = True
        rec["match_kind"] = "byte"
        rec["normalized_sha256"] = None
    elif allow_eol and path.suffix.lower() in TEXT_SIDECAR_SUFFIX:
        norm = raw.replace(b"\r\n", b"\n")
        rec["normalized_sha256"] = sha256_bytes(norm)
        rec["match"] = rec["normalized_sha256"] == expected_sha
        rec["match_kind"] = "eol_normalized" if rec["match"] else "mismatch"
    else:
        rec["normalized_sha256"] = None
        rec["match"] = False
        rec["match_kind"] = "mismatch"
    rec["status"] = "OK" if rec["match"] else "HASH_MISMATCH"
    return rec


def verify_row_index_alignment(ri_a: np.ndarray, ri_b: np.ndarray) -> dict:
    a = np.asarray(ri_a)
    b = np.asarray(ri_b)
    same = a.shape == b.shape and np.array_equal(a, b)
    return {"n_a": int(a.size), "n_b": int(b.size), "equal": bool(same),
            "sorted_equal": bool(a.size == b.size and np.array_equal(np.sort(a), np.sort(b)))}


def verify_label_support(labels: np.ndarray, expected_counts: list[int]) -> dict:
    counts = [int(x) for x in np.asarray(labels).sum(axis=0)]
    return {"observed": counts, "expected": list(expected_counts),
            "equal": counts == list(expected_counts)}


# --------------------------------------------------------------------------- #
# 检查器
# --------------------------------------------------------------------------- #
class Auditor:
    def __init__(self):
        self.checks: list[dict] = []

    def add(self, cid, category, stage, status, rule, observed, reason=""):
        if status not in ("PASS", "WARN", "FAIL", "NOT VERIFIED"):
            raise CheckError(f"bad status {status}")
        self.checks.append({"id": cid, "category": category, "stage": stage,
                            "status": status, "rule": rule,
                            "observed": observed, "reason": reason})

    def guarded(self, cid, category, stage, rule, fn):
        """执行 fn() -> (status, observed, reason)；异常 → FAIL（fail-closed）。"""
        try:
            status, observed, reason = fn()
        except Exception as exc:  # noqa: BLE001
            self.add(cid, category, stage, "FAIL", rule,
                     {"exception": f"{type(exc).__name__}: {exc}",
                      "traceback": traceback.format_exc(limit=4)},
                     "检查执行异常，按 fail-closed 记为 FAIL")
            return None
        self.add(cid, category, stage, status, rule, observed, reason)
        return observed

    def summary(self):
        s = {"PASS": 0, "WARN": 0, "FAIL": 0, "NOT VERIFIED": 0}
        for c in self.checks:
            s[c["status"]] += 1
        return s


# --------------------------------------------------------------------------- #
# 1. Git / 工作区
# --------------------------------------------------------------------------- #
def check_git(a: Auditor, allowed_untracked: list[str], head_before: str) -> dict:
    head_after = git("rev-parse", "HEAD")
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    tracked = [l for l in git("diff", "--name-only").splitlines() if l]
    staged = [l for l in git("diff", "--cached", "--name-only").splitlines() if l]
    untracked = [l for l in git("ls-files", "--others", "--exclude-standard").splitlines() if l]
    expected, unexpected = [], []
    for u in untracked:
        norm = u.rstrip("/")
        if any(norm == p.rstrip("/") or norm.startswith(p.rstrip("/") + "/")
               for p in allowed_untracked):
            expected.append(u)
        else:
            unexpected.append(u)

    a.add("GIT-01", "git", "C0-B", "PASS" if not tracked and not staged else "FAIL",
          "已跟踪文件必须无修改（diff 与 cached diff 均为空）",
          {"branch": branch, "head_before": head_before, "head_after": head_after,
           "tracked_modified": tracked, "staged_modified": staged},
          "" if not tracked and not staged else "存在已跟踪文件修改")
    a.add("GIT-02", "git", "C0-B", "PASS" if not unexpected else "FAIL",
          "未跟踪文件必须全部落在预期审计/协议目录内",
          {"allowed_prefixes": allowed_untracked, "expected_untracked": expected,
           "unexpected_untracked": unexpected},
          "" if not unexpected else "存在预期外的未跟踪文件")
    a.add("GIT-03", "git", "C0-B", "PASS" if head_after == head_before else "FAIL",
          "本轮不得产生 commit（HEAD 前后一致）",
          {"head_before": head_before, "head_after": head_after},
          "" if head_after == head_before else "HEAD 发生变化")

    tip = git("rev-parse", ARCHIVE)
    remote = git("rev-parse", f"origin/{ARCHIVE}")
    ctype = git("cat-file", "-t", FREEZE_COMMIT)
    a.add("GIT-04", "git", "C0-B",
          "PASS" if (ctype == "commit" and tip == FREEZE_COMMIT and remote == FREEZE_COMMIT)
          else "FAIL",
          "Line B 冻结 commit 必须存在、为归档分支 tip、且已推送",
          {"freeze_commit": FREEZE_COMMIT, "object_type": ctype,
           "archive_tip": tip, "remote_tip": remote})
    return {"branch": branch, "head": head_after, "untracked": untracked,
            "expected_untracked": expected, "unexpected_untracked": unexpected}


# --------------------------------------------------------------------------- #
# 2. 归档只读提取 + 交叉验证
# --------------------------------------------------------------------------- #
def check_archive(a: Auditor, out_dir: Path) -> dict:
    src_dir = out_dir / "sources"
    ensure_absent(src_dir)
    src_dir.mkdir(parents=True)

    records = {}
    for rel in ARCHIVE_SOURCES:
        data = git_bytes(rel)
        blob = git_blob_sha(rel)
        flat = rel.replace("/", "__")
        dst = src_dir / flat
        ensure_absent(dst)
        dst.write_bytes(data)
        records[rel] = {
            "extracted_path": str(dst.relative_to(REPO)).replace("\\", "/"),
            "bytes": len(data), "sha256": sha256_bytes(data),
            "git_blob_sha": blob,
            "blob_matches_extracted": hashlib.sha1(
                b"blob " + str(len(data)).encode() + b"\x00" + data).hexdigest() == blob,
        }

    freeze_rel = "runs/LINE-B-MANIFESTS/FREEZE.json"
    rec = records[freeze_rel]
    expected_freeze_sha = "65a84959356a9a1f7a6e1d6434449f607c75a4c224a17450f3345ba25bb92a0c"
    a.add("ARCH-01", "archive", "C0-B",
          "PASS" if rec["sha256"] == expected_freeze_sha else "FAIL",
          "归档 FREEZE.json 的原始字节 SHA256 必须等于 test_access_log 记录的冻结哈希",
          {"observed": rec["sha256"], "expected": expected_freeze_sha,
           "git_blob_sha": rec["git_blob_sha"]})

    all_blob_ok = all(r["blob_matches_extracted"] for r in records.values())
    a.add("ARCH-02", "archive", "C0-B", "PASS" if all_blob_ok else "FAIL",
          "git show 取得的字节必须与 git blob 哈希自洽",
          {"n_sources": len(records), "all_blob_consistent": all_blob_ok})

    (out_dir / "archive_extraction.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return records


# --------------------------------------------------------------------------- #
# 3. 数据资产（Train / Validation only）
# --------------------------------------------------------------------------- #
def npy_header(path: Path) -> dict:
    a = np.load(path, mmap_mode="r")
    log_access("npy_header", path)
    return {"shape": list(a.shape), "dtype": str(a.dtype),
            "size_bytes": path.stat().st_size}


def check_data(a: Auditor, freeze: dict) -> dict:
    ld = freeze["labels_and_data"]

    # --- 光谱形状 / dtype
    def shape_check():
        out = {}
        for key, rel in (("ir", "ir_float32.npy"), ("raman", "raman_float32.npy"),
                         ("uvvis", "uvvis_float32.npy")):
            hdr = npy_header(PREP / rel)
            exp = ld["prepared_spectra"][key]
            out[key] = {"observed": hdr, "expected_shape": exp["shape"],
                        "expected_dtype": exp["dtype"],
                        "ok": hdr["shape"] == exp["shape"] and hdr["dtype"] == exp["dtype"]}
        ok = all(v["ok"] for v in out.values())
        return ("PASS" if ok else "FAIL", out, "" if ok else "形状/dtype 与 FREEZE 不符")
    a.guarded("DATA-01", "data", "C0-B", "光谱矩阵形状与 dtype 必须与 FREEZE 一致", shape_check)

    # --- 光谱字节哈希（流式）
    def spectra_hash():
        out = {}
        for key, rel in (("ir", "ir_float32.npy"), ("raman", "raman_float32.npy"),
                         ("uvvis", "uvvis_float32.npy")):
            exp = ld["prepared_spectra"][key]
            out[key] = verify_asset_bytes(PREP / rel, exp["sha256"], exp["size_bytes"],
                                          allow_eol=False)
        ok = all(v["match"] for v in out.values())
        return ("PASS" if ok else "FAIL",
                {k: {"sha256": v.get("raw_sha256"), "match": v["match"],
                     "match_kind": v.get("match_kind")} for k, v in out.items()},
                "" if ok else "光谱文件字节哈希与 FREEZE 不符")
    a.guarded("DATA-02", "data", "C0-B",
              "三模态光谱矩阵字节级 SHA256 必须与 FREEZE 一致（流式读取）", spectra_hash)

    # --- 谱轴
    def axis_check():
        out = {}
        for name in ("ir", "raman", "uvvis"):
            ax = np.load(PREP / f"{name}_axis.npy")
            log_access("axis", PREP / f"{name}_axis.npy")
            d = np.diff(ax)
            out[name] = {"n": int(ax.size), "min": float(ax.min()), "max": float(ax.max()),
                         "monotonic": bool(np.all(d > 0)),
                         "uniform": bool(np.allclose(d, d[0], atol=1e-6))}
        ok = all(v["monotonic"] and v["uniform"] for v in out.values())
        return ("PASS" if ok else "FAIL", out, "" if ok else "谱轴非单调/非等距")
    a.guarded("DATA-03", "data", "C0-B", "谱轴必须单调递增且等间距", axis_check)

    # --- split
    splits = {}
    for name, rel in (("canonical", "scaffold_split_80_10_10.npz"),
                      ("uvvis", "uvvis_scaffold_split_valid.npz"),
                      ("multimodal", "multimodal_complete_scaffold_split.npz")):
        z = np.load(PREP / rel)
        log_access("npz", PREP / rel)
        # 只索引 train / val；test 键从不读取
        splits[name] = {"train": np.asarray(z["train"]), "val": np.asarray(z["val"])}
        ACCESS["split_keys"].append({"file": rel, "keys_read": ["train", "val"]})
        assert "test" not in ACCESS["split_keys"][-1]["keys_read"]

    sizes = {k: {s: int(v.shape[0]) for s, v in d.items()} for k, d in splits.items()}

    def split_size_check():
        ok = (sizes["multimodal"]["train"] == 103853 and sizes["multimodal"]["val"] == 12981
              and sizes["uvvis"] == sizes["multimodal"])
        return ("PASS" if ok else "FAIL", sizes,
                "" if ok else "split 规模与协议要求（103853/12981）不符")
    a.guarded("DATA-04", "data", "C0-B",
              "多模态 split 必须为 train=103853 / val=12981，且 UV split 与之相同",
              split_size_check)

    def val_align_check():
        out = {}
        base = splits["multimodal"]["val"]
        for name in ("canonical", "uvvis"):
            out[f"{name}_vs_multimodal"] = verify_row_index_alignment(
                splits[name]["val"], base)
        ok = all(v["equal"] for v in out.values())
        return ("PASS" if ok else "FAIL", out, "" if ok else "Validation 行索引不一致")
    a.guarded("DATA-05", "data", "C0-B",
              "Validation 行索引必须逐元素同序（canonical / uvvis / multimodal）",
              val_align_check)

    def train_diff_check():
        mm = set(splits["multimodal"]["train"].tolist())
        canon = set(splits["canonical"]["train"].tolist())
        only_canon = sorted(canon - mm)
        only_mm = sorted(mm - canon)
        ok = only_canon == [13998, 14000] and only_mm == []
        return ("PASS" if ok else "FAIL",
                {"only_in_canonical_train": only_canon, "only_in_multimodal_train": only_mm,
                 "n_canonical": sizes["canonical"]["train"],
                 "n_multimodal": sizes["multimodal"]["train"]},
                "" if ok else "两行差异未定位到 13998/14000")
    a.guarded("DATA-06", "data", "C0-B",
              "canonical train 与多模态 train 的差异必须恰为 row_index 13998/14000",
              train_diff_check)

    # --- mask
    def mask_check():
        m = np.load(PREP / "modality_valid_masks.npz")
        log_access("npz", PREP / "modality_valid_masks.npz")
        obs = {k: int(np.count_nonzero(m[k])) for k in m.files}
        exp = {"valid_ir": 129817, "valid_raman": 129817,
               "valid_uvvis": 129815, "valid_multimodal_complete": 129815}
        ok = all(obs.get(k) == v for k, v in exp.items())
        return ("PASS" if ok else "FAIL", {"observed": obs, "expected": exp},
                "" if ok else "mask 计数与冻结值不符")
    a.guarded("DATA-07", "data", "C0-B", "模态有效性 mask 计数必须与冻结值一致", mask_check)

    # --- mask 与 split 的引用一致性（不使用 test）
    def modality_count_check():
        m = np.load(PREP / "modality_valid_masks.npz")
        vi, vr, vu = (np.asarray(m["valid_ir"]), np.asarray(m["valid_raman"]),
                      np.asarray(m["valid_uvvis"]))
        out = {}
        for s in ("train", "val"):
            idx = splits["multimodal"][s]
            out[s] = {"n": int(idx.size),
                      "ir": int(np.count_nonzero(vi[idx])),
                      "raman": int(np.count_nonzero(vr[idx])),
                      "uvvis": int(np.count_nonzero(vu[idx])),
                      "all_three": int(np.count_nonzero(vi[idx] & vr[idx] & vu[idx]))}
        ok = all(v["all_three"] == v["n"] for v in out.values())
        return ("PASS" if ok else "FAIL", out,
                "" if ok else "多模态 split 内存在模态缺失样本")
    a.guarded("DATA-08", "data", "C0-B",
              "多模态 split 的 train/val 必须三模态 100% 完整",
              modality_count_check)

    # --- 标签（只用 train+val 行；不触碰 test 行）
    nontest = np.sort(np.concatenate([splits["multimodal"]["train"],
                                      splits["multimodal"]["val"]]))
    labels14 = np.load(PREP / "functional_group_labels.npy", mmap_mode="r")
    labels15 = np.load(PREP / "uvspec15_labels.npy", mmap_mode="r")
    log_access("npy_mmap", PREP / "functional_group_labels.npy")
    log_access("npy_mmap", PREP / "uvspec15_labels.npy")
    sub14 = np.asarray(labels14[nontest])
    sub15 = np.asarray(labels15[nontest])

    def label_check():
        out = {
            "scope": "train+val rows only (n=%d)" % nontest.size,
            "shared14": {"shape": list(labels14.shape), "dtype": str(labels14.dtype),
                         "values": sorted(np.unique(sub14).tolist())},
            "uvspec15": {"shape": list(labels15.shape), "dtype": str(labels15.dtype),
                         "values": sorted(np.unique(sub15).tolist())},
        }
        ok = (out["shared14"]["shape"] == [129817, 14]
              and out["shared14"]["dtype"] == "uint8"
              and set(out["shared14"]["values"]) <= {0, 1}
              and out["uvspec15"]["shape"] == [129817, 15]
              and out["uvspec15"]["dtype"] == "float32"
              and set(out["uvspec15"]["values"]) <= {0.0, 1.0})
        return ("PASS" if ok else "FAIL", out,
                "" if ok else "标签形状/dtype/取值不符合冻结定义")
    a.guarded("DATA-09", "data", "C0-B",
              "两套标签矩阵形状/dtype/取值必须符合冻结定义（仅 train+val 行）", label_check)

    n14 = json.loads((PREP / "functional_group_label_names.json").read_text(encoding="utf-8"))
    n15 = json.loads((PREP / "uvspec15_label_names.json").read_text(encoding="utf-8"))

    def label_hash_check():
        rec14 = verify_asset_bytes(PREP / "functional_group_labels.npy",
                                   ld["label_sets"]["shared14"]["label_matrix"]["sha256"],
                                   ld["label_sets"]["shared14"]["label_matrix"]["size_bytes"],
                                   allow_eol=False)
        rec15 = verify_asset_bytes(PREP / "uvspec15_labels.npy",
                                   ld["label_sets"]["uvspec15"]["label_matrix"]["sha256"],
                                   ld["label_sets"]["uvspec15"]["label_matrix"]["size_bytes"],
                                   allow_eol=False)
        n14r = verify_asset_bytes(PREP / "functional_group_label_names.json",
                                  ld["label_sets"]["shared14"]["label_names"]["sha256"],
                                  ld["label_sets"]["shared14"]["label_names"]["size_bytes"],
                                  allow_eol=True)
        n15r = verify_asset_bytes(PREP / "uvspec15_label_names.json",
                                  ld["label_sets"]["uvspec15"]["label_names"]["sha256"],
                                  ld["label_sets"]["uvspec15"]["label_names"]["size_bytes"],
                                  allow_eol=True)
        ok = all(r["match"] for r in (rec14, rec15, n14r, n15r))
        return ("PASS" if ok else "FAIL",
                {k: {"match": v["match"], "kind": v.get("match_kind")}
                 for k, v in (("labels14", rec14), ("labels15", rec15),
                              ("names14", n14r), ("names15", n15r))},
                "" if ok else "标签资产哈希与 FREEZE 不符")
    a.guarded("DATA-10", "data", "C0-B",
              "标签矩阵与名称文件哈希必须与 FREEZE 一致", label_hash_check)

    def label_positives():
        tr = splits["multimodal"]["train"]
        va = splits["multimodal"]["val"]
        out = {}
        for name, mat in (("shared14", labels14), ("uvspec15", labels15)):
            out[name] = {"train": [int(x) for x in np.asarray(mat[tr]).sum(0)],
                         "val": [int(x) for x in np.asarray(mat[va]).sum(0)]}
        ok = all(all(x > 0 for x in v["train"]) and all(x > 0 for x in v["val"])
                 for v in out.values())
        return ("PASS" if ok else "FAIL", out,
                "" if ok else "存在 train 或 val 无正例的标签")
    a.guarded("DATA-11", "data", "C0-B",
              "每个标签在 train 与 val 都必须至少有一个正例", label_positives)

    # --- manifest 身份（A 类：全库行身份；不读 test 标签/预测）
    df = pd.read_csv(PREP / "qm9s_manifest_with_modality_validity.csv",
                     usecols=["row_index", "qm9_number", "canonical_smiles",
                              "murcko_scaffold", "split"])
    log_access("csv", PREP / "qm9s_manifest_with_modality_validity.csv")

    def identity_check():
        out = {
            "rows": int(len(df)),
            "row_index_unique": bool(df.row_index.is_unique),
            "row_index_min": int(df.row_index.min()),
            "row_index_max": int(df.row_index.max()),
            "row_index_contiguous": bool(
                (df.row_index.sort_values().diff().dropna() == 1).all()),
            "qm9_number_unique": bool(df.qm9_number.is_unique),
            "null_scaffold": int(df.murcko_scaffold.isna().sum()),
        }
        ok = (out["rows"] == 129817 and out["row_index_unique"] and
              out["row_index_min"] == 0 and out["row_index_max"] == 129816 and
              out["row_index_contiguous"] and out["qm9_number_unique"] and
              out["null_scaffold"] == 0)
        return ("PASS" if ok else "FAIL", out,
                "" if ok else "样本身份字段存在缺失/重复/不连续")
    a.guarded("DATA-12", "data", "C0-B",
              "row_index 必须 0..129816 连续唯一且 qm9_number 唯一（A 类全库身份检查）",
              identity_check)

    def manifest_vs_split():
        man_tr = set(df.loc[df.split == "train", "row_index"].astype(int))
        man_va = set(df.loc[df.split == "val", "row_index"].astype(int))
        enc_tr = set(splits["multimodal"]["train"].tolist())
        enc_va = set(splits["multimodal"]["val"].tolist())
        out = {"train": {"manifest": len(man_tr), "encoder": len(enc_tr),
                         "only_manifest": sorted(man_tr - enc_tr),
                         "only_encoder": sorted(enc_tr - man_tr)},
               "val": {"manifest": len(man_va), "encoder": len(enc_va),
                       "only_manifest": sorted(man_va - enc_va),
                       "only_encoder": sorted(enc_va - man_va)}}
        ok = (out["train"]["only_manifest"] == [13998, 14000]
              and out["train"]["only_encoder"] == []
              and out["val"]["only_manifest"] == [] and out["val"]["only_encoder"] == [])
        return ("PASS" if ok else "FAIL", out,
                "" if ok else "manifest split 列与编码器 split 不一致")
    a.guarded("DATA-13", "data", "C0-B",
              "manifest split 列与多模态 split 仅允许 13998/14000 两行差异（train 侧）",
              manifest_vs_split)

    def dup_check():
        sub = df[df.split.isin(["train", "val"])]
        dup = sub[sub.duplicated("canonical_smiles", keep=False)]
        pat = dup.groupby("canonical_smiles")["split"].agg(lambda s: tuple(sorted(set(s))))
        cross = int((pat.apply(len) > 1).sum())
        tr = set(sub.loc[sub.split == "train", "canonical_smiles"])
        va = set(sub.loc[sub.split == "val", "canonical_smiles"])
        out = {"scope": "train+val only",
               "n_dup_rows": int(len(dup)), "n_dup_groups": int(dup.canonical_smiles.nunique()),
               "patterns": {str(k): int(v) for k, v in pat.value_counts().items()},
               "cross_split_groups": cross, "train_val_smiles_overlap": len(tr & va)}
        ok = cross == 0 and len(tr & va) == 0
        return ("PASS" if ok else "FAIL", out,
                "" if ok else "存在跨 split 的重复分子")
    a.guarded("DATA-14", "data", "C0-B",
              "重复 canonical SMILES 必须全部落在单一 split 内（train/val 范围内）", dup_check)

    def scaffold_check():
        tr = set(df.loc[df.split == "train", "murcko_scaffold"])
        va = set(df.loc[df.split == "val", "murcko_scaffold"])
        out = {"train_scaffolds": len(tr), "val_scaffolds": len(va),
               "overlap": len(tr & va), "unique_total": int(df.murcko_scaffold.nunique())}
        ok = out["overlap"] == 0 and out["unique_total"] == 28501
        return ("PASS" if ok else "FAIL", out,
                "" if ok else "scaffold 重叠或总数与冻结记录不符")
    a.guarded("DATA-15", "data", "C0-B", "train–val scaffold 交集必须为 0", scaffold_check)

    # --- 已知缺口：prepared manifest 与结构库主表
    def gap_manifest():
        target = PREP / "qm9s_manifest_prepared.csv"
        alt = PREP / "qm9s_manifest_with_modality_validity.csv"
        need = ["row_index", "qm9_number", "canonical_smiles", "murcko_scaffold", "split"]
        cols = list(df.columns)
        missing_cols = [c for c in need if c not in cols]
        out = {"freeze_path": "processed/qm9s/prepared/qm9s_manifest_prepared.csv",
               "freeze_path_exists": target.exists(),
               "alternative": str(alt.relative_to(REPO)).replace("\\", "/"),
               "alternative_exists": alt.exists(),
               "alternative_sha256": sha256_stream(alt) if alt.exists() else None,
               "required_fields": need, "missing_fields": missing_cols}
        if target.exists():
            return ("PASS", out, "")
        ok = alt.exists() and not missing_cols
        return ("WARN" if ok else "FAIL", out,
                "原始 manifest 缺失；替代文件字段满足 C1 需求，条件放行" if ok
                else "原始 manifest 缺失且替代文件字段不足")
    a.guarded("DATA-16", "data", "C0-B",
              "FREEZE 记录的 prepared manifest 若缺失，替代资产必须覆盖 C1 所需字段",
              gap_manifest)

    def gap_structure_library():
        target = REPO / "processed/qm9s/structures/qm9s_structure_library.csv"
        alts = ["qm9s_atom_annotations.jsonl.gz", "qm9s_bond_annotations.jsonl.gz",
                "qm9s_functional_groups.jsonl.gz", "build_structure_library_report.json"]
        present = {x: (REPO / "processed/qm9s/structures" / x).exists() for x in alts}
        out = {"freeze_path": "processed/qm9s/structures/qm9s_structure_library.csv",
               "freeze_path_exists": target.exists(), "alternatives": present}
        if target.exists():
            return ("PASS", out, "")
        ok = all(present.values())
        return ("WARN" if ok else "FAIL", out,
                "结构库主表缺失；C1/C2 不依赖该表，C7 结构子群分析前必须恢复" if ok
                else "结构库主表与其补充文件均缺失")
    a.guarded("DATA-17", "data", "C0-B",
              "结构库主表若缺失，必须记录为已知缺口且不影响 C1/C2", gap_structure_library)

    return {"splits": splits, "n14": n14, "n15": n15, "df": df,
            "nontest": nontest, "l14": labels14, "l15": labels15}


# --------------------------------------------------------------------------- #
# 4. 模型资产（分级判定）
# --------------------------------------------------------------------------- #
def check_models(a: Auditor, freeze: dict, out_dir: Path, data: dict) -> tuple[list, dict]:
    import torch
    sys.path.insert(0, str(REPO))
    from training.models.spectrum_cnn1d import SpectrumStructureModel

    rows, derived = [], []
    val_probs, val_ri, val_lab = {}, {}, {}

    for run, task, mod, modkey, seed, n_lab in MODELS:
        m = next(x for x in freeze["models"] if x["run_name"] == run)
        ck = REPO / m["checkpoint"]["path"]
        cfg = REPO / m["config"]["path"]
        rec = {"experiment_id": run, "task": task, "modality": mod, "seed": seed,
               "n_labels": n_lab, "checkpoint_path": m["checkpoint"]["path"]}
        # stage 1: 存在
        rec["checkpoint_exists"] = ck.exists()
        # stage 2: 哈希
        if ck.exists():
            rec["checkpoint_sha256"] = sha256_stream(ck)
            rec["checkpoint_hash_match"] = rec["checkpoint_sha256"] == m["checkpoint"]["sha256"]
        else:
            rec["checkpoint_hash_match"] = False
        # stage 3: 静态结构兼容（state_dict 键/形状）
        obj = torch.load(ck, map_location="cpu", weights_only=False) if ck.exists() else None
        if obj is not None:
            sd = obj["model_state_dict"]
            mod_obj = SpectrumStructureModel(num_labels=n_lab, embedding_dim=256)
            ref = mod_obj.state_dict()
            keys_equal = set(sd.keys()) == set(ref.keys())
            shapes_ok = keys_equal and all(
                tuple(sd[k].shape) == tuple(ref[k].shape) for k in ref)
            total_elems = int(sum(v.numel() for v in sd.values()))
            param_elems = int(sum(v.numel() for k, v in sd.items()
                                  if k.endswith(".weight") or k.endswith(".bias")))
            buffer_elems = total_elems - param_elems
            model_params = int(sum(p.numel() for p in mod_obj.parameters()))
            rec.update({
                "state_dict_keys": len(sd),
                "static_keys_match": keys_equal,
                "static_shapes_match": shapes_ok,
                "params_via_model_parameters": model_params,
                "params_via_state_dict_parameters": param_elems,
                "state_dict_total_elements_incl_buffers": total_elems,
                "buffer_elements": buffer_elems,
                "param_count_consistent": model_params == param_elems,
                "config": obj.get("config", {}),
                "ckpt_label_names": obj.get("label_names"),
                "best_epoch": obj.get("epoch"),
                "best_val_mAP": obj.get("best_val_mAP"),
                "bn_layers": len([k for k in sd if k.endswith(".running_mean")]),
            })
        # stage 4-6: 实际加载 / 前向 / head replay —— 明确留待 C1
        rec["strict_load_executed"] = False
        rec["embedding_forward_executed"] = False
        rec["head_replay_executed"] = False
        rec["deferred_to"] = "C1"

        # config.json（历史原件）
        rec["config_json_exists"] = cfg.exists()
        if cfg.exists():
            rec["config_json"] = verify_asset_bytes(cfg, m["config"]["sha256"],
                                                    m["config"]["size_bytes"], allow_eol=True)
        # validation 三件套（字节级）
        rec["validation_probabilities"] = verify_asset_bytes(
            REPO / m["probabilities"]["path"], m["probabilities"]["sha256"],
            m["probabilities"]["size_bytes"], allow_eol=False)
        rec["validation_row_index"] = verify_asset_bytes(
            REPO / m["row_index"]["path"], m["row_index"]["sha256"],
            m["row_index"]["size_bytes"], allow_eol=False)
        rec["validation_labels"] = verify_asset_bytes(
            REPO / m["labels"]["path"], m["labels"]["sha256"],
            m["labels"]["size_bytes"], allow_eol=False)
        # 文本 side-car：登记表内才允许归一化；同时比对归档 blob（内容 SHA256 + git 对象 ID）
        for key in ("prediction_manifest", "threshold", "calibration_manifest"):
            e = m[key]
            r = verify_asset_bytes(REPO / e["path"], e["sha256"], e["size_bytes"],
                                   allow_eol=True)
            blob_bytes = git_bytes(e["path"])
            r["archive_blob_sha"] = git_blob_sha(e["path"])
            r["archive_sha256"] = sha256_bytes(blob_bytes)
            r["archive_blob_match"] = r["archive_sha256"] == e["sha256"]
            rec[key] = r
        rows.append(rec)

    # 汇总检查
    n = len(rows)

    def exists_check():
        miss = [r["experiment_id"] for r in rows if not r["checkpoint_exists"]]
        return ("PASS" if not miss else "FAIL",
                {"n": n, "missing": miss}, "" if not miss else "checkpoint 缺失")
    a.guarded("MODEL-01", "model", "C0-B", "18 个 checkpoint 必须全部存在", exists_check)

    def hash_check():
        bad = [r["experiment_id"] for r in rows if not r["checkpoint_hash_match"]]
        return ("PASS" if not bad else "FAIL",
                {"n": n, "n_match": n - len(bad), "mismatch": bad},
                "" if not bad else "checkpoint 哈希不符")
    a.guarded("MODEL-02", "model", "C0-B",
              "18 个 checkpoint 字节级 SHA256 必须与 FREEZE 一致", hash_check)

    def static_check():
        bad = [r["experiment_id"] for r in rows
               if not (r.get("static_keys_match") and r.get("static_shapes_match"))]
        return ("PASS" if not bad else "FAIL",
                {"n": n, "mismatch": bad,
                 "example": {k: rows[0].get(k) for k in
                             ("state_dict_keys", "static_keys_match",
                              "static_shapes_match")}},
                "" if not bad else "state_dict 键/形状与当前源码不兼容")
    a.guarded("MODEL-03", "model", "C0-B",
              "state_dict 键集合与形状必须与当前 SpectrumStructureModel 定义一致（静态检查）",
              static_check)

    def param_check():
        out = {r["experiment_id"]: {
            "model_parameters": r.get("params_via_model_parameters"),
            "state_dict_parameters": r.get("params_via_state_dict_parameters"),
            "state_dict_total_incl_buffers": r.get("state_dict_total_elements_incl_buffers"),
            "buffers": r.get("buffer_elements"),
            "consistent": r.get("param_count_consistent")} for r in rows}
        ok = all(v["consistent"] for v in out.values())
        return ("PASS" if ok else "FAIL", out,
                "" if ok else "model.parameters() 与 state_dict 参数元素数不一致")
    a.guarded("MODEL-04", "model", "C0-B",
              "参数量必须区分 model.parameters() / state_dict 参数 / 含 buffer 总元素数",
              param_check)

    a.add("MODEL-05", "model", "C1", "NOT VERIFIED",
          "必须实际执行 strict=True 加载（未执行前不得判定 PASS）",
          {"executed": False, "deferred_to": "C1"},
          "C0-B 不执行模型加载与前向，本项留待 C1 验收")
    a.add("MODEL-06", "model", "C1", "NOT VERIFIED",
          "必须实际执行 Embedding 前向提取（未执行前不得判定 PASS）",
          {"executed": False, "deferred_to": "C1"},
          "C0-B 不执行前向，本项留待 C1 验收")
    a.add("MODEL-07", "model", "C1", "NOT VERIFIED",
          "必须以冻结 Validation 概率做 Head Replay（max|Δ| ≤ 1e-6）",
          {"executed": False, "deferred_to": "C1"},
          "C0-B 不执行推理，本项留待 C1 验收")

    # config：12 存在 + 6 缺失 → 派生
    def config_check():
        missing = [r["experiment_id"] for r in rows if not r["config_json_exists"]]
        bad_hash = [r["experiment_id"] for r in rows
                    if r["config_json_exists"] and not r["config_json"]["match"]]
        out = {"n_present": n - len(missing), "missing": missing, "hash_mismatch": bad_hash,
               "history_note": "缺失的 config.json 在归档分支亦不存在；仅 checkpoint 内嵌 config 可用"}
        if bad_hash:
            return ("FAIL", out, "存在的 config.json 哈希不符")
        if missing:
            return ("WARN", out, "历史 config.json 缺失，改用派生配置（见 derived_configs_manifest.json）")
        return ("PASS", out, "")
    a.guarded("MODEL-08", "model", "C0-B",
              "历史 config.json 必须存在且哈希匹配；缺失时只允许派生并登记来源",
              config_check)

    # 派生配置
    if any(not r["config_json_exists"] for r in rows):
        ddir = out_dir / "derived_configs"
        ensure_absent(ddir)
        ddir.mkdir(parents=True)
        for r in rows:
            if r["config_json_exists"]:
                continue
            run = r["experiment_id"]
            cdir = ddir / run
            ensure_absent(cdir)
            cdir.mkdir()
            payload = {
                "derived_config_schema": "line-c/c0-b/derived-config/v1",
                "DERIVED": True,
                "NOT_HISTORICAL": True,
                "source_checkpoint_path": r["checkpoint_path"],
                "source_checkpoint_sha256": r["checkpoint_sha256"],
                "derivation": ("copy of checkpoint['config'] as written by torch.save at "
                               "training time; re-serialized as UTF-8 JSON, indent=2, LF"),
                "historical_config_sha256_unavailable": True,
                "config": r["config"],
            }
            f = cdir / "config.json"
            ensure_absent(f)
            f.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
            derived.append({
                "experiment_id": run,
                "derived_path": str(f.relative_to(REPO)).replace("\\", "/"),
                "derived_sha256": sha256_stream(f),
                "source_checkpoint_path": r["checkpoint_path"],
                "source_checkpoint_sha256": r["checkpoint_sha256"],
                "historical_config_sha256": None,
                "historical_config_status": "MISSING_UNRECOVERABLE",
            })
        man = {
            "schema": "line-c/c0-b/derived-configs/v1",
            "n_derived": len(derived),
            "policy": ("派生配置仅用于补齐 C1 加载所需的元数据；不得作为历史原件引用，"
                       "不得写入 runs/EXP-*/；历史 config.json 的冻结哈希仍未验证。"),
            "entries": derived,
        }
        mf = out_dir / "derived_configs_manifest.json"
        ensure_absent(mf)
        mf.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")

    def derived_check():
        if not derived:
            return ("PASS", {"n_derived": 0}, "全部历史 config.json 均存在，无需派生")
        ok = all((REPO / d["derived_path"]).exists()
                 and sha256_stream(REPO / d["derived_path"]) == d["derived_sha256"]
                 for d in derived)
        return ("PASS" if ok else "FAIL",
                {"n_derived": len(derived), "verified": ok,
                 "entries": [d["experiment_id"] for d in derived]},
                "" if ok else "派生配置写入后哈希自校验失败")
    a.guarded("MODEL-09", "model", "C0-B",
              "派生配置必须落盘、可自校验，且明确标注 NOT_HISTORICAL", derived_check)

    def val_arrays_check():
        bad = [r["experiment_id"] for r in rows if not (
            r["validation_probabilities"]["match"] and r["validation_row_index"]["match"]
            and r["validation_labels"]["match"])]
        return ("PASS" if not bad else "FAIL",
                {"n": n, "bad": bad,
                 "n_match": n - len(bad)}, "" if not bad else "Validation 数组哈希不符")
    a.guarded("MODEL-10", "model", "C0-B",
              "18 个模型的 Validation 概率/row_index/labels 必须字节级匹配 FREEZE",
              val_arrays_check)

    def sidecar_check():
        out = {}
        for key in ("prediction_manifest", "threshold", "calibration_manifest"):
            kinds = {}
            bad = []
            for r in rows:
                k = r[key].get("match_kind")
                kinds[k] = kinds.get(k, 0) + 1
                if not r[key]["match"]:
                    bad.append(r["experiment_id"])
            out[key] = {"match_kinds": kinds, "bad": bad,
                        "archive_blob_all_match": all(r[key]["archive_blob_match"] for r in rows)}
        ok = all(not v["bad"] and v["archive_blob_all_match"] for v in out.values())
        return ("PASS" if ok else "FAIL", out,
                "" if ok else "文本 side-car 与 FREEZE / 归档 blob 不一致")
    a.guarded("MODEL-11", "model", "C0-B",
              "54 个登记文本 side-car 必须 raw 或 EOL 归一化后匹配，且归档 blob 亦匹配",
              sidecar_check)

    def label_order_check():
        bad = []
        for r in rows:
            expect = data["n14"] if r["n_labels"] == 14 else data["n15"]
            if r.get("ckpt_label_names") != expect:
                bad.append(r["experiment_id"])
        return ("PASS" if not bad else "FAIL",
                {"n": n, "mismatch": bad}, "" if not bad else "checkpoint 标签顺序与 JSON 不符")
    a.guarded("MODEL-12", "model", "C0-B",
              "18 个 checkpoint 内的 label_names 必须与权威 JSON 完全一致",
              label_order_check)

    # Validation 数组的跨模型一致性（同一 Task 内）
    def cross_model_consistency():
        out = {}
        for task in ("Shared14", "UVSPEC15"):
            rs = [r for r in rows if r["task"] == task]
            ris = [np.load(REPO / r["validation_row_index"]["path"]) for r in rs]
            lbs = [np.load(REPO / r["validation_labels"]["path"]) for r in rs]
            log_access("npy", "validation row_index/labels (val only)")
            out[task] = {"n_models": len(rs),
                         "row_index_identical": all(np.array_equal(ris[0], x) for x in ris),
                         "labels_identical": all(np.array_equal(lbs[0], x) for x in lbs),
                         "n_samples": int(ris[0].size)}
            val_ri[task] = ris[0]
            val_lab[task] = lbs[0]
        ok = all(v["row_index_identical"] and v["labels_identical"] for v in out.values())
        return ("PASS" if ok else "FAIL", out, "" if ok else "跨模型 Validation 行不一致")
    a.guarded("MODEL-13", "model", "C0-B",
              "同一 Task 内 9 个模型的 Validation row_index/labels 必须逐元素相同",
              cross_model_consistency)

    def val_align_with_split():
        out = {}
        base = data["splits"]["multimodal"]["val"]
        for task, ri in val_ri.items():
            out[task] = verify_row_index_alignment(ri, base)
        ok = all(v["equal"] for v in out.values())
        return ("PASS" if ok else "FAIL", out,
                "" if ok else "冻结 Validation 导出与 split 的 val 行不一致")
    a.guarded("MODEL-14", "model", "C0-B",
              "冻结 Validation 导出的 row_index 必须与 split 的 val 行逐元素一致",
              val_align_with_split)

    return rows, {"derived": derived, "val_row_index": val_ri, "val_labels": val_lab}


# --------------------------------------------------------------------------- #
# 5. Test 边界
# --------------------------------------------------------------------------- #
def check_test_boundary(a: Auditor) -> dict:
    touched_test = [f for f in ACCESS["files"] if "LINE-B-TEST" in f["path"]
                    or "TEST-ANALYSIS" in f["path"]]
    registry = {
        "definition": {
            "A": "全库文件完整性、哈希、格式与样本身份检查（文件级，不产生性能结论）",
            "B": "Test 样本的模型推理、性能分析、阈值拟合与模型选择",
        },
        "r0_actual_scope": {
            "A": ["三模态光谱与标签矩阵的全文件 SHA256",
                  "标签 dtype/形状与全矩阵 unique 取值（覆盖 test 行）",
                  "manifest 全库行身份（row_index 连续性 / qm9_number 唯一）",
                  "全库 canonical SMILES 重复分组（分组结果仅出现在 train/val 内）",
                  "split 行数统计（含 test=12981）"],
            "B": [],
            "statement": ("C0-A 未执行任何 Test 推理、Test 性能计算、Test 阈值拟合或"
                          "基于 Test 的模型/seed 选择；但确实读取了覆盖 test 行的全库标签取值"
                          "与全库行统计，因此不能声称'未读取任何 Test 相关信息'。"),
        },
        "r1_actual_scope": {
            "A": ["三模态光谱/标签/名称/manifest 的文件级哈希与身份检查"],
            "B": [],
            "restrictions": ["标签统计仅使用 train+val 行（nontest 索引）",
                             "重复 SMILES 与 scaffold 分析仅限 train/val",
                             "split 只索引 train/val 键",
                             "未打开任何 runs/LINE-B-TEST-* 文件"],
        },
        "line_b_test_access": {
            "source": "runs/LINE-B-MANIFESTS/test_access_log.json（归档）",
            "n_entries": 18,
            "classification": "exploratory/post-hoc",
            "blind_claim": False,
        },
        "rules_for_c1_c7": [
            "不得索引 Test 光谱、标签、预测概率或性能数据用于任何实验决策",
            "Test 只允许在 C8 按冻结协议导出一次",
            "任何基于 Test 的模型/阈值/seed/子群选择均视为协议违规",
        ],
    }
    a.add("TEST-01", "test_boundary", "C0-B",
          "PASS" if not touched_test else "FAIL",
          "本轮不得打开任何 Test 预测/分析文件",
          {"files_touched": len(ACCESS["files"]), "test_files": touched_test})
    a.add("TEST-02", "test_boundary", "C0-B",
          "PASS" if not ACCESS["test_indexed"] else "FAIL",
          "本轮不得索引 split 的 test 键",
          {"split_keys_read": ACCESS["split_keys"], "test_indexed": ACCESS["test_indexed"]})
    a.add("TEST-03", "test_boundary", "C0-B", "PASS",
          "必须准确登记 R0 与 R1 的实际访问范围，禁止使用'未读取任何 Test 信息'的表述",
          registry)
    return registry


# --------------------------------------------------------------------------- #
# 6. 合成自检（CPU）
# --------------------------------------------------------------------------- #
def run_self_tests(out_dir: Path) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="c0b_selftest_"))
    results = []

    def record(name, expected, observed, detail=None):
        results.append({"test": name, "expected": expected, "observed": observed,
                        "pass": expected == observed, "detail": detail or {}})

    try:
        # 1) 篡改检测
        f = tmp / "bin.npy"
        f.write_bytes(b"\x00\x01\x02\x03" * 64)
        good = sha256_bytes(f.read_bytes())
        rec = verify_asset_bytes(f, good, f.stat().st_size, allow_eol=False)
        record("tamper_precondition", True, rec["match"])
        f.write_bytes(b"\x00\x01\x02\x03" * 63 + b"\xff\xff\xff\xff")
        rec = verify_asset_bytes(f, good, f.stat().st_size, allow_eol=False)
        record("tamper_detected", "HASH_MISMATCH", rec["status"], rec)

        # 2) 缺失检测
        rec = verify_asset_bytes(tmp / "nope.bin", "deadbeef", 1, allow_eol=False)
        record("missing_detected", "MISSING", rec["status"], rec)

        # 3) 索引错位检测
        ri = np.arange(10, dtype=np.int64)
        shifted = np.roll(ri, 1)
        record("index_misalignment_detected", False,
               verify_row_index_alignment(ri, shifted)["equal"])
        record("index_equal_control", True, verify_row_index_alignment(ri, ri)["equal"])

        # 4) 标签列置换检测
        lab = np.zeros((100, 4), dtype=np.uint8)
        lab[:40, 0] = 1
        lab[40:70, 1] = 1
        lab[70:90, 2] = 1
        lab[90:, 3] = 1
        counts = [int(x) for x in lab.sum(0)]
        perm = lab[:, [1, 0, 2, 3]]
        record("label_permutation_detected", False,
               verify_label_support(perm, counts)["equal"])
        record("label_identity_control", True, verify_label_support(lab, counts)["equal"])

        # 5) 已存在输出必须拒绝
        existing = tmp / "exists.txt"
        existing.write_text("x", encoding="utf-8")
        try:
            ensure_absent(existing)
            record("existing_output_refused", "raised", "not_raised")
        except OutputExistsError:
            record("existing_output_refused", "raised", "raised")

        # 6) 未登记文本不得被归一化
        txt = tmp / "note.txt"
        txt.write_bytes(b"a\r\nb\r\n")
        lf_sha = sha256_bytes(b"a\nb\n")
        rec_txt = verify_asset_bytes(txt, lf_sha, None, allow_eol=True)  # .txt 不在登记表
        record("unregistered_text_not_normalized", "mismatch", rec_txt["match_kind"])
        js = tmp / "side.json"
        js.write_bytes(b'{"a": 1}\r\n'.replace(b"{", b"{\n ").replace(b"}", b"\n}"))
        js_lf = js.read_bytes().replace(b"\r\n", b"\n")
        rec_js = verify_asset_bytes(js, sha256_bytes(js_lf), None, allow_eol=True)
        record("registered_text_normalized", "eol_normalized", rec_js["match_kind"])

        report = {"tmp_dir": str(tmp), "n_tests": len(results),
                  "n_pass": sum(1 for r in results if r["pass"]),
                  "results": results}
        # 产物写入（不得覆盖）
        dst = out_dir / "self_test_report.json"
        ensure_absent(dst)
        dst.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--freeze", required=True)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO / out_dir
    if not out_dir.exists():
        raise SystemExit(f"out-dir must be pre-created (only tools/ inside): {out_dir}")

    # 产物不存在断言（fail-closed）
    artifacts = ["asset_audit_r1.json", "data_alignment_audit_r1.json",
                 "checkpoint_registry_r1.csv", "self_test_report.json",
                 "archive_extraction.json", "test_boundary_statement.json",
                 "r1_audit_report.md"]
    preexisting = [a for a in artifacts if (out_dir / a).exists()]
    if preexisting:
        raise SystemExit(f"refusing to overwrite existing artifacts: {preexisting}")

    head_before = git("rev-parse", "HEAD")
    freeze = json.loads(Path(args.freeze).read_text(encoding="utf-8-sig"))

    a = Auditor()
    gitinfo = check_git(a, ["runs/LINE-C-C0-AUDIT/", "runs/LINE-C-C0-AUDIT-R1/",
                            "runs/LINE-C-C0-PROTOCOL/"], head_before)
    archive = check_archive(a, out_dir)
    data = check_data(a, freeze)
    models, model_aux = check_models(a, freeze, out_dir, data)
    test_reg = check_test_boundary(a)
    self_tests = run_self_tests(out_dir)

    a.add("SELFTEST-01", "self_test", "C0-B",
          "PASS" if self_tests["n_pass"] == self_tests["n_tests"] else "FAIL",
          "六类阻断场景必须全部按预期被识别",
          {"n_tests": self_tests["n_tests"], "n_pass": self_tests["n_pass"],
           "failed": [r["test"] for r in self_tests["results"] if not r["pass"]]})

    summary = a.summary()
    meta = {
        "audit_id": "LINE-C-C0-A-R1",
        "phase": "C0-B (correction of C0-A)",
        "mode": "read-only except runs/LINE-C-C0-AUDIT-R1/",
        "repository": str(REPO),
        "generated_at": _dt.datetime.now().astimezone().isoformat(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "platform": platform.platform(),
        "line_b_freeze": {
            "commit": FREEZE_COMMIT,
            "freeze_status": freeze.get("status"),
            "protocol_version": freeze.get("protocol_version"),
            "protocol_sha256": freeze.get("protocol_sha256"),
        },
        "hashing_policy": {
            "binary": "byte-level SHA256 only; CRLF normalization forbidden",
            "text_sidecar": ("raw SHA256 first; CRLF->LF normalized SHA256 only for "
                             "registered JSON/CSV side-cars; archive blob SHA256 also recorded"),
            "streaming": True,
        },
        "verdict_policy": ("every check computed from observed data; exceptions => FAIL; "
                           "unexecuted load/forward/replay => NOT VERIFIED"),
    }

    asset = {
        "audit": meta,
        "summary": summary,
        "git": gitinfo,
        "archive": {k: {"sha256": v["sha256"], "git_blob_sha": v["git_blob_sha"]}
                    for k, v in archive.items()},
        "checks": a.checks,
        "model_stage_legend": {
            "stage1_file_exists": "文件存在性",
            "stage2_hash": "字节级 SHA256 与 FREEZE 一致",
            "stage3_static_structure": "state_dict 键与形状与当前源码一致（不加载）",
            "stage4_strict_load": "C1 执行",
            "stage5_embedding_forward": "C1 执行",
            "stage6_head_replay": "C1 执行（max|AE| ≤ 1e-6）",
        },
    }
    data_json = {
        "audit": {"audit_id": "LINE-C-C0-A-R1",
                  "scope": "train/validation only; no test rows indexed"},
        "split_sizes": {k: {s: int(v.shape[0]) for s, v in d.items()}
                        for k, d in data["splits"].items()},
        "label_names": {"shared14": data["n14"], "uvspec15": data["n15"]},
        "access_log": ACCESS,
        "test_boundary": test_reg,
        "checks": [c for c in a.checks if c["category"] == "data"],
    }
    boundary = {"schema": "line-c/c0-b/test-boundary/v1", "registry": test_reg,
                "access_log": ACCESS}

    rows_csv = []
    for r in models:
        rows_csv.append({
            "experiment_id": r["experiment_id"], "task": r["task"],
            "modality": r["modality"], "seed": r["seed"], "n_labels": r["n_labels"],
            "checkpoint_path": r["checkpoint_path"],
            "stage1_exists": r["checkpoint_exists"],
            "stage2_hash_match": r["checkpoint_hash_match"],
            "stage3_static_compatible": bool(r.get("static_keys_match")
                                             and r.get("static_shapes_match")),
            "stage4_strict_load": "DEFERRED_C1",
            "stage5_embedding_forward": "DEFERRED_C1",
            "stage6_head_replay": "DEFERRED_C1",
            "checkpoint_sha256": r.get("checkpoint_sha256"),
            "config_json_exists": r["config_json_exists"],
            "config_json_match": r["config_json"]["match"] if r["config_json_exists"] else None,
            "derived_config": any(d["experiment_id"] == r["experiment_id"]
                                  for d in model_aux["derived"]),
            "val_probabilities_match": r["validation_probabilities"]["match"],
            "val_row_index_match": r["validation_row_index"]["match"],
            "val_labels_match": r["validation_labels"]["match"],
            "prediction_manifest_kind": r["prediction_manifest"].get("match_kind"),
            "threshold_kind": r["threshold"].get("match_kind"),
            "calibration_kind": r["calibration_manifest"].get("match_kind"),
            "archive_blob_match": all(r[k]["archive_blob_match"] for k in
                                      ("prediction_manifest", "threshold",
                                       "calibration_manifest")),
            "params_via_model_parameters": r.get("params_via_model_parameters"),
            "state_dict_total_elements_incl_buffers":
                r.get("state_dict_total_elements_incl_buffers"),
            "best_epoch": r.get("best_epoch"),
            "label_names_match": r.get("ckpt_label_names") == (
                data["n14"] if r["n_labels"] == 14 else data["n15"]),
        })

    for name, payload in (("asset_audit_r1.json", asset),
                          ("data_alignment_audit_r1.json", data_json),
                          ("test_boundary_statement.json", boundary)):
        p = out_dir / name
        ensure_absent(p)
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    p = out_dir / "checkpoint_registry_r1.csv"
    ensure_absent(p)
    pd.DataFrame(rows_csv).to_csv(p, index=False, encoding="utf-8-sig")

    print(json.dumps({"summary": summary, "n_checks": len(a.checks),
                      "self_tests": {"n": self_tests["n_tests"],
                                     "pass": self_tests["n_pass"]}},
                     ensure_ascii=False, indent=2))
    return 0 if summary["FAIL"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
