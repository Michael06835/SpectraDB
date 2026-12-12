"""Line C · C8 授权与一次性执行保护（工作单元 C-1）。

只读权威协议身份；不读取真实 Test、不加载模型、不在 import 阶段读科研数据。
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

PROTOCOL_SHA = "120a27cc5943216535a20a9300236b5fdbf4cb64904e9b4383900fe62c08b9d8"
MATRIX_SHA = "84a4e1a768a7fa39d2e44d72b05b4555f59871867a75b2ba97dd1f7f1e30f831"
FREEZE_SCHEMA = "line-c/c8/model-freeze/v1"
APPROVAL_SCHEMA = "line-c/c8/approval/v1"
SCOPE = "LINE_C_C8_TEST_ONCE"
STATES = ("STARTED", "PREDICTIONS_COMPLETE", "STATS_COMPLETE", "COMPLETED", "FAILED")
FORWARD = {"STARTED": "PREDICTIONS_COMPLETE",
           "PREDICTIONS_COMPLETE": "STATS_COMPLETE",
           "STATS_COMPLETE": "COMPLETED"}


class AuthError(RuntimeError):
    pass


def _no_dup(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise AuthError(f"duplicate json key: {k!r}")
        out[k] = v
    return out


def load_json_strict(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"),
                      object_pairs_hook=_no_dup)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def _parse_dt(s, label):
    try:
        dt = datetime.fromisoformat(str(s))
    except Exception:  # noqa: BLE001
        raise AuthError(f"{label} not a valid ISO datetime")
    if dt.tzinfo is None:
        raise AuthError(f"{label} must carry timezone")
    return dt.astimezone(timezone.utc)


def load_protocol_identity(repo: Path):
    repo = Path(repo)
    pf = repo / "runs/LINE-C-C0-PROTOCOL-FINAL/FREEZE.json"
    mf = repo / "runs/LINE-C-C0-PROTOCOL-FINAL/experiment_matrix.csv"
    if not pf.exists() or not mf.exists():
        raise AuthError("protocol files missing")
    if sha256_file(pf) != PROTOCOL_SHA:
        raise AuthError("protocol FREEZE sha mismatch")
    if sha256_file(mf) != MATRIX_SHA:
        raise AuthError("experiment matrix sha mismatch")
    import csv
    with open(mf, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 192:
        raise AuthError(f"matrix must have 192 rows, got {len(rows)}")
    trained, c8, excluded = [], [], []
    params = {}
    for r in rows:
        eid = r["experiment_id"]
        if eid in params:
            raise AuthError(f"duplicate experiment id {eid}")
        params[eid] = int(r["trainable_params"])
        rule = r["evaluation_rule"]
        if r["trained"].strip().lower() == "yes":
            trained.append(eid)
        if rule == "C7_validation_freeze;C8_test_once":
            c8.append(eid)
        elif rule == "C7_validation_only_mechanism_analysis":
            excluded.append(eid)
    if len(trained) != 144 or len(set(trained)) != 144:
        raise AuthError("trained set must be 144 unique")
    if len(c8) != 180 or len(set(c8)) != 180:
        raise AuthError("C8 set must be 180 unique")
    if len(excluded) != 12 or len(set(excluded)) != 12:
        raise AuthError("excluded set must be 12 unique")
    if not set(trained) <= set(c8):
        raise AuthError("trained must be subset of C8 set")
    return {"protocol_sha256": PROTOCOL_SHA, "matrix_sha256": MATRIX_SHA,
            "trained": sorted(trained), "c8": sorted(c8),
            "excluded": sorted(excluded), "params": params}


def _collect_assets(node, out):
    if isinstance(node, dict):
        if {"path", "sha256"} <= set(node):
            out.append(node)
        else:
            for v in node.values():
                _collect_assets(v, out)
    elif isinstance(node, list):
        for v in node:
            _collect_assets(v, out)
    elif isinstance(node, str):
        return


def _safe_path(root: Path, rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute():
        raise AuthError(f"absolute path not allowed: {rel}")
    if ".." in p.parts:
        raise AuthError(f"path escape not allowed: {rel}")
    target = (root / p).resolve()
    root_r = root.resolve()
    if root_r != target and root_r not in target.parents:
        raise AuthError(f"path escapes root: {rel}")
    return target


def verify_assets(assets, root: Path, strict: bool = True) -> dict:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    flat = []
    _collect_assets(assets, flat)
    # 支持 {path: sha256} 映射
    if isinstance(assets, dict):
        for k, v in assets.items():
            if isinstance(v, str) and len(v) == 64 and "path" not in assets:
                flat.append({"path": k, "sha256": v})
    if not flat:
        raise AuthError("empty asset table")
    total = 0
    for a in flat:
        rel = str(a["path"])
        p = _safe_path(root, rel)
        if not p.exists():
            raise AuthError(f"asset missing: {rel}")
        if root.resolve() not in p.resolve().parents and p.resolve() != root.resolve():
            raise AuthError(f"asset outside root: {rel}")
        size = p.stat().st_size
        if int(a.get("bytes", size)) != size:
            raise AuthError(f"asset size mismatch: {rel}")
        if sha256_file(p) != a["sha256"]:
            raise AuthError(f"asset sha mismatch: {rel}")
        total += 1
    return {"n_assets": total}


def validate_freeze(freeze, protocol, root: Path, strict: bool = True):
    if freeze.get("schema") != FREEZE_SCHEMA:
        raise AuthError("freeze schema mismatch")
    if freeze.get("status") != "FROZEN":
        raise AuthError(f"freeze status {freeze.get('status')!r} is not FROZEN")
    if freeze.get("protocol_sha256") != PROTOCOL_SHA:
        raise AuthError("freeze not bound to C0 protocol")
    if freeze.get("matrix_sha256") != MATRIX_SHA:
        raise AuthError("freeze not bound to experiment matrix")
    created = _parse_dt(freeze.get("created_at"), "freeze.created_at")
    ids = freeze.get("ids") or {}
    for key in ("trained", "c8", "excluded"):
        got = list(ids.get(key) or [])
        want = protocol[key]
        if len(set(got)) != len(got):
            raise AuthError(f"freeze {key} contains duplicates")
        if sorted(got) != want:
            raise AuthError(f"freeze {key} does not match authoritative set")
    assets = freeze.get("assets") or {}
    info = verify_assets(assets, root)
    return {"created_at": created, "n_assets": info["n_assets"]}


def validate_approval(approval, freeze_path: Path, out_dir: Path,
                      allow_synthetic: bool = False, now=None):
    if approval.get("schema") != APPROVAL_SCHEMA:
        raise AuthError("approval schema mismatch")
    who = str(approval.get("approved_by", "")).strip()
    if not who:
        raise AuthError("approved_by empty")
    at = _parse_dt(approval.get("approved_at"), "approval.approved_at")
    cur = now or datetime.now(timezone.utc)
    if at > cur:
        raise AuthError("approval time is in the future")
    if approval.get("scope") != SCOPE:
        raise AuthError("approval scope mismatch")
    if approval.get("freeze_sha256") != sha256_file(freeze_path):
        raise AuthError("approval not bound to this freeze sha")
    od = approval.get("output_dir")
    if not od:
        raise AuthError("approval output_dir missing")
    if Path(str(od)).resolve() != Path(out_dir).resolve():
        raise AuthError("approval output_dir mismatch")
    synth = bool(approval.get("synthetic", False))
    if synth and not allow_synthetic:
        raise AuthError("synthetic approval cannot authorize real execution")
    if (not synth) and allow_synthetic:
        raise AuthError("real approval refused in synthetic-only test namespace")
    return at


def prepare_output_root(out_dir: Path):
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise AuthError("output dir exists")
    out_dir.mkdir(parents=True, exist_ok=False)
    return out_dir


def claim_execution(lock_path: Path, payload: dict):
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        raise AuthError("execution lock already claimed")
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    return {"lock": str(lock_path), "sha256": hashlib.sha256(data).hexdigest()}


def transition(state_path: Path, new_state: str, reason: str = ""):
    state_path = Path(state_path)
    cur = None
    if state_path.exists():
        cur = load_json_strict(state_path).get("state")
    if new_state not in STATES:
        raise AuthError(f"unknown state {new_state}")
    if cur is None:
        if new_state != "STARTED":
            raise AuthError("first state must be STARTED")
    elif cur == "FAILED":
        raise AuthError("FAILED states cannot transition automatically")
    elif cur == "COMPLETED":
        raise AuthError("COMPLETED is terminal")
    elif new_state == "FAILED":
        pass
    elif FORWARD.get(cur) != new_state:
        raise AuthError(f"illegal transition {cur} -> {new_state}")
    payload = {"state": new_state, "prev": cur, "reason": reason,
               "at": datetime.now(timezone.utc).isoformat()}
    tmp = state_path.with_suffix(".tmp")
    with open(tmp, "x", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False, indent=2))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, state_path)
    return payload
