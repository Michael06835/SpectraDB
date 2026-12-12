"""Line C · C8 授权与一次性执行保护（工作单元 C-1）。

只读权威协议身份；不读取真实 Test、不加载模型、不在 import 阶段读科研数据。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import PureWindowsPath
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
        if not isinstance(s, str):
            raise ValueError("not a string")
        dt = datetime.fromisoformat(s)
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


# C-1 deliberately accepts only one explicit asset format. Real policy is C-4.
def _safe_path(root, rel):
    if not isinstance(rel, str) or not rel.strip():
        raise AuthError('invalid relative path')
    p = Path(rel.replace('\\', '/'))
    if p.is_absolute() or PureWindowsPath(rel).drive or '..' in p.parts:
        raise AuthError('path escape or absolute path')
    root = Path(root).resolve()
    target = (root / p).resolve()
    if root not in target.parents:
        raise AuthError('path escapes root')
    return target


def verify_assets(assets, root):
    root = Path(root)
    if not root.is_dir():
        raise AuthError('asset root missing')
    if not isinstance(assets, list) or not assets:
        raise AuthError('empty or unsupported asset table; use explicit list')
    seen = set()
    for a in assets:
        if not isinstance(a, dict) or not {'path','sha256','bytes','role'} <= a.keys():
            raise AuthError('asset record missing fields')
        p = _safe_path(root, a['path'])
        key = os.path.normcase(str(p))
        if key in seen:
            raise AuthError('duplicate asset path')
        seen.add(key)
        if not p.is_file():
            raise AuthError(f"asset missing or not regular: {a['path']}")
        if type(a['bytes']) is not int or p.stat().st_size != a['bytes']:
            raise AuthError(f"asset size mismatch: {a['path']}")
        if not isinstance(a['sha256'], str) or not re.fullmatch(r'[0-9a-f]{64}', a['sha256']):
            raise AuthError('invalid asset sha')
        if sha256_file(p) != a['sha256']:
            raise AuthError(f"asset sha mismatch: {a['path']}")
    return {'n_assets': len(seen)}


def validate_freeze(freeze, protocol, root, now=None):
    if freeze.get('schema') != FREEZE_SCHEMA or freeze.get('status') != 'FROZEN':
        raise AuthError('freeze schema or status is not FROZEN')
    if freeze.get('synthetic') is not True:
        raise AuthError('C-1 only supports synthetic freeze')
    if freeze.get('protocol_sha256') != PROTOCOL_SHA or freeze.get('matrix_sha256') != MATRIX_SHA:
        raise AuthError('freeze protocol binding mismatch')
    created = _parse_dt(freeze.get('created_at'), 'freeze.created_at')
    if created > (now or datetime.now(timezone.utc)):
        raise AuthError('future freeze time')
    ids = freeze.get('ids', {})
    for key in ('trained', 'c8', 'excluded'):
        got = ids.get(key)
        if not isinstance(got,list) or not all(isinstance(x,str) for x in got) or sorted(got) != protocol[key]:
            raise AuthError(f'freeze {key} does not match authoritative set')
    assets = freeze.get('assets')
    info = verify_assets(assets, root)
    models = {r: {} for r in ('checkpoint','config')}
    counts = {'threshold_registry':0,'data_dependency':0}
    for a in assets:
        role = a['role']
        if role in models:
            eid = a.get('experiment_id')
            if eid not in protocol['trained'] or eid in models[role]:
                raise AuthError('model asset identity mismatch')
            if type(a.get('trainable_params')) is not int or a['trainable_params'] != protocol['params'][eid]:
                raise AuthError('model parameter mismatch')
            models[role][eid] = a
            if role == 'config':
                cfg = load_json_strict(_safe_path(root, a['path']))
                if cfg.get('experiment_id') != eid or type(cfg.get('params')) is not int or cfg['params'] != protocol['params'][eid]:
                    raise AuthError('config identity or parameter mismatch')
        elif role in counts:
            counts[role] += 1
        else:
            raise AuthError('unsupported synthetic asset role')
    for role, m in models.items():
        if set(m) != set(protocol['trained']):
            raise AuthError(f'incomplete {role} coverage')
    if counts != {'threshold_registry':1,'data_dependency':1}:
        raise AuthError('missing or duplicate required dependency role')
    return {'created_at': created, **info}


def validate_approval(approval, freeze_path, out_dir, allow_synthetic=False, now=None):
    if approval.get('schema') != APPROVAL_SCHEMA:
        raise AuthError('approval schema mismatch')
    who = approval.get('approved_by')
    if not isinstance(who,str) or not who.strip():
        raise AuthError('approved_by empty or not a string')
    if type(approval.get('synthetic')) is not bool:
        raise AuthError('synthetic must be boolean')
    if not allow_synthetic:
        raise AuthError('real execution disabled at C-1')
    if approval['synthetic'] is not True or who != 'SYNTHETIC_TEST_ONLY':
        raise AuthError('synthetic-only approval required')
    at = _parse_dt(approval.get('approved_at'), 'approval.approved_at')
    fz = load_json_strict(freeze_path)
    created = _parse_dt(fz.get('created_at'), 'freeze.created_at')
    cur = now or datetime.now(timezone.utc)
    if not created <= at <= cur:
        raise AuthError('approval time outside freeze-to-now interval')
    if approval.get('scope') != SCOPE:
        raise AuthError('approval scope mismatch')
    if approval.get('freeze_sha256') != sha256_file(freeze_path):
        raise AuthError('approval not bound to this freeze sha')
    if not isinstance(approval.get('output_dir'), str) or Path(approval['output_dir']).resolve() != Path(out_dir).resolve():
        raise AuthError('approval output_dir mismatch')
    return at


def prepare_output_root(out_dir):
    try:
        Path(out_dir).mkdir(parents=True, exist_ok=False)
    except FileExistsError as e:
        raise AuthError('output dir exists') from e
    return Path(out_dir)


def _claim_execution(lock_path, payload):
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode('utf-8')
    try:
        with open(lock_path, 'xb') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
    except FileExistsError as e:
        raise AuthError('execution lock already claimed') from e


def _write_state(path, payload):
    tmp = path.with_suffix('.tmp')
    with open(tmp, 'x', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def authorize_and_claim(repo, freeze_path, approval_path, out_dir, *, synthetic=False):
    # repo is the trusted isolated fixture root, not a user-selected lock directory.
    # Real execution is intentionally disabled until C-4 supplies its asset policy.
    if synthetic is not True:
        raise AuthError('real execution disabled at C-1')
    repo = Path(repo).resolve()
    if not (repo / 'SYNTHETIC_TEST_ONLY').is_file():
        raise AuthError('isolated synthetic root required')
    freeze_path, approval_path, out_dir = (Path(x).resolve() for x in (freeze_path, approval_path, out_dir))
    if any(repo not in p.parents for p in (freeze_path,approval_path,out_dir)):
        raise AuthError('path escapes synthetic root')
    proto = load_protocol_identity(repo)
    freeze = load_json_strict(freeze_path)
    validate_freeze(freeze,proto,freeze_path.parent)
    validate_approval(load_json_strict(approval_path),freeze_path,out_dir,True)
    if out_dir.exists():
        raise AuthError('output dir exists')
    lock = repo / '.c8-synthetic-execution.lock'
    binding = {'identity': 'LINE_C_C8_SYNTHETIC_ONCE', 'output_dir':str(out_dir),
               'freeze_sha256':sha256_file(freeze_path),'approval_sha256':sha256_file(approval_path)}
    _claim_execution(lock,binding)
    # Never remove the lock on failure. A surviving lock itself blocks retry.
    try:
        prepare_output_root(out_dir)
        record = {'binding':binding,'lock_sha256':sha256_file(lock),
                  'state':'STARTED','history':[{'state':'STARTED','at':datetime.now(timezone.utc).isoformat(),'reason':''}]}
        _write_state(out_dir/'state.json',record)
    except Exception as e:
        with open(repo/'.c8-synthetic-init-failure.json','x',encoding='utf-8') as f:
            json.dump({'binding':binding,'error':repr(e)},f)
        raise
    return record


def transition(repo, out_dir, new_state, reason=''):
    repo, out_dir = Path(repo).resolve(),Path(out_dir).resolve()
    lock = repo/'.c8-synthetic-execution.lock'
    if not lock.is_file():
        raise AuthError('execution lock missing')
    binding = load_json_strict(lock)
    if binding.get('output_dir') != str(out_dir):
        raise AuthError('execution output binding mismatch')
    path = out_dir/'state.json'
    if not path.is_file():
        raise AuthError('execution state missing')
    rec = load_json_strict(path)
    cur = rec.get('state')
    if rec.get('binding') != binding or rec.get('lock_sha256') != sha256_file(lock) or cur not in STATES:
        raise AuthError('invalid execution state or binding')
    hist = rec.get('history')
    if not isinstance(hist,list) or not hist or hist[-1].get('state') != cur:
        raise AuthError('invalid execution history')
    if cur in ('COMPLETED','FAILED'):
        raise AuthError(f'{cur} is terminal')
    if new_state != 'FAILED' and FORWARD.get(cur) != new_state:
        raise AuthError(f'illegal transition {cur} -> {new_state}')
    rec['state'] = new_state
    hist.append({'state':new_state,'at':datetime.now(timezone.utc).isoformat(),'reason':reason})
    _write_state(path,rec)
    return rec
