"""C-1 授权守卫实际测试（合成资产；不读取真实 Test、不加载模型）。"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import c8_authorization as A  # noqa: E402

REPO = Path(r"E:\Projects\曦源计划\数据\SpectraDB")
OUT = REPO / "runs/LINE-C-C8-UNIT-C1"
TMP = OUT / "tmp"


def sha(p: Path) -> str:
    return A.sha256_file(p)


def build():
    shutil.rmtree(TMP, ignore_errors=True)
    root = TMP / "assets"
    (root / "models").mkdir(parents=True)
    (root / "deps").mkdir(parents=True)
    proto = A.load_protocol_identity(REPO)
    assets = []
    for eid in proto["trained"]:
        ck = root / "models" / f"{eid}.pt"
        ck.write_bytes(b"checkpoint-" + eid.encode())
        cfg = root / "models" / f"{eid}.json"
        cfg.write_text(json.dumps({"experiment_id": eid,
                                   "params": proto["params"][eid]}), encoding="utf-8")
        assets.append({"path": str(ck.relative_to(root)), "sha256": sha(ck),
                       "bytes": ck.stat().st_size, "role": "checkpoint"})
        assets.append({"path": str(cfg.relative_to(root)), "sha256": sha(cfg),
                       "bytes": cfg.stat().st_size, "role": "config"})
    thr = root / "deps" / "thresholds.json"
    thr.write_text(json.dumps({"thresholds": {"a": 0.5}}), encoding="utf-8")
    dep = root / "deps" / "split.npz"
    dep.write_bytes(b"split-bytes")
    freeze = {"schema": A.FREEZE_SCHEMA, "status": "FROZEN",
              "protocol_sha256": A.PROTOCOL_SHA, "matrix_sha256": A.MATRIX_SHA,
              "created_at": "2026-12-11T01:00:00+08:00",
              "ids": {"trained": proto["trained"], "c8": proto["c8"],
                      "excluded": proto["excluded"]},
              "assets": {"models": assets,
                         "threshold": {"path": str(thr.relative_to(root)),
                                       "sha256": sha(thr),
                                       "bytes": thr.stat().st_size,
                                       "role": "threshold_registry"},
                         "dependency": {"path": str(dep.relative_to(root)),
                                        "sha256": sha(dep),
                                        "bytes": dep.stat().st_size,
                                        "role": "data_dependency"}}}
    fz = root / "freeze.json"
    fz.write_text(json.dumps(freeze), encoding="utf-8")
    out_dir = TMP / "out"
    approval = {"schema": A.APPROVAL_SCHEMA, "approved_by": "SYNTHETIC_TEST_ONLY",
                "approved_at": "2026-12-11T02:00:00+08:00", "scope": A.SCOPE,
                "freeze_sha256": sha(fz),
                "output_dir": str(out_dir.relative_to(REPO)), "synthetic": True}
    ap = root / "approval.json"
    ap.write_text(json.dumps(approval), encoding="utf-8")
    return {"root": root, "freeze": freeze, "fz": fz, "ap": ap,
            "approval": approval, "out": out_dir, "thr": thr, "dep": dep,
            "proto": proto}


def case(name, fn, expect):
    try:
        fn()
        return {"case": name, "expected": expect, "rejected": False, "pass": False}
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        return {"case": name, "expected": expect, "actual": msg,
                "rejected": True, "pass": expect in msg}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b = build()
    root, proto = b["root"], b["proto"]
    res = []

    def ok_freeze(fz=None):
        return A.validate_freeze(fz or b["freeze"], proto, root)

    def ok_approval(ap=None, allow=True):
        return A.validate_approval(ap or b["approval"], b["fz"], b["out"],
                                   allow_synthetic=allow)

    good = {}
    try:
        ok_freeze(); ok_approval()
        good = {"freeze_ok": True, "approval_ok": True}
    except Exception as e:  # noqa: BLE001
        good = {"error": str(e)}
    res.append({"case": "positive_synthetic_authorization",
                "pass": bool(good.get("freeze_ok") and good.get("approval_ok")),
                "actual": good})

    def mut(**kw):
        f = json.loads(json.dumps(b["freeze"])); f.update(kw); return f
    res.append(case("missing_approval",
                    lambda: A.load_json_strict(TMP / "nope.json"), "No such file"))
    res.append(case("empty_approver",
                    lambda: ok_approval(dict(b["approval"], approved_by="  ")),
                    "approved_by empty"))
    res.append(case("bad_time",
                    lambda: ok_approval(dict(b["approval"], approved_at="not-a-date")),
                    "not a valid ISO"))
    res.append(case("wrong_freeze_binding",
                    lambda: ok_approval(dict(b["approval"], freeze_sha256="0" * 64)),
                    "not bound"))
    res.append(case("status_not_frozen",
                    lambda: ok_freeze(mut(status="CANDIDATE")), "is not FROZEN"))
    res.append(case("fictional_144_ids", lambda: ok_freeze(mut(ids={
        "trained": [f"FAKE-{i}" for i in range(144)], "c8": proto["c8"],
        "excluded": proto["excluded"]})), "trained does not match"))
    res.append(case("wrong_180_set", lambda: ok_freeze(mut(ids={
        "trained": proto["trained"], "c8": proto["c8"][:-1],
        "excluded": proto["excluded"]})), "c8 does not match"))
    res.append(case("wrong_12_set", lambda: ok_freeze(mut(ids={
        "trained": proto["trained"], "c8": proto["c8"],
        "excluded": proto["excluded"][:-1]})), "excluded does not match"))
    ck = root / "models" / f"{proto['trained'][0]}.pt"
    o = ck.read_bytes(); ck.write_bytes(b"X" + o[1:])
    res.append(case("checkpoint_sha", lambda: ok_freeze(), "asset sha mismatch"))
    ck.write_bytes(o)
    cfg = root / "models" / f"{proto['trained'][0]}.json"
    oc = cfg.read_bytes(); cfg.write_bytes(b"X" + oc[1:])
    res.append(case("config_sha", lambda: ok_freeze(), "asset sha mismatch"))
    cfg.write_bytes(oc)
    ot = b["thr"].read_bytes(); b["thr"].write_bytes(b"X" + ot[1:])
    res.append(case("threshold_sha", lambda: ok_freeze(), "asset sha mismatch"))
    b["thr"].write_bytes(ot)
    od = b["dep"].read_bytes(); b["dep"].unlink()
    res.append(case("missing_dependency", lambda: ok_freeze(), "asset missing"))
    b["dep"].write_bytes(od)
    res.append(case("empty_assets", lambda: ok_freeze(mut(assets={})),
                    "empty asset table"))
    bad = TMP / "bad_repo"
    (bad / "runs/LINE-C-C0-PROTOCOL-FINAL").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO / "runs/LINE-C-C0-PROTOCOL-FINAL/FREEZE.json",
                    bad / "runs/LINE-C-C0-PROTOCOL-FINAL/FREEZE.json")
    (bad / "runs/LINE-C-C0-PROTOCOL-FINAL/experiment_matrix.csv").write_text(
        "broken", encoding="utf-8")
    res.append(case("matrix_sha", lambda: A.load_protocol_identity(bad),
                    "matrix sha mismatch"))
    conflict = TMP / "conflict_out"; conflict.mkdir(parents=True, exist_ok=True)
    res.append(case("output_conflict", lambda: A.prepare_output_root(conflict),
                    "output dir exists"))
    lock = TMP / "exec.lock"
    A.claim_execution(lock, {"identity": "LINE-C-C8"})
    res.append(case("duplicate_lock",
                    lambda: A.claim_execution(lock, {"identity": "LINE-C-C8"}),
                    "already claimed"))
    res.append(case("synthetic_in_real_namespace", lambda: ok_approval(allow=False),
                    "synthetic approval"))
    dup = TMP / "dup.json"; dup.write_text('{"a":1,"a":2}', encoding="utf-8")
    res.append(case("duplicate_json_key", lambda: A.load_json_strict(dup),
                    "duplicate json key"))
    res.append(case("path_escape", lambda: A.verify_assets(
        {"path": "../escape.txt", "sha256": "0" * 64}, root), "path escape"))

    sm, st = [], TMP / "state.json"
    def step(new, expect=None):
        try:
            A.transition(st, new)
            sm.append({"to": new, "rejected": False})
        except Exception as e:  # noqa: BLE001
            sm.append({"to": new, "rejected": True, "actual": str(e),
                       "pass": expect is not None and expect in str(e)})
    step("STARTED"); step("PREDICTIONS_COMPLETE"); step("STATS_COMPLETE")
    step("COMPLETED"); step("STARTED", "COMPLETED is terminal")
    st2 = TMP / "state2.json"
    A.transition(st2, "STARTED"); A.transition(st2, "FAILED", "boom")
    try:
        A.transition(st2, "STARTED"); failed = False
    except Exception as e:  # noqa: BLE001
        failed = "FAILED" in str(e)

    lk = TMP / "concurrent.lock"
    worker = str(REPO / "training/line_c/_c1_lock_worker.py")
    ps = [subprocess.Popen([sys.executable, worker, str(lk)],
                           stdout=subprocess.PIPE, text=True) for _ in range(2)]
    got = []
    for p in ps:
        out, _ = p.communicate(timeout=120)
        got.append((out or "").strip().splitlines()[-1] if out.strip() else "error")
    conc = {"results": got, "n_ok": got.count("ok"), "pass": got.count("ok") == 1}

    pay = {"schema": "line-c/c8-unit-c1/authorization-tests/v1", "n": len(res),
           "n_pass": sum(1 for r in res if r["pass"]), "results": res}
    (OUT / "authorization_tests.json").write_text(
        json.dumps(pay, ensure_ascii=False, indent=2), encoding="utf-8")
    sm_ok = all(s.get("pass", True) for s in sm) and failed
    (OUT / "state_machine_tests.json").write_text(json.dumps(
        {"steps": sm, "failed_kept": failed, "pass": sm_ok},
        ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "concurrent_lock_test.json").write_text(json.dumps(conc, indent=2),
                                                   encoding="utf-8")
    (OUT / "protocol_identity.json").write_text(json.dumps({
        "protocol_sha256": A.PROTOCOL_SHA, "matrix_sha256": A.MATRIX_SHA,
        "n_trained": len(proto["trained"]), "n_c8": len(proto["c8"]),
        "n_excluded": len(proto["excluded"])}, indent=2), encoding="utf-8")
    lock_ok = {
        "c8_runner.py": sha(REPO / "training/line_c/c8_runner.py") ==
        "1d947368ae30944ba2e2ce4dc5c17c3afba2e7cbfaeddcc7c4f78ba21383bc4b",
        "c8_statistics.py": sha(REPO / "training/line_c/c8_statistics.py") ==
        "9702713c21072e52370c756c8171c2fa5df9d461cb24ba4f63528cd30f19e1be",
        "c8_unit_b_output.py": sha(REPO / "training/line_c/c8_unit_b_output.py") ==
        "663d2edf01648923b19f96ddca3b543951e27c124db0c3368ba5cb89d2f4b37d"}
    (OUT / "code_hashes.json").write_text(json.dumps({
        "c8_authorization.py": sha(REPO / "training/line_c/c8_authorization.py"),
        "locked_unchanged": lock_ok}, indent=2), encoding="utf-8")
    ok = pay["n"] == pay["n_pass"] and sm_ok and conc["pass"] and all(lock_ok.values())
    acc = {"schema": "line-c/c8-unit-c1/acceptance/v1",
           "authorization": f"{pay['n_pass']}/{pay['n']}",
           "state_machine": sm_ok, "concurrent_lock": conc["pass"],
           "locked_unchanged": lock_ok,
           "status": "PASS" if ok else "FAIL"}
    (OUT / "acceptance.json").write_text(json.dumps(acc, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    print(json.dumps({"authorization": acc["authorization"],
                      "failed": [r["case"] for r in res if not r["pass"]],
                      "state_machine": sm_ok, "concurrent": conc,
                      "status": acc["status"]}, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
