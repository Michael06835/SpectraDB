import hashlib, json, sys
from pathlib import Path

R = Path(r"E:\Projects\曦源计划\数据\SpectraDB")
OUT = R / "runs/LINE-C-C8-TEST-PREDICTIONS"
sys.path.insert(0, str(R))
import numpy as np


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


cond = sorted((OUT / "conditions").iterdir())
state = json.loads((OUT / "state.json").read_text(encoding="utf-8"))
scaf = np.load(OUT / "scaffold_ids.npy", allow_pickle=True)
draws = np.load(OUT / "scaffold_draw_matrix.npy")
enc = sorted((OUT / "encoder_probabilities").glob("*.npy"))

issues = []
rows_ref = None
labels_ref = None
main = aux = gate = thr = 0
for d in cond:
    eid = d.name
    p = np.load(d / "probabilities.npy")
    ri = np.load(d / "row_index.npy")
    y = np.load(d / "labels.npy")
    names = json.loads((d / "label_names.json").read_text(encoding="utf-8"))
    if not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()):
        issues.append(f"prob range/finite {eid}")
    if p.dtype != np.float32 or p.ndim != 2 or p.shape[0] != 12981:
        issues.append(f"prob shape {eid}")
    if len(names) != p.shape[1]:
        issues.append(f"label names {eid}")
    if rows_ref is None:
        rows_ref = ri
    elif not np.array_equal(ri, rows_ref):
        issues.append(f"row index mismatch {eid}")
    if labels_ref is None:
        labels_ref = {}
    key = y.shape[1]
    if key not in labels_ref:
        labels_ref[key] = y
    elif not np.array_equal(y, labels_ref[key]):
        issues.append(f"labels mismatch {eid}")
    if (d / "thresholds.npy").exists():
        t = np.load(d / "thresholds.npy")
        if t.shape != (p.shape[1],) or not np.isfinite(t).all():
            issues.append(f"thresholds {eid}")
        thr += 1
    main += 1
    if (d / "aux_probabilities.npy").exists():
        aux += 1
    if (d / "gate.npy").exists():
        gate += 1

assets = {}
for p in sorted(OUT.rglob("*")):
    if p.is_file():
        assets[str(p.relative_to(OUT)).replace("\\", "/")] = {
            "bytes": p.stat().st_size, "sha256": sha(p)}
(OUT / "asset_sha256.json").write_text(json.dumps({
    "schema": "line-c/c8/test-predictions-assets/v1",
    "root": str(OUT.relative_to(R)), "n_files": len(assets),
    "files": assets}, ensure_ascii=False, indent=2), encoding="utf-8")

rep = {
    "schema": "line-c/c8/test-predictions-verification/v1",
    "state": state["state"],
    "rows": int(len(rows_ref)),
    "n_main": main, "n_aux": aux, "n_gate": gate,
    "n_thresholds": thr, "n_encoder": len(enc),
    "n_scaffolds": int(len(scaf)), "draw_shape": list(draws.shape),
    "issues": issues,
    "checks": {
        "state_predictions_complete": state["state"] == "PREDICTIONS_COMPLETE",
        "rows_12981": int(len(rows_ref)) == 12981,
        "main_180": main == 180, "aux_36": aux == 36, "gate_72": gate == 72,
        "thresholds_180": thr == 180, "encoder_18": len(enc) == 18,
        "scaffolds_2853": int(len(scaf)) == 2853,
        "draw_2000x2853": list(draws.shape) == [2000, 2853],
        "no_issues": not issues},
}
rep["pass"] = all(rep["checks"].values())
(OUT / "verification.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
print(json.dumps(rep, ensure_ascii=False, indent=2)[:1500])
