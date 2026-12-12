"""Unit B 输出层 CLI（集成上层 output reference）。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import c8_statistics as S  # noqa: E402
from training.line_c import common as C  # noqa: E402
from training.line_c import c8_unit_b_output as O  # noqa: E402

R = Path(r"E:\Projects\曦源计划\数据\SpectraDB")
RUN = R / "runs/LINE-C-C8-UNIT-A-R1/validation"
REF = R / "runs/LINE-C-C7-VERIFY-R1"
PROTO = R / "runs/LINE-C-C0-PROTOCOL-FINAL"
MATRIX_CSV = PROTO / "experiment_matrix.csv"
DRAW_NPY = R / "runs/LINE-C-C2-VERIFY-R1/scaffold_draw_matrix.npy"
DRAW_SHA = "e52fe75827abab6c6fe6d2c21b92e6532678d40ffb725e759031d3cfbdca8feb"
OUT = R / "runs/LINE-C-C8-UNIT-B-R1"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ah(a) -> str:
    return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()


def req(ok, msg):
    if not ok:
        raise ValueError(msg)


class DupKey(ValueError):
    pass


def no_dup(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise DupKey(f"duplicate json key {k!r}")
        d[k] = v
    return d


def matrix():
    with open(MATRIX_CSV, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def parse_thr(path: Path, names) -> np.ndarray:
    raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=no_dup)
    raw = raw.get("thresholds", raw)
    out = {}
    for k, v in raw.items():
        val = v.get("threshold") if isinstance(v, dict) else v
        val = float(val)
        req(0.0 < val < 1.0, f"range {k}")
        idx = names.index(k) if k in names else int(k)
        req(idx not in out, f"dup {idx}")
        out[idx] = val
    req(sorted(out) == list(range(len(names))), f"labels {path.name}")
    return np.array([out[i] for i in range(len(names))], dtype=float)


def load_real(run_dir=None):
    run_dir = Path(run_dir) if run_dir else RUN
    auth = C.load_split("val").astype(np.int64)
    mat = matrix()
    canon = {t: json.loads((R / "processed/qm9s/prepared" /
                            ("functional_group_label_names.json" if t == "Shared14"
                             else "uvspec15_label_names.json")).read_text(encoding="utf-8"))
             for t in ("Shared14", "UVSPEC15")}
    reg = {r["experiment_id"]: r for r in csv.DictReader(
        open(REF / "c8_threshold_registry.csv", encoding="utf-8"))}
    ids, y, p, t, names, ri0 = [], {}, {}, {}, {}, None
    for d in sorted((run_dir / "conditions").iterdir()):
        eid = d.name
        req(eid in reg, f"unknown {eid}")
        man = json.loads((d / "source_manifest.json").read_text(encoding="utf-8"))
        prob = np.load(d / "probabilities.npy")
        lab = np.load(d / "labels.npy")
        ri = np.load(d / "row_index.npy")
        nm = json.loads((d / "label_names.json").read_text(encoding="utf-8"))
        req(prob.dtype == np.float32 and lab.dtype == np.float32, f"dtype {eid}")
        req(ah(prob) == man["probs_sha256"], f"prob {eid}")
        req(ah(lab) == man["labels_sha256"], f"label {eid}")
        req(ah(ri) == man["row_index_sha256"], f"rows {eid}")
        req(np.array_equal(ri, auth), f"authoritative rows {eid}")
        if ri0 is None:
            ri0 = ri
        req(np.array_equal(ri, ri0), f"row identity {eid}")
        ids.append(eid)
        y[eid] = lab
        p[eid] = prob
        row = next((x for x in mat if x["experiment_id"] == eid), None)
        req(row is not None, f"matrix row {eid}")
        req(nm == canon[row["task"]], f"label names {eid}")
        req(lab.shape == (len(auth), len(nm)), f"label shape {eid}")
        y_auth = np.asarray(np.load(C.LABELS[row["task"]]["path"])[auth], np.float32)
        req(np.array_equal(lab, y_auth), f"authoritative labels {eid}")
        names[eid] = nm
        tp = R / reg[eid]["threshold_source"]
        req(sha(tp) == reg[eid]["thresholds_sha256"], f"thr {eid}")
        t[eid] = parse_thr(tp, nm)
    req(len(ids) == 180, "180")
    return ids, y, p, t, names, ri0


def scaffolds(ri):
    import pandas as pd
    m = pd.read_csv(R / "processed/qm9s/prepared/qm9s_manifest_with_modality_validity.csv",
                    usecols=["row_index", "murcko_scaffold"])
    smap = dict(zip(m["row_index"].astype(int), m["murcko_scaffold"]))
    sc = [smap[int(i)] for i in ri]
    req(all(isinstance(s, str) and s.strip() for s in sc), "scaffold")
    return np.array(sc, dtype=object)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["real", "synthetic", "undefined"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--bootstrap", type=int, default=0)
    ap.add_argument("--reference", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    if not out.is_absolute():
        out = R / out
    req(not out.exists(), f"output exists {out}")
    rows = matrix()
    req(len(rows) == 192, "matrix 192")
    proto = json.loads((PROTO / "FREEZE.json").read_text(encoding="utf-8"))
    names_by_task = {"Shared14": json.loads((R / "processed/qm9s/prepared/"
                                             "functional_group_label_names.json")
                                            .read_text(encoding="utf-8")),
                     "UVSPEC15": json.loads((R / "processed/qm9s/prepared/"
                                             "uvspec15_label_names.json")
                                            .read_text(encoding="utf-8"))}
    if a.cmd == "real":
        ids, y, p, t, names, ri = load_real()
        sc = scaffolds(ri)
        full = np.load(DRAW_NPY)
        req(sha(DRAW_NPY) == DRAW_SHA, "draw sha")
        B = a.bootstrap or 20
        draws = full[:B]
        stats = {e: S.score_statistics(y[e], p[e], t[e], S.scaffold_weights(sc, draws)[0])
                 for e in ids}
        manifest = O.export_statistics(S, rows, stats, names, draws,
                                       np.unique(sc), out, classification="ENGINEERING_SANITY")
        if a.reference:
            comp = compare(out, Path(a.reference))
            (out / "reference_compare.json").write_text(json.dumps(comp, indent=2),
                                                        encoding="utf-8")
            if not comp["pass"]:
                print(json.dumps(comp, indent=2))
                return 1
        print(json.dumps({"cmd": "real", "n": len(ids), "B": B,
                          "arrays": manifest["n_effect_arrays"]}, indent=2))
    else:
        ids, y, p, t, names, sc, draws = O.paired_synthetic(rows, names_by_task,
                                                            B=a.bootstrap or 2000)
        if a.cmd == "undefined":
            for e in ids:
                y[e][:] = 0
        stats = {e: S.score_statistics(y[e], p[e], t[e],
                                       S.scaffold_weights(sc, draws)[0]) for e in ids}
        cls = "SYNTHETIC"
        manifest = O.export_statistics(S, rows, stats, names, draws,
                                       np.unique(sc), out, classification=cls)
        print(json.dumps({"cmd": a.cmd, "n": len(ids), "B": draws.shape[0],
                          "arrays": manifest["n_effect_arrays"]}, indent=2))
    return 0


def compare(out: Path, ref_path: Path):
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    ref = ref.get("validation_macro_ap_engineering_results", ref)
    got = {}
    with open(out / "contrast_summary.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("metric") != "macro_ap":
                continue
            got[(r["task"], r["family"], r["contrast"])] = r
    rows, bad = [], []
    for k, v in ref.items():
        task, fam, name = k.split("|")
        g = got.get((task, fam, name))
        if g is None:
            bad.append({"key": k, "reason": "missing"})
            continue
        d = {"key": k,
             "point_diff": abs(float(g["point_estimate"]) - v["point_estimate"]),
             "ci_low_diff": abs(float(g["ci_low"]) - v["ci_low"]),
             "ci_high_diff": abs(float(g["ci_high"]) - v["ci_high"]),
             "n_valid_diff": abs(int(g["n_valid"]) - int(v["n_valid"]))}
        rows.append(d)
        if max(d["point_diff"], d["ci_low_diff"], d["ci_high_diff"]) > 1e-9 or d["n_valid_diff"]:
            bad.append(d)
    return {"n_compared": len(rows), "n_bad": len(bad), "bad": bad[:5],
            "max_point_diff": max((r["point_diff"] for r in rows), default=None),
            "max_ci_diff": max(max(r["ci_low_diff"], r["ci_high_diff"]) for r in rows),
            "pass": len(rows) == 60 and not bad}


if __name__ == "__main__":
    sys.exit(main() or 0)
