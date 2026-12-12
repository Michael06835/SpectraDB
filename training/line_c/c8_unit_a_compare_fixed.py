"""Read-only validation replay audit. No model forward, no Test access.
Run: python training/line_c/c8_unit_a_compare_fixed.py --repo . --run runs/LINE-C-C8-UNIT-A-R1/validation --out runs/LINE-C-C8-UNIT-A-R1/audit
"""
from pathlib import Path
import argparse, ast, csv, hashlib, json
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def ah(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def unique(rows, key):
    out = {r[key]: r for r in rows}
    require(len(out) == len(rows), f'duplicate {key}')
    return out


def historical_path(repo, r):
    eid, phase, task, seed = (r[k] for k in ('experiment_id', 'phase', 'task', 'seed'))
    if r['kind'] == 'trained':
        d = repo / 'runs' / f'LINE-C-{phase}' / 'runs' / eid
    elif phase == 'C2':
        if r['config'] == 'best_single':
            mod = {'Shared14': 'IR', 'UVSPEC15': 'Raman'}[task]
            name = f'BEST_SINGLE_{mod}_{task}_S{seed}'
        elif r['config'] in ('prob_average', 'none_prob_average'):
            mods = r['modalities'].replace('|', '_').replace('+', '_')
            name = f'PROBAVG_{mods}_{task}_S{seed}'
        else:
            raise ValueError(f'unexpected C2 condition: {eid}')
        d = repo / 'runs/LINE-C-C2-VERIFY-R1/conditions' / name
    elif phase == 'C5' and r['config'] == 'chem_label_gate_permuted_infer':
        d = repo / 'runs/LINE-C-C5/conditions' / eid
    else:
        raise ValueError(f'unexpected condition: {eid}')
    path = d / 'validation_probabilities.npy'
    require(path.is_file(), f'missing canonical historical probability: {path}')
    require(sha(path) == r['probs_sha256'], f'historical SHA mismatch: {eid}')
    return path


def classify(p, ts):
    # Match the frozen evaluation's per-column Python scalar comparison.
    return np.column_stack([p[:, j] >= float(t) for j, t in enumerate(ts)])


def f1_score(y, pred, average, zero_division=0):
    # Vectorized exact counts; same zero-division policy as sklearn.
    y = y.astype(bool, copy=False); pred = pred.astype(bool, copy=False)
    tp = np.count_nonzero(y & pred, axis=0)
    den = np.count_nonzero(y, axis=0) + np.count_nonzero(pred, axis=0)
    if average == "micro":
        return float(2 * tp.sum() / den.sum()) if den.sum() else 0.0
    return float(np.divide(2 * tp, den, out=np.zeros(len(tp), dtype=float), where=den!=0).mean())


def metrics(y, p, ts):
    a, b = p >= 0.5, classify(p, ts)
    return dict(macro_ap=float(average_precision_score(y, p, average='macro')),
                macro_auroc=float(roc_auc_score(y, p, average='macro')),
                micro_f1_05=float(f1_score(y, a, average='micro', zero_division=0)),
                macro_f1_05=float(f1_score(y, a, average='macro', zero_division=0)),
                micro_f1_valf1=float(f1_score(y, b, average='micro', zero_division=0)),
                macro_f1_valf1=float(f1_score(y, b, average='macro', zero_division=0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--run', type=Path, required=True, help='validation output directory')
    ap.add_argument('--out', type=Path, required=True, help='new audit directory')
    a = ap.parse_args(); repo = a.repo.resolve()
    run = a.run if a.run.is_absolute() else repo / a.run
    out = a.out if a.out.is_absolute() else repo / a.out
    require(json.loads((run/'run_manifest.json').read_text(encoding='utf-8'))['split'] == 'val', 'Validation-only audit')
    ref = repo / 'runs/LINE-C-C7-VERIFY-R1'
    inv = unique([r for r in read_csv(ref/'experiment_inventory.csv') if 'C8_test_once' in r['evaluation_rule']], 'experiment_id')
    reg = unique(read_csv(ref/'c8_threshold_registry.csv'), 'experiment_id')
    met = unique(read_csv(ref/'validation_metrics.csv'), 'experiment_id')
    labels = {}
    for r in read_csv(ref/'per_label_metrics.csv'):
        if r['experiment_id'] in inv:
            labels.setdefault(r['experiment_id'], []).append(r)
    require(len(inv) == 180 and set(inv) == set(reg) == set(labels), 'reference inventory mismatch')
    require(sum(r['kind']=='trained' for r in inv.values())==144, 'wrong trained inventory')
    require({p.name for p in (run/'conditions').iterdir() if p.is_dir()} == set(inv), 'output condition IDs mismatch')
    records, flips = [], []
    for eid,r in inv.items():
        d = run/'conditions'/eid; hist = historical_path(repo,r)
        p = np.load(d/'probabilities.npy', allow_pickle=False)
        old = np.load(hist, allow_pickle=False)
        y = np.load(d/'labels.npy', allow_pickle=False)
        ri = np.load(d/'row_index.npy', allow_pickle=False)
        names = json.loads((d/'label_names.json').read_text(encoding='utf-8'))
        z = json.loads((d/'metrics.json').read_text(encoding='utf-8'))
        man = json.loads((d/'source_manifest.json').read_text(encoding='utf-8'))
        require(man['split']=='val' and man['experiment_id']==eid and z['experiment_id']==eid, f'output identity {eid}')
        require(p.shape==old.shape==y.shape and p.dtype==old.dtype==np.float32 and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(), f'probability shape/dtype/range {eid}')
        require(np.array_equal(y,np.load(hist.with_name('validation_labels.npy'),allow_pickle=False)) and np.array_equal(ri,np.load(hist.with_name('validation_row_index.npy'),allow_pickle=False)),f'row/labels {eid}')
        require(ah(p)==z['probs_sha256']==man['probs_sha256'] and ah(ri)==z['row_index_sha256']==man['row_index_sha256'] and ah(y)==man['labels_sha256'],f'output hash {eid}')
        require(z['threshold_source']==reg[eid]['threshold_source'] and z['thresholds_sha256']==reg[eid]['thresholds_sha256'],f'threshold registration {eid}')
        lr=sorted(labels[eid],key=lambda x:int(x['label_index']))
        require([int(x['label_index']) for x in lr]==list(range(y.shape[1])) and len(names)==len(set(names))==y.shape[1],f'label order/count {eid}')
        vals=[ast.literal_eval(x['threshold_value']) for x in lr]
        ts=np.array([v['threshold'] if isinstance(v,dict) else v for v in vals],dtype=float)
        require(np.isfinite(ts).all() and ((ts>0)&(ts<1)).all(),f'threshold values {eid}')
        # The authoritative C7-R1 per-label table holds all frozen values.
        # Production separately validates threshold file bytes; no refitting here.
        mm=metrics(y,p,ts)
        oldmm={k:float(met[eid][k.replace("_05","_0.5")]) for k in mm}
        oldpred=classify(old,ts)
        require(abs(f1_score(y,oldpred,average="macro",zero_division=0)-oldmm["macro_f1_valf1"])<=1e-9 and abs(f1_score(y,oldpred,average="micro",zero_division=0)-oldmm["micro_f1_valf1"])<=1e-9,f"historical F1 recomputation mismatch {eid}")
        def key(k): return k.replace('_05','_0.5')
        err_report=max(abs(v-float(z[key(k)])) for k,v in mm.items())
        err_ref=max(abs(f1_score(y,oldpred,average=avg,zero_division=0)-oldmm[f"{avg}_f1_valf1"]) for avg in ("micro","macro"))
        require(err_report<=1e-9 and err_ref<=1e-9, f'metric recomputation mismatch {eid}')
        diff=float(np.abs(p-old).max()); changed=classify(p,ts)!=classify(old,ts)
        for i,j in zip(*np.where(changed)):
            flips.append(dict(experiment_id=eid,row_index=int(ri[i]),label_index=int(j),label_name=names[j],y=int(y[i,j]),threshold=float(ts[j]),historical=float(old[i,j]),replay=float(p[i,j])))
        rec=dict(experiment_id=eid,phase=r['phase'],kind=r['kind'],task=r['task'],historical_path=str(hist.relative_to(repo)),historical_sha256=sha(hist),replay_file_sha256=sha(d/'probabilities.npy'),max_abs_diff=diff,bitwise_equal=bool(np.array_equal(p,old)),fixed05_flips=int(np.count_nonzero((p>=.5)!=(old>=.5))),valf1_flips=int(changed.sum()),report_recompute_max=err_report,historical_valf1_recompute_max=err_ref)
        rec.update({f'delta_{k}':v-oldmm[k] for k,v in mm.items()})
        records.append(rec)
        if len(records)%30==0: print(f"checked {len(records)}/180",flush=True)
    out.mkdir(parents=True,exist_ok=False)
    for filename,rows in [('condition_comparison.csv',records),('threshold_flips.csv',flips)]:
        fields=list(rows[0]) if rows else ['experiment_id','row_index','label_index','label_name','y','threshold','historical','replay']
        with (out/filename).open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    s=dict(n=len(records),bitwise_equal=sum(r['bitwise_equal'] for r in records),within_1e6=sum(r['max_abs_diff']<=1e-6 for r in records),max_abs_diff=max(r['max_abs_diff'] for r in records),valf1_flips=len(flips),fixed05_flips=sum(r['fixed05_flips'] for r in records),metrics_match=sum(max(abs(r[k]) for k in r if k.startswith('delta_'))<=1e-9 for r in records))
    s['pass']=s['within_1e6']==180 and s['metrics_match']==180 and s['fixed05_flips']==s['valf1_flips']==0
    with (out/'summary.json').open('x',encoding='utf-8') as f:json.dump(s,f,indent=2)
    print(json.dumps(s,indent=2));return 0 if s['pass'] else 1

if __name__=='__main__':raise SystemExit(main())
