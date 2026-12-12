"""Unit B output-layer reference. No model, data-path discovery or Test access.
Caller must authenticate current-split identities. Pass already calculated stats
from the locked c8_statistics core. Row zero = point, not a resample.
Only engineering artifacts; formal report must distinguish historical B=2000.
"""
from pathlib import Path
import csv, json
import numpy as np

SCALARS=('macro_ap','macro_auroc','micro_f1_05','macro_f1_05',
         'micro_f1_valf1','macro_f1_valf1','support_weighted_macro_ap')
LABELS=('ap','auroc','f1_05','f1_valf1')

def paired_synthetic(matrix, names_by_task, B=2000):
    """Shared truth within each task. Both valid and invalid resamples, ties,
    rare positive, F1 0/0 on draws excluding its only positive cluster."""
    rng=np.random.default_rng(20261207)
    rows=[r for r in matrix if 'C8_test_once' in r['evaluation_rule']]
    n=10; sc=np.repeat(np.array(['s0','s1','s2','s3','s4']),2)
    draws=rng.integers(0,5,size=(B,5),dtype=np.int32)
    yy={}
    for task,names in names_by_task.items():
        # Each ordinary label has one positive/negative per cluster.
        y=np.tile(np.arange(n)%2,(len(names),1)).T.astype(np.float32)
        # Rare label, positive only in cluster zero.
        y[:,-1]=0; y[0,-1]=1
        yy[task]=y
    ids=[]; y={}; p={}; t={}; names={}
    for r in rows:
        eid=r['experiment_id']; task=r['task']; ids.append(eid)
        y[eid]=yy[task].copy(); names[eid]=list(names_by_task[task]);
        p[eid]=(rng.integers(0,5,size=y[eid].shape)/4).astype(np.float32)
        p[eid][:,-1]=0.0; p[eid][0,-1]=0.75 if int(r['seed'])!=123 else 0.25
        t[eid]=np.full(len(names[eid]),0.5)
    return ids,y,p,t,names,sc,draws

def _csv(path, rows):
    if not rows: raise ValueError(f'empty table: {path}')
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def export_statistics(S, matrix, stats, names, draws, cluster_ids, out, *, classification):
    """S is the locked numerical module. Keep raw float64 effects and explicit
    finite flags; export signed operands and point/CI/nvalid separately.
    classification is e.g. ENGINEERING_SANITY or SYNTHETIC; this helper does
    not authorize Test or certify a historical formal report.
    """
    if classification not in ('ENGINEERING_SANITY','SYNTHETIC'):
        raise ValueError('reference helper only supports engineering outputs')
    rows={r['experiment_id']:r for r in matrix if 'C8_test_once' in r['evaluation_rule']}
    if len(rows)!=180 or set(stats)!=set(rows) or set(names)!=set(rows):raise ValueError('inventory mismatch')
    B=len(draws); regs=S.register(matrix); out=Path(out); out.mkdir(parents=True,exist_ok=False)
    effects={};flags={};cond={};condflags={};summaries=[];per_label=[];points=[];labelpoints=[];condition_ci=[]
    def save(arr, key, dest, vf):
        arr=np.asarray(arr,dtype=np.float64)
        if len(arr)!=B+1:raise ValueError('invalid point/draw length')
        dest[key]=arr[1:].copy();vf[key]=np.isfinite(arr[1:]).astype(np.uint8)
    def metrics(task):return SCALARS+LABELS+ (('macro_ap_exclude_nitro',) if task=='Shared14' else ())
    for eid,r in rows.items():
        task=r['task']; st=dict(stats[eid]);st.update(S.sensitivities(st,names[eid])); stats[eid]=st
        points.append(dict(experiment_id=eid,task=task,seed=int(r['seed']),**{k:float(st[k][0]) for k in SCALARS},macro_ap_exclude_nitro=float(st['macro_ap_exclude_nitro'][0]) if task=='Shared14' else None))
        for j,l in enumerate(names[eid]):
            labelpoints.append(dict(experiment_id=eid,task=task,seed=int(r['seed']),label_index=j,label=l,**{k:float(st[k][0,j]) for k in LABELS+('support','prevalence','ap_minus_prevalence')}))
        for metric in metrics(task):
            a=st[metric];save(a,eid+'|'+metric,cond,condflags)
            ss=S.summarize(a)
            if a.ndim==1: ss=[ss]; labs=['']
            else: labs=names[eid]
            for lab,s in zip(labs,ss):condition_ci.append(dict(experiment_id=eid,task=task,metric=metric,label=lab,B=B,classification=classification,nitro_extremely_unstable=(lab=='nitro'),**s))
    for (task,fam,name),ops in regs.items():
        first=ops[S.SEEDS[0]][0][0]
        for metric in metrics(task):
            per,mean=S.contrast(stats,ops,metric);key='|'.join((task,fam,name,metric));save(mean,key,effects,flags)
            ss=S.summarize(mean)
            if mean.ndim==1:
                summaries.append(dict(task=task,family=fam,contrast=name,metric=metric,B=B,classification=classification,**{f'seed_{s}':float(per[i,0]) for i,s in enumerate(S.SEEDS)},**ss))
            else:
                for j,(label,s) in enumerate(zip(names[first],ss)):
                    per_label.append(dict(task=task,family=fam,contrast=name,metric=metric,label_index=j,label=label,B=B,classification=classification,nitro_extremely_unstable=(label=='nitro'),**{f'seed_{seed}':float(per[i,0,j]) for i,seed in enumerate(S.SEEDS)},**s))
    for filename,items in [('condition_point_metrics.csv',points),('condition_per_label_metrics.csv',labelpoints),('condition_intervals.csv',condition_ci),('contrast_summary.csv',summaries),('per_label_statistics.csv',per_label)]:_csv(out/filename,items)
    np.savez_compressed(out/'bootstrap_effects.npz',**effects);np.savez_compressed(out/'bootstrap_valid_flags.npz',**flags)
    np.savez_compressed(out/'condition_bootstrap.npz',**cond);np.savez_compressed(out/'condition_valid_flags.npz',**condflags)
    np.save(out/'scaffold_draw_matrix.npy',np.asarray(draws));(out/'scaffold_ids.json').write_text(json.dumps(list(map(str,cluster_ids)),ensure_ascii=False))
    (out/'contrast_registry.json').write_text(json.dumps({'|'.join(k):{str(s):[{'experiment_id':e,'coefficient':c} for e,c in v] for s,v in ops.items()} for k,ops in regs.items()},indent=2))
    manifest=dict(classification=classification,B=B,n_conditions=len(rows),n_contrasts=len(regs),n_effect_arrays=len(effects),n_condition_arrays=len(cond),point_saved_in_csv=True,draw_arrays_exclude_point=True)
    (out/'export_manifest.json').write_text(json.dumps(manifest,indent=2));return manifest
