"""Line C Unit B: Validation-only F1 supplement, no model forward.
Exact integer scaffold sufficient statistics; matrix multiplication in FP64
is exact for these integer counts (<2**53). All draws exclude original point.
Run from repo: python training/line_c/c8_unit_b_f1_supplement.py --repo . --out runs/LINE-C-C8-UNIT-B-R2/f1
"""
from pathlib import Path
import argparse,csv,json,hashlib,sys
import numpy as np
DRAW_SHA='e52fe75827abab6c6fe6d2c21b92e6532678d40ffb725e759031d3cfbdca8feb'
MATRIX_SHA='84a4e1a768a7fa39d2e44d72b05b4555f59871867a75b2ba97dd1f7f1e30f831'
METRICS=('f1_05','f1_valf1','micro_f1_05','macro_f1_05','micro_f1_valf1','macro_f1_valf1')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def ah(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def rows(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,data):
    with open(p,'x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def require(x,msg):
    if not x:raise ValueError(msg)
def no_dup(pairs):
    out={}
    for k,v in pairs:
        require(k not in out,'duplicate JSON key '+k);out[k]=v
    return out
def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'),object_pairs_hook=no_dup)
def threshold_vector(path,names):
    a=read_json(path);a=a.get('thresholds',a);out={}
    for k,v in a.items():
        j=names.index(k) if k in names else int(k) if k.isdigit() else -1
        require(0<=j<len(names) and j not in out,'invalid threshold key '+k)
        val=float(v['threshold'] if isinstance(v,dict) else v);require(0<val<1,'invalid threshold')
        out[j]=val
    require(set(out)==set(range(len(names))),'incomplete thresholds')
    return np.array([out[j] for j in range(len(names))])
def counts_matrix(scaffolds,draws):
    sc=np.asarray(scaffolds,dtype=str);ids,inv=np.unique(sc,return_inverse=True)
    d=np.asarray(draws);n=len(ids)
    require(not np.any(sc=='') and d.ndim==2 and d.shape[1]==n and d.dtype.kind in 'iu' and d.min()>=0 and d.max()<n,'bad scaffold/draw')
    W=np.ones((len(d)+1,n),dtype=np.float64)
    for b,row in enumerate(d,1):W[b]=np.bincount(row,minlength=n)
    return ids,inv,W
def ratio(a,b):return np.divide(a,b,out=np.full(np.shape(a),np.nan),where=b!=0)
def cluster_f1(y,p,t,inv,W):
    y=np.asarray(y);p=np.asarray(p);t=np.asarray(t,dtype=float);L=y.shape[1]
    require(p.dtype==np.float32 and p.shape==y.shape and np.isfinite(p).all() and np.all((p>=0)&(p<=1)) and np.isin(y,[0,1]).all() and t.shape==(L,) and np.all((t>0)&(t<1)),'bad prediction/threshold')
    n=W.shape[1]; c=np.zeros((n,4*L),dtype=np.float64)
    for j in range(L):
        truth=y[:,j].astype(bool)
        for k,pr in enumerate((p[:,j]>=0.5,p[:,j]>=float(t[j]))):
            c[:,(2*k)*L+j]=np.bincount(inv,weights=truth&pr,minlength=n)
            c[:,(2*k+1)*L+j]=np.bincount(inv,weights=truth.astype(np.int8)+pr.astype(np.int8),minlength=n)
    import torch
    # 本机 numpy BLAS dgemm 会崩溃（0xC06D007F）；改用 torch 等价 fp64 矩阵乘。
    # W、c 均为整数计数，fp64 乘积精确，不改变任何数值口径。
    q=(torch.from_numpy(np.ascontiguousarray(W.astype(np.float64))) @
       torch.from_numpy(np.ascontiguousarray(c.astype(np.float64)))).numpy(); out={}
    for k,policy in enumerate(('05','valf1')):
        tp=q[:,2*k*L:(2*k+1)*L];den=q[:,(2*k+1)*L:(2*k+2)*L]
        f=ratio(2*tp,den);out['f1_'+policy]=f;out['macro_f1_'+policy]=f.mean(axis=1);out['micro_f1_'+policy]=ratio(2*tp.sum(axis=1),den.sum(axis=1))
    return out

def export(S,matrix,assets,scaffolds,draws,out,*,source,engineering=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    canonical={r['experiment_id']:r for r in matrix if 'C8_test_once' in r['evaluation_rule']}
    require(len(canonical)==180 and set(assets)==set(canonical),'canonical inventory')
    ids,inv,W=counts_matrix(scaffolds,draws);require(len(draws)==2000 and len(ids)==2852,'not formal Validation draw')
    stats={}; names={}; cond=[]; contrast=[]; cp={};ef={};max_err=0.;checked=0; direct_err=0.;direct_n=0
    with np.load(engineering) if engineering else __import__('contextlib').nullcontext(None) as old:
        for eid,r in canonical.items():
            y,p,t,nm=assets[eid];names[eid]=nm;st=cluster_f1(y,p,t,inv,W);stats[eid]=st
            # Independent direct sample counts at original, draw 0, 999, 1999.
            for b in (0,1,1000,2000):
                ww=W[b,inv];truth=y.astype(bool)
                for policy,pr in [('05',p>=.5),('valf1',np.column_stack([p[:,j]>=float(t[j]) for j in range(len(t))]))]:
                    tp=(ww[:,None]*(truth&pr)).sum(0);den=(ww[:,None]*(truth.astype(np.int8)+pr.astype(np.int8))).sum(0)
                    f=ratio(2*tp,den);a=st['f1_'+policy][b];require(np.array_equal(a,f,equal_nan=True),'direct F1 '+eid);direct_n+=len(t)
            for k in METRICS:
                a=st[k];key=eid+'|'+k;cp[key]=a[1:];ss=S.summarize(a)
                if old is not None:
                    v=old[key];require(np.array_equal(np.isfinite(v),np.isfinite(a[1:21])),'valid mismatch '+key);dif=np.max(abs(v[np.isfinite(v)]-a[1:21][np.isfinite(v)]),initial=0);max_err=max(max_err,float(dif));require(dif<=1e-12,'first20 mismatch '+key);checked+=1
                labs=nm if a.ndim==2 else [''];ss=ss if a.ndim==2 else [ss]
                for j,(lab,s) in enumerate(zip(labs,ss)):
                    cond.append(dict(experiment_id=eid,task=r['task'],seed=int(r['seed']),metric=k,label=lab,B=2000,classification='FORMAL_VALIDATION_EXPLORATORY',support=int(y[:,j].sum()) if lab else '',nitro_extremely_unstable=(lab=='nitro'),**s))
    for (task,fam,name),ops in S.register(matrix).items():
        nm=names[ops[S.SEEDS[0]][0][0]]
        for k in METRICS:
            per,a=S.contrast(stats,ops,k);key='|'.join((task,fam,name,k));ef[key]=a[1:];ss=S.summarize(a);labs=nm if a.ndim==2 else [''];ss=ss if a.ndim==2 else [ss]
            for j,(lab,s) in enumerate(zip(labs,ss)):
                contrast.append(dict(task=task,family=fam,contrast=name,metric=k,label=lab,B=2000,classification='FORMAL_VALIDATION_EXPLORATORY',nitro_extremely_unstable=(lab=='nitro'),**{f'seed_{seed}':float(per[i,0,j] if a.ndim==2 else per[i,0]) for i,seed in enumerate(S.SEEDS)},**s))
    write(out/'T6_condition_f1_intervals.csv',cond);write(out/'T6_paired_f1_intervals.csv',contrast)
    for name,d in [('condition_f1_draws',cp),('paired_f1_draws',ef)]:
        np.savez_compressed(out/(name+'.npz'),**d);np.savez_compressed(out/(name+'_valid.npz'),**{k:np.isfinite(a).astype(np.uint8) for k,a in d.items()})
    manifest=dict(source=source,classification='FORMAL_VALIDATION_EXPLORATORY',B=2000,n_scaffolds=len(ids),n_conditions=len(canonical),n_contrasts=len(S.register(matrix)),condition_arrays=len(cp),contrast_arrays=len(ef),condition_rows=len(cond),contrast_rows=len(contrast),draw_sha256_content=ah(draws),direct_sample_label_checks=direct_n,first20_arrays_checked=checked,first20_max_diff=max_err,files={p.name:sha(p) for p in out.iterdir()})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));return manifest

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',default='.');ap.add_argument('--out',required=True);a=ap.parse_args();r=Path(a.repo).resolve();sys.path.insert(0,str(r))
    from training.line_c import c8_statistics as S
    prot=r/'runs/LINE-C-C0-PROTOCOL-FINAL';ref=r/'runs/LINE-C-C7-VERIFY-R1';prep=r/'processed/qm9s/prepared';run=r/'runs/LINE-C-C8-UNIT-A-R1/validation/conditions';dr=r/'runs/LINE-C-C2-VERIFY-R1/scaffold_draw_matrix.npy'
    require(sha(prot/'experiment_matrix.csv')==MATRIX_SHA and sha(dr)==DRAW_SHA,'frozen matrix/draw SHA');m=rows(prot/'experiment_matrix.csv');reg={x['experiment_id']:x for x in rows(ref/'c8_threshold_registry.csv')};inventory={x['experiment_id']:x for x in rows(ref/'experiment_inventory.csv')};expected={x['experiment_id']:x for x in m if 'C8_test_once' in x['evaluation_rule']};require(set(reg)==set(expected)=={p.name for p in run.iterdir() if p.is_dir()},'inventory')
    # Only the Validation key is accessed. Do not read raw spectra or Test rows.
    with np.load(prep/'multimodal_complete_scaffold_split.npz',allow_pickle=False) as z:ri=z['val']
    labels={};names={}
    for task,prefix in [('Shared14','functional_group'),('UVSPEC15','uvspec15')]:
        labels[task]=np.load(prep/(prefix+'_labels.npy'),mmap_mode='r',allow_pickle=False)[ri];names[task]=read_json(prep/(prefix+'_label_names.json'))
    scmap={}
    for x in rows(prep/'qm9s_manifest_with_modality_validity.csv'):
        i=int(x['row_index']);require(i not in scmap,'duplicate manifest row');scmap[i]=x['murcko_scaffold']
    assets={}
    audit={x['experiment_id']:x for x in rows(run.parent.parent/'audit/condition_comparison.csv')};require(set(audit)==set(expected),'audit IDs')
    for eid,x in expected.items():
        d=run/eid;man=read_json(d/'source_manifest.json');p=np.load(d/'probabilities.npy',allow_pickle=False);y=np.load(d/'labels.npy',allow_pickle=False);idx=np.load(d/'row_index.npy',allow_pickle=False);nm=read_json(d/'label_names.json');task=x['task'];q=reg[eid]
        require(man['split']=='val' and man['experiment_id']==eid and man['task']==task and int(man['seed'])==int(x['seed']),'identity '+eid)
        require(np.array_equal(idx,ri) and np.array_equal(y,labels[task]) and nm==names[task],'row/label '+eid)
        require(ah(p)==man['probs_sha256'] and ah(y)==man['labels_sha256'] and ah(idx)==man['row_index_sha256'] ,'prediction SHA '+eid)
        h=audit[eid];hp=r/Path(h['historical_path'].replace('\\','/'));require(sha(hp)==inventory[eid]['probs_sha256'] and sha(d/'probabilities.npy')==h['replay_file_sha256'] and np.array_equal(p,np.load(hp,allow_pickle=False)), 'historical array '+eid)
        tp=r/q['threshold_source'];require(sha(tp)==q['thresholds_sha256'] and man['thresholds_sha256']==q['thresholds_sha256'],'threshold SHA '+eid);assets[eid]=(y,p,threshold_vector(tp,nm),nm)
    out=Path(a.out);out=out if out.is_absolute() else r/out
    print(json.dumps(export(S,m,assets,[scmap[int(i)] for i in ri],np.load(dr,allow_pickle=False),out,source={'A_R1':str(run),'draw_file_sha256':DRAW_SHA,'matrix_sha256':MATRIX_SHA,'threshold_registry_sha256':sha(ref/'c8_threshold_registry.csv')},engineering=r/'runs/LINE-C-C8-UNIT-B-R1/real/condition_bootstrap.npz'),indent=2))
if __name__=='__main__':main()
