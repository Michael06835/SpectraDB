"""Line C Unit B numerical reference. Pure array inputs: no repo or split reads,
no model inference, no threshold fitting, no authorization. Caller must validate
asset identities against the frozen matrix and supply current-split arrays only.
Row zero in every returned statistic is the original point, not a bootstrap draw.
"""
from __future__ import annotations
import numpy as np
from training.line_c.validation_stats import prepare_labels, summarize_effect

SEEDS = (42, 123, 2026)
TASKS = ('Shared14', 'UVSPEC15')
# Exact canonical matrix identities, checked against all 180 C8 IDs by register().
ALIASES = {
    'linear3': 'LC-C2-CONCAT_LINEAR-IR_Raman_UVVIS',
    'linear2': 'LC-C2-CONCAT_LINEAR-IR_Raman',
    'mlp3': 'LC-C2-CONCAT_MLP-IR_Raman_UVVIS',
    'mlp2': 'LC-C2-CONCAT_MLP-IR_Raman',
    'avg3': 'LC-C2-PROBAVG-IR_Raman_UVVIS',
    'avg2': 'LC-C2-PROBAVG-IR_Raman',
    'static': 'LC-C3-STATIC_WEIGHT-IR_Raman_UVVIS',
    'sample': 'LC-C3-SAMPLE_GATE-IR_Raman_UVVIS',
    'label': 'LC-C4-LABEL_GATE-IR_Raman_UVVIS',
    'chem': 'LC-C5-CHEM_LABEL_GATE-IR_Raman_UVVIS',
    'matched': 'LC-C5-CHEM_LABEL_GATE_MATCHED-IR_Raman_UVVIS',
    'perm_infer': 'LC-C5-CHEM_LABEL_GATE-PERMUTED_INFER-I_R_UV',
    'perm_train': 'LC-C5-CHEM_LABEL_GATE_PERMUTED_TRAIN-IR_Raman_UVVIS',
    'label2': 'LC-C5-LABEL_GATE_2M-IR_Raman',
    'aux0': 'LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L00',
    'aux01': 'LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L01',
    'aux03': 'LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L03',
    'aux10': 'LC-C6-AUX_DUALHEAD_CONCAT-IR_Raman_UVVIS-L10',
    'auxchem0': 'LC-C6-AUX_DUALHEAD_CHEM_LABEL-IR_Raman_UVVIS-L00',
    'auxchem03': 'LC-C6-AUX_DUALHEAD_CHEM_LABEL-IR_Raman_UVVIS-L03',
    'capacity': 'LC-C7-CAPACITY_MATCHED_MLP-IR_Raman_UVVIS',
    'proj': 'LC-C7-CONCAT_PROJ-IR_Raman_UVVIS',
    'attention': 'LC-C3-GENERIC_ATTENTION-IR_Raman_UVVIS',
    'chem_sample': 'LC-C5-CHEM_SAMPLE_GATE-IR_Raman_UVVIS',
}
FAMILIES = {
    'F1': [('linear3','best'), ('mlp3','best'), ('sample','best'),
           ('label','best'), ('chem','best'), ('avg3','best'),
           ('sample','static'), ('label','sample')],
    'F2': [('mlp3','mlp2'), ('linear3','linear2'), ('avg3','avg2')],
    'F3': [('chem','matched'), ('chem','perm_infer'), ('chem','perm_train')],
    'F5': [('aux01','aux0'), ('aux03','aux0'), ('aux10','aux0'),
           ('auxchem03','auxchem0')],
    'HC3': [('sample','capacity')],
    'EXPLORATORY': [('capacity','mlp3'), ('capacity','best'), ('proj','mlp3'),
                    ('proj','linear3'), ('proj','static'), ('proj','sample'),
                    ('proj','best'), ('attention','best'), ('chem_sample','best')],
}

def canonical_id(alias, task, seed):
    stem = ('LC-C2-BEST_SINGLE-' + ('IR' if task == 'Shared14' else 'Raman')) if alias == 'best' else ALIASES[alias]
    return f'{stem}-{task}-S{seed}'


def register(matrix):
    """Return exact per-seed signed operand lists (no string search fallback)."""
    ids = {r['experiment_id']: r for r in matrix if 'C8_test_once' in r['evaluation_rule']}
    if len(ids) != 180 or sum(r['trained'].startswith('yes') for r in ids.values()) != 144:
        raise ValueError('incorrect C8 inventory')
    out = {}
    for task in TASKS:
        specs = [(family, f'{a}-{b}', [(a,1),(b,-1)])
                 for family, pairs in FAMILIES.items() for a,b in pairs]
        specs += [('F4','delta_chem',[('chem',1),('label2',-1)]),
                  ('F4','delta_mitigation',[('chem',1),('label2',-1),('mlp3',-1),('mlp2',1)])]
        for family, name, terms in specs:
            seed_terms = {s: [(canonical_id(a,task,s),c) for a,c in terms] for s in SEEDS}
            for seed, ops in seed_terms.items():
                for eid, _ in ops:
                    if eid not in ids or ids[eid]['task'] != task or int(ids[eid]['seed']) != seed:
                        raise ValueError(f'invalid operand: {eid}')
            out[(task,family,name)] = seed_terms
    return out


def scaffold_weights(scaffolds, draws):
    """Current split only. Frozen Validation draws injected; Test generation belongs
    to authorized adapter. Row order must already be validated by caller."""
    ids, inv = np.unique(np.asarray(scaffolds, dtype=str), return_inverse=True)
    draws = np.asarray(draws)
    if not len(ids) or np.any(ids == '') or draws.ndim != 2 or draws.shape[1] != len(ids) or draws.dtype.kind not in 'iu' or draws.min() < 0 or draws.max() >= len(ids):
        raise ValueError('invalid scaffold draw matrix')
    W = np.empty((len(draws)+1,len(inv)), dtype=np.int32)
    W[0] = 1
    for b,d in enumerate(draws,1):
        W[b] = np.bincount(d,minlength=len(ids))[inv]
    return W, ids


def safe_ratio(a,b):
    return np.divide(a,b,out=np.full(np.broadcast_shapes(np.shape(a),np.shape(b)),np.nan),where=b!=0)


def score_statistics(y,p,thresholds,W,chunk=32):
    """Per-condition sufficient statistics. Pre-sort once; process draws in
    bounded blocks. AP is the existing validation_stats grouped-score algebra;
    AUROC uses half credit for tied positive/negative scores. NaN = undefined.
    F1 decisions use historical per-column Python float comparison (FP32 scores).
    """
    y=np.asarray(y);p=np.asarray(p);t=np.asarray(thresholds,dtype=float); W=np.asarray(W)
    if y.shape!=p.shape or y.ndim!=2 or p.dtype!=np.float32 or not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not np.isin(y,[0,1]).all() or t.shape!=(y.shape[1],) or not np.isfinite(t).all() or np.any((t<=0)|(t>=1)) or W.ndim!=2 or W.shape[1]!=len(y) or np.any(W<0) or not np.all(W[0]==1):
        raise ValueError('invalid score inputs')
    B,L=len(W),y.shape[1]; total=W.sum(axis=1,dtype=np.float64)
    AP=np.full((B,L),np.nan); AUC=AP.copy(); support=np.zeros((B,L));
    tp=np.zeros((2,B,L));den=np.zeros_like(tp)
    prep=prepare_labels(y,p)
    for j,item in enumerate(prep):
        order,ys,ends=item['order'],item['y'],item['ends']
        truth=y[:,j].astype(bool); preds=[p[:,j]>=0.5,p[:,j]>=float(t[j])]
        for st in range(0,B,chunk):
            sl=slice(st,min(st+chunk,B)); w=W[sl]; ws=w[:,order].astype(np.float64)
            cp=np.cumsum(ws*ys,axis=1)[:,ends]; cw=np.cumsum(ws,axis=1)[:,ends]
            pos=cp[:,-1]; neg=total[sl]-pos; support[sl,j]=pos
            prevp=np.concatenate((np.zeros((len(w),1)),cp[:,:-1]),axis=1)
            prevn=np.concatenate((np.zeros((len(w),1)),(cw-cp)[:,:-1]),axis=1)
            dp=cp-prevp; dn=cw-cp-prevn
            ok=(pos>0)&(neg>0)
            apnum=np.sum(dp*cp/np.maximum(cw,1e-300),axis=1)
            aucnum=np.sum(dn*(prevp+0.5*dp),axis=1)
            AP[sl,j]=np.where(ok,safe_ratio(apnum,pos),np.nan)
            AUC[sl,j]=np.where(ok,safe_ratio(aucnum,pos*neg),np.nan)
            for k,pred in enumerate(preds):
                tp[k,sl,j]=w[:,truth&pred].sum(axis=1,dtype=np.float64)
                den[k,sl,j]=pos+w[:,pred].sum(axis=1,dtype=np.float64)
    f1=safe_ratio(2*tp,den); prevalence=safe_ratio(support,total[:,None]);
    return {'ap':AP,'auroc':AUC,'f1_05':f1[0],'f1_valf1':f1[1],
            'support':support,'prevalence':prevalence,'ap_minus_prevalence':AP-prevalence,
            'macro_ap':AP.mean(axis=1),'macro_auroc':AUC.mean(axis=1),
            'macro_f1_05':f1[0].mean(axis=1),'macro_f1_valf1':f1[1].mean(axis=1),
            'micro_f1_05':safe_ratio(2*tp[0].sum(axis=1),den[0].sum(axis=1)),
            'micro_f1_valf1':safe_ratio(2*tp[1].sum(axis=1),den[1].sum(axis=1))}


def sensitivities(stats,names):
    ap=stats['ap']; support=stats['support'][0]; keep=[i for i,n in enumerate(names) if n!='nitro']
    # Full fixed label set, original split supports; not a combined exclusion/weighting.
    return {'support_weighted_macro_ap':safe_ratio((ap*support).sum(axis=1),support.sum()),
            'macro_ap_exclude_nitro':ap[:,keep].mean(axis=1)}


def contrast(stats,seed_terms,metric):
    """Strict same-draw, same-seed arithmetic; never nanmean over seeds/labels."""
    vals=[]
    for s in SEEDS:
        ops=seed_terms[s]
        val=sum(coef*stats[eid][metric] for eid,coef in ops)
        vals.append(val)
    per_seed=np.stack(vals); return per_seed, per_seed.mean(axis=0)


def summarize(x):
    """Scalar or per-label point/CI. Original point is x[0]."""
    x=np.asarray(x)
    if x.ndim==2:
        return [summarize(x[:,j]) for j in range(x.shape[1])]
    if x.ndim!=1 or len(x)<2:raise ValueError('invalid effect array')
    eff=x[1:]; valid=np.isfinite(eff).astype(np.int8)
    result=summarize_effect(eff,valid,float(x[0]) if np.isfinite(x[0]) else None)
    result['valid_ratio']=float(valid.mean())
    return result
