"""Validation-only report assembly; uses audited arrays and formal historical evidence.
No inference, threshold fitting, or Test reads. Build to a NEW output directory.
Run: python training/line_c/c8_unit_b_report_supplement.py --repo . --f1 runs/LINE-C-C8-UNIT-B-R2/f1 --out runs/LINE-C-C8-UNIT-B-R2/report
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np,pandas as pd

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def build(resolve,f1,out):
    out=Path(out);f1=Path(f1);out.mkdir(parents=True,exist_ok=False);sources={}
    def src(rel):
        p=Path(resolve(rel));sources[rel]=sha(p);return p
    def read(rel):return pd.read_csv(src(rel))
    def jread(rel):return json.loads(src(rel).read_text(encoding='utf-8-sig'))
    def save(name,df):df.to_csv(out/name,index=False,encoding='utf-8-sig')
    B='runs/LINE-C-C8-UNIT-B-R1/';R=B+'real/';C='runs/LINE-C-C7-VERIFY-R1/';P='runs/LINE-C-C0-PROTOCOL-FINAL/'
    fr=jread(P+'FREEZE.json');assert fr['protocol_artifacts']['matrix']['sha256']==sha(src(P+'experiment_matrix.csv'))
    for key,name in [('hypotheses','hypothesis_registry.json'),('sap','statistical_analysis_plan.md')]:
        assert fr['protocol_artifacts'][key]['sha256']==sha(src(P+name))
    m=read(P+'experiment_matrix.csv');m=m[m.evaluation_rule.str.contains('C8_test_once')];assert len(m)==180 and m.experiment_id.is_unique
    pt=read(R+'condition_point_metrics.csv');lp=read(R+'condition_per_label_metrics.csv');assert len(pt)==180 and len(lp)==2610 and set(pt.experiment_id)==set(m.experiment_id)
    mt=['macro_ap','macro_auroc','micro_f1_05','macro_f1_05','micro_f1_valf1','macro_f1_valf1']
    p=pt.merge(m[['experiment_id','phase','fusion_architecture','modalities','aux_lambda','trained','is_main_model']],on='experiment_id',validate='one_to_one');save('T1_condition_metrics.csv',p)
    # Distinguish trained vs inference intervention even when architecture identical.
    p['condition_group']=p.experiment_id.str.replace(r'-S(42|123|2026)$','',regex=True)
    g=p.groupby(['task','condition_group','phase','fusion_architecture','modalities','aux_lambda','trained'],dropna=False,sort=False)
    t1=[]
    for k,x in g:
        assert set(x.seed)=={42,123,2026} and len(x)==3
        for metric in mt:
            v=x.set_index('seed')[metric];t1.append(dict(zip(g.keys,k),metric=metric,seed_42=v[42],seed_123=v[123],seed_2026=v[2026],mean=v.mean(),sd=v.std(ddof=1),n_seeds=3))
    save('T1_seed_summary.csv',pd.DataFrame(t1))
    # Re-open actual formal sources, not merely trust the supplied CSV.
    formal=read(B+'formal_validation_macro_ap.csv');sm=jread(B+'source_mapping.json');current=read(R+'contrast_summary.csv');current=current[current.metric=='macro_ap'].set_index(['task','family','contrast']);e20=np.load(src(R+'bootstrap_effects.npz'))
    formal_draws={};fv={};reports={};archives={}
    assert len(formal)==60 and not formal.duplicated(['task','family','contrast']).any()
    for stage,v in sm['sources'].items():
        rp=src(v['report_path']);ep=src(v['effects_path']);assert sha(rp)==v['report_sha256'] and sha(ep)==v['effects_sha256'];reports[stage]=json.loads(rp.read_text(encoding='utf-8'));archives[stage]=np.load(ep);assert reports[stage]['B']==2000 and reports[stage]['draw_matrix_sha256']=='e52fe75827abab6c6fe6d2c21b92e6532678d40ffb725e759031d3cfbdca8feb'
    for i,r in formal.iterrows():
        k=(r.task,r.family,r.contrast);key='|'.join(k)+'|macro_ap';a=archives[r.source_stage][r.effects_key];assert a.shape==(2000,);ok=np.isfinite(a);v=a[ok].astype(float);assert ok.sum()==r.n_valid and np.allclose(np.percentile(v,[2.5,97.5]),[r.ci_low,r.ci_high],rtol=0,atol=5e-8);assert np.array_equal(np.isfinite(a[:20]),np.isfinite(e20[key])) and np.allclose(a[:20],e20[key],rtol=0,atol=5e-8,equal_nan=True);assert abs(current.loc[k,'point_estimate']-r.point_estimate)<1e-12
        formal_draws[key]=a;fv[key]=ok.astype(np.uint8)
        for s in (42,123,2026):formal.loc[i,'seed_'+str(s)]=current.loc[k,'seed_'+str(s)]
    np.savez_compressed(out/'formal_macro_ap_effects.npz',**formal_draws);np.savez_compressed(out/'formal_macro_ap_valid_flags.npz',**fv)
    formal['unstable']=formal.n_valid/formal.B<.9;save('formal_validation_macro_ap.csv',formal)
    for family,name in [('F1','T2_family1.csv'),('F2','T3_family2.csv'),('F3','T4_family3.csv'),('F5','C6_AUX_main_contrasts.csv'),('HC3','HC3_capacity.csv'),('EXPLORATORY','T_exploratory.csv')]:save(name,formal[formal.family==family])
    f4=pd.concat([formal[(formal.family=='F2')&(formal.contrast=='mlp3-mlp2')].assign(family='F4_REFERENCE',contrast='delta_concat'),formal[formal.family=='F4']],ignore_index=True);save('T5_family4.csv',f4)
    # T6 per-condition points + full F1 intervals, not pairwise AP CI mislabelled as absolute.
    fm=json.loads((f1/'manifest.json').read_text());assert fm['B']==2000 and fm['n_conditions']==180 and fm['first20_max_diff']<=1e-12
    for n,h in fm['files'].items():assert sha(f1/n)==h
    f=pd.read_csv(f1/'T6_condition_f1_intervals.csv');ff=f[f.label.notna()];assert len(ff)==5220
    for metric in ('f1_05','f1_valf1'):
        z=ff[ff.metric==metric][['experiment_id','label','point_estimate','ci_low','ci_high','n_valid','unstable']].copy();z=z.rename(columns={k:metric+'_'+k for k in ['point_estimate','ci_low','ci_high','n_valid','unstable']});lp=lp.merge(z,on=['experiment_id','label'],validate='one_to_one');assert np.max(abs(lp[metric]-lp[metric+'_point_estimate']))<1e-12
    lp['B']=2000;lp['nitro_extremely_unstable']=lp.label=='nitro';lp['ap_absolute_ci_status']='NOT_COMPUTED';save('T6_condition_per_label.csv',lp)
    # Existing formal per-label AP paired intervals. C2 historical point field was
    # bootstrap mean; use actual original point from current verified stats.
    pair=read(R+'per_label_statistics.csv');pair=pair[pair.metric=='ap'];name_by_task={t:g.sort_values('label_index').drop_duplicates('label_index').label.tolist() for t,g in lp.groupby('task')};aprows=[]
    c7=jread(C+'c7_per_label_bootstrap_report.json');c7a=np.load(src(C+'c7_per_label_bootstrap_effects.npz'));assert c7['B']==2000;aliases={'sample_gate-capacity_mlp':'sample-capacity','capacity_mlp-concat_mlp_3m':'capacity-mlp3','capacity_mlp-best_single':'capacity-best','concat_proj-concat_mlp_3m':'proj-mlp3','concat_proj-concat_linear_3m':'proj-linear3','concat_proj-static_weight':'proj-static','concat_proj-sample_gate':'proj-sample','concat_proj-best_single':'proj-best'}
    ap_arrays={};ap_flags={}
    def add_ap(task,name,arr,source,source_key):
        assert arr.shape==(2000,len(name_by_task[task]));sel=pair[(pair.task==task)&(pair.contrast==name)].sort_values('label_index');assert len(sel)==arr.shape[1]
        fam=sel.family.unique();assert len(fam)==1
        current_ap=e20[f'{task}|{fam[0]}|{name}|ap'];assert np.array_equal(np.isfinite(arr[:20]),np.isfinite(current_ap)) and np.allclose(arr[:20],current_ap,rtol=0,atol=5e-8,equal_nan=True)
        for j,r in enumerate(sel.itertuples(index=False)):
            v=arr[:,j];ok=np.isfinite(v);vv=v[ok].astype(float);ci=np.percentile(vv,[2.5,97.5]);aprows.append(dict(task=task,contrast=name,label_index=j,label=r.label,point_estimate=r.point_estimate,bootstrap_mean=vv.mean(),ci_low=ci[0],ci_high=ci[1],n_valid=ok.sum(),B=2000,unstable=ok.mean()<.9,nitro_extremely_unstable=r.label=='nitro',source=source,source_key=source_key))
        k=task+'|'+name;ap_arrays[k]=arr;ap_flags[k]=np.isfinite(arr).astype(np.uint8)
    for key in c7['entries']:
        task,old=key.split('|');name=aliases.get(old)
        if name:add_ap(task,name,c7a[key],C+'c7_per_label_bootstrap_effects.npz',key)
    c2='runs/LINE-C-C2-VERIFY-R1/';c2a=np.load(src(c2+'bootstrap_effects.npz'))
    for task in ('Shared14','UVSPEC15'):
        for key,name in [('fusion_vs_best_single','mlp3-best'),('three_vs_two','mlp3-mlp2')]:
            k=task+'|'+key+'|per_label_delta';add_ap(task,name,c2a[k],c2+'bootstrap_effects.npz',k)
    save('T6_paired_ap_historical_intervals.csv',pd.DataFrame(aprows));np.savez_compressed(out/'T6_paired_ap_historical_effects.npz',**ap_arrays);np.savez_compressed(out/'T6_paired_ap_historical_valid.npz',**ap_flags)
    # S1 is point sensitivity (SAP section 9 does not explicitly require a CI).
    sens=p[['experiment_id','task','seed','condition_group','support_weighted_macro_ap','macro_ap_exclude_nitro']].copy();sens.loc[sens.task=='UVSPEC15','macro_ap_exclude_nitro']=np.nan;sens['exclude_nitro_status']=np.where(sens.task=='Shared14','APPLICABLE','NOT_APPLICABLE');save('S1_sensitivity.csv',sens)
    # Correct stale gap values after C2 train diagnostics are replaced.
    tv=read(C+'train_validation_test_table.csv');su=read('runs/LINE-C-C8-PRE-R1/c2_train_diagnostic_supplement.csv').set_index('experiment_id');assert len(su)==42 and set(su.diag_index_sha256)=={'ed7e976a4632fceb5e5c6fb31d950f14c72b295ed3a38851db3f9f54d2f75307'}
    sel=tv.experiment_id.isin(su.index);tv.loc[sel,'train_diagnostic_macro_ap']=tv.loc[sel,'experiment_id'].map(su.train_diag_macro_ap);tv.loc[sel,'train_scope']='fixed 20000 rows (RNG 20261208)';tv['gap']=tv.train_diagnostic_macro_ap-tv.val_macro_ap;tv['test']='NOT EXECUTED';save('T7_train_validation_test.csv',tv)
    # Exact parameter identity directly from frozen matrix (includes extra frozen params).
    pm=m[m.trained=='yes'][['experiment_id','task','seed','fusion_architecture','modalities','aux_lambda','trainable_params','frozen_backbone_params','extra_frozen_params']];assert len(pm)==144;save('T8_parameters.csv',pm)
    gate=read(C+'gate_per_seed_correlations.csv');save('T9_gate_correlations.csv',gate);sub=read(C+'structure_subgroup_supplement.csv');sub=sub.rename(columns={'note_label_denominator':'note_row_count'});save('T9_subgroups.csv',sub)
    for stage in ['C3-C4-ANALYSIS','C5-ANALYSIS','C6-ANALYSIS']:
        gg=jread('runs/LINE-C-'+stage+'/gate_diagnostics.json');(out/('T9_gate_diagnostics_'+stage+'.json')).write_text(json.dumps(gg,ensure_ascii=False,indent=2))
    mask=read('runs/LINE-C-C7-ANALYSIS/mask_intervention_metrics.csv');vv=read(C+'validation_metrics.csv').set_index('experiment_id');assert len(mask)==12
    for i,r in mask.iterrows():
        v=vv.loc[r.experiment_id];assert abs(v.macro_f1_valf1-r.masked_macro_f1_valf1)<1e-12
    mask['threshold_policy']='source_normal_model_frozen_valf1';mask['scope']='VALIDATION_ONLY';save('T10_mask_interventions.csv',mask)
    aux=read('runs/LINE-C-C6-ANALYSIS/auxiliary_metrics.csv');assert len(aux)==36;save('C6_AUX_auxiliary_metrics.csv',aux)
    # Frozen preselected roles, not selected here from Test.
    rank=read(C+'validation_model_ranking.csv');save('validation_preselected_roles.csv',rank.groupby('task',sort=False).head(1).assign(role='validation_preselected_performance_candidate'));(out/'main_model_role.json').write_text(json.dumps({'role':'primary_research_model','architecture':'chem_label_gate','test_reselection':False},indent=2))
    def evidence(task,n):
        x=formal[(formal.task==task)&(formal.contrast==n)];assert len(x)==1;r=x.iloc[0];status='PROVISIONAL_SUPPORTED' if r.point_estimate>0 and r.ci_low>0 else 'PROVISIONAL_NOT_SUPPORTED' if r.point_estimate<=0 and r.ci_high<0 else 'PROVISIONAL_INSUFFICIENT';return dict(contrast=n,point=float(r.point_estimate),ci=[float(r.ci_low),float(r.ci_high)],n_valid=int(r.n_valid),B=int(r.B),status=status)
    hc={}
    for task in ('Shared14','UVSPEC15'):
        h1=[evidence(task,n) for n in ['linear3-best','mlp3-best','sample-best','label-best','chem-best','avg3-best']];h2=[evidence(task,n) for n in ['mlp3-mlp2','linear3-linear2','avg3-avg2']];h3=[evidence(task,n) for n in ['sample-static','label-sample','sample-capacity']];h4=[evidence(task,n) for n in ['chem-matched','chem-perm_infer','chem-perm_train']];h6=[evidence(task,n) for n in ['mlp3-mlp2','delta_chem','delta_mitigation']];w=sum(x['status']=='PROVISIONAL_SUPPORTED' for x in h4)
        hc[task]={'HC1':{'status':'PROVISIONAL_SUPPORTED' if any(x['status']=='PROVISIONAL_SUPPORTED' for x in h1) else 'PROVISIONAL_NOT_SUPPORTED' if all(x['status']=='PROVISIONAL_NOT_SUPPORTED' for x in h1) else 'PROVISIONAL_INSUFFICIENT','evidence':h1},'HC2':h2,'HC3':{'status':'NO_OBSERVED_ADVANTAGE' if not any(x['status']=='PROVISIONAL_SUPPORTED' for x in h3) else 'PARTIAL_EVIDENCE','evidence':h3},'HC4':{'status':'INDEPENDENT_CONTRIBUTION_SUPPORTED' if w==3 else 'PARTIAL_EVIDENCE' if w else 'NO_OBSERVED_INDEPENDENT_CONTRIBUTION','evidence':h4},'HC5':{'status':'DESCRIPTIVE','per_seed':gate[gate.task==task].to_dict('records'),'note':'Gate weights are not causal attribution or XAI.'},'HC6':{'status':'NOT_APPLICABLE' if h6[0]['point']>=0 else ('RELATIVE_MITIGATION_SUPPORTED' if h6[2]['ci'][0]>0 else 'INSUFFICIENT_OR_NEGATIVE'),'evidence':h6},'C6_AUX':[evidence(task,n) for n in ['aux01-aux0','aux03-aux0','aux10-aux0','auxchem03-auxchem0']]}
    (out/'HC_status.json').write_text(json.dumps(hc,ensure_ascii=False,indent=2))
    limitations={'absolute_ap_ci':'NOT_COMPUTED; existing historical paired AP CIs kept separately','historical_paired_ap_groups_imported':len(ap_arrays),'S1':'point estimates; SAP section 9 does not explicitly require sensitivity CIs','UVSPEC15_IR_vs_Raman_original_encoder_diagnostic':'NOT_COMPUTED in this supplement; use original Line B frozen probabilities, never substitute reheads','report_scope':'Validation-only; Test report generator/authorized adapter still required','f1_source':str(f1)}
    (out/'report_scope.json').write_text(json.dumps(limitations,indent=2))
    lines=['# Line C · Validation report supplement','', 'Exploratory / provisional. No family-wise error control. No Test evaluation.','',f'T1: {len(pt)} conditions, {len(t1)} seed-summary rows. T2–T5: 60 historical formal contrasts, B=2000.',f'T6: {len(lp)} per-label points, 5220 per-label absolute F1 intervals, paired F1 intervals in the F1 supplement; {len(ap_arrays)} historical paired AP groups. Absolute AP intervals not computed.', 'T7: corrected 42 C2 train diagnostics and gaps. T8: 144 trainable-model parameter rows. T9/T10: Validation-only mechanism evidence. S1: point sensitivity.','', '## Hypotheses']
    for task,h in hc.items():
        lines.extend(['',f'### {task}',f"HC1: {h['HC1']['status']}; HC3: {h['HC3']['status']}; HC4: {h['HC4']['status']}; HC5: DESCRIPTIVE; HC6: {h['HC6']['status']}."])
        for k in ('HC2','C6_AUX'):
            for e in h[k]:lines.append(f"- {k} {e['contrast']}: {e['point']:+.6f}, 95% CI [{e['ci'][0]:+.6f}, {e['ci'][1]:+.6f}], {e['n_valid']}/{e['B']}")
    lines.extend(['','## Boundaries','Gate weights do not establish causal chemical contributions. The primary research model and preselected performance candidates remain distinct. Test is NOT EXECUTED.','See report_scope.json for outstanding coverage.']);(out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    for a in archives.values():a.close()
    manifest=dict(classification='FORMAL_VALIDATION_EXPLORATORY',n_conditions=len(pt),n_seed_summary=len(t1),n_formal_contrasts=len(formal),n_per_label=len(lp),n_f1_intervals=len(ff),n_historical_paired_ap_groups=len(ap_arrays),n_t7=len(tv),n_mask=len(mask),source_sha256=sources,limitations=limitations,output_sha256={p.name:sha(p) for p in out.iterdir()});(out/'manifest.json').write_text(json.dumps(manifest,indent=2));return manifest

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',default='.');ap.add_argument('--f1',required=True);ap.add_argument('--out',required=True);a=ap.parse_args();r=Path(a.repo).resolve();print(json.dumps(build(lambda rel:r/rel,r/a.f1,r/a.out),indent=2))
if __name__=='__main__':main()
