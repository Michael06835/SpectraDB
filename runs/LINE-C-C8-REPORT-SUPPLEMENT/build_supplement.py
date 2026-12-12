from pathlib import Path
import numpy as np,pandas as pd,json,hashlib,shutil
from sklearn.metrics import average_precision_score,roc_auc_score,f1_score
import argparse
ap=argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--out", required=True); args=ap.parse_args()
r=Path(args.repo).resolve(); d=r/"runs/LINE-C-C8-TEST-ANALYSIS-R1"; p=r/"runs/LINE-C-C8-TEST-PREDICTIONS"; b=r/"runs/LINE-C-C8-UNIT-B-R2/report"; out=Path(args.out).resolve(); out.mkdir(parents=True,exist_ok=True)
x=pd.read_csv(d/'condition_point_metrics.csv');v=pd.read_csv(b/'T1_condition_metrics.csv');tr=pd.read_csv(b/'T7_train_validation_test.csv');assert set(x.experiment_id)==set(v.experiment_id)
metrics=['macro_ap','macro_auroc','macro_f1_05','macro_f1_valf1','micro_f1_05','micro_f1_valf1'];t=x[['experiment_id','task','seed','config']+metrics].rename(columns={m:'test_'+m for m in metrics}).merge(v[['experiment_id','modalities','aux_lambda']+metrics].rename(columns={m:'val_'+m for m in metrics}),on='experiment_id',validate='one_to_one').merge(tr[['experiment_id','train_diagnostic_macro_ap','train_scope']],on='experiment_id',how='left',validate='one_to_one');t['train_scope']=t.train_scope.fillna('NOT_AVAILABLE_FOR_EVALUATION_ONLY_CONDITION');t['train_minus_val_ap']=t.train_diagnostic_macro_ap-t.val_macro_ap;t['test_minus_val_ap']=t.test_macro_ap-t.val_macro_ap;t.to_csv(out/'T7_three_point_complete.csv',index=False);print('T7',len(t),t.train_diagnostic_macro_ap.notna().sum(),t.val_macro_ap.notna().sum(),flush=True)
for name in ['T8_parameters.csv','T10_mask_interventions.csv','T9_gate_correlations.csv','T9_subgroups.csv']:shutil.copyfile(b/name,out/('VALIDATION_ONLY_'+name if name.startswith(('T9','T10')) else name))
pl=pd.read_csv(d/'condition_per_label_metrics.csv');pl['ap_minus_prevalence']=pl.ap-pl.prevalence;pl['nitro_extremely_unstable']=pl.label.eq('nitro');pl.to_csv(out/'T6_per_label_conditions_complete.csv',index=False)
s=x[['experiment_id','task','seed','support_weighted_macro_ap','macro_ap_exclude_nitro']].copy();s.loc[s.task!='Shared14','macro_ap_exclude_nitro']=np.nan;s['exclude_nitro_status']=np.where(s.task=='Shared14','APPLICABLE','NOT_APPLICABLE');s.to_csv(out/'S1_sensitivity_complete.csv',index=False)
A=dict(np.load(d/'bootstrap_effects.npz'));res=[];draw_arrays={}
for k,a in A.items():
 if not k.endswith('|ap'):continue
 task,fam,name,_=k.split('|');q=pl[pl.experiment_id.eq(x[x.task.eq(task)].iloc[0].experiment_id)].sort_values('label_index');assert len(q)==a.shape[1];support=q.support.to_numpy();vals={'support_weighted_macro_ap':(a*support).sum(1)/support.sum()}
 if task=='Shared14':vals['macro_ap_exclude_nitro']=a[:,q.label.ne('nitro').to_numpy()].mean(1)
 for metric,z in vals.items():
  yy=z[1:][np.isfinite(z[1:])];l,h=np.quantile(yy,[.025,.975]);res.append(dict(task=task,family=fam,contrast=name,metric=metric,point_estimate=z[0],ci_low=l,ci_high=h,n_valid=len(yy),B=2000,valid_ratio=len(yy)/2000,unstable=len(yy)<1800,classification='FORMAL_TEST_EXPLORATORY_SENSITIVITY'));draw_arrays['|'.join([task,fam,name,metric])]=z
pd.DataFrame(res).to_csv(out/'S1_paired_sensitivity.csv',index=False);np.savez_compressed(out/'S1_paired_effects.npz',**draw_arrays);print('S1',len(res),flush=True)
ys={task:np.load(p/'conditions'/x[x.task.eq(task)].iloc[0].experiment_id/'labels.npy') for task in ['Shared14','UVSPEC15']};aux=pd.read_csv(d/'C6_AUX_test_aux_metrics.csv');errs=[]
for a in aux.to_dict('records'):
 yy=ys['UVSPEC15' if a['task']=='Shared14' else 'Shared14'];pp=np.load(p/'conditions'/a['experiment_id']/'aux_probabilities.npy');vals=[average_precision_score(yy,pp,average='macro'),roc_auc_score(yy,pp,average='macro'),f1_score(yy,pp>=.5,average='macro',zero_division=0)];errs.extend(abs(z-a[k]) for z,k in zip(vals,['aux_macro_ap','aux_macro_auroc','aux_macro_f1_05']))
print('aux verify',max(errs),flush=True)
rows=[]
for q in x.to_dict('records'):
 f=p/'conditions'/q['experiment_id']/'gate.npy'
 if not f.exists():continue
 g=np.load(f);mods=v.loc[v.experiment_id.eq(q['experiment_id']),'modalities'].iloc[0].split('+');names=json.load(open(f.parent/'label_names.json'));base={k:q[k] for k in ['experiment_id','task','seed','config']}
 if q['config']=='generic_attention':
  for i,m in enumerate(mods):
   for j,n in enumerate(mods):rows.append({**base,'weight_scope':'attention_query_key','label':'','query_modality':m,'modality':n,'mean_weight':float(g[:,i,j].mean(dtype=np.float64))})
 elif g.ndim==2:
  for j,m in enumerate(mods):rows.append({**base,'weight_scope':'static' if q['config']=='static_weight' else 'sample','label':'','query_modality':'','modality':m,'mean_weight':float(g[:,j].mean(dtype=np.float64))})
 else:
  assert g.shape[1]==len(names)
  for i,n in enumerate(names):
   for j,m in enumerate(mods):rows.append({**base,'weight_scope':'label','label':n,'query_modality':'','modality':m,'mean_weight':float(g[:,i,j].mean(dtype=np.float64))})
pd.DataFrame(rows).to_csv(out/'T9_gate_descriptive_complete.csv',index=False);print('gate',len(rows),flush=True)
# encoder points only, no model forward
rows=[]
for mod in ['IR','RAMAN']:
 for seed,suf in [(42,'FULL'),(123,'SEED123'),(2026,'SEED2026')]:
  eid=f'EXP-{mod}-003-UVSPEC15-{suf}';pp=np.load(p/'encoder_probabilities'/f'{eid}.npy');yy=ys['UVSPEC15'];rows.append(dict(encoder_id=eid,modality=mod,seed=seed,macro_ap=average_precision_score(yy,pp,average='macro'),macro_auroc=roc_auc_score(yy,pp,average='macro'),macro_f1_05=f1_score(yy,pp>=.5,average='macro',zero_division=0)))
e=pd.DataFrame(rows);e.to_csv(out/'UVSPEC15_original_encoder_metrics.csv',index=False);print(e.to_string(index=False));print(pd.DataFrame(res).query('metric=="macro_ap_exclude_nitro" and contrast in ["mlp3-best","chem-best","mlp3-mlp2","linear3-linear2","avg3-avg2","sample-capacity","chem-matched","chem-perm_infer","chem-perm_train"]').to_string(index=False))
