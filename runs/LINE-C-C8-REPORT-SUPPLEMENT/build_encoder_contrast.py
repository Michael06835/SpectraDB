from pathlib import Path
import numpy as np,pandas as pd
import argparse
ap=argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--out", required=True); args=ap.parse_args()
p=Path(args.repo).resolve()/"runs/LINE-C-C8-TEST-PREDICTIONS"; o=Path(args.out).resolve();ix=np.load(p/'scaffold_index.npy');dr=np.load(p/'scaffold_draw_matrix.npy');W=np.vstack([np.ones((1,len(ix)),np.int32),np.stack([np.bincount(a,minlength=2853)[ix] for a in dr]).astype(np.int32)]);yy=np.load(p/'conditions/LC-C2-BEST_SINGLE-Raman-UVSPEC15-S42/labels.npy');aps={}
for row in pd.read_csv(o/'UVSPEC15_original_encoder_metrics.csv').itertuples():
 pp=np.load(p/'encoder_probabilities'/f'{row.encoder_id}.npy');z=np.zeros(2001);ok=np.ones(2001,dtype=bool)
 for j in range(15):
  order=np.argsort(-pp[:,j],kind='stable');pr=pp[order,j];y=yy[order,j].astype(np.int32);ends=np.r_[np.flatnonzero(pr[1:]!=pr[:-1]),len(pr)-1]
  for start in range(0,2001,64):
   w=W[start:start+64,order];cp=np.cumsum(w*y,axis=1,dtype=np.int32)[:,ends];cw=np.cumsum(w,axis=1,dtype=np.int32)[:,ends];pos=cp[:,-1];neg=cw[:,-1]-pos;dp=np.diff(cp,prepend=0,axis=1);good=(pos>0)&(neg>0);z[start:start+64]+=np.divide(np.sum(dp*cp/np.maximum(cw,1),axis=1,dtype=np.float64),pos,out=np.zeros(len(w)),where=good);ok[start:start+64]&=good
 z/=15;z[~ok]=np.nan;assert abs(z[0]-row.macro_ap)<1e-10;aps[row.modality,row.seed]=z;print(row.encoder_id,z[0],flush=True)
pa=np.stack([aps['RAMAN',s]-aps['IR',s] for s in [42,123,2026]]);ef=pa.mean(0);va=ef[1:][np.isfinite(ef[1:])];l,h=np.quantile(va,[.025,.975]);pd.DataFrame([dict(contrast='original_Raman_minus_original_IR',point_estimate=ef[0],ci_low=l,ci_high=h,n_valid=len(va),B=2000,classification='FORMAL_TEST_EXPLORATORY_DESCRIPTIVE_SUPPLEMENT',seed_42=pa[0,0],seed_123=pa[1,0],seed_2026=pa[2,0])]).to_csv(o/'UVSPEC15_original_encoder_contrast.csv',index=False);np.savez_compressed(o/'UVSPEC15_original_encoder_effects.npz',effect=ef,per_seed=pa,valid=np.isfinite(ef));print('contrast',ef[0],l,h,len(va),flush=True)
