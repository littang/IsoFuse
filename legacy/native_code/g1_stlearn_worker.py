import os,sys,time,json,traceback
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2';os.environ['NUMBA_NUM_THREADS']='2'
from pathlib import Path
import numpy as np,pandas as pd,anndata as ad,stlearn as st
R=Path('./isofuse_data/pdac_benchmark_20261123_v1');O=Path(os.environ['G1_INPUT_RUN']);case,view=sys.argv[1:];assert case.startswith('heldout_') and view in ('native','half');C=O/'cases'/case;D=C/view/'stlearn';D.mkdir(parents=True,exist_ok=True);t=time.monotonic()
try:
 proto=json.loads((C/'PROTOCOL.json').read_text());genes=pd.read_csv(C/'genes.tsv',header=None)[0].astype(str).to_numpy();bars=pd.read_csv(C/'barcodes.tsv',header=None)[0].astype(str).tolist();coord=pd.read_csv(C/'coordinates.tsv',sep='\t',index_col=0).loc[bars];prop=pd.read_csv(C/(view+'_PROPORTIONS.tsv'),sep='\t',index_col=0).loc[bars];lr=st.tl.cci.read_lr_pairs(C/'COMMON_LR.csv',species='human');cp=np.load(C/(view+'_CP10000.npy'),mmap_mode='r');keep=np.array(['_' not in g for g in genes]);X=np.asarray(cp[:,keep]);gg=genes[keep];detect=np.count_nonzero(X,axis=0)>=3;X=X[:,detect];gg=gg[detect];X=X*(10000/np.maximum(X.sum(axis=1,keepdims=True),1e-30));a=ad.AnnData(X);a.var_names=gg;a.obs_names=bars;a.obsm['spatial']=coord[['pxl_col','pxl_row']].to_numpy(float);a.obs['imagecol']=a.obsm['spatial'][:,0];a.obs['imagerow']=a.obsm['spatial'][:,1]
 t1=time.monotonic();res=st.tl.cci.run(a,lr,min_spots=3,distance=proto['radius_pixels'],n_pairs=1000,n_cpus=2,random_state=20261124,verbose=False,save_bg=False);s1=time.monotonic()-t1;lrs=pd.read_csv(C/'COMMON_LR.tsv',sep='\t');assert set(res.var_names)==set(lrs.ligand.astype(str)+'_'+lrs.receptor.astype(str));selected=int((res.var['n_spots_sig']>3).sum());res.write_h5ad(D/'LR_STAGE1_BEFORE_COMPOSITION.h5ad');a.obs['composition']=pd.Categorical(prop.idxmax(axis=1));a.uns['composition']=prop.copy();t2=time.monotonic()
 if selected:st.tl.cci.run_cci(a,use_label='composition',lr_results=res,spot_mixtures=True,min_spots=3,sig_spots=True,cell_prop_cutoff=.2,p_cutoff=.05,n_perms=100,n_cpus=2,random_state=20261124,verbose=False)
 s2=time.monotonic()-t2;raw=res.uns.get('per_lr_cci_raw_composition',{});pv=res.uns.get('per_lr_cci_pvals_composition',{});rows=[]
 for name,tab in raw.items():
  for sender in tab.index:
   for receiver in tab.columns:rows.append((name,sender,receiver,float(tab.loc[sender,receiver]),float(pv[name].loc[sender,receiver]) if name in pv else np.nan))
 pd.DataFrame(rows,columns=['lr_name','sender','receiver','raw_count','pvalue']).to_csv(D/'TYPE_PAIR_SCORES.tsv',sep='\t',index=False);res.var.to_csv(D/'LR_SUMMARY.tsv',sep='\t');info={'status':'COMPLETE','case':case,'view':view,'upstream':'TypeExpert','n_pairs':1000,'n_perms':100,'seed':20261124,'selected_LR':selected,'score_rows':len(rows),'stage1_seconds':s1,'stage2_seconds':s2,'total_seconds':time.monotonic()-t,'truth_read':False};(D/'STATUS.json').write_text(json.dumps(info,indent=2));print(json.dumps(info),flush=True)
except Exception as e:
 (D/'STATUS.json').write_text(json.dumps({'status':'FAILED','error':repr(e),'traceback':traceback.format_exc()},indent=2));raise
