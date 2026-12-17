from pathlib import Path
import json,time,os,subprocess,hashlib
import numpy as np,pandas as pd
CORE='./isofuse_env/envs/cci-core/bin/python';R=Path('./isofuse_data/pdac_benchmark_20261123_v1')
def cluster_all_gpu(adata,lr,out,n_permutations=100,random_seed=20261124,clustering='nnls_dominant',database_name='common_pilot'):
 start=time.perf_counter();out=Path(out);out.mkdir(parents=True,exist_ok=True);names=sorted(str(x) for x in adata.obs[clustering].unique());labels=np.asarray(adata.obs[clustering],str);mapping={v:i for i,v in enumerate(names)};codes=np.array([mapping[v] for v in labels],dtype=np.int64);np.random.seed(random_seed);perms=np.stack([codes]+[np.array([mapping[v] for v in np.random.permutation(labels)],dtype=np.int64) for _ in range(n_permutations)]);np.savez(out/'PERMUTATIONS.npz',codes=perms,names=np.array(names));manifest=[];observed=[];matrices=[];c=len(names)
 for index,row in lr.reset_index(drop=True).iterrows():
  key='commot-'+database_name+'-'+row.ligand+'-'+row.receptor;x=adata.obsp[key];assert np.isfinite(x.data).all() and (x.data>=0).all();co=x.tocoo();np.savez(out/('matrix_%04d.npz'%index),row=co.row.astype(np.int64),col=co.col.astype(np.int64),value=co.data.astype(np.float64));obs=np.empty((c,c))
  for i,name_i in enumerate(names):
   ix=np.where(labels==name_i)[0]
   for j,name_j in enumerate(names):obs[i,j]=x[ix,:][:,np.where(labels==name_j)[0]].mean()
  observed.append(obs);matrices.append(x);manifest.append({'index':int(index),'key':key,'ligand':row.ligand,'receptor':row.receptor,'nnz':int(x.nnz)})
 (out/'MANIFEST.json').write_text(json.dumps(manifest,indent=2));env={**os.environ,'CUDA_VISIBLE_DEVICES':os.environ.get('PDAC_COMMOT_GPU','1'),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
 with (out/'gpu_worker.log').open('w') as log:subprocess.run([CORE,str(R/'scripts/commot_cluster_gpu_worker_v1.py'),str(out)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,timeout=1800,check=True)
 estimate=np.load(out/'GPU_MEANS.npy');assert estimate.shape==(len(manifest),n_permutations+1,c,c);corrections=0;maxdiff=0
 for z,item in enumerate(manifest):
  obs=observed[z];est=estimate[z,1:];decisions=est>=obs[None,:,:];maxdiff=max(maxdiff,float(np.max(np.abs(estimate[z,0]-obs))));amb=np.isclose(est,obs[None,:,:],rtol=1e-10,atol=1e-14)&(obs[None,:,:]>0);x=matrices[z]
  for perm,i,j in zip(*np.where(amb)):
   ix=np.where(perms[perm+1]==i)[0];jx=np.where(perms[perm+1]==j)[0];decisions[perm,i,j]=x[ix,:][:,jx].mean()>=obs[i,j];corrections+=1
  pv=decisions.mean(0);ck='commot_cluster-'+clustering+'-'+database_name+'-'+item['ligand']+'-'+item['receptor'];adata.uns[ck]={'communication_matrix':pd.DataFrame(obs,index=names,columns=names),'communication_pvalue':pd.DataFrame(pv,index=names,columns=names)}
 result={'status':'COMPLETE_GPU_AGGREGATION','LR':len(manifest),'types':c,'n_permutations':n_permutations,'random_seed':random_seed,'tie_corrections_native_CPU':corrections,'max_abs_GPU_vs_native_observed_mean':maxdiff,'seconds':time.perf_counter()-start,'semantics':'same native cluster means and seeded label permutations; GPU sums; native CPU recomputation of near-threshold comparisons; no fewer permutations','GPU_timing':json.loads((out/'GPU_TIMING.json').read_text())};(out/'STATUS.json').write_text(json.dumps(result,indent=2));return result
