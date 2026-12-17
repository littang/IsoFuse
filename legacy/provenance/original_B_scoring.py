import os
os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",NUMBA_NUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1")
import concurrent.futures as cf
import csv,hashlib,json,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from scipy.stats import rankdata
ROOT=Path("./isofuse_data/pdac_benchmark_20261123_v1")
HOME=Path("./isofuse_data/ab_fusion_exploration_20261204")
OUT=HOME/"latest_B_fair"
AS=["AdRoit","HVGStable","MuSiC","TypeExpert"]
MODEL=ROOT/"reports/stlearn_revised_fusion_development_20261129_v1"
sys.path.insert(0,str(HOME));from fusion_pilot import labels_for,write_json,write_csv
sys.path.insert(0,str(HOME/"source_snapshot/experiments/E12_v2_execution_20261203_v1/src"))
from evaluation import ap
torch.set_num_threads(2)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+"\n")
def casepath(a,case):
 return ROOT/"baseline_results"/("communication_validation_v1" if a=="AdRoit" else "composition_expert_communication_v1")/a/case
def rank(x):return rankdata(np.nan_to_num(np.asarray(x,float),nan=0),method="average")/len(x)
def weights():
 paths=[MODEL/"fusion_three/all_development_models/global_nonnegative_rank_weights/state_dict.pt",MODEL/"residual/all_development_models/native_strength_residual/state_dict.pt",MODEL/"LR_shared/frozen_candidates/observed_local3/state_dict.pt",MODEL/"residual/all_development_models/native_strength_residual/SOURCE_CONTEXT_SCALER.npz",MODEL/"LR_shared/frozen_candidates/observed_local3/SOURCE_SCALER.npz"]
 for p in paths:
  d=OUT/"models"/p.relative_to(MODEL);d.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,d)
 save(OUT/"MODEL_SHA256.json",{str(p.relative_to(MODEL)):sha(p) for p in paths})
 states=[torch.load(p,map_location="cpu",weights_only=True) for p in paths[:3]]
 return states,np.load(paths[3]),np.load(paths[4])
def stlearn_job(a,case,view):
 target=OUT/"stlearn"/a/"cases"/case/view/"TYPE_PAIR_SCORES.tsv"
 if a=="TypeExpert":
  old=ROOT/"reports/stlearn_revised_TypeExpert_validation_20261130_v1/cases"/case/view
  status=json.loads((old/"STATUS.json").read_text());assert status["n_pairs"]==1000 and status["n_perms"]==100 and status["seed"]==20261124
  target.parent.mkdir(parents=True,exist_ok=True)
  for name in ["TYPE_PAIR_SCORES.tsv","STATUS.json","LR_SUMMARY.tsv"]:shutil.copy2(old/name,target.parent/name)
  return a,case,view
 if target.exists():
  status=json.loads((target.parent/"STATUS.json").read_text())
  if status["status"]=="COMPLETE":return a,case,view
 log=OUT/"logs"/f"{a}__{case}__{view}.log";log.parent.mkdir(exist_ok=True)
 with log.open("w") as h:
  subprocess.run([str(ROOT/"envs/stlearn_pilot_v1/bin/python"),str(OUT/f"stlearn_{a}.py"),case,view],stdout=h,stderr=subprocess.STDOUT,check=True)
 return a,case,view
def predict(a,case,view,states,rs,ls):
 C=casepath(a,case)
 table=C/"alignment"/f"{view}_ALIGNED_OBSERVED_FEATURES.tsv.gz"
 f=pd.read_csv(table,sep="\t")
 lr=pd.read_csv(C/"COMMON_LR.tsv",sep="\t")
 mapping=dict(zip(lr.ligand+"_"+lr.receptor,lr.interaction_name))
 s=pd.read_csv(OUT/"stlearn"/a/"cases"/case/view/"TYPE_PAIR_SCORES.tsv",sep="\t")
 s["interaction_name"]=s.lr_name.map(mapping)
 keys=["interaction_name","sender","receiver"]
 assert s.interaction_name.notna().all() and not s.duplicated(keys).any()
 f=f.drop(columns=["stlearn_p","stlearn_score"]).merge(s.rename(columns={"pvalue":"stlearn_p","raw_count":"stlearn_score"})[keys+["stlearn_p","stlearn_score"]],on=keys,how="left",validate="one_to_one",sort=False)
 pfile=C/f"{view}_PROPORTIONS.tsv";p=pd.read_csv(pfile,sep="\t",index_col=0)
 xy=pd.read_csv(C/"coordinates.tsv",sep="\t",index_col=0)
 assert p.index.equals(xy.index) and np.allclose(p.sum(1),1,atol=2e-6)
 types=p.columns.to_numpy(str);grid=pd.MultiIndex.from_product([lr.interaction_name,types,types]).to_frame(index=False)
 assert np.array_equal(f[keys].to_numpy(str),grid.to_numpy(str))
 pp=p.to_numpy(float);pp/=pp.sum(1,keepdims=True)
 genes=pd.read_csv(C/"genes.tsv",header=None)[0].tolist();gm={g:i for i,g in enumerate(genes)}
 x=np.load(C/f"{view}_CP10000.npy",mmap_mode="r")
 L=np.asarray(x[:,[gm[g] for g in lr.ligand]],float)
 Q=np.asarray(x[:,[gm[g] for g in lr.receptor]],float)
 _,nn=cKDTree(xy[["pxl_col","pxl_row"]].to_numpy()).query(xy[["pxl_col","pxl_row"]].to_numpy(),k=31)
 nn=np.stack([v[v!=i][:30] for i,v in enumerate(nn)])
 z=[]
 for k in [6,15,30]:
  _,neighbors=cKDTree(xy[["pxl_col","pxl_row"]].to_numpy()).query(xy[["pxl_col","pxl_row"]].to_numpy(),k=k+1)
  nn=np.stack([v[v!=i][:k] for i,v in enumerate(neighbors)])
  nearp=pp[nn[:,:k]].mean(1);support=pp.T@nearp
  nearq=(pp[nn[:,:k],None,:]*Q[nn[:,:k],:,None]).mean(1)
  mass=np.einsum("nl,nt,nlu->ltu",L,pp,nearq,optimize=True)
  normalized=np.divide(mass,support[None],out=np.zeros_like(mass),where=support[None]>1e-12)
  z.append(np.log1p(normalized))
 z=np.stack(z,-1).reshape(len(lr),225,3).astype(np.float32).mean(1)
 ranks=np.stack([rank(np.where(f[t+"_p"].notna(),1-f[t+"_p"].fillna(0),0)) for t in ["spacci","stlearn","commot_dominant"]],1).astype(np.float32)
 raw=np.stack([rank(f[t+"_score"]) for t in ["spacci","stlearn","commot_dominant"]],1).astype(np.float32)
 bm,rm,lm=states
 with torch.no_grad():
  b=torch.nn.functional.softplus(bm["log_slope"])*(torch.tensor(ranks)*torch.softmax(bm["weight"],0)).sum(1)+bm["bias"]
  r=b+.5*torch.tanh(torch.tensor(((raw-rs["mean"][:3])/rs["scale"][:3]).astype(np.float32))@rm["coefficient"]+rm["intercept"])
  off=.5*torch.tanh(torch.tensor(((z-ls["mean"])/ls["scale"]).astype(np.float32))@lm["coefficient"]+lm["intercept"])
  score=(r.double().reshape(-1,225)+off.double()[:,None]).numpy().reshape(len(lr),15,15)
 marginal=np.log(np.maximum(pp.mean(0),1e-8));m=np.tanh((marginal[:,None]+marginal[None,:]+6)/4)
 sourcehash={str(pfile):sha(pfile),str(table):sha(table),str(target:=OUT/"stlearn"/a/"cases"/case/view/"TYPE_PAIR_SCORES.tsv"):sha(target)}
 dest=OUT/"B_predictions"/a/case/f"{view}.npz";dest.parent.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(dest,S0=score,m=m,lr=lr.interaction_name.to_numpy(str),types=types)
 return {"A":a,"case":case,"view":view,"path":str(dest),"sha256":sha(dest),"inputs":sourcehash}
def main():
 OUT.mkdir(exist_ok=True)
 assert not (OUT/"COMPLETE.json").exists()
 parents=sorted(p.name for p in (HOME/"label_snapshot/G2").iterdir())
 worker=(ROOT/"reports/stlearn_revised_TypeExpert_validation_20261130_v1/worker.py").read_text()
 for a in AS:
  text=worker.replace("O=R/'reports/stlearn_revised_TypeExpert_validation_20261130_v1'","O=Path("+repr(str(OUT/"stlearn"/a))+")")
  text=text.replace("C=R/'baseline_results/composition_expert_communication_v1/TypeExpert'/case","C=Path("+repr(str(casepath(a,"")))+")/case")
  (OUT/f"stlearn_{a}.py").write_text(text)
 jobs=[(a,c,v) for a in AS for c in parents for v in ["native","half"]]
 save(OUT/"PROTOCOL.json",{"A":AS,"B":"20261129 stlearn_revised fusion3+residual+observed_local3","jobs":240,"stlearn":{"n_pairs":1000,"n_perms":100,"seed":20261124},"fusion_training":"previous G1-only common coefficients, same for all A","G3_access":False,"G2_exploratory":True})
 with cf.ThreadPoolExecutor(max_workers=10) as pool:
  for n,result in enumerate(pool.map(lambda j:stlearn_job(*j),jobs),1):
   save(OUT/"STATUS.json",{"phase":"corrected_stlearn","completed":n,"total":240})
   if n%20==0: print("STLEARN",n,flush=True)
 states,rs,ls=weights();lock=[]
 with cf.ThreadPoolExecutor(max_workers=4) as pool:
  for result in pool.map(lambda job:predict(*job,states,rs,ls),jobs):
   lock.append(result)
   save(OUT/"STATUS.json",{"phase":"latest_B","completed":len(lock),"total":240})
   if len(lock)%20==0:print("SCORED",len(lock),flush=True)
 save(OUT/"PREDICTION_LOCK.json",lock)
 fit=json.loads((HOME/"pilot_results/FROZEN_FIT.json").read_text())["coef"]
 rows=[]
 for item in lock:
  assert sha(item["path"])==item["sha256"]
  with np.load(item["path"]) as d:
   y=labels_for(item["case"],"G2",d["lr"],d["types"])
   raw=d["S0"];base=(raw-raw.mean())/max(raw.std(),1e-8)
   gate=1-abs(2*(rankdata(raw.reshape(-1,225),axis=1).reshape(raw.shape)-.5)/225-1)
   scores={"none":raw,"M_add":base+d["m"]*fit["M_add"][0],"M_gate":base+d["m"]*(fit["M_gate"][0]+gate*fit["M_gate"][1])}
   for method,s in scores.items():
    within=[ap(yy,ss) for yy,ss in zip(y.reshape(-1,225),s.reshape(-1,225)) if yy.any() and not yy.all()]
    rows.append({"A":item["A"],"case":item["case"],"view":item["view"],"fusion":method,"Overall_AP":ap(y.ravel(),s.ravel()),"Within_LR_AP":float(np.mean(within))})
 write_csv(OUT/"CASE_METRICS.csv",rows)
 summary=[]
 for a in AS:
  for method in ["none","M_add","M_gate"]:
   sel=[r for r in rows if r["A"]==a and r["fusion"]==method]
   summary.append({"A":a,"fusion":method,**{m:float(np.mean([r[m] for r in sel])) for m in ["Overall_AP","Within_LR_AP"]}})
 write_csv(OUT/"SUMMARY.csv",summary)
 save(OUT/"COMPLETE.json",{"cases":len(rows),"prediction_views":len(lock),"same_B_hashes":json.loads((OUT/"MODEL_SHA256.json").read_text()),"G3_access":False})
 print(json.dumps(summary,indent=2),flush=True)
if __name__=="__main__":main()

