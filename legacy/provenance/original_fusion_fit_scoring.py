import os
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
from pathlib import Path
import concurrent.futures as cf
import inspect,json,hashlib,shutil,sys,time,csv
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
HOME=Path("./isofuse_data/ab_fusion_exploration_20261204")
ROOT=Path("./isofuse_data/pdac_benchmark_20261123_v1")
OUT=HOME/"independent_fusion"
SRC=ROOT/"experiments/G1_TypeExpert_inputs_20261201_v1"
MODEL=ROOT/"reports/stlearn_revised_fusion_development_20261129_v1"
sys.path.insert(0,str(HOME))
import latest_B_fair as previous
from fusion_pilot import labels_for,write_csv,write_json,pair_rows
sys.path.insert(0,str(HOME/"source_snapshot/experiments/E12_v2_execution_20261203_v1/src"))
from evaluation import ap
AS=["AdRoit","HVGStable","MuSiC","TypeExpert"]
BS=["SpaCCI","stLearn","COMMOT","equal3","equal_SpaCCI_COMMOT","fusion3","residual","S0"]
SEEDS=[20261204,20261205,20261206]
KEYS=["interaction_name","sender","receiver"]
torch.set_num_threads(1)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,z):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(z,indent=2)+"\n")
def link(src,dst):
 if not dst.exists():dst.symlink_to(Path(src).resolve(strict=True))
def sourcecase(a,c):
 if c.startswith("development_G1_"):
  return OUT/"G1"/a/"cases"/c if a in ["HVGStable","MuSiC"] else (SRC/"cases"/c if a=="TypeExpert" else ROOT/"baseline_results/communication_adroit_development_v1/AdRoit"/c)
 return ROOT/"baseline_results"/("communication_validation_v1" if a=="AdRoit" else "composition_expert_communication_v1")/a/c
def fixture(a,c):
 f=OUT/"fixtures"/a/c;f.mkdir(parents=True,exist_ok=True)
 src=sourcecase(a,c)
 for name in ["genes.tsv","barcodes.tsv","coordinates.tsv","COMMON_LR.tsv","COMMON_LR.csv","native_CP10000.npy","half_CP10000.npy"]:
  link(src/name,f/name)
 for v in ["native","half"]:
  link(src/f"{v}_PROPORTIONS.tsv",f/f"{v}_PROPORTIONS.tsv")
  (f/"alignment").mkdir(exist_ok=True)
  target=f/"alignment"/f"{v}_ALIGNED_OBSERVED_FEATURES.tsv.gz"
  starget=OUT/"scores/stlearn"/a/"cases"/c/v
  starget.mkdir(parents=True,exist_ok=True)
  if c.startswith("validation_G2_"):
   table=HOME/"latest_B_fair/stlearn"/a/"cases"/c/v/"TYPE_PAIR_SCORES.tsv"
   link(table,starget/"TYPE_PAIR_SCORES.tsv")
   if not target.exists():shutil.copy2(src/"alignment"/target.name,target)
  elif a=="AdRoit":
   table=MODEL/"features"/c/f"{v}_ALIGNED_FEATURES.tsv.gz"
   d=pd.read_csv(table,sep="\t")
   lr=pd.read_csv(f/"COMMON_LR.tsv",sep="\t")
   inv=dict(zip(lr.interaction_name,lr.ligand+"_"+lr.receptor))
   st=d[d.stlearn_p.notna()][KEYS+["stlearn_p","stlearn_score"]].copy()
   st["lr_name"]=st.interaction_name.map(inv)
   st.rename(columns={"stlearn_p":"pvalue","stlearn_score":"raw_count"}).to_csv(starget/"TYPE_PAIR_SCORES.tsv",sep="\t",index=False)
   if not target.exists():shutil.copy2(table,target)
  else:
   link(src/v/"stlearn/TYPE_PAIR_SCORES.tsv",starget/"TYPE_PAIR_SCORES.tsv")
   if target.exists():continue
   lr=pd.read_csv(f/"COMMON_LR.tsv",sep="\t")
   types=pd.read_csv(f/f"{v}_PROPORTIONS.tsv",sep="\t",index_col=0).columns
   grid=pd.MultiIndex.from_product([lr.interaction_name,types,types],names=KEYS).to_frame(index=False)
   sp=pd.read_csv(src/v/"spacci/STRUCTURAL_SUPPORT_AUDIT.tsv",sep="\t")
   support=sp.native_model_support.astype(str).str.upper().map({"TRUE":True,"FALSE":False})
   assert support.notna().all()
   sp["spacci_p"]=sp.PValue;sp["spacci_score"]=np.where(support,sp.native_formula_strength,0)
   st=pd.read_csv(starget/"TYPE_PAIR_SCORES.tsv",sep="\t")
   st["interaction_name"]=st.lr_name.map(dict(zip(lr.ligand+"_"+lr.receptor,lr.interaction_name)))
   st=st.rename(columns={"pvalue":"stlearn_p","raw_count":"stlearn_score"})
   co=pd.read_csv(src/v/"commot/NATIVE_DOMINANT_CLUSTER_SCORES.tsv",sep="\t").rename(columns={"pvalue":"commot_dominant_p","score":"commot_dominant_score"})
   for tab,cols in [(sp,["spacci_p","spacci_score"]),(st,["stlearn_p","stlearn_score"]),(co,["commot_dominant_p","commot_dominant_score"])]:
    assert not tab.duplicated(KEYS).any()
    grid=grid.merge(tab[KEYS+cols],on=KEYS,how="left",validate="one_to_one",sort=False)
   grid.to_csv(target,sep="\t",index=False)
 return f
def modelset(c):
 held=next(h for h in ["PDAC1","PDAC2","PDAC3"] if "_"+h+"_" in c)
 if c.startswith("development_G1_"):
  b=MODEL/"fusion_three/checkpoints"/held/"global_nonnegative_rank_weights/20261125"
  r=MODEL/"residual/checkpoints"/held/"native_strength_residual/20261125"
  l=MODEL/"LR_shared/checkpoints"/held/"observed_local3/20261126"
 else:
  b=MODEL/"fusion_three/all_development_models/global_nonnegative_rank_weights"
  r=MODEL/"residual/all_development_models/native_strength_residual"
  l=MODEL/"LR_shared/frozen_candidates/observed_local3"
 assert c not in json.loads((l/"MODEL.json").read_text())["training_cases"]
 files=[b/"state_dict.pt",r/"state_dict.pt",l/"state_dict.pt",r/"SOURCE_CONTEXT_SCALER.npz",l/"SOURCE_SCALER.npz"]
 for p in files:
  d=OUT/"model_snapshot"/p.relative_to(MODEL);d.parent.mkdir(parents=True,exist_ok=True)
  if not d.exists():shutil.copy2(p,d)
  assert sha(p)==sha(d)
 return [torch.load(p,map_location="cpu",weights_only=True) for p in files[:3]],np.load(files[3]),np.load(files[4])
def prepare_scores():
 previous.OUT=OUT/"scores";previous.casepath=lambda a,c:OUT/"fixtures"/a/c
 text=inspect.getsource(previous.predict)
 old='np.savez_compressed(dest,S0=score,m=m,lr=lr.interaction_name.to_numpy(str),types=types)'
 new='np.savez_compressed(dest,S0=score,m=m,lr=lr.interaction_name.to_numpy(str),types=types,fusion3=b.numpy().reshape(score.shape),residual=r.numpy().reshape(score.shape),SpaCCI=ranks[:,0].reshape(score.shape),stLearn=ranks[:,1].reshape(score.shape),COMMOT=ranks[:,2].reshape(score.shape),equal3=ranks.mean(1).reshape(score.shape),equal_SpaCCI_COMMOT=ranks[:,[0,2]].mean(1).reshape(score.shape))'
 assert text.count(old)==1
 text=text.replace(old,new)
 exec(compile(text,"independent_predict","exec"),previous.__dict__)
 parents=sorted(json.loads((HOME/"label_snapshot/MANIFEST.json").read_text())["records"])
 jobs=[(a,c,v) for a in AS for c in parents for v in ["native","half"]]
 for a in AS:
  for c in parents:fixture(a,c)
 models={c:modelset(c) for c in parents}
 def job(t):
  a,c,v=t;p=previous.OUT/"B_predictions"/a/c/f"{v}.npz";receipt=p.with_suffix(".json")
  if p.exists() and receipt.exists():
   z=json.loads(receipt.read_text());assert sha(p)==z["sha256"];return z
  z=previous.predict(a,c,v,*models[c]);save(receipt,z);return z
 locks=[]
 with cf.ThreadPoolExecutor(max_workers=4) as pool:
  for z in pool.map(job,jobs):
   locks.append(z);save(OUT/"SCORE_STATUS.json",{"completed":len(locks),"total":480})
   if len(locks)%30==0:print("SCORE",len(locks),flush=True)
 save(OUT/"SCORE_LOCK.json",locks)
 return jobs
def design(z,b):
 s=z[b];s=(s-s.mean())/max(s.std(),1e-8)
 gate=1-abs(2*(rankdata(s.reshape(-1,225),axis=1).reshape(s.shape)-.5)/225-1)
 m=np.broadcast_to(z["m"],s.shape)
 return s,np.stack([m,m*gate],-1)
def fit_one(a,b,seed):
 arrays=[]
 for p in sorted((OUT/"scores/B_predictions"/a).glob("development_G1_*/*.npz")):
  c=p.parent.name;v=p.stem
  with np.load(p) as z:
   y=labels_for(c,"G1",z["lr"],z["types"]);s,h=design(z,b)
   arrays.append(pair_rows(c+"|"+str(seed),v,s,h,y))
 x,d,w=(np.concatenate([q[i] for q in arrays]) for i in range(3));w/=len(arrays)
 result={}
 for name,cols in [("M_add",[0]),("M_gate",[0,1]),("M_only",[0])]:
  xx=x[:,cols];offset=d if name!="M_only" else np.zeros_like(d)
  def loss(beta):
   margin=offset+xx@beta
   return w@np.logaddexp(0,-margin)+.02*(beta@beta),xx.T@(-w*expit(-margin))+.04*beta
  r=minimize(loss,np.zeros(len(cols)),jac=True,bounds=[(-2,2)]*len(cols),method="L-BFGS-B",options={"maxiter":200,"ftol":1e-10,"gtol":1e-7})
  assert r.success,(a,b,seed,name,r.message)
  result[name]={"coefficient":r.x.tolist(),"nfev":r.nfev,"objective":float(r.fun)}
 return result
def train():
 fitted={}
 for a in AS:
  for b in BS:
   for seed in SEEDS:
    key=a+"__"+b+"__"+str(seed);p=OUT/"fits"/(key+".json")
    if p.exists():value=json.loads(p.read_text())
    else:value=fit_one(a,b,seed);save(p,value)
    fitted[key]=value
   print("FIT",a,b,flush=True)
 save(OUT/"FROZEN_FITS.json",fitted)
 return fitted

def fast_ap_rows(y,s):
 y=np.asarray(y,bool);s=np.asarray(s,float)
 assert y.shape==s.shape and y.ndim==2 and np.isfinite(s).all()
 order=np.argsort(-s,axis=1,kind="stable")
 sy=np.take_along_axis(y,order,axis=1);ss=np.take_along_axis(s,order,axis=1)
 tp=np.cumsum(sy,axis=1)
 end=np.concatenate([ss[:,:-1]!=ss[:,1:],np.ones((len(y),1),bool)],axis=1)
 last=np.maximum.accumulate(np.where(end,tp,0),axis=1)
 previous=np.concatenate([np.zeros((len(y),1)),last[:,:-1]],axis=1)
 precision=tp/np.arange(1,y.shape[1]+1)[None,:]
 total=y.sum(1)
 value=(np.where(end,tp-previous,0)*precision).sum(1)
 return np.divide(value,total,out=np.zeros_like(value),where=total>0)
def fast_metrics(y,s):
 overall=float(fast_ap_rows(y.reshape(1,-1),s.reshape(1,-1))[0])
 yy=y.reshape(-1,225);ss=s.reshape(-1,225)
 mixed=(yy.sum(1)>0)&(yy.sum(1)<225)
 assert mixed.any()
 within=float(fast_ap_rows(yy[mixed],ss[mixed]).mean())
 return overall,within

def evaluate(fits):
 rows=[];cache={}
 parents=sorted(p.name for p in (HOME/"label_snapshot/G2").iterdir())
 for a in AS:
  for c in parents:
   for v in ["native","half"]:
    with np.load(OUT/"scores/B_predictions"/a/c/f"{v}.npz") as z:
     y=labels_for(c,"G2",z["lr"],z["types"])
     for b in BS:
      base,h=design(z,b)
      for seed in SEEDS:
       fit=fits[a+"__"+b+"__"+str(seed)]
       predictions={"none":base}
       for name in ["M_add","M_gate","M_only"]:
        coef=np.asarray(fit[name]["coefficient"]);hh=h[...,:len(coef)]
        predictions[name]=(base if name!="M_only" else np.zeros_like(base))+hh@coef
       for f,s in predictions.items():
        key=(c,v,hashlib.sha256(s.tobytes()).hexdigest())
        if key not in cache:cache[key]=fast_metrics(y,s)
        overall,within=cache[key]
        rows.append({"A":a,"B":b,"fusion":f,"seed":seed,"case":c,"view":v,"Overall_AP":overall,"Within_LR_AP":within})
 write_csv(OUT/"CASE_METRICS.csv",rows)
 summary=[]
 for a in AS:
  for b in BS:
   for f in ["none","M_add","M_gate","M_only"]:
    rr=[r for r in rows if r["A"]==a and r["B"]==b and r["fusion"]==f]
    summary.append({"A":a,"B":b,"fusion":f,**{m:float(np.mean([q[m] for q in rr])) for m in ["Overall_AP","Within_LR_AP"]}})
 write_csv(OUT/"SUMMARY.csv",summary)
 save(OUT/"COMPLETE.json",{"rows":len(rows),"configurations":len(summary),"seeds":SEEDS,"G3_access":False})
 print("DONE",len(rows),flush=True)
def main():
 assert not (OUT/"COMPLETE.json").exists()
 save(OUT/"PROTOCOL.json",{"A":AS,"B":BS,"seeds":SEEDS,"G1":"30 parents, 2 views; B weights leave geometry out","G2":"30 parents, 2 paired views; previously inspected","fusion":["none","M_add","M_gate","M_only"],"lambda":.02,"maxiter":200,"source_only_training":True,"G3_access":False})
 while not (OUT/"NATIVE_COMPLETE.json").exists():time.sleep(15)
 prepare_scores();fits=train();evaluate(fits)
if __name__=="__main__":main()

