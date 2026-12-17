import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import json,hashlib,time,sys
import numpy as np,pandas as pd
R=Path('./isofuse_data/pdac_benchmark_20261123_v1');O=Path(__file__).resolve().parent.parent;S=O/'scripts';FROZEN=R/'reports/frozen_test_20261129_v1/frozen';MODELS=R/'reports/stlearn_revised_fusion_development_20261129_v1'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024*1024):h.update(b)
 return h.hexdigest()
def save(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()));tmp.write_text(json.dumps(obj,indent=2));tmp.replace(p)
O=Path(os.environ['G1_INPUT_RUN'])
def casepaths(case):
 assert case.startswith('heldout_')
 return O/'cases'/case,None,None
def freeze_check():
 assert (Path(os.environ['VALIDATION_ROOT'])/'frozen/SHA256SUMS').is_file()
def props(path,bars,types):
 p=pd.read_csv(path,sep='\t',index_col=0);assert set(p.index)==set(bars) and set(p.columns)==set(types);v=p.loc[bars,types].to_numpy(float);assert np.isfinite(v).all() and v.min()>=-1e-10 and np.allclose(v.sum(1),1,atol=1e-6);v=np.maximum(v,0);v/=v.sum(1,keepdims=True);return v
