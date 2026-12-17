from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError
import json
import os
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmwrite
from scipy.optimize import nnls
from scipy.spatial import cKDTree
import torch

BASE=Path(__file__).resolve().parent
R=Path('./isofuse_data/pdac_benchmark_20261123_v1')
F=BASE/'frozen/composition'
TOOLS=BASE/'native_code'
NATIVE=BASE/'native'
RS='./isofuse_env/envs/cci-spacci/bin/Rscript'
CO=str(R/'envs/commot_py38_v1/bin/python')
ST=str(R/'envs/stlearn_pilot_v1/bin/python')
METHODS=['TypeExpert','HVGStable','AdRoit','MuSiC']

def call(args, logfile, env=None):
    with logfile.open('w') as log:
        subprocess.run([str(p) for p in args],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,check=True,timeout=2200)

def prepare_common(c):
    bars=pd.read_csv(c/'barcodes.tsv',header=None)[0].tolist()
    xy=pd.read_csv(c/'coordinates.tsv',sep='\t',index_col=0).loc[bars]
    d,_=cKDTree(xy).query(xy,k=16)
    radius=float(np.median(d[:,15]))
    (c/'PROTOCOL.json').write_text(json.dumps({'radius_pixels':radius,'neighbors':15,'scope':'held-out donor simulation'}))
    mmwrite(c/'expression_CP10000.mtx',sparse.coo_matrix(np.load(c/'native_CP10000.npy').T))
    xy.columns=['imagecol','imagerow']
    xy['Spot_ID']=bars
    xy.to_csv(c/'spacci_coordinates.tsv',sep='\t')
    return bars

def link(dst,src):
    if not dst.exists():
        dst.symlink_to(src)

def composition(c,bars):
    m=np.load(F/'reference_model.npz')
    names=['ADROIT','MUSIC']
    deadline=time.monotonic()+1450
    while not all((c/f'{name}_COMPLETE.txt').exists() for name in names):
        if time.monotonic()>deadline:
            raise TimeoutError(c)
        time.sleep(5)
    types=m['types'].astype(str).tolist()
    genes=pd.read_csv(c/'genes.tsv',header=None)[0]
    hvg=(F/'HVG.txt').read_text().splitlines()
    i=pd.Index(m['genes']).get_indexer(hvg)
    j=pd.Index(genes).get_indexer(hvg)
    assert min(i)>=0 and min(j)>=0
    # Row-wise CPM scale cancels when the NNLS coefficients are normalized.
    y=np.load(c/'native_CP10000.npy')[:,j]
    weight=np.sqrt(m['stable_weights'][i])
    ref=m['signature'][i]*weight[:,None]
    hvg_p=np.vstack([nnls(ref,row*weight,maxiter=20000)[0] for row in y])
    native=[pd.read_csv(c/f'{name}_PROPORTIONS.tsv',sep='\t',index_col=0).loc[bars,types].to_numpy(float) for name in names]
    experts=np.stack([hvg_p,*native],axis=1).clip(min=0)
    experts/=experts.sum(2,keepdims=True)
    ns={'torch':torch,'nn':torch.nn}
    exec((F/'model_definition.py').read_text(),ns)
    weights=torch.load(F/'models/type_MAE_correction/state_dict.pt',map_location='cpu',weights_only=True)
    model=ns['Model']('type_MAE_correction',weights['base'],weights['support'])
    model.load_state_dict(weights)
    model.eval()
    with torch.no_grad():
        result=model(torch.tensor(experts,dtype=torch.float32))[0].numpy()
    for name,p in zip(METHODS,[result,*experts.transpose(1,0,2)]):
        target=NATIVE/name/'cases'/c.name
        view=target/'native'
        view.mkdir(parents=True,exist_ok=True)
        for fn in ['COMMON_LR.tsv','COMMON_LR.csv','coordinates.tsv','barcodes.tsv','genes.tsv','native_CP10000.npy','PROTOCOL.json']:
            link(target/fn,c/fn)
        for fn in ['expression_CP10000.mtx','spacci_coordinates.tsv']:
            link(view/fn,c/fn)
        assert p.min()>=0 and np.all(np.isfinite(p))
        p=p.astype(float)
        p/=p.sum(1,keepdims=True)
        dst=target/'native_PROPORTIONS.tsv'
        pd.DataFrame(p,index=bars,columns=types).to_csv(dst,sep='\t')
        link(view/'proportions.tsv',dst)

def run(case,name,tool):
    runroot=NATIVE/name
    case_root=runroot/'cases'/case.name
    logfile=BASE/'logs'/f'{case.name}_{name}_{tool}.log'
    env=dict(os.environ,G1_INPUT_RUN=str(runroot),PDAC_PILOT_CASE=case.name,PDAC_UPSTREAM='TypeExpert',
             ACB_SPACCI_DATABASE=str(BASE/'spacci_registry.rds'),PDAC_COMMOT_GPU='2',VALIDATION_ROOT=str(BASE))
    if tool=='spacci':
        call([RS,TOOLS/'spacci.R','native'],logfile,env)
        call([RS,TOOLS/'audit_spacci.R','native'],logfile.with_suffix('.audit.log'),env)
    if tool=='commot':
        call([CO,TOOLS/'g1_commot_worker.py',case.name,'native'],logfile,env)
    if tool=='stlearn':
        call([ST,TOOLS/'g1_stlearn_worker.py',case.name,'native'],logfile,env)
    print('NATIVE_COMPLETE',case.name,name,tool,flush=True)

def main():
    (BASE/'logs').mkdir(exist_ok=True)
    torch.set_num_threads(1)
    cases=[BASE/'cases'/name for name in sys.argv[1:]]
    with ThreadPoolExecutor(max_workers=14) as pool:
        todo=[]
        pending={}
        for case in cases:
            bars=prepare_common(case)
            transport=case/'TRANSPORT.h5ad'
            if transport.exists():
                f=pool.submit(lambda: None)
            else:
                f=pool.submit(call,[CO,TOOLS/'transport.py',case],BASE/'logs'/f'{case.name}_transport.log')
            pending[f]=(case,'transport')
            pending[pool.submit(composition,case,bars)]=(case,'composition')
        done=set()
        for f in as_completed(pending):
            c,t=pending[f]
            try:
                f.result()
            except Exception as e:
                print('PREP_FAILED',c.name,t,repr(e),flush=True)
                continue
            print('PREP_COMPLETE',c.name,t,flush=True)
            done.add((c,t))
            if t=='composition':
                for name in METHODS:
                    for tool in ['spacci','stlearn']:
                        todo.append(pool.submit(run,c,name,tool))
            if all((c,k) in done for k in ('transport','composition')):
                for name in METHODS:
                    todo.append(pool.submit(run,c,name,'commot'))
        assert all((c,k) in done for c in cases for k in ('transport','composition'))
        failures=[]
        for f in as_completed(todo):
            try:
                f.result()
            except Exception as e:
                failures.append(repr(e))
                print('NATIVE_FAILED',repr(e),flush=True)
        if failures:
            raise RuntimeError(failures)

if __name__=='__main__':
    main()

