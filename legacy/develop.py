from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

ROOT=Path(__file__).resolve().parent
W=ROOT.parent
OLD=W/'independent_validation_20261206'
sys.path[:0]=[str(OLD/'frozen/fusion'),str(W),str(W/'metric_completion_20261206')]
import refine as rf
import dual_metric as dm
import evaluate as met
from independent_compare import fast_metrics
from fusion_pilot import labels_for

AS=('TypeExpert','HVGStable','AdRoit','MuSiC')
SEEDS=(20261204,20261205,20261206)
GROUPS=('PDAC1','PDAC2','PDAC3')
FOLD_FITS=OLD/'frozen/fusion/FROZEN_FITS.json'
OPTION={f'{signal}_{strength:.2f}':(signal,strength) for signal in ('equal','raw','pair_equal','raw_equal') for strength in (.12,.30,.60)}
AP_METRICS=('Overall_AP','Within_LR_AP','Recall_top_5pct')
TOL=0.002
DEVELOPMENT_MASK='G1'
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def gated(z,key,f):
    x=dm.standard(z[key]); m=np.broadcast_to(z['m'],x.shape)
    return x+np.stack([m,m*dm.gate(x)],axis=-1)@np.array(f)
def references(z,fit):
    raw=z['S0'].astype(float)
    full=gated(z,'S0',fit['full']['coefficient'])
    equal=gated(z,'equal_SpaCCI_COMMOT',fit['simple']['coefficient'])
    q=dm.transport(full,equal).reshape(-1,225)
    shape=rf.make_shape(q)
    aux=.5*(rf.standard(full.reshape(-1,225))+rf.standard(z['SpaCCI'].reshape(-1,225)))
    frozen=rf.preserve_order(q+.12*rf.project(aux,shape),shape).reshape(raw.shape)
    return dict(raw=raw,full_gate=full,equal_gate=equal,transport=q.reshape(raw.shape),frozen=frozen,raw_equal=dm.standard(z['equal_SpaCCI_COMMOT'].astype(float)))
def safe_residual(anchor,teacher):
    q=anchor.reshape(-1,225)
    shape=rf.make_shape(q)
    view=rf.project(rf.standard(teacher.reshape(-1,225)),shape)
    flatten=q.ravel()
    k=math.ceil(.05*len(flatten))
    threshold=np.partition(flatten,len(flatten)-k)[len(flatten)-k]
    order,starts=shape
    for i,idx in enumerate(order):
        boundaries=starts[i]
        piv=np.interp(threshold,q[i,idx[boundaries]],view[i,idx[boundaries]])
        view[i]-=piv
    return view.reshape(anchor.shape),shape,threshold
def protected(anchor,teacher,values):
    delta,shape,limit=safe_residual(anchor,teacher)
    result={}
    for strength in values:
        score=rf.preserve_order((anchor+strength*delta).reshape(-1,225),shape).reshape(anchor.shape)
        for op in (np.greater,np.equal):
            assert np.array_equal(op(score,limit),op(anchor,limit))
        result[strength]=score
    return result
def scores(data,options=None):
    base=data['frozen']
    t=data['equal_gate']
    teacher=dict(equal=t,raw=data['raw'],pair_equal=t-t.mean(axis=0,keepdims=True),
                 raw_equal=(rf.standard(t)+rf.standard(data['raw']))/2)
    out={**data,'unprotected_equal':.5*(rf.standard(base)+rf.standard(t))}
    for name in teacher:
        strengths=[k for signal,k in OPTION.values() if signal==name]
        for k,score in protected(base,teacher[name],strengths).items():
            out[f'{name}_{k:.2f}']=score
    return out if options is None else {k:out[k] for k in options}
def matching(y,dist):
    pairs=[]
    for i,j in zip(*np.where(y.any(0))):
        pos=np.flatnonzero(y[:,i,j])
        neg=np.flatnonzero(~y[:,i,j])
        if len(neg)==0:
            continue
        for k in pos:
            d=np.linalg.norm(dist[neg]-dist[k],axis=1)
            for n in neg[np.argsort(d,kind='stable')[:3]]:
                pairs.append((k,n,i,j))
    return tuple(np.array(pairs,dtype=int).T)
def profile(case,view):
    folder=W/'independent_fusion/fixtures/TypeExpert'/case
    lr=pd.read_csv(folder/'COMMON_LR.tsv',sep='\t')
    g=pd.Index(pd.read_csv(folder/'genes.tsv',header=None)[0])
    cp=np.load(folder/f'{view}_CP10000.npy',mmap_mode='r')
    idx=g.get_indexer(lr[['ligand','receptor']].to_numpy().ravel())
    assert min(idx)>=0
    rates=np.log1p(cp[:,idx]).mean(axis=0).reshape(-1,2)
    return rates
def values(y,s,pairs):
    p,n,i,j=pairs; a=s[p,i,j]; b=s[n,i,j]
    m=met.score_metrics(y,s)
    m['HardWin']=np.mean((a>b)+.5*(a==b))
    return m
def run(a):
    fits=json.loads(FOLD_FITS.read_text())
    manifest=json.loads((W/'independent_fusion/SCORE_LOCK.json').read_text())
    records=[v for v in manifest if v['A']==a and v['case'].startswith('development_G1_')]
    assert len(records)==60
    rows=[]
    for v in records:
        case,view=v['case'],v['view']
        fold=next(h for h in GROUPS if f'_{h}_' in case)
        assert sha(v['path'])==v['sha256']
        with np.load(v['path'],allow_pickle=False) as z:
            y=labels_for(case,DEVELOPMENT_MASK,z['lr'],z['types']).astype(bool)
            pairs=matching(y,profile(case,view))
            for seed in SEEDS:
                fit=fits[f'{a}__{seed}__{fold}']
                assert fold not in fit['training_groups']
                ref=references(z,fit)
                for method,cur in scores(ref).items():
                    rows.append(dict(A=a,case=case,geometry=fold,view=view,seed=seed,method=method,**values(y,cur,pairs)))
    print('DONE',a,len(rows),flush=True)
    return rows
def choose(table):
    choices={}
    for a in AS:
        g=table[table.A==a].groupby(['view','geometry','method']).mean(numeric_only=True)
        base=g.xs('frozen',level='method')
        raw=g.xs('raw',level='method')
        # Guard both APs relative to their stronger reference within each geometry/view.
        baseline=np.maximum(base[list(AP_METRICS[:2])],raw[list(AP_METRICS[:2])])
        score=[]
        for option in OPTION:
            now=g.xs(option,level='method')
            diff=now[list(AP_METRICS[:2])]-baseline
            delta_head=now.Recall_top_5pct-base.Recall_top_5pct
            hard=now.HardWin-base.HardWin
            eligible=bool((diff>=-TOL).to_numpy().all() and (abs(delta_head)<1e-12).all() and min(hard)>0)
            score.append(dict(method=option,eligible=eligible,min_overall=float(diff.Overall_AP.min()),
                min_within=float(diff.Within_LR_AP.min()),min_head=float(delta_head.min()),min_hard=float(hard.min()),mean_hard=float(hard.mean())))
        admissible=[row for row in score if row['eligible']]
        # Retain a best development candidate for falsification if the strict guard admits none.
        chosen=max(admissible,key=lambda r:(r['min_hard'],r['mean_hard'])) if admissible else max(score,key=lambda r:(r['min_overall'],r['mean_hard']))
        choices[a]=dict(selected=chosen,strict_guard_pass=bool(admissible),candidates=score)
    return choices
def main():
    with ProcessPoolExecutor(4) as jobs:
        rows=[item for result in jobs.map(run,AS) for item in result]
    table=pd.DataFrame(rows)
    table.to_csv(ROOT/'G1_CASE_METRICS.csv',index=False)
    summary=table.groupby(['A','method','view','geometry']).mean(numeric_only=True).reset_index()
    summary.to_csv(ROOT/'G1_GROUP_SUMMARY.csv',index=False)
    choice=choose(table)
    (ROOT/'G1_SELECTION_LOCK.json').write_text(json.dumps(choice,indent=2)+'\n')
    print(json.dumps({a:z['selected'] for a,z in choice.items()},indent=2),flush=True)
if __name__=='__main__':
    main()

