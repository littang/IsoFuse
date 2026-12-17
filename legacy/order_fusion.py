from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import numpy as np
import pandas as pd
import develop as d
from fusion_pilot import pair_rows

ROOT=Path(__file__).resolve().parent
W=ROOT.parent
PREV=W/'equal_gate_validation_20261206'
METRICS=['Overall_AP','Within_LR_AP','Recall_top_5pct','HardWin']
SPECS={f'{kind}_{mix:.2f}_{lam:.2f}':(kind,mix,lam)
       for kind in ('projection','head','pair') for mix in (.0,.50,.75,1.)
       for lam in (.20,.55)}
PRIMARY=[k for k,v in SPECS.items() if 0<v[1]<1]
GROUPS=d.GROUPS
def hash_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,obj):
    (ROOT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def design(z):
    full=d.dm.standard(np.asarray(z['SpaCCI'],float))
    m=np.broadcast_to(z['m'],full.shape)
    x=np.stack([m,m*d.dm.gate(full)],axis=-1)
    return full,x
def old_scores(z,fit,variant):
    ref=d.references(z,fit)
    r=d.scores(ref,options=[variant])[variant]
    return ref,r
def features(a,case,z,seed,group,fits,spa_coef,old):
    k=f'{a}__{seed}__{group}'
    r,base=old_scores(z,fits[k],old)
    s,x=design(z)
    spa=s+x@np.array(spa_coef[k])
    return dict(base=base,old=r['frozen'],raw=r['raw'],equal=r['equal_gate'],spa=spa)
def projected_batch(f):
    anchor=f['base']; q=anchor.reshape(-1,225)
    shape=d.rf.make_shape(q)
    sp=d.rf.standard(f['spa'].reshape(-1,225)); eq=d.rf.standard(f['equal'].reshape(-1,225))
    out=dict(prior=anchor,old=f['old'],B=f['raw'],SpaCCI=f['spa'],equal=f['equal'])
    for mix in (.0,.50,.75,1.):
        aux=mix*sp+(1-mix)*eq
        # Express average evidence for one cell-type pair relative to its other LR candidates.
        residual=aux-aux.mean(0,keepdims=True)
        pr=d.rf.project(aux,shape)
        # The row constant borrows top-tail evidence for this LR and can change the global head.
        lift=d.rf.standard(np.quantile(aux,.90,axis=1))[:,None]
        parts={'projection':pr,'head':.55*pr+.45*lift,'pair':d.rf.project(residual,shape)}
        for kind,change in parts.items():
            for strength in (.20,.55):
                label=f'{kind}_{mix:.2f}_{strength:.2f}'
                out[label]=d.rf.preserve_order(q+strength*change,shape).reshape(anchor.shape)
    return out
def group(case):
    return next(g for g in GROUPS if f'_{g}_' in case)
def fit_models(cache,a):
    coeff={}
    for seed in d.SEEDS:
        for fold in (*GROUPS,'None'):
            data=[v[:3] for v in cache[seed] if fold!=v[3]]
            xi,offset,w=[np.concatenate([z[i] for z in data]) for i in range(3)]
            x=d.dm.optimize(xi,offset,w/len(data),[(-2,2)]*2)
            coeff[f'{a}__{seed}__{fold}']=x['coefficient']
    return coeff
def work(a):
    lock=json.loads((W/'independent_fusion/SCORE_LOCK.json').read_text())
    fits=json.loads(d.FOLD_FITS.read_text())
    prior=json.loads((PREV/'CANDIDATE_LOCK.json').read_text())['recipe'][a]['protect']['method']
    records=[r for r in lock if r['A']==a and r['case'].startswith('development_G1_')]
    assert len(records)==60
    cache={s:[] for s in d.SEEDS}
    panels=[]
    for r in records:
        case,view=r['case'],r['view']; g=group(case)
        assert hash_file(r['path'])==r['sha256']
        with np.load(r['path'],allow_pickle=False) as f:
            z=dict(f)
        y=d.labels_for(case,'G1',z['lr'],z['types']).astype(bool)
        hard=d.matching(y,d.profile(case,view))
        panels.append((case,view,g,z,y,hard))
        v,x=design(z)
        for seed in d.SEEDS:
            xi,off,w=pair_rows(case+'|'+str(seed),view,v,x,y)
            cache[seed].append((xi,off,w,g))
    spa=fit_models(cache,a)
    rows=[]
    for case,view,g,z,y,hard in panels:
        for seed in d.SEEDS:
            f=features(a,case,z,seed,g,fits,spa,prior)
            for method,pred in projected_batch(f).items():
                s=d.values(y,pred,hard)
                rows.append(dict(A=a,case=case,view=view,geometry=g,seed=seed,method=method,
                                 **{k:s[k] for k in METRICS+['Cross_LR_AP']}))
    print('G1_DONE',a,len(rows),flush=True)
    return spa,rows
def choose(df):
    choices={}
    details=[]
    for a in d.AS:
        g=df[df.A==a].groupby(['method','geometry','view'])[METRICS].mean()
        base=g.loc['prior']
        rows=[]
        for k in SPECS:
            delta=g.loc[k]-base
            assert np.max(np.abs(delta.Within_LR_AP))<1e-12
            row=dict(A=a,method=k,joint=k in PRIMARY,overall_min=float(delta.Overall_AP.min()),
                     overall_avg=float(delta.Overall_AP.mean()),head_min=float(delta.Recall_top_5pct.min()),
                     head_avg=float(delta.Recall_top_5pct.mean()),hard_min=float(delta.HardWin.min()),hard_avg=float(delta.HardWin.mean()))
            row['strict']=bool(row['overall_min']>=0 and row['head_min']>=0 and row['hard_min']>=0 and row['head_avg']>0 and row['hard_avg']>0)
            row['mean_gate']=bool(row['overall_min']>=-.002 and row['overall_avg']>=0 and row['head_avg']>0 and row['hard_avg']>0)
            rows.append(row)
        details+=rows
        joint=[x for x in rows if x['joint']]
        key=lambda r:(r['strict'],r['mean_gate'],min(r['head_avg'],2*r['hard_avg']),
                                    r['overall_min'],r['overall_avg'])
        choices[a]=dict(primary=max(joint,key=key),
                        spacci_only=max([x for x in rows if SPECS[x['method']][1]==1],key=key),
                        equal_only=max([x for x in rows if SPECS[x['method']][1]==0],key=key))
    return choices,details
def main():
    with ProcessPoolExecutor(4) as jobs:
        results=list(jobs.map(work,d.AS))
    coeff={k:v for r,_ in results for k,v in r.items()}
    table=pd.DataFrame([row for _,rows in results for row in rows])
    table.to_csv(ROOT/'G1_CASE_METRICS.csv',index=False)
    table.groupby(['A','method','geometry','view'])[METRICS+['Cross_LR_AP']].mean().to_csv(ROOT/'G1_GROUP_METRICS.csv')
    choice,detail=choose(table)
    pd.DataFrame(detail).to_csv(ROOT/'G1_SELECTION_TABLE.csv',index=False)
    save('SPA_GATE_COEFFICIENTS.json',coeff)
    save('MODEL_LOCK.json',dict(G1_only=True,choices=choice,
        previous_lock_sha256=hash_file(PREV/'CANDIDATE_LOCK.json'),
        base_fit_sha256=hash_file(d.FOLD_FITS),coefficients_sha256=hash_file(ROOT/'SPA_GATE_COEFFICIENTS.json'),
        code_sha256={k:hash_file(ROOT/k) for k in ('order_fusion.py','develop.py')},
        head_membership_can_change=True,within_LR_order='preserved exactly',
        selection='strict per geometry-depth mean first, then Overall noninferiority 0.002 and mean head/hard improvement, then maximin mean head/hard'))
    print(json.dumps({a:v['primary'] for a,v in choice.items()},indent=2),flush=True)
if __name__=='__main__':
    main()

