from pathlib import Path
import hashlib
import inspect
import json
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from scipy.stats import rankdata

BASE=Path(__file__).resolve().parent
HOME=BASE.parent
FROZEN=BASE/'frozen'
sys.path[:0]=[str(FROZEN/'fusion'),str(HOME),str(HOME/'metric_completion_20261206')]
import latest_B_fair as b
import refine as rf
import dual_metric as d
import evaluate as metrics

AS=['TypeExpert','HVGStable','AdRoit','MuSiC']
SEEDS=[20261204,20261205,20261206]
KEY=['interaction_name','sender','receiver']
SCORES=BASE/'scores'

def sha(p):
    with p.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()

def setup():
    b.OUT=SCORES
    b.casepath=lambda a,c: BASE/'native'/a/'cases'/c
    code=inspect.getsource(b.predict)
    old='np.savez_compressed(dest,S0=score,m=m,lr=lr.interaction_name.to_numpy(str),types=types)'
    new='np.savez_compressed(dest,S0=score,m=m,lr=lr.interaction_name.to_numpy(str),types=types,SpaCCI=ranks[:,0].reshape(score.shape),stLearn=ranks[:,1].reshape(score.shape),COMMOT=ranks[:,2].reshape(score.shape),equal_SpaCCI_COMMOT=ranks[:,[0,2]].mean(1).reshape(score.shape))'
    assert code.count(old)==1
    exec(compile(code.replace(old,new),'locked_B_export','exec'),b.__dict__)
    c=FROZEN/'communication'
    first=c/'fusion_three/all_development_models/global_nonnegative_rank_weights'
    middle=c/'residual/all_development_models/native_strength_residual'
    last=c/'LR_shared/frozen_candidates/observed_local3'
    checkpoints=[torch.load(f/'state_dict.pt',map_location='cpu',weights_only=True) for f in (first,middle,last)]
    return checkpoints,np.load(middle/'SOURCE_CONTEXT_SCALER.npz'),np.load(last/'SOURCE_SCALER.npz')

def align(a,case):
    root=b.casepath(a,case)
    view=root/'native'
    lr=pd.read_csv(root/'COMMON_LR.tsv',sep='\t')
    types=pd.read_csv(root/'native_PROPORTIONS.tsv',sep='\t',index_col=0).columns
    grid=pd.MultiIndex.from_product([lr.interaction_name,types,types],names=KEY).to_frame(index=False)
    spa=pd.read_csv(view/'spacci/STRUCTURAL_SUPPORT_AUDIT.tsv',sep='\t')
    spa['spacci_p']=spa.PValue
    spa['spacci_score']=np.where(spa.native_model_support.astype(str).str.upper()=='TRUE',spa.native_formula_strength,0)
    co=pd.read_csv(view/'commot/NATIVE_DOMINANT_CLUSTER_SCORES.tsv',sep='\t').rename(columns={'score':'commot_dominant_score','pvalue':'commot_dominant_p'})
    st=pd.read_csv(view/'stlearn/TYPE_PAIR_SCORES.tsv',sep='\t')
    st['interaction_name']=st.lr_name.map(dict(zip(lr.ligand+'_'+lr.receptor,lr.interaction_name)))
    st=st.rename(columns={'raw_count':'stlearn_score','pvalue':'stlearn_p'})
    for tab, cols in ((spa,['spacci_p','spacci_score']),(co,['commot_dominant_score','commot_dominant_p']),(st,['stlearn_score','stlearn_p'])):
        assert not tab.duplicated(KEY).any()
        grid=grid.merge(tab[KEY+cols],on=KEY,how='left',sort=False,validate='one_to_one')
    target=root/'alignment/native_ALIGNED_OBSERVED_FEATURES.tsv.gz'
    target.parent.mkdir(exist_ok=True)
    grid.to_csv(target,sep='\t',index=False)
    src=SCORES/'stlearn'/a/'cases'/case/'native/TYPE_PAIR_SCORES.tsv'
    src.parent.mkdir(parents=True,exist_ok=True)
    if not src.exists():
        src.symlink_to(view/'stlearn/TYPE_PAIR_SCORES.tsv')

def predict(cases):
    models=setup()
    fit=json.loads((FROZEN/'fusion/FROZEN_FITS.json').read_text())
    controls=json.loads((FROZEN/'fusion/CONTROL_FITS.json').read_text())
    receipt=[]
    for case in cases:
        for a in AS:
            align(a,case)
            record=b.predict(a,case,'native',*models)
            with np.load(record['path']) as z:
                pred={'B_plain':z['S0'],'SpaCCI_plain':z['SpaCCI'],'COMMOT_plain':z['COMMOT'],'stLearn_plain':z['stLearn'],
                      'equal_plain':z['equal_SpaCCI_COMMOT'],'lr':z['lr'],'types':z['types']}
                m=np.broadcast_to(z['m'],z['S0'].shape)
                def score(key,coef):
                    x=d.standard(z[key])
                    return x+m*(coef[0]+d.gate(x)*coef[1])
                for seed in SEEDS:
                    f=fit[f'{a}__{seed}__None']
                    full=score('S0',f['full']['coefficient'])
                    simple=score('equal_SpaCCI_COMMOT',f['simple']['coefficient'])
                    spa=score('SpaCCI',controls[f'{a}__SpaCCI__{seed}']['M_gate']['coefficient'])
                    q=d.transport(full,simple).reshape(-1,225)
                    shape=rf.make_shape(q)
                    spa_standard=rf.standard(z['SpaCCI'].reshape(-1,225))
                    full_standard=rf.standard(full.reshape(-1,225))
                    signal=(full_standard+spa_standard)/2
                    post=lambda weight, v: rf.preserve_order(q+weight*rf.project(v,shape),shape).reshape(full.shape)
                    proposed=post(.12,signal)
                    assert np.array_equal(rankdata(proposed.reshape(-1,225),axis=1),rankdata(q,axis=1))
                    options={'B_gate':full,'equal_gate':simple,'SpaCCI_gate':spa,'anchor':q.reshape(full.shape),
                         'final':proposed,'quarter_spacci_projected':post(.25,spa_standard),'spacci_small':post(.12,spa_standard)}
                    pred.update({f'{label}__{seed}':value for label,value in options.items()})
            path=SCORES/case/f'{a}_locked.npz'
            path.parent.mkdir(exist_ok=True)
            np.savez_compressed(path,**pred)
            receipt.append(dict(record,final_scores=str(path),final_sha256=sha(path)))
    return receipt

def hard_evaluation(y,s,lr,types,matched):
    lr_idx,typ_idx={n:i for i,n in enumerate(lr)},{n:i for i,n in enumerate(types)}
    mask=np.zeros_like(y)
    wins=[]
    for p in matched.itertuples():
        a,b=typ_idx[p.sender],typ_idx[p.receiver]
        positive=(lr_idx[p.positive_lr],a,b)
        negative=(lr_idx[p.negative_lr],a,b)
        assert y[positive] and not y[negative]
        mask[positive]=mask[negative]=True
        wins.append(float(s[positive]>s[negative])+.5*(s[positive]==s[negative]))
    labels,values=y[mask],s[mask]
    hits=metrics.expected_top_hits(labels,values,5)
    macro=[]
    for i,j in zip(*np.where(y.any(0))):
        m=mask[:,i,j]
        yy=y[:,i,j][m]
        if 0<yy.sum()<len(yy):
            macro.append(average_precision_score(yy,s[:,i,j][m]))
    return dict(Matched_AP=average_precision_score(labels,values),Matched_Cross_LR_AP=float(np.mean(macro)),
                Matched_Precision_at_5=hits/5,Matched_Recall_at_5=hits/labels.sum(),Matched_pair_win=float(np.mean(wins)),
                Matched_random_AP=float(labels.mean()),Matched_unique_neg=int((~labels).sum()))

def evaluate(receipt):
    rows=[]
    upstream=[]
    for record in receipt:
        a,case=record['A'],record['case']
        path=Path(record['final_scores'])
        assert record['final_sha256']==sha(path)
        ref=BASE/'truth'/case
        truth=np.load(ref/'truth.npz',allow_pickle=False)
        y=truth['labels']
        matched=pd.read_csv(ref/'matched_pairs.tsv',sep='\t')
        donor=case.rsplit('_',1)[0].removeprefix('heldout_')
        p=pd.read_csv(b.casepath(a,case)/'native_PROPORTIONS.tsv',sep='\t',index_col=0)
        p_true=pd.read_csv(ref/'composition.tsv',sep='\t',index_col=0).loc[p.index,p.columns]
        diff=p.to_numpy()-p_true.to_numpy()
        from scipy.spatial.distance import jensenshannon
        pearson=[np.corrcoef(h,i)[0,1] for h,i in zip(p.to_numpy().T,p_true.to_numpy().T) if h.std()>0 and i.std()>0]
        upstream.append(dict(donor=donor,case=case,A=a,MAE=np.abs(diff).mean(),RMSE=np.sqrt(np.square(diff).mean()),
                             JSD=np.square(jensenshannon(p.to_numpy(),p_true.to_numpy(),base=2,axis=1)).mean(),
                             Macro_Pearson=np.mean(pearson),Pearson_types=len(pearson)))
        with np.load(path,allow_pickle=False) as z:
            lr,t=z['lr'],z['types']
            assert np.array_equal(lr,truth['lr']) and np.array_equal(t,truth['types'])
            for method in (k for k in z.files if k not in ('lr','types')):
                score=z[method]
                assert score.shape==y.shape and np.isfinite(score).all()
                model=method.split('__')
                stats=metrics.score_metrics(y,score)
                stats.update(hard_evaluation(y,score,lr,t,matched))
                rows.append(dict(donor=donor,case=case,A=a,method=model[0],
                                 seed=model[1] if len(model)>1 else 'unfitted',**stats))
    df=pd.DataFrame(rows)
    suffix='external' if all(r['donor']!='wu07' for r in rows) else 'wu07'
    result=BASE/'results'
    result.mkdir(exist_ok=True)
    df.to_csv(result/f'{suffix}_per_case_metrics.csv',index=False)
    summary=df.groupby(['donor','A','method'])[list(rows[0])[5:]].mean().reset_index()
    summary.to_csv(result/f'{suffix}_donor_summary.csv',index=False)
    pd.DataFrame(upstream).to_csv(result/f'{suffix}_upstream.csv',index=False)
    chosen=summary[(summary.method=='final') | (summary.A.isin(['TypeExpert','HVGStable']) & summary.method.isin(['B_plain','SpaCCI_gate','equal_gate','anchor','quarter_spacci_projected','spacci_small']))]
    cols=['donor','A','method','Overall_AP','Within_LR_AP','Cross_LR_AP','Precision_at_5','Recall_top_5pct','Matched_AP','Matched_Cross_LR_AP','Matched_pair_win']
    print(chosen[cols].round(5).to_string(index=False),flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    cases=sys.argv[1:]
    assert cases and all(c.startswith('heldout_') for c in cases)
    manifest=SCORES/('external_LOCK.json' if all('wu07' not in c for c in cases) else 'wu07_LOCK.json')
    if manifest.exists():
        receipt=json.loads(manifest.read_text())
        assert set(cases)=={r['case'] for r in receipt}
    else:
        receipt=predict(cases)
        manifest.write_text(json.dumps(receipt,indent=2)+'\n')
    evaluate(receipt)
