from pathlib import Path
import json
import subprocess
import sys
import numpy as np
import pandas as pd
import order_fusion as o
import locked_replay as replay

ROOT=o.ROOT
def checked():
    p=ROOT/'MODEL_LOCK.json'
    lock=json.loads(p.read_text())
    assert lock['G1_only']
    assert lock['coefficients_sha256']==o.hash_file(ROOT/'SPA_GATE_COEFFICIENTS.json')
    assert lock['previous_lock_sha256']==o.hash_file(o.PREV/'CANDIDATE_LOCK.json')
    assert lock['base_fit_sha256']==o.hash_file(o.d.FOLD_FITS)
    assert all(o.hash_file(ROOT/f)==h for f,h in lock['code_sha256'].items())
    return lock
def predict(records,lock):
    coefs=json.loads((ROOT/'SPA_GATE_COEFFICIENTS.json').read_text())
    fits=json.loads(o.d.FOLD_FITS.read_text())
    prior=json.loads((o.PREV/'CANDIDATE_LOCK.json').read_text())['recipe']
    receipts=[]
    for rec in records:
        a,c=rec['A'],rec['case']
        pick=lock['choices'][a]
        assert o.hash_file(rec['path'])==rec['sha256']
        assert o.hash_file(rec['final_scores'])==rec['final_sha256']
        with np.load(rec['path'],allow_pickle=False) as z, np.load(rec['final_scores'],allow_pickle=False) as old:
            out={'lr':z['lr'],'types':z['types']}
            for seed in o.d.SEEDS:
                f=o.features(a,c,z,seed,'None',fits,coefs,prior[a]['protect']['method'])
                assert np.allclose(f['old'],old[f'final__{seed}'],atol=2e-12,rtol=0)
                models=o.projected_batch(f)
                out.update({f'PriorProtected__{seed}':f['base'],f'SpaCCIFoldFit__{seed}':f['spa']})
                for k,v in [('Joint','primary'),('SpaOnly','spacci_only'),('EqualOnly','equal_only')]:
                    out[f'{k}__{seed}']=models[pick[v]['method']]
        dest=ROOT/'scores'/c/f'{a}_spacci_order.npz'
        np.savez_compressed(dest,**out)
        receipts.append(dict(rec,new_path=str(dest),new_sha256=o.hash_file(dest)))
    return receipts
def score(receipts):
    rows=[]
    for r in receipts:
        a,case=r['A'],r['case']
        donor=case.split('_')[1]
        assert o.hash_file(r['final_scores'])==r['final_sha256']
        assert o.hash_file(r['new_path'])==r['new_sha256']
        loc=ROOT/'truth'/case
        h=pd.read_csv(loc/'matched_pairs.tsv',sep='\t')
        with np.load(loc/'truth.npz',allow_pickle=False) as d,np.load(r['final_scores'],allow_pickle=False) as old,np.load(r['new_path'],allow_pickle=False) as new:
            y,lr,t=d['labels'],d['lr'],d['types']
            for panel in (old,new):
                assert np.array_equal(lr,panel['lr']) and np.array_equal(t,panel['types'])
                for key in panel.files:
                    if key in ('lr','types'):
                        continue
                    name,seed=key.split('__') if '__' in key else (key,'fixed')
                    pred=panel[key]
                    assert pred.shape==y.shape and np.isfinite(pred).all()
                    m=o.d.met.score_metrics(y,pred)
                    m.update(replay.hard_evaluation(y,pred,lr,t,h))
                    rows.append(dict(A=a,case=case,donor=donor,method=name,seed=seed,**m))
            for seed in o.d.SEEDS:
                base=o.d.met.score_metrics(y,new[f'PriorProtected__{seed}'])['Within_LR_AP']
                for key in ['Joint','SpaOnly','EqualOnly']:
                    v=o.d.met.score_metrics(y,new[f'{key}__{seed}'])['Within_LR_AP']
                    assert abs(v-base)<1e-12
    d=pd.DataFrame(rows)
    cols=d.columns[5:].tolist()
    donor=d.groupby(['A','donor','method'])[cols].mean().reset_index()
    summary=donor.groupby(['A','method'])[cols].mean().reset_index()
    result=ROOT/'results'
    result.mkdir(exist_ok=True)
    d.to_csv(result/'EXTERNAL_CASE_METRICS.csv',index=False)
    donor.to_csv(result/'EXTERNAL_DONOR_METRICS.csv',index=False)
    summary.to_csv(result/'EXTERNAL_SUMMARY.csv',index=False)
    comparisons=[]
    for a,g in donor.groupby('A'):
        values=g.set_index(['donor','method'])
        for v in ['Joint','SpaOnly','EqualOnly']:
            for b in ['PriorProtected','final','B_plain','equal_gate','SpaCCI_gate','SpaCCIFoldFit']:
                delta=values.xs(v,level='method')[cols]-values.xs(b,level='method')[cols]
                for n,row in delta.iterrows():
                    comparisons.append(dict(A=a,donor=n,variant=v,control=b,**row.to_dict()))
    pd.DataFrame(comparisons).to_csv(result/'EXTERNAL_PAIRED_DELTAS.csv',index=False)
    view=summary[summary.A.eq('TypeExpert')&summary.method.isin(['Joint','PriorProtected','SpaOnly','EqualOnly','final','SpaCCI_gate','SpaCCIFoldFit','equal_gate','B_plain'])]
    print(view[['A','method','Overall_AP','Within_LR_AP','Cross_LR_AP','Recall_top_5pct','Matched_AP','Matched_pair_win']].round(6).to_string(index=False),flush=True)
def main():
    replay.torch.set_num_threads(1)
    lock=checked()
    cases=sys.argv[1:]
    source=json.loads((ROOT/'external_sources/GSE202051_source.json').read_text())
    assert len(cases)==3 and [c.split('_')[1] for c in cases]==[r['donor'] for r in source['selected']]
    for c in cases:
        subprocess.run(['sha256sum','-c','--quiet',c.split('_')[1]+'_DESIGN.sha256'],check=True,cwd=ROOT)
    subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],check=True,cwd=ROOT/'frozen')
    p=ROOT/'scores/PREDICTION_LOCK.json'
    if p.exists():
        receipt=json.loads(p.read_text())
        assert len(receipt)==12 and {x['case'] for x in receipt}==set(cases)
    else:
        receipt=predict(replay.predict(cases),lock)
        p.write_text(json.dumps(receipt,indent=2)+'\n')
    score(receipt)
if __name__=='__main__':
    main()

