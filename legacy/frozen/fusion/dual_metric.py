"""Exploratory hierarchical ranking. Writes only inside the authorized workspace."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
from pathlib import Path
import csv, hashlib, json, sys, time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

ROOT = Path('./isofuse_data/ab_fusion_exploration_20261204')
sys.path.insert(0, str(ROOT))
from fusion_pilot import labels_for, pair_rows
from independent_compare import fast_metrics
OUT = ROOT / 'dual_metric'
SOURCE = ROOT / 'independent_fusion'
AS = ['AdRoit', 'HVGStable', 'MuSiC', 'TypeExpert']
SEEDS = [20261204, 20261205, 20261206]
GROUPS = ['PDAC1', 'PDAC2', 'PDAC3']
MIXES = [0.0, 0.5, 1.0]
VARIANTS = ['full', 'simple', 'Q_simple', 'LS_simple',
            'joint_0.0', 'Q_joint_0.0', 'joint_0.5', 'Q_joint_0.5',
            'joint_1.0', 'Q_joint_1.0', 'Q_shuffle']

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p, z):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(z, indent=2, allow_nan=False)+'\n')
def csvwrite(p, rows):
    with Path(p).open('w', newline='') as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def group(c): return next(g for g in GROUPS if '_'+g+'_' in c)
def standard(s): return (s-s.mean())/max(float(s.std()), 1e-8)
def gate(s):
    r = rankdata(s.reshape(-1, 225), axis=1).reshape(s.shape)
    return 1-abs(2*(r-.5)/225-1)

def transport(reference, order_score):
    """Reassign each LR's sorted reference scores; pool ties without breaking them."""
    ref = reference.reshape(-1, 225); w = order_score.reshape(-1, 225)
    indices = np.argsort(w, axis=1, kind='stable')
    sw = np.take_along_axis(w, indices, axis=1)
    values = np.sort(ref, axis=1).astype(np.float64)
    # Label-free ULP refinement avoids reference-score ties collapsing distinct W ranks.
    # True ties in W are pooled below; original reference score gaps remain untouched.
    for j in range(1, 225):
        values[:, j] = np.maximum(values[:, j], np.nextafter(values[:, j-1], np.inf))
    for i in range(len(w)):
        boundaries = np.r_[0, np.flatnonzero(sw[i, 1:] != sw[i, :-1])+1, 225]
        for a, b in zip(boundaries[:-1], boundaries[1:]):
            if b-a > 1: values[i, a:b] = values[i, a:b].mean()
    result = np.empty_like(values)
    np.put_along_axis(result, indices, values, axis=1)
    return result.reshape(reference.shape)

def load(a, split):
    paths = sorted((SOURCE/'scores/B_predictions'/a).glob(('development_G1_' if split=='G1' else 'validation_G2_')+'*/*.npz'))
    assert len(paths) == 60
    data = []
    for p in paths:
        receipt = json.loads(p.with_suffix('.json').read_text())
        assert sha(p) == receipt['sha256']
        with np.load(p) as z:
            full = standard(z['S0']); simple = standard(z['equal_SpaCCI_COMMOT'])
            m = np.broadcast_to(z['m'], full.shape)
            hf = np.stack([m, m*gate(full)], -1)
            hs = np.stack([m, m*gate(simple)], -1)
            x = np.stack([simple-full, standard(z['SpaCCI'])-full,
                          standard(z['COMMOT'])-full, standard(z['stLearn'])-full,
                          m, hf[..., 1], hs[..., 1]], -1)
            c = p.parent.name; v = p.stem
            y = labels_for(c, split, z['lr'], z['types'])
            data.append(dict(case=c, view=v, group=group(c), full=full, simple=simple,
                             hf=hf, hs=hs, x=x, y=y, path=str(p), sha256=receipt['sha256']))
    return data

def pair_cache(data, seed):
    cache = []
    for d in data:
        # Same pairs for every A and every model; initial 256 rows are global pairs.
        x = np.concatenate([d['hf'], d['hs'], d['x']], -1)
        xx, offset, w = pair_rows(d['case']+'|'+str(seed), d['view'], d['full'], x, d['y'])
        rngkey = hashlib.sha256(('20261204:'+d['case']+'|'+str(seed)+':'+d['view']).encode()).digest()
        rng = np.random.default_rng(int.from_bytes(rngkey[:8], 'little'))
        yy = d['y'].ravel(); pos = rng.choice(np.flatnonzero(yy), 256); neg = rng.choice(np.flatnonzero(~yy), 256)
        localp=[]; localn=[]
        for k, row in enumerate(d['y'].reshape(-1, 225)):
            pp=np.flatnonzero(row); nn=np.flatnonzero(~row)
            if len(pp) and len(nn):
                localp.extend(rng.choice(pp,16)+k*225); localn.extend(rng.choice(nn,16)+k*225)
        pos=np.r_[pos,localp]; neg=np.r_[neg,localn]
        so=d['simple'].ravel()[pos]-d['simple'].ravel()[neg]
        assert np.allclose(offset,d['full'].ravel()[pos]-d['full'].ravel()[neg])
        cache.append((d['group'], xx, offset, so, w))
    return cache

def optimize(x, offset, weight, bounds):
    def loss(beta):
        margin=offset+x@beta
        return weight@np.logaddexp(0,-margin)+.02*(beta@beta), x.T@(-weight*expit(-margin))+.04*beta
    r=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',bounds=bounds,
               options=dict(maxiter=200,ftol=1e-10,gtol=1e-7))
    assert r.success, r.message
    return dict(coefficient=r.x.tolist(),nfev=int(r.nfev),nit=int(r.nit),objective=float(r.fun))

def train(cache, held):
    rr=[r for r in cache if r[0]!=held]
    xx, off, so, weight=[np.concatenate([q[i] for q in rr]) for i in range(1,5)]
    weight/=len(rr)
    result={'full':optimize(xx[:,:2],off,weight,[(-2,2)]*2),
            'simple':optimize(xx[:,2:4],so,weight,[(-2,2)]*2)}
    for mix in MIXES:
        w=[]
        for r in rr:
            n=len(r[4]);w.append(np.r_[np.full(256,mix/256),np.full(n-256,(1-mix)/(n-256))]/len(rr))
        result['joint_'+str(mix)]=optimize(xx[:,4:],off,np.concatenate(w),[(0,1)]*4+[(-2,2)]*3)
    result['held']=held; result['training_groups']=sorted({r[0] for r in rr})
    return result

def predict(d, fit, seed):
    full=d['full']+d['hf']@np.asarray(fit['full']['coefficient'])
    simple=d['simple']+d['hs']@np.asarray(fit['simple']['coefficient'])
    result={'full':full,'simple':simple,'Q_simple':transport(full,simple)}
    fr=full.reshape(-1,225);sr=simple.reshape(-1,225)
    normalized=(sr-sr.mean(1,keepdims=True))/np.maximum(sr.std(1,keepdims=True),1e-8)
    result['LS_simple']=(fr.mean(1,keepdims=True)+fr.std(1,keepdims=True)*normalized).reshape(full.shape)
    for mix in MIXES:
        name='joint_'+str(mix)
        within=d['full']+d['x']@np.asarray(fit[name]['coefficient'])
        result[name]=within;result['Q_'+name]=transport(full,within)
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256((d['case']+'|'+d['view']+'|'+str(seed)).encode()).digest()[:8],'little'))
    result['Q_shuffle']=transport(full,rng.random(full.shape))
    return result

def measure(a,d,seed,predictions):
    rows=[]
    for variant,s in predictions.items():
        overall,within=fast_metrics(d['y'],s)
        rows.append(dict(A=a,variant=variant,seed=seed,case=d['case'],view=d['view'],group=d['group'],Overall_AP=overall,Within_LR_AP=within))
    return rows

def select(cv):
    answer={}
    for a in AS:
        rr=[r for r in cv if r['A']==a];scores={}
        for name in VARIANTS:
            if name=='Q_shuffle':continue
            ratios=[]
            for g in GROUPS:
                for metric in ['Overall_AP','Within_LR_AP']:
                    base=max(np.mean([r[metric] for r in rr if r['group']==g and r['variant']==b]) for b in ['full','simple'])
                    val=np.mean([r[metric] for r in rr if r['group']==g and r['variant']==name])
                    ratios.append(float(val/base))
            scores[name]=min(ratios)
        name=max(scores,key=scores.get)
        answer[a]=dict(variant=name,worst_group_metric_ratio=scores[name],all_scores=scores)
    return answer

def smoke():
    rng=np.random.default_rng(123);ref=rng.normal(size=(7,15,15));w=rng.normal(size=ref.shape);w[0]=0
    q=transport(ref,w)
    assert np.array_equal(rankdata(q.reshape(-1,225),axis=1),rankdata(w.reshape(-1,225),axis=1))
    assert np.allclose(q.reshape(-1,225).mean(1),ref.reshape(-1,225).mean(1))
    assert np.allclose(transport(ref,ref),ref)
    assert np.allclose(np.sort(q.reshape(-1,225)[1:],axis=1),np.sort(ref.reshape(-1,225)[1:],axis=1))
    save(OUT/'TRANSPORT_CHECK.json',dict(status='PASS',identity=True,ties_preserved=True,LR_means_preserved=True))

def main():
    OUT.mkdir(exist_ok=True);smoke()
    assert not (OUT/'COMPLETE.json').exists()
    save(OUT/'PROTOCOL.json',dict(A=AS,seeds=SEEDS,global_pair_weights=MIXES,variants=VARIANTS,
        G1='30 parents x2 depths; leave one PDAC geometry out for fusion CV; frozen B inputs already cross-fitted',
        G2='historically inspected exploratory replication, no parameter selection',G3_access=False,
        selection='Per A, maximize minimum ratio vs best of full/simple across both metrics and all three G1 held geometry groups; identical candidate/optimizer budgets',
        budget=dict(global_pairs=256,within_pairs_per_LR=16,lambda_l2=.02,maxiter=200,ftol=1e-10,gtol=1e-7),
        caveat='B checkpoint construction is not nested within fusion CV; geometry groups are not independent patients'))
    cv=[];fits={};locks=[]
    for a in AS:
        data=load(a,'G1');locks.extend([dict(A=a,path=d['path'],sha256=d['sha256']) for d in data])
        for seed in SEEDS:
            cache=pair_cache(data,seed)
            for held in [*GROUPS,None]:
                key=a+'__'+str(seed)+'__'+str(held);path=OUT/'fits'/(key+'.json')
                fit=json.loads(path.read_text()) if path.exists() else train(cache,held)
                save(path,fit);fits[key]=fit
                if held is not None:
                    assert held not in fit['training_groups']
                    for d in data:
                        if d['group']==held:cv.extend(measure(a,d,seed,predict(d,fit,seed)))
            print('TRAINED',a,seed,flush=True)
    csvwrite(OUT/'G1_CV_METRICS.csv',cv)
    selected=select(cv);save(OUT/'FROZEN_SELECTION.json',selected);save(OUT/'FROZEN_FITS.json',fits)
    # This lock is created before any new G2 prediction or G2 labels are loaded.
    save(OUT/'TRAINING_LOCK.json',dict(selection_sha256=sha(OUT/'FROZEN_SELECTION.json'),fits_sha256=sha(OUT/'FROZEN_FITS.json'),G2_loaded=False,G3_access=False,input_locks=locks))
    rows=[];predlocks=[];checks=[]
    for a in AS:
        data=load(a,'G2')
        for d in data:
            for seed in SEEDS:
                predictions=predict(d,fits[a+'__'+str(seed)+'__None'],seed)
                rows.extend(measure(a,d,seed,predictions))
                for original,transformed in [('simple','Q_simple'),*[('joint_'+str(x),'Q_joint_'+str(x)) for x in MIXES]]:
                    assert np.array_equal(rankdata(predictions[original].reshape(-1,225),axis=1),rankdata(predictions[transformed].reshape(-1,225),axis=1))
                p=OUT/'predictions'/a/d['case']/(d['view']+'__'+str(seed)+'.npz');p.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(p,**predictions)
                predlocks.append(dict(A=a,case=d['case'],view=d['view'],seed=seed,path=str(p),sha256=sha(p),input_sha256=d['sha256']))
            print('EVALUATED',a,d['case'],d['view'],flush=True)
    csvwrite(OUT/'G2_CASE_METRICS.csv',rows);save(OUT/'PREDICTION_LOCK.json',predlocks)
    summary=[]
    for a in AS:
        for name in VARIANTS:
            rr=[r for r in rows if r['A']==a and r['variant']==name]
            summary.append(dict(A=a,variant=name,selected=selected[a]['variant']==name,
                                **{m:float(np.mean([r[m] for r in rr])) for m in ['Overall_AP','Within_LR_AP']}))
    csvwrite(OUT/'G2_SUMMARY.csv',summary)
    save(OUT/'COMPLETE.json',dict(rows=len(rows),configs=len(summary),predictions=len(predlocks),training_fits=len(fits),G3_access=False))
    print('COMPLETE',len(rows),flush=True)

if __name__=='__main__': main()
