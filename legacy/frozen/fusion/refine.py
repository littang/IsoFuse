"""Develop constrained score corrections on G1, then replay all locked candidates on G2."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import itertools
import json
import sys

import numpy as np
from scipy.optimize import isotonic_regression, minimize
from scipy.special import expit
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parent
WORK = OUT.parent
sys.path[:0] = [str(WORK), str(WORK/"metric_completion_20261206")]
import dual_metric as dual
import evaluate as metrics

BASE = WORK/"independent_fusion"
LOCKED = WORK/"dual_metric"
PREVIOUS = WORK/"metric_completion_20261206"
ANCHOR = "Q_simple"
REFERENCE = ("full", "simple", "SpaCCI_gate")
TOOLS = ("full", "simple", "SpaCCI", "COMMOT", "stLearn")
STAT_NAMES = ("mean", "q90", "q98")
FEATURE_NAMES = tuple(f"{t}_{s}" for t in TOOLS for s in STAT_NAMES) + tuple("ordered_"+t for t in TOOLS)
SHIFT_COUNT = len(TOOLS)*len(STAT_NAMES)
WEIGHTS = {"cross":(.25,.65,.10), "balanced":(.40,.40,.20), "head":(.30,.25,.45)}
SPECS = {f"{basis}_{objective}": (basis,weights) for basis in ("shift","project") for objective,weights in WEIGHTS.items()}
STRENGTHS = (0.5,1.0)
EXTRA = ("half_spacci_shift","quarter_spacci_projected")
METRICS = metrics.METRICS
TARGET = ("TypeExpert","selected")
GROUPS = dual.GROUPS
VIEWS = ("native","half")
SEEDS = dual.SEEDS
METHODS = dual.AS


def save_json(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def read_json(path):
    return json.loads(path.read_text())


def group_for(case):
    return next(g for g in GROUPS if f"_{g}_" in case)


def standard(x):
    x=np.asarray(x,dtype=float)
    return (x-x.mean())/max(x.std(),1e-8)


def rng_for(*parts):
    key=hashlib.sha256("|".join(map(str,parts)).encode()).digest()
    return np.random.default_rng(int.from_bytes(key[:8],"little"))


def ranks(x):
    return rankdata(x.reshape(-1,225),axis=1)


def make_shape(q):
    ordered=np.argsort(q,axis=1,kind="stable")
    sorted_q=np.take_along_axis(q,ordered,axis=1)
    starts=[np.r_[0,np.flatnonzero(row[1:]!=row[:-1])+1] for row in sorted_q]
    return ordered, starts


def project(x, shape):
    """Project auxiliary scores onto the anchor's LR order, using shared values for true ties."""
    order, starts = shape
    ranked=np.take_along_axis(x,order,axis=1)
    for i,boundaries in enumerate(starts):
        width=np.diff(np.r_[boundaries,225])
        means=np.add.reduceat(ranked[i],boundaries)/width
        fitted=isotonic_regression(means,weights=width.astype(float)).x
        ranked[i]=np.repeat(fitted,width)
    res=np.empty_like(ranked)
    np.put_along_axis(res,order,ranked,axis=1)
    return res


def preserve_order(score,shape):
    """Repair floating-point collisions between distinct anchor ranks only."""
    order, starts=shape
    s=np.take_along_axis(score,order,axis=1)
    for i,boundaries in enumerate(starts):
        a=s[i,boundaries].copy()
        # Almost all positions need no repair. The sequential pass covers runs of ties.
        if np.any(a[1:]<=a[:-1]):
            for j in range(1,len(a)):
                if a[j]<=a[j-1]:
                    assert a[j-1]-a[j]<1e-10, "nonmonotone model"
                    a[j]=np.nextafter(a[j-1],np.inf)
        s[i]=np.repeat(a,np.diff(np.r_[boundaries,225]))
    result=np.empty_like(s)
    np.put_along_axis(result,order,s,axis=1)
    return result


def load_one(a, split, case, view, seed, fold, locks, fits, spafits, g2locks):
    lock=locks[(a,case,view)]
    p=Path(lock["path"])
    with np.load(p,allow_pickle=False) as file:
        assert metrics.digest(p)==lock["sha256"]
        y=dual.labels_for(case,split,file["lr"],file["types"]).reshape(-1,225).astype(bool)
        fit=fits[f"{a}__{seed}__{fold}"]
        d={}
        for name,key in (("full","S0"),("simple","equal_SpaCCI_COMMOT")):
            score=dual.standard(file[key])
            m=np.broadcast_to(file["m"],score.shape)
            h=np.stack([m,m*dual.gate(score)],-1)
            d[name]=(score+h@np.asarray(fit[name]["coefficient"])).reshape(-1,225)
        d[ANCHOR]=dual.transport(d["full"].reshape(-1,15,15),d["simple"].reshape(-1,15,15)).reshape(-1,225)
        for tool in TOOLS[2:]:
            d[tool]=file[tool].reshape(-1,225).astype(float)
        if split=="G2":
            record=g2locks[(a,case,view,seed)]
            assert record["input_sha256"]==lock["sha256"]
            assert metrics.digest(record["path"])==record["sha256"]
            with np.load(record["path"],allow_pickle=False) as scored:
                for name in ("full","simple",ANCHOR):
                    assert np.array_equal(scored[name].reshape(-1,225),d[name]),name
            spa,h=metrics.design(file,"SpaCCI")
            beta=np.asarray(spafits[f"{a}__SpaCCI__{seed}"]["M_gate"]["coefficient"])
            d["SpaCCI_gate"]=(spa+h@beta).reshape(-1,225)
    return case,view,y,d


def features(d):
    anchor=d[ANCHOR]
    shape=make_shape(anchor)
    raw=[standard(d[name]) for name in TOOLS]
    stats=np.column_stack([standard(part) for s in raw for part in
                           (s.mean(axis=1),np.quantile(s,.90,axis=1),np.quantile(s,.98,axis=1))])
    projected=np.stack([project(s,shape) for s in raw],axis=-1)
    return shape,stats,projected


def sampled_pairs(a_case, view, seed, y, q):
    # Sampling is keyed to the case/view/seed only. Every A uses identical random draws,
    # though hard-negative membership can depend on that A's label-free anchor scores.
    rng=rng_for(a_case,view,seed)
    flat=y.ravel()
    pos=np.flatnonzero(flat)
    neg=np.flatnonzero(~flat)
    assert pos.size and neg.size
    global_pairs=(rng.choice(pos,256),rng.choice(neg,256))
    cross_pos=[]; cross_neg=[]
    n_lr,n_pair=y.shape
    for col in range(n_pair):
        p=np.flatnonzero(y[:,col]); n=np.flatnonzero(~y[:,col])
        if len(p) and len(n):
            cross_pos.extend(rng.choice(p,8)*n_pair+col)
            cross_neg.extend(rng.choice(n,8)*n_pair+col)
    assert cross_pos
    top=q.ravel()>=np.quantile(q,.95)
    head_pos=np.flatnonzero(top & flat)
    head_neg=np.flatnonzero(top & ~flat)
    head=(rng.choice(head_pos if len(head_pos) else pos,256),rng.choice(head_neg if len(head_neg) else neg,256))
    return global_pairs,(np.asarray(cross_pos),np.asarray(cross_neg)),head


def pair_features(case,view,seed,y,d,stats,proj):
    q=d[ANCHOR].ravel()
    x=proj.reshape(-1,len(TOOLS))
    cache=[]
    for pos,neg in sampled_pairs(case,view,seed,y,d[ANCHOR]):
        differences=np.column_stack([stats[pos//225]-stats[neg//225],x[pos]-x[neg]])
        cache.append((differences,q[pos]-q[neg]))
    return cache


def fit_models(samples):
    lengths=np.asarray([[len(view[j][1]) for j in range(3)] for view in samples])
    x=np.concatenate([p[0] for view in samples for p in view])
    offset=np.concatenate([p[1] for view in samples for p in view])
    fitted={}
    for spec,(basis,fraction) in SPECS.items():
        n=SHIFT_COUNT if basis=="shift" else len(FEATURE_NAMES)
        data=x[:,:n]
        weights=np.concatenate([np.full(k,w/(len(samples)*k)) for row in lengths for k,w in zip(row,fraction)])
        def loss(beta):
            s=offset+data@beta
            return (weights@np.logaddexp(0,-s)+.04*(beta@beta), data.T@(-weights*expit(-s))+.08*beta)
        bounds=[(-.65,.65)]*SHIFT_COUNT+[(0,.75)]*(n-SHIFT_COUNT)
        res=minimize(loss,np.zeros(n),jac=True,method="L-BFGS-B",bounds=bounds,
                     options={"maxiter":200,"ftol":1e-10,"gtol":1e-7})
        assert res.success,(spec,res.message)
        fitted[spec]=dict(coefficients=res.x.tolist(),nit=int(res.nit),nfev=int(res.nfev),
                          objective=float(res.fun))
    return fitted


def predicted(d,shape,stats,proj,fitted,include_reference):
    q=d[ANCHOR]
    out={ANCHOR:q}
    if include_reference:
        out.update({k:d[k] for k in REFERENCE if k in d})
    out[EXTRA[0]]=preserve_order(q+.5*stats[:,TOOLS.index("SpaCCI")*3,None],shape)
    out[EXTRA[1]]=preserve_order(q+.25*proj[...,TOOLS.index("SpaCCI")],shape)
    for spec,fit in fitted.items():
        beta=np.asarray(fit["coefficients"])
        residual=np.broadcast_to((stats@beta[:SHIFT_COUNT])[:,None],q.shape).copy()
        if len(beta)>SHIFT_COUNT:
            residual+=proj@beta[SHIFT_COUNT:]
        for strength in STRENGTHS:
            out[f"{spec}_{strength}"]=preserve_order(q+strength*residual,shape)
    return out


def diagnostics(a,case,view,seed,y,d):
    full=d["full"]; q=d[ANCHOR]
    # Fix the cell-type pair and audit the ordering of known positive/negative LRs.
    better=worse=0
    per_pair=[]
    for j in np.flatnonzero(y.any(axis=0)):
        target=y[:,j]
        p=target; n=~target
        prev=full[p,j,None]-full[n,j][None,:]
        now=q[p,j,None]-q[n,j][None,:]
        better+=int(np.count_nonzero((prev<=0)&(now>0)))
        worse+=int(np.count_nonzero((prev>0)&(now<=0)))
        per_pair.extend([int(prev.size)])
    q_sorted=np.sort(q,axis=1)
    f_sorted=np.sort(full,axis=1)
    # With pooled ordering ties, the multiset can change, while means stay fixed.
    number=int(sum(per_pair))
    dx=metrics.expected_top_hits(y.ravel(),q.ravel(),5)-metrics.expected_top_hits(y.ravel(),full.ravel(),5)
    return dict(A=a,case=case,view=view,seed=seed,pairs=number,positive_LR_pairs_gained=better,
                positive_LR_pairs_lost=worse,cutoff_hit_delta=dx,
                lr_mean_max_shift=float(np.max(np.abs(q.mean(axis=1)-full.mean(axis=1)))),
                lr_score_multiset_mean_delta=float(np.mean(np.abs(q_sorted-f_sorted))))


def worker(job):
    a,seed,stage,cases,locks,basefits,spafits,old_predictions,locked_corrections=job
    fitted={};rows=[];mechanism=[]
    folds=(*GROUPS,None) if stage=="G1" else (None,)
    for fold in folds:
        if stage=="G1":
            pairs=[]; evaluation=[]
            for case,view in cases:
                case,view,y,d=load_one(a,stage,case,view,seed,fold,locks,basefits,spafits,old_predictions)
                shape,stats,proj=features(d)
                if fold is not None and group_for(case)==fold:
                    evaluation.append((case,view,y,d,shape,stats,proj))
                else:
                    pairs.append(pair_features(case,view,seed,y,d,stats,proj))
            correction=fit_models(pairs)
            fitted[str(fold)]=correction
        else:
            correction=locked_corrections
            evaluation=[]
            for case,view in cases:
                case,view,y,d=load_one(a,stage,case,view,seed,fold,locks,basefits,spafits,old_predictions)
                shape,stats,proj=features(d)
                evaluation.append((case,view,y,d,shape,stats,proj))
        for case,view,y,d,shape,stats,proj in evaluation:
            anchor_rank=ranks(d[ANCHOR])
            for name,s in predicted(d,shape,stats,proj,correction,True).items():
                if name not in REFERENCE:
                    assert np.array_equal(anchor_rank,ranks(s)),(a,case,view,name)
                rows.append(dict(A=a,model=name,case=case,view=view,seed=seed,group=group_for(case),
                                 **metrics.score_metrics(y,s)))
            if stage=="G2":
                mechanism.append(diagnostics(a,case,view,seed,y,d))
        print(stage,a,seed,str(fold),"done",flush=True)
    return a,seed,rows,fitted,mechanism


def select(rows):
    selected={}
    for a in METHODS:
        rr=[r for r in rows if r["A"]==a]
        groups=defaultdict(list)
        anchor={(r["seed"],r["case"],r["view"]):r for r in rr if r["model"]==ANCHOR}
        for r in rr:
            groups[r["model"]].append(r)
        table=[]
        for name,child in groups.items():
            if name in REFERENCE:
                continue
            diffs=[{m:r[m]-anchor[r["seed"],r["case"],r["view"]][m] for m in METRICS} for r in child]
            mean={m:float(np.mean([d[m] for d in diffs])) for m in METRICS}
            worst=min(float(np.mean([v["Overall_AP"] for r,v in zip(child,diffs) if (r["group"],r["view"])==(g,view)]))
                      for g,view in itertools.product(GROUPS,VIEWS))
            names=["Overall_AP","Cross_LR_AP",*metrics.TOP_KEYS]
            feasible=all(mean[k]>=-1e-12 for k in names) and worst>=-.002 and abs(mean["Within_LR_AP"])<1e-12
            # The 5% measure is less saturated and captures usable recall. Use both K budgets in selection.
            value=(mean["Cross_LR_AP"]+mean["Recall_top_5pct"]+mean["Precision_at_5"])/3
            table.append(dict(model=name,feasible=feasible,score=float(value),worst_group_depth_overall=worst,delta=mean))
        chosen=max((r for r in table if r["feasible"]),key=lambda r:r["score"])
        selected[a]=dict(model=chosen["model"],candidates=table)
    return selected


def evaluate_summary(rows, chosen):
    agg=metrics.pooled(rows)
    result=[dict(A=a,model=m,selected=m==chosen[a]["model"],**d) for (a,m),d in agg.items()]
    metrics.save_rows("G2_SUMMARY.csv",result)
    prior_rows=metrics.read_rows(PREVIOUS/"DOWNSTREAM_RANKING.csv")
    previous={(r["A"],r["model"]):{m:float(r[m]) for m in METRICS} for r in prior_rows}
    for a in METHODS:
        assert all(abs(agg[a,ANCHOR][m]-previous[a,"new:Q_simple"][m])<1e-12 for m in METRICS)
        assert all(abs(agg[a,"SpaCCI_gate"][m]-previous[a,"old:SpaCCI+M_gate"][m])<1e-12 for m in METRICS)
    # Preserve original 172 rows, add the new nonduplicate model configurations.
    combined={**previous,**{(a,"refined:"+m):d for (a,m),d in agg.items() if m not in (*REFERENCE,ANCHOR)}}
    full_ranks=metrics.ordering(combined)
    metrics.save_rows("G2_EXPANDED_RANKING.csv",full_ranks)
    by_model={(r["A"],r["model"]):r for r in full_ranks}
    selected=[]
    for a in METHODS:
        m=chosen[a]["model"]
        key="new:Q_simple" if m==ANCHOR else "refined:"+m
        selected.append(dict(chosen=m,**by_model[a,key]))
    metrics.save_rows("SELECTED_RANKING.csv",selected)
    best=[]
    for a in METHODS:
        for m in METRICS:
            row=max((r for r in result if r["A"]==a),key=lambda r:r[m])
            best.append(dict(A=a,metric=m,model=row["model"],value=row[m]))
    return selected,best


def contrasts(rows,selection):
    wanted=("full","simple","SpaCCI_gate")
    rmap={(r["A"],r["model"],r["case"],r["view"],r["seed"]):r for r in rows}
    cases=sorted({r["case"] for r in rows})
    rng=np.random.default_rng(20261206)
    indices=rng.integers(0,len(cases),(8000,len(cases)))
    records=[]
    target=selection["TypeExpert"]["model"]
    comparisons=[("TypeExpert",ANCHOR),("TypeExpert","full"),("HVGStable",selection["HVGStable"]["model"])]
    for a,b in comparisons:
        for subset in ("both",*VIEWS):
            views=VIEWS if subset=="both" else (subset,)
            for key in METRICS:
                sampling=np.asarray([np.mean([rmap["TypeExpert",target,c,v,s][key]-rmap[a,b,c,v,s][key]
                                               for v in views for s in SEEDS]) for c in cases])
                lo,hi=np.quantile(sampling[indices].mean(axis=1),[.025,.975])
                records.append(dict(vs_A=a,vs_model=b,depth=subset,metric=key,
                                    delta=float(sampling.mean()),ci_low=float(lo),ci_high=float(hi),
                                    improved=int(np.count_nonzero(sampling>1e-12))))
    metrics.save_rows("G2_PAIRED.csv",records)
    return records


def main():
    assert not (OUT/"COMPLETE.json").exists()
    metrics.OUT=OUT
    save_json("PROTOCOL.json",dict(A=METHODS,seeds=SEEDS,SPECS=SPECS,strengths=STRENGTHS,feature_names=FEATURE_NAMES,
        ordered_evidence="Isotonic projection for each LR onto anchor order with tied groups pooled, then nonnegative weights. LR shifts are constant across type pairs.",
        training="G1 only; same G1 parent/view/seed schedule, 256 global, 8 cross-LR pairs per mixed type pair, 256 pairs from anchor top 5%; same 200 step ceiling and L2 .04 for every A",
        selection="Within-LR identical; Overall, Cross-LR, both top budgets precision/recall no G1 pooled mean loss; Overall worst geometry/depth loss <=.002; maximize average of Cross-LR AP, Recall top 5%, Precision@5 improvements",
        G1_cv="Fusion folds hold out geometry; native B snapshots are previously cross-fitted and not nested",
        G2="Historically inspected exploratory evaluation only, report all candidates",read_G3=False))
    rec=read_json(WORK/"label_snapshot/MANIFEST.json")["records"]
    base_locks={(r["A"],r["case"],r["view"]):r for r in read_json(BASE/"SCORE_LOCK.json")}
    fit_path=LOCKED/"FROZEN_FITS.json"
    prior_lock=read_json(LOCKED/"TRAINING_LOCK.json")
    assert metrics.digest(fit_path)==prior_lock["fits_sha256"]
    first_fits=read_json(fit_path)
    spafits=read_json(BASE/"FROZEN_FITS.json")
    rows_cv=[];fitted={}
    with ProcessPoolExecutor(max_workers=min(12,len(METHODS)*len(SEEDS))) as pool:
        for stage in ("G1","G2"):
            cases=sorted((c,v) for c,r in rec.items() if r["split"]==stage for v in VIEWS)
            assert len(cases)==60 and all("G3" not in c for c,v in cases)
            old_predictions={}
            if stage=="G2":
                assert metrics.digest(OUT/"SELECTION.json")==receipt["selection_sha256"]
                old_predictions={(r["A"],r["case"],r["view"],r["seed"]):r for r in read_json(LOCKED/"PREDICTION_LOCK.json")}
            jobs=[(a,s,stage,cases,{k:r for k,r in base_locks.items() if k[0]==a},
                   first_fits,spafits,old_predictions,fitted.get(f"{a}__{s}__None"))
                  for a,s in itertools.product(METHODS,SEEDS)]
            result=list(pool.map(worker,jobs))
            rows=[r for _,_,rr,_,_ in result for r in rr]
            if stage=="G1":
                for a,s,_,fits,_ in result:
                    for h,f in fits.items():
                        fitted[f"{a}__{s}__{h}"]=f
                chosen=select(rows)
                metrics.save_rows("G1_CV.csv",rows)
                save_json("SELECTION.json",chosen)
                save_json("FITS.json",fitted)
                receipt=dict(selection_sha256=metrics.digest(OUT/"SELECTION.json"),
                             fits_sha256=metrics.digest(OUT/"FITS.json"),
                             code_sha256=metrics.digest(Path(__file__)),G2_evaluated=False)
                save_json("TRAINING_LOCK.json",receipt)
                print("G1_LOCKED", {a:t["model"] for a,t in chosen.items()},flush=True)
            else:
                mechanism=[r for *_,rr in result for r in rr]
                assert len(rows)==12960 and len(mechanism)==720
                assert len({(r["A"],r["model"],r["case"],r["view"],r["seed"]) for r in rows})==len(rows)
                metrics.save_rows("G2_METRICS.csv",rows)
                metrics.save_rows("G2_RANK_REVERSALS.csv",mechanism)
                selected,best=evaluate_summary(rows,chosen)
                paired=contrasts(rows,chosen)
                save_json("FINDINGS.json",dict(selected=selected,best=best,paired=paired))
                save_json("COMPLETE.json",dict(status="PASS",fit_batches=len(fitted),
                    optimization_runs=len(fitted)*len(SPECS),G2_rows=len(rows),locked_anchor_parity=True,
                    exact_within_lr_rank_preserved=True,G3_read=False))
    print("COMPLETE",flush=True)


if __name__=="__main__":
    main()
