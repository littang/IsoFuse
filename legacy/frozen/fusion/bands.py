"""Evaluate small, monotone, bounded score corrections with an independently frozen G1 choice."""
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import refine as r

r.OUT=Path(__file__).resolve().parent/"banded"
m=r.metrics
m.OUT=r.OUT
BASE=r.ANCHOR
SIGNALS=("full","SpaCCI","full_spacci","pair_centered_SpaCCI")
BANDS={"hold_top5pct":(.0,.80,.95,.995,1.),"move_top5pct":(.0,.75,.98,1.)}


def predict(d):
    q=d[BASE]
    shape=r.make_shape(q)
    spa=r.standard(d["SpaCCI"])
    full=r.standard(d["full"])
    signal=dict(full=full,SpaCCI=spa,full_spacci=(full+spa)/2,
                pair_centered_SpaCCI=r.standard(spa-spa.mean(axis=0,keepdims=True)))
    result={BASE:q}
    depths={}
    for name,quantiles in BANDS.items():
        knots=np.unique(np.quantile(q,quantiles))
        at=np.clip(np.searchsorted(knots,q,side="right")-1,0,len(knots)-2)
        depths[name]=np.minimum(q-knots[at],knots[at+1]-q)
    top_rank=r.ranks(q)
    for name,values in signal.items():
        aligned=r.project(values,shape)
        for mode,depth in depths.items():
            for weight in (.2,.6):
                tag=f"{name}_{mode}_{weight}"
                result[tag]=r.preserve_order(q+weight*depth*np.tanh(aligned),shape)
        for weight in (.06,.12):
            result[f"{name}_small_{weight}"]=r.preserve_order(q+weight*aligned,shape)
    for method,s in result.items():
        assert np.array_equal(top_rank,r.ranks(s)),method
    return result


def worker(job):
    a,seed,stage,cases,locks,fits,spafits,predictions=job
    rows=[]
    for case,view in cases:
        held=r.group_for(case) if stage=="G1" else None
        case,view,y,d=r.load_one(a,stage,case,view,seed,held,locks,fits,spafits,predictions)
        for model,s in predict(d).items():
            rows.append(dict(A=a,model=model,case=case,view=view,seed=seed,group=r.group_for(case),
                             **m.score_metrics(y,s)))
    print(stage,a,seed,"done",flush=True)
    return rows


def main():
    r.OUT.mkdir(exist_ok=True)
    assert not (r.OUT/"COMPLETE.json").exists()
    r.save_json("PROTOCOL.json",dict(signals=SIGNALS,bands=BANDS,band_weights=[.2,.6],unbounded_small_weights=[.06,.12],
        candidates_per_A=25,seeds=r.SEEDS,G1_same_guard_as_first_round=True,G2_previously_seen=True,
        interpretation="Band corrections keep scores inside their original score interval and preserve each LR's type-pair order. The same candidate set is evaluated for every A.",G3_access=False))
    parents=r.read_json(r.WORK/"label_snapshot/MANIFEST.json")["records"]
    locks={(x["A"],x["case"],x["view"]):x for x in r.read_json(r.BASE/"SCORE_LOCK.json")}
    fits=r.read_json(r.LOCKED/"FROZEN_FITS.json")
    spafits=r.read_json(r.BASE/"FROZEN_FITS.json")
    with ProcessPoolExecutor(max_workers=12) as pool:
        for stage in ("G1","G2"):
            cases=sorted((c,v) for c,x in parents.items() if x["split"]==stage for v in r.VIEWS)
            predictions={}
            if stage=="G2":
                assert receipt["selection_sha256"]==m.digest(r.OUT/"SELECTION.json")
                predictions={(x["A"],x["case"],x["view"],x["seed"]):x for x in r.read_json(r.LOCKED/"PREDICTION_LOCK.json")}
            jobs=[(a,s,stage,cases,{k:x for k,x in locks.items() if k[0]==a},fits,spafits,predictions)
                  for a,s in itertools.product(r.METHODS,r.SEEDS)]
            rows=list(itertools.chain.from_iterable(pool.map(worker,jobs)))
            assert len(rows)==18000 and len({(x["A"],x["model"],x["case"],x["view"],x["seed"]) for x in rows})==18000
            if stage=="G1":
                chosen=r.select(rows)
                r.save_json("SELECTION.json",chosen)
                receipt=dict(selection_sha256=m.digest(r.OUT/"SELECTION.json"),G2_evaluated=False,
                             code_sha256=m.digest(Path(__file__)))
                r.save_json("TRAINING_LOCK.json",receipt)
                m.save_rows("G1_CV.csv",rows)
                print("G1_LOCKED_BANDS",{a:x["model"] for a,x in chosen.items()},flush=True)
            else:
                m.save_rows("G2_METRICS.csv",rows)
                # Include previous G2 full and SpaCCI baselines only after the G1 lock.
                references=m.read_rows(r.OUT.parent/"G2_METRICS.csv")
                for x in references:
                    if x["model"] in r.REFERENCE:
                        for key in m.METRICS:
                            x[key]=float(x[key])
                        x["seed"]=int(x["seed"])
                        rows.append(x)
                selected,best=r.evaluate_summary(rows,chosen)
                paired=r.contrasts(rows,chosen)
                r.save_json("FINDINGS.json",dict(selected=selected,best=best,paired=paired))
                r.save_json("COMPLETE.json",dict(status="PASS",new_candidates=96,case_rows=18000,
                                                strict_rank_invariance=True,G3_access=False))
    print("COMPLETE_BANDS",flush=True)


if __name__=="__main__":
    main()
