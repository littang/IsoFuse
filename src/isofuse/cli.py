"""Artificial smoke example and user-supplied score calibration."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from scipy.stats import rankdata
from .calibration import calibrate,score_pipeline
from .composition import infer_composition
from .communication import communication_scores
from .parameters import load_parameters


def demo():
    """An artificial numerical example; these are not biological benchmark results."""
    torch.set_num_threads(1)
    rng=np.random.default_rng(42);config=load_parameters()
    experts=rng.dirichlet(np.ones(15),size=(64,3))
    proportions,weights=infer_composition(experts,config["parameters"]["composition"])
    sig=rng.random((4*225,3),dtype=np.float32);raw=rng.random((4*225,3),dtype=np.float32)
    local=rng.random((4,3),dtype=np.float32)
    z=communication_scores(sig,raw,local,proportions.mean(0),config["parameters"])
    selection=config["scoring"]["TypeExpert"];fit=selection["seeds"]["20261204"]
    out=score_pipeline(z,fit,fit["spa_coefficient"],selection["protected_method"])
    before=rankdata(out["Prior-Iso"].reshape(-1,225),axis=1)
    after=rankdata(out["IsoFuse"].reshape(-1,225),axis=1)
    if not np.array_equal(before,after):raise RuntimeError("order preservation failed")
    return {"example":"artificial arrays, not paper results","spots":len(proportions),"LRs":4,
            "composition_rows_sum_to_one":bool(np.allclose(proportions.sum(1),1)),
            "within_LR_ranks_and_ties_preserved":True}


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("demo")
    p=sub.add_parser("calibrate");p.add_argument("--input",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--strength",type=float,default=.55)
    args=parser.parse_args()
    if args.command=="demo":print(json.dumps(demo(),indent=2));return
    with np.load(args.input,allow_pickle=False) as z:
        result=calibrate(z["anchor"],z["auxiliary"],args.strength)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output,scores=result)
    print("Calibrated scores saved.")
