"""Frozen external inference and archive parity; no model training or native-tool rerun.

Requires the original prepared inputs, prediction archive and labels supplied by
the authors or recreated through the documented upstream workflow. It writes only
under --out; the archive is read-only. See docs/INPUTS.md.
"""
from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd,torch
import argparse
from isofuse.composition import infer_composition
from isofuse.communication import tool_rank_features,local_expression_features,communication_scores
from isofuse.calibration import score_pipeline
from isofuse.metrics import score_metrics
from isofuse.parameters import load_parameters
from scipy.stats import rankdata
parser=argparse.ArgumentParser(description="Rerun frozen inference using an author-provided external input archive. Experimental inputs are not distributed with the code.")
parser.add_argument("--inputs",type=Path,required=True,help="directory with cases/, native/, truth/ and scores/ from the archived external run")
parser.add_argument("--out",type=Path,required=True)
parser.add_argument("--config",type=Path)
args=parser.parse_args()
RAW=args.inputs.resolve();CONFIG=load_parameters(args.config)
torch.set_num_threads(1)
records=[];comps=[]
for donor in ("U10","U12","U18"):
 case="heldout_"+donor+"_20261207"+donor[1:];common=RAW/"cases"/case
 types=CONFIG["composition_metadata"]["types"]
 frames={a:pd.read_csv(RAW/"native"/a/"cases"/case/"native_PROPORTIONS.tsv",sep="\t",index_col=0) for a in CONFIG["scoring"]}
 bars=frames["TypeExpert"].index
 estimates=np.stack([frames["HVGStable"].loc[bars,types].to_numpy(),pd.read_csv(common/"ADROIT_PROPORTIONS.tsv",sep="\t",index_col=0).loc[bars,types].to_numpy(),pd.read_csv(common/"MUSIC_PROPORTIONS.tsv",sep="\t",index_col=0).loc[bars,types].to_numpy()],axis=1)
 estimates=estimates.clip(min=0);estimates/=estimates.sum(2,keepdims=True)
 q,w=infer_composition(estimates,CONFIG["parameters"]["composition"])
 comp_error=float(np.max(np.abs(q-frames["TypeExpert"].loc[bars,types].to_numpy())))
 print(donor,"Comp error",comp_error,flush=True);assert comp_error<2e-7
 comps.append({"donor":donor,"max_absolute_difference":comp_error})
 lr=pd.read_csv(common/"COMMON_LR.tsv",sep="\t")
 genes=pd.Index(pd.read_csv(common/"genes.tsv",header=None)[0]);lig=genes.get_indexer(lr.ligand);rec=genes.get_indexer(lr.receptor)
 expression=np.load(common/"native_CP10000.npy",allow_pickle=False)
 coord=pd.read_csv(common/"coordinates.tsv",sep="\t",index_col=0).loc[bars,["pxl_col","pxl_row"]].to_numpy()
 truth=np.load(RAW/"truth"/case/"truth.npz",allow_pickle=False)
 for method,selection in CONFIG["scoring"].items():
  cp=RAW/"native"/method/"cases"/case
  f=pd.read_csv(cp/"alignment/native_ALIGNED_OBSERVED_FEATURES.tsv.gz",sep="\t")
  expected=pd.MultiIndex.from_product([lr.interaction_name,types,types]).to_frame(index=False).to_numpy(str)
  assert np.array_equal(f[["interaction_name","sender","receiver"]].to_numpy(str),expected), "candidate order mismatch"
  ps=f[["spacci_p","stlearn_p","commot_dominant_p"]].to_numpy()
  raw=f[["spacci_score","stlearn_score","commot_dominant_score"]].to_numpy()
  sig,strength=tool_rank_features(ps,raw)
  pp=frames[method].loc[bars,types].to_numpy();local=local_expression_features(expression,pp,coord,lig,rec)
  pp=pp/pp.sum(1,keepdims=True)
  z=communication_scores(sig,strength,local,pp.mean(0),CONFIG["parameters"])
  with np.load(RAW/"scores/B_predictions"/method/case/"native.npz",allow_pickle=False) as archive_z:
   for key in ("S0","SpaCCI","stLearn","COMMOT","equal_SpaCCI_COMMOT","m"):
    delta=float(np.max(np.abs(z[key]-archive_z[key])))
    assert delta<3e-7,(donor,method,key,delta)
  locked=np.load(RAW/"scores"/case/(method+"_locked.npz"),allow_pickle=False)
  archived=np.load(RAW/"scores"/case/(method+"_spacci_order.npz"),allow_pickle=False)
  kind,mix,lam=selection["selected_method"].split("_");assert kind=="projection"
  pairs=pd.read_csv(RAW/"truth"/case/"matched_pairs.tsv",sep="\t")
  li={n:i for i,n in enumerate(truth["lr"])};ti={n:i for i,n in enumerate(truth["types"])}
  for seed,fits in selection["seeds"].items():
   out=score_pipeline(z,fits,fits["spa_coefficient"],selection["protected_method"],float(mix),float(lam))
   max_error=0
   for method_name,key in (("Prior-Iso","PriorProtected"),("IsoFuse","Joint"),("SpaCCI-Gated","SpaCCIFoldFit")):
    delta=float(np.max(np.abs(out[method_name]-archived[key+"__"+seed])))
    max_error=max(max_error,delta)
    assert delta<3e-6,(donor,method,method_name,seed,delta)
   assert np.array_equal(rankdata(out["Prior-Iso"].reshape(-1,225),axis=1),rankdata(out["IsoFuse"].reshape(-1,225),axis=1))
   for name,values in out.items():
    stats=score_metrics(truth["labels"],values)
    wins=[]
    for row in pairs.itertuples():
     pos=values[li[row.positive_lr],ti[row.sender],ti[row.receiver]];neg=values[li[row.negative_lr],ti[row.sender],ti[row.receiver]]
     wins.append(float(pos>neg)+.5*(pos==neg))
    stats["HardWin"]=float(np.mean(wins))
    records.append({"donor":donor,"estimator":method,"seed":seed,"method":name,"max_score_difference":max_error,**stats})
  print(donor,method,"inference checked",flush=True)
report={"scope":"Frozen three-module inference with archived native-tool outputs; no native-tool rerun or model training.","composition":comps,"records":records}
outdir=args.out;outdir.mkdir(parents=True,exist_ok=True)
(outdir/"inference_report.json").write_text(json.dumps(report,indent=2),encoding="utf8")
df=pd.DataFrame(records);df.to_csv(outdir/"external_metrics_regenerated.csv",index=False)
print(df.groupby(["estimator","method"])[["Overall_AP","Within_LR_AP","Cross_LR_AP","Recall_top_5pct","HardWin"]].mean().to_string(),flush=True)
