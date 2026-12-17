"""IsoFuse-Comm feature construction and frozen three-tool scoring."""
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.stats import rankdata


def rank(x):
    x=np.nan_to_num(np.asarray(x,float),nan=0)
    return rankdata(x,method="average")/len(x)


def local_expression_features(expression, proportions, coordinates, ligand_index, receptor_index):
    """Build the archived 6/15/30-neighbor local LR offset features.

    expression is CP10000 (spots x genes); this function does not read labels.
    Coordinates and proportions must have the same spot order as expression.
    """
    x=np.asarray(expression);pp=np.asarray(proportions,float)
    xy=np.asarray(coordinates,float)
    if len(pp)<=30 or pp.shape[1]!=15 or len(pp)!=len(x) or xy.shape!=(len(pp),2):
        raise ValueError("need >30 aligned spots, 15 cell types and two coordinates")
    if not all(np.isfinite(a).all() for a in (pp,xy,x)) or np.any(x<0) or np.any(pp<0):
        raise ValueError("inputs must be finite; expression and proportions nonnegative")
    if np.any(pp.sum(1)<=0):raise ValueError("empty proportions")
    pp=pp/pp.sum(1,keepdims=True)
    ligand_index=np.asarray(ligand_index,int);receptor_index=np.asarray(receptor_index,int)
    if ligand_index.shape!=receptor_index.shape or np.any(ligand_index<0) or np.any(receptor_index<0):
        raise ValueError("invalid ligand/receptor gene indices")
    L=np.asarray(x[:,ligand_index],float);Q=np.asarray(x[:,receptor_index],float)
    z=[]
    for k in (6,15,30):
        _,neighbors=cKDTree(xy).query(xy,k=k+1)
        nn=np.stack([v[v!=i][:k] for i,v in enumerate(neighbors)])
        nearp=pp[nn[:,:k]].mean(1);support=pp.T@nearp
        nearq=(pp[nn[:,:k],None,:]*Q[nn[:,:k],:,None]).mean(1)
        mass=np.einsum("nl,nt,nlu->ltu",L,pp,nearq,optimize=True)
        normalized=np.divide(mass,support[None],out=np.zeros_like(mass),where=support[None]>1e-12)
        z.append(np.log1p(normalized))
    return np.stack(z,-1).reshape(len(ligand_index),225,3).astype(np.float32).mean(1)


def tool_rank_features(pvalues, strengths):
    """Flat aligned candidates x 3 tools: SpaCCI, stLearn, COMMOT.

    A missing p-value has zero significance evidence before rank conversion,
    matching the archived structural-support alignment.
    """
    pvalues=np.asarray(pvalues,float);strengths=np.asarray(strengths,float)
    if pvalues.shape!=strengths.shape or pvalues.ndim!=2 or pvalues.shape[1]!=3:
        raise ValueError("aligned p-values and strengths must be candidate x 3")
    finite=pvalues[np.isfinite(pvalues)]
    if np.any((finite<0)|(finite>1)):raise ValueError("p-values must be in [0,1]")
    sig=np.stack([rank(np.where(np.isnan(pvalues[:,i]),0,1-pvalues[:,i])) for i in range(3)],1).astype(np.float32)
    raw=np.stack([rank(strengths[:,i]) for i in range(3)],1).astype(np.float32)
    return sig,raw


def communication_scores(significance_ranks, strength_ranks, local_lr, mean_proportions, parameters):
    """Infer frozen raw fusion and export branches needed for gating/calibration."""
    sig=np.asarray(significance_ranks,dtype=np.float32)
    raw=np.asarray(strength_ranks,dtype=np.float32);z=np.asarray(local_lr,dtype=np.float32)
    if sig.shape!=raw.shape or sig.shape!=(len(z)*225,3) or z.shape[1:]!=(3,):
        raise ValueError("feature shapes must be candidates x 3 and LRs x 3")
    if not all(np.isfinite(a).all() for a in (sig,raw,z)):raise ValueError("nonfinite features")
    def state(name):return {k:torch.tensor(v,dtype=torch.float32) for k,v in parameters[name].items()}
    bm,rm,lm=state("fusion"),state("residual"),state("lr_offset")
    rs,ls=parameters["residual_scaler"],parameters["lr_scaler"]
    with torch.no_grad():
        b=torch.nn.functional.softplus(bm["log_slope"])*(torch.tensor(sig)*torch.softmax(bm["weight"],0)).sum(1)+bm["bias"]
        r=b+.5*torch.tanh(torch.tensor(((raw-np.asarray(rs["mean"])[:3])/np.asarray(rs["scale"])[:3]).astype(np.float32))@rm["coefficient"]+rm["intercept"])
        off=.5*torch.tanh(torch.tensor(((z-np.asarray(ls["mean"]))/np.asarray(ls["scale"])).astype(np.float32))@lm["coefficient"]+lm["intercept"])
        score=(r.double().reshape(-1,225)+off.double()[:,None]).numpy().reshape(len(z),15,15)
    pp=np.asarray(mean_proportions,float)
    if pp.shape!=(15,) or not np.isfinite(pp).all() or np.any(pp<0) or not np.isclose(pp.sum(),1,atol=2e-6):
        raise ValueError("mean_proportions must be a normalized vector of length 15")
    marginal=np.log(np.maximum(pp,1e-8));m=np.tanh((marginal[:,None]+marginal[None,:]+6)/4)
    return {"S0":score,"m":m,"SpaCCI":sig[:,0].reshape(score.shape),
            "stLearn":sig[:,1].reshape(score.shape),"COMMOT":sig[:,2].reshape(score.shape),
            "equal_SpaCCI_COMMOT":sig[:,[0,2]].mean(1).reshape(score.shape)}
