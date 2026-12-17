"""IsoFuse-Comp inference on aligned HVGStable, AdRoit and MuSiC estimates."""
import numpy as np
import torch


def infer_composition(experts, parameters):
    """Return proportions and learned type-specific weights.

    experts: spots x 3 estimators x 15 types, in the frozen type/estimator order.
    Inputs must already be nonnegative, finite, and normalized per estimator.
    The archived implementation performs the ensemble calculation in float32.
    """
    x=np.asarray(experts)
    if x.ndim != 3 or x.shape[1:] != (3,15) or not np.isfinite(x).all() or np.any(x<0):
        raise ValueError("experts must be nonnegative finite spots x 3 x 15 proportions")
    if not np.allclose(x.sum(2),1,rtol=0,atol=2e-6):
        raise ValueError("each estimator's proportions must sum to one")
    with torch.no_grad():
        base=torch.tensor(parameters["base"],dtype=torch.float32)
        offset=torch.tensor(parameters["offset"],dtype=torch.float32)
        w=torch.softmax(base[:,None]+offset,0)
        q=(torch.tensor(x,dtype=torch.float32)*w[None,:,:]).sum(1)
        q=q/q.sum(1,keepdim=True)
    result=q.numpy().astype(float)
    # Same final serialization normalization as native_validation.py.
    result/=result.sum(1,keepdims=True)
    return result,w.numpy()
