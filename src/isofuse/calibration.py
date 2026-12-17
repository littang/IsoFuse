"""Frozen IsoFuse-Comm gating and IsoFuse-Cal, ported from the archived implementation.

This paper-specific configuration uses 15 types (225 directed pairs) per LR.
The functions contain no label access or environment-specific filesystem paths.
"""
import math
import numpy as np
from scipy.optimize import isotonic_regression
from scipy.stats import rankdata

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

OPTION={f"{signal}_{strength:.2f}": (signal,strength) for signal in ("equal","raw","pair_equal","raw_equal") for strength in (.12,.30,.60)}

def gated(z,key,f):
    x=standard(z[key]); m=np.broadcast_to(z['m'],x.shape)
    return x+np.stack([m,m*gate(x)],axis=-1)@np.array(f)

def references(z,fit):
    raw=z['S0'].astype(float)
    full=gated(z,'S0',fit['full']['coefficient'])
    equal=gated(z,'equal_SpaCCI_COMMOT',fit['simple']['coefficient'])
    q=transport(full,equal).reshape(-1,225)
    shape=make_shape(q)
    aux=.5*(standard(full.reshape(-1,225))+standard(z['SpaCCI'].reshape(-1,225)))
    frozen=preserve_order(q+.12*project(aux,shape),shape).reshape(raw.shape)
    return dict(raw=raw,full_gate=full,equal_gate=equal,transport=q.reshape(raw.shape),frozen=frozen,raw_equal=standard(z['equal_SpaCCI_COMMOT'].astype(float)))

def safe_residual(anchor,teacher):
    q=anchor.reshape(-1,225)
    shape=make_shape(q)
    view=project(standard(teacher.reshape(-1,225)),shape)
    flatten=q.ravel()
    k=math.ceil(.05*len(flatten))
    threshold=np.partition(flatten,len(flatten)-k)[len(flatten)-k]
    order,starts=shape
    for i,idx in enumerate(order):
        boundaries=starts[i]
        piv=np.interp(threshold,q[i,idx[boundaries]],view[i,idx[boundaries]])
        view[i]-=piv
    return view.reshape(anchor.shape),shape,threshold

def protected(anchor,teacher,values):
    delta,shape,limit=safe_residual(anchor,teacher)
    result={}
    for strength in values:
        score=preserve_order((anchor+strength*delta).reshape(-1,225),shape).reshape(anchor.shape)
        for op in (np.greater,np.equal):
            assert np.array_equal(op(score,limit),op(anchor,limit))
        result[strength]=score
    return result

def scores(data,options=None):
    base=data['frozen']
    t=data['equal_gate']
    teacher=dict(equal=t,raw=data['raw'],pair_equal=t-t.mean(axis=0,keepdims=True),
                 raw_equal=(standard(t)+standard(data['raw']))/2)
    out={**data,'unprotected_equal':.5*(standard(base)+standard(t))}
    for name in teacher:
        strengths=[k for signal,k in OPTION.values() if signal==name]
        for k,score in protected(base,teacher[name],strengths).items():
            out[f'{name}_{k:.2f}']=score
    return out if options is None else {k:out[k] for k in options}

def calibrate(anchor, auxiliary, strength=0.55):
    """Update LR x 15 x 15 scores; preserve every strict comparison and exact tie."""
    anchor=np.asarray(anchor,dtype=float)
    auxiliary=np.asarray(auxiliary,dtype=float)
    if anchor.ndim != 3 or anchor.shape[1:] != (15,15) or auxiliary.shape != anchor.shape:
        raise ValueError("anchor and auxiliary must have matching LR x 15 x 15 shapes")
    if not np.isfinite(anchor).all() or not np.isfinite(auxiliary).all() or strength < 0 or not np.isfinite(strength):
        raise ValueError("finite scores and a nonnegative finite strength are required")
    q=anchor.reshape(-1,225)
    shape=make_shape(q)
    return preserve_order(q+strength*project(auxiliary.reshape(-1,225),shape),shape).reshape(anchor.shape)


def score_pipeline(z, fit, spa_coefficient, protected_method="raw_equal_0.60", mix=0.75, strength=0.55):
    """Run frozen gating, hierarchical anchor construction and final calibration.

    z contains S0, SpaCCI, equal_SpaCCI_COMMOT (LR x 15 x 15) and m (15 x 15).
    Global standardization precedes projection, exactly as in the archived run.
    """
    if not 0 <= mix <= 1:
        raise ValueError("mix must be between zero and one")
    ref=references(z,fit)
    anchor=scores(ref,options=[protected_method])[protected_method]
    spa=gated(z,"SpaCCI",spa_coefficient)
    eq=ref["equal_gate"]
    auxiliary=mix*standard(spa.reshape(-1,225))+(1-mix)*standard(eq.reshape(-1,225))
    final=calibrate(anchor,auxiliary.reshape(anchor.shape),strength)
    return {"IsoFuse-Comm-Raw":ref["raw"],"IsoFuse-Comm-Gated":ref["full_gate"],
            "Equal-Gated":eq,"SpaCCI-Gated":spa,"Prior-Iso":anchor,"IsoFuse":final}
