"""Tie-aware retrieval metrics using the manuscript's candidate axes."""
import math
import numpy as np
from sklearn.metrics import average_precision_score


def expected_top_hits(labels,scores,k):
    labels=np.asarray(labels,dtype=bool).ravel();scores=np.asarray(scores,dtype=float).ravel()
    if labels.shape!=scores.shape or not np.isfinite(scores).all() or not 1<=k<=len(scores):raise ValueError("invalid ranking inputs")
    boundary=np.partition(scores,scores.size-k)[scores.size-k]
    above=scores>boundary;tied=scores==boundary
    return float(labels[above].sum()+(k-above.sum())*labels[tied].mean())


def score_metrics(y,scores):
    y=np.asarray(y,dtype=bool);s=np.asarray(scores,dtype=float)
    if y.shape!=s.shape or y.ndim!=3 or y.shape[1:]!=(15,15) or not y.any() or not np.isfinite(s).all():raise ValueError("need finite LR x 15 x 15 scores and positive labels")
    def ap_rows(labels,values):
        return float(np.mean([average_precision_score(a,b) for a,b in zip(labels,values) if a.any()]))
    rows=y.reshape(-1,225);values=s.reshape(-1,225)
    mixed=rows.any(1) & ~rows.all(1)
    if not mixed.any():raise ValueError("within-LR AP requires at least one mixed-label LR")
    # Within-LR AP excludes all-positive/all-negative LRs; cross-LR AP uses positive-bearing type pairs.
    flat_y=y.ravel();flat_s=s.ravel();n=int(y.sum());k=math.ceil(.05*y.size)
    h=expected_top_hits(flat_y,flat_s,k);h5=expected_top_hits(flat_y,flat_s,min(5,y.size))
    return {"Overall_AP":float(average_precision_score(flat_y,flat_s)),
            "Within_LR_AP":ap_rows(rows[mixed],values[mixed]),
            "Cross_LR_AP":ap_rows(y.reshape(-1,225).T,s.reshape(-1,225).T),
            "Top5pct_hits":h,"Precision_top_5pct":h/k,"Recall_top_5pct":h/n,
            "Precision_at_5":h5/min(5,y.size),"Recall_at_5":h5/n}
