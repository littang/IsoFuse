import numpy as np
import pytest
from scipy.stats import rankdata
from isofuse.calibration import calibrate,make_shape,project
from isofuse.composition import infer_composition
from isofuse.metrics import expected_top_hits
from isofuse.parameters import load_parameters
from isofuse.cli import demo


def test_projection_pools_true_ties_with_correct_weight():
    anchor=np.arange(225,dtype=float)[None,:];anchor[0,:2]=0
    auxiliary=np.zeros((1,225));auxiliary[0,0]=3;auxiliary[0,1]=1
    result=project(auxiliary,make_shape(anchor))
    # First tied block has weight two; all 225 values pool to their weighted mean.
    np.testing.assert_allclose(result,np.full((1,225),4/225),atol=1e-15)


def test_strict_ranks_and_exact_ties_survive_large_updates():
    rng=np.random.default_rng(10)
    anchor=rng.integers(-5,6,size=(7,15,15)).astype(float)
    auxiliary=rng.normal(size=anchor.shape)
    result=calibrate(anchor,auxiliary,1000)
    np.testing.assert_array_equal(rankdata(anchor.reshape(-1,225),axis=1),rankdata(result.reshape(-1,225),axis=1))


def test_zero_step_is_identity_and_invalid_step_rejected():
    rng=np.random.default_rng(20);a=rng.normal(size=(2,15,15))
    np.testing.assert_array_equal(calibrate(a,a,0),a)
    with pytest.raises(ValueError):calibrate(a,a,-1)
    with pytest.raises(ValueError):calibrate(a,np.full_like(a,np.nan))


def test_convex_composition_and_frozen_type_specific_weights():
    c=load_parameters();rng=np.random.default_rng(5)
    x=rng.dirichlet(np.ones(15),size=(32,3));q,w=infer_composition(x,c["parameters"]["composition"])
    np.testing.assert_allclose(q.sum(1),1,atol=2e-7)
    np.testing.assert_allclose(w.sum(0),1,atol=2e-7)
    assert (q>=0).all() and (w>=0).all()
    assert np.ptp(w,axis=1).max()>0


def test_top_cutoff_averages_boundary_ties():
    # One hit above the cutoff; one of the two tied candidates fills the remaining slot.
    assert expected_top_hits([1,1,0,0],[3,2,2,1],2)==1.5


def test_artificial_three_module_example():
    result=demo();assert result["within_LR_ranks_and_ties_preserved"]


def test_within_lr_excludes_all_positive_rows():
    from isofuse.metrics import score_metrics
    labels=np.zeros((2,15,15),dtype=bool);labels[0]=True;labels[1,0,0]=True
    scores=np.zeros_like(labels,dtype=float);scores[1,0,0]=-1
    result=score_metrics(labels,scores)
    assert result["Within_LR_AP"] == pytest.approx(1/225)
