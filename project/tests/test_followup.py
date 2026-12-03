import numpy as np

from wafer_review.followup import directional_features, paired_cluster_interval
from wafer_review.verify_followup import verify


def test_straight_line_is_directional_and_zero_failures_have_zero_evidence():
    empty=np.ones((52,52),dtype=np.uint8)
    line=empty.copy()
    line[:,25:27]=2
    output=directional_features([empty,line]).reshape(2,12,3)
    assert not output[0].any()
    assert output[1,0,1]>.4 and output[1,6,1]==0


def test_cluster_bootstrap_point_estimate_uses_eligible_maps():
    delta=np.array([1,0,0,-1,1])
    eligible=np.array([True,True,True,False,True])
    r=paired_cluster_interval(delta,eligible,np.array(["a","a","b","c","c"]))
    assert r["difference_pp"]==50
    assert r["interval_95"][0]<=50<=r["interval_95"][1]


def test_external_metrics_and_mixture_comparisons_recompute():
    result=verify()
    assert result["models_checked"]==5 and result["paired_intervals_recomputed"]==3
