import numpy as np
from wafer_review.composition import combine, orient
from wafer_review.verify_composition import verify


def test_union_intersects_support_and_requires_visible_donors():
    left=np.ones((52,52),dtype=np.uint8);right=left.copy()
    left[0,0]=0;right[0,0]=2;left[4,4]=2;right[6,6]=2
    out=combine(np.stack([left,right]))
    assert out[0,0]==0 and out[4,4]==out[6,6]==2
    assert combine(np.stack([left,left])) is None
    assert np.array_equal(orient(left,5),np.fliplr(np.rot90(left)))


def test_composition_outputs_and_independent_resampling():
    assert verify()["arm_seed_runs"]==9
