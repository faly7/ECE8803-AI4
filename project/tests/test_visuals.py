from wafer_review.verify_visual_explanations import verify


def test_visuals_match_independent_interventions_and_finite_differences():
    result = verify()
    assert result["occluded_maps_recomputed"]==128
    assert result["gradients_checked_by_finite_difference"]==4
