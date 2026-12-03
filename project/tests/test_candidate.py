import json
import numpy as np
import pytest

from app import classify_adapted
from wafer_review.candidate import predict
from wafer_review.data import ROOT
from wafer_review.expanded_splits import resize_to_52


def test_candidate_matches_frozen_ensemble():
    report=json.loads((ROOT/"results/expanded_mps/evaluation.json").read_text())
    method=report["plan"]["selected_arm"]
    with np.load(ROOT/"protocol/expanded_splits.npz") as z:
        indices=z["test"]
    with np.load(ROOT/"results/expanded_mps/predictions_metadata.npz") as z:
        truth=z["test_truth"]
    cases=np.asarray([np.flatnonzero(truth==label)[0] for label in range(-1,8)])
    with np.load(ROOT/"data/wm811k_full.npz") as z:
        images=resize_to_52(z["X"][indices[cases]])
    with np.load(ROOT/f"results/expanded_mps/predictions_{method}.npz") as z:
        scores=z[f"{method}_ensemble_10_test"][cases]
    cutoff=report["ensembles"][method]["10"]["test_calibrated"]["cutoff"]
    for image,expected in zip(images,scores):
        result=predict(image,10)
        np.testing.assert_allclose(list(result["scores"].values()),expected,rtol=1e-4,atol=1e-5)
        assert result["flagged"]==bool(expected.max()>cutoff)


def test_candidate_entrypoint_and_invalid_target():
    preview,message,table=classify_adapted("Edge ring",str(ROOT/"data/example-ring.csv"),5)
    assert preview.shape==(260,260,3) and len(table)==8 and "5%" in message
    with pytest.raises(ValueError):
        predict(np.ones((52,52)),None)
    with pytest.raises(ValueError):
        predict(np.ones((52,52)),3)
