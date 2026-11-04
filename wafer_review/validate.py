import json
import zipfile
from pathlib import Path

import joblib
import numpy as np

from .data import DESIGN, LABELS, ROOT, dataset_path, file_hash, load_study
from .model import features, review_scores


def check_classification(truth, pred, recorded):
    tp = ((pred == 1) & (truth == 1)).sum(0)
    positives = truth.sum(0)
    denom = positives + pred.sum(0)
    f1 = np.divide(2 * tp, denom, out=np.zeros(8), where=denom != 0)
    assert int(np.all(pred == truth, axis=1).sum()) == recorded["correct"]
    assert np.isclose(recorded["exact"], recorded["correct"] / len(truth))
    assert np.isclose(f1.mean(), recorded["macro_f1"])
    assert np.isclose(2 * tp.sum() / denom.sum(), recorded["micro_f1"])
    assert np.isclose(np.count_nonzero(pred != truth) / truth.size, recorded["bit_error"])
    for j, name in enumerate(LABELS):
        row = recorded["per_label"][name]
        assert row["support"] == positives[j] and np.isclose(row["f1"], f1[j])
        assert (np.isclose(row["recall"], tp[j]/positives[j]) if positives[j] else row["recall"] is None)


def check_impact(truth, pred, keep, row):
    wrong = (truth != pred).any(1)
    missed = ((truth == 1) & (pred == 0)).any(1)
    extra = ((truth == 0) & (pred == 1)).any(1)
    assert int(keep.sum()) == row["accepted"] and len(keep)-keep.sum() == row["reviewed"]
    assert np.isclose(np.count_nonzero(~keep)/len(keep), row["review_fraction"])
    assert int((~wrong & keep).sum()) == row["accepted_correct"]
    assert np.isclose((~wrong)[keep].mean(), row["accepted_exact"])
    for event, key in ((wrong,"residual_per_1000"),(missed,"misses_per_1000"),(extra,"false_patterns_per_1000")):
        assert np.isclose(np.count_nonzero(event & keep)/len(keep)*1000, row[key])
    assert np.isclose(np.count_nonzero(wrong & ~keep)/wrong.sum(),row["fraction_errors_referred"])


def validate(output=None):
    output = Path(output or ROOT)
    m = json.loads((output / "results/metrics.json").read_text())
    with np.load(output / "results/predictions.npz", allow_pickle=False) as archive:
        a = dict(archive)
    with zipfile.ZipFile(dataset_path()) as archive:
        assert archive.testzip() is None
    images, labels, splits, audit = load_study()
    assert m["audit"] == audit and not m["warnings"]
    assert np.array_equal(a["test_ids"], splits["test"])
    truth = labels[a["test_ids"]]
    assert np.array_equal(truth,a["truth"]) and len(truth) == DESIGN["split_counts"]["test"]
    for name, row in m["classification"].items():
        check_classification(truth,a[name],row)
    manifest = json.loads((output / "model/manifest.json").read_text())
    assert file_hash(output / "model/review.joblib") == manifest["sha256"]
    bundle = joblib.load(output / "model/review.joblib")
    x = features(images[splits["test"]])
    p, raw, cal = review_scores(bundle["forest"],bundle["calibrator"],x)
    for actual, field in ((p,"probabilities"),(raw,"raw"),(cal,"calibrated"),(x[:,0],"failed_fraction")):
        np.testing.assert_allclose(actual,a[field],atol=1e-12,rtol=0)
    assert np.array_equal(p>.5,a["forest_102"])
    for policy, scores in (("calibrated",cal),("raw",raw),("failure_fraction",-x[:,0])):
        order = sorted(range(len(truth)),key=lambda i:(-scores[i],a["test_ids"][i]))
        for row in m["review"][policy]:
            keep = np.zeros(len(truth),dtype=bool)
            keep[order[:len(keep)-round(row["quota"]*len(keep))]] = True
            check_impact(truth,a["forest_102"],keep,row)
    for name, scores, policy_scores in (("raw",raw,a["policy_raw_scores"]),("calibrated",cal,a["calibration_scores"])):
        row=m["fixed_threshold"][name]
        cut=np.quantile(policy_scores,DESIGN["review_budget"],method="lower")
        assert np.isclose(cut,row["threshold"])
        check_impact(truth,a["forest_102"],scores>=cut,row)
        assert np.isclose(np.mean((scores-(truth==a["forest_102"]).all(1))**2),row["brier"])
    assert bundle["threshold"] == m["fixed_threshold"]["calibrated"]["threshold"]
    four=truth.sum(1)==4
    assert np.array_equal(four,a["four"])
    assert len(splits["matched_control"]) == int((labels[splits["train"]].sum(1)<4).sum())
    for name,row in m["stress"]["models"].items():
        pred=a["stress_"+name]
        check_classification(truth[four],pred[four],row["four"])
        check_classification(truth[~four],pred[~four],row["other"])
        cut=np.quantile(a["policy_"+name],DESIGN["review_budget"],method="lower")
        check_impact(truth[four],pred[four],a["score_"+name][four]>=cut,row["review"])
    return dict(dataset_integrity="passed", group_audit="passed", partition_identity="passed",
                model_reload_rows=len(truth), baseline_metrics_recomputed=len(m["classification"]),
                matched_quota_comparisons_recomputed=sum(map(len,m["review"].values())),
                stress_controls_recomputed=2, training_warnings=m["warnings"],
                protocol_sha256=m["protocol_sha256"], prediction_digest=file_hash(output/"results/predictions.npz"))


if __name__ == "__main__":
    print(json.dumps(validate(),indent=2))
