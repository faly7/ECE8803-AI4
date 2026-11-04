import json
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import DESIGN, LABELS, ROOT, file_hash, load_study
from .model import bits, features, fit_review, forest, probabilities, review_scores, template_predictions


def classification(y, pred):
    correct = np.all(pred == y, axis=1)
    tp = ((y == 1) & (pred == 1)).sum(0)
    support = y.sum(0)
    per_f1 = f1_score(y, pred, average=None, zero_division=0)
    return dict(n=len(y), correct=int(correct.sum()), exact=float(correct.mean()),
                macro_f1=float(per_f1.mean()), micro_f1=float(f1_score(y, pred, average="micro", zero_division=0)),
                bit_error=float((pred != y).mean()), per_label={
                    name: dict(support=int(n), recall=float(t / n) if n else None, f1=float(f))
                    for name, n, t, f in zip(LABELS, support, tp, per_f1)})


def accepted_at_quota(score, ids, review_fraction):
    order = np.lexsort((ids, -score))
    mask = np.zeros(len(ids), dtype=bool)
    mask[order[:len(ids) - int(round(review_fraction * len(ids)))]] = True
    return mask


def impact(y, pred, accepted):
    wrong = np.any(pred != y, axis=1)
    miss = np.any((pred == 0) & (y == 1), axis=1)
    false_pattern = np.any((pred == 1) & (y == 0), axis=1)
    return dict(n=len(y), reviewed=int((~accepted).sum()), accepted=int(accepted.sum()),
                accepted_correct=int((accepted & ~wrong).sum()), review_fraction=float((~accepted).mean()),
                accepted_exact=float((~wrong)[accepted].mean()) if accepted.any() else None,
                residual_per_1000=float((wrong & accepted).mean() * 1000),
                misses_per_1000=float((miss & accepted).mean() * 1000),
                false_patterns_per_1000=float((false_pattern & accepted).mean() * 1000),
                fraction_errors_referred=float((wrong & ~accepted).sum() / max(int(wrong.sum()), 1)))


def paired_interval(event, raw, calibrated):
    difference = (raw.astype(int) - calibrated.astype(int)) * event * 1000
    rng = np.random.default_rng(DESIGN["bootstrap_seed"])
    estimates = [difference[rng.integers(0, len(event), len(event))].mean()
                 for _ in range(DESIGN["bootstrap_replicates"])]
    return dict(estimate=float(difference.mean()),
                interval_95=np.quantile(estimates, [0.025, 0.975]).tolist())


def train_study(maps, y, splits):
    X = {name: features(maps[ids]) for name, ids in splits.items() if name != "matched_control"}
    truth = {name: y[ids] for name, ids in splits.items() if name != "matched_control"}
    estimators = {
        "logistic_38": (make_pipeline(StandardScaler(), OneVsRestClassifier(
            LogisticRegression(C=1, max_iter=2000, random_state=DESIGN["seed"]), n_jobs=1)), 38),
        "forest_38": (forest(), 38), "forest_102": (forest(), 102),
    }
    preds = {"templates": template_predictions(X["train"], truth["train"], X["test"])}
    for name, (estimator, size) in estimators.items():
        estimator.fit(X["train"][:, :size], truth["train"])
        preds[name] = bits(probabilities(estimator, X["test"][:, :size]))
    primary = estimators["forest_102"][0]
    calibrator = fit_review(primary, X["calibration"], truth["calibration"])
    p, raw, calibrated = review_scores(primary, calibrator, X["test"])
    _, raw_policy, cal_policy = review_scores(primary, calibrator, X["policy"])
    assert np.array_equal(preds["forest_102"], bits(p))
    tau = float(np.quantile(cal_policy, DESIGN["review_budget"], method="lower"))
    return X, truth, preds, primary, calibrator, tau, p, raw, calibrated, raw_policy, cal_policy


def run(output=None):
    output = Path(output or ROOT)
    (output / "results").mkdir(parents=True, exist_ok=True)
    (output / "model").mkdir(parents=True, exist_ok=True)
    maps, y, splits, audit = load_study()
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        X, truth, preds, primary, calibrator, tau, p, raw, cal, raw_policy, cal_policy = train_study(maps, y, splits)
        ids = splits["test"]
        yt = truth["test"]
        yp = preds["forest_102"]
        correct = np.all(yt == yp, axis=1)
        arrays = dict(test_ids=ids, truth=yt, probabilities=p, raw=raw, calibrated=cal,
                      failed_fraction=X["test"][:, 0], calibration_scores=cal_policy,
                      policy_raw_scores=raw_policy, **preds)
        results = dict(audit=audit, label_order=LABELS,
                       classification={n: classification(yt, v) for n, v in preds.items()},
                       review={}, bootstrap={}, protocol_sha256=file_hash(ROOT / "protocol/design.json"))
        for name, scores in (("failure_fraction", -X["test"][:, 0]), ("raw", raw), ("calibrated", cal)):
            results["review"][name] = [dict(quota=q, **impact(yt, yp, accepted_at_quota(scores, ids, q)))
                                       for q in DESIGN["quotas"]]
        for name, scores, policy_scores in (("raw", raw, raw_policy), ("calibrated", cal, cal_policy)):
            cut = float(np.quantile(policy_scores, DESIGN["review_budget"], method="lower"))
            results.setdefault("fixed_threshold", {})[name] = dict(threshold=cut,
                brier=float(np.mean((scores - correct) ** 2)), **impact(yt, yp, scores >= cut))
        raw_keep = accepted_at_quota(raw, ids, DESIGN["review_budget"])
        cal_keep = accepted_at_quota(cal, ids, DESIGN["review_budget"])
        miss = np.any((yp == 0) & (yt == 1), axis=1)
        results["bootstrap"]["misses_per_1000"] = paired_interval(miss, raw_keep, cal_keep)
        results["bootstrap"]["residual_per_1000"] = paired_interval(~correct, raw_keep, cal_keep)
        review_count = round(DESIGN["review_budget"] * len(ids))
        retained_fraction = (len(ids) - review_count) / len(ids)
        results["random_review_expectation"] = dict(reviewed=review_count,
            residual_per_1000=float(1000 * (~correct).mean() * retained_fraction),
            misses_per_1000=float(1000 * miss.mean() * retained_fraction))
        four = yt.sum(1) == 4
        train_seen = truth["train"].sum(1) < 4
        fit_seen = truth["calibration"].sum(1) < 4
        policy_seen = truth["policy"].sum(1) < 4
        control = np.isin(splits["train"], splits["matched_control"])
        assert train_seen.sum() == control.sum()
        assert (truth["train"][control].sum(1) == 4).any()
        results["stress"] = dict(rows=int(four.sum()), training_rows=int(train_seen.sum()), models={})
        arrays["four"] = four
        for name, rows in (("withheld", train_seen), ("matched_seen", control)):
            model = forest().fit(X["train"][rows], truth["train"][rows])
            calibration = fit_review(model, X["calibration"][fit_seen], truth["calibration"][fit_seen])
            pp, _, score = review_scores(model, calibration, X["test"])
            _, _, score_policy = review_scores(model, calibration, X["policy"][policy_seen])
            threshold = float(np.quantile(score_policy, DESIGN["review_budget"], method="lower"))
            pred = bits(pp)
            results["stress"]["models"][name] = dict(
                four=classification(yt[four], pred[four]), other=classification(yt[~four], pred[~four]),
                threshold=threshold, review=impact(yt[four], pred[four], score[four] >= threshold))
            arrays["stress_" + name] = pred
            arrays["score_" + name] = score
            arrays["policy_" + name] = score_policy
        bad = four & (arrays["stress_withheld"] != yt).any(1)
        examples = np.flatnonzero(bad)
        examples = examples[np.lexsort((ids[examples], -arrays["score_withheld"][examples]))[:3]]
        results["stress"]["confident_errors"] = [dict(row_id=int(ids[i]),
            truth=[n for n, flag in zip(LABELS, yt[i]) if flag],
            prediction=[n for n, flag in zip(LABELS, arrays["stress_withheld"][i]) if flag],
            correctness_estimate=float(arrays["score_withheld"][i])) for i in examples]
        results["warnings"] = [str(w.message) for w in caught]
    bundle = dict(forest=primary, calibrator=calibrator, threshold=tau, labels=LABELS,
                  dataset_sha256=DESIGN["dataset_sha256"], format_version=1)
    joblib.dump(bundle, output / "model/review.joblib", compress=3)
    np.savez_compressed(output / "results/predictions.npz", **arrays)
    (output / "results/metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    (output / "model/manifest.json").write_text(json.dumps({
        "sha256":file_hash(output / "model/review.joblib"), "format_version":1,
        "classes":LABELS, "review_threshold":tau, "scikit_learn":"1.9.1"}, indent=2) + "\n")
    return results


if __name__ == "__main__":
    report = run()
    print(json.dumps({k:v["exact"] for k,v in report["classification"].items()}))
