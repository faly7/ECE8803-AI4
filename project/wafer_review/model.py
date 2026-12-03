import itertools

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import DESIGN, LABELS, validate_map

XX, YY = np.meshgrid(np.linspace(-1, 1, 52), np.linspace(-1, 1, 52))
ROW, COL = np.indices((52, 52))
BINS = (
    (np.minimum((np.hypot(XX, YY) * 8).astype(int), 7), 8),
    (np.minimum(((np.arctan2(YY, XX) + np.pi) / (2 * np.pi) * 8).astype(int), 7), 8),
    ((ROW // 13) * 4 + COL // 13, 16),
    ((ROW * 8 // 52) * 8 + COL * 8 // 52, 64),
)


# 6 summary statistics, 8 radial, 8 angular and 16 grid bins make the 38 original features;
# the 64 local 8 x 8 failure fractions bring the total to 102.
def features(images):
    rows = []
    for image in images:
        image = validate_map(image)
        die, fail = image > 0, image == 2
        count = max(int(fail.sum()), 1)
        row = [fail.sum() / die.sum(), XX[fail].sum() / count, YY[fail].sum() / count,
               (XX[fail] ** 2).sum() / count, (YY[fail] ** 2).sum() / count,
               (XX[fail] * YY[fail]).sum() / count]
        for bins, size in BINS:
            row.extend(np.bincount(bins[fail], minlength=size) /
                       np.maximum(np.bincount(bins[die], minlength=size), 1))
        rows.append(row)
    return np.asarray(rows, dtype=np.float64).reshape(-1, 102)


def forest():
    return RandomForestClassifier(n_estimators=DESIGN["trees"], min_samples_leaf=DESIGN["minimum_leaf"],
                                  random_state=DESIGN["seed"], n_jobs=1)


def probabilities(model, x):
    p = model.predict_proba(x)
    if isinstance(p, list):
        if any(list(classes) != [0, 1] for classes in model.classes_):
            raise ValueError("Each defect label requires both classes in training.")
        return np.column_stack([part[:, 1] for part in p])
    return p


def bits(p):
    return (p > DESIGN["label_threshold"]).astype(np.uint8)


def confidence_features(p):
    confidence = np.maximum(p, 1 - p)
    return np.column_stack((np.sort(confidence, axis=1)[:, :3], confidence.mean(1),
                            np.log(confidence).sum(1), bits(p).sum(1)))


def fit_review(model, x, y):
    p = probabilities(model, x)
    correct = np.all(bits(p) == y, axis=1).astype(int)
    estimator = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000))
    return estimator.fit(confidence_features(p), correct)


def review_scores(model, calibrator, x):
    p = probabilities(model, x)
    return p, np.maximum(p, 1 - p).min(1), calibrator.predict_proba(confidence_features(p))[:, 1]


def template_predictions(x_train, y_train, x):
    profiles = x_train[:, -64:]
    count = y_train.sum(1)
    background = profiles[count == 0].mean(0)
    singleton = np.stack([profiles[(count == 1) & (y_train[:, j] == 1)].mean(0) for j in range(8)])
    survival_ratio = np.clip((1 - singleton) / np.maximum(1 - background, 1e-9), 1e-9, 1)
    masks = np.asarray([p for p in itertools.product((0, 1), repeat=8) if sum(p) <= 4], dtype=np.uint8)
    templates = 1 - (1 - background) * np.exp(masks @ np.log(survival_ratio))
    distances = (templates ** 2).sum(1) - 2 * x[:, -64:] @ templates.T
    return masks[distances.argmin(1)]


def predict_map(bundle, values):
    image = validate_map(values)
    p, _, confidence = review_scores(bundle["forest"], bundle["calibrator"], features([image]))
    names = [name for name, flag in zip(LABELS, bits(p)[0]) if flag]
    return dict(patterns=names, label_probabilities=dict(zip(LABELS, p[0].tolist())),
                correctness_estimate=float(confidence[0]), review=bool(confidence[0] < bundle["threshold"]),
                review_threshold=bundle["threshold"], failed_dies=int((image == 2).sum()), total_dies=int((image > 0).sum()))
