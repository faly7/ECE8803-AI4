import json
import time
import numpy as np
from threadpoolctl import threadpool_limits
from .data import ROOT, LABELS, canonical_key, file_hash, load_study
from .model import features, forest, bits
from .followup import SPLIT_SHA, external_metrics, transfer_data
from .study import classification

SEEDS = (8811, 8812, 8813)
ARMS = ("original", "resampled", "composed")
ADDED = 8192


def orient(image, transform):
    rotated = np.rot90(image, int(transform) % 4)
    return np.fliplr(rotated) if transform >= 4 else rotated


def combine(images):
    shared = np.all(images > 0, axis=0)
    failures = images == 2
    hits = failures.sum(0)
    unique = (failures & shared & (hits == 1)).sum(axis=(1, 2))
    if (unique == 0).any():
        return None
    return np.where(shared, 1 + (hits > 0).astype(np.uint8), 0).astype(np.uint8)


def augmentation(maps, labels, train, forbidden, seed, count):
    rng = np.random.default_rng(seed + 10000)
    sizes = labels[train].sum(1)
    source = rng.choice(train[np.isin(sizes, [2, 3])], count, replace=True)
    transforms = rng.integers(8, size=count, dtype=np.int8)
    resampled = np.stack([orient(maps[i], t) for i, t in zip(source, transforms)])
    donors = [train[(sizes == 1) & (labels[train, j] == 1)] for j in range(8)]
    used = np.full((count, 3), -1, dtype=int)
    orientations = np.full((count, 3), -1, dtype=np.int8)
    synthetic = np.empty_like(resampled)
    rejected = {"invisible_component": 0, "evaluation_duplicate": 0}
    for row, target in enumerate(labels[source]):
        components = np.flatnonzero(target)
        for _ in range(200):
            ids = [rng.choice(donors[j]) for j in components]
            ts = rng.integers(8, size=len(ids))
            composite = combine(np.stack([orient(maps[i], t) for i, t in zip(ids, ts)]))
            if composite is None:
                rejected["invisible_component"] += 1
                continue
            if canonical_key(composite) in forbidden:
                rejected["evaluation_duplicate"] += 1
                continue
            used[row, :len(ids)] = ids
            orientations[row, :len(ts)] = ts
            synthetic[row] = composite
            break
        else:
            raise RuntimeError("No qualifying composite for a fixed target vector.")
    provenance = dict(source=source, source_transform=transforms, donors=used, donor_transform=orientations)
    return resampled, synthetic, labels[source], provenance, rejected


def evaluate(x, y, validation, external, seed):
    pv = np.empty((len(validation), 8))
    pe = np.empty((len(external), 8))
    for j in range(8):
        model = forest().set_params(n_estimators=25, random_state=seed)
        model.fit(x, y[:, j])
        pv[:, j] = model.predict_proba(validation)[:, 1]
        pe[:, j] = model.predict_proba(external)[:, 1]
    return pv, pe


def contrasts(arrays):
    truth, labels = arrays["truth"], arrays["external_labels"]
    four = truth.sum(1) == 4
    groups = [np.flatnonzero((truth == row).all(1)) for row in np.unique(truth[four], axis=0)]
    named = np.array([LABELS.index(v) if v != "none" else -1 for v in labels])
    d, t, n = [], [], []
    for seed in SEEDS:
        pc, pb = (arrays[f"{seed}_{arm}_development"] for arm in ("composed", "resampled"))
        ec, eb = (arrays[f"{seed}_{arm}_external"] for arm in ("composed", "resampled"))
        d.append((bits(pc) == truth).all(1).astype(float) - (bits(pb) == truth).all(1))
        t.append((ec.argmax(1) == named).astype(float) - (eb.argmax(1) == named))
        n.append(bits(ec).any(1).astype(float) - bits(eb).any(1))
    delta = np.mean(d, axis=0)
    rng = np.random.default_rng(8849)
    vals = [100 * delta[np.concatenate([rng.choice(g,len(g)) for g in groups])].mean() for _ in range(2000)]
    result = {"four_exact": dict(pp=float(100*delta[four].mean()), ci=np.percentile(vals,[2.5,97.5]).tolist()),
              "other_exact_pp": float(100*delta[~four].mean())}
    _, inv = np.unique(arrays["clusters"], return_inverse=True)
    for key, effect, eligible in (("external_top1",t,named>=0),("external_normal_flags",n,named<0)):
        totals = np.bincount(inv, weights=np.mean(effect, axis=0)*eligible)
        counts = np.bincount(inv, weights=eligible.astype(float))
        rng = np.random.default_rng(8849)
        sampled = []
        for _ in range(2000):
            pick = rng.integers(len(counts), size=len(counts))
            if counts[pick].sum():
                sampled.append(100*totals[pick].sum()/counts[pick].sum())
        result[key] = dict(pp=float(100*totals.sum()/counts.sum()),ci=np.percentile(sampled,[2.5,97.5]).tolist())
    result["passes_predeclared_rule"] = bool(result["four_exact"]["pp"]>=5 and result["four_exact"]["ci"][0]>0
        and result["other_exact_pp"]>=-2 and result["external_normal_flags"]["ci"][1]<=2)
    return result


def run():
    maps, labels, partitions, _ = load_study()
    manifest = ROOT / "protocol/followup_splits.npz"
    assert file_hash(manifest) == SPLIT_SHA
    with np.load(manifest, allow_pickle=False) as split:
        train, assessment = split["train"], split["assessment"]
    train = train[labels[train].sum(1) < 4]
    assert not set(train) & set(assessment) and not set(np.r_[train,assessment]) & set(partitions["test"])
    ext, named, ids, clusters, audit = transfer_data(maps[train])
    prohibited = {canonical_key(maps[i]) for i in np.r_[assessment, partitions["test"]]}
    prohibited.update(canonical_key(v) for v in ext)
    x, xa, xe = (features(images) for images in (maps[train], maps[assessment], ext))
    truth = labels[assessment]
    four = truth.sum(1) == 4
    arrays = dict(train=train, assessment=assessment, truth=truth, external_ids=ids, external_labels=named, clusters=clusters)
    report = dict(protocol="protocol/COMPOSITION.md", seeds=list(SEEDS), added_per_arm=ADDED, audit=audit,
                  training_rows=len(train), assessment_rows=len(assessment), four_rows=int(four.sum()), runs=[])
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            resampled, synthetic, extra_y, trace, rejected = augmentation(maps,labels,train,prohibited,seed,ADDED)
            for key, value in trace.items(): arrays[f"{seed}_{key}"] = value
            run_result = dict(seed=seed, rejected=rejected, models={},
                density={name:float(np.mean((im==2).sum((1,2))/(im>0).sum((1,2)))) for name,im in
                         (("resampled",resampled),("composed",synthetic))})
            for arm in ARMS:
                tx, ty = x, labels[train]
                if arm != "original":
                    tx = np.vstack((x, features(resampled if arm=="resampled" else synthetic)))
                    ty = np.vstack((ty,extra_y))
                assert ty.sum(1).max() <= 3
                start = time.perf_counter()
                pv, pe = evaluate(tx,ty,xa,xe,seed)
                pred = bits(pv)
                arrays[f"{seed}_{arm}_development"]=pv
                arrays[f"{seed}_{arm}_external"]=pe
                run_result["models"][arm]=dict(four=classification(truth[four],pred[four]),
                    other=classification(truth[~four],pred[~four]),external=external_metrics(pe,named),
                    fit_and_score_seconds=time.perf_counter()-start, training_rows=len(tx),
                    mixtures={"+".join(n for n,b in zip(LABELS,row) if b):int(np.all(pred[(truth==row).all(1)]==row,1).sum())
                              for row in np.unique(truth[four],axis=0)})
            report["runs"].append(run_result)
            print("Completed seed",seed,flush=True)
    report["paired_composed_minus_resampled"] = contrasts(arrays)
    np.savez_compressed(ROOT/"results/composition_predictions.npz", **arrays)
    (ROOT/"results/composition.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


if __name__=="__main__":
    run()
