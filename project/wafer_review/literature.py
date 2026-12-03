import json
import numpy as np
from threadpoolctl import threadpool_limits

from .composition import SEEDS, contrasts, orient
from .data import LABELS, ROOT, canonical_key, load_study
from .followup import external_metrics, transfer_data
from .model import bits, features, forest


def spatial_support(donor_failures):
    padded = np.pad(donor_failures.astype(np.int8), ((0, 0), (1, 1), (1, 1)))
    score = np.zeros_like(donor_failures, dtype=np.int8)
    for dr, dc in ((1,0), (0,1), (1,1), (1,-1)):
        a = padded[:, 1+dr:53+dr, 1+dc:53+dc]
        b = padded[:, 1-dr:53-dr, 1-dc:53-dc]
        score += a + b + 2*a*b
    return np.max(score * donor_failures, axis=0)


def thin(donors, matched_density, rng):
    shared = (donors > 0).all(axis=0)
    failures = (donors == 2) & shared
    total = failures.sum(axis=0)
    positions = np.flatnonzero(total)
    wanted = round(matched_density * shared.sum())
    count = int(np.clip(wanted, len(donors), len(positions)))
    ties = rng.random(shared.size)
    local = spatial_support(failures).ravel()
    outputs = []
    for rank in (ties, ties + local):
        mandatory = []
        for donor in failures:
            unique = np.flatnonzero(donor & (total == 1))
            if not len(unique):
                raise ValueError("Each donor must contribute a unique failure.")
            mandatory.append(unique[np.argmax(rank[unique])])
        candidates = np.setdiff1d(positions, mandatory, assume_unique=True)
        draw = candidates[np.argsort(-rank[candidates], kind="stable")[:count-len(mandatory)]]
        out = shared.astype(np.uint8)
        out.flat[np.r_[mandatory, draw]] = 2
        assert np.all((failures & (total==1) & (out==2)).any(axis=(1,2)))
        outputs.append(out)
    assert np.count_nonzero(outputs[0]==2)==np.count_nonzero(outputs[1]==2)==count
    return outputs, wanted, count


def filtered_training(images, provenance, prohibited, seed):
    source = provenance[f"{seed}_source"]
    donors = provenance[f"{seed}_donors"]
    transforms = provenance[f"{seed}_donor_transform"]
    random_maps = np.empty((len(source),52,52),dtype=np.uint8)
    spatial_maps = np.empty_like(random_maps)
    constrained = duplicates = 0
    rng = np.random.default_rng(seed + 48100)
    for i, idx in enumerate(source):
        active = donors[i]>=0
        parents = np.stack([orient(images[j], t) for j,t in zip(donors[i,active],transforms[i,active])])
        reference = images[idx]
        target = np.sum(reference==2)/np.sum(reference>0)
        variants, wanted, count = thin(parents, target, rng)
        constrained += wanted != count
        if any(canonical_key(v) in prohibited for v in variants):
            raw = np.where((parents>0).all(0), 1+(parents==2).any(0).astype(np.uint8), 0)
            assert canonical_key(raw) not in prohibited
            variants = (raw,raw)
            duplicates += 1
        random_maps[i], spatial_maps[i] = variants
    density = (random_maps==2).sum((1,2))/(random_maps>0).sum((1,2))
    return random_maps, spatial_maps, dict(target_constrained=int(constrained), duplicate_fallbacks=duplicates,
                                          achieved_mean_density=float(density.mean()))


def probabilities_for_views(train_x, train_y, view_x, seed):
    output = np.empty((len(view_x),len(view_x[0]),8))
    for j in range(8):
        estimator = forest().set_params(n_estimators=25, random_state=seed).fit(train_x,train_y[:,j])
        for v,x in enumerate(view_x):
            output[v,:,j] = estimator.predict_proba(x)[:,1]
    return output


def summary(dev, ext, reference):
    truth = reference["truth"]
    predicted = bits(dev)
    four = truth.sum(axis=1)==4
    correct = (predicted==truth).all(axis=1)
    certainty = np.maximum(dev,1-dev).min(axis=1)
    order = np.lexsort((reference["assessment"],-certainty))
    accepted = order[:len(order)-round(.2*len(order))]
    missed = (truth>predicted).any(axis=1)
    scratch = LABELS.index("Scratch")
    exposed = four & (truth[:,scratch]==1)
    return dict(four_exact=float(correct[four].mean()), four_correct=int(correct[four].sum()),
                other_exact=float(correct[~four].mean()), scratch_recall=float(predicted[exposed,scratch].mean()),
                retained_misses_per_1000=float(1000*missed[accepted].sum()/len(truth)),
                external=external_metrics(ext,reference["external_labels"]))


def compare(reference, outputs, new, baseline):
    paired = {k:reference[k] for k in ("truth","external_labels","clusters")}
    for seed in SEEDS:
        for cohort in ("development","external"):
            paired[f"{seed}_composed_{cohort}"] = outputs[f"{seed}_{new}_{cohort}"]
            paired[f"{seed}_resampled_{cohort}"] = outputs[f"{seed}_{baseline}_{cohort}"]
    return contrasts(paired)


def run():
    images, labels, partitions, _ = load_study()
    out = ROOT/"results"
    with np.load(out/"composition_predictions.npz",allow_pickle=False) as source:
        reference = dict(source)
    train, assessment = reference["train"], reference["assessment"]
    assert not set(np.r_[train,assessment]) & set(partitions["test"])
    assert (labels[train].sum(1)<=3).all()
    ext, annotations, ids, clusters, _ = transfer_data(images[train])
    for key,values in (("external_ids",ids),("external_labels",annotations),("clusters",clusters)):
        np.testing.assert_array_equal(reference[key],values)
    prohibited = {canonical_key(images[i]) for i in np.r_[assessment,partitions["test"]]}
    prohibited.update(canonical_key(v) for v in ext)
    test_maps = np.concatenate((images[assessment],ext))
    train_x = features(images[train])
    views = []
    for t in range(8):
        rotated = np.rot90(test_maps,t%4,axes=(1,2))
        view = rotated[:,:,::-1] if t>=4 else rotated
        views.append(features(view))
    outputs = {}
    report = dict(protocol="protocol/LITERATURE.md",seeds=list(SEEDS),runs={})
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            estimates = probabilities_for_views(train_x,labels[train],views,seed)
            scores = {"original":estimates[0], "eight_view":np.sort(estimates,axis=0).mean(axis=0)}
            outputs[f"{seed}_views"] = estimates
            random_maps, spatial_maps, audit = filtered_training(images,reference,prohibited,seed)
            augmented_y = np.vstack((labels[train],labels[reference[f"{seed}_source"]]))
            for key,extra in (("random_thin",random_maps),("spatial_thin",spatial_maps)):
                augmented_x = np.vstack((train_x,features(extra)))
                scores[key] = probabilities_for_views(augmented_x,augmented_y,[views[0]],seed)[0]
            runs = {}
            for key,p in scores.items():
                dev,e = p[:len(assessment)],p[len(assessment):]
                outputs[f"{seed}_{key}_development"] = dev
                outputs[f"{seed}_{key}_external"] = e
                runs[key] = summary(dev,e,reference)
                if key=="original":
                    np.testing.assert_array_equal(dev,reference[f"{seed}_original_development"])
                    np.testing.assert_array_equal(e,reference[f"{seed}_original_external"])
            report["runs"][str(seed)] = dict(thinning=audit,models=runs)
    report["contrasts"] = {"spatial_minus_random":compare(reference,outputs,"spatial_thin","random_thin"),
                           "eight_view_minus_original":compare(reference,outputs,"eight_view","original")}
    np.savez_compressed(out/"literature_predictions.npz",**outputs)
    (out/"literature.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


if __name__=="__main__":
    run()
