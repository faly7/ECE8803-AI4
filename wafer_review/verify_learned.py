import hashlib
import json
import numpy as np
from .composition import SEEDS
from .data import LABELS, ROOT
from .near_duplicates import run as audit_neighbors
from .alarm_calibration import run as audit_alarms


def verify():
    out=ROOT/"results"
    with np.load(out/"composition_predictions.npz",allow_pickle=False) as z:
        truth=z["truth"]; named=np.array([LABELS.index(k) if k!="none" else -1 for k in z["external_labels"]])
        clusters=z["clusters"]; ids=z["assessment"]
        cohorts={k:z[k] for k in z.files if "_original_" in k}
    four=truth.sum(1)==4
    strata=[np.flatnonzero((truth==m).all(1)) for m in np.unique(truth[four],axis=0)]
    _,groups=np.unique(clusters,return_inverse=True)
    fingerprints={}
    checked=0
    for stem,filename,contrasts in (
        ("literature","literature_predictions",(("spatial_minus_random","spatial_thin","random_thin"),
                                                ("eight_view_minus_original","eight_view","original"))),
        ("image_model","image_predictions",(("spatial_minus_forest","spatial","original"),
                                            ("spatial_minus_pooled","spatial","pooled")))):
        report=json.loads((out/f"{stem}.json").read_text())
        with np.load(out/f"{filename}.npz",allow_pickle=False) as z:
            saved=dict(z)
        fingerprints[filename]={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in saved.items()}
        arrays={**cohorts,**saved}
        for seed in SEEDS:
            rows=report["runs"][str(seed)]
            models=rows["models"] if "models" in rows else rows
            for method,m in models.items():
                a=arrays[f"{seed}_{method}_development"];e=arrays[f"{seed}_{method}_external"]
                assert a.shape==(len(truth),8) and e.shape==(len(named),8)
                assert np.isfinite(a).all() and np.isfinite(e).all() and min(a.min(),e.min())>=0 and max(a.max(),e.max())<=1
                pred=a>.5; correct=np.all(pred==truth,axis=1)
                assert correct[four].sum()==m["four_correct"]
                np.testing.assert_allclose([correct[four].mean(),correct[~four].mean(),pred[four,6].mean()],
                                           [m["four_exact"],m["other_exact"],m["scratch_recall"]])
                certainties=np.maximum(a,1-a)
                accepted=sorted(range(len(ids)),key=lambda j:(-min(certainties[j]),ids[j]))[:round(.8*len(ids))]
                missed=(truth[accepted]>pred[accepted]).any(1).sum()
                assert np.isclose(1000*missed/len(ids),m["retained_misses_per_1000"])
                assert np.isclose((e[named>=0].argmax(1)==named[named>=0]).mean(),m["external"]["top1_given_defect"])
                assert np.isclose((e[named<0]>.5).any(1).mean(),m["external"]["normal_flag_rate"])
                checked+=1
            if stem=="literature":
                views=saved[f"{seed}_views"]
                both=np.vstack((cohorts[f"{seed}_original_development"],cohorts[f"{seed}_original_external"]))
                np.testing.assert_array_equal(views[0],both)
                eight=np.vstack((saved[f"{seed}_eight_view_development"],saved[f"{seed}_eight_view_external"]))
                np.testing.assert_array_equal(np.sort(views,axis=0).mean(0),eight)
            else:
                assert models["pooled"]["parameter_count"]==models["spatial"]["parameter_count"]
                for k in ("spatial","pooled"):
                    losses=models[k]["training_loss"]
                    assert len(losses)==10 and np.isfinite(losses).all()
        for key,left,right in contrasts:
            contrast=report["contrasts"][key]
            delta=[];recognition=[];flags=[]
            for seed in SEEDS:
                l,r=(arrays[f"{seed}_{k}_development"] for k in (left,right))
                delta.append(np.all((l>.5)==truth,axis=1).astype(float)-np.all((r>.5)==truth,axis=1))
                l,r=(arrays[f"{seed}_{k}_external"] for k in (left,right))
                recognition.append((l.argmax(1)==named).astype(float)-(r.argmax(1)==named))
                flags.append((l>.5).any(1).astype(float)-(r>.5).any(1))
            d=np.mean(delta,axis=0)
            rng=np.random.default_rng(8849)
            boot=[100*sum(d[rng.choice(s,len(s),replace=True)].sum() for s in strata)/four.sum() for _ in range(2000)]
            np.testing.assert_allclose(np.percentile(boot,[2.5,97.5]),contrast["four_exact"]["ci"])
            np.testing.assert_allclose([100*d[four].mean(),100*d[~four].mean()],
                                       [contrast["four_exact"]["pp"],contrast["other_exact_pp"]])
            for stat,values,mask in (("external_top1",recognition,named>=0),("external_normal_flags",flags,named<0)):
                totals=np.bincount(groups,weights=np.mean(values,axis=0)*mask)
                counts=np.bincount(groups,weights=mask.astype(float))
                rng=np.random.default_rng(8849);bounds=[]
                for _ in range(2000):
                    pick=rng.choice(len(counts),len(counts),replace=True)
                    if counts[pick].sum():bounds.append(100*totals[pick].sum()/counts[pick].sum())
                np.testing.assert_allclose(np.percentile(bounds,[2.5,97.5]),contrast[stat]["ci"])
                assert np.isclose(100*totals.sum()/counts.sum(),contrast[stat]["pp"])
    alarm=audit_alarms()
    return dict(model_seed_summaries_checked=checked,paired_contrasts_checked=4,near_duplicate_audit=audit_neighbors(),
                lot_calibration=alarm["paired_cnn_minus_forest"],
                external_lot_groups=len(np.unique(groups)),prediction_digests=fingerprints)
