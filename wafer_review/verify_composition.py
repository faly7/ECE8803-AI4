import hashlib
import json
import numpy as np
from .composition import ADDED, ARMS, SEEDS, combine, orient
from .data import LABELS, ROOT, load_study
from .validate import check_classification


def verify():
    folder=ROOT/"results"
    report=json.loads((folder/"composition.json").read_text())
    maps,y,splits,_=load_study()
    with np.load(folder/"composition_predictions.npz",allow_pickle=False) as z:
        a=dict(z)
    with np.load(folder/"followup_predictions.npz",allow_pickle=False) as previous:
        for key in ("train","assessment","truth","external_ids","external_labels","clusters"):
            assert np.array_equal(a[key],previous[key])
        reference=previous["independent_102_matched_development_p"]
    assert np.array_equal(reference,a["8811_original_development"])
    assert not set(np.r_[a["train"],a["assessment"]])&set(splits["test"])
    assert (y[a["train"]].sum(1)<=3).all()
    truth=a["truth"]; four=truth.sum(1)==4
    labels=a["external_labels"]; named=np.array([LABELS.index(n) if n!="none" else -1 for n in labels])
    train=set(a["train"])
    with np.load(folder/"composition_first_run_digests.npz",allow_pickle=False) as fingerprints:
        assert set(a)==set(fingerprints.files)
        for key in a: assert hashlib.sha256(a[key].tobytes()).hexdigest()==str(fingerprints[key])
    strata=[np.flatnonzero((truth==row).all(1)) for row in np.unique(truth[four],axis=0)]
    four_diff=[];top_diff=[];flags_diff=[]
    for run in report["runs"]:
        seed=run["seed"];src=a[f"{seed}_source"];d=a[f"{seed}_donors"];t=a[f"{seed}_donor_transform"]
        assert len(src)==ADDED and set(src).issubset(train) and set(d[d>=0]).issubset(train)
        assert np.array_equal((d>=0).sum(1),y[src].sum(1))
        assert np.isin(y[src].sum(1),[2,3]).all()
        assert np.isin(t[d>=0],np.arange(8)).all() and np.isin(a[f"{seed}_source_transform"],np.arange(8)).all()
        donor_sums=np.zeros_like(y[src])
        for j in range(3):
            keep=d[:,j]>=0; assert (y[d[keep,j]].sum(1)==1).all()
            donor_sums[keep]+=y[d[keep,j]]
        assert np.array_equal(donor_sums,y[src])
        for i in np.linspace(0,ADDED-1,41,dtype=int):
            views=[orient(maps[k],turn) for k,turn in zip(d[i],t[i]) if k>=0]
            img=combine(np.stack(views));assert img is not None
            same=np.logical_and.reduce([v>0 for v in views])
            fail=np.logical_or.reduce([v==2 for v in views])
            assert np.array_equal(img>0,same) and np.array_equal(img==2,same&fail)
        for arm in ARMS:
            dev=a[f"{seed}_{arm}_development"];ext=a[f"{seed}_{arm}_external"]
            assert np.isfinite(dev).all() and np.isfinite(ext).all()
            row=run["models"][arm]
            check_classification(truth[four],(dev[four]>.5).astype(int),row["four"])
            check_classification(truth[~four],(dev[~four]>.5).astype(int),row["other"])
            assert np.isclose((ext[named>=0].argmax(1)==named[named>=0]).mean(),row["external"]["top1_given_defect"])
            assert np.isclose((ext[named<0]>.5).any(1).mean(),row["external"]["normal_flag_rate"])
            assert row["training_rows"]==len(train)+(ADDED if arm!="original" else 0)
        dc,db=(a[f"{seed}_{arm}_development"] for arm in ("composed","resampled"))
        ec,eb=(a[f"{seed}_{arm}_external"] for arm in ("composed","resampled"))
        four_diff.append(((dc>.5)==truth).all(1).astype(float)-((db>.5)==truth).all(1))
        top_diff.append((ec.argmax(1)==named).astype(float)-(eb.argmax(1)==named))
        flags_diff.append((ec>.5).any(1).astype(float)-(eb>.5).any(1))
    contrast=report["paired_composed_minus_resampled"]
    diff=np.mean(four_diff,axis=0);rng=np.random.default_rng(8849)
    draws=[100*sum(diff[rng.choice(g,len(g),replace=True)].sum() for g in strata)/four.sum() for _ in range(2000)]
    np.testing.assert_allclose(np.percentile(draws,[2.5,97.5]),contrast["four_exact"]["ci"])
    assert np.isclose(100*diff[four].mean(),contrast["four_exact"]["pp"])
    assert np.isclose(100*diff[~four].mean(),contrast["other_exact_pp"])
    _,group=np.unique(a["clusters"],return_inverse=True)
    for key,delta,eligible in (("external_top1",top_diff,named>=0),("external_normal_flags",flags_diff,named<0)):
        counts=np.bincount(group,weights=eligible.astype(int));totals=np.bincount(group,weights=eligible*np.mean(delta,axis=0))
        rng=np.random.default_rng(8849);draws=[]
        for _ in range(2000):
            ids=rng.choice(len(counts),len(counts),replace=True)
            if counts[ids].sum():draws.append(100*totals[ids].sum()/counts[ids].sum())
        np.testing.assert_allclose(np.percentile(draws,[2.5,97.5]),contrast[key]["ci"])
        assert np.isclose(totals.sum()*100/counts.sum(),contrast[key]["pp"])
    rule=contrast["four_exact"]["pp"]>=5 and contrast["four_exact"]["ci"][0]>0 and contrast["other_exact_pp"]>=-2 and contrast["external_normal_flags"]["ci"][1]<=2
    assert rule==contrast["passes_predeclared_rule"]
    return {"seed_count":len(SEEDS),"arm_seed_runs":9,"donor_rows_checked":len(SEEDS)*ADDED,
            "replayed_arrays":len(a),"external_lot_groups":len(set(group)),"paired_intervals_checked":3,"passes_rule":bool(rule)}


if __name__=="__main__":
    print(json.dumps(verify(),indent=2))
