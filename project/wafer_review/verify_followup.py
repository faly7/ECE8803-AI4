import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .data import LABELS, ROOT, dataset_path, file_hash
from .followup import EXTERNAL_SHA, SPLIT_SHA
from .validate import check_classification


def verify():
    folder=ROOT/"results"
    report=json.loads((folder/"followup.json").read_text())
    first=json.loads((folder/"followup_first_run_digests.json").read_text())
    with np.load(folder/"followup_predictions.npz",allow_pickle=False) as archive:
        a=dict(archive)
    assert all(hashlib.sha256(a[key].tobytes()).hexdigest()==value for key,value in first.items())
    with np.load(ROOT/"protocol/splits.npz",allow_pickle=False) as split:
        reserved=split["test"]
    assert file_hash(ROOT/"protocol/followup_splits.npz")==SPLIT_SHA
    with np.load(ROOT/"protocol/followup_splits.npz",allow_pickle=False) as split:
        train,assessment=split["train"],split["assessment"]
    with np.load(dataset_path(),allow_pickle=False) as data:
        labels=data["arr_1"]
    assert np.array_equal(a["train"],train[labels[train].sum(1)<4])
    assert np.array_equal(a["assessment"],assessment)
    assert np.array_equal(a["truth"],labels[assessment])
    assert not set(np.r_[a["train"],assessment])&set(reserved)
    ext=Path(os.environ.get("WAFER_EXTERNAL_DATA",ROOT/"data/wm811k_dev.npz"))
    assert file_hash(ext)==EXTERNAL_SHA
    with np.load(ext,allow_pickle=False) as source:
        ids={int(i):j for j,i in enumerate(source["idx"])}
        rows=np.array([ids[int(i)] for i in a["external_ids"]])
        assert np.array_equal(source["y"][rows],a["external_labels"])
        lots=source["lot"][rows]
    assert len(set(a["clusters"]))==report["external"]["bootstrap_clusters"]
    assert all(len(set(a["clusters"][lots==lot]))==1 for lot in set(lots))
    target=np.array([LABELS.index(n) if n!="none" else -1 for n in a["external_labels"]])
    four=a["truth"].sum(1)==4
    for name,model in report["models"].items():
        pred=(a[name+"_development_p"]>.5).astype(np.uint8)
        check_classification(a["truth"][four],pred[four],model["four"])
        check_classification(a["truth"][~four],pred[~four],model["other"])
        p=a[name+"_external_p"]
        external=model["external"];pos=target>=0;normal=~pos
        assert np.isclose((p[pos].argmax(1)==target[pos]).mean(),external["top1_given_defect"])
        assert np.isclose((p[np.flatnonzero(pos),target[pos]]>.5).mean(),external["annotated_pattern_recall"])
        assert np.isclose((p[normal]>.5).any(1).mean(),external["normal_flag_rate"])
        combos=0
        for pattern in np.unique(a["truth"][four],axis=0):
            mask=(a["truth"]==pattern).all(1);k=" + ".join(n for n,v in zip(LABELS,pattern) if v)
            check_classification(a["truth"][mask],pred[mask],model["mixture_results"][k]);combos+=1
        assert combos==4
    yn=a["truth"]
    before=(a["joint_102_development_p"]>.5)==yn
    after=(a["independent_138_development_p"]>.5)==yn
    diff=after.all(1).astype(int)-before.all(1).astype(int)
    strata=[np.flatnonzero((yn==pattern).all(1)) for pattern in np.unique(yn[four],axis=0)]
    rng=np.random.default_rng(8831)
    estimates=[100*sum(diff[rng.choice(rows,size=len(rows),replace=True)].sum() for rows in strata)/four.sum() for _ in range(2000)]
    np.testing.assert_allclose(np.percentile(estimates,[2.5,97.5]),report["mixed_paired_difference"]["interval_95"])
    _,group=np.unique(a["clusters"],return_inverse=True)
    po,pn=a["joint_102_external_p"],a["independent_138_external_p"]
    for name,difference,eligible in [
        ("external_top1_difference",(pn.argmax(1)==target).astype(int)-(po.argmax(1)==target).astype(int),target>=0),
        ("external_normal_flag_difference",(pn>.5).any(1).astype(int)-(po>.5).any(1).astype(int),target<0)]:
        n=np.bincount(group,weights=eligible.astype(float));s=np.bincount(group,weights=difference*eligible)
        rng=np.random.default_rng(8831);values=[]
        for _ in range(2000):
            sample=rng.choice(len(n),size=len(n),replace=True)
            values.append(100*s[sample].sum()/n[sample].sum())
        np.testing.assert_allclose(np.percentile(values,[2.5,97.5]),report[name]["interval_95"])
        assert np.isclose(s.sum()*100/n.sum(),report[name]["difference_pp"])
    return dict(models_checked=len(report["models"]),repeat_prediction_arrays=len(first),
                four_mixture_rows=int(four.sum()),external_rows=len(target),
                external_lots=len(set(lots)),external_bootstrap_groups=len(set(group)),
                paired_intervals_recomputed=3,final_test_rows_excluded=len(reserved),
                external_archive_sha256=EXTERNAL_SHA)


if __name__=="__main__":
    print(json.dumps(verify(),indent=2))
