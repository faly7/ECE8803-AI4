import json
import numpy as np
from .composition import SEEDS
from .data import ROOT, LABELS


def run():
    out=ROOT/"results"
    with np.load(out/"composition_predictions.npz",allow_pickle=False) as base:
        labels=base["external_labels"]
        groups,group_row=np.unique(base["clusters"],return_inverse=True)
        probabilities={"forest":[base[f"{s}_original_external"] for s in SEEDS]}
        external_ids=base["external_ids"]
    with np.load(out/"image_predictions.npz",allow_pickle=False) as neural:
        probabilities["cnn"]=[neural[f"{s}_spatial_external"] for s in SEEDS]
    group_folds=np.empty(len(groups),dtype=int)
    group_folds[np.random.default_rng(9827).permutation(len(groups))]=np.arange(len(groups))%5
    folds=group_folds[group_row]
    normal=labels=="none"
    truth=np.array([LABELS.index(k) if k!="none" else -1 for k in labels])
    arrays=dict(external_ids=external_ids,fold=folds)
    report=dict(target=.10,linked_groups=len(groups),folds=5,rows=len(labels),models={})
    endpoints={}
    for model,series in probabilities.items():
        runs=[]
        for seed,p in zip(SEEDS,series):
            score=p.max(axis=1)
            cutoffs=[]
            for fold in range(5):
                calibrate=(folds!=fold)&normal
                n=int(calibrate.sum())
                rank=min(n,int(np.ceil(.9*(n+1))))
                cutoffs.append(float(np.sort(score[calibrate])[rank-1]))
                assert not set(group_row[calibrate])&set(group_row[folds==fold])
            run=dict(seed=seed,cutoffs=cutoffs)
            for rule,flag in (("fixed",score>.5),("lot_calibrated",score>np.asarray(cutoffs)[folds])):
                identified=flag & (p.argmax(1)==truth)
                arrays[f"{model}_{seed}_{rule}"]=flag
                run[rule]=dict(normal_flags=float(flag[normal].mean()),defect_flags=float(flag[~normal].mean()),
                               identified=float(identified[~normal].mean()))
                if rule=="lot_calibrated":
                    for key,data in (("normal_flags",flag),("defect_flags",flag),("identified",identified)):
                        endpoints.setdefault((model,key),[]).append(data)
            runs.append(run)
        report["models"][model]=runs
    paired={}
    for key,mask in (("normal_flags",normal),("defect_flags",~normal),("identified",~normal)):
        diff=np.mean(endpoints["cnn",key],axis=0)-np.mean(endpoints["forest",key],axis=0)
        counts=np.bincount(group_row,weights=mask.astype(float))
        totals=np.bincount(group_row,weights=diff*mask)
        values=[]
        rng=np.random.default_rng(8849)
        for _ in range(2000):
            take=rng.integers(len(groups),size=len(groups))
            if counts[take].sum():values.append(100*totals[take].sum()/counts[take].sum())
        paired[key]=dict(pp=float(100*diff[mask].mean()),ci=np.percentile(values,[2.5,97.5]).tolist())
    report["paired_cnn_minus_forest"]=paired
    np.savez_compressed(out/"alarm_decisions.npz",**arrays)
    (out/"alarm_calibration.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__=="__main__":
    run()
