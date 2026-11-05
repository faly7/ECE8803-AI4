import json
import numpy as np
import torch
from .data import LABELS,ROOT,file_hash,load_study
from .expanded_evaluate import load_checkpoint,predict,load_predictions
from .expanded_splits import resize_to_52
from .image_model import inputs


def threshold(p,truth):
    values=p[truth<0].max(1)
    index=min(len(values),int(np.ceil(.9*(len(values)+1))))-1
    return float(np.partition(values,index)[index])


def check_metrics(source,test,calibration,arrays,record):
    truth=arrays["source_truth"]
    correct=np.all((source>.5)==truth,1)
    four=truth.sum(1)==4
    assert int(correct[four].sum())==record["source"]["four"]["correct"]
    assert int(correct[~four].sum())==record["source"]["other"]["correct"]
    named=arrays["test_truth"]>=0
    for name,cutoff in (("test_fixed",.5),("test_calibrated",threshold(calibration,arrays["calibration_truth"]))):
        reference=record[name]
        assert cutoff==reference["cutoff"]
        flagged=test.max(1)>cutoff
        identified=flagged & (test.argmax(1)==arrays["test_truth"])
        np.testing.assert_allclose([flagged[~named].mean(),flagged[named].mean(),identified[named].mean()],
            [reference["normal_flags"],reference["defective_flags"],reference["identified"]],rtol=0,atol=1e-12)
        assert reference["normal"]==int((~named).sum()) and reference["defective"]==int(named.sum())
    confidence=np.maximum(source,1-source).min(1)
    order=sorted(range(len(source)),key=lambda i:(-confidence[i],arrays["source_ids"][i]))
    keep=order[:len(order)-round(.2*len(order))]
    missed=np.any(truth[keep]>(source[keep]>.5),1).sum()
    assert np.isclose(missed/len(source)*1000,record["source"]["review"]["misses_per_1000"])


def verify():
    directory=ROOT/"results/expanded_mps"
    report=json.loads((directory/"evaluation.json").read_text())
    arrays=load_predictions(directory)
    with np.load(ROOT/"protocol/expanded_splits.npz",allow_pickle=False) as z:
        split=dict(z)
    with np.load(ROOT/"data/wm811k_full.npz",allow_pickle=False) as z:
        ids=z["idx"];labels=z["y"]
        np.testing.assert_array_equal(arrays["test_ids"],ids[split["test"]])
        np.testing.assert_array_equal(arrays["calibration_ids"],ids[split["calibration"]])
        truth=np.asarray([LABELS.index(str(x)) if x!="none" else -1 for x in labels[split["test"]]])
    np.testing.assert_array_equal(truth,arrays["test_truth"])
    np.testing.assert_array_equal(arrays["test_groups"],split["groups"][split["test"]])
    assert not set(split["groups"][split["test"]])&set(split["groups"][split["train"]])
    seeds=report["seeds"];arms=report["arms"]
    validation={}
    for arm in arms:
        rows=[]
        for seed in seeds:
            key=f"{arm}_{seed}_"
            check_metrics(arrays[key+"source"],arrays[key+"test"],arrays[key+"calibration"],arrays,report["runs"][arm][str(seed)])
            p=arrays[key+"validation"]
            cut=threshold(p,arrays["validation_truth"])
            named=arrays["validation_truth"]>=0
            identified=((p.max(1)>cut)&(p.argmax(1)==arrays["validation_truth"]))[named].mean()
            source_exact=np.all((arrays[key+"source_validation"]>.5)==arrays["source_validation_truth"],1).mean()
            rows.append((identified,source_exact))
        validation[arm]=np.mean(rows,0)
        for size in (5,10):
            for cohort in ("source","test","calibration","legacy"):
                average=sum(arrays[f"{arm}_{seed}_{cohort}"].astype(np.float64) for seed in seeds[:size])/size
                np.testing.assert_allclose(average,arrays[f"{arm}_ensemble_{size}_{cohort}"],rtol=0,atol=1e-15)
            check_metrics(arrays[f"{arm}_ensemble_{size}_source"],arrays[f"{arm}_ensemble_{size}_test"],
                          arrays[f"{arm}_ensemble_{size}_calibration"],arrays,report["ensembles"][arm][str(size)])
    eligible=[arm for arm in arms if validation[arm][1]>=validation["baseline_10"][1]-.02]
    selected=min(eligible,key=lambda arm:(-validation[arm][0],report["plan"]["validation_means"][arm],arms.index(arm)))
    assert selected==report["plan"]["selected_arm"] and eligible==report["plan"]["eligible_arms"]
    for seed in seeds:
        prefix=f"feature_forest_{seed}_"
        check_metrics(arrays[prefix+"source"],arrays[prefix+"test"],arrays[prefix+"calibration"],
                      arrays,report["feature_baseline"]["runs"][str(seed)])
    for size in (5,10):
        for cohort in ("source","test","calibration","legacy"):
            average=sum(arrays[f"feature_forest_{seed}_{cohort}"] for seed in seeds[:size])/size
            np.testing.assert_allclose(average,arrays[f"feature_forest_ensemble_{size}_{cohort}"],rtol=0,atol=1e-15)
        check_metrics(arrays[f"feature_forest_ensemble_{size}_source"],arrays[f"feature_forest_ensemble_{size}_test"],
                      arrays[f"feature_forest_ensemble_{size}_calibration"],arrays,report["feature_baseline"]["ensembles"][str(size)])
    _,groups=np.unique(arrays["test_groups"],return_inverse=True)
    for comparison,results in report["paired"].items():
        left,right=comparison.split("_minus_")
        four=arrays["source_truth"].sum(1)==4
        changes=[]
        for seed in seeds:
            a=np.all((arrays[f"{left}_{seed}_source"]>.5)==arrays["source_truth"],1)
            b=np.all((arrays[f"{right}_{seed}_source"]>.5)==arrays["source_truth"],1)
            changes.append(a.astype(float)-b)
        change=np.mean(changes,0)
        np.testing.assert_allclose([100*change[four].mean(),100*change[~four].mean()],
                                  [results["source_four_pp"],results["source_other_pp"]])
        for endpoint in ("identified","normal_flags","defective_flags"):
            effects=[]
            for seed in seeds:
                a,b=(arrays[f"{arm}_{seed}_test"] for arm in (left,right))
                ca,cb=(report["runs"][arm][str(seed)]["test_calibrated"]["cutoff"] for arm in (left,right))
                aa=a.max(1)>ca;bb=b.max(1)>cb
                if endpoint=="identified":
                    aa=aa&(a.argmax(1)==truth);bb=bb&(b.argmax(1)==truth)
                effects.append(aa.astype(float)-bb.astype(float))
            delta=np.mean(effects,0)
            included=truth<0 if endpoint=="normal_flags" else truth>=0
            count=np.bincount(groups,weights=included.astype(float))
            totals=np.bincount(groups,weights=delta*included)
            rng=np.random.default_rng(8852)
            boot=[]
            for _ in range(2000):
                sample=rng.choice(len(count),len(count),replace=True)
                if count[sample].sum():boot.append(100*sum(totals[sample])/sum(count[sample]))
            np.testing.assert_allclose(np.percentile(boot,[2.5,97.5]),results[endpoint]["ci"],rtol=0,atol=1e-9)
            assert np.isclose(100*delta[included].mean(),results[endpoint]["pp"])
        if right=="baseline_10":
            passed=results["identified"]["pp"]>=5 and results["identified"]["ci"][0]>0 and results["normal_flags"]["ci"][1]<=2 and results["source_four_pp"]>=-2 and results["source_other_pp"]>=-2
            assert passed==results["passes_predeclared_rule"]
    selected=report["plan"]["selected_arm"]
    for name,arm,size,reference in (("candidate_vs_feature_forest","feature_forest",10,report["feature_baseline"]["ensembles"]["10"]),
                                   ("ten_vs_five",selected,5,report["ensembles"][selected]["5"])):
        a=arrays[f"{selected}_ensemble_10_test"];b=arrays[f"{arm}_ensemble_{size}_test"]
        ca=report["ensembles"][selected]["10"]["test_calibrated"]["cutoff"];cb=reference["test_calibrated"]["cutoff"]
        for key,mask in (("identified",truth>=0),("normal_flags",truth<0)):
            aa=a.max(1)>ca;bb=b.max(1)>cb
            if key=="identified":
                aa&=a.argmax(1)==truth;bb&=b.argmax(1)==truth
            expected=int(aa[mask].sum()-bb[mask].sum())
            result=report["secondary_ensemble_contrasts"][name][key]
            assert result["count_change"]==expected
            assert np.isclose(result["pp"],100*expected/mask.sum())
            count=np.bincount(groups,weights=mask.astype(float))
            totals=np.bincount(groups,weights=(aa.astype(float)-bb)*mask)
            rng=np.random.default_rng(8852)
            boot=[]
            for _ in range(2000):
                sample=rng.choice(len(count),len(count),replace=True)
                if count[sample].sum():boot.append(100*sum(totals[sample])/sum(count[sample]))
            np.testing.assert_allclose(np.percentile(boot,[2.5,97.5]),result["ci"],rtol=0,atol=1e-9)
        source_truth=arrays["source_truth"]
        four=source_truth.sum(1)==4
        left=np.all((arrays[f"{selected}_ensemble_10_source"]>.5)==source_truth,1)
        right=np.all((arrays[f"{arm}_ensemble_{size}_source"]>.5)==source_truth,1)
        for subset,mask in (("four",four),("other",~four)):
            assert int(left[mask].sum()-right[mask].sum())==report["secondary_ensemble_contrasts"][name][f"source_{subset}_correct_change"]
    for arm,sizes in report["operating_points"].items():
        for size,points in sizes.items():
            p=arrays[f"{arm}_ensemble_{size}_test"]
            calibration=arrays[f"{arm}_ensemble_{size}_calibration"]
            values=np.sort(calibration[arrays["calibration_truth"]<0].max(1))
            for target,row in points.items():
                index=min(len(values),int(np.ceil((1-float(target))*(len(values)+1))))-1
                assert values[index]==row["cutoff"]
                assert np.isclose((p.max(1)>row["cutoff"]).mean(),row["total_flags"])
                for j,label in enumerate(LABELS):
                    mask=truth==j
                    item=row["by_class"][label]
                    assert item["support"]==int(mask.sum())
                    np.testing.assert_allclose([((p.argmax(1)==j)&(p.max(1)>row["cutoff"]))[mask].mean(),
                                               (p[mask,j]>row["cutoff"]).mean(),(p.max(1)>row["cutoff"])[mask].mean()],
                                              [item["identified"],item["annotated_recall"],item["flagged"]],rtol=0,atol=1e-12)
    torch.set_num_threads(3)
    refinement=json.loads((ROOT/"results/adaptation/confirmation_complete.json").read_text())
    study="adaptation" if selected in refinement["arms"] else "expanded_mps"
    model=load_checkpoint(selected,8811,study)
    with np.load(ROOT/"data/wm811k_full.npz",allow_pickle=False) as z:
        images=resize_to_52(z["X"][split["test"]])
    scores=predict(model,inputs(images))
    np.testing.assert_array_equal(scores,arrays[f"{selected}_8811_test"])
    checked=dict(seed_runs=(len(arms)+1)*len(seeds),ensembles=(len(arms)+1)*2,paired_contrasts=len(report["paired"]),
                 selected_arm=selected,checkpoint_reload_rows=len(images),new_test_rows=len(truth),
                 new_test_groups=len(np.unique(groups)),dataset_sha256=file_hash(ROOT/"data/wm811k_full.npz"))
    (directory/"verification.json").write_text(json.dumps(checked,indent=2)+"\n")
    return checked


if __name__=="__main__":
    verify()
