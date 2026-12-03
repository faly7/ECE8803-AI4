import json
import time
import joblib
import numpy as np
import torch
from sklearn.metrics import f1_score

from .data import LABELS,ROOT,file_hash,load_study
from .expanded_splits import resize_to_52
from .expanded_study import ARMS,SEEDS as INITIAL_SEEDS
from .expanded_repeat import SEEDS as ADDITIONAL_SEEDS
from .image_model import WaferCNN,inputs
from .study import accepted_at_quota,classification,impact
from .model import features


def save_predictions(arrays,report,directory):
    methods=(*report["arms"],"feature_forest")
    metadata={key:value for key,value in arrays.items() if not any(key.startswith(method+"_") for method in methods)}
    groups={"metadata":metadata}
    groups.update({method:{key:value for key,value in arrays.items() if key.startswith(method+"_")} for method in methods})
    manifest={}
    for name,values in groups.items():
        path=directory/f"predictions_{name}.npz"
        np.savez_compressed(path,**values)
        manifest[name]=dict(filename=path.name,sha256=file_hash(path),arrays=len(values))
    (directory/"prediction_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return manifest


def load_predictions(directory=None):
    directory=directory or ROOT/"results/expanded_mps"
    manifest=json.loads((directory/"prediction_manifest.json").read_text())
    arrays={}
    for row in manifest.values():
        path=directory/row["filename"]
        assert path.parent==directory and file_hash(path)==row["sha256"]
        with np.load(path,allow_pickle=False) as z:
            assert not set(z.files)&set(arrays)
            arrays.update({key:z[key] for key in z.files})
    return arrays


def study_for_seed(study,seed):
    return "expanded_mps_repeat" if study=="expanded_mps" and seed in ADDITIONAL_SEEDS else study


def load_checkpoint(arm,seed,study="expanded"):
    model=WaferCNN(True)
    path=ROOT/f"model/{study_for_seed(study,seed)}_{arm}_{seed}.npz"
    with np.load(path,allow_pickle=False) as weights:
        model.load_state_dict({key:torch.from_numpy(weights[key]) for key in weights.files})
    return model.eval()


def predict(model,x):
    with torch.inference_mode():
        return np.concatenate([model(batch).sigmoid().cpu().numpy() for batch in x.split(256)])


def source_metrics(p,truth,ids):
    predicted=(p>.5).astype(np.uint8)
    four=truth.sum(1)==4
    confidence=np.maximum(p,1-p).min(1)
    return dict(four=classification(truth[four],predicted[four]),
                other=classification(truth[~four],predicted[~four]),
                review=impact(truth,predicted,accepted_at_quota(confidence,ids,.2)))


def external_events(p,truth,cutoff):
    flag=p.max(1)>cutoff
    named=truth>=0
    correct=p.argmax(1)==truth
    annotated=(p[np.arange(len(p)),np.maximum(truth,0)]>cutoff)&named
    return dict(flag=flag,identified=flag&correct,top1=correct,annotated=annotated)


def external_metrics(p,truth,cutoff):
    event=external_events(p,truth,cutoff)
    named=truth>=0
    predicted=np.where(event["flag"],p.argmax(1),-1)
    return dict(rows=len(p),normal=int((~named).sum()),defective=int(named.sum()),cutoff=float(cutoff),
                normal_flags=float(event["flag"][~named].mean()),
                defective_flags=float(event["flag"][named].mean()),
                identified=float(event["identified"][named].mean()),
                total_flags=float(event["flag"].mean()),
                top1_given_defect=float(event["top1"][named].mean()),
                annotated_pattern_recall=float(event["annotated"][named].mean()),
                annotation_agreement=float((predicted==truth).mean()),
                macro_f1=float(f1_score(truth,predicted,labels=np.arange(-1,8),average="macro",zero_division=0)),
                false_alarms_per_1000=float(1000*np.sum(event["flag"]&~named)/len(p)),
                escaped_defective_per_1000=float(1000*np.sum(~event["flag"]&named)/len(p)),
                by_class={name:dict(support=int(np.sum(truth==j)),
                                   identified=float(event["identified"][truth==j].mean()) if np.any(truth==j) else None,
                                   annotated_recall=float(event["annotated"][truth==j].mean()) if np.any(truth==j) else None,
                                   flagged=float(event["flag"][truth==j].mean()) if np.any(truth==j) else None)
                          for j,name in enumerate(LABELS)})


# Cutoff at order statistic ceil((1 - target)(n + 1)) of the normal calibration maps; flags use a strict ">".
def calibrated_cutoff(p,truth,target=.1):
    values=np.sort(p[truth<0].max(1))
    rank=min(len(values),int(np.ceil((1-target)*(len(values)+1))))
    return float(values[rank-1])


# Percentile bootstrap over linked lot groups, applied to seed-averaged paired differences.
def paired_lot_interval(delta,eligible,groups):
    _,codes=np.unique(groups,return_inverse=True)
    count=np.bincount(codes,weights=eligible.astype(float))
    totals=np.bincount(codes,weights=delta*eligible)
    rng=np.random.default_rng(8852)
    draws=[]
    for _ in range(2000):
        take=rng.integers(len(count),size=len(count))
        if count[take].sum():
            draws.append(100*totals[take].sum()/count[take].sum())
    return dict(pp=float(100*totals.sum()/count.sum()),ci=np.percentile(draws,[2.5,97.5]).tolist())


def compare_arms(left,right,arrays,report,source_truth,test_truth,groups):
    effects={key:[] for key in ("identified","normal_flags","defective_flags","four","other")}
    four=source_truth.sum(1)==4
    for seed in report["seeds"]:
        a=arrays[f"{left}_{seed}_test"]
        b=arrays[f"{right}_{seed}_test"]
        ae=external_events(a,test_truth,report["runs"][left][str(seed)]["test_calibrated"]["cutoff"])
        be=external_events(b,test_truth,report["runs"][right][str(seed)]["test_calibrated"]["cutoff"])
        effects["identified"].append(ae["identified"].astype(float)-be["identified"])
        for name in ("normal_flags","defective_flags"):
            effects[name].append(ae["flag"].astype(float)-be["flag"])
        ac=(arrays[f"{left}_{seed}_source"]>.5)==source_truth
        bc=(arrays[f"{right}_{seed}_source"]>.5)==source_truth
        delta=ac.all(1).astype(float)-bc.all(1)
        effects["four"].append(delta[four])
        effects["other"].append(delta[~four])
    result={}
    for key,eligible in (("identified",test_truth>=0),("normal_flags",test_truth<0),("defective_flags",test_truth>=0)):
        result[key]=paired_lot_interval(np.mean(effects[key],axis=0),eligible,groups)
    result["source_four_pp"]=float(100*np.mean(effects["four"]))
    result["source_other_pp"]=float(100*np.mean(effects["other"]))
    if right=="baseline_10":
        result["passes_predeclared_rule"]=bool(result["identified"]["pp"]>=5 and result["identified"]["ci"][0]>0
            and result["normal_flags"]["ci"][1]<=2 and result["source_four_pp"]>=-2 and result["source_other_pp"]>=-2)
    return result


def feature_baseline(arrays,split,seeds):
    maps,_,_,_=load_study()
    feature_x={"source":features(maps[arrays["source_ids"]])}
    with np.load(ROOT/"data/wm811k_full.npz") as z:
        full=z["X"]
        for name in ("calibration","test"):
            feature_x[name]=features(resize_to_52(full[split[name]]))
        positions=np.searchsorted(z["idx"],arrays["legacy_ids"])
        feature_x["legacy"]=features(resize_to_52(full[positions]))
    del full,maps
    results={}
    for seed in seeds:
        models=joblib.load(ROOT/f"model/expanded_feature_forest_{seed}.joblib")
        scores={name:np.column_stack([model.predict_proba(x)[:,1] for model in models]) for name,x in feature_x.items()}
        for name,p in scores.items():
            arrays[f"feature_forest_{seed}_{name}"]=p
        cut=calibrated_cutoff(scores["calibration"],arrays["calibration_truth"])
        results[str(seed)]=dict(source=source_metrics(scores["source"],arrays["source_truth"],arrays["source_ids"]),
            test_fixed=external_metrics(scores["test"],arrays["test_truth"],.5),
            test_calibrated=external_metrics(scores["test"],arrays["test_truth"],cut),
            legacy_fixed=external_metrics(scores["legacy"],arrays["legacy_truth"],.5))
    ensembles={}
    for size in (5,10):
        scores={name:np.mean([arrays[f"feature_forest_{seed}_{name}"] for seed in seeds[:size]],axis=0)
                for name in feature_x}
        for name,p in scores.items():
            arrays[f"feature_forest_ensemble_{size}_{name}"]=p
        cut=calibrated_cutoff(scores["calibration"],arrays["calibration_truth"])
        ensembles[str(size)]=dict(source=source_metrics(scores["source"],arrays["source_truth"],arrays["source_ids"]),
            test_fixed=external_metrics(scores["test"],arrays["test_truth"],.5),
            test_calibrated=external_metrics(scores["test"],arrays["test_truth"],cut),
            legacy_fixed=external_metrics(scores["legacy"],arrays["legacy_truth"],.5))
    return dict(runs=results,ensembles=ensembles)


def ensemble_contrast(left,right,left_cut,right_cut,arrays):
    truth=arrays["test_truth"]
    a=external_events(left["test"],truth,left_cut)
    b=external_events(right["test"],truth,right_cut)
    result={}
    for name,event,eligible in (("identified","identified",truth>=0),("normal_flags","flag",truth<0)):
        difference=a[event].astype(float)-b[event].astype(float)
        result[name]=paired_lot_interval(difference,eligible,arrays["test_groups"])
        result[name]["count_change"]=int(difference[eligible].sum())
    source_truth=arrays["source_truth"]
    four=source_truth.sum(1)==4
    difference=np.all((left["source"]>.5)==source_truth,1).astype(int)-np.all((right["source"]>.5)==source_truth,1)
    result["source_four_correct_change"]=int(difference[four].sum())
    result["source_other_correct_change"]=int(difference[~four].sum())
    return result


def secondary_details(report,arrays):
    selected=report["plan"]["selected_arm"]
    selected_scores={key:arrays[f"{selected}_ensemble_10_{key}"] for key in ("source","test")}
    selected_cut=report["ensembles"][selected]["10"]["test_calibrated"]["cutoff"]
    result={}
    for name,arm,size,record in (("candidate_vs_feature_forest","feature_forest",10,report["feature_baseline"]["ensembles"]["10"]),
                                 ("ten_vs_five",selected,5,report["ensembles"][selected]["5"])):
        reference={key:arrays[f"{arm}_ensemble_{size}_{key}"] for key in ("source","test")}
        result[name]=ensemble_contrast(selected_scores,reference,selected_cut,record["test_calibrated"]["cutoff"],arrays)
    report["secondary_ensemble_contrasts"]=result
    for arm in report["arms"]:
        for size in (5,10):
            p=arrays[f"{arm}_ensemble_{size}_test"]
            cut=report["ensembles"][arm][str(size)]["test_calibrated"]["cutoff"]
            report["ensembles"][arm][str(size)]["test_calibrated"]=external_metrics(p,arrays["test_truth"],cut)
    return result


def evaluate(study="expanded_mps"):
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    directory=ROOT/"results"/study
    seeds=(*INITIAL_SEEDS,*ADDITIONAL_SEEDS) if study=="expanded_mps" else INITIAL_SEEDS
    selections={study:json.loads((directory/"selection_complete.json").read_text())}
    if study=="expanded_mps":
        selections["expanded_mps_repeat"]=json.loads((ROOT/"results/expanded_mps_repeat/selection_complete.json").read_text())
    refinement=json.loads((ROOT/"results/adaptation/confirmation_complete.json").read_text())
    forest=json.loads((ROOT/"results/expanded_forest/selection_complete.json").read_text())
    assert len(forest["runs"])==10
    for run in forest["runs"]:
        assert file_hash(ROOT/f"model/expanded_feature_forest_{run['seed']}.joblib")==run["checkpoint_sha256"]
    refined_arms=tuple(refinement["arms"])
    arms=(*ARMS,*refined_arms)
    arm_study={arm:study for arm in ARMS}
    arm_study.update({arm:"adaptation" for arm in refined_arms})
    assert all(len(selection["runs"])==20 for selection in selections.values())
    selection=selections[study]
    assert file_hash(ROOT/"data/wm811k_full.npz")==selection["configuration"]["dataset_sha256"]
    assert file_hash(ROOT/"protocol/expanded_splits.npz")==selection["configuration"]["split_sha256"]
    for key in ("dataset_sha256","split_sha256"):
        assert forest["configuration"][key]==selection["configuration"][key]
    for other in selections.values():
        for key in ("protocol_sha256","split_sha256","dataset_sha256","training_code_sha256","network_sha256"):
            assert other["configuration"][key]==selection["configuration"][key]
    validation={}
    for arm in arms:
        runs=[json.loads((ROOT/"results"/study_for_seed(arm_study[arm],seed)/f"{arm}_{seed}.json").read_text()) for seed in seeds]
        for run in runs:
            prefix=study_for_seed(arm_study[arm],run["seed"])
            assert file_hash(ROOT/f"model/{prefix}_{arm}_{run['seed']}.npz")==run["checkpoint_sha256"]
            expected=refinement["configuration"] if arm in refined_arms else selections[prefix]["configuration"]
            assert run["configuration"]==expected
            for key in ("split_sha256","dataset_sha256","network_sha256"):
                assert expected[key]==selection["configuration"][key]
        validation[arm]=float(np.mean([r["selected_validation"]["balanced_loss"] if arm in refined_arms
                                      else r["best_validation_loss"] for r in runs]))
    plan=dict(study=study,training_device=selection["configuration"].get("training_device","cpu"),
              evaluation_device="cpu",validation_means=validation,selection_rule="Validation identification subject to source preservation",
              primary_protocol_sha256=file_hash(ROOT/"protocol/EXPANSION.md"),
              ensemble_protocol_sha256=file_hash(ROOT/"protocol/EXPANSION_ENSEMBLES.md"),
              selection_protocol_sha256=file_hash(ROOT/"protocol/EXPANSION_SELECTION.md"),
              more_seeds_protocol_sha256=file_hash(ROOT/"protocol/EXPANSION_MORE_SEEDS.md"),
              refinement_protocol_sha256=file_hash(ROOT/"protocol/OVERNIGHT_REFINEMENT.md"),
              operating_points_protocol_sha256=file_hash(ROOT/"protocol/EXPANSION_OPERATING_POINTS.md"),
              selected_before_new_test_scoring=True)
    with np.load(ROOT/"protocol/expanded_splits.npz",allow_pickle=False) as z:
        split=dict(z)
    with np.load(ROOT/"results/composition_predictions.npz",allow_pickle=False) as z:
        source_ids,source_truth,legacy_ids=z["assessment"],z["truth"],z["external_ids"]
        legacy_names=z["external_labels"]
    mixed,mixed_labels,old_split,_=load_study()
    assert not set(source_ids)&set(old_split["test"])
    x_source=inputs(mixed[source_ids])
    x_source_validation=inputs(mixed[split["source_validation"]])
    source_validation_truth=mixed_labels[split["source_validation"]]
    with np.load(ROOT/"data/wm811k_full.npz",allow_pickle=False) as z:
        all_images=z["X"];names=z["y"];ids=z["idx"]
        legacy_positions=np.searchsorted(ids,legacy_ids)
        np.testing.assert_array_equal(ids[legacy_positions],legacy_ids)
        np.testing.assert_array_equal(names[legacy_positions],legacy_names)
        x_calibration=inputs(resize_to_52(all_images[split["calibration"]]))
        x_validation=inputs(resize_to_52(all_images[split["validation"]]))
        x_test=inputs(resize_to_52(all_images[split["test"]]))
        x_legacy=inputs(resize_to_52(all_images[legacy_positions]))
        calibration_ids=ids[split["calibration"]]
        test_ids=ids[split["test"]]
    del all_images,mixed
    names_to_codes=lambda values:np.asarray([LABELS.index(str(value)) if value!="none" else -1 for value in values])
    cal_truth=names_to_codes(names[split["calibration"]])
    test_truth=names_to_codes(names[split["test"]])
    legacy_truth=names_to_codes(legacy_names)
    validation_truth=names_to_codes(names[split["validation"]])
    with np.load(ROOT/"results/image_predictions.npz",allow_pickle=False) as reference:
        for seed in INITIAL_SEEDS[:3]:
            model=load_checkpoint("baseline_10",seed)
            for x,old_key in ((x_source,f"{seed}_spatial_development"),(x_legacy,f"{seed}_spatial_external")):
                p=predict(model,x)
                np.testing.assert_allclose(p,reference[old_key],rtol=1e-4,atol=1e-6)
                np.testing.assert_array_equal(p>.5,reference[old_key]>.5)
    arrays=dict(source_ids=source_ids,source_truth=source_truth,calibration_ids=calibration_ids,
                calibration_truth=cal_truth,test_ids=test_ids,test_truth=test_truth,
                test_groups=split["groups"][split["test"]],legacy_ids=legacy_ids,legacy_truth=legacy_truth,
                validation_truth=validation_truth,source_validation_truth=source_validation_truth)
    validation_scores={}
    for arm in arms:
        rows=[]
        for seed in seeds:
            model=load_checkpoint(arm,seed,arm_study[arm])
            vp=predict(model,x_validation)
            sp=predict(model,x_source_validation)
            arrays[f"{arm}_{seed}_validation"]=vp
            arrays[f"{arm}_{seed}_source_validation"]=sp
            cutoff=calibrated_cutoff(vp,validation_truth)
            rows.append(dict(seed=seed,identified=external_metrics(vp,validation_truth,cutoff)["identified"],
                             source_exact=float(np.all((sp>.5)==source_validation_truth,axis=1).mean()),
                             validation_cutoff=cutoff))
        validation_scores[arm]=dict(runs=rows,identified=float(np.mean([r["identified"] for r in rows])),
                                   source_exact=float(np.mean([r["source_exact"] for r in rows])))
    # The candidate arm is chosen from validation data only, before any test prediction is made.
    minimum=validation_scores["baseline_10"]["source_exact"]-.02
    eligible=[arm for arm in arms if validation_scores[arm]["source_exact"]>=minimum]
    candidate=min(eligible,key=lambda arm:(-validation_scores[arm]["identified"],validation[arm],arms.index(arm)))
    plan.update(selected_arm=candidate,validation_selection=validation_scores,eligible_arms=eligible)
    (directory/"evaluation_plan.json").write_text(json.dumps(plan,indent=2)+"\n")
    report=dict(plan=plan,runs={},ensembles={},arms=list(arms),refinement_screening=refinement["screening"],seeds=list(seeds),target_test_rows=len(test_ids),
                target_test_groups=len(set(arrays["test_groups"])),legacy_cpu_baseline_seed_predictions_reproduced=3)
    for arm in arms:
        runs={}
        for seed in seeds:
            model=load_checkpoint(arm,seed,arm_study[arm])
            start=time.perf_counter()
            source_p=predict(model,x_source)
            calibration_p=predict(model,x_calibration)
            test_p=predict(model,x_test)
            legacy_p=predict(model,x_legacy)
            elapsed=time.perf_counter()-start
            for key,values in (("source",source_p),("calibration",calibration_p),("test",test_p),("legacy",legacy_p)):
                arrays[f"{arm}_{seed}_{key}"]=values
            cutoff=calibrated_cutoff(calibration_p,cal_truth)
            training=json.loads((ROOT/"results"/study_for_seed(arm_study[arm],seed)/f"{arm}_{seed}.json").read_text())
            runs[str(seed)]=dict(source=source_metrics(source_p,source_truth,source_ids),
                test_fixed=external_metrics(test_p,test_truth,.5),
                test_calibrated=external_metrics(test_p,test_truth,cutoff),
                legacy_fixed=external_metrics(legacy_p,legacy_truth,.5),
                selected_epoch=training["selected_epoch"],completed_epochs=training["completed_epochs"],
                training_seconds=training["training_seconds"],inference_seconds=elapsed)
        report["runs"][arm]=runs
        report["ensembles"][arm]={}
        for size in sorted({len(INITIAL_SEEDS),len(seeds)}):
            ensemble={}
            for cohort in ("source","calibration","test","legacy"):
                ensemble[cohort]=np.mean([arrays[f"{arm}_{seed}_{cohort}"] for seed in seeds[:size]],axis=0,dtype=np.float64)
                arrays[f"{arm}_ensemble_{size}_{cohort}"]=ensemble[cohort]
            cutoff=calibrated_cutoff(ensemble["calibration"],cal_truth)
            report["ensembles"][arm][str(size)]=dict(source=source_metrics(ensemble["source"],source_truth,source_ids),
                test_fixed=external_metrics(ensemble["test"],test_truth,.5),
                test_calibrated=external_metrics(ensemble["test"],test_truth,cutoff),
                legacy_fixed=external_metrics(ensemble["legacy"],legacy_truth,.5))
    report["paired"]={}
    for left,right in (("source_long","baseline_10"),("combined_full","baseline_10"),("combined_full","source_long"),
                       ("combined_observed","combined_full"),("combined_observed","baseline_10")):
        report["paired"][f"{left}_minus_{right}"]=compare_arms(left,right,arrays,report,source_truth,test_truth,arrays["test_groups"])
    for arm in refined_arms:
        for reference in ("baseline_10","combined_observed"):
            report["paired"][f"{arm}_minus_{reference}"]=compare_arms(arm,reference,arrays,report,source_truth,test_truth,arrays["test_groups"])
    if "ranked50" in refined_arms and "observed50" in refined_arms:
        report["paired"]["ranked50_minus_observed50"]=compare_arms("ranked50","observed50",arrays,report,source_truth,test_truth,arrays["test_groups"])
    report["operating_points"]={}
    for arm in dict.fromkeys(("baseline_10",candidate)):
        report["operating_points"][arm]={}
        for size in (5,10):
            calibration=arrays[f"{arm}_ensemble_{size}_calibration"]
            test=arrays[f"{arm}_ensemble_{size}_test"]
            report["operating_points"][arm][str(size)]={
                str(target):external_metrics(test,test_truth,calibrated_cutoff(calibration,cal_truth,target))
                for target in (.01,.05,.1,.2)}
    del x_source,x_source_validation,x_validation,x_test,x_calibration,x_legacy
    report["feature_baseline"]=feature_baseline(arrays,split,seeds)
    secondary_details(report,arrays)
    report["prediction_storage"]=save_predictions(arrays,report,directory)
    (directory/"evaluation.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


if __name__=="__main__":
    evaluate()
