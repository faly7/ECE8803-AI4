import json
import time
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits

from .data import LABELS,ROOT,file_hash,load_study
from .expanded_splits import resize_to_52
from .model import features


def train():
    directory=ROOT/"results/expanded_forest"
    directory.mkdir(exist_ok=True)
    audit=json.loads((ROOT/"results/expanded_split_audit.json").read_text())
    configuration=dict(protocol_sha256=file_hash(ROOT/"protocol/EXPANSION_FOREST.md"),
                       dataset_sha256=audit["dataset_sha256"],split_sha256=audit["manifest_sha256"],
                       code_sha256=file_hash(__file__))
    complete=directory/"selection_complete.json"
    if complete.exists():
        saved=json.loads(complete.read_text())
        assert saved["configuration"]==configuration
        for row in saved["runs"]:
            assert file_hash(ROOT/f"model/expanded_feature_forest_{row['seed']}.joblib")==row["checkpoint_sha256"]
        return saved
    with np.load(ROOT/"protocol/expanded_splits.npz") as z:
        source_ids,target_ids=z["source_train"],z["train"]
    maps,y,_,_=load_study()
    source_x=features(maps[source_ids])
    with np.load(ROOT/"data/wm811k_full.npz") as z:
        target_x=features(resize_to_52(z["X"][target_ids]))
        target_labels=z["y"][target_ids]
    reports=[]
    with threadpool_limits(limits=1):
        for seed in range(8811,8821):
            record=directory/f"{seed}.json"
            checkpoint=ROOT/f"model/expanded_feature_forest_{seed}.joblib"
            if record.exists():
                saved=json.loads(record.read_text())
                assert saved["configuration"]==configuration and file_hash(checkpoint)==saved["checkpoint_sha256"]
                reports.append(saved)
                continue
            models=[];counts={}
            start=time.perf_counter()
            for index,label in enumerate(LABELS):
                eligible=(target_labels=="none")|(target_labels==label)
                x=np.vstack((source_x,target_x[eligible]))
                labels=np.r_[y[source_ids,index],(target_labels[eligible]==label).astype(np.uint8)]
                model=RandomForestClassifier(n_estimators=25,min_samples_leaf=1,class_weight="balanced",n_jobs=3,random_state=seed)
                model.fit(x,labels)
                assert list(model.classes_)==[0,1]
                models.append(model)
                counts[label]=dict(rows=len(labels),positives=int(labels.sum()))
            joblib.dump(models,checkpoint,compress=3)
            result=dict(seed=seed,configuration=configuration,label_training_counts=counts,
                        training_seconds=time.perf_counter()-start,checkpoint_sha256=file_hash(checkpoint))
            record.write_text(json.dumps(result,indent=2)+"\n")
            reports.append(result)
            print(f"Feature-forest seed {seed} complete in {result['training_seconds']:.1f} seconds",flush=True)
    result=dict(configuration=configuration,runs=reports)
    complete.write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    train()
