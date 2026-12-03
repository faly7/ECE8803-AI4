import hashlib
import json
from collections import Counter
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .data import ROOT, file_hash, load_study
from .followup import LotGroups


# Center sampling from 64 x 64 to the 52 x 52 model input.
def resize_to_52(images):
    index=np.floor((np.arange(52)+.5)*64/52).astype(int)
    return images[:,index][:,:,index]


# Hash of the pooled CNN input (tested and failed dies per 2 x 2 cell) over all 8 rotations and reflections.
def input_key(image):
    counts=np.stack([(image>0).reshape(26,2,26,2).sum((1,3)),
                     (image==2).reshape(26,2,26,2).sum((1,3))]).astype(np.uint8)
    rotations=[np.rot90(counts,k,axes=(1,2)) for k in range(4)]
    return min(hashlib.sha256(v.tobytes()).digest() for r in rotations for v in (r,r[:,:,::-1]))


def assign_folds(ids,labels,groups,seed):
    folds=np.full(len(ids),-1,dtype=np.int8)
    splitter=StratifiedGroupKFold(5,shuffle=True,random_state=seed)
    for fold,(_,part) in enumerate(splitter.split(ids,labels,groups)):
        folds[part]=fold
    assert (folds>=0).all()
    return folds


def run():
    audit=json.loads((ROOT/"results/expanded_data_audit.json").read_text())
    path=ROOT/"data/wm811k_full.npz"
    assert file_hash(path)==audit["prepared_sha256"]
    with np.load(path,allow_pickle=False) as source:
        images=resize_to_52(source["X"])
        labels,lots,raw_ids=(source[k] for k in ("y","lot","idx"))
    mixed,mixed_y,partitions,_=load_study()
    all_mixed=np.r_[partitions["train"],partitions["calibration"],partitions["policy"],partitions["test"]]
    mixed_keys={input_key(mixed[i]) for i in all_mixed}
    with np.load(ROOT/"results/composition_predictions.npz",allow_pickle=False) as previous:
        source_train=previous["train"]
    source_keys={input_key(mixed[i]) for i in source_train}
    source_val=partitions["calibration"]
    source_val=source_val[mixed_y[source_val].sum(1)<4]
    source_val=np.asarray([i for i in source_val if input_key(mixed[i]) not in source_keys])
    with np.load(ROOT/"data/wm811k_native.npz",allow_pickle=False) as native:
        np.testing.assert_array_equal(native["idx"],raw_ids)
    with np.load(ROOT/"results/followup_predictions.npz",allow_pickle=False) as previous:
        course_ids=set(previous["external_ids"])
    with np.load(ROOT/"data/wm811k_full.npz",allow_pickle=False) as source:
        known_lots=set(source["lot"][np.isin(raw_ids,list(course_ids))])
    linked=LotGroups(lots)
    canonical={}
    valid=np.isin(images,[0,1,2]).all((1,2))&(images>0).any((1,2))
    for i in np.flatnonzero(valid):
        canonical.setdefault(input_key(images[i]),[]).append(int(i))
    conflicting=cross_source=redundant=0
    candidates=[]
    # Maps with the same input link their lots, so one lot group never ends up in two partitions.
    for key,rows in canonical.items():
        for row in rows[1:]:
            linked.link(str(lots[rows[0]]),str(lots[row]))
        if len(set(labels[rows]))>1:
            conflicting+=len(rows)
            continue
        if key in mixed_keys:
            cross_source+=len(rows)
            continue
        candidates.append(rows[0])
        redundant+=len(rows)-1
    groups=np.asarray([linked.root(str(lot)) for lot in lots])
    old_groups={linked.root(str(lot)) for lot in known_lots}
    # Leave out every lot group that touches the course subset used for homework.
    keep=np.asarray([i for i in candidates if groups[i] not in old_groups],dtype=int)
    # Fold 0 is the new test set, fold 1 calibration; folds 2-4 are split again into train and validation.
    folds=assign_folds(keep,labels[keep],groups[keep],8850)
    test=keep[folds==0]
    calibration=keep[folds==1]
    pool=keep[folds>=2]
    inner=assign_folds(pool,labels[pool],groups[pool],8851)
    validation=pool[inner==0]
    train=pool[inner!=0]
    assigned=dict(train=train,validation=validation,calibration=calibration,test=test)
    for name,indices in assigned.items():
        assert set(labels[indices])==set(labels)
        for other,other_ids in assigned.items():
            if name!=other:
                assert not set(indices)&set(other_ids)
                assert not set(groups[indices])&set(groups[other_ids])
    assert not set(raw_ids[keep])&course_ids
    assert not set(source_train)&set(source_val)
    report=dict(full_labeled_rows=len(images),retained_representatives=len(keep),
                invalid_rows=int((~valid).sum()),conflicting_rows=conflicting,
                cross_source_rows=cross_source,redundant_rows=redundant,
                old_lots=len(known_lots),old_linked_components=len(old_groups),
                excluded_previously_seen_component_rows=len(candidates)-len(keep),
                remaining_lots=len(set(lots[keep])),remaining_linked_components=len(set(groups[keep])),
                source_training_rows=len(source_train),source_validation_rows=len(source_val),
                partitions={name:dict(rows=len(indices),lots=len(set(lots[indices])),groups=len(set(groups[indices])),
                                      class_counts=dict(Counter(labels[indices]))) for name,indices in assigned.items()},
                dataset_sha256=file_hash(path))
    manifest=ROOT/"protocol/expanded_splits.npz"
    np.savez_compressed(manifest,**assigned,groups=groups,source_train=source_train,
                        source_validation=source_val,retained=keep)
    report["manifest_sha256"]=file_hash(manifest)
    (ROOT/"results/expanded_split_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__=="__main__":
    run()
