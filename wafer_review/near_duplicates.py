import json
from collections import defaultdict
import numpy as np
from .composition import SEEDS
from .data import ROOT, load_study


def search(training, evaluation, training_ids, tolerance=8):
    best = [(tolerance+1,-1,-1)]*len(evaluation)
    queries=evaluation.reshape(len(evaluation),-1)
    for transform in range(8):
        view=np.rot90(training,transform%4,axes=(1,2))
        if transform>=4:view=view[:,:,::-1]
        rows=np.ascontiguousarray(view).reshape(len(view),-1)
        candidates=[set() for _ in queries]
        for offset in range(tolerance+1):
            blocks=np.ascontiguousarray(rows[:,offset::tolerance+1])
            buckets=defaultdict(list)
            for j,block in enumerate(blocks):
                buckets[block.tobytes()].append(j)
            for j,block in enumerate(queries[:,offset::tolerance+1]):
                candidates[j].update(buckets.get(block.tobytes(),()))
        for i,peers in enumerate(candidates):
            if not peers:continue
            ix=np.fromiter(peers,dtype=int)
            distances=np.count_nonzero(rows[ix]!=queries[i],axis=1)
            good=np.flatnonzero(distances<=tolerance)
            if len(good):
                j=good[np.lexsort((training_ids[ix[good]],distances[good]))[0]]
                best[i]=min(best[i],(int(distances[j]),int(training_ids[ix[j]]),transform))
    return np.asarray(best)


def run():
    out=ROOT/"results"
    images,_,_,_=load_study()
    with np.load(out/"composition_predictions.npz",allow_pickle=False) as src:
        train,assessment,truth=src["train"],src["assessment"],src["truth"]
        identity=[src[f"{seed}_original_development"] for seed in SEEDS]
    records=search(images[train],images[assessment],train)
    distance,source,transform=records.T
    assert (distance!=0).all()
    flagged=source>=0
    four=truth.sum(1)==4
    group=four & ~flagged
    report=dict(tolerance_changed_cells=8,tested_cells_per_grid=2704,training=len(train),
                assessment=len(assessment),flagged=int(flagged.sum()),flagged_four=int((flagged & four).sum()),
                four_remaining=int(group.sum()),four_accuracy_excluding_neighbors={})
    if group.any():
        series={"original":identity}
        neural=out/"image_predictions.npz"
        if neural.exists():
            with np.load(neural,allow_pickle=False) as src:
                series["spatial_cnn"]=[src[f"{s}_spatial_development"] for s in SEEDS]
        for k,scores in series.items():
            report["four_accuracy_excluding_neighbors"][k]=float(np.mean([np.all((p[group]>.5)==truth[group],axis=1).mean() for p in scores]))
    np.savez_compressed(out/"near_duplicates.npz",assessment=assessment,distance_capped_at_9=distance,
                        closest_qualifying_training_id=source,transform=transform)
    (out/"near_duplicates.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__=="__main__":
    run()
