import copy
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from .data import LABELS, ROOT, file_hash, load_study
from .expanded_splits import resize_to_52
from .image_model import WaferCNN, inputs


SEEDS=(8811,8812,8813,8814,8815)
ARMS=("baseline_10","source_long","combined_full","combined_observed")


def observed_targets(labels):
    target=np.zeros((len(labels),8),dtype=np.float32)
    mask=np.zeros_like(target)
    for i,label in enumerate(labels):
        if label=="none":
            mask[i]=1
        else:
            column=LABELS.index(str(label))
            target[i,column]=1
            mask[i,column]=1
    return torch.from_numpy(target),torch.from_numpy(mask)


def masked_loss(logits,targets,mask):
    per_label=F.binary_cross_entropy_with_logits(logits,targets,reduction="none")
    return ((per_label*mask).sum(1)/mask.sum(1)).mean()


def load_training():
    split_audit=json.loads((ROOT/"results/expanded_split_audit.json").read_text())
    assert file_hash(ROOT/"protocol/expanded_splits.npz")==split_audit["manifest_sha256"]
    assert file_hash(ROOT/"data/wm811k_full.npz")==split_audit["dataset_sha256"]
    with np.load(ROOT/"protocol/expanded_splits.npz",allow_pickle=False) as z:
        split=dict(z)
    mixed,labels,original,_=load_study()
    assert not set(split["source_train"]) & set(original["test"])
    assert not set(split["source_validation"]) & set(original["test"])
    training=dict(source_x=inputs(mixed[split["source_train"]]),
                  source_y=torch.from_numpy(labels[split["source_train"]].astype(np.float32)),
                  source_validation_x=inputs(mixed[split["source_validation"]]),
                  source_validation_y=torch.from_numpy(labels[split["source_validation"]].astype(np.float32)))
    with np.load(ROOT/"data/wm811k_full.npz",allow_pickle=False) as z:
        full=z["X"]
        target_names=z["y"][split["train"]]
        validation_names=z["y"][split["validation"]]
        training["target_x"]=inputs(resize_to_52(full[split["train"]]))
        validation=inputs(resize_to_52(full[split["validation"]]))
    training["target_y"],training["target_mask"]=observed_targets(target_names)
    validation_y,validation_mask=observed_targets(validation_names)
    normal=validation_names=="none"
    training["target_validation_normal"]=validation[normal]
    training["target_validation_defect"]=validation[~normal]
    training["target_validation_y"]=validation_y[~normal]
    training["target_validation_mask"]=validation_mask[~normal]
    training["target_pools"]=[np.flatnonzero(target_names==name) for name in ("none",*LABELS)]
    assert all(len(pool)>0 for pool in training["target_pools"])
    return training,split_audit


def validation_loss(model,data):
    model.eval()
    totals=[]
    groups=((data["source_validation_x"],data["source_validation_y"],None),
            (data["target_validation_normal"],None,None),
            (data["target_validation_defect"],data["target_validation_y"],data["target_validation_mask"]))
    with torch.inference_mode():
        for x,y,mask in groups:
            total=0.0
            for start in range(0,len(x),256):
                logits=model(x[start:start+256])
                target=torch.zeros_like(logits) if y is None else y[start:start+256]
                known=torch.ones_like(logits) if mask is None else mask[start:start+256]
                total+=float(masked_loss(logits,target,known))*len(logits)
            totals.append(total/len(x))
    return float(np.mean(totals)),totals


def draw_target(pools,count,rng):
    normal=rng.choice(pools[0],count//2,replace=True)
    categories=rng.integers(1,9,size=count-len(normal))
    defective=np.empty(len(categories),dtype=np.int64)
    for category in range(1,9):
        where=np.flatnonzero(categories==category)
        defective[where]=rng.choice(pools[category],len(where),replace=True)
    return np.r_[normal,defective]


def fit(arm,seed,data,configuration,device="cpu",study="expanded"):
    directory=ROOT/"results"/study
    directory.mkdir(exist_ok=True)
    checkpoint=ROOT/f"model/{study}_{arm}_{seed}.npz"
    record=directory/f"{arm}_{seed}.json"
    if record.exists():
        previous=json.loads(record.read_text())
        if previous["configuration"]==configuration and file_hash(checkpoint)==previous["checkpoint_sha256"]:
            return previous
        raise ValueError("Existing run has a different configuration or checkpoint.")
    torch.manual_seed(seed)
    model=WaferCNN(True).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
    order_rng=torch.Generator().manual_seed(seed)
    target_rng=np.random.default_rng(seed+31000)
    source_count=len(data["source_x"])
    baseline=arm=="baseline_10"
    maximum=10 if baseline else 50
    best_loss=float("inf")
    best_epoch=0
    best_state=None
    history=[]
    seen=np.zeros(len(data["target_x"]),dtype=np.int32)
    start_time=time.perf_counter()
    for epoch in range(1,maximum+1):
        model.train()
        source_order=torch.randperm(source_count,generator=order_rng)
        if baseline:
            epoch_x=data["source_x"]
            epoch_y=data["source_y"]
            epoch_mask=torch.ones_like(epoch_y)
            order=source_order
        else:
            if arm=="source_long":
                other=torch.randperm(source_count,generator=order_rng)
                epoch_x=torch.cat((data["source_x"][source_order],data["source_x"][other]))
                epoch_y=torch.cat((data["source_y"][source_order],data["source_y"][other]))
                epoch_mask=torch.ones_like(epoch_y)
            else:
                target_indices=draw_target(data["target_pools"],source_count,target_rng)
                np.add.at(seen,target_indices,1)
                epoch_x=torch.cat((data["source_x"][source_order],data["target_x"][target_indices]))
                epoch_y=torch.cat((data["source_y"][source_order],data["target_y"][target_indices]))
                target_mask=data["target_mask"][target_indices] if arm=="combined_observed" else torch.ones_like(data["target_y"][target_indices])
                epoch_mask=torch.cat((torch.ones_like(data["source_y"]),target_mask))
            order=torch.randperm(len(epoch_x),generator=order_rng)
        total=0.0
        for batch in order.split(128):
            optimizer.zero_grad(set_to_none=True)
            logits=model(epoch_x[batch])
            loss=masked_loss(logits,epoch_y[batch],epoch_mask[batch]) if arm=="combined_observed" else F.binary_cross_entropy_with_logits(logits,epoch_y[batch])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss.")
            loss.backward()
            optimizer.step()
            total+=float(loss.detach())*len(batch)
        value,components=validation_loss(model,data)
        selected=baseline or value<best_loss
        if selected:
            best_epoch=epoch
            best_loss=value
            best_state=copy.deepcopy(model.state_dict())
        elapsed=time.perf_counter()-start_time
        history.append(dict(epoch=epoch,training_loss=total/len(order),validation_loss=value,
                            validation_components=components,selected=selected,elapsed_seconds=elapsed))
        progress=dict(arm=arm,seed=seed,epoch=epoch,best_epoch=best_epoch,
                      validation_loss=value,best_loss=best_loss,elapsed_seconds=elapsed)
        (directory/"progress.json").write_text(json.dumps(progress,indent=2)+"\n")
        print(f"{arm} seed {seed} epoch {epoch}: validation={value:.5f}, best={best_epoch}, seconds={elapsed:.1f}",flush=True)
        if not baseline and epoch>=10 and epoch-best_epoch>=8:
            break
    assert best_state is not None
    np.savez_compressed(checkpoint,**{key:value.cpu().numpy() for key,value in best_state.items()})
    result=dict(arm=arm,seed=seed,configuration=configuration,selected_epoch=best_epoch,
                completed_epochs=epoch,best_validation_loss=best_loss,training_seconds=elapsed,
                target_unique_rows_seen=int(np.count_nonzero(seen)),target_draws=int(seen.sum()),
                source_rows=source_count,checkpoint_sha256=file_hash(checkpoint),history=history)
    record.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result


def train():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    data,audit=load_training()
    configuration=dict(protocol_sha256=file_hash(ROOT/"protocol/EXPANSION.md"),
                       split_sha256=audit["manifest_sha256"],dataset_sha256=audit["dataset_sha256"],
                       training_code_sha256=file_hash(Path(__file__)),network_sha256=file_hash(ROOT/"wafer_review/image_model.py"),
                       torch=torch.__version__,numpy=np.__version__,threads=3)
    results=[]
    for arm in ARMS:
        for seed in SEEDS:
            results.append(fit(arm,seed,data,configuration))
    selected=dict(configuration=configuration,runs=[{k:r[k] for k in ("arm","seed","selected_epoch","checkpoint_sha256")} for r in results])
    (ROOT/"results/expanded/selection_complete.json").write_text(json.dumps(selected,indent=2)+"\n")
    return selected


if __name__=="__main__":
    train()
