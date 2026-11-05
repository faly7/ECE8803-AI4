import copy
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from .data import ROOT,file_hash
from .expanded_evaluate import calibrated_cutoff,load_checkpoint,predict,study_for_seed
from .expanded_study import draw_target,load_training,validation_loss


STRATEGIES={
    "observed50":(.5,"observed"),
    "observed75":(.75,"observed"),
    "observed875":(.875,"observed"),
    "ranked50":(.5,"ranked"),
    "ranked75":(.75,"ranked"),
}
SCREEN_SEEDS=(8811,8812,8813)
CONFIRM_SEEDS=(8814,8815,8816,8817,8818,8819,8820)


def adaptation_loss(logits,targets,named_target,recipe):
    full=F.binary_cross_entropy_with_logits(logits,targets,reduction="none").mean(1)
    label=targets.argmax(1)
    positive=F.softplus(-logits.gather(1,label[:,None]).squeeze(1))
    if recipe=="ranked":
        positive=.5*(positive+F.cross_entropy(logits,label,reduction="none")/3)
    return torch.where(named_target,positive,full).mean()


def validation(model,data):
    balanced,components=validation_loss(model,data)
    source=predict(model,data["source_validation_x"])
    normal=predict(model,data["target_validation_normal"])
    defective=predict(model,data["target_validation_defect"])
    labels=data["target_validation_y"].argmax(1).cpu().numpy()
    all_p=np.vstack((normal,defective))
    truth=np.r_[np.full(len(normal),-1),labels]
    cutoff=calibrated_cutoff(all_p,truth)
    source_truth=data["source_validation_y"].cpu().numpy()
    return dict(source_exact=float(np.all((source>.5)==source_truth,1).mean()),
                identified=float(((defective.max(1)>cutoff)&(defective.argmax(1)==labels)).mean()),
                normal_flags=float((normal.max(1)>cutoff).mean()),cutoff=cutoff,
                balanced_loss=balanced,loss_components=components)


def quality(metrics,source_floor):
    return (metrics["source_exact"]>=source_floor,metrics["identified"],-metrics["balanced_loss"])


def fit(strategy,seed,data,configuration):
    folder=ROOT/"results/adaptation"
    record=folder/f"{strategy}_{seed}.json"
    checkpoint=ROOT/f"model/adaptation_{strategy}_{seed}.npz"
    if record.exists():
        previous=json.loads(record.read_text())
        assert previous["configuration"]==configuration
        assert file_hash(checkpoint)==previous["checkpoint_sha256"]
        return previous
    share,recipe=STRATEGIES[strategy]
    torch.manual_seed(seed)
    model=load_checkpoint("baseline_10",seed,"expanded_mps").to("mps")
    initial=validation(model,data)
    source_floor=initial["source_exact"]-.02
    best_metrics=initial
    best_epoch=0
    best_state=copy.deepcopy(model.state_dict())
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001)
    order_rng=torch.Generator().manual_seed(seed+45000)
    target_rng=np.random.default_rng(seed+45000)
    count=len(data["source_x"])
    source_draws=int(round(2*count*share))
    target_draws=2*count-source_draws
    history=[]
    seen=np.zeros(len(data["target_x"]),dtype=np.int32)
    start=time.perf_counter()
    for epoch in range(1,51):
        model.train()
        source_order=torch.randperm(count,generator=order_rng)
        extra=torch.randint(count,(source_draws-count,),generator=order_rng)
        source_indices=torch.cat((source_order,extra))
        target_indices=draw_target(data["target_pools"],target_draws,target_rng)
        np.add.at(seen,target_indices,1)
        epoch_x=torch.cat((data["source_x"][source_indices],data["target_x"][target_indices]))
        epoch_y=torch.cat((data["source_y"][source_indices],data["target_y"][target_indices]))
        named=torch.cat((torch.zeros(source_draws,dtype=torch.bool,device="mps"),
                         data["target_y"][target_indices].sum(1)>0))
        order=torch.randperm(len(epoch_x),generator=order_rng)
        total=0.0
        for batch in order.split(128):
            optimizer.zero_grad(set_to_none=True)
            loss=adaptation_loss(model(epoch_x[batch]),epoch_y[batch],named[batch],recipe)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite adaptation loss.")
            loss.backward()
            optimizer.step()
            total+=float(loss.detach())*len(batch)
        metrics=validation(model,data)
        eligible=metrics["source_exact"]>=source_floor
        selected=quality(metrics,source_floor)>quality(best_metrics,source_floor)
        if selected:
            best_metrics=metrics
            best_epoch=epoch
            best_state=copy.deepcopy(model.state_dict())
        elapsed=time.perf_counter()-start
        history.append(dict(epoch=epoch,training_loss=total/len(order),validation=metrics,
                            source_eligible=eligible,selected=selected,elapsed_seconds=elapsed))
        progress=dict(strategy=strategy,seed=seed,epoch=epoch,best_epoch=best_epoch,
                      source_exact=metrics["source_exact"],source_floor=source_floor,
                      identified=metrics["identified"],best_identified=best_metrics["identified"],
                      elapsed_seconds=elapsed)
        (folder/"progress.json").write_text(json.dumps(progress,indent=2)+"\n")
        print(f"{strategy} seed {seed} epoch {epoch}: source={metrics['source_exact']:.4f}, identified={metrics['identified']:.4f}, best={best_epoch}",flush=True)
        if epoch>=10 and epoch-best_epoch>=8:
            break
    np.savez_compressed(checkpoint,**{key:value.cpu().numpy() for key,value in best_state.items()})
    baseline_prefix=study_for_seed("expanded_mps",seed)
    result=dict(strategy=strategy,seed=seed,configuration=configuration,source_share=share,loss_recipe=recipe,
                source_examples_per_epoch=source_draws,target_examples_per_epoch=target_draws,
                initial=initial,selected_validation=best_metrics,source_floor=source_floor,
                selected_epoch=best_epoch,completed_epochs=epoch,training_seconds=elapsed,
                target_unique_rows_seen=int(np.count_nonzero(seen)),history=history,
                initial_checkpoint_sha256=file_hash(ROOT/f"model/{baseline_prefix}_baseline_10_{seed}.npz"),
                checkpoint_sha256=file_hash(checkpoint))
    record.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result


def run():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    folder=ROOT/"results/adaptation"
    folder.mkdir(exist_ok=True)
    audit=json.loads((ROOT/"results/expanded_split_audit.json").read_text())
    configuration=dict(protocol_sha256=file_hash(ROOT/"protocol/OVERNIGHT_REFINEMENT.md"),
                       split_sha256=audit["manifest_sha256"],dataset_sha256=audit["dataset_sha256"],
                       training_code_sha256=file_hash(Path(__file__)),
                       network_sha256=file_hash(ROOT/"wafer_review/image_model.py"),
                       torch=torch.__version__,numpy=np.__version__,device="mps",threads=3)
    final=folder/"confirmation_complete.json"
    if final.exists():
        result=json.loads(final.read_text())
        assert result["configuration"]==configuration
        for item in result["runs"]:
            assert file_hash(ROOT/f"model/adaptation_{item['strategy']}_{item['seed']}.npz")==item["checkpoint_sha256"]
        return result
    if not torch.backends.mps.is_available():
        raise RuntimeError("The refinement requires Apple Metal.")
    data,_=load_training()
    data={key:value.to("mps") if isinstance(value,torch.Tensor) else value for key,value in data.items()}
    screening={}
    records={}
    for strategy in STRATEGIES:
        rows=[fit(strategy,seed,data,configuration) for seed in SCREEN_SEEDS]
        records[strategy]=rows
        screening[strategy]=dict(identified=float(np.mean([row["selected_validation"]["identified"] for row in rows])),
                                initial_identified=float(np.mean([row["initial"]["identified"] for row in rows])),
                                source_exact=float(np.mean([row["selected_validation"]["source_exact"] for row in rows])),
                                balanced_loss=float(np.mean([row["selected_validation"]["balanced_loss"] for row in rows])))
    chosen=[]
    for recipe in ("observed","ranked"):
        choices=[name for name,(_,kind) in STRATEGIES.items() if kind==recipe
                 and screening[name]["identified"]-screening[name]["initial_identified"]>=.05]
        if choices:
            chosen.append(min(choices,key=lambda name:(-screening[name]["identified"],screening[name]["balanced_loss"],list(STRATEGIES).index(name))))
    (folder/"screening.json").write_text(json.dumps(dict(screening=screening,confirmed_strategies=chosen),indent=2)+"\n")
    for strategy in chosen:
        records[strategy].extend(fit(strategy,seed,data,configuration) for seed in CONFIRM_SEEDS)
    result=dict(configuration=configuration,screening=screening,arms=chosen,
                seeds=list((*SCREEN_SEEDS,*CONFIRM_SEEDS)),
                runs=[{key:row[key] for key in ("strategy","seed","selected_epoch","checkpoint_sha256")}
                      for strategy in chosen for row in records[strategy]])
    final.write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    run()
