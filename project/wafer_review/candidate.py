import json
from functools import lru_cache
import numpy as np
import torch

from .data import LABELS,ROOT,file_hash,validate_map
from .image_model import WaferCNN,inputs


def write_manifest():
    directory=ROOT/"results/expanded_mps"
    report=json.loads((directory/"evaluation.json").read_text())
    selected=report["plan"]["selected_arm"]
    comparison=report["paired"].get(selected+"_minus_baseline_10")
    if not comparison or not comparison["passes_predeclared_rule"]:
        raise ValueError("The selected method did not meet the adoption criterion.")
    confirmed=json.loads((ROOT/"results/adaptation/confirmation_complete.json").read_text())
    files=[]
    for seed in report["seeds"]:
        prefix="adaptation" if selected in confirmed["arms"] else ("expanded_mps" if seed<=8815 else "expanded_mps_repeat")
        path=ROOT/f"model/{prefix}_{selected}_{seed}.npz"
        files.append(dict(path=str(path.relative_to(ROOT)),sha256=file_hash(path)))
    from .expanded_splits import resize_to_52
    with np.load(ROOT/"protocol/expanded_splits.npz",allow_pickle=False) as split:
        test=split["test"]
    with np.load(ROOT/"data/wm811k_full.npz",allow_pickle=False) as dataset:
        names=dataset["y"][test];ids=dataset["idx"][test]
        chosen=[]
        for label in ("none",*LABELS):
            eligible=np.flatnonzero(names==label)
            chosen.append(eligible[np.argmin(ids[eligible])])
        chosen=np.asarray(chosen)
        examples=resize_to_52(dataset["X"][test[chosen]])
    example_file=ROOT/"data/adapted_examples.npz"
    example_names=["Benchmark · "+("normal" if label=="none" else str(label)) for label in names[chosen]]
    np.savez_compressed(example_file,maps=examples,names=np.asarray(example_names),labels=names[chosen],original_ids=ids[chosen])
    manifest=dict(method=selected,classes=list(LABELS),input_shape=[52,52],ensemble_size=len(files),models=files,
                  source_label_threshold=.5,operating_points=report["operating_points"][selected]["10"],
                  evaluation_sha256=file_hash(directory/"evaluation.json"),
                  selection_sha256=file_hash(directory/"evaluation_plan.json"),
                  examples=dict(path="data/adapted_examples.npz",sha256=file_hash(example_file),
                                selection="Lowest original test ID in each reference class."),
                  scope="Benchmark alarm targets calibrated on normal WM-811K maps. Evaluated on held-out lots.")
    (ROOT/"model/candidate_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return manifest


@lru_cache(maxsize=1)
def example_maps():
    manifest=json.loads((ROOT/"model/candidate_manifest.json").read_text())
    path=ROOT/manifest["examples"]["path"]
    if path.parent!=ROOT/"data" or file_hash(path)!=manifest["examples"]["sha256"]:
        raise ValueError("The benchmark examples failed their fingerprint check.")
    with np.load(path,allow_pickle=False) as source:
        return {str(name):image.copy() for name,image in zip(source["names"],source["maps"])}


@lru_cache(maxsize=1)
def load():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    manifest=json.loads((ROOT/"model/candidate_manifest.json").read_text())
    if tuple(manifest["classes"])!=LABELS or manifest["input_shape"]!=[52,52]:
        raise ValueError("The candidate schema differs from the expected inputs.")
    if len(manifest["models"])!=manifest["ensemble_size"] or len({row["path"] for row in manifest["models"]})!=manifest["ensemble_size"] or manifest["ensemble_size"]<1:
        raise ValueError("The ensemble manifest has inconsistent model entries.")
    models=[]
    for row in manifest["models"]:
        path=ROOT/row["path"]
        if path.parent!=ROOT/"model" or file_hash(path)!=row["sha256"]:
            raise ValueError("A candidate model failed its fingerprint check.")
        model=WaferCNN(True)
        with np.load(path,allow_pickle=False) as weights:
            model.load_state_dict({key:torch.from_numpy(weights[key]) for key in weights.files})
        models.append(model.eval())
    return tuple(models),manifest


# Average the ten models and flag the map when its top score is above the cutoff for the chosen alarm target.
def predict(values,alarm_target=10):
    image=validate_map(values)
    models,manifest=load()
    try:
        key=str(float(alarm_target)/100)
    except (TypeError,ValueError) as exc:
        raise ValueError("Choose an alarm target of 1, 5, 10 or 20 percent.") from exc
    if key not in manifest["operating_points"]:
        raise ValueError("Choose an alarm target of 1, 5, 10 or 20 percent.")
    x=inputs(image[None])
    with torch.inference_mode():
        scores=np.mean([model(x).sigmoid().numpy()[0] for model in models],axis=0,dtype=np.float64)
    cutoff=manifest["operating_points"][key]["cutoff"]
    return dict(method=manifest["method"],scores=dict(zip(LABELS,scores.tolist())),
                top_label=LABELS[int(scores.argmax())],top_score=float(scores.max()),
                flagged=bool(scores.max()>cutoff),cutoff=float(cutoff),alarm_target=float(alarm_target)/100,
                patterns=[label for label,p in zip(LABELS,scores) if p>manifest["source_label_threshold"]])


if __name__=="__main__":
    write_manifest()
