import json
from pathlib import Path
import numpy as np
import torch

from .data import ROOT,file_hash
from .expanded_study import ARMS,fit,load_training


SEEDS=(8816,8817,8818,8819,8820)


def train():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    directory=ROOT/"results/expanded_mps_repeat"
    directory.mkdir(exist_ok=True)
    audit=json.loads((ROOT/"results/expanded_split_audit.json").read_text())
    configuration=dict(protocol_sha256=file_hash(ROOT/"protocol/EXPANSION.md"),
                       acceleration_protocol_sha256=file_hash(ROOT/"protocol/EXPANSION_ACCELERATION.md"),
                       extension_protocol_sha256=file_hash(ROOT/"protocol/EXPANSION_MORE_SEEDS.md"),
                       split_sha256=audit["manifest_sha256"],dataset_sha256=audit["dataset_sha256"],
                       training_code_sha256=file_hash(ROOT/"wafer_review/expanded_study.py"),
                       runner_sha256=file_hash(Path(__file__)),
                       network_sha256=file_hash(ROOT/"wafer_review/image_model.py"),
                       torch=torch.__version__,numpy=np.__version__,threads=3,training_device="mps",
                       evaluation_device="cpu",hardware="Apple M2 Pro, 16 GB")
    complete=directory/"selection_complete.json"
    if complete.exists():
        result=json.loads(complete.read_text())
        assert result["configuration"]==configuration
        for run in result["runs"]:
            assert file_hash(ROOT/f"model/expanded_mps_repeat_{run['arm']}_{run['seed']}.npz")==run["checkpoint_sha256"]
        return result
    if not torch.backends.mps.is_available():
        raise RuntimeError("The additional training runs require Apple Metal.")
    data,_=load_training()
    data={key:value.to("mps") if isinstance(value,torch.Tensor) else value for key,value in data.items()}
    results=[]
    for arm in ARMS:
        for seed in SEEDS:
            results.append(fit(arm,seed,data,configuration,device="mps",study="expanded_mps_repeat"))
    result=dict(configuration=configuration,runs=[{k:r[k] for k in ("arm","seed","selected_epoch","checkpoint_sha256")} for r in results])
    complete.write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    train()
