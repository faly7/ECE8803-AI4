import io
import json
import pickle
import numpy as np
import pytest
import torch

from wafer_review.data import ROOT,file_hash
from wafer_review.expanded_splits import input_key
from wafer_review.expanded_study import observed_targets,masked_loss,draw_target
from wafer_review.image_model import inputs
from wafer_review.legacy_wafer import LegacyArray,LegacyDtype,WaferDataUnpickler
from wafer_review.adaptation import adaptation_loss
from wafer_review.expanded_evaluate import external_metrics


def test_legacy_numeric_arrays_and_rejected_constructor():
    for order in ("C","F"):
        original=np.array([[0,1,2],[2,1,0]],dtype=np.uint8,order=order)
        state=list(original.__reduce_ex__(2)[2])
        dtype=LegacyDtype(original.dtype.str)
        dtype.__setstate__(original.dtype.__reduce__()[2])
        state[2]=dtype
        decoded=LegacyArray()
        decoded.__setstate__(tuple(state))
        np.testing.assert_array_equal(decoded.values(),original)
    reader=WaferDataUnpickler(io.BytesIO(b""))
    with pytest.raises(pickle.UnpicklingError):
        reader.find_class("builtins","eval")


def test_missing_annotations_produce_no_negative_gradient():
    logits=torch.zeros((2,8),requires_grad=True)
    y,mask=observed_targets(np.asarray(["Scratch","none"]))
    masked_loss(logits,y,mask).backward()
    assert torch.count_nonzero(logits.grad[0])==1 and logits.grad[0,6]<0
    assert torch.all(logits.grad[1]>0)
    pools=[np.asarray([i]) for i in range(9)]
    sample=draw_target(pools,100,np.random.default_rng(2))
    assert np.sum(sample==0)==50


def test_actual_model_input_aliases_are_grouped():
    image=np.ones((52,52),dtype=np.uint8)
    image[0,0]=2
    changed=image.copy()
    changed[0,0]=1
    changed[1,1]=2
    np.testing.assert_array_equal(inputs(np.stack((image,changed)))[0].numpy(),
                                  inputs(np.stack((image,changed)))[1].numpy())
    assert input_key(image)==input_key(changed)==input_key(np.fliplr(np.rot90(image)))


def test_new_lot_partitions_and_data_identity():
    audit=json.loads((ROOT/"results/expanded_split_audit.json").read_text())
    assert file_hash(ROOT/"data/wm811k_full.npz")==audit["dataset_sha256"]
    assert file_hash(ROOT/"protocol/expanded_splits.npz")==audit["manifest_sha256"]
    with np.load(ROOT/"protocol/expanded_splits.npz") as z:
        splits={k:z[k] for k in ("train","validation","calibration","test")}
        groups=z["groups"]
    with np.load(ROOT/"data/wm811k_full.npz") as z:
        ids,lots=z["idx"],z["lot"]
    with np.load(ROOT/"results/followup_predictions.npz") as z:
        prior_lots=set(lots[np.searchsorted(ids,z["external_ids"])])
    assert len(prior_lots)==1618
    for name,rows in splits.items():
        assert not set(lots[rows])&prior_lots
        for other,other_rows in splits.items():
            if other!=name:
                assert not set(groups[rows])&set(groups[other_rows])


def test_ranked_loss_and_operating_point_denominators():
    x=torch.zeros((3,8),requires_grad=True)
    y=torch.zeros((3,8));y[0,1]=1;y[1,6]=1
    named=torch.tensor([False,True,False])
    loss=adaptation_loss(x,y,named,"ranked")
    loss.backward()
    assert abs(float(loss.detach())-np.log(2))<1e-6
    assert x.grad[1,6]<0 and torch.all(x.grad[1,torch.arange(8)!=6]>0)
    p=np.zeros((3,8));p[0,0]=.7;p[1,0]=.8;p[1,1]=.6;p[2,7]=.55
    metrics=external_metrics(p,np.array([0,1,-1]),.6)
    assert metrics["normal_flags"]==0 and metrics["defective_flags"]==1 and metrics["identified"]==.5
