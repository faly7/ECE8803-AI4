import json
import numpy as np
import torch
from .data import ROOT, file_hash, load_study
from .image_model import inputs
from .visual_explanations import load_model


def verify():
    torch.set_num_threads(3)
    out = ROOT/"results"
    metadata = json.loads((out/"visual_evidence.json").read_text())
    assert metadata["checkpoint_sha256"]==file_hash(ROOT/"model/cnn_spatial_8811.npz")
    maps,_,_,_ = load_study()
    model = load_model()
    with np.load(out/"visual_evidence_arrays.npz",allow_pickle=False) as source:
        arrays = dict(source)
    np.testing.assert_array_equal(arrays["rows"],metadata["mixed_rows"])
    target_labels = arrays["targets"]
    finite_differences = 0
    edits_checked = 0
    for i,row in enumerate(arrays["rows"]):
        image = maps[row]
        with torch.no_grad():
            p = model(inputs(image[None])).sigmoid().numpy()[0]
        np.testing.assert_allclose(p,arrays["probabilities"][i],rtol=1e-5,atol=1e-7)
        changes = []
        for region in range(64):
            grid_row,grid_col = divmod(region,8)
            r = slice(int(np.ceil(grid_row*52/8)),int(np.ceil((grid_row+1)*52/8)))
            c = slice(int(np.ceil(grid_col*52/8)),int(np.ceil((grid_col+1)*52/8)))
            modified = image.copy()
            modified[r,c] = np.where(modified[r,c]==2,1,modified[r,c])
            assert np.count_nonzero(modified!=image)==arrays["removed_failures"][i,region]
            changes.append(modified)
        with torch.no_grad():
            scores = model(inputs(np.stack(changes))).sigmoid().numpy()
        np.testing.assert_allclose(scores,arrays["occluded_probabilities"][i],rtol=1e-5,atol=1e-7)
        np.testing.assert_allclose(100*(p[None]-scores),arrays["probability_drop_pp"][i],rtol=1e-5,atol=1e-5)
        edits_checked += len(changes)
        for j,label in enumerate(target_labels):
            gradient = arrays["gradients"][i,j]
            position = np.unravel_index(np.abs(gradient).argmax(),gradient.shape)
            evaluated = []
            for delta in (-.001,.001):
                def perturb(module,args,value):
                    output = value.clone()
                    output[(0,*position)] += delta
                    return output
                handle = model.encoder.register_forward_hook(perturb)
                try:
                    with torch.no_grad():
                        evaluated.append(float(model(inputs(image[None]))[0,label]))
                finally:
                    handle.remove()
            numeric = (evaluated[1]-evaluated[0])/.002
            np.testing.assert_allclose(numeric,gradient[position],rtol=.015,atol=.003)
            finite_differences += 1
            expected = np.maximum(np.einsum("c,chw->hw",gradient.mean((1,2)),
                                           arrays["final_activations"][i]),0)
            np.testing.assert_allclose(expected,arrays["cam_raw"][i,j],rtol=1e-5,atol=1e-7)
    assert np.isfinite(arrays["probability_drop_pp"]).all()
    selected_region=int(arrays["probability_drop_pp"][1,:,target_labels[0]].argmin())
    with torch.no_grad():
        edited_score=model(inputs(arrays["edited_case_5044"][None])).sigmoid().numpy()[0]
    np.testing.assert_allclose(edited_score,arrays["occluded_probabilities"][1,selected_region],rtol=1e-5,atol=1e-6)
    assert np.all(np.asarray(metadata["head_randomization_mean_absolute_change"])>0)
    return dict(occluded_maps_recomputed=edits_checked,gradients_checked_by_finite_difference=finite_differences,
                actual_checkpoint_digest_verified=True,external_case_ids=[r["original_id"] for r in metadata["external_examples"]])


if __name__=="__main__":
    verify()
