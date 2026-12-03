import copy
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
import torch
from torch import nn

from .data import LABELS, ROOT, file_hash, load_study
from .followup import transfer_data
from .image_model import WaferCNN, inputs
from .plates import CMAP, INK, figure_style, write


def load_model():
    model = WaferCNN(True)
    with np.load(ROOT/"model/cnn_spatial_8811.npz", allow_pickle=False) as weights:
        model.load_state_dict({key: torch.from_numpy(weights[key]) for key in weights.files})
    return model.eval()


def trace(model, image):
    layers = []
    with torch.inference_mode():
        x = inputs(image[None])
        probability = model(x).sigmoid().numpy()[0]
        for index, layer in enumerate(model.encoder):
            x = layer(x)
            if index in (2, 6, 10):
                layers.append(x[0].numpy().copy())
    return probability, layers


def gradcam(model, image, targets):
    captured = []
    handle = model.encoder.register_forward_hook(lambda module, args, value: captured.append(value))
    try:
        logits = model(inputs(image[None]))
        activation = captured[0]
        maps = []
        gradients = []
        for target in targets:
            gradient = torch.autograd.grad(logits[0, target], activation, retain_graph=True)[0]
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights*activation).sum(dim=1))[0]
            maps.append(cam.detach().numpy())
            gradients.append(gradient[0].detach().numpy())
        return np.stack(maps), activation[0].detach().numpy(), np.stack(gradients)
    finally:
        handle.remove()


def occlusion(model, image):
    row, column = np.indices(image.shape)
    region = (row*8//52)*8 + column*8//52
    changes = np.repeat(image[None], 64, axis=0)
    removed = np.zeros(64, dtype=int)
    for cell in range(64):
        selected = (region==cell) & (image==2)
        removed[cell] = selected.sum()
        changes[cell, selected] = 1
    np.testing.assert_array_equal(changes>0, np.broadcast_to(image>0, changes.shape))
    assert np.all((changes==2) <= (image[None]==2))
    with torch.inference_mode():
        original = model(inputs(image[None])).sigmoid().numpy()[0]
        altered = model(inputs(changes)).sigmoid().numpy()
    return original, altered, removed, changes


def show_map(ax, image, title):
    ax.imshow(image, cmap=CMAP, vmin=0, vmax=2, interpolation="nearest")
    ax.set_title(title, fontsize=10, color=INK, pad=5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def normalize(maps):
    peaks = maps.max(axis=(-2, -1), keepdims=True)
    return np.divide(maps, peaks, out=np.zeros_like(maps), where=peaks>0)


def render():
    figure_style()
    torch.set_num_threads(3)
    out = ROOT/"results"
    model = load_model()
    maps, _, _, _ = load_study()
    with np.load(out/"composition_predictions.npz", allow_pickle=False) as archive:
        train = archive["train"]
        assessment = archive["assessment"]
        external_ids = archive["external_ids"]
        external_truth = archive["external_labels"]
        forest = archive["8811_original_external"]
    with np.load(out/"image_predictions.npz", allow_pickle=False) as archive:
        dev_p = archive["8811_spatial_development"]
        ext_p = archive["8811_spatial_external"]
    selected = json.loads((out/"activation_sources.json").read_text())
    rows = [item["row"] for item in selected]
    targets = [LABELS.index("Center"), LABELS.index("Scratch")]
    probabilities = []
    layers = []
    cams = []
    layer_values = []
    derivatives = []
    intervention = []
    removed = []
    for row in rows:
        p, stage = trace(model, maps[row])
        np.testing.assert_allclose(p, dev_p[assessment==row][0], rtol=1e-4, atol=1e-6)
        cam, activation, gradient = gradcam(model, maps[row], targets)
        base, changed, counts, _ = occlusion(model, maps[row])
        np.testing.assert_allclose(base, p, rtol=1e-5, atol=1e-7)
        probabilities.append(p)
        layers.append(stage)
        cams.append(cam)
        layer_values.append(activation)
        derivatives.append(gradient)
        intervention.append(changed)
        removed.append(counts)
    probabilities = np.stack(probabilities)
    cams = np.stack(cams)
    intervention = np.stack(intervention)
    drops = 100*(probabilities[:,None,:]-intervention)
    arrays = dict(rows=np.asarray(rows), targets=np.asarray(targets), probabilities=probabilities,
                  cam_raw=cams, cam_normalized=normalize(cams), final_activations=np.stack(layer_values),
                  gradients=np.stack(derivatives), occluded_probabilities=intervention,
                  probability_drop_pp=drops, removed_failures=np.stack(removed))
    for i, stages in enumerate(layers):
        for j, values in enumerate(stages):
            arrays[f"case_{i}_stage_{j}"] = values

    bank = layers[0][0]
    fig = plt.figure(figsize=(10.8,4.3), layout="constrained")
    layout = fig.add_gridspec(3,6,width_ratios=(1.3,.12,1,1,1,1))
    original = fig.add_subplot(layout[:,0])
    show_map(original,maps[rows[0]],f"Input {rows[0]}")
    axes = []
    for index in range(12):
        ax = fig.add_subplot(layout[index//4,index%4+2])
        color = ax.imshow(bank[index],cmap="viridis",vmin=0,vmax=bank.max(),interpolation="nearest")
        ax.set_title(f"Filter {index+1}",fontsize=9,pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
        axes.append(ax)
    fig.colorbar(color,ax=axes,shrink=.8,pad=.02,label="Activation · shared scale")
    write(fig,"filter_bank.png")

    fig,axes = plt.subplots(2,3,figsize=(9.2,4.6),layout="constrained")
    for i,row in enumerate(rows):
        show_map(axes[i,0],maps[row],f"Input {row}")
        for j,label in enumerate(targets):
            color = axes[i,j+1].imshow(normalize(cams[i,j]),cmap="viridis",vmin=0,vmax=1,interpolation="nearest")
            axes[i,j+1].set_title(f"{LABELS[label]} · score {100*probabilities[i,label]:.1f}%",fontsize=10)
            axes[i,j+1].set_xticks([])
            axes[i,j+1].set_yticks([])
    fig.colorbar(color,ax=axes[:,1:],shrink=.83,pad=.02,label="Relative Grad-CAM · each map / its peak")
    write(fig,"class_evidence.png")

    limit = max(1,float(np.max(np.abs(drops[:,:,targets]))))
    fig,axes = plt.subplots(2,3,figsize=(9.2,4.6),layout="constrained")
    for i,row in enumerate(rows):
        show_map(axes[i,0],maps[row],f"Input {row}")
        for j,label in enumerate(targets):
            values = drops[i,:,label].reshape(8,8)
            color = axes[i,j+1].imshow(values,cmap="RdBu_r",norm=TwoSlopeNorm(0,-limit,limit),interpolation="nearest")
            axes[i,j+1].set_title(f"{LABELS[label]} score decrease",fontsize=10)
            axes[i,j+1].set_xticks([])
            axes[i,j+1].set_yticks([])
    fig.colorbar(color,ax=axes[:,1:],shrink=.83,pad=.02,label="Original − edited score (percentage points)")
    write(fig,"occlusion_sensitivity.png")
    chosen = int(drops[1,:,targets[0]].argmin())
    region_row,region_col = divmod(chosen,8)
    bounds = np.ceil(np.arange(9)*52/8).astype(int)
    edited = maps[rows[1]].copy()
    region = (slice(bounds[region_row],bounds[region_row+1]),slice(bounds[region_col],bounds[region_col+1]))
    edited[region] = np.where(edited[region]==2,1,edited[region])
    fig,axes = plt.subplots(1,3,figsize=(10.2,3.5),layout="constrained",gridspec_kw={"width_ratios":[1,1,1.22]})
    for ax,image,title in zip(axes[:2],(maps[rows[1]],edited),
                             (f"Original map {rows[1]}",f"{removed[1][chosen]} failures set to passing")):
        show_map(ax,image,title)
        ax.add_patch(Rectangle((bounds[region_col]-.5,bounds[region_row]-.5),
                               bounds[region_col+1]-bounds[region_col],bounds[region_row+1]-bounds[region_row],
                               fill=False,edgecolor="#B39051",lw=2))
    order=np.arange(8)
    axes[2].scatter(probabilities[1]*100,order-.10,label="Original",color=INK,s=24,zorder=3)
    axes[2].scatter(intervention[1,chosen]*100,order+.10,label="Edited",color="#B39051",s=24,zorder=3)
    axes[2].set(yticks=order,yticklabels=LABELS,xlim=(-4,104),xticks=[0,50,100],xlabel="Pattern score (%)")
    axes[2].invert_yaxis()
    axes[2].axvline(50,color="#8E9CA5",ls=":",lw=1)
    axes[2].grid(axis="y",alpha=.15)
    axes[2].legend(frameon=False,loc="lower right",fontsize=8)
    arrays["edited_case_5044"] = edited
    arrays["edited_case_5044_region"] = np.asarray([region_row,region_col])
    write(fig,"input_intervention.png")

    with torch.random.fork_rng():
        torch.manual_seed(9911)
        randomized = copy.deepcopy(model)
        for layer in randomized.head:
            if isinstance(layer,nn.Linear):
                layer.reset_parameters()
    random_cams = np.stack([gradcam(randomized,maps[row],targets)[0] for row in rows])
    arrays["random_head_cam_normalized"] = normalize(random_cams)
    head_change = np.abs(normalize(cams)-normalize(random_cams)).mean(axis=(2,3))
    zeroed = copy.deepcopy(model)
    with torch.no_grad():
        zeroed.head[-1].weight.zero_()
    zero_maps = np.stack([gradcam(zeroed,maps[row],targets)[0] for row in rows])
    assert not zero_maps.any()

    external, annotations, ids, _, _ = transfer_data(maps[train])
    np.testing.assert_array_equal(ids,external_ids)
    np.testing.assert_array_equal(annotations,external_truth)
    normal = annotations=="none"
    examples = []
    for mask in (normal & (ext_p>.5).any(1) & ~(forest>.5).any(1),
                 normal & ~(ext_p>.5).any(1) & ~(forest>.5).any(1)):
        available = np.flatnonzero(mask)
        examples.append(int(available[np.argmin(ids[available])]))
    external_traces = [trace(model,external[index]) for index in examples]
    limits = [max(float(stages[j].max()) for _,stages in external_traces) for j in range(3)]
    fig,axes = plt.subplots(2,4,figsize=(9.5,4.65),layout="constrained")
    external_records = []
    for row,index in enumerate(examples):
        p,stage = external_traces[row]
        np.testing.assert_allclose(p,ext_p[index],rtol=1e-4,atol=1e-6)
        show_map(axes[row,0],external[index],f"WM-811K {ids[index]}")
        channels = []
        for column,activation in enumerate(stage,1):
            channel = int(activation.mean((1,2)).argmax())
            channels.append(channel)
            color = axes[row,column].imshow(activation[channel],cmap="viridis",vmin=0,
                                            vmax=limits[column-1],interpolation="nearest")
            axes[row,column].set_title(f"{activation.shape[1]} × {activation.shape[2]} · filter {channel+1}",fontsize=9)
            axes[row,column].set_xticks([])
            axes[row,column].set_yticks([])
            arrays[f"external_{row}_stage_{column}"] = activation
            if row==1:
                fig.colorbar(color,ax=axes[:,column],orientation="horizontal",fraction=.045,pad=.03,
                             label="Activation",ticks=[0,limits[column-1]])
        external_records.append(dict(original_id=int(ids[index]),cohort_index=index,annotation="none",
                                     cnn_top_label=LABELS[int(p.argmax())],cnn_max_score=float(p.max()),
                                     forest_max_score=float(forest[index].max()),channels=channels))
    write(fig,"external_activations.png")
    evidence = []
    for i,row in enumerate(rows):
        for label in targets:
            cell = int(drops[i,:,label].argmax())
            evidence.append(dict(row=row,label=LABELS[label],original_score=float(probabilities[i,label]),
                                 region_row=cell//8,region_column=cell%8,
                                 failures_removed=int(removed[i][cell]),edited_score=float(intervention[i,cell,label]),
                                 score_decrease_pp=float(drops[i,cell,label])))
    increases = []
    for i,row in enumerate(rows):
        for label in targets:
            cell = int(drops[i,:,label].argmin())
            increases.append(dict(row=row,label=LABELS[label],region_row=cell//8,region_column=cell%8,
                                  original_score=float(probabilities[i,label]),edited_score=float(intervention[i,cell,label]),
                                  failures_removed=int(removed[i][cell])))
    report = dict(checkpoint_sha256=file_hash(ROOT/"model/cnn_spatial_8811.npz"),
                  mixed_rows=rows,external_examples=external_records,
                  selection="Existing two development cases. External cases use the lowest original ID meeting each outcome.",
                  gradcam="Post-ReLU final encoder tensor, target logit gradient, channel spatial means, weighted sum, ReLU.",
                  occlusion="Each 8×8 grid cell is edited independently. Failed dies become passing. Tested support is retained.",
                  head_randomization_mean_absolute_change=head_change.tolist(),zero_output_weight_check="passed",
                  largest_score_decreases=evidence,largest_score_increases=increases,
                  external_activation_scale="Shared between rows within each convolutional stage.")
    np.savez_compressed(out/"visual_evidence_arrays.npz",**arrays)
    (out/"visual_evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


if __name__=="__main__":
    render()
