import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .composition import SEEDS, combine, orient
from .data import ROOT, load_study
from .literature import thin
from .plates import CMAP, INK, figure_style, write
from .image_model import WaferCNN, inputs


def render():
    figure_style()
    out = ROOT/"results"
    maps, labels, _, _ = load_study()
    with np.load(out/"composition_predictions.npz",allow_pickle=False) as src:
        donors = src["8811_donors"]
        transforms = src["8811_donor_transform"]
        source = src["8811_source"]
        source_transform = src["8811_source_transform"]
    target = np.zeros(8,dtype=int)
    target[[0,6]]=1
    row = np.flatnonzero((labels[source]==target).all(1))[0]
    rng = np.random.default_rng(8811+48100)
    for i in range(row+1):
        active = donors[i]>=0
        parents = np.stack([orient(maps[j],t) for j,t in zip(donors[i,active],transforms[i,active])])
        matched = orient(maps[source[i]],source_transform[i])
        density = np.sum(matched==2)/np.sum(matched>0)
        variants,_,_ = thin(parents,density,rng)
    training_examples = (combine(parents),*variants,matched)
    fig,axes = plt.subplots(1,4,figsize=(9,2.85),layout="constrained")
    for ax,im,title in zip(axes,training_examples,("Raw union","Random thinning","Spatial thinning","Matched training map")):
        ax.imshow(im,cmap=CMAP,vmin=0,vmax=2,interpolation="nearest")
        ax.set_title(title,fontsize=10,fontweight="bold")
        ax.set_xlabel(f"{(im==2).sum():,} failed / {(im>0).sum():,} tested",fontsize=8)
        ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values():spine.set_visible(False)
    write(fig,"thinning_plate.png")
    neural=json.loads((out/"image_model.json").read_text())
    fig,axes=plt.subplots(1,3,figsize=(9.4,3.2),layout="constrained")
    keys=("original","pooled","spatial")
    titles=("Unseen four-pattern maps","Other mixtures","Annotated normal flags")
    for ax,metric,title in zip(axes,("four_exact","other_exact","normal_flag_rate"),titles):
        values=np.asarray([[100*(neural["runs"][str(s)][k]["external"][metric] if metric=="normal_flag_rate"
                                 else neural["runs"][str(s)][k][metric]) for k in keys] for s in SEEDS])
        for v in values:ax.plot(range(3),v,color="#A7B4BB",marker="o",lw=.9,ms=3.2)
        mean=values.mean(axis=0)
        ax.plot(range(3),mean,color=INK,marker="o",ms=5,lw=2.3)
        for j,v in enumerate(mean):ax.annotate(f"{v:.1f}",(j,v),xytext=(0,7),textcoords="offset points",
                                               ha="center",color=INK,fontsize=9,fontweight="bold")
        ax.set(title=title,ylabel="Maps (%)",xticks=range(3),xticklabels=["Forest","Pooled\nCNN","Spatial\nCNN"])
        ax.set_xlim(-.3,2.3);ax.margins(y=.25);ax.grid(axis="y",alpha=.16)
    write(fig,"image_comparison.png")
    with np.load(out/"composition_predictions.npz",allow_pickle=False) as ref:
        ids,truth,forest=ref["assessment"],ref["truth"],ref["8811_original_development"]>.5
    with np.load(out/"image_predictions.npz",allow_pickle=False) as prediction:
        cnn=prediction["8811_spatial_development"]>.5
        probabilities=prediction["8811_spatial_development"]
    four=truth.sum(1)==4
    correct_f=(forest==truth).all(1);correct_c=(cnn==truth).all(1)
    corrected=np.flatnonzero(four & ~correct_f & correct_c)
    lost=np.flatnonzero(four & correct_f & ~correct_c)
    examples=[int(group[np.argmin(ids[group])]) for group in (corrected,lost)]
    model=WaferCNN(True)
    with np.load(ROOT/"model/cnn_spatial_8811.npz",allow_pickle=False) as weights:
        model.load_state_dict({k:torch.from_numpy(weights[k]) for k in weights.files})
    model.eval()
    fig,axes=plt.subplots(2,4,figsize=(9.2,4.35),layout="constrained")
    traces=[]
    for ax,row in zip(axes,examples):
        image=maps[ids[row]]
        ax[0].imshow(image,cmap=CMAP,vmin=0,vmax=2,interpolation="nearest")
        ax[0].set_title(f"Input · row {ids[row]}",fontsize=9)
        with torch.inference_mode():
            x=inputs(image[None])
            p=model(x).sigmoid().numpy()[0]
            np.testing.assert_allclose(p,probabilities[row],rtol=1e-4,atol=1e-6)
            layer_maps=[]
            for i,layer in enumerate(model.encoder):
                x=layer(x)
                if i in (2,6,10):
                    channel=int(x[0].mean((1,2)).argmax())
                    activation=x[0,channel].numpy()
                    canvas=ax[len(layer_maps)+1]
                    canvas.imshow(activation,cmap="viridis",interpolation="nearest",vmin=0)
                    canvas.set_title(f"{activation.shape[0]} × {activation.shape[1]} · filter {channel+1}",fontsize=9)
                    layer_maps.append(dict(channel=channel,peak=float(activation.max())))
        for canvas in ax:canvas.set_xticks([]);canvas.set_yticks([])
        traces.append(dict(row=int(ids[row]),reference=truth[row].tolist(),forest=forest[row].astype(int).tolist(),
                           spatial_cnn=cnn[row].astype(int).tolist(),layers=layer_maps))
    write(fig,"activation_plate.png")
    (out/"activation_sources.json").write_text(json.dumps(traces,indent=2)+"\n")


if __name__=="__main__":
    render()
