import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from .data import LABELS, ROOT, dataset_path
from .model import features, probabilities
from .plates import CMAP, GOLD, INK, MUTED, PALE, figure_style, write


def trace_first_tree(image, expected):
    forest = joblib.load(ROOT / "model/review.joblib")["forest"]
    x = features([image]).astype(np.float32)
    estimator = forest.estimators_[0]
    tree = estimator.tree_
    names = ["Failure fraction", "Mean x", "Mean y", "Mean x²", "Mean y²", "Mean xy"]
    names += [f"Radial band {i+1}" for i in range(8)] + [f"Angular sector {i+1}" for i in range(8)]
    for size in (4, 8):
        names += [f"{size}×{size} grid, row {r+1}, col {c+1}" for r, c in np.ndindex(size, size)]
    path = []
    node = 0
    while tree.children_left[node] != tree.children_right[node]:
        index = tree.feature[node]
        measured = float(x[0, index])
        threshold = float(tree.threshold[node])
        go_left = measured <= threshold
        path.append(dict(node=int(node), feature=names[index], value=measured, threshold=threshold,
                         branch="left" if go_left else "right"))
        node = tree.children_left[node] if go_left else tree.children_right[node]
    assert int(estimator.apply(x)[0]) == node
    scores = probabilities(forest, x)[0]
    np.testing.assert_allclose(scores, expected)
    return dict(tree_index=0, path=path, leaf=int(node), leaf_votes=tree.value[node, :, 1].tolist(),
                forest_scores=scores.tolist())


def density_landscape(density, tested, failing, rr, cc):
    fig = plt.figure(figsize=(9.0, 3.85))
    flat = fig.add_axes((.055, .24, .34, .60))
    spatial = fig.add_axes((.46, .12, .51, .74), projection="3d")
    colors = LinearSegmentedColormap.from_list("wafer_rate", ["#E6EDF0", "#A8C4BC", "#82AFA8", "#B39051", "#795D32"])
    colors.set_bad("#FFFFFF")
    flat.imshow(density*100, cmap=colors, vmin=0, vmax=100, interpolation="nearest")
    flat.add_patch(Rectangle((cc-.5, rr-.5), 1, 1, fill=False, edgecolor=INK, lw=2))
    flat.set(title="Local failure fraction", xlabel="Grid column", ylabel="Grid row",
             xticks=[0,3,7], yticks=[0,3,7], xticklabels=[1,4,8], yticklabels=[1,4,8])
    flat.text(cc, rr, f"{100*density[rr,cc]:.0f}", ha="center", va="center", fontsize=9, weight="bold", color=INK)
    rows, cols = np.where(tested > 0)
    height = density[rows, cols]*100
    bar_colors = colors(height/100)
    bar_colors[(rows==rr) & (cols==cc)] = matplotlib.colors.to_rgba(INK)
    spatial.bar3d(cols-.38, rows-.38, np.zeros_like(height), .76, .76, height,
                  color=bar_colors, edgecolor="white", linewidth=.32, shade=False)
    spatial.set(xlabel="Column", ylabel="Row", zlim=(0,100), zticks=[0,50,100],
                xticks=[0,3,7], yticks=[0,3,7], xticklabels=[1,4,8], yticklabels=[1,4,8])
    fig.text(.72,.905,"Failures per 100 tested dies",ha="center",fontsize=12)
    spatial.view_init(elev=31, azim=-60)
    spatial.set_box_aspect((1,1,.65))
    for axis in (spatial.xaxis,spatial.yaxis,spatial.zaxis):
        axis.pane.set_facecolor("white")
    spatial.tick_params(labelsize=8,pad=0)
    fig.text(.23,.035,f"Outlined cell: {failing[rr,cc]} failed / {tested[rr,cc]} tested",ha="center",fontsize=10,color=INK)
    write(fig, "density_landscape.png")


def render():
    figure_style()
    out=ROOT/"results"
    with np.load(dataset_path(),allow_pickle=False) as a:
        maps=a["arr_0"].astype(np.uint8); labels=a["arr_1"]
    with np.load(ROOT/"protocol/splits.npz",allow_pickle=False) as a: train=a["train"]
    with np.load(out/"predictions.npz",allow_pickle=False) as z: p=dict(z)
    image=maps[7823]
    fig,axes=plt.subplots(1,3,figsize=(9.3,3.0),layout="constrained",gridspec_kw={"width_ratios":[1.15,1,1]})
    ax=axes[0];ax.set(xlim=(0,1),ylim=(0,1));ax.axis("off")
    ax.add_patch(Rectangle((.12,.22),.76,.09,facecolor=PALE,edgecolor=INK))
    ax.add_patch(Rectangle((.1,.14),.8,.08,facecolor=INK))
    ax.add_patch(Rectangle((.20,.76),.60,.05,facecolor=INK))
    for x in (.43,.59):
        ax.add_patch(Rectangle((x-.035,.31),.07,.025,facecolor=GOLD))
        ax.plot([x-.13,x-.08,x],[.76,.48,.336],color=INK,lw=2)
    ax.text(.5,.87,"Probe card",ha="center");ax.text(.48,.055,"Wafer on chuck",ha="center")
    ax.annotate("Contact pads",xy=(.61,.3225),xytext=(.66,.43),ha="left",va="center",color=MUTED,fontsize=8,
                arrowprops=dict(arrowstyle="->",color=MUTED,lw=.8,shrinkB=0))
    axes[1].imshow(image,cmap=CMAP,vmin=0,vmax=2,interpolation="nearest");axes[1].add_patch(Rectangle((31.5,32.5),5,5,fill=False,edgecolor=GOLD,lw=2))
    patch=image[33:38,32:37]
    axes[2].imshow(patch,cmap=CMAP,vmin=0,vmax=2,interpolation="nearest")
    for (r,s),v in np.ndenumerate(patch):axes[2].text(s,r,str(v),ha="center",va="center",color="white" if v==2 else INK,fontsize=11)
    for axis,t in zip(axes,("Probe contact (schematic)","Recorded die map","Selected 5 × 5 region")):
        axis.set_title(t,fontsize=10);axis.set_xticks([]);axis.set_yticks([])
        for sp in axis.spines.values():sp.set_visible(False)
    write(fig,"inspection_sequence.png")
    fig,axes=plt.subplots(3,3,figsize=(6.3,5.55),layout="constrained")
    selected=[]
    for i,ax in enumerate(axes.ravel()):
        target=np.zeros(8)
        if i:target[i-1]=1
        pool=train[(labels[train]==target).all(1)]
        sample=maps[pool];density=(sample==2).sum((1,2))/(sample>0).sum((1,2))
        idx=int(pool[np.lexsort((pool,np.abs(density-np.median(density))))[0]])
        selected.append(idx);ax.imshow(maps[idx],cmap=CMAP,vmin=0,vmax=2,interpolation="nearest");ax.axis("off")
        ax.set_title(("Normal",*LABELS)[i],fontsize=11,pad=2)
    write(fig,"pattern_atlas.png")
    row,col=np.indices((52,52));bins=(row*8//52)*8+col*8//52
    n=np.bincount(bins[image>0],minlength=64).reshape(8,8)
    counts=np.bincount(bins[image==2],minlength=64).reshape(8,8)
    density=np.divide(counts,n,out=np.full((8,8),np.nan),where=n>0)
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.5),layout="constrained")
    axes[0].imshow(image,cmap=CMAP,vmin=0,vmax=2,interpolation="nearest")
    borders=np.ceil(np.arange(9)*52/8)-.5
    for b in borders:axes[0].axvline(b,color=GOLD,lw=.7);axes[0].axhline(b,color=GOLD,lw=.7)
    cmap=LinearSegmentedColormap.from_list("local_density",["#F7F7F4","#C9B77E",INK])
    color=axes[1].imshow(density,cmap=cmap,vmin=0,vmax=1,interpolation="nearest")
    rr,cc=3,4
    axes[0].add_patch(Rectangle((borders[cc],borders[rr]),borders[cc+1]-borders[cc],borders[rr+1]-borders[rr],fill=False,edgecolor="#048A81",lw=2))
    axes[1].add_patch(Rectangle((cc-.5,rr-.5),1,1,fill=False,edgecolor="#048A81",lw=2))
    axes[1].text(cc,rr,f"{100*density[rr,cc]:.0f}%",ha="center",va="center",fontsize=9,fontweight="bold",color="white" if density[rr,cc]>.6 else INK)
    for ax,title in zip(axes,("52 × 52 die states","8 × 8 local failure fractions")):ax.set_title(title);ax.set_xticks([]);ax.set_yticks([])
    fig.colorbar(color,ax=axes[1],fraction=.05,pad=.035,ticks=[0,.5,1],label="Fraction of tested dies failing")
    write(fig,"map_encoding.png")
    np.testing.assert_allclose(np.nan_to_num(density).ravel(), features([image])[0, -64:])
    density_landscape(density,n,counts,rr,cc)
    truth=p["truth"];pred=p["forest_102"];score=p["calibrated"];ids=p["test_ids"]
    cutoff=json.loads((out/"metrics.json").read_text())["fixed_threshold"]["calibrated"]["threshold"]
    correct=(truth==pred).all(1)
    ids3=[int(np.flatnonzero(mask)[np.argmin(ids[mask])]) for mask in
          (correct&(score>=cutoff),~correct&(score<cutoff),~correct&(score>=cutoff))]
    fig,axes=plt.subplots(2,3,figsize=(9.3,3.7),layout="constrained",gridspec_kw={"height_ratios":[3,1]})
    for j,i in enumerate(ids3):
        axes[0,j].imshow(maps[ids[i]],cmap=CMAP,vmin=0,vmax=2,interpolation="nearest");axes[0,j].axis("off")
        axes[0,j].set_title(f"Row {ids[i]} · "+("accepted","referred","accepted")[j],fontsize=10)
        ax=axes[1,j];ax.imshow(np.array([truth[i],pred[i]]),cmap=LinearSegmentedColormap.from_list("bit",[PALE,INK]),vmin=0,vmax=1,aspect="auto")
        ax.set(yticks=[0,1],yticklabels=["True","Pred."] if j==0 else [],xticks=range(8),xticklabels=["C","D","EL","ER","L","NF","S","R"])
        for k in np.flatnonzero(truth[i]!=pred[i]):ax.add_patch(Rectangle((k-.47,.53),.94,.94,fill=False,edgecolor=GOLD,lw=2))
        ax.tick_params(length=0,labelsize=8)
    write(fig,"reference_predictions.png")
    four=p["four"];kinds=np.unique(truth[four],axis=0);stress=p["stress_withheld"]
    missed=np.full((len(kinds),8),np.nan)
    kindlabels=[]
    for i,k in enumerate(kinds):
        mask=(truth==k).all(1);kindlabels.append(" + ".join(n for n,b in zip(LABELS,k) if b and n not in ("Loc","Scratch"))+f" ({mask.sum()})")
        missed[i,k==1]=100*(stress[mask][:,k==1]==0).mean(0)
    fig,ax=plt.subplots(figsize=(8.3,2.7),layout="constrained")
    color_map=LinearSegmentedColormap.from_list("misses",["#FFFFFF","#E4D7B4",INK]);color_map.set_bad("#F0F1F1")
    ax.imshow(np.ma.masked_invalid(missed),cmap=color_map,vmin=0,vmax=100,aspect="auto")
    for (i,j),v in np.ndenumerate(missed):
        ax.text(j,i,"—" if np.isnan(v) else f"{v:.0f}%",ha="center",va="center",fontweight="bold",fontsize=9,color=WHITE if not np.isnan(v) and v>71 else INK)
    ax.set(yticks=np.arange(4),yticklabels=kindlabels,xticks=np.arange(8),xticklabels=["Center","Donut","Edge-Loc","Edge-Ring","Loc","Near-full","Scratch","Random"])
    ax.tick_params(length=0,labelsize=8);ax.set_xlabel("Omitted true labels (%) · dash indicates label absent from that mixture")
    for sp in ax.spines.values():sp.set_visible(False)
    write(fig,"omission_map.png")
    (out/"talk_figure_sources.json").write_text(json.dumps(dict(atlas_rows=selected,encoding_row=7823,
        tree_trace=trace_first_tree(image,p["probabilities"][ids==7823][0]),
        bin_row=rr,bin_column=cc,bin_failing=int(counts[rr,cc]),bin_tested=int(n[rr,cc]),
        prediction_example_ids=ids[ids3].tolist(),omissions=[dict(mixture=kinds[i].tolist(),rates=[None if np.isnan(v) else float(v) for v in missed[i]]) for i in range(4)]),indent=2)+"\n")


WHITE="#FFFFFF"
if __name__=="__main__":
    render()
