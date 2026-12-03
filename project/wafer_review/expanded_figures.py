import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import torch

from .data import LABELS,ROOT,load_study
from .expanded_splits import resize_to_52
from .expanded_evaluate import load_checkpoint,paired_lot_interval,load_predictions
from .visual_explanations import trace
from .plates import CMAP,INK,GOLD,PALE,figure_style,write


NAMES={
    "baseline_10":"Original training",
    "source_long":"Longer training",
    "combined_full":"More data · full labels",
    "combined_observed":"More data · observed labels",
    "observed50":"Fine-tune · 50% source",
    "observed75":"Fine-tune · 75% source",
    "observed875":"Fine-tune · 87.5% source",
    "ranked50":"Ranking loss · 50% source",
    "ranked75":"Ranking loss · 75% source",
    "feature_forest":"Feature forest · more data",
}


def data_figures():
    figure_style()
    maps,labels,_,_=load_study()
    with np.load(ROOT/"protocol/expanded_splits.npz") as z:
        source=z["source_train"];target=z["train"]
    with np.load(ROOT/"data/wm811k_full.npz") as z:
        target_maps=resize_to_52(z["X"][target])
        target_labels=z["y"][target]
        target_ids=z["idx"][target]
    eligible=source[(labels[source].sum(1)==2)&(labels[source,0]==1)&(labels[source,6]==1)]
    source_id=int(eligible.min())
    available=np.flatnonzero(target_labels=="Scratch")
    target_index=int(available[np.argmin(target_ids[available])])
    fig=plt.figure(figsize=(9.2,4.3),layout="constrained")
    grid=fig.add_gridspec(2,2,height_ratios=(3,1))
    for column,image,title in ((0,maps[source_id],f"MixedWM38 · row {source_id}"),
                               (1,target_maps[target_index],f"WM-811K · row {target_ids[target_index]}")):
        ax=fig.add_subplot(grid[0,column])
        ax.imshow(image,cmap=CMAP,vmin=0,vmax=2,interpolation="nearest")
        ax.set_title(title,fontsize=11)
        ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values():spine.set_visible(False)
    left=fig.add_subplot(grid[1,0]);right=fig.add_subplot(grid[1,1])
    source_values=labels[source_id][None,:]
    named=np.zeros(8,dtype=int);named[6]=1
    target_values=np.stack((named,np.where(named,1,-1)))
    cmap=ListedColormap([PALE,"#FFFFFF",GOLD])
    for ax,values,titles in ((left,source_values,["Reference set"]),
                             (right,target_values,["Assume other labels absent","Use observed labels"])):
        ax.imshow(values,cmap=cmap,vmin=-1,vmax=1,aspect="auto")
        for (row,col),value in np.ndenumerate(values):
            ax.text(col,row,"?" if value<0 else str(value),ha="center",va="center",color=INK,fontsize=10)
        ax.set(xticks=range(8),xticklabels=["C","D","EL","ER","L","NF","S","R"],
               yticks=range(len(values)),yticklabels=titles)
        ax.tick_params(length=0,labelsize=8)
    write(fig,"training_labels.png")
    source_normal=labels[source].sum(1)==0
    target_normal=target_labels=="none"
    fractions=[]
    fig,ax=plt.subplots(figsize=(7.7,3.15),layout="constrained")
    for subset,name,color in ((maps[source[source_normal]],"MixedWM38 training",INK),
                              (target_maps[target_normal],"Additional WM-811K training",GOLD)):
        values=(subset==2).sum((1,2))/(subset>0).sum((1,2))
        fractions.append(dict(dataset=name,rows=len(values),mean=float(values.mean()),median=float(np.median(values)),
                              maximum=float(values.max())))
        ax.plot(np.sort(values)*100,np.arange(1,len(values)+1)/len(values)*100,color=color,lw=2,
                label=f"{name} (n = {len(values):,})")
    ax.set(xlabel="Failing input cells / tested input cells (%)",ylabel="Maps at or below fraction (%)",
           xlim=(0,float(np.ceil(max(row["maximum"] for row in fractions)*20)*5)),ylim=(0,100))
    ax.legend(frameon=False,loc="lower right")
    ax.grid(alpha=.14)
    write(fig,"normal_density.png")
    result=dict(source_training_example=source_id,target_training_example=int(target_ids[target_index]),
                target_training_annotation="Scratch",normal_failure_fractions=fractions)
    (ROOT/"results/expanded_data_figures.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def result_figures():
    figure_style()
    directory=ROOT/"results/expanded_mps"
    report=json.loads((directory/"evaluation.json").read_text())
    arrays=load_predictions(directory)
    arms=list(report["arms"]);arms.insert(2,"feature_forest")
    runs={**report["runs"],"feature_forest":report["feature_baseline"]["runs"]}
    selected=report["plan"]["selected_arm"];seeds=report["seeds"]
    truth=arrays["test_truth"];defective=truth>=0
    fig,axes=plt.subplots(1,3,figsize=(11.0,4.8),layout="constrained",
                          gridspec_kw={"width_ratios":[1.6,1,1.35]})
    summaries={}
    for row,arm in enumerate(arms):
        color=GOLD if arm==selected else INK
        identified=[];normal=[];source=[]
        events=[];flags=[]
        for seed in seeds:
            r=runs[arm][str(seed)]
            identified.append(r["test_calibrated"]["identified"]*100)
            normal.append(r["test_calibrated"]["normal_flags"]*100)
            source.append(r["source"]["four"]["exact"]*100)
            p=arrays[f"{arm}_{seed}_test"]
            flag=p.max(1)>r["test_calibrated"]["cutoff"]
            flags.append(flag)
            events.append(flag&(p.argmax(1)==truth))
        intervals=[paired_lot_interval(np.mean(events,0),defective,arrays["test_groups"]),
                   paired_lot_interval(np.mean(flags,0),~defective,arrays["test_groups"])]
        for j,values in enumerate((identified,normal,source)):
            axes[j].scatter(values,row+np.linspace(-.13,.13,len(values)),color="#A8B4BB",s=13,zorder=2)
            mean=float(np.mean(values))
            axes[j].scatter([mean],[row],s=42,color=color,zorder=4)
            if j<2:
                low,high=intervals[j]["ci"]
                axes[j].plot([low,high],[row,row],color=color,lw=2,zorder=3)
            axes[j].annotate(f"{mean:.1f}",(mean,row),xytext=(5,-13),textcoords="offset points",
                              fontsize=8,color=color,fontweight="bold")
        summaries[arm]=dict(identified_mean=float(np.mean(identified)),normal_flags_mean=float(np.mean(normal)),
                           source_four_mean=float(np.mean(source)),identified_interval=intervals[0]["ci"],
                           normal_interval=intervals[1]["ci"])
    for j,(ax,title,maximum) in enumerate(zip(axes,("Defects identified on new lots","Normal wafers flagged","Unfamiliar mixtures"),(100,20,100))):
        ax.set(title=title,xlabel=("Defective wafers (%)","Normal wafers (%)","Four-pattern maps (%)")[j],xlim=(0,maximum),yticks=range(len(arms)),
               yticklabels=[NAMES[a] for a in arms] if j==0 else [])
        ax.invert_yaxis();ax.grid(axis="x",alpha=.15);ax.tick_params(axis="y",length=0)
    axes[1].axvline(10,color="#9AA5AD",ls=":",lw=1)
    write(fig,"expanded_performance.png")
    fig,ax=plt.subplots(figsize=(7.6,3.45),layout="constrained")
    for arm,color,label in (("baseline_10",INK,"Original ensemble"),(selected,GOLD,"Adapted ensemble")):
        points=report["operating_points"][arm]["10"]
        x=[100*row["normal_flags"] for row in points.values()]
        y=[100*row["identified"] for row in points.values()]
        ax.plot(x,y,"o-",color=color,lw=2,label=label,ms=5)
        for target,xx,yy in zip(points,x,y):
            ax.annotate(f"{100*float(target):.0f}%",(xx,yy),xytext=(4,7),textcoords="offset points",fontsize=8,color=color)
    forest=report["feature_baseline"]["ensembles"]["10"]["test_calibrated"]
    ax.scatter([100*forest["normal_flags"]],[100*forest["identified"]],marker="D",s=45,color="#64858E",
               label="Feature forest · 10% target",zorder=4)
    ax.set(xlabel="Observed normal wafers flagged (%)",ylabel="Defective wafers flagged and named correctly (%)",
           xlim=(0,23),ylim=(0,100))
    ax.grid(alpha=.15);ax.legend(frameon=False,loc="center right")
    write(fig,"alarm_tradeoff.png")
    p=arrays[f"{selected}_ensemble_10_test"]
    cutoff=report["ensembles"][selected]["10"]["test_calibrated"]["cutoff"]
    predicted=np.where(p.max(1)>cutoff,p.argmax(1),-1)
    order=np.r_[np.arange(8),-1]
    matrix=np.array([[np.sum((truth==row)&(predicted==column)) for column in order] for row in order])
    rate=100*matrix/matrix.sum(1,keepdims=True)
    fig,ax=plt.subplots(figsize=(7.5,5.5),layout="constrained")
    color=ax.imshow(rate,cmap="Blues",vmin=0,vmax=100,interpolation="nearest")
    for (r,c),value in np.ndenumerate(rate):
        if value>=1.5:ax.text(c,r,f"{value:.0f}",ha="center",va="center",color="white" if value>55 else INK,fontsize=9)
    labels=[*LABELS,"Normal"]
    ax.set(yticks=np.arange(9),yticklabels=[f"{label} ({matrix[i].sum():,})" for i,label in enumerate(labels)],
           xticks=np.arange(9),xticklabels=["C","D","EL","ER","L","NF","S","R","Normal"],
           xlabel="Highest-scoring prediction after the alarm cutoff",ylabel="Reference annotation (support)")
    ax.tick_params(length=0)
    fig.colorbar(color,ax=ax,fraction=.05,pad=.03,label="Within-reference-class fraction (%)")
    write(fig,"new_lot_confusion.png")
    single_new=arrays[f"{selected}_8811_test"]
    single_old=arrays["baseline_10_8811_test"]
    new_cut=report["runs"][selected]["8811"]["test_calibrated"]["cutoff"]
    old_cut=report["runs"]["baseline_10"]["8811"]["test_calibrated"]["cutoff"]
    new_flag=single_new.max(1)>new_cut;old_flag=single_old.max(1)>old_cut
    masks=[(truth<0)&old_flag&~new_flag,
           (truth>=0)&~(old_flag&(single_old.argmax(1)==truth))&new_flag&(single_new.argmax(1)==truth)]
    chosen=[int(group[np.argmin(arrays["test_ids"][group])]) for group in (np.flatnonzero(mask) for mask in masks)]
    with np.load(ROOT/"protocol/expanded_splits.npz") as z:test_positions=z["test"][chosen]
    with np.load(ROOT/"data/wm811k_full.npz") as z:examples=resize_to_52(z["X"][test_positions])
    new_study="adaptation" if selected in report["refinement_screening"] else "expanded_mps"
    models=[load_checkpoint("baseline_10",8811,"expanded_mps"),load_checkpoint(selected,8811,new_study)]
    fig,axes=plt.subplots(2,3,figsize=(9.2,4.65),layout="constrained")
    records=[]
    for row,(position,image) in enumerate(zip(chosen,examples)):
        label="Normal" if truth[position]<0 else LABELS[truth[position]]
        axes[row,0].imshow(image,cmap=CMAP,vmin=0,vmax=2,interpolation="nearest")
        axes[row,0].set_title(f"{label} · row {arrays['test_ids'][position]}",fontsize=10)
        record=dict(original_id=int(arrays["test_ids"][position]),reference=label,models={})
        for column,(model,name,cut,expected) in enumerate(zip(models,("Original","Adapted"),(old_cut,new_cut),
                                                              (single_old[position],single_new[position])),1):
            probability,stages=trace(model,image)
            np.testing.assert_allclose(probability,expected,rtol=1e-4,atol=1e-6)
            activation=stages[-1];channel=int(activation.mean((1,2)).argmax());values=activation[channel]
            axes[row,column].imshow(values/max(float(values.max()),1e-12),cmap="viridis",vmin=0,vmax=1,interpolation="nearest")
            decision=LABELS[int(probability.argmax())] if probability.max()>cut else "No flag"
            axes[row,column].set_title(f"{name} · {decision}\nMax score {100*probability.max():.1f}%",fontsize=10)
            record["models"][name]=dict(top_label=LABELS[int(probability.argmax())],max_score=float(probability.max()),
                                       cutoff=float(cut),channel=channel)
        for ax in axes[row]:ax.set_xticks([]);ax.set_yticks([])
        records.append(record)
    write(fig,"adapted_cases.png")
    (ROOT/"results/adapted_case_sources.json").write_text(json.dumps(records,indent=2)+"\n")
    if selected in report["refinement_screening"]:
        fig,axes=plt.subplots(1,2,figsize=(9.3,3.4),layout="constrained")
        for seed in seeds:
            run=json.loads((ROOT/f"results/adaptation/{selected}_{seed}.json").read_text())
            x=np.r_[0,[r["epoch"] for r in run["history"]]]
            identified=np.r_[run["initial"]["identified"],[r["validation"]["identified"] for r in run["history"]]]*100
            source=np.r_[0,[r["validation"]["source_exact"]-run["initial"]["source_exact"] for r in run["history"]]]*100
            for ax,values in zip(axes,(identified,source)):
                ax.plot(x,values,color="#9BAEB8",lw=.7,alpha=.7)
                best=run["selected_epoch"];pos=int(np.flatnonzero(x==best)[0])
                ax.scatter([best],[values[pos]],s=22,color=GOLD,zorder=4)
        axes[0].set(title="Validation faults identified",ylabel="Flagged and named correctly (%)",xlabel="Fine-tuning epoch")
        axes[1].set(title="Source accuracy change",ylabel="Change from starting model (points)",xlabel="Fine-tuning epoch")
        axes[1].axhline(-2,color=INK,lw=1.3,ls="--")
        axes[1].axhline(0,color=PALE,lw=1)
        for ax in axes:ax.grid(alpha=.12)
        write(fig,"adaptation_curves.png")
    data_figures()
    (ROOT/"results/expanded_figure_values.json").write_text(json.dumps(dict(selected_arm=selected,methods=summaries),indent=2)+"\n")
    return summaries


if __name__=="__main__":
    import sys
    data_figures() if "--data-only" in sys.argv else result_figures()
