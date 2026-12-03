import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from PIL import Image

from .data import LABELS, ROOT, dataset_path
from .followup import STRIPS, METHODS

NAVY="#051E39"
GOLD="#B39051"
DARK_GOLD="#8F713D"
PARCHMENT="#F9F6E5"
GRAY="#657481"
LIGHT="#D9E0E3"
MODEL_NAMES=["Joint · base","Joint · strips","Independent · base","Independent · strips"]


def style():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.labelcolor":NAVY,
        "text.color":NAVY,"axes.edgecolor":LIGHT,"xtick.color":GRAY,"ytick.color":NAVY,
        "axes.spines.top":False,"axes.spines.right":False,"savefig.facecolor":"white"})


def save(fig,name):
    fig.savefig(ROOT/"results"/name,dpi=200,facecolor="white")
    plt.close(fig)


def wilson(k,n):
    z=1.95996398454
    p=k/n
    d=1+z*z/n
    mid=(p+z*z/(2*n))/d
    margin=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return 100*(mid-margin),100*(mid+margin)


def render():
    style()
    folder=ROOT/"results"
    m=json.loads((folder/"metrics.json").read_text())
    f=json.loads((folder/"followup.json").read_text())
    with np.load(folder/"predictions.npz",allow_pickle=False) as data:
        y=data["truth"]; pred=data["forest_102"]; base=data["forest_38"]
        raw=data["raw"]; cal=data["calibrated"]
    example=m["stress"]["confident_errors"][0]
    with np.load(dataset_path(),allow_pickle=False) as d:
        image=d["arr_0"][example["row_id"]]
    palette=np.array([[255,255,255],[217,224,227],[5,30,57]],dtype=np.uint8)
    Image.fromarray(palette[image]).resize((624,624),Image.Resampling.NEAREST).save(folder/"example-map.png")
    fig,ax=plt.subplots(1,2,figsize=(8.1,3.1),layout="constrained",gridspec_kw={"width_ratios":[1,1.4]})
    ax[0].imshow(image,cmap=ListedColormap(["#FFFFFF",LIGHT,NAVY]),vmin=0,vmax=2,interpolation="nearest")
    ax[0].set(title=f"Electrical die map · row {example['row_id']}",xlabel="Die column",ylabel="Die row")
    sustain=[]
    for strip in STRIPS:
        total=np.bincount(strip[image.ravel()>0],minlength=165).reshape(55,3)
        failed=np.bincount(strip[image.ravel()==2],minlength=165).reshape(55,3)
        ok=(total>=4).all(1)
        sustain.append(np.min(failed/np.maximum(total,1),axis=1)[ok].max(initial=0))
    ax[1].bar(np.arange(12)*15,np.asarray(sustain)*100,width=9,color=[GOLD if i==np.argmax(sustain) else NAVY for i in range(12)])
    ax[1].set(title="Directional failure evidence",xlabel="Strip normal angle (degrees)",ylabel="Strongest sustained failure density (%)",xticks=[0,30,60,90,120,150],ylim=(0,105))
    ax[1].grid(axis="y",alpha=.17);ax[1].set_axisbelow(True)
    save(fig,"mechanism.png")
    fig,ax=plt.subplots(figsize=(7.1,3.55),layout="constrained")
    labels=list(LABELS)
    for i,label in enumerate(labels):
        n=int(y[:,i].sum());k=int(((pred[:,i]==1)&(y[:,i]==1)).sum())
        recall=100*k/n;lo,hi=wilson(k,n);pos=7-i
        ax.plot([lo,hi],[pos,pos],lw=2,color=GOLD)
        ax.scatter(recall,pos,s=33,color=NAVY,zorder=3)
        ax.text(101,pos,f"{k:,} / {n:,}",va="center",fontsize=8)
    ax.set(yticks=range(8),yticklabels=labels[::-1],xlim=(58,114),xticks=[60,70,80,90,100],xlabel="Recall of each pattern (%)",ylim=(-.6,7.6))
    ax.grid(axis="x",alpha=.15);ax.set_axisbelow(True)
    save(fig,"label_recall.png")
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.45),layout="constrained")
    for key,label,color,marker in (("failure_fraction","Failed-die fraction",GRAY,"s"),("raw","Raw confidence",DARK_GOLD,"^"),("calibrated","Calibrated confidence",NAVY,"o")):
        curve=m["review"][key]
        axes[0].plot([100*v["review_fraction"] for v in curve],[v["misses_per_1000"] for v in curve],label=label,color=color,marker=marker,ms=4)
    axes[0].axvline(20,color=GOLD,ls=":",lw=1.3)
    axes[0].set(xlabel="Incoming maps referred (%)",ylabel="Retained misses per 1,000",title="Review workload")
    axes[0].legend(frameon=False,fontsize=7.5)
    correct=(pred==y).all(1)
    reliability={}
    for key,s,color,marker in (("Raw",raw,DARK_GOLD,"^"),("Calibrated",cal,NAVY,"o")):
        b=np.minimum((10*s).astype(int),9);points=[]
        for j in range(10):
            mask=b==j
            if mask.sum()>=20:points.append((s[mask].mean(),correct[mask].mean(),int(mask.sum())))
        reliability[key]=[[float(x),float(v),n] for x,v,n in points]
        axes[1].plot([100*x for x,v,n in points],[100*v for x,v,n in points],marker=marker,color=color,label=key)
    axes[1].plot([0,100],[0,100],ls=":",color=GRAY)
    axes[1].set(xlim=(0,100),ylim=(0,101),xlabel="Mean correctness score (%)",ylabel="Observed exact accuracy (%)",title="Confidence reliability")
    axes[1].legend(frameon=False,fontsize=8)
    for ax in axes:ax.grid(axis="y",alpha=.15);ax.set_axisbelow(True)
    save(fig,"review_reliability.png")
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.4),layout="constrained")
    for ax,key,title in ((axes[0],"four","Withheld four-defect mixtures"),(axes[1],"other","Other assessment mixtures")):
        vals=[100*f["models"][n][key]["exact"] for n in METHODS]
        bars=ax.barh(np.arange(4),vals,color=[GRAY,GOLD,GRAY,NAVY],height=.58)
        ax.bar_label(bars,fmt="%.1f",padding=4,fontsize=8)
        ax.set(yticks=np.arange(4),yticklabels=MODEL_NAMES,xlim=(0,111),xlabel="Complete label sets correct (%)",title=title)
        ax.invert_yaxis();ax.grid(axis="x",alpha=.14);ax.set_axisbelow(True)
    save(fig,"mechanism_ablation.png")
    fig,axes=plt.subplots(1,2,figsize=(8.3,3.45),layout="constrained",gridspec_kw={"width_ratios":[1.4,1]})
    for name,label,color,dx,dy in (("joint_102","Joint",GRAY,6,-12),("independent_102","Independent",NAVY,-24,8),
                                   ("joint_138","Joint + strips",DARK_GOLD,-22,-14),("independent_138","Independent + strips",NAVY,-65,9),
                                   ("independent_102_matched","25 trees / label",DARK_GOLD,7,0)):
        metrics=f["models"][name]["external"]
        x,y0=100*metrics["normal_flag_rate"],100*metrics["top1_given_defect"]
        axes[0].scatter(x,y0,color=color,marker="s" if name.startswith("joint") else "o",s=37,zorder=3)
        axes[0].annotate(label,(x,y0),xytext=(dx,dy),textcoords="offset points",fontsize=7.2)
    axes[0].set(xlabel="Normal maps flagged (%)",ylabel="Correct top-ranked pattern (%)",xlim=(7.5,18),ylim=(30,42),title="Recognition and false flags")
    for i,(key,label) in enumerate((("external_top1_difference","Recognition"),("external_normal_flag_difference","Normal flags"))):
        entry=f[key];lo,hi=entry["interval_95"]
        axes[1].plot([lo,hi],[i,i],lw=2,color=GOLD);axes[1].scatter(entry["difference_pp"],i,s=36,color=NAVY)
    axes[1].axvline(0,color=GRAY,ls=":",lw=1)
    axes[1].set(xlabel="Change (percentage points)",yticks=[0,1],yticklabels=["Recognition","Normal flags"],xlim=(-1,8),ylim=(-.6,1.6),title="Strips + independent\nversus joint base")
    for ax in axes: ax.grid(alpha=.16);ax.set_axisbelow(True)
    save(fig,"external_transfer.png")
    improved=int((correct&~(base==y).all(1)).sum());regressed=int((~correct&(base==y).all(1)).sum())
    delta=correct.astype(float)-(base==y).all(1).astype(float);rng=np.random.default_rng(8841)
    draws=[float(100*delta[rng.integers(len(delta),size=len(delta))].mean()) for _ in range(2000)]
    extra=dict(paired_corrected=improved,paired_regressed=regressed,net_corrected=improved-regressed,
               paired_exact_gain_pp=100*float(delta.mean()),descriptive_paired_interval_95=np.percentile(draws,[2.5,97.5]).tolist(),
               reliability=reliability,example_strip_density=sustain)
    (folder/"research_summary.json").write_text(json.dumps(extra,indent=2)+"\n")


if __name__=="__main__":
    render()
