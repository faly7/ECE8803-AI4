import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.patches import Patch
from PIL import Image

from .composition import ARMS, SEEDS, combine, orient
from .data import ROOT, LABELS, dataset_path
from .followup import STRIPS

INK, GOLD, PALE, WHITE, MUTED = "#051E39", "#B39051", "#D8DFE1", "#FFFFFF", "#53616B"
CMAP=ListedColormap([WHITE,PALE,INK])


def write(fig,name):
    fig.savefig(ROOT/"results"/name,dpi=240,facecolor=WHITE)
    plt.close(fig)


def figure_style():
    plt.rcdefaults()
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"text.color":INK,"axes.labelcolor":INK,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":PALE,
                         "xtick.color":MUTED,"ytick.color":MUTED})


def render():
    figure_style()
    out=ROOT/"results"
    with np.load(dataset_path(),allow_pickle=False) as source:
        maps=source["arr_0"].astype(np.uint8); labels=source["arr_1"]
    primary=json.loads((out/"metrics.json").read_text())
    e=primary["stress"]["confident_errors"][0]
    im=maps[e["row_id"]]
    choices=[]
    for j,bins in enumerate(STRIPS):
        total=np.bincount(bins[im.ravel()>0],minlength=165).reshape(55,3)
        fail=np.bincount(bins[im.ravel()==2],minlength=165).reshape(55,3)
        for strip in np.flatnonzero((total>=4).all(1)):
            choices.append(((fail[strip]/total[strip]).min(),j,strip,fail[strip],total[strip]))
    best=max(choices,key=lambda v:v[0]); fraction,j,strip,failed,total=best
    angle=j*np.pi/12
    normal=np.array([np.cos(angle),np.sin(angle)])
    tangent=np.array([-normal[1],normal[0]])
    center=25.5+(strip-27)*1.5*normal
    selection=(STRIPS[j]//3).reshape(52,52)==strip
    yy,xx=np.where(selection&(im>0))
    length=np.column_stack([xx-center[0],yy-center[1]])@tangent
    fig,axes=plt.subplots(1,3,figsize=(9,3.1),layout="constrained",gridspec_kw={"width_ratios":[1,1,.86]})
    for idx in (0,1):
        ax=axes[idx];ax.imshow(im,cmap=CMAP,vmin=0,vmax=2,interpolation="nearest")
        ax.set_xlim(-.5,51.5);ax.set_ylim(51.5,-.5);ax.axis("off")
    axes[0].set_title("a   Electrical map",loc="left",fontsize=10,fontweight="bold")
    axes[1].set_title("b   Measured strip",loc="left",fontsize=10,fontweight="bold")
    for sign in (-1,1):
        points=center+sign*.75*normal+np.array([length.min(),length.max()])[:,None]*tangent
        axes[1].plot(*points.T,color=GOLD,lw=1.8)
    for position in (-7,7):
        points=center+position*tangent+np.array([-1.6,1.6])[:,None]*normal
        axes[1].plot(*points.T,color=GOLD,lw=2.5)
    axes[2].set_title("c   Failing / tested",loc="left",fontsize=10,fontweight="bold")
    for i,(k,n) in enumerate(zip(failed,total)):
        y=2-i;axes[2].barh(y,k/n,color=GOLD if np.isclose(k/n,fraction) else INK,height=.38)
        axes[2].text(.03,y,f"{k} / {n}",color=INK if np.isclose(k/n,fraction) else WHITE,va="center",fontsize=9,fontweight="bold")
    axes[2].set(xlim=(0,1),ylim=(-.55,2.55),yticks=[2,1,0],yticklabels=["End A","Middle","End B"],
                xticks=[0,.5,1],xticklabels=["0","50","100"],xlabel="Failing dies (%)")
    write(fig,"case_plate.png")
    trace=np.load(out/"composition_predictions.npz",allow_pickle=False)
    source=trace["8811_source"];donors=trace["8811_donors"];transforms=trace["8811_donor_transform"]
    target=np.zeros(8,dtype=int);target[[0,6]]=1
    row=int(np.flatnonzero((labels[source]==target).all(1))[0])
    ids=donors[row,:2]
    components=np.stack([orient(maps[i],t) for i,t in zip(ids,transforms[row,:2])])
    synthetic=combine(components); shared=synthetic>0; a,b=components==2
    provenance=np.zeros((52,52),dtype=np.uint8);provenance[shared]=1
    provenance[shared&a]=2;provenance[shared&b]=3;provenance[shared&a&b]=4
    original=orient(maps[source[row]],trace["8811_source_transform"][row])
    colors=ListedColormap([WHITE,PALE,INK,GOLD,"#048A81"])
    fig,axes=plt.subplots(1,4,figsize=(9,2.9),layout="constrained")
    samples=[components[0],components[1],provenance,original]
    names=["a   Center donor","b   Scratch donor","c   Constructed pair","d   Observed pair"]
    for k,(ax,img,title) in enumerate(zip(axes,samples,names)):
        cm=colors if k==2 else ListedColormap([WHITE,PALE,GOLD if k==1 else INK])
        ax.imshow(img,cmap=cm,vmin=0,vmax=4 if k==2 else 2,interpolation="nearest")
        ax.set_title(title,fontsize=9.4,loc="left",fontweight="bold");ax.set_xticks([]);ax.set_yticks([])
        for sp in ax.spines.values():sp.set_visible(False)
        ax.set_xlabel(([f"Row {ids[0]}",f"Row {ids[1]}","Union on shared dies",f"Row {source[row]}"])[k],fontsize=8)
    write(fig,"donor_plate.png")
    follow=json.loads((out/"followup.json").read_text())
    names=["joint_102","joint_138","independent_102","independent_138","independent_102_matched"]
    mixtures=list(follow["models"]["joint_102"]["mixture_results"])
    matrix=np.array([[100*follow["models"][m]["mixture_results"][k]["exact"] for m in names] for k in mixtures])
    fig,ax=plt.subplots(figsize=(8.5,3),layout="constrained")
    cmap=LinearSegmentedColormap.from_list("study",[WHITE,"#DFCFAB","#64858E",INK])
    ax.imshow(matrix,cmap=cmap,vmin=0,vmax=65,aspect="auto")
    for i in range(matrix.shape[0]):
        for j0 in range(matrix.shape[1]):
            ax.text(j0,i,f"{matrix[i,j0]:.1f}",ha="center",va="center",
                    color=WHITE if matrix[i,j0]>40 else INK,fontweight="bold")
    ax.set_xticks(range(5),["Joint","Joint\n+ strips","Separate","Separate\n+ strips","Separate\n25 / label"])
    ax.set_yticks(range(4),[k.replace(" + Loc + Scratch","")+f"  (n={follow['models']['joint_102']['mixture_results'][k]['n']})" for k in mixtures])
    ax.tick_params(length=0);ax.set_xlabel("Exact recovery (%)  ·  every row also contains Loc and Scratch")
    for sp in ax.spines.values():sp.set_visible(False)
    write(fig,"mixture_matrix.png")
    comp=json.loads((out/"composition.json").read_text())
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.1),layout="constrained")
    for ax,metric,title in zip(axes,("four","other"),("Four-pattern maps (n = 651)","Other maps (n = 5,349)")):
        vals=np.array([[100*r["models"][arm][metric]["exact"] for arm in ARMS] for r in comp["runs"]])
        for v in vals:ax.plot(range(3),v,color="#9DABB1",lw=1,marker="o",ms=3)
        ax.plot(range(3),vals.mean(0),color=INK,lw=2.8,marker="o",ms=6)
        for j0,v in enumerate(vals.mean(0)):ax.annotate(f"{v:.1f}",(j0,v),xytext=(2,7),textcoords="offset points",color=INK,fontweight="bold")
        ax.set(xticks=range(3),xticklabels=["Original","Resampled","Composed"],ylabel="All labels correct (%)",title=title,
               xlim=(-.18,2.25),ylim=(min(vals.ravel())-2,max(vals.ravel())+3))
        ax.grid(axis="y",alpha=.15);ax.set_axisbelow(True)
    write(fig,"composition_pairs.png")
    result={"case_id":e["row_id"],"angle":15*j,"strip":int(strip),"failing":failed.tolist(),"tested":total.tolist(),
            "sustained":float(fraction),"donor_rows":ids.tolist(),"observed_row":int(source[row]),"example_seed":SEEDS[0]}
    (out/"plate_sources.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    render()
