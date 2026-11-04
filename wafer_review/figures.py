import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from .data import ROOT, dataset_path

BLUE, RUST, TEAL = "#215c77", "#b9522d", "#23816c"


def figures(output=None, data=None):
    folder = Path(output or ROOT)
    target = folder / "results"
    m = json.loads((target / "metrics.json").read_text())
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    models = ["templates", "logistic_38", "forest_38", "forest_102"]
    fig, ax = plt.subplots(figsize=(7.3, 3.4), layout="constrained")
    x = np.arange(4)
    for offset, metric, label, color in [(-.19,"exact","All eight labels correct",BLUE),(.19,"macro_f1","Macro-F1",TEAL)]:
        bars = ax.bar(x + offset, [m["classification"][n][metric]*100 for n in models], .38, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.set(ylim=(0,112), ylabel="Score × 100", xticks=x, xticklabels=["Spatial library","Logistic","Forest · 38","Forest · 102"])
    ax.legend(loc="upper center", ncol=2, frameon=False)
    fig.savefig(target / "classification.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(9,3.25),layout="constrained")
    for name, label, color in [("failure_fraction","Failed-die fraction",RUST),("raw","Raw confidence",BLUE),("calibrated","Calibrated confidence",TEAL)]:
        curve = m["review"][name]
        for ax, key, scale in zip(axes, ("accepted_exact","misses_per_1000"), (100,1)):
            ax.plot([r["review_fraction"]*100 for r in curve], [r[key]*scale for r in curve], marker="o", label=label, color=color)
            ax.set_xlabel("Maps referred (%)")
    axes[0].set_ylabel("Correct retained label sets (%)")
    axes[1].set_ylabel("Retained maps with a missed pattern / 1,000")
    axes[0].legend(frameon=False,fontsize=8)
    fig.savefig(target / "review.png",dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5,3.1),layout="constrained")
    variants=["matched_seen","withheld"]
    values=[100*m["stress"]["models"][n]["four"]["exact"] for n in variants]
    bars=ax.barh([1,0],values,color=[TEAL,RUST],height=.46)
    ax.bar_label(bars,fmt="%.1f%%",padding=5)
    ax.set(yticks=[1,0],yticklabels=["Included in training","Withheld from training"],xlim=(0,105),xlabel="Complete label set correct (%)")
    fig.savefig(target/"shift.png",dpi=180)
    plt.close(fig)
    examples=m["stress"]["confident_errors"]
    if data is None:
        with np.load(dataset_path(),allow_pickle=False) as source:
            data=source["arr_0"][[e["row_id"] for e in examples]]
    fig, axes=plt.subplots(1,len(examples),figsize=(7.1,2.7),layout="constrained")
    for ax, image, e in zip(np.atleast_1d(axes),data,examples):
        ax.imshow(image,cmap=ListedColormap(["#f8f7f3","#82a3ad","#a94124"]),vmin=0,vmax=2,interpolation="nearest")
        ax.set_title(f"Row {e['row_id']}\nConfidence {e['correctness_estimate']:.0%}",fontsize=10)
        ax.axis("off")
    fig.savefig(target/"errors.png",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    figures()
