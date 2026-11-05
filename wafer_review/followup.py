import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .data import LABELS, ROOT, canonical_key, file_hash, load_study
from .model import bits, features, forest, probabilities
from .study import classification


EXTERNAL_SHA = "5a549fdcad6dda432cde6534b6ffe03e11e8856e2d9aa4fc7caa9d8d5e1cece7"
SPLIT_SHA = "a73e19203170dee4d56cf630fd248c6aae22ace38287b231c34d99495c4c88a6"
EXTERNAL_URL = "https://raw.githubusercontent.com/aikhan123/khan-lab-website/main/AI4Semi/notebooks/Module%203%20Defect%20Classification/wm811k_dev.npz"
METHODS = ("joint_102","joint_138","independent_102","independent_138")


def strip_indices():
    y,x=np.indices((52,52))-25.5
    bins=[]
    for angle in np.arange(12)*np.pi/12:
        normal=x*np.cos(angle)+y*np.sin(angle)
        parallel=-x*np.sin(angle)+y*np.cos(angle)
        strip=np.floor(normal/1.5+.5).astype(int)+27
        segment=np.digitize(parallel,[-7,7])
        bins.append((3*strip+segment).ravel())
    return bins


STRIPS=strip_indices()


def directional_features(images):
    output=np.empty((len(images),36),dtype=float)
    for index,image in enumerate(images):
        die=image.ravel()>0
        fail=image.ravel()==2
        values=[]
        for bins in STRIPS:
            n=np.bincount(bins[die],minlength=165).reshape(55,3)
            k=np.bincount(bins[fail],minlength=165).reshape(55,3)
            eligible=n.sum(1)>=20
            density=k.sum(1)/np.maximum(n.sum(1),1)
            long=np.all(n>=4,axis=1)
            sustained=(k/np.maximum(n,1)).min(1)
            values.extend((density[eligible].max(initial=0),sustained[long].max(initial=0),
                           float((density[eligible]>.4).mean()) if eligible.any() else 0.0))
        output[index]=values
    return output


def full_features(images):
    return np.column_stack((features(images),directional_features(images)))


class LotGroups:
    def __init__(self,lots):
        self.parent={str(lot):str(lot) for lot in lots}

    def root(self,lot):
        while self.parent[lot]!=lot:
            self.parent[lot]=self.parent[self.parent[lot]]
            lot=self.parent[lot]
        return lot

    def link(self,a,b):
        self.parent[self.root(b)]=self.root(a)


def transfer_data(train_images):
    path=Path(os.environ.get("WAFER_EXTERNAL_DATA",ROOT/"data/wm811k_dev.npz"))
    if not path.exists():
        import hashlib
        with urllib.request.urlopen(EXTERNAL_URL,timeout=60) as source:
            raw_bytes=source.read(5806327)
        if hashlib.sha256(raw_bytes).hexdigest()!=EXTERNAL_SHA:
            raise ValueError("Downloaded external benchmark differs from the frozen source.")
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as target:
            target.write(raw_bytes)
    if not path.is_file() or file_hash(path)!=EXTERNAL_SHA:
        raise ValueError("Set WAFER_EXTERNAL_DATA to the course wm811k_dev.npz with the published project digest.")
    with np.load(path,allow_pickle=False) as source:
        raw,labels,lots,ids=(source[n] for n in ("X","y","lot","idx"))
    if raw.shape!=(25956,64,64) or not set(labels).issubset(set(LABELS)|{"none"}):
        raise ValueError("External source schema changed.")
    idx=np.floor((np.arange(52)+.5)*64/52).astype(int)
    maps=raw[:,idx][:,:,idx]
    valid=np.isin(maps,[0,1,2]).all(axis=(1,2))&(maps>0).any(axis=(1,2))
    training_keys={canonical_key(x) for x in train_images}
    groups={}
    for i in np.flatnonzero(valid):
        groups.setdefault(canonical_key(maps[i]),[]).append(int(i))
    linked=LotGroups(np.unique(lots))
    keep=[]
    cross=conflicts=redundant=0
    for key,rows in groups.items():
        if key in training_keys:
            cross+=len(rows)
            continue
        if len(set(labels[rows]))>1:
            conflicts+=len(rows)
            continue
        for row in rows[1:]:
            linked.link(str(lots[rows[0]]),str(lots[row]))
        keep.append(rows[0])
        redundant+=len(rows)-1
    keep=np.array(sorted(keep))
    clusters=np.asarray([linked.root(str(lot)) for lot in lots[keep]])
    audit=dict(source_rows=len(raw),source_lots=len(np.unique(lots)),invalid=int((~valid).sum()),cross_source_matches=cross,
               conflicting_rows=conflicts,redundant_rows=redundant,retained=len(keep),retained_lots=len(np.unique(lots[keep])),
               bootstrap_clusters=len(np.unique(clusters)),sha256=EXTERNAL_SHA)
    return maps[keep],labels[keep],ids[keep],clusters,audit


def external_metrics(p,label):
    defective=label!="none"
    named=np.array([LABELS.index(x) if x!="none" else -1 for x in label])
    predictions=bits(p)
    top=np.argmax(p,axis=1)==named
    recalled=predictions[np.arange(len(p)),np.maximum(named,0)].astype(bool)
    return dict(rows=len(label),defective=int(defective.sum()),normal=int((~defective).sum()),
                top1_given_defect=float(top[defective].mean()),
                annotated_pattern_recall=float(recalled[defective].mean()),
                normal_flag_rate=float(predictions[~defective].any(1).mean()),
                per_pattern={name:dict(support=int((named==j).sum()),
                    top1_recall=float(top[named==j].mean()),presence_recall=float(recalled[named==j].mean())) for j,name in enumerate(LABELS)})


def paired_cluster_interval(delta,eligible,cluster):
    _,inverse=np.unique(cluster,return_inverse=True)
    n=np.bincount(inverse,weights=eligible.astype(float))
    s=np.bincount(inverse,weights=delta*eligible)
    rng=np.random.default_rng(8831)
    draws=[]
    for _ in range(2000):
        sample=rng.integers(len(n),size=len(n)); denom=n[sample].sum()
        if denom:draws.append(100*s[sample].sum()/denom)
    return dict(difference_pp=float(100*s.sum()/n.sum()),interval_95=np.percentile(draws,[2.5,97.5]).tolist())


def run():
    source=ROOT/"protocol/followup_splits.npz"
    assert file_hash(source)==SPLIT_SHA
    maps,y,splits,_=load_study()
    with np.load(source,allow_pickle=False) as manifest:
        train,assessment=manifest["train"],manifest["assessment"]
    train=train[y[train].sum(1)<4]
    assert not set(train)&set(assessment) and not set(np.r_[train,assessment])&set(splits["test"])
    four=y[assessment].sum(1)==4
    ext,annotations,external_ids,clusters,audit=transfer_data(maps[train])
    start=time.perf_counter()
    xt,xa,xe=(full_features(x) for x in (maps[train],maps[assessment],ext))
    artifact={"train":train,"assessment":assessment,"truth":y[assessment],"four":four,
              "external_labels":annotations,"external_ids":external_ids,"clusters":clusters}
    report={"design":"protocol/FOLLOWUP.md","status":"Exploratory development study and separately frozen external transfer",
            "training_rows":len(train),"assessment_rows":len(assessment),"four_defect_rows":int(four.sum()),
            "external":audit,"feature_seconds":time.perf_counter()-start,"models":{}}
    with threadpool_limits(limits=1):
        for name in (*METHODS,"independent_102_matched"):
            count=int(name.split("_")[1])
            start=time.perf_counter()
            if name.startswith("joint"):
                estimator=forest().fit(xt[:,:count],y[train])
                pa,pe=(probabilities(estimator,x[:,:count]) for x in (xa,xe))
                del estimator
            else:
                pa=np.zeros((len(xa),8));pe=np.zeros((len(xe),8))
                for j in range(8):
                    estimator=forest()
                    if name.endswith("_matched"):
                        estimator.set_params(n_estimators=25)
                    estimator.fit(xt[:,:count],y[train,j])
                    pa[:,j]=estimator.predict_proba(xa[:,:count])[:,1]
                    pe[:,j]=estimator.predict_proba(xe[:,:count])[:,1]
                del estimator
            pred=bits(pa)
            artifact[name+"_development_p"]=pa
            artifact[name+"_external_p"]=pe
            combos={}
            for pattern in np.unique(y[assessment][four],axis=0):
                mask=np.all(y[assessment]==pattern,axis=1)
                combos[" + ".join(n for n,b in zip(LABELS,pattern) if b)]=classification(y[assessment][mask],pred[mask])
            report["models"][name]=dict(four=classification(y[assessment][four],pred[four]),other=classification(y[assessment][~four],pred[~four]),
                                       mixture_results=combos,external=external_metrics(pe,annotations),fit_and_predict_seconds=time.perf_counter()-start)
            print(name,"complete combinations correct",report["models"][name]["four"]["correct"],
                  "of",int(four.sum()),flush=True)
    old,new="joint_102","independent_138"
    delta=np.all(bits(artifact[new+"_development_p"])==y[assessment],1).astype(int)-np.all(bits(artifact[old+"_development_p"])==y[assessment],1).astype(int)
    rng=np.random.default_rng(8831)
    strata=[np.flatnonzero(np.all(y[assessment]==v,1)) for v in np.unique(y[assessment][four],axis=0)]
    draws=[100*delta[np.concatenate([rng.choice(g,len(g),replace=True) for g in strata])].mean() for _ in range(2000)]
    report["mixed_paired_difference"]={"difference_pp":100*float(delta[four].mean()),"interval_95":np.percentile(draws,[2.5,97.5]).tolist()}
    named=np.array([LABELS.index(v) if v!="none" else -1 for v in annotations])
    po,pn=artifact[old+"_external_p"],artifact[new+"_external_p"]
    delta=(pn.argmax(1)==named).astype(int)-(po.argmax(1)==named).astype(int)
    report["external_top1_difference"]=paired_cluster_interval(delta,named>=0,clusters)
    excess=bits(pn).any(1).astype(int)-bits(po).any(1).astype(int)
    report["external_normal_flag_difference"]=paired_cluster_interval(excess,named<0,clusters)
    np.savez_compressed(ROOT/"results/followup_predictions.npz",**artifact)
    (ROOT/"results/followup.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


if __name__=="__main__":
    run()
