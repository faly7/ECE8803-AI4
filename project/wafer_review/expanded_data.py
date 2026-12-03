import json
import shutil
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
import numpy as np

from .data import ROOT, file_hash
from .legacy_wafer import LegacyArray, read_legacy


RAW_SHA="1d04fccb3dd3176b276878b926b20fead7e077c5751e4d353ea9741a5e7b5c65"
ARCHIVE_SHA="389b5325a040d6e6ce0b36dadd37420b0b26e523d3dddf2ea6ba892aaddd1599"
ARCHIVE_URL="https://media.githubusercontent.com/media/Ad1thh/semiconductor-defect-classification/64ce378d02f9d779b0095c072cf995b4ae9bc2c2/LSWMD.pkl.zip"


def fetch_raw():
    folder=ROOT/"data"
    folder.mkdir(exist_ok=True)
    archive=folder/"wm811k_source.zip"
    raw=folder/"LSWMD.pkl"
    if raw.exists() and file_hash(raw)==RAW_SHA:
        return raw
    if not archive.exists():
        with urllib.request.urlopen(ARCHIVE_URL,timeout=60) as response,archive.open("wb") as output:
            shutil.copyfileobj(response,output,1024*1024)
    if file_hash(archive)!=ARCHIVE_SHA:
        raise ValueError("The source archive failed its published digest check.")
    with zipfile.ZipFile(archive) as source:
        if source.getinfo("LSWMD.pkl").file_size!=2095505977:
            raise ValueError("Unexpected source archive contents.")
        with source.open("LSWMD.pkl") as member,raw.open("wb") as output:
            shutil.copyfileobj(member,output,1024*1024)
    if file_hash(raw)!=RAW_SHA:
        raise ValueError("The unpacked data failed its published digest check.")
    return raw


def columns(frame):
    manager=frame.state["_data"].state
    output={}
    for values,index in zip(manager[1],manager[2]):
        names=index.state["data"].values()
        assert len(names)==values.shape[0] and values.shape[1]==811457
        decoded=values.values()
        for i,name in enumerate(names):
            output[str(name)]=decoded[i*values.shape[1]:(i+1)*values.shape[1]] if isinstance(decoded,list) else decoded[i]
    return output


def label_text(value):
    if isinstance(value,LegacyArray):
        value=value.values()
    if isinstance(value,np.ndarray):
        return str(value.flat[0]) if value.size else ""
    if isinstance(value,list):
        return label_text(value[0]) if value else ""
    return str(value)


# Candidate 64 x 64 conversions. "course" matches the instructor's subset: transpose, then
# max-pool when both sides are at least 64, otherwise take the first index of each bin.
def resize(image,kind):
    if kind=="course":
        image=image.T
        row=np.floor(np.arange(64)*image.shape[0]/64).astype(int)
        column=np.floor(np.arange(64)*image.shape[1]/64).astype(int)
        if min(image.shape)>=64:
            return np.maximum.reduceat(np.maximum.reduceat(image,row,axis=0),column,axis=1)
        return image[row][:,column]
    if kind.endswith("_transpose"):
        image=image.T
        kind=kind.removesuffix("_transpose")
    indices=[]
    for length in image.shape:
        if kind=="center":
            index=np.floor((np.arange(64)+.5)*length/64)
        elif kind=="origin":
            index=np.floor(np.arange(64)*length/64)
        elif kind=="endpoint":
            index=np.floor(np.linspace(0,length-1,64)+.5)
        else:
            raise ValueError("Unknown fixed resampling rule.")
        indices.append(index.astype(int))
    return image[indices[0]][:,indices[1]]


def prepare(raw_path,course_path):
    if file_hash(raw_path)!=RAW_SHA:
        raise ValueError("The raw archive differs from the verified public source.")
    frame=read_legacy(raw_path)
    data=columns(frame)
    assert {"waferMap","dieSize","lotName","waferIndex","failureType"}.issubset(data)
    labels=np.asarray([label_text(value) for value in data["failureType"]])
    lots=np.asarray(data["lotName"],dtype=str)
    counts=Counter(labels)
    assert counts[""]==638507 and sum(v for k,v in counts.items() if k)==172950
    ids=np.flatnonzero(labels!="")
    native=[data["waferMap"][row].values() for row in ids]
    shapes=np.asarray([image.shape for image in native],dtype=np.int32)
    offsets=np.r_[0,np.cumsum([image.size for image in native])]
    np.savez_compressed(ROOT/"data/wm811k_native.npz",pixels=np.concatenate([image.ravel() for image in native]),
                        offsets=offsets,shapes=shapes,y=labels[ids],lot=lots[ids],idx=ids)
    with np.load(course_path,allow_pickle=False) as course:
        known={name:course[name] for name in course.files}
    assert len(known["idx"])==25956
    np.testing.assert_array_equal(labels[known["idx"]],known["y"])
    np.testing.assert_array_equal(lots[known["idx"]],known["lot"])
    # Keep only the rule that reproduces every course map exactly.
    candidates={key:0 for key in ("center","origin","endpoint","center_transpose","origin_transpose","endpoint_transpose","course")}
    for i,row in enumerate(known["idx"]):
        image=data["waferMap"][int(row)].values()
        for rule in candidates:
            candidates[rule]+=int(np.array_equal(resize(image,rule),known["X"][i]))
    matches=[key for key,value in candidates.items() if value==len(known["idx"])]
    if len(matches)!=1:
        raise ValueError(f"Course preprocessing was not uniquely reproduced: {candidates}")
    rule=matches[0]
    maps=np.empty((len(ids),64,64),dtype=np.uint8)
    shapes=np.empty((len(ids),2),dtype=np.uint16)
    for i,row in enumerate(ids):
        image=data["waferMap"][row].values()
        if image.ndim!=2 or not np.isin(image,(0,1,2)).all():
            raise ValueError(f"Unexpected wafer codes at row {row}.")
        shapes[i]=image.shape
        maps[i]=resize(image,rule)
    dataset=ROOT/"data/wm811k_full.npz"
    np.savez_compressed(dataset,X=maps,y=labels[ids],lot=lots[ids],idx=ids,original_shape=shapes)
    report=dict(source=ARCHIVE_URL,archive_sha256=ARCHIVE_SHA,raw_sha256=RAW_SHA,original_columns=sorted(data),total_rows=len(labels),
                labeled_rows=len(ids),unlabeled_rows=int(counts[""]),total_lots=len(set(lots)),
                labeled_lots=len(set(lots[ids])),class_counts={k:int(v) for k,v in counts.items() if k},
                known_course_rows_matched=len(known["idx"]),resampling=rule,
                resampling_matches=candidates,prepared_sha256=file_hash(dataset))
    (ROOT/"results/expanded_data_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__=="__main__":
    import sys
    raw=Path(sys.argv[1]) if len(sys.argv)>1 else fetch_raw()
    course=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/"data/wm811k_dev.npz"
    prepare(raw,course)
