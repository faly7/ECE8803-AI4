import hashlib
import io
import json
import os
import urllib.parse
import urllib.request
import zipfile
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DESIGN = json.loads((ROOT / "protocol/design.json").read_text())
LABELS = tuple(DESIGN["classes"])
DOWNLOAD = "https://drive.google.com/uc?export=download&id=1M59pX-lPqL9APBIbp2AKQRTvngeUK8Va"


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class PublicDownloadForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.action = None
        self.fields = {}

    def handle_starttag(self, tag, values):
        values = dict(values)
        if tag == "form":
            self.action = values.get("action")
        if tag == "input" and values.get("name"):
            self.fields[values["name"]] = values.get("value", "")


def dataset_path():
    return Path(os.environ.get("WAFER_DATA", ROOT / "data/MixedWM38.npz")).expanduser()


def fetch_dataset(path=None):
    path = Path(path or dataset_path())
    if path.exists():
        if file_hash(path) != DESIGN["dataset_sha256"]:
            raise ValueError("Existing archive differs from the frozen source digest.")
        return path
    with urllib.request.urlopen(DOWNLOAD, timeout=60) as response:
        form = PublicDownloadForm()
        form.feed(response.read(20000).decode())
    if urllib.parse.urlparse(form.action or "").hostname != "drive.usercontent.google.com":
        raise RuntimeError("Open the authors’ dataset link in DATA.md and select MixedWM38.npz.")
    url = form.action + "?" + urllib.parse.urlencode(form.fields)
    with urllib.request.urlopen(url, timeout=120) as response:
        content = response.read(412387227)
    if hashlib.sha256(content).hexdigest() != DESIGN["dataset_sha256"]:
        raise ValueError("Downloaded archive differs from the frozen source digest.")
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive integrity check failed.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as target:
        target.write(content)
    return path


def validate_map(values):
    array = np.asarray(values)
    if array.shape != (52, 52):
        raise ValueError("Supply one 52 × 52 wafer map.")
    if array.dtype.kind not in "iuf" or not np.isin(array, [0, 1, 2]).all():
        raise ValueError("Use only 0 (outside), 1 (passing die), and 2 (failing die).")
    if not np.any(array > 0):
        raise ValueError("The map must contain at least one die.")
    return array.astype(np.uint8, copy=False)


# One key per map regardless of rotation or reflection, used to find duplicates.
def canonical_key(image):
    rotations = [np.rot90(image, k) for k in range(4)]
    return min(hashlib.sha256(view.tobytes()).digest()
               for rotation in rotations for view in (rotation, np.fliplr(rotation)))


def load_study():
    path = dataset_path()
    if not path.is_file() or file_hash(path) != DESIGN["dataset_sha256"]:
        raise ValueError("Set WAFER_DATA to the verified archive or run python -m wafer_review.data.")
    split_path = ROOT / "protocol/splits.npz"
    if file_hash(split_path) != DESIGN["splits_sha256"]:
        raise ValueError("Partition manifest differs from the frozen protocol.")
    with np.load(path, allow_pickle=False) as archive:
        raw = archive["arr_0"]
        y = archive["arr_1"]
        if raw.shape != (38015, 52, 52) or y.shape != (38015, 8) or not np.isin(y, [0, 1]).all():
            raise ValueError("Unexpected archive schema.")
        valid = ((raw >= 0) & (raw <= 2)).all(axis=(1, 2)) & (raw > 0).any(axis=(1, 2))
        maps = raw.astype(np.uint8)
    del raw
    groups = {}
    for i in np.flatnonzero(valid):
        groups.setdefault(canonical_key(maps[i]), []).append(int(i))
    representatives = []
    conflicts = 0
    for indices in groups.values():
        if np.all(y[indices] == y[indices[0]]):
            representatives.append(indices[0])
        else:
            conflicts += len(indices)
    with np.load(split_path, allow_pickle=False) as manifest:
        split = {name: manifest[name].copy() for name in manifest.files}
    partitioned = np.concatenate([split[n] for n in ("train", "calibration", "policy", "test")])
    if not np.array_equal(np.sort(representatives), np.sort(partitioned)):
        raise ValueError("Duplicate audit and frozen partitions disagree.")
    if not set(split["matched_control"]).issubset(split["train"]) or any(
        len(split[n]) != size for n, size in DESIGN["split_counts"].items()
    ):
        raise ValueError("Partition counts or stress-control membership failed.")
    audit = dict(source_rows=len(y), invalid_maps=int((~valid).sum()),
                 redundant_maps=int(sum(len(ids) - 1 for ids in groups.values())),
                 conflicting_maps=conflicts, representatives=len(representatives),
                 labelled_combinations=len(np.unique(y, axis=0)), partitions=DESIGN["split_counts"])
    return maps, y.astype(np.uint8), split, audit


if __name__ == "__main__":
    print(fetch_dataset())
