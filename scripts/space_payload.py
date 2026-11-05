import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "README.md": "deployment/Space.md", "app.py": "app.py", "requirements.txt": "requirements.txt",
    "protocol/design.json": "protocol/design.json", "model/manifest.json": "model/manifest.json",
    "model/review.joblib": "model/review.joblib", "wafer_review/__init__.py": "wafer_review/__init__.py",
    "wafer_review/data.py": "wafer_review/data.py", "wafer_review/model.py": "wafer_review/model.py",
    "wafer_review/examples.py": "wafer_review/examples.py", "data/example-ring.csv": "data/example-ring.csv",
}
for module in ("candidate","image_model","composition","followup","literature","study"):
    FILES[f"wafer_review/{module}.py"]=f"wafer_review/{module}.py"
FILES["model/candidate_manifest.json"]="model/candidate_manifest.json"
FILES["data/adapted_examples.npz"]="data/adapted_examples.npz"
candidate=json.loads((ROOT/"model/candidate_manifest.json").read_text())
for model in candidate["models"]:
    FILES[model["path"]]=model["path"]


def main():
    parser = argparse.ArgumentParser(description="Inspect the serving payload or publish it to a new Hugging Face Space.")
    parser.add_argument("--publish", metavar="ACCOUNT/SPACE")
    parser.add_argument("--public", action="store_true", help="Make the new Space visible publicly.")
    args = parser.parse_args()
    manifest={name:{"bytes":(ROOT/src).stat().st_size,
                    "sha256":hashlib.sha256((ROOT/src).read_bytes()).hexdigest()} for name,src in FILES.items()}
    model=json.loads((ROOT/"model/manifest.json").read_text())
    assert model["sha256"] == manifest["model/review.joblib"]["sha256"]
    for row in candidate["models"]:
        assert row["sha256"]==manifest[row["path"]]["sha256"]
    assert candidate["examples"]["sha256"]==manifest[candidate["examples"]["path"]]["sha256"]
    if not args.publish:
        print(json.dumps(manifest,indent=2))
        return
    api=HfApi()
    api.whoami()
    repo=api.create_repo(args.publish,repo_type="space",space_sdk="gradio",
                         space_hardware="cpu-basic",private=not args.public,exist_ok=False)
    print(repo.url,flush=True)
    info=api.repo_info(args.publish,repo_type="space")
    operations=[CommitOperationAdd(path_in_repo=name,path_or_fileobj=str(ROOT/src)) for name,src in FILES.items()]
    receipt=api.create_commit(args.publish,repo_type="space",operations=operations,
                              parent_commit=info.sha,commit_message="Deploy the frozen wafer review model and interface")
    print(receipt.commit_url)


if __name__=="__main__":
    main()
