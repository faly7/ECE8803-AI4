# Mixed wafer defects and selective review

**ECE 8803-AI4 · Fahd Aly · Georgia Tech**

Which wafer maps should an inspection engineer review? This project recognizes co-occurring defect patterns on electrical die maps (MixedWM38 and WM-811K), measures where models fail on unfamiliar mixtures, and adapts a compact CNN to new production lots with calibrated alarm targets.

| | |
|---|---|
| Live demo | [huggingface.co/spaces/FahdAly/wafer-pattern-review](https://huggingface.co/spaces/FahdAly/wafer-pattern-review) |
| Final paper (3 pages, IEEE) | [deliverables/Final_Paper.pdf](deliverables/Final_Paper.pdf) |
| Slides | [deliverables/Presentation.pptx](deliverables/Presentation.pptx) |
| Executed notebook | [Wafer_Review.ipynb](Wafer_Review.ipynb) |
| Data sources and checks | [DATA.md](DATA.md) |

## Results

Ten-model ensembles on 27,104 reserved WM-811K maps (4,219 defective, 22,885 normal) at a 10% normal-alarm target:

| Ensemble | Defects flagged and named | Normal maps flagged | Four-pattern source maps recovered |
|---|---:|---:|---:|
| Feature forest | 78.2% | 9.3% | 50.8% |
| Adapted CNN | 87.3% | 9.8% | 74.2% |

Scratch remains the weakest pattern at 42.2% identification. Details and intervals are in the paper.

## Repository layout

| Path | Contents |
|---|---|
| `wafer_review/` | Data preparation, models, evaluation and figures |
| `protocol/` | Study protocols, written before each evaluation |
| `results/` | Metrics, predictions and verification records |
| `model/` | Trained models with hash manifests |
| `app.py`, `deployment/` | Gradio demo and its hosting setup |
| `tests/` | Test suite |

## Reproduce

Use Python 3.11. The datasets are downloaded separately and checked by hash (see [DATA.md](DATA.md)); set `WAFER_DATA` or `WAFER_EXTERNAL_DATA` to reuse archives you already have.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-study.txt
```

Then run all cells of `Wafer_Review.ipynb`, which repeats the data audit, rebuilds the comparisons and figures, and verifies the saved predictions. The same steps are listed below as commands, ending with the tests. Saved checkpoints evaluate on CPU; retraining the expanded CNNs uses Apple Metal. `requirements.lock` records the exact environment.

<details>
<summary>Full command sequence</summary>

```bash
python -m wafer_review.data
python -m wafer_review.study
python -m wafer_review.figures
python -m wafer_review.validate
python -m wafer_review.followup
python -m wafer_review.research_figures
python -m wafer_review.verify_followup
python -m wafer_review.composition
python -m wafer_review.plates
python -m wafer_review.talk_figures
python -m wafer_review.verify_composition
python -m wafer_review.literature
python -m wafer_review.image_model
python -m wafer_review.learned_figures
python -m wafer_review.near_duplicates
python -m wafer_review.alarm_calibration
python -m wafer_review.visual_explanations
python -m wafer_review.verify_visual_explanations
python -m wafer_review.expanded_data
python -m wafer_review.expanded_splits
python -m pytest -q
```

</details>

## Run the demo locally

```bash
python -m pip install -r requirements.txt
python app.py
```

Pick a held-out map or upload a 52 × 52 CSV or NPY ([example](data/example-ring.csv)) and choose a 1, 5, 10 or 20% normal-alarm target. Each target is set on separate calibration lots and describes normal calibration maps, not arbitrary uploads.
