# Mixed wafer defects and selective review

**ECE 8803-AI4 · AI for Semiconductors · Fahd Aly**

Which completed wafer maps should an inspection engineer refer for review? The study compares a spatial engineering rule with learned multi-label classifiers, counts missed defects at a fixed review workload, and measures failure when a defect mixture is missing from training.

On the reserved 7,378 maps, the 102-feature forest correctly predicts the entire label set for 5,874 maps (79.6%). At 20% review, calibrated ranking leaves 63.3 accepted maps with a missed pattern per 1,000 inputs, compared with 67.0 for raw confidence. Under the four-pattern holdout, the forest correctly labels 4 of 800 mixtures. The matched-size control that sees those mixtures during training correctly labels 642.

The research follow-up examines a specific failure mechanism. On 651 previously explored development maps with unfamiliar four-defect mixtures, separate 102-feature detectors recovered 243 combinations, versus three for the joint forest. At a matched total of 200 trees, the independent control recovered 227. The external WM-811K transfer check includes 25,896 maps across 1,618 lots. The original final model remains the artifact served by Gradio. [Follow-up design](protocol/FOLLOWUP.md) · [Results](results/followup.json)

| Deliverable | Location |
|---|---|
| Executed Jupyter walkthrough | [Wafer_Review.ipynb](Wafer_Review.ipynb) |
| Frozen protocol and partitions | [PROTOCOL.md](protocol/PROTOCOL.md) |
| Data origin, units, label order and exclusions | [DATA.md](DATA.md) |
| Written findings | [Report](deliverables/Report.pdf) |
| Presentation with speaker notes | [Presentation](deliverables/Presentation.pptx) |
| Gradio interface | [app.py](app.py) |
| Reference results and predictions | [results](results/) |
| Test suite | [tests](tests/) |

In the three-seed extension, the original independent forests averaged 38.2% complete recovery on the 651 four-pattern development maps. Resampling averaged 28.0% and composing training donors averaged 25.9%. The paired difference between composition and resampling was −2.10 percentage points (95% interval −4.30 to +0.05). The prespecified adoption criterion was not met. [Experiment design](protocol/COMPOSITION.md) · [Results](results/composition.json)

A compact CNN trained on the same original maps improved four-pattern recovery to 55.5% (+17.26 points, paired 95% interval +13.93 to +20.43). Retained missed maps at the same 20% development review budget fell from 79.3 to 32.1 per 1,000. At the fixed 0.5 cutoff, the normal flag rate on WM-811K rose from 11.4% to 24.8%. At a nominal 10% normal-alarm target, separate lot calibration yielded 21.2% versus 17.8% correctly identified and flagged defective maps; the difference interval includes zero. The spatial and pooled CNNs had comparable four-pattern recovery. These research models remain exploratory. [Image-model protocol](protocol/IMAGE_MODEL.md) · [Model results](results/image_model.json) · [Held-out lot decisions](results/alarm_calibration.json)

## Reproduce the study

Use Python 3.11 in a fresh environment from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-study.txt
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
python -m pytest -q
```

To reuse an existing archive, set `WAFER_DATA` to its full path before running the commands. The loader validates its hash. Running all cells of `Wafer_Review.ipynb` in the project environment performs the data audit, retrains the frozen comparators, reproduces figures, reloads the saved model, and independently verifies the final predictions. The exact authoring environment is recorded in `requirements.lock`.

The extended notebook also runs the detector ablations, the external transfer check, density-matched filtering, orientation averaging, and six CPU convolutional-network fits. Set `WAFER_EXTERNAL_DATA` to reuse the WM-811K subset. Otherwise the follow-up retrieves the instructor’s file into `data/wm811k_dev.npz` and validates its digest. The private GT-folder handoff includes both data archives in `data/`. PyTorch is a study dependency. The Gradio serving environment uses the original forest without loading PyTorch.

## Run the demo

```bash
python app.py
```

Open the local address printed by Gradio. Choose an illustrative map or upload a 52 × 52 CSV or numeric NPY file. [Example CSV](data/example-ring.csv)

The hosting manifest and launch instructions are in [DEPLOYMENT.md](DEPLOYMENT.md).

The displayed estimate concerns correctness of the entire eight-label prediction. The application refers a map when that estimate falls below 0.5852. This threshold was set on 3,000 policy maps. It referred 19.1% of the final test. The separate matched-workload experiment reviews exactly 1,476 of 7,378 maps. Its retained accuracy is 87.0%.

## Evidence and scope

The data audit identifies exact rotational/reflection duplicates before splitting. Training, calibration, threshold setting and final evaluation use distinct groups. The model comparison includes the spatial library, logistic regression, a 38-feature forest, and the proposed 102-feature forest. A second experiment withholds all four-defect mixtures and controls training-set size. We quantify missed patterns and unnecessary referrals on the benchmark. Lot-level reliability and actual fab savings require operational measurements.

The trained model is bundled for immediate inference. Only load the model distributed with its verified manifest. The source archive is obtained separately from the dataset authors. Codex assisted with implementation, experiment execution, drafting and validation.
