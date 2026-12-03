# Mixed wafer defects and selective review

**ECE 8803-AI4 · AI for Semiconductors · Fahd Aly**

Which completed wafer maps should an inspection engineer refer for review? The study compares a spatial engineering rule with learned multi-label classifiers, counts missed defects at a fixed review workload, and measures failure when a defect mixture is missing from training.

On the reserved 7,378 maps, the 102-feature forest correctly predicts the entire label set for 5,874 maps (79.6%). At 20% review, calibrated ranking leaves 63.3 accepted maps with a missed pattern per 1,000 inputs, compared with 67.0 for raw confidence. Under the four-pattern holdout, the forest correctly labels 4 of 800 mixtures. The matched-size control that sees those mixtures during training correctly labels 642.

The research follow-up examines a specific failure mechanism. On 651 previously explored development maps with unfamiliar four-defect mixtures, separate 102-feature detectors recovered 243 combinations, versus three for the joint forest. At a matched total of 200 trees, the independent control recovered 227. The external WM-811K transfer check includes 25,896 maps across 1,618 lots. Gradio retains this original forest alongside the selected expanded-study ensemble. [Follow-up design](protocol/FOLLOWUP.md) · [Results](results/followup.json)

| Deliverable | Location |
|---|---|
| Executed Jupyter walkthrough | [Wafer_Review.ipynb](Wafer_Review.ipynb) |
| Frozen protocol and partitions | [PROTOCOL.md](protocol/PROTOCOL.md) |
| Data origin, units, label order and exclusions | [DATA.md](DATA.md) |
| Final submission paper, four pages in IEEE format | [Final paper](deliverables/Final_Paper.pdf) |
| Written findings | [Report](deliverables/Report.pdf) |
| Presentation with speaker notes | [Presentation](deliverables/Presentation.pptx) |
| Shorter presentation for comparison, 15 slides | [Consolidated presentation](deliverables/Presentation_Consolidated.pptx) |
| Gradio interface | [app.py](app.py) |
| Reference results and predictions | [results](results/) |
| Test suite | [tests](tests/) |

For the final-paper requirement, submit `deliverables/Final_Paper.pdf`. It includes separate Problem Statement, Dataset, and Model sections, with results and references inside the four-page limit. `Report.pdf` retains the extended study and supplementary analysis.

In the three-seed extension, the original independent forests averaged 38.2% complete recovery on the 651 four-pattern development maps. Resampling averaged 28.0% and composing training donors averaged 25.9%. The paired difference between composition and resampling was −2.10 percentage points (95% interval −4.30 to +0.05). The prespecified adoption criterion was not met. [Experiment design](protocol/COMPOSITION.md) · [Results](results/composition.json)

A compact CNN trained on the same original maps improved four-pattern recovery to 55.5% (+17.26 points, paired 95% interval +13.93 to +20.43). Retained missed maps at the same 20% development review budget fell from 79.3 to 32.1 per 1,000. At the fixed 0.5 cutoff, the normal flag rate on WM-811K rose from 11.4% to 24.8%. At a nominal 10% normal-alarm target, separate lot calibration yielded 21.2% versus 17.8% correctly identified and flagged defective maps; the difference interval includes zero. The spatial and pooled CNNs had comparable four-pattern recovery. These research models remain exploratory. [Image-model protocol](protocol/IMAGE_MODEL.md) · [Model results](results/image_model.json) · [Held-out lot decisions](results/alarm_calibration.json)

## Additional lots and ten-seed confirmation

The expanded study verifies the full WM-811K archive against every course-subset map, then excludes all linked lot groups touching that previously inspected subset. It reserves 27,104 maps from 1,713 lots for a new test. The training pool contains 64,939 target maps alongside 15,614 source maps. Six confirmed CNN methods and a feature forest each use ten seeds. Five fine-tuning recipes first screen on three seeds; all 69 GPU fits finish before new-test scoring. The additional archive extends the same two dataset families.

| Ten-model ensemble | Defective maps flagged and correctly named | Normal maps flagged | Source four-pattern sets recovered |
|---|---:|---:|---:|
| Expanded feature forest | 78.2% | 9.3% | 50.8% |
| Selected adapted CNN | 87.3% | 9.8% | 74.2% |

The target denominators are 4,219 defective and 22,885 normal maps. Source recovery uses 651 development maps. Against matched observed-label fine-tuning, the selected ranking loss improves mean identification by 5.46 points across ten seeds (paired lot-bootstrap 95% interval 4.66 to 6.34). It preserves source recovery and passes the predeclared improvement criterion. The ten-model candidate identifies 384 more defective maps than ten forests (+9.10 points, 7.71 to 10.66) with 111 more normal flags (+0.49 points, −0.26 to 1.18). These ensemble contrasts are secondary. Scratch remains weak at 42.2% identification across 192 test maps.

The contribution is the controlled comparison, input/lot audit and source-preserving adaptation in this wafer setting. Partial-label and ranking losses are established techniques. This study does not establish a new architecture or state-of-the-art performance against papers using different splits. [Expansion protocol](protocol/EXPANSION.md) · [Refinement protocol](protocol/OVERNIGHT_REFINEMENT.md) · [Results](results/expanded_mps/evaluation.json) · [Independent verification](results/expanded_mps/verification.json)

## Reproduce the study

Use Python 3.11 in a fresh environment from this project folder.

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

The extended notebook also runs the detector ablations, the external transfer check, density-matched filtering, orientation averaging, and six CPU convolutional-network fits. Set `WAFER_EXTERNAL_DATA` to reuse the WM-811K subset. Otherwise the follow-up retrieves the instructor’s file into `data/wm811k_dev.npz` and validates its digest. The private GT-folder handoff includes the original archives and prepared full WM-811K arrays in `data/`. PyTorch supports both the study and the adapted Gradio detector.

The final five notebook sections verify the expanded data, reuse fingerprint-checked GPU checkpoints, recompute all held-out scores on CPU, regenerate figures, and independently verify the results. Rebuilding the expanded CNN training uses Apple Metal; evaluating the supplied checkpoints works on CPU. The new-test result is frozen, and rerunning it reproduces that evaluation without choosing a new model. To prepare the larger data on a separate checkout, run `python -m wafer_review.expanded_data` after retrieving the course subset, followed by `python -m wafer_review.expanded_splits`. The private handoff already contains these prepared arrays. Prediction files are split by method and verified through `results/expanded_mps/prediction_manifest.json`.

The preliminary CPU fits in `results/expanded/` document the implementation and hardware checks. They do not enter the reported ten-seed comparisons, which use the complete GPU series in `expanded_mps`, `expanded_mps_repeat` and `adaptation`.

## Run the demo

```bash
python app.py
```

Open the local address printed by Gradio. Choose a held-out benchmark map, an illustrative map, or upload a 52 × 52 CSV or numeric NPY file. The adapted detector offers 1%, 5%, 10% and 20% normal-alarm targets, each fitted on separate calibration lots. A target describes normal calibration maps; it is not a guarantee for arbitrary uploads. [Example CSV](data/example-ring.csv)

The hosting manifest and launch instructions are in [DEPLOYMENT.md](DEPLOYMENT.md).

The original review rule displays an estimate for correctness of the entire eight-label prediction. It refers a map when that estimate falls below 0.5852. This threshold was set on 3,000 policy maps. It referred 19.1% of the final test. The separate matched-workload experiment reviews exactly 1,476 of 7,378 maps. Its retained accuracy is 87.0%.

## Evidence and scope

The data audit identifies exact rotational/reflection duplicates before splitting. Training, calibration, threshold setting and final evaluation use distinct groups. The model comparison includes the spatial library, logistic regression, a 38-feature forest, and the proposed 102-feature forest. A second experiment withholds all four-defect mixtures and controls training-set size. We quantify missed patterns and unnecessary referrals on the benchmark. Lot-level reliability and actual fab savings require operational measurements.

The trained model is bundled for immediate inference. Only load the model distributed with its verified manifest. The source archive is obtained separately from the dataset authors. Codex assisted with implementation, experiment execution, drafting and validation.
