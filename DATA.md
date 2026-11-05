# MixedWM38 provenance

Junliang Wang and colleagues released MixedWM38 for research on wafer-map defect patterns. Their archive contains 38,015 electrical die maps across 38 combinations. The authors describe real wafer measurements and GAN-generated examples used to balance patterns. They published a correction for two label columns. This project uses the authors’ current Google Drive archive and their corrected single-pattern diagram. [Authors’ release](https://github.com/Junliangwangdhu/WaferMap) · [Label diagram](https://github.com/Junliangwangdhu/WaferMap/blob/master/Dataset%20Figure/Single-Type.png) · [Paper](https://doi.org/10.1109/TSM.2020.3020985)

| Item | Value |
|---|---|
| Archive | `MixedWM38.npz`, 412,387,226 bytes |
| SHA-256 | `a19e791c85ccd5051c080169a3d2b17902a42545cf749e9869f6c96312bcdc69` |
| Maps | `arr_0` with shape (38,015, 52, 52) |
| Labels | `arr_1` with shape (38,015, 8), one binary flag per named pattern |
| Pixel units | 0 outside wafer, 1 passing die, 2 failing die |
| Column order | Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Scratch, Random |
| Empty label vector | No named defect pattern |

The audit excludes 105 maps with undocumented pixel values and removes 1,020 redundant rows after hashing quarter-turn rotations and reflections. It retains 36,890 distinct representatives. The final partition manifest records original row IDs. Its SHA-256 is stored in `protocol/design.json`. The release has no lot IDs or generated-parent IDs. Near-duplicates can remain after exact grouping.

Raw data are obtained from the authors. The repository ships a procedural example for exercising the demo. Its geometry and random background are illustrative. Final performance is measured on the reserved benchmark maps.

Related work includes self-supervised learning for wafer bin maps and adaptive acquisition of wafer patches. This project evaluates review decisions after the complete map has been observed. Its implementation and measurements were produced for this study. [Kahng and Kim](https://doi.org/10.1109/TSM.2020.3038165) · [Dekhovich, Smith and Soloviev, preprint](https://arxiv.org/abs/2610.40421)

## External transfer benchmark

The instructor’s Module 3 release contains 25,956 WM-811K maps across 1,618 lots. Its SHA-256 is `5a549fdcad6dda432cde6534b6ffe03e11e8856e2d9aa4fc7caa9d8d5e1cece7`. The course file stores 64 × 64 die maps, a reference class, a lot ID and an original index. It was previously used for homework. This transfer analysis uses frozen models trained on MixedWM38 and scores them without external fitting or threshold tuning. [Course release](https://github.com/aikhan123/khan-lab-website/tree/main/AI4Semi/notebooks/Module%203%20Defect%20Classification) · [Original WM-811K paper](https://doi.org/10.1109/TSM.2014.2364237)

Nearest-neighbor center sampling aligns the external maps to 52 × 52. After resampling, the audit found 60 redundant maps, no conflicting-label rows and no exact rotation/reflection matches to the follow-up training maps. The remaining 25,896 maps include 22,105 annotated normal and 3,791 annotated defective. Lots sharing a duplicate are linked for bootstrap resampling, producing 1,568 groups. A single reference label limits comparisons involving additional predicted patterns.

## Figure sources

The probe-station diagram is Figure 6 of Shantong Yin, Yangkun Zhang, Rui Wang and Pavlos Lazaridis, *Contrastive Learning with Global and Local Representation for Mixed-Type Wafer Defect Recognition*, Sensors 25, 1272 (2025). © 2025 the authors. The slide and report reproduce the publisher’s image unchanged under CC BY 4.0. [Article](https://doi.org/10.3390/s25041272) · [Figure](https://mdpi-res.com/d_attachment/sensors/sensors-25-01272/article_deploy/html/images/sensors-25-01272-g006.png) · [License](https://creativecommons.org/licenses/by/4.0/)

The remaining experimental plots use project data. The row IDs, donor transforms, regional counts, classifier decision path and example-selection rules make it possible to trace the figures back to the archived inputs and saved predictions. Individual MixedWM38 rows lack measured-versus-generated provenance. [Case and donor records](results/plate_sources.json) · [Feature, tree and prediction records](results/talk_figure_sources.json)

The added segmentation comparison reproduces Figure 7 from the same Yin et al. article unchanged under CC BY 4.0. Its inputs, pixel labels and predictions belong to that published study. [Publisher’s figure](https://mdpi-res.com/d_attachment/sensors/sensors-25-01272/article_deploy/html/images/sensors-25-01272-g007.png)

The filter bank, Grad-CAM, input interventions and external activations use the saved spatial CNN from seed 8811. Development rows 5001 and 5044 are the previously selected correction and regression cases. External rows 225 and 226 are the lowest original IDs satisfying the stated outcomes. All 128 edited maps retain tested support. The edits change failed dies to passing within one of 64 regions. The report and slides label the color scales, units, selection and interpretation. [Source records](results/visual_evidence.json) · [Underlying arrays](results/visual_evidence_arrays.npz) · [Grad-CAM method](https://arxiv.org/abs/1610.02391) · [Occlusion method](https://arxiv.org/abs/1311.2901)
