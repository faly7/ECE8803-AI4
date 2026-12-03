# Data

The datasets are not stored in this repository. Download them from the sources below; the loaders check each file's SHA-256 before use.

## MixedWM38

Released by Junliang Wang and colleagues: 38,015 electrical die maps across 38 pattern combinations, mixing real wafer measurements with GAN-generated examples. [Release](https://github.com/Junliangwangdhu/WaferMap) · [Paper](https://doi.org/10.1109/TSM.2020.3020985)

| Item | Value |
|---|---|
| Archive | `MixedWM38.npz`, 412,387,226 bytes |
| SHA-256 | `a19e791c85ccd5051c080169a3d2b17902a42545cf749e9869f6c96312bcdc69` |
| Maps | `arr_0`, shape (38,015, 52, 52); 0 outside wafer, 1 passing die, 2 failing die |
| Labels | `arr_1`, shape (38,015, 8): Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Scratch, Random |

The audit drops 105 maps with undocumented pixel values and 1,020 exact rotation or reflection duplicates, leaving 36,890 maps. The release has no lot IDs, so near-duplicates can remain.

## WM-811K course subset

The instructor's Module 3 file: 25,956 WM-811K maps across 1,618 lots, used for the transfer check. SHA-256 `5a549fdcad6dda432cde6534b6ffe03e11e8856e2d9aa4fc7caa9d8d5e1cece7`. [Course release](https://github.com/aikhan123/khan-lab-website/tree/main/AI4Semi/notebooks/Module%203%20Defect%20Classification) · [WM-811K paper](https://doi.org/10.1109/TSM.2014.2364237)

## Full WM-811K archive

811,457 maps, of which 172,950 are annotated (10,762 lots); unannotated maps are unused. The original distribution was unavailable, so the study uses a pinned public mirror whose digest also matches an independent copy. [Pinned archive](https://media.githubusercontent.com/media/Ad1thh/semiconductor-defect-classification/64ce378d02f9d779b0095c072cf995b4ae9bc2c2/LSWMD.pkl.zip) · [Independent copy](https://huggingface.co/datasets/lslattery/wafer-defect-detection/blob/1261f13c0f52c89f21bfc2bf522ba28fba721781/LSWMD.pkl)

| Artifact | SHA-256 |
|---|---|
| Source ZIP, 156,686,283 bytes | `389b5325a040d6e6ce0b36dadd37420b0b26e523d3dddf2ea6ba892aaddd1599` |
| Unpacked data, 2,095,505,977 bytes | `1d04fccb3dd3176b276878b926b20fead7e077c5751e4d353ea9741a5e7b5c65` |
| Prepared 64 × 64 annotated maps | `8cfacd29b07de63912bb7a221d41adf0d463d07ce3fa93b702d3b0fc8405a516` |
| Partition manifest | `a0ca70742ffbc6831d38a91a78d890415c99eaf4db9c359d7a2f0f00e3dd51d6` |

A restricted reader loads only plain array records from the legacy file. The conversion reproduces all 25,956 course maps, labels and lot IDs exactly, then center-samples to 52 × 52. Lots that share an identical model input are linked, and every group touching the course lots is excluded. The remaining 135,355 maps split into 64,939 training, 16,233 validation, 27,079 calibration and 27,104 test maps, with no linked group crossing partitions. [Data audit](results/expanded_data_audit.json) · [Partition audit](results/expanded_split_audit.json)

## Figure credits

Figures 6 and 7 of Yin, Zhang and Wang, *Contrastive Learning with Global and Local Representation for Mixed-Type Wafer Defect Recognition*, Sensors 25, 1272 (2025), © 2025 the authors, are reproduced unchanged under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Article](https://doi.org/10.3390/s25041272)

All other figures use project data. The row IDs and selection rules behind them are recorded in [plate_sources.json](results/plate_sources.json), [talk_figure_sources.json](results/talk_figure_sources.json), [visual_evidence.json](results/visual_evidence.json) and [adapted_case_sources.json](results/adapted_case_sources.json).
