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
