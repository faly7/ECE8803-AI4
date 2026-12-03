---
title: Wafer pattern review
sdk: gradio
sdk_version: 6.31.0
python_version: "3.11"
app_file: app.py
short_description: Mixed wafer patterns and selective review
---

# Wafer pattern review

Upload a 52 × 52 die map or select a held-out benchmark example. The adapted detector averages ten models trained on MixedWM38 and additional WM-811K lots. Choose a normal-alarm target of 1%, 5%, 10% or 20%. Separate calibration lots determine each cutoff. The original forest review rule remains available for comparison.

Fahd Aly · ECE 8803-AI4

MixedWM38 includes measured and generated examples. WM-811K supplies annotated production maps. On 27,104 reserved WM-811K representatives, the adapted ensemble flagged and correctly named 87.3% of 4,219 defective maps while flagging 9.8% of 22,885 normal maps at the nominal 10% target. These benchmark results do not establish performance in a new fab. [MixedWM38 release](https://github.com/Junliangwangdhu/WaferMap) · [WM-811K paper](https://doi.org/10.1109/TSM.2014.2364237)
