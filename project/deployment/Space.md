---
title: Wafer pattern review
sdk: gradio
sdk_version: 6.31.0
python_version: "3.12"
app_file: app.py
short_description: Mixed wafer patterns and selective review
---

# Wafer pattern review

Upload a 52 × 52 die map or pick a held-out example, then choose a 1, 5, 10 or 20% normal-alarm target. The detector averages ten models trained on MixedWM38 and WM-811K, and separate calibration lots set each cutoff. The original forest rule is kept for comparison.

At the 10% target on 27,104 reserved WM-811K maps, it flagged and correctly named 87.3% of defective maps and flagged 9.8% of normal ones. These are benchmark results, not a guarantee for a new fab.

Fahd Aly · ECE 8803-AI4 · [Code and paper](https://github.com/faly7/ECE8803-AI4/tree/main/project)
