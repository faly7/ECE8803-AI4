---
title: Wafer pattern review
sdk: gradio
sdk_version: 6.31.0
python_version: "3.11"
app_file: app.py
short_description: Mixed wafer patterns and selective review
---

# Wafer pattern review

Upload a 52 × 52 die map or select a procedural example. The interface predicts a set of defect labels and applies a confidence threshold learned on separate calibration maps. The eight label scores describe individual patterns. The displayed correctness estimate concerns the entire predicted set.

Fahd Aly · ECE 8803-AI4

The model was trained on the authors’ MixedWM38 release. The dataset includes generated examples. The study’s withheld-mixture test found confident errors on previously unseen combinations. [Dataset and label definitions](https://github.com/Junliangwangdhu/WaferMap)
