---
title: SurfaceGuard AI
emoji: 🔍
colorFrom: blue
colorTo: gray
sdk: gradio
app_file: app.py
pinned: false
---

# SurfaceGuard AI: industrial surface defect segmentation

Upload a surface image and the app marks the pixels of four defect types (defect_a to defect_d).

- **Model:** ensemble of two EfficientNet-B1 U-Nets with an image-level presence head, run at 1.5× input resolution (Models 3c and 3d).
- **Prediction:** 4-view flip TTA (optional), probabilities averaged over the two models, then per-class threshold, minimum connected-component area and presence gate, tuned on my validation split for the official competition metric.
- **Kaggle public score:** 0.67950 (competition `industrial-surface-defect-detection`).

Avneesh Singh (21f1002303), IITM BS Deep Learning & GenAI project, September 2026 term.
