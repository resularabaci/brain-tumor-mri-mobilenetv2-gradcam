---
title: Brain Tumor MRI Classifier
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
license: mit
short_description: MobileNetV2 + Grad-CAM + Educational Guidance (in-browser ONNX)
---

# Brain Tumor MRI Classifier (MobileNetV2 + Grad-CAM)

Interactive, browser-only educational web app classifying single 2D brain MRI slices into **Glioma**, **Meningioma**, **No Tumor**, or **Pituitary Tumor** using a fine-tuned **MobileNetV2** exported to **ONNX Runtime Web** (8.53 MB, opset 15, IR 8).

> **Educational Research Prototype Only:** Not a medical device or clinical diagnosis. Always consult a qualified neuroradiologist or physician.

## Key Verified Results
- **Dataset Audit:** Masoud Nickparvar Brain Tumor MRI Dataset (Kaggle, CC BY 4.0) — 7,200 raw images audited, 322 exact duplicate copies removed (including 114 raw `Testing` leaks matching `Training`), 6,878 unique scans split via leak-free near-duplicate group-aware stratified 70/15/15 split (`4,812 / 1,033 / 1,033`).
- **Baseline vs. Fine-Tuned (Untouched Test, `n = 1,033`):** Frozen MobileNetV2 baseline `91.09%` accuracy (`91.18%` macro F1) → Fine-tuned MobileNetV2 **`95.93%`** accuracy (95% Wilson CI `94.55%–96.98%`), **`95.90%`** macro F1, **`0.9975`** macro ROC-AUC, **`0.0196`** ECE.
- **ONNX Parity:** `1033/1033` (`100.00%`) prediction agreement vs. Keras, max probability diff `1.58e-05`, Grad-CAM parity `9.06e-06`.
- **Privacy:** 100% client-side inference — uploaded scans never leave your browser.

## Source Code & Attribution
- **GitHub Repository:** https://github.com/resularabaci/brain-tumor-mri-mobilenetv2-gradcam
- **Code License:** MIT
- **Dataset License:** CC BY 4.0 (Masoud Nickparvar, curated from figshare, SARTAJ, and Br35H)
