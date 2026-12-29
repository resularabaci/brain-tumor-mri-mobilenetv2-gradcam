# Brain Tumor MRI Classifier (MobileNetV2 + Grad-CAM + Educational Guidance)

Interactive, privacy-preserving web application classifying single 2D brain MRI slices into **Glioma**, **Meningioma**, **No Tumor**, or **Pituitary Tumor**, paired with exact **Grad-CAM** visual explanations and confidence-aware offline educational guidance. All inference runs locally inside the browser via **ONNX Runtime Web** (8.53 MB, single-threaded WASM)—uploaded images never leave the user's device.

- **Live Web App (Hugging Face Static Space):** `[https://huggingface.co/spaces/cemalarabaci/brain-tumor-mri-classifier]`
- **Repository:** https://github.com/resularabaci/brain-tumor-mri-mobilenetv2-gradcam

> **Educational Research Prototype Only:** Not a medical device or clinical diagnosis. Do not use outputs for healthcare decisions. Always consult a qualified neuroradiologist or physician.

## Dataset Audit & Leak-Free Split
- **Source:** Masoud Nickparvar Brain Tumor MRI Dataset (Kaggle, CC BY 4.0 — curated from figshare, SARTAJ, and Br35H).
- **Hygiene Audit:** `7,200` raw files audited → `322` exact duplicate copies removed (including **`114` raw `Testing` rows matching `Training`**) and `424` near-duplicate clusters detected across raw folders.
- **Clean Split (stratified, near-duplicate group-aware 70/15/15):** `6,878` unique scans → **`4,812` train / `1,033` val / `1,033` untouched test**.

## Verified Model Results
Model selection was locked strictly on Validation (`n = 1,033`) before unlocking the untouched Test split (`n = 1,033`).

| Stage / Model | Split | Accuracy | Macro F1 | Log Loss | Macro ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Stage 1 Baseline (frozen, 5,124 params) | Val | 93.03% | 93.02% | 0.1869 | — |
| **Stage 2 Fine-Tuned (`block_13_expand`+, 1.67M params, 52 BN frozen)** | **Val ★** | **96.03%** | **96.00%** | **0.1519** | — |
| Stage 1 Baseline (post-hoc reference) | Test | 91.09% | 91.18% | 0.2381 | — |
| **Stage 2 Fine-Tuned (selected)** | **Test** | **95.93%** | **95.90%** | **0.1236** | **0.9975** |

- **95% Wilson CI (Test Accuracy):** `94.55%–96.98%` (`991 / 1,033` correct, `42` errors; `3` inside Phase 1 mixed-label clusters)
- **Calibration:** `ECE (10 bins) = 0.0196` | **Macro P / R / F1:** `96.01% / 95.92% / 95.90%`

| Class | Precision | Recall | F1-Score | ROC-AUC (OvR) | Support |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Glioma | 97.69% | 95.13% | 96.39% | 0.9977 | 267 |
| Meningioma | 94.94% | 88.93% | 91.84% | 0.9931 | 253 |
| No Tumor | 98.81% | 100.00% | 99.40% | 1.0000 | 249 |
| Pituitary | 92.61% | 99.62% | 95.99% | 0.9993 | 264 |

## Explainability, OOD Gate & ONNX Parity
- **Closed-Form Browser Grad-CAM:** Because `GlobalAveragePooling2D` feeds a linear `Dense(4 logits)` layer, exact logit Grad-CAM reduces mathematically to weighting the `7×7×1280` `out_relu` maps by `W[:, c]`. Verified against Keras `GradientTape` across 12 scans (`max_abs_diff = 2.98e-07`).
- **ONNX Export (`web_app/models/mobilenetv2_brain_mri.onnx`):** `8.53 MB`, `opset 15`, `IR 8`. Full untouched test parity: **`1,033 / 1,033` (100.00%)** prediction agreement, max probability diff `1.58e-05`, Grad-CAM diff `9.06e-06` (20-scan check), `10.0 ms/scan` on Colab CPU.
- **Non-MRI / OOD Gate:** Accepted **`1,030 / 1,033` (99.71%)** real test MRIs (3 rejected on `ood_feature_mismatch`) and blocked **`9 / 9`** synthetic OOD patterns via pixel statistics (contrast, saturation, white ratio) and `1280-D` cosine similarity (`min = 0.5153`). Note: the post-hoc logit energy check (`max = -0.5345`) triggered `0 / 9` synthetic cases and is retained only as secondary telemetry.

## Key Limitations
1. No patient IDs exist in the public Kaggle release, so splits are near-duplicate group-aware rather than verified patient-level.
2. Source confounding: `notumor` originates mainly from Br35H while tumors come from figshare/SARTAJ; scanner cues may inflate healthy-vs-tumor scores (`1.0000` AUC).
3. `Meningioma → Pituitary` accounted for **`21 / 42` (50.0%)** of test errors (`Glioma ↔ Meningioma`: `17 / 42`, `40.5%`), driven by 2D skull-base overlap. Only `3 / 784` (`0.38%`) tumor scans were missed as `notumor`.
4. Real-world grayscale non-MRI photos and other medical modalities (X-ray, CT) are not exhaustively covered by synthetic OOD tests.
5. Predictions operate on single 2D slices without full 3D DICOM context or clinical metadata.

## Repository Structure
- `notebooks/01_data_audit_and_eda.ipynb` — Dataset audit, duplicate removal, group-aware split, EDA
- `notebooks/02_train_eval_gradcam_export.ipynb` — Two-stage training, test evaluation, Grad-CAM, OOD gate, ONNX export & web packaging
- `results/` — Audit, comparison, test metrics, per-image predictions, OOD calibration, ONNX parity JSON/CSV artifacts
- `assets/` — High-resolution EDA, training, and evaluation figures
- `web_app/` — Standalone static web app (`index.html`, `styles.css`, `app.js`, `models/`, `data/`, `samples/`, `assets/`, HF `README.md`)

## Run Locally
```bash
git clone [https://github.com/resularabaci/brain-tumor-mri-mobilenetv2-gradcam.git](https://github.com/resularabaci/brain-tumor-mri-mobilenetv2-gradcam.git)
cd brain-tumor-mri-mobilenetv2-gradcam/web_app
python -m http.server 8000
# Open http://localhost:8000 (avoid file:// due to browser CORS restrictions on ONNX/JSON)
