# SimDetect

**SimDetect** is a locally deployable web application for quantitative image similarity analysis. It provides a unified interface for computing **21 similarity and image quality metrics** from the scientific literature, supporting both single image-pair comparisons and fully automated batch processing of image datasets.

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Local](https://img.shields.io/badge/Deployment-Local-informational)]()

---

## Key Features

- **21 metrics** spanning classical signal-processing, perceptual, and deep-learning-based image quality assessment
- **Single mode** — upload one or more candidate images and one reference; get results immediately
- **Batch mode** — point to a folder; SimDetect auto-detects references by filename convention and processes all pairs
- **Interactive results table** with one-click CSV export
- **Timestamped console** per tab for full processing transparency
- **CUDA-aware** — automatically uses GPU for LPIPS and CSE when available
- **Fully local** — no data leaves your machine

---

## Requirements

| Component | Requirement |
|-----------|-------------|
| Python | ≥ 3.8 |
| RAM | 8 GB minimum; 16 GB recommended (CSE metric) |
| GPU | Optional — CUDA accelerates LPIPS and CSE |
| OS | Windows 10/11, macOS 11+, Linux (Ubuntu 20.04+) |

---

## Installation & Launch

**1. Clone the repository**

```bash
git clone https://github.com/FarzinKamari/SimDetect.git
cd SimDetect
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

> On first run, pre-trained model weights for **LPIPS** (AlexNet) and **CSE** (ViT-H/14) are downloaded automatically. This may take several minutes.

**3. Launch the application**

```bash
streamlit run app.py
```

The application opens automatically in your default browser at `http://localhost:8501`.

---

## Interface Overview

Below is a screenshot of the SimDetect web application:

![SimDetect web application screenshot](./screenshot.png)

---

## Metrics

All metrics operate on **400×400 greyscale** representations of the input images (bilinear resize, ITU-R 601 luminance conversion).

| # | Metric | Full Name | Range | ↑ Higher = More Similar |
|---|--------|-----------|-------|------------------------|
| 1 | MAE | Mean Absolute Error | 0–255 | ↓ |
| 2 | MSE | Mean Squared Error | 0–65025 | ↓ |
| 3 | NRMSE | Normalised Root MSE | 0–∞ | ↓ |
| 4 | SSIM | Structural Similarity Index | −1–1 | ↑ |
| 5 | NCC | Normalised Cross-Correlation | −1–1 | ↑ |
| 6 | NMI | Normalised Mutual Information | 1–2 | ↑ |
| 7 | PSNR | Peak Signal-to-Noise Ratio (dB) | 0–∞ | ↑ |
| 8 | LPIPS | Learned Perceptual Image Patch Similarity | 0–1 | ↓ |
| 9 | CSE | Cosine Similarity of Embeddings (ViT-H/14) | −1–1 | ↑ |
| 10 | DISTS | Deep Image Structure and Texture Similarity | 0–1 | ↓ |
| 11 | DSS | DCT Subband Similarity | 0–1 | ↑ |
| 12 | FSIM | Feature Similarity Index | 0–1 | ↑ |
| 13 | GMSD | Gradient Magnitude Similarity Deviation | 0–1 | ↓ |
| 14 | HaarPSI | Haar Perceptual Similarity Index | 0–1 | ↑ |
| 15 | IW-SSIM | Information-Weighted SSIM | 0–1 | ↑ |
| 16 | MDSI | Mean Deviation Similarity Index | 0–∞ | ↓ |
| 17 | MS-SSIM | Multi-Scale Structural Similarity | 0–1 | ↑ |
| 18 | SR-SIM | Spectral Residual Similarity Measure | 0–1 | ↑ |
| 19 | UQI | Universal Quality Index | −1–1 | ↑ |
| 20 | VIFp | Visual Information Fidelity (pixel domain) | 0–∞ | ↑ |
| 21 | VSI | Visual Saliency-based Index | 0–1 | ↑ |

---

## Usage

### Single Comparison

1. In the **sidebar**, check one or more metrics.
2. Under **Single Comparisons**, upload one or more **input (candidate) images**.
3. Upload one **reference image**.
4. Click **Run single comparison**.
5. Inspect the results table; click **Download CSV** to export.

### Batch Comparison

1. In the **sidebar**, check the desired metrics.
2. Under **Batch Comparisons**, click **Browse** and select the root folder containing your images.
3. Enable **Search all subfolders** if your dataset is organised into subdirectories.
4. Set the **Delimiter** and **Ref ID** to match your filename convention (see below).
5. Click **Run batch comparison**.
6. Download results as `metrics_batch.csv`.

---

## Batch Naming Convention

SimDetect identifies reference images by checking whether the **Ref ID** token appears anywhere in the filename stem when split on the **Delimiter**.

| Setting | Default |
|---------|---------|
| Delimiter | `_` |
| Ref ID | `ref` |

**Examples (Delimiter = `_`, Ref ID = `ref`):**

| Filename | Classification |
|----------|----------------|
| `case1_ref.png` | ✅ Reference |
| `case1_01.png` | Candidate |
| `barn_A_ref_03.png` | ✅ Reference |
| `case1-ref.png` | Candidate (wrong delimiter) |
| `study_reference_v2.png` | Candidate (`reference` ≠ `ref`) |

> **Rule:** The Ref ID must match a **complete token**, not a substring.

**Recommended folder layout:**

```
dataset/
├── group_A/
│   ├── groupA_ref.png       ← reference
│   ├── groupA_01.png        ← candidate
│   └── groupA_02.png        ← candidate
└── group_B/
    ├── groupB_ref.png       ← reference
    └── groupB_01.png        ← candidate
```

---

## Project Structure

```
simdetect/
├── app.py            # Streamlit UI — layout, session state, tabs, console, CSV export
├── backend.py        # Metric computation engine — all 21 metrics + batch orchestrator
├── utils.py          # Shared utilities — image I/O, preprocessing, file traversal
├── requirements.txt  # Runtime dependencies
└── setup.py          # Package metadata
```

---

## Architecture

```
app.py
 ├── backend.py          ← metric dispatch (compute_similarity, compare_batch)
 │    └── utils.py       ← preprocessing (_to_uint8_grayscale), file utilities
 └── utils.py            ← shared constants (SUPPORTED_EXTS, make_results_df)
```

**Image preprocessing pipeline** (applied to every image before metric computation):

```
Input (any format/size)
  → uint8 normalisation
  → greyscale conversion (ITU-R 601)
  → bilinear resize to 400×400
  → [for tensor metrics] replicate to 3-channel float32 tensor in [0, 1]
  → [for LPIPS] rescale to [−1, 1]
  → [for CSE] resize to 518×518, ImageNet normalisation
```

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `streamlit` | Web UI framework |
| `numpy` | Array operations |
| `pandas` | Results DataFrame |
| `Pillow` | Image I/O and transforms |
| `imageio` | Reading uploaded files in the UI |
| `scikit-image` | MSE, NRMSE, SSIM, NMI, PSNR |
| `torch` + `torchvision` | Deep learning runtime; ViT-H/14 (CSE) |
| `lpips` | LPIPS (AlexNet perceptual metric) |
| `piq` | DISTS, DSS, FSIM, GMSD, HaarPSI, IW-SSIM, MDSI, MS-SSIM, SR-SIM, VIFp, VSI |
| `sewar` | UQI |

---

## Supported Image Formats

`.png` · `.jpg` / `.jpeg` · `.bmp` · `.tif` / `.tiff`

---

## Contributing

Contributions are welcome. To add a new metric:

1. Add the metric name string to `METRICS_LIST` in `backend.py`.
2. Add an `if metric == 'NEW_METRIC':` branch inside `compute_similarity()`, returning a `float`.
3. If a new library is required, add it to `requirements.txt` and `setup.py`.

The sidebar, results table, and CSV export update automatically — no UI changes are needed.

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## Declaration of Generative AI Use

During the preparation of this web application, OpenAI’s ChatGPT was used for code cleaning.

---

## Citation

Will be updated as soon as known.
