# ImgCSE — Image Classification Suggestion Enhancement Engine 🎞️

**ImgCSE** is a fast, standalone web application that curates and enhances trip photo dumps and camera rolls. It automatically filters duplicate shots, organizes chronological chapters, clusters similar scenes, scores the sharpest photos, and enhances best shots for Instagram with a single click.

---

## ✨ Features

* ⚡ **Perceptual Duplicate Filtering (pHash):** Automatically detects and filters duplicate or near-identical burst shots using 2D DCT perceptual hashing.
* 📅 **Temporal Chaptering:** Extracts camera timestamps to organize photos into chronological time frames.
* 🎯 **Subject-Aware Saliency Detection:** Automatically finds foreground subjects and framing bounding boxes.
* 🌌 **Spatio-Temporal Scene Clustering:** Clusters visually similar angles and scenes within configurable burst windows.
* 🏆 **Aesthetic Quality Scoring:** Ranks photos based on Laplacian edge variance (sharpness), contrast, and exposure balance.
* 🎨 **Smart Aspect Ratio Enhancement:** Subject-centered $4:5$ portrait or $1:1$ square cropping with clean vibrance and contrast grading.
* 📦 **1-Click ZIP Downloads:** Instant download of curated Best Shots or complete hierarchical albums with alternates.

---

## 🚀 Deployment & Usage

### Option 1: Vercel (1-Click Deployment)
1. Import repository at [vercel.com](https://vercel.com).
2. Framework Preset: **Other** (Root directory: `./`).
3. Click **Deploy**.

### Option 2: GitHub Pages
1. Go to **Settings** $\to$ **Pages**.
2. Select **GitHub Actions** as source.
3. Automatically deploys via the included workflow.

### Option 3: Local Server
```bash
python3 serve.py
```
Open `http://localhost:8000` in your browser.

---

## 📁 Repository Structure

```text
├── index.html           # Minimalist Single-Page Web Application
├── style.css            # Responsive Design System
├── app.js               # Main UI & Pipeline Controller
├── vercel.json          # Vercel Deployment Configuration
├── serve.py             # Local Runner with Terminal QR Code
├── js/
│   ├── curator.js       # Core Curation Pipeline Orchestrator
│   ├── phash.js         # 2D DCT Perceptual Hashing
│   ├── exif-parser.js   # EXIF & Timestamp Parsing
│   ├── aesthetic.js     # Laplacian Sharpness & Quality Scoring
│   ├── saliency.js      # Subject Saliency & Bounding Box Detector
│   ├── features.js      # Spatial Visual Feature Extractor
│   ├── clustering.js    # Spatio-Temporal Burst Clustering
│   ├── enhancer.js      # Smart Crop & Color Grading
│   └── zip-builder.js   # Client-Side ZIP Packaging (JSZip)
├── eval_imgcase_pipeline.py   # Burst Clustering, pHash & Latency Evaluation
├── eval_object_clarity.py     # ECSSD & CUHK Blur Object Detection / Clarity Benchmark
└── main.py              # CLI Standalone Python Backend
```

---

## 📊 Benchmarks

Evaluated via `eval_object_clarity.py` (NVIDIA L4 GPU via `onnxruntime-gpu`) and `eval_imgcase_pipeline.py`:

### 1. Salient Object Detection & Subject Localization (ECSSD, N=1,000)

| Detector / Mode | Size | BBox mIoU | Det@0.50 | Det@0.75 | Crop Center Hit | Max $F_\beta$ | MAE | p50 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **U²-Net (`alpha >= 0.50`)** | 167.8 MB | **0.889** | **95.9%** | **84.7%** | **98.9%** | **0.950** | **0.0327** | 19.8 ms |
| U²-Net (raw `alpha > 0` legacy) | 167.8 MB | 0.783 | 85.3% | 71.7% | 95.2% | 0.950 | 0.0327 | 19.8 ms |
| **U²-NetP (`alpha >= 0.50`)** | **4.36 MB** | 0.868 | 94.0% | 81.6% | 98.8% | 0.942 | 0.0403 | 15.8 ms |
| Client-Side JS Heuristic (`js/saliency.js`) | 0 MB | 0.551 | 60.2% | 19.3% | 92.2% | — | — | **2.0 ms** |

### 2. Object Clarity & Focus Ranking (CUHK Blur N=1,000 & ECSSD Bursts N=200)

* **CUHK Blur Detection Dataset (995 mixed sharp/blur real images):** **97.1%** pairwise sharp-vs-blurred region ranking accuracy (**99.3%** out-of-focus, **91.8%** motion blur), **0.905 ROC-AUC**, and **8.03x** median clarity ratio.
* **In-Focus Subject Concentration (659 CUHK out-of-focus photos):** **87.7%** of pixels inside U²-Net's foreground mask are ground-truth in-focus vs 33.4% whole-image baseline (**2.63x** lift).
* **Shallow-DOF Missed-Focus Decoys (192 ECSSD pairs, sharp subject + bokeh vs blurred subject + sharp bg):** Subject-masked Laplacian clarity achieves **99.5% accuracy** (+761.5% median margin) vs **29.7%** for full-frame scoring.
* **Defocus & Motion Burst Ranking (200 scenes $\times$ 5 levels):** **100.0%** Top-1 sharpest-shot selection and **Spearman $\rho = 1.000$**.

### 3. Burst Scene Clustering & Deduplication (112 Real Camera-Roll Bursts, 65 GT Scenes)

* **Spatio-Temporal DBSCAN + MobileNetV3:** **0.725 ARI** (+0.637 over baseline 0.087), **0.975 NMI**, and **100.0% cluster purity**.
* **pHash Deduplication ($\tau = 4$):** **1.000 precision** (0 false positives across 6,113 distinct pairs).
