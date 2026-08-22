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
└── main.py              # CLI Standalone Python Backend
```
