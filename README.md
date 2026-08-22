# ImgCSE — AI Photo Curator & Enhancer 🎞️ (100% On-Device)

**ImgCSE** is a minimalist, privacy-first, standalone web application that curates and enhances trip photo dumps and camera rolls. It automatically filters duplicate shots, organizes chronological chapters, clusters similar scenes, scores the sharpest photos, and enhances best shots for Instagram with a single click.

> [!IMPORTANT]
> **🔒 100% Private & On-Device**:
> All curation algorithms run directly in your web browser via **WebAssembly (WASM)** and **HTML5 Canvas**.
> **Zero photos are ever uploaded to any server or cloud.**

---

## ✨ Features

* ⚡ **Perceptual Duplicate Filtering (pHash):** Automatically detects and filters duplicate or near-identical burst shots using 2D DCT perceptual hashing.
* 📅 **Temporal Chaptering:** Extracts EXIF creation timestamps to organize photos into chronological time frames.
* 🎯 **Subject-Aware Saliency Detection:** Automatically finds foreground subjects and framing bounding boxes.
* 🌌 **Visual DBSCAN Clustering:** Clusters visually similar angles and scenes using cosine distance over 120-D canvas spatial-color feature embeddings.
* 🏆 **Aesthetic Quality Scoring:** Ranks photos based on Laplacian edge variance (sharpness), contrast, and exposure balance.
* 🎨 **Instagram-Ready Enhancement:** Subject-centered $4:5$ portrait or $1:1$ square cropping with clean vibrance and contrast grading.
* 📦 **1-Click ZIP Downloads:** Instant client-side download of curated Best Shots or complete hierarchical albums with alternates.

---

## 🚀 Quick Start & Usage

### Option 1: Run Locally on Any Computer (with Phone Wi-Fi Support)

1. Clone or navigate to the repository:
   ```bash
   cd imgcase
   ```

2. Start the local runner:
   ```bash
   python3 serve.py
   ```

3. Open the URL shown in the terminal:
   - **On your computer:** `http://localhost:8000`
   - **On your phone / tablet:** Scan the **QR Code** in your terminal or navigate to `http://<your-local-ip>:8000` on the same Wi-Fi.

---

### Option 2: Deploy Free Anywhere (Static Hosting)

Because ImgCSE has **zero backend** and runs 100% in the browser, you can host it for free on any static platform:

* **GitHub Pages**: Go to Repository Settings → Pages → Select `main` branch root → Save.
* **Vercel / Netlify**: Drop the folder or link your GitHub repo — no build step needed!

---

## 📁 Repository Structure

```text
├── index.html           # Minimalist Single-Page Web Application
├── style.css            # Premium Responsive Design System
├── app.js               # Main UI & Curation Controller
├── serve.py             # Standalone Local Runner with Terminal QR Code
├── js/
│   ├── curator.js       # Core On-Device Curation Pipeline
│   ├── phash.js         # 2D DCT Perceptual Hashing
│   ├── exif-parser.js   # EXIF Metadata & Temporal Chaptering
│   ├── aesthetic.js     # Laplacian Sharpness & Contrast Scoring
│   ├── saliency.js      # Subject Saliency & Bounding Box Detector
│   ├── features.js      # High-Dimensional Visual Feature Extractor
│   ├── clustering.js    # Cosine Distance DBSCAN Clustering
│   ├── enhancer.js      # 4:5 Smart Crop & Natural Color Grading
│   └── zip-builder.js   # Client-Side ZIP Packaging (JSZip)
└── main.py              # (Optional) Original Python Script
```

---

## 🔒 Privacy Guarantee

1. **Zero External API Calls**: Photos are decoded into browser RAM (`ImageData`) and processed locally.
2. **Offline-Capable**: Curates photos completely offline without internet or remote model downloads.
