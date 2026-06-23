# IMGCSE: Image Classification and Suggestion Enhancement Engine 🎞️

IMGCSE is an AI-powered pipeline designed to automate the process of curating, grouping, and post-processing photos (e.g., from trip photo dumps or camera rolls). It utilizes a hybrid approach combining traditional computer vision algorithms and deep learning models to select, crop, color-grade, and export the best "Hero Shots" while clustering duplicates and alternates.

---

## 🚀 Key Features

*   **Perceptual Duplicate Filtering (pHash):** Automatically filters out identical or near-identical consecutive photos using perceptual image hashing to reduce redundant computations.
*   **Temporal Chaptering:** Parses EXIF/metadata timestamps to group photos into chronological "chapters" based on gaps in shooting activity.
*   **Subject-Aware Saliency Detection:** Uses a saliency detection model (`rembg` via U^2-Net) to isolate foreground subjects and detect bounding boxes, falling back to a landscape mode if no primary subject is dominant.
*   **Semantic Scene Labeling:** Employs a pre-trained `MobileNet_V3` classifier to auto-generate human-readable folder names based on the dominant objects detected in each scene.
*   **Visual DBSCAN Clustering:** Clusters visually similar subjects/scenes using cosine distance over high-dimensional neural network features.
*   **Aesthetic Scoring:** Ranks photos inside a cluster based on classical computer vision metrics: sharpness (Laplacian variance) and contrast.
*   **Automated Instagram-Ready Enhancement:** Dynamic $4:5$ ratio center-cropping aligned with the subject bounding box, followed by automated natural color-grading (vibrance and contrast enhancements).

---

## 🛠️ System Architecture

The following diagram illustrates the pipeline flow from raw input images to the structured, enhanced output:

```mermaid
graph TD
    A[Raw Photo Upload] --> B[pHash Pre-Filtering]
    B -->|Remove Duplicates| C[Temporal Chaptering]
    C -->|Split into Time Frames| D[Saliency Detection & Bounding Box Extraction]
    D -->|Extract Subject| E[Feature Extraction MobileNet V3]
    E --> F[Visual Clustering DBSCAN]
    F -->|For Each Cluster| G[Aesthetic Scoring Sharpness & Contrast]
    G --> H[Select Hero Shot]
    G --> I[Group Alternate Shots]
    H --> J[Saliency-Aware 4:5 Crop & Color Grading]
    J --> K[Export Curated Directory Structure]
    I --> K
```

---

## 📁 Repository Structure

```text
├── app.py                  # Streamlit Web User Interface
├── main.py                 # Core SubjectAwareCurator Backend Pipeline
├── requirements.txt        # Package Dependencies
├── .gitignore              # Files ignored from Git (datasets, caches, etc.)
└── README.md               # Project Documentation
```

---

## ⚙️ Installation & Setup

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/imgcase.git
   cd imgcase
   ```

2. **Set up a Virtual Environment (Recommended):**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🏃 Usage

You can run IMGCSE in two ways: via the Streamlit web dashboard or as a command-line script.

### 1. Web Dashboard (Streamlit App)
Launch the interactive web UI where you can upload photos, adjust hyperparameters via sliders, and preview/download the curated ZIP.

```bash
streamlit run app.py
```

### 2. Standalone CLI Script
To run the pipeline on a local folder, modify the directory paths in `main.py`'s entry point and run:

```bash
python main.py
```

---

## 💡 Technologies Used

*   **Deep Learning & CV:** PyTorch, torchvision, OpenCV, `rembg` (U^2-Net), `imagehash`
*   **Machine Learning:** scikit-learn (DBSCAN clustering, preprocessing)
*   **Web App & UX:** Streamlit
*   **Languages:** Python
