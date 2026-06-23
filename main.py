import os
import shutil
import numpy as np
import cv2
import io
from PIL import Image, ImageEnhance, ImageOps
import imagehash
from rembg import remove
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import torch
import torchvision.models as models
import torchvision.transforms as transforms
import ssl
from datetime import datetime
from collections import Counter

# Temporary bypass for macOS SSL certificate issues during PyTorch download
ssl._create_default_https_context = ssl._create_unverified_context

class SubjectAwareCurator:
    def __init__(self, phash_thresh=4, dbscan_eps=0.30, min_samples=1, time_gap_threshold=1800):
        self.phash_thresh = phash_thresh
        self.dbscan_eps = dbscan_eps
        self.min_samples = min_samples
        self.time_gap_threshold = time_gap_threshold
        
        print("Initializing Pipeline and loading Deep Learning models...")
        self.weights = models.MobileNet_V3_Small_Weights.DEFAULT
        self.model = models.mobilenet_v3_small(weights=self.weights)
        self.model.eval()
        
        # Load the human-readable category names (e.g., "volcano", "suspension bridge")
        self.categories = self.weights.meta["categories"]
        
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def get_image_timestamp(self, image_path):
        """Extracts EXIF creation time, falls back to file modification time."""
        try:
            img = Image.open(image_path)
            exif = img._getexif()
            if exif and 36867 in exif:
                time_str = exif[36867]
                return datetime.strptime(time_str, '%Y:%m:%d %H:%M:%S').timestamp()
        except Exception:
            pass
        return os.path.getmtime(image_path)

    def isolate_subject_and_classify(self, image_path):
        """
        Uses U^2-Net to isolate subjects and bounding boxes.
        Also uses MobileNet to generate a semantic label for the folder names.
        """
        bbox = None
        predicted_class = "scene"
        
        try:
            # 1. Generate Semantic Label
            raw_img = Image.open(image_path).convert('RGB')
            tensor = self.transform(raw_img).unsqueeze(0)
            with torch.no_grad():
                pred = self.model(tensor)
                class_id = pred.argmax().item()
                predicted_class = self.categories[class_id].replace(" ", "_").replace(",", "")

            # 2. Saliency Detection
            with open(image_path, 'rb') as i:
                input_data = i.read()
            subject_bytes = remove(input_data)
            img_rgba = Image.open(io.BytesIO(subject_bytes)).convert("RGBA")
            
            alpha_channel = img_rgba.split()[3]
            opaque_pixels = sum(1 for p in alpha_channel.getdata() if p > 0)
            total_pixels = alpha_channel.size[0] * alpha_channel.size[1]
            
            # Landscape fallback
            if (opaque_pixels / total_pixels) < 0.10:
                return raw_img, None, predicted_class
            
            # Tight bounding box crop
            bbox = img_rgba.getbbox()
            if bbox:
                img_rgba = img_rgba.crop(bbox)
                alpha_channel = img_rgba.split()[3] 

            background = Image.new('RGB', img_rgba.size, (255, 255, 255))
            background.paste(img_rgba, mask=alpha_channel) 
            
            return background, bbox, predicted_class
            
        except Exception as e:
            print(f"Saliency error on {image_path}: {e}")
            return Image.open(image_path).convert('RGB'), None, "scene"

    def extract_subject_features(self, subject_img):
        tensor = self.transform(subject_img).unsqueeze(0)
        with torch.no_grad():
            features = self.model.features(tensor)
            features = self.model.avgpool(features)
            features = torch.flatten(features, 1)
        return features.numpy().flatten()

    def score_aesthetics(self, image_path):
        try:
            img = cv2.imread(image_path)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
            contrast = gray.std()
            return (sharpness * 0.7) + (contrast * 0.3)
        except Exception:
            return 0

    def enhance_best_shot(self, input_path, output_path, bbox):
        """
        The automated Instagram Post-Processing Module:
        1. Saliency-Aware 4:5 Crop
        2. Clean & Natural Color Grading (Mild Vibrance & Contrast)
        """
        try:
            img = Image.open(input_path).convert('RGB')
            w, h = img.size

            # --- 1. SALIENCY-AWARE CROP (4:5 Ratio) ---
            target_ratio = 4 / 5
            current_ratio = w / h

            if current_ratio > target_ratio:
                new_w, new_h = int(h * target_ratio), h
            else:
                new_w, new_h = w, int(w / target_ratio)

            # Center crop on the subject's bounding box (or true center if landscape fallback)
            if bbox:
                min_x, min_y, max_x, max_y = bbox
                cx, cy = (min_x + max_x) // 2, (min_y + max_y) // 2
            else:
                cx, cy = w // 2, h // 2

            left = max(0, min(cx - new_w // 2, w - new_w))
            top = max(0, min(cy - new_h // 2, h - new_h))
            img = img.crop((left, top, left + new_w, top + new_h))

            # --- 2. COLOR GRADING (Clean & Natural Vibe) ---
            # Boost Saturation slightly by 10% for a natural pop
            color_enhancer = ImageEnhance.Color(img)
            img = color_enhancer.enhance(1.10)
            
            # Subtle contrast boost by 15% (compensating for the removed autocontrast)
            contrast_enhancer = ImageEnhance.Contrast(img)
            img = contrast_enhancer.enhance(1.15)
            
            # Save the final polished image
            img.save(output_path, quality=95)
            
        except Exception as e:
            print(f"Enhancement failed for {input_path}: {e}")
            shutil.copy(input_path, output_path)

    def run_pipeline(self, input_dir, output_dir):
        image_extensions = ('.jpg', '.jpeg', '.png', '.webp')
        all_files = [os.path.join(input_dir, f) for f in os.listdir(input_dir) if f.lower().endswith(image_extensions)]
        
        if not all_files:
            return

        print(f"Step 1: Filtering {len(all_files)} images via pHash...")
        hashes = {}
        unique_images = []
        
        for path in all_files:
            try:
                img = Image.open(path)
                h = imagehash.phash(img)
                if not any(h - existing_hash <= self.phash_thresh for existing_hash in hashes.values()):
                    hashes[path] = h
                    unique_images.append(path)
            except Exception:
                continue

        print(f"Retained {len(unique_images)} unique shots. \nStep 2: Sorting by Timestamp...")
        
        images_with_time = [(path, self.get_image_timestamp(path)) for path in unique_images]
        images_with_time.sort(key=lambda x: x[1])

        time_chapters = []
        current_chapter = []
        
        for i in range(len(images_with_time)):
            path, timestamp = images_with_time[i]
            if i == 0:
                current_chapter.append(path)
            else:
                prev_timestamp = images_with_time[i-1][1]
                if (timestamp - prev_timestamp) > self.time_gap_threshold:
                    time_chapters.append(current_chapter)
                    current_chapter = [path]
                else:
                    current_chapter.append(path)
        if current_chapter:
            time_chapters.append(current_chapter)

        print(f"Separated photos into {len(time_chapters)} distinct Time Chapters.")
        
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        os.makedirs(output_dir)

        global_cluster_id = 0

        for chapter_idx, chapter_paths in enumerate(time_chapters):
            print(f"\nProcessing Time Chapter {chapter_idx + 1}/{len(time_chapters)} ({len(chapter_paths)} photos)...")
            
            features_list = []
            valid_paths = []
            bboxes = {}
            semantics = {}
            
            for path in chapter_paths:
                # Upgraded to extract the image, bounding box, and the semantic label
                subject_img, bbox, category = self.isolate_subject_and_classify(path)
                if subject_img is None: continue
                
                feat = self.extract_subject_features(subject_img)
                features_list.append(feat)
                valid_paths.append(path)
                bboxes[path] = bbox
                semantics[path] = category

            if not valid_paths:
                continue
                
            if len(valid_paths) == 1:
                labels = [0]
            else:
                scaled_features = StandardScaler().fit_transform(np.array(features_list))
                dbscan = DBSCAN(eps=self.dbscan_eps, min_samples=self.min_samples, metric='cosine')
                labels = dbscan.fit_predict(scaled_features)

            clusters = {}
            for path, label in zip(valid_paths, labels):
                clusters.setdefault(label, []).append(path)

            for label, paths in clusters.items():
                if label == -1:
                    folder = os.path.join(output_dir, "Unclassified_Noise")
                    os.makedirs(folder, exist_ok=True)
                    for p in paths: shutil.copy(p, folder)
                    continue
                
                # --- SEMANTIC FOLDER NAMING ---
                # Find the most commonly predicted object in this cluster
                cluster_labels = [semantics[p] for p in paths]
                dominant_label = Counter(cluster_labels).most_common(1)[0][0]
                
                cluster_folder = os.path.join(output_dir, f"Chapter_{chapter_idx}_{dominant_label.title()}_{global_cluster_id}")
                os.makedirs(cluster_folder, exist_ok=True)
                global_cluster_id += 1
                
                scored_photos = [(self.score_aesthetics(p), p) for p in paths]
                scored_photos.sort(key=lambda x: x[0], reverse=True)
                
                best_score, best_path = scored_photos[0]
                
                # --- POST-PROCESSING THE BEST SHOT ---
                
                # 1. Save the unedited/raw Best Shot
                raw_best_name = f"RAW_BEST_SCORE_{int(best_score)}_{os.path.basename(best_path)}"
                shutil.copy(best_path, os.path.join(cluster_folder, raw_best_name))

                # 2. Save the Enhanced Best Shot
                best_name = f"ENHANCED_BEST_SCORE_{int(best_score)}_{os.path.basename(best_path)}"
                best_output_path = os.path.join(cluster_folder, best_name)
                print(f"    -> Enhancing Best Shot: {dominant_label}...")
                self.enhance_best_shot(best_path, best_output_path, bboxes[best_path])
                
                if len(scored_photos) > 1:
                    alts_folder = os.path.join(cluster_folder, "Alternates")
                    os.makedirs(alts_folder, exist_ok=True)
                    for score, path in scored_photos[1:]:
                        # The alternates are copied raw, completely unedited.
                        alt_name = f"raw_alt_score_{int(score)}_{os.path.basename(path)}"
                        shutil.copy(path, os.path.join(alts_folder, alt_name))

        print(f"\nPipeline Complete! Check the folders in: {output_dir}")

if __name__ == "__main__":
    # Configure your exact paths here for local testing
    INPUT_DIR = "/Users/mohit/Documents/imgcase/dataset"
    OUTPUT_DIR = "/Users/mohit/Documents/imgcase/dataset_curated"

    # Initialize and run the standalone pipeline
    curator = SubjectAwareCurator(phash_thresh=4, dbscan_eps=0.30, min_samples=1, time_gap_threshold=1800)
    curator.run_pipeline(INPUT_DIR, OUTPUT_DIR)

