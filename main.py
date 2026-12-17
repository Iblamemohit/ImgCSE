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

# Temporary bypass for macOS SSL certificate issues during PyTorch download
ssl._create_default_https_context = ssl._create_unverified_context

class SubjectAwareCurator:
    def __init__(self, phash_thresh=4, dbscan_eps=0.45, min_samples=1, time_gap_threshold=600):
        self.phash_thresh = phash_thresh
        self.dbscan_eps = dbscan_eps
        self.min_samples = min_samples
        self.time_gap_threshold = time_gap_threshold
        
        print("Initializing Pipeline and loading feature models...")
        self.weights = models.MobileNet_V3_Small_Weights.DEFAULT
        self.model = models.mobilenet_v3_small(weights=self.weights)
        self.model.eval()
        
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

    def isolate_subject(self, image_path):
        """
        Uses U^2-Net to isolate foreground subject masks and bounding boxes for smart crop & clarity scoring.
        """
        raw_img = Image.open(image_path).convert('RGB')

        try:
            with open(image_path, 'rb') as i:
                input_data = i.read()
            subject_bytes = remove(input_data)
            img_rgba = Image.open(io.BytesIO(subject_bytes)).convert("RGBA")

            alpha_arr = np.array(img_rgba.split()[3])
            fg_mask = alpha_arr >= 128

            # Landscape / no-subject fallback (require >= 2% confident foreground)
            if fg_mask.mean() < 0.02:
                return raw_img, None, None

            # Tight bounding box from >= 0.50 confidence mask (avoids alpha-tail halo inflation)
            ys, xs = np.where(fg_mask)
            bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

            img_cropped = img_rgba.crop(bbox)
            alpha_crop = img_cropped.split()[3]
            background = Image.new('RGB', img_cropped.size, (255, 255, 255))
            background.paste(img_cropped, mask=alpha_crop)

            return background, bbox, fg_mask

        except Exception as e:
            print(f"Saliency error on {image_path}: {e}")
            return raw_img, None, None

    def extract_subject_features(self, subject_img):
        tensor = self.transform(subject_img).unsqueeze(0)
        with torch.no_grad():
            features = self.model.features(tensor)
            features = self.model.avgpool(features)
            features = torch.flatten(features, 1)
        return features.numpy().flatten()

    def score_aesthetics(self, image_path, subject_mask=None):
        """Scores frame clarity via Laplacian variance & contrast inside subject_mask (or full frame)."""
        try:
            img = cv2.imread(image_path)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            lap = cv2.Laplacian(gray, cv2.CV_64F)
            if subject_mask is not None and subject_mask.shape == gray.shape and np.count_nonzero(subject_mask) >= 64:
                sharpness = lap[subject_mask].var()
                contrast = gray[subject_mask].std()
            else:
                sharpness = lap.var()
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
            masks = {}
            
            for path in chapter_paths:
                subject_img, bbox, fg_mask = self.isolate_subject(path)
                if subject_img is None: continue
                
                feat = self.extract_subject_features(subject_img)
                features_list.append(feat)
                valid_paths.append(path)
                bboxes[path] = bbox
                masks[path] = fg_mask

            if not valid_paths:
                continue
                
            if len(valid_paths) == 1:
                labels = [0]
            else:
                scaled_features = StandardScaler().fit_transform(np.array(features_list))
                n = len(valid_paths)
                dist_matrix = np.zeros((n, n), dtype=np.float32)
                timestamps = [self.get_image_timestamp(p) for p in valid_paths]
                
                # Compute pairwise cosine distance
                dot = np.dot(scaled_features, scaled_features.T)
                norms = np.linalg.norm(scaled_features, axis=1, keepdims=True)
                cos_sim = dot / np.maximum(np.dot(norms, norms.T), 1e-7)
                cos_dist = np.clip(1.0 - cos_sim, 0.0, 1.0)
                
                for i in range(n):
                    for j in range(i + 1, n):
                        dt = abs(timestamps[i] - timestamps[j])
                        if dt > 15:  # 15 sec burst cutoff window
                            d = 1.0
                        else:
                            d_temp = 1.0 - np.exp(-dt / 15.0)
                            d = 0.55 * cos_dist[i, j] + 0.45 * d_temp
                        dist_matrix[i, j] = d
                        dist_matrix[j, i] = d

                dbscan = DBSCAN(eps=self.dbscan_eps, min_samples=self.min_samples, metric='precomputed')
                labels = dbscan.fit_predict(dist_matrix)

            clusters = {}
            for path, label in zip(valid_paths, labels):
                clusters.setdefault(label, []).append(path)

            for label, paths in clusters.items():
                if label == -1:
                    folder = os.path.join(output_dir, "Unclassified_Noise")
                    os.makedirs(folder, exist_ok=True)
                    for p in paths: shutil.copy(p, folder)
                    continue
                
                # Clean Scene Folder Naming
                scene_number = global_cluster_id + 1
                global_cluster_id += 1
                cluster_folder = os.path.join(output_dir, f"Chapter_{chapter_idx + 1}_Scene_{scene_number}")
                os.makedirs(cluster_folder, exist_ok=True)
                
                scored_photos = [(self.score_aesthetics(p, subject_mask=masks.get(p)), p) for p in paths]
                scored_photos.sort(key=lambda x: x[0], reverse=True)
                
                best_score, best_path = scored_photos[0]
                
                # --- POST-PROCESSING THE BEST SHOT ---
                
                # 1. Save the unedited/raw Best Shot
                raw_best_name = f"RAW_BEST_SCORE_{int(best_score)}_{os.path.basename(best_path)}"
                shutil.copy(best_path, os.path.join(cluster_folder, raw_best_name))

                # 2. Save the Enhanced Best Shot
                best_name = f"ENHANCED_BEST_SCORE_{int(best_score)}_{os.path.basename(best_path)}"
                best_output_path = os.path.join(cluster_folder, best_name)
                print(f"    -> Enhancing Best Shot for Scene {scene_number}...")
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

    # Initialize and run the standalone pipeline with 15s burst & 10-minute chapter gap
    curator = SubjectAwareCurator(phash_thresh=4, dbscan_eps=0.45, min_samples=1, time_gap_threshold=600)
    curator.run_pipeline(INPUT_DIR, OUTPUT_DIR)

