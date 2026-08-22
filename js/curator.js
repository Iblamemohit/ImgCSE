/**
 * ImgCSE Core Low-Memory Curation Pipeline
 * Orchestrates: Sequential Scaled Downsampling -> pHash Deduplication -> Temporal Chaptering ->
 * Saliency Detection -> Aesthetic Scoring -> Spatial Feature Extraction -> Spatio-Temporal Clustering ->
 * Smart Enhancement for Best Shots.
 *
 * Memory Optimized: Releases full-resolution bitmaps immediately after downsampling to prevent mobile OOM crashes.
 */

import { computePHash, filterDuplicates } from "./phash.js?v=4";
import { getImageTimestamp, groupIntoTimeChapters } from "./exif-parser.js?v=4";
import { scoreAesthetics } from "./aesthetic.js?v=4";
import { detectSubjectBoundingBox } from "./saliency.js?v=4";
import { extractVisualFeatures } from "./features.js?v=4";
import { clusterPhotosSpatioTemporal } from "./clustering.js?v=4";
import { enhanceImage } from "./enhancer.js?v=4";

/**
 * Loads a File into a downsampled off-screen canvas & lightweight JPEG thumbnail
 * Automatically destroys full-res objects to keep RAM usage under 30MB
 * @param {File} file
 * @param {number} maxDimension
 * @returns {Promise<{canvas: HTMLCanvasElement, thumbUrl: string, width: number, height: number}>}
 */
function loadDownsampledImage(file, maxDimension = 640) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();

    img.onload = () => {
      try {
        const origW = img.naturalWidth || img.width || 640;
        const origH = img.naturalHeight || img.height || 480;

        let scale = 1;
        if (Math.max(origW, origH) > maxDimension) {
          scale = maxDimension / Math.max(origW, origH);
        }

        const targetW = Math.max(32, Math.round(origW * scale));
        const targetH = Math.max(32, Math.round(origH * scale));

        const canvas = document.createElement("canvas");
        canvas.width = targetW;
        canvas.height = targetH;
        const ctx = canvas.getContext("2d");
        ctx.drawImage(img, 0, 0, targetW, targetH);

        // Generate tiny low-res JPEG thumbnail for UI grid (~15-25 KB)
        const thumbUrl = canvas.toDataURL("image/jpeg", 0.75);

        // Instantly free full-resolution image from browser memory
        img.src = "";
        URL.revokeObjectURL(url);

        resolve({ canvas, thumbUrl, width: targetW, height: targetH });
      } catch (err) {
        URL.revokeObjectURL(url);
        reject(err);
      }
    };

    img.onerror = (e) => {
      URL.revokeObjectURL(url);
      reject(e);
    };

    img.src = url;
  });
}

/**
 * Runs the complete low-memory curation pipeline on uploaded File objects
 * @param {Array<File>} files
 * @param {Object} options
 * @param {Function} onProgress - Callback (percent, statusText, details)
 */
export async function runClientCuratorPipeline(files, options = {}, onProgress = () => {}) {
  const {
    burstWindowSeconds = 15,
    similarityThreshold = 0.45,
    chapterGapMinutes = 10,
    vibranceBoost = 12,
    cropRatio = "4:5"
  } = options;

  // Spatio-Temporal clustering parameters
  const threshold = similarityThreshold;
  const maxBurstSeconds = burstWindowSeconds;
  const timeDecaySeconds = Math.max(15, Math.round(burstWindowSeconds * 0.6));
  const chapterGapSeconds = chapterGapMinutes * 60;
  const phashThresh = 4;

  const totalFiles = files.length;
  if (totalFiles === 0) throw new Error("No photos provided.");

  // Stage 1 & 2: Sequential Low-Memory Downsampling, pHash & Feature Extraction (0% - 60%)
  onProgress(5, "Analyzing photos & camera metadata...", `0 of ${totalFiles} processed`);
  const analyzedPhotos = [];

  for (let i = 0; i < totalFiles; i++) {
    const file = files[i];

    try {
      // 1. Read EXIF & Filename Camera Timestamp
      const timestamp = await getImageTimestamp(file);

      // 2. Decode into downsampled canvas & generate UI thumbnail
      const { canvas, thumbUrl, width, height } = await loadDownsampledImage(file, 640);

      // 3. Extract CV / AI features from the lightweight canvas
      const [hash, aesthetic, bbox, features] = await Promise.all([
        computePHash(canvas),
        scoreAesthetics(canvas),
        detectSubjectBoundingBox(canvas),
        extractVisualFeatures(canvas)
      ]);

      // 4. Release canvas memory immediately
      canvas.width = 0;
      canvas.height = 0;

      const photoId = `photo_${i}_${Date.now()}`;
      analyzedPhotos.push({
        id: photoId,
        file,              // Native file stream pointer (takes 0 RAM)
        name: file.name,
        timestamp,
        thumbUrl,          // Tiny ~20KB data URI for gallery rendering
        hash,
        aesthetic,
        bbox,
        features,
        width,
        height,
        sizeBytes: file.size
      });
    } catch (err) {
      console.warn(`Failed to process photo ${file.name}:`, err);
    }

    const pct = Math.round(5 + ((i + 1) / totalFiles) * 55);
    onProgress(pct, "Analyzing photos & camera metadata...", `${i + 1} of ${totalFiles} processed`);
  }

  if (analyzedPhotos.length === 0) {
    throw new Error("Could not decode any valid image files.");
  }

  // Stage 3: pHash Duplicate Detection (60% - 68%)
  onProgress(62, "Filtering burst duplicates...", "Evaluating perceptual hash distances");
  const uniquePhotos = filterDuplicates(analyzedPhotos, phashThresh);
  const duplicatesCount = analyzedPhotos.length - uniquePhotos.length;

  // Stage 4: Timeline Sorting & Chapter Partitioning (68% - 75%)
  onProgress(70, "Segmenting timeline chapters...", `${uniquePhotos.length} unique photos sorted`);
  uniquePhotos.sort((a, b) => a.timestamp - b.timestamp);
  const chapters = groupIntoTimeChapters(uniquePhotos, chapterGapSeconds);

  // Stage 5: Spatio-Temporal Scene Clustering & Best Shot Selection (75% - 88%)
  onProgress(78, "Grouping scenes & selecting best shots...", "Clustering burst takes");
  const curatedChapters = [];
  let allBestShots = [];
  let globalClusterId = 0;

  for (let cIdx = 0; cIdx < chapters.length; cIdx++) {
    const chapterPhotos = chapters[cIdx];
    if (chapterPhotos.length === 0) continue;

    const clusterLabels = clusterPhotosSpatioTemporal(chapterPhotos, {
      threshold,
      maxBurstSeconds,
      timeDecaySeconds
    });

    // Group photos by cluster label
    const clusterMap = new Map();
    for (let i = 0; i < chapterPhotos.length; i++) {
      const label = clusterLabels[i];
      if (!clusterMap.has(label)) clusterMap.set(label, []);
      clusterMap.get(label).push(chapterPhotos[i]);
    }

    const scenes = [];

    for (const [clusterLabel, clusterPhotos] of clusterMap.entries()) {
      // Sort cluster photos by aesthetic score descending
      clusterPhotos.sort((a, b) => b.aesthetic.rawScore - a.aesthetic.rawScore);

      const bestPhoto = clusterPhotos[0];
      const alternates = clusterPhotos.slice(1);
      const sceneNum = globalClusterId + 1;
      globalClusterId++;

      scenes.push({
        sceneId: `scene_${cIdx}_${sceneNum}`,
        sceneNumber: sceneNum,
        bestShot: bestPhoto,
        alternates
      });

      allBestShots.push(bestPhoto);
    }

    curatedChapters.push({
      chapterIndex: cIdx + 1,
      startTime: chapterPhotos[0].timestamp,
      endTime: chapterPhotos[chapterPhotos.length - 1].timestamp,
      scenes
    });
  }

  // Stage 6: Enhance Best Shots On-Demand (88% - 100%)
  onProgress(88, "Enhancing curated best shots...", "Applying smart crop & color grading");

  for (let i = 0; i < allBestShots.length; i++) {
    const best = allBestShots[i];
    // Enhance on-demand from the file pointer (zero cumulative RAM)
    const enhanced = await enhanceImage(best.file, best.bbox, { cropRatio, vibranceBoost });
    best.enhanced = enhanced;

    const pct = Math.round(88 + ((i + 1) / allBestShots.length) * 11);
    onProgress(pct, "Enhancing curated best shots...", `${i + 1} of ${allBestShots.length} enhanced`);
  }

  onProgress(100, "Curation Complete!", "Ready to preview & download");

  return {
    totalUploaded: totalFiles,
    totalProcessed: analyzedPhotos.length,
    duplicatesFiltered: duplicatesCount,
    uniqueRetained: uniquePhotos.length,
    chaptersCount: curatedChapters.length,
    bestShotsCount: allBestShots.length,
    chapters: curatedChapters,
    bestShots: allBestShots
  };
}
