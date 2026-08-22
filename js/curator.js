/**
 * ImgCSE Core On-Device Curation Pipeline
 * Orchestrates: pHash deduplication -> Temporal chaptering -> Saliency detection ->
 * Aesthetic scoring -> Neural feature extraction -> DBSCAN clustering -> Smart enhancement.
 */

import { computePHash, filterDuplicates } from "./phash.js?v=3";
import { getImageTimestamp, groupIntoTimeChapters } from "./exif-parser.js?v=3";
import { scoreAesthetics } from "./aesthetic.js?v=3";
import { detectSubjectBoundingBox } from "./saliency.js?v=3";
import { extractVisualFeatures } from "./features.js?v=3";
import { clusterPhotosSpatioTemporal } from "./clustering.js?v=3";
import { enhanceImage } from "./enhancer.js?v=3";

/**
 * Loads a File into an HTMLImageElement
 */
function loadImageFromFile(file) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    const url = URL.createObjectURL(file);
    img.onload = () => resolve({ img, url });
    img.onerror = (e) => {
      URL.revokeObjectURL(url);
      reject(e);
    };
    img.src = url;
  });
}

/**
 * Runs the complete curation pipeline on a list of uploaded File objects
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

  // Spatio-Temporal clustering parameters from interactive sliders
  const threshold = similarityThreshold;
  const maxBurstSeconds = burstWindowSeconds;
  const timeDecaySeconds = Math.max(15, Math.round(burstWindowSeconds * 0.6));
  const chapterGapSeconds = chapterGapMinutes * 60;
  const phashThresh = 4;

  const totalFiles = files.length;
  if (totalFiles === 0) throw new Error("No photos provided.");

  // Stage 1: Load images & extract metadata (0% - 25%)
  onProgress(5, "Reading photo metadata & dates...", `0 of ${totalFiles} loaded`);
  const loadedPhotos = [];

  for (let i = 0; i < totalFiles; i++) {
    const file = files[i];
    try {
      const [imgData, timestamp] = await Promise.all([
        loadImageFromFile(file),
        getImageTimestamp(file)
      ]);

      const photoId = `photo_${i}_${Date.now()}`;
      loadedPhotos.push({
        id: photoId,
        file,
        name: file.name,
        img: imgData.img,
        originalUrl: imgData.url,
        timestamp,
        sizeBytes: file.size
      });
    } catch (err) {
      console.warn(`Failed to decode image ${file.name}:`, err);
    }

    const pct = Math.round(5 + (i / totalFiles) * 20);
    onProgress(pct, "Loading photos...", `${i + 1} of ${totalFiles} ready`);
  }

  if (loadedPhotos.length === 0) {
    throw new Error("Could not decode any valid image files.");
  }

  // Stage 2: pHash Duplicate Detection (25% - 40%)
  onProgress(25, "Filtering identical & burst duplicates...", "Computing perceptual hashes");
  const hashedPhotos = [];

  for (let i = 0; i < loadedPhotos.length; i++) {
    const p = loadedPhotos[i];
    const hash = await computePHash(p.img);
    p.hash = hash;
    hashedPhotos.push(p);

    const pct = Math.round(25 + (i / loadedPhotos.length) * 15);
    onProgress(pct, "Analyzing duplicates...", `${i + 1} of ${loadedPhotos.length}`);
  }

  const uniquePhotos = filterDuplicates(hashedPhotos, phashThresh);
  const duplicatesCount = loadedPhotos.length - uniquePhotos.length;

  // Stage 3: Temporal Chaptering (60% - 70%)
  onProgress(65, "Segmenting timeline chapters...", `${uniquePhotos.length} photos sorted`);
  uniquePhotos.sort((a, b) => a.timestamp - b.timestamp);
  const chapters = groupIntoTimeChapters(uniquePhotos, chapterGapSeconds);

  // Stage 4: Saliency, Quality & Visual Feature Extraction (70% - 80%)
  for (let i = 0; i < uniquePhotos.length; i++) {
    const photo = uniquePhotos[i];
    const aesthetic = await scoreAesthetics(photo.img);
    const bbox = await detectSubjectBoundingBox(photo.img);
    const features = extractVisualFeatures(photo.img);

    photo.aesthetic = aesthetic;
    photo.bbox = bbox;
    photo.features = features;

    const pct = Math.round(70 + (i / uniquePhotos.length) * 10);
    onProgress(pct, "Evaluating photo quality & details...", `${i + 1} of ${uniquePhotos.length}`);
  }

  // Stage 5: Spatio-Temporal Scene Clustering & Best Shot Selection (80% - 90%)
  onProgress(82, "Clustering scenes & picking best shots...", "Fusing visual features & burst timestamps");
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

  // Stage 6: Enhance Best Shots (90% - 100%)
  onProgress(90, "Polishing & color-grading best shots...", "Applying smart crop & vibrance");

  for (let i = 0; i < allBestShots.length; i++) {
    const best = allBestShots[i];
    const enhanced = await enhanceImage(best.img, best.bbox, { cropRatio, vibranceBoost });
    best.enhanced = enhanced;

    const pct = Math.round(90 + (i / allBestShots.length) * 9);
    onProgress(pct, "Enhancing curated best shots...", `${i + 1} of ${allBestShots.length}`);
  }

  onProgress(100, "Curation Complete!", "Ready to preview & download");

  return {
    totalUploaded: totalFiles,
    totalProcessed: loadedPhotos.length,
    duplicatesFiltered: duplicatesCount,
    uniqueRetained: uniquePhotos.length,
    chaptersCount: curatedChapters.length,
    bestShotsCount: allBestShots.length,
    chapters: curatedChapters,
    bestShots: allBestShots
  };
}
