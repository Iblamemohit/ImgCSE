/**
 * Spatio-Temporal Burst & Scene Clustering
 * Prevents transitive chaining collapse (e.g. 96 daytime photos merged into 1 scene)
 * and keeps distinct moments, night shots, and locations properly separated.
 */

import { hammingDistance } from "./phash.js?v=3";

/**
 * Computes Cosine Distance between two vectors: 1 - cosine_similarity
 */
export function cosineDistance(vecA, vecB) {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  const len = vecA.length;

  for (let i = 0; i < len; i++) {
    const a = vecA[i];
    const b = vecB[i];
    dot += a * b;
    normA += a * a;
    normB += b * b;
  }

  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  if (denom === 0) return 0;
  const sim = Math.max(-1, Math.min(1, dot / denom));
  return 1 - sim;
}

/**
 * Computes fused Spatio-Temporal & Perceptual distance between two photos
 */
export function computePhotoDistance(photoA, photoB, options = {}) {
  const {
    maxBurstSeconds = 90,   // Max time span between photos in the same scene burst
    timeDecaySeconds = 60   // Burst half-life
  } = options;

  const dtSeconds = Math.abs(photoA.timestamp - photoB.timestamp) / 1000.0;

  // Hard temporal limit: Photos taken > maxBurstSeconds apart are distinct scenes
  if (dtSeconds > maxBurstSeconds) {
    return 1.0;
  }

  // 1. Perceptual Hash difference (if available)
  let dPhash = 0.5;
  if (photoA.hash && photoB.hash) {
    dPhash = hammingDistance(photoA.hash, photoB.hash) / 64.0;
  }

  // 2. High-Dimensional Spatial Gradient & Color distance
  let dVisual = dPhash;
  if (photoA.features && photoB.features) {
    const dCos = cosineDistance(photoA.features, photoB.features);
    dVisual = 0.5 * dPhash + 0.5 * dCos;
  }

  // 3. Temporal penalty factor
  const dTemporal = 1.0 - Math.exp(-dtSeconds / Math.max(1, timeDecaySeconds));

  // 4. Combined distance
  return 0.60 * dVisual + 0.40 * dTemporal;
}

/**
 * Clusters sorted photos into distinct scenes using seed-constrained burst grouping.
 * Guarantees zero transitive chain explosion.
 * @param {Array<Object>} photosList - Photos sorted chronologically
 * @param {Object} options
 * @returns {Array<number>} cluster labels (0, 1, 2, ... for each photo)
 */
export function clusterPhotosSpatioTemporal(photosList, options = {}) {
  const n = photosList.length;
  if (n === 0) return [];
  if (n === 1) return [0];

  const {
    threshold = 0.28,      // Max distance to join active scene (0.20 strict, 0.28 balanced, 0.38 relaxed)
    maxBurstSeconds = 90,  // Max time span of a single scene
    timeDecaySeconds = 60
  } = options;

  const config = { maxBurstSeconds, timeDecaySeconds };
  const labels = new Int32Array(n);
  let currentClusterId = 0;

  // Seed-constrained clustering
  let seedIndex = 0;
  labels[0] = currentClusterId;

  for (let i = 1; i < n; i++) {
    const photo = photosList[i];
    const seedPhoto = photosList[seedIndex];
    const prevPhoto = photosList[i - 1];

    const distToSeed = computePhotoDistance(photo, seedPhoto, config);
    const distToPrev = computePhotoDistance(photo, prevPhoto, config);

    // To belong to the same scene:
    // 1. Must be close to the scene's seed photo
    // 2. Must be close to the immediately preceding frame
    if (distToSeed <= threshold && distToPrev <= (threshold * 1.15)) {
      labels[i] = currentClusterId;
    } else {
      // Start a new Scene
      currentClusterId++;
      labels[i] = currentClusterId;
      seedIndex = i;
    }
  }

  return Array.from(labels);
}
