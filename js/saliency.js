/**
 * Client-Side Saliency & Subject Bounding Box Detector
 * Detects the focal subject in an image using multi-scale color contrast & edge saliency.
 * Provides bounding box coordinates [min_x, min_y, max_x, max_y] for smart Instagram 4:5 cropping.
 */

export async function detectSubjectBoundingBox(imageSource) {
  const origW = imageSource.naturalWidth || imageSource.width;
  const origH = imageSource.naturalHeight || imageSource.height;

  const sampleSize = 160;
  const canvas = document.createElement("canvas");
  canvas.width = sampleSize;
  canvas.height = sampleSize;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(imageSource, 0, 0, sampleSize, sampleSize);

  const imgData = ctx.getImageData(0, 0, sampleSize, sampleSize).data;
  const numPixels = sampleSize * sampleSize;

  // 1. Calculate Average Image Color
  let avgR = 0, avgG = 0, avgB = 0;
  for (let i = 0; i < numPixels; i++) {
    const idx = i * 4;
    avgR += imgData[idx];
    avgG += imgData[idx + 1];
    avgB += imgData[idx + 2];
  }
  avgR /= numPixels;
  avgG /= numPixels;
  avgB /= numPixels;

  // 2. Compute Pixel-level Contrast Saliency + Edge Gradient
  const saliencyMap = new Float32Array(numPixels);
  let maxSaliency = 0;

  for (let y = 1; y < sampleSize - 1; y++) {
    for (let x = 1; x < sampleSize - 1; x++) {
      const idx = (y * sampleSize + x) * 4;
      const r = imgData[idx];
      const g = imgData[idx + 1];
      const b = imgData[idx + 2];

      // Color distance from mean
      const dr = r - avgR;
      const dg = g - avgG;
      const db = b - avgB;
      const colorDist = Math.sqrt(dr * dr + dg * dg + db * db);

      // Sobel gradient magnitude
      const idxL = (y * sampleSize + (x - 1)) * 4;
      const idxR = (y * sampleSize + (x + 1)) * 4;
      const idxT = ((y - 1) * sampleSize + x) * 4;
      const idxB = ((y + 1) * sampleSize + x) * 4;

      const lumL = 0.299 * imgData[idxL] + 0.587 * imgData[idxL + 1] + 0.114 * imgData[idxL + 2];
      const lumR = 0.299 * imgData[idxR] + 0.587 * imgData[idxR + 1] + 0.114 * imgData[idxR + 2];
      const lumT = 0.299 * imgData[idxT] + 0.587 * imgData[idxT + 1] + 0.114 * imgData[idxT + 2];
      const lumB = 0.299 * imgData[idxB] + 0.587 * imgData[idxB + 1] + 0.114 * imgData[idxB + 2];

      const gradX = lumR - lumL;
      const gradY = lumB - lumT;
      const edgeGrad = Math.sqrt(gradX * gradX + gradY * gradY);

      // Center bias weighting (photographers naturally frame subjects near center/thirds)
      const cx = (x - sampleSize / 2) / (sampleSize / 2);
      const cy = (y - sampleSize / 2) / (sampleSize / 2);
      const centerDistSq = cx * cx + cy * cy;
      const centerWeight = Math.exp(-centerDistSq * 0.8);

      const sal = (colorDist * 0.4 + edgeGrad * 0.6) * centerWeight;
      saliencyMap[y * sampleSize + x] = sal;
      if (sal > maxSaliency) maxSaliency = sal;
    }
  }

  // 3. Threshold top salient pixels to bound the subject
  const threshold = maxSaliency * 0.45;
  let minX = sampleSize, maxX = 0;
  let minY = sampleSize, maxY = 0;
  let salientCount = 0;

  for (let y = 0; y < sampleSize; y++) {
    for (let x = 0; x < sampleSize; x++) {
      if (saliencyMap[y * sampleSize + x] >= threshold) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        salientCount++;
      }
    }
  }

  // If too few salient pixels or full landscape spread, fallback to center
  if (salientCount < (sampleSize * sampleSize * 0.03) || minX >= maxX || minY >= maxY) {
    return null; // Center crop fallback
  }

  // Scale back to original image dimensions
  const scaleX = origW / sampleSize;
  const scaleY = origH / sampleSize;

  return [
    Math.round(minX * scaleX),
    Math.round(minY * scaleY),
    Math.round(maxX * scaleX),
    Math.round(maxY * scaleY)
  ];
}
