/**
 * Aesthetic Quality & Sharpness Scoring Module (100% on-device)
 * Computes Laplacian variance (sharpness), luminance standard deviation (contrast),
 * and dynamic range balance on HTML5 Canvas.
 */

export async function scoreAesthetics(imageSource) {
  // Downsample to a standardized max dimension (e.g. 640px) for consistent, fast scoring
  const targetDim = 640;
  let w = imageSource.naturalWidth || imageSource.width;
  let h = imageSource.naturalHeight || imageSource.height;

  if (w > targetDim || h > targetDim) {
    const scale = targetDim / Math.max(w, h);
    w = Math.round(w * scale);
    h = Math.round(h * scale);
  }

  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(imageSource, 0, 0, w, h);

  const imgData = ctx.getImageData(0, 0, w, h).data;
  const numPixels = w * h;
  const gray = new Float32Array(numPixels);

  // 1. Convert to Grayscale
  let sumGray = 0;
  for (let i = 0; i < numPixels; i++) {
    const idx = i * 4;
    const g = 0.299 * imgData[idx] + 0.587 * imgData[idx + 1] + 0.114 * imgData[idx + 2];
    gray[i] = g;
    sumGray += g;
  }
  const meanGray = sumGray / numPixels;

  // 2. Compute Contrast (Standard Deviation of Grayscale)
  let sumSquaredDiff = 0;
  let blownHighlights = 0;
  let crushedShadows = 0;

  for (let i = 0; i < numPixels; i++) {
    const diff = gray[i] - meanGray;
    sumSquaredDiff += diff * diff;
    if (gray[i] > 250) blownHighlights++;
    if (gray[i] < 5) crushedShadows++;
  }
  const contrast = Math.sqrt(sumSquaredDiff / numPixels);

  // 3. Compute Sharpness via Laplacian Variance (3x3 Kernel)
  // Kernel: [0, 1, 0; 1, -4, 1; 0, 1, 0]
  let sumLap = 0;
  let countLap = 0;
  const lapValues = new Float32Array((w - 2) * (h - 2));

  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const c = gray[y * w + x];
      const top = gray[(y - 1) * w + x];
      const bottom = gray[(y + 1) * w + x];
      const left = gray[y * w + (x - 1)];
      const right = gray[y * w + (x + 1)];

      const lap = top + bottom + left + right - 4 * c;
      lapValues[countLap++] = lap;
      sumLap += lap;
    }
  }

  const meanLap = sumLap / countLap;
  let sumLapSqDiff = 0;
  for (let i = 0; i < countLap; i++) {
    const d = lapValues[i] - meanLap;
    sumLapSqDiff += d * d;
  }
  const sharpness = sumLapSqDiff / countLap; // Laplacian variance

  // 4. Exposure Balance Factor (penalize completely washed out or pure black images)
  const blownRatio = blownHighlights / numPixels;
  const shadowRatio = crushedShadows / numPixels;
  const exposurePenalty = (blownRatio > 0.3 || shadowRatio > 0.4) ? 0.75 : 1.0;

  // 5. Final Aesthetic Score
  const rawScore = (sharpness * 0.7 + contrast * 0.3) * exposurePenalty;

  // 6. Intuitive Normalized Score Display (60 - 99 scale)
  const normalized = Math.min(99, Math.max(60, Math.round(60 + 38 * (1 - Math.exp(-rawScore / 800)))));

  return {
    rawScore,
    sharpness: Math.round(sharpness),
    contrast: Math.round(contrast),
    scoreDisplay: normalized
  };
}
