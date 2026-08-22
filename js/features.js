/**
 * Robust On-Device Visual Feature Extractor
 * Extracts a high-dimensional spatial-color-gradient descriptor:
 * 1. Normalized Chrominance (luminance-invariant colors, resilient to low-light/night)
 * 2. Spatial 4x4 Grid Edge/Gradient Energies (Sobel-like high-frequency structure)
 * 3. Spatial Hue & Saturation Distribution
 * 4. Local Contrast Moments
 */

/**
 * Extracts a 128-dimensional structural & color descriptor from HTMLImageElement or HTMLCanvasElement
 * @param {HTMLImageElement|HTMLCanvasElement} imageSource
 * @returns {Float32Array} 128-D feature vector
 */
export function extractVisualFeatures(imageSource) {
  const canvas = document.createElement("canvas");
  const size = 64;
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(imageSource, 0, 0, size, size);

  const imgData = ctx.getImageData(0, 0, size, size).data;
  const features = [];

  // Convert image to Grayscale buffer and Chrominance buffer for fast spatial gradient & color analysis
  const gray = new Float32Array(size * size);
  const normR = new Float32Array(size * size);
  const normG = new Float32Array(size * size);
  const normB = new Float32Array(size * size);

  for (let i = 0; i < size * size; i++) {
    const idx = i * 4;
    const r = imgData[idx] / 255.0;
    const g = imgData[idx + 1] / 255.0;
    const b = imgData[idx + 2] / 255.0;

    // Perceptual luminance
    const luma = 0.299 * r + 0.587 * g + 0.114 * b;
    gray[i] = luma;

    // Normalized chrominance (resilient to dark night vs bright daylight shifts)
    const sum = r + g + b + 1e-4;
    normR[i] = r / sum;
    normG[i] = g / sum;
    normB[i] = b / sum;
  }

  // 1. Spatial 4x4 Grid Analysis (16 cells)
  // For each cell:
  // - Mean Normalized R, G, B (3 dims)
  // - Mean Luminance & Luminance Variance (2 dims)
  // - Mean Horizontal & Vertical Edge Gradient Energy (2 dims)
  // -> 16 cells * 7 features = 112 dimensions
  const cells = 4;
  const cellSize = size / cells;

  for (let gy = 0; gy < cells; gy++) {
    for (let gx = 0; gx < cells; gx++) {
      let sumNR = 0, sumNG = 0, sumNB = 0;
      let sumLuma = 0, sumLumaSq = 0;
      let sumGradX = 0, sumGradY = 0;
      let pixelCount = 0;

      const yStart = gy * cellSize;
      const yEnd = (gy + 1) * cellSize;
      const xStart = gx * cellSize;
      const xEnd = (gx + 1) * cellSize;

      for (let y = yStart; y < yEnd; y++) {
        for (let x = xStart; x < xEnd; x++) {
          const idx = y * size + x;
          sumNR += normR[idx];
          sumNG += normG[idx];
          sumNB += normB[idx];

          const luma = gray[idx];
          sumLuma += luma;
          sumLumaSq += luma * luma;

          // Gradient computation (clamped boundaries)
          const xPrev = Math.max(0, x - 1);
          const xNext = Math.min(size - 1, x + 1);
          const yPrev = Math.max(0, y - 1);
          const yNext = Math.min(size - 1, y + 1);

          const gxVal = Math.abs(gray[y * size + xNext] - gray[y * size + xPrev]);
          const gyVal = Math.abs(gray[yNext * size + x] - gray[yPrev * size + x]);

          sumGradX += gxVal;
          sumGradY += gyVal;
          pixelCount++;
        }
      }

      const meanNR = sumNR / pixelCount;
      const meanNG = sumNG / pixelCount;
      const meanNB = sumNB / pixelCount;

      const meanLuma = sumLuma / pixelCount;
      const varLuma = Math.sqrt(Math.max(0, (sumLumaSq / pixelCount) - (meanLuma * meanLuma)));

      const meanGradX = sumGradX / pixelCount;
      const meanGradY = sumGradY / pixelCount;

      features.push(meanNR, meanNG, meanNB, meanLuma, varLuma, meanGradX, meanGradY);
    }
  }

  // 2. Global Normalized Chrominance & Edge Histogram (16 dimensions)
  // 8 bins for color temperature / hue indicator + 8 bins for gradient magnitude distribution
  const colorBins = new Float32Array(8);
  const gradBins = new Float32Array(8);

  for (let y = 1; y < size - 1; y++) {
    for (let x = 1; x < size - 1; x++) {
      const idx = y * size + x;
      // Simple pseudo-hue bin [0..7] based on normalized RGB ratios
      const nr = normR[idx];
      const ng = normG[idx];
      const nb = normB[idx];
      const maxVal = Math.max(nr, ng, nb);
      const minVal = Math.min(nr, ng, nb);
      const delta = maxVal - minVal;

      let hue = 0;
      if (delta > 0.05) {
        if (maxVal === nr) hue = ((ng - nb) / delta) % 6;
        else if (maxVal === ng) hue = (nb - nr) / delta + 2;
        else hue = (nr - ng) / delta + 4;
        if (hue < 0) hue += 6;
      }
      const hueBin = Math.min(7, Math.max(0, Math.floor((hue / 6) * 8)));
      colorBins[hueBin]++;

      // Gradient magnitude
      const gxVal = Math.abs(gray[y * size + (x + 1)] - gray[y * size + (x - 1)]);
      const gyVal = Math.abs(gray[(y + 1) * size + x] - gray[(y - 1) * size + x]);
      const mag = Math.sqrt(gxVal * gxVal + gyVal * gyVal);
      const gradBin = Math.min(7, Math.max(0, Math.floor(mag * 8)));
      gradBins[gradBin]++;
    }
  }

  const innerCount = (size - 2) * (size - 2);
  for (let i = 0; i < 8; i++) {
    features.push(colorBins[i] / innerCount);
  }
  for (let i = 0; i < 8; i++) {
    features.push(gradBins[i] / innerCount);
  }

  return new Float32Array(features);
}
