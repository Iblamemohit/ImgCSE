/**
 * Client-Side Post-Processing & Enhancement Module
 * Performs saliency-centered 4:5 / 1:1 cropping and natural color grading (saturation & contrast boosts).
 */

export async function enhanceImage(imageSource, bbox = null, options = {}) {
  const {
    cropRatio = "4:5",      // "4:5", "1:1", "original"
    vibranceBoost = 12,     // 0 to 35%
    preset = "natural"
  } = options;

  let imgElement = imageSource;
  let shouldRevoke = false;
  let objectUrl = null;

  // Support File or Blob input with automatic memory release
  if (imageSource instanceof File || imageSource instanceof Blob) {
    objectUrl = URL.createObjectURL(imageSource);
    imgElement = await new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = (e) => reject(e);
      img.src = objectUrl;
    });
    shouldRevoke = true;
  }

  const origW = imgElement.naturalWidth || imgElement.width;
  const origH = imgElement.naturalHeight || imgElement.height;

  // 1. Calculate Crop Coordinates
  let cropX = 0, cropY = 0, cropW = origW, cropH = origH;

  if (cropRatio !== "original") {
    let targetRatio = 1.0;
    if (cropRatio === "4:5") targetRatio = 4 / 5;
    else if (cropRatio === "1:1") targetRatio = 1.0;
    else if (cropRatio === "16:9") targetRatio = 16 / 9;

    const currentRatio = origW / origH;
    if (currentRatio > targetRatio) {
      cropW = Math.round(origH * targetRatio);
      cropH = origH;
    } else {
      cropW = origW;
      cropH = Math.round(origW / targetRatio);
    }

    // Determine Center of Interest
    let cx = origW / 2;
    let cy = origH / 2;

    if (bbox && Array.isArray(bbox) && bbox.length === 4) {
      const [minX, minY, maxX, maxY] = bbox;
      cx = (minX + maxX) / 2;
      cy = (minY + maxY) / 2;
    }

    cropX = Math.max(0, Math.min(Math.round(cx - cropW / 2), origW - cropW));
    cropY = Math.max(0, Math.min(Math.round(cy - cropH / 2), origH - cropH));
  }

  // 2. Draw cropped region to canvas
  const canvas = document.createElement("canvas");
  canvas.width = cropW;
  canvas.height = cropH;
  const ctx = canvas.getContext("2d");

  ctx.drawImage(imgElement, cropX, cropY, cropW, cropH, 0, 0, cropW, cropH);

  // Immediately release heavy source image from memory
  if (shouldRevoke && objectUrl) {
    imgElement.src = "";
    URL.revokeObjectURL(objectUrl);
  }

  // 3. Color Grading & Post-Processing
  if (vibranceBoost > 0) {
    const imgData = ctx.getImageData(0, 0, cropW, cropH);
    const data = imgData.data;
    const len = data.length;

    // Saturation and contrast factors derived from vibranceBoost percentage
    const satBoost = 1.0 + (vibranceBoost / 100.0);
    const contrastBoost = 1.0 + (vibranceBoost * 0.75 / 100.0);

    // Precompute contrast lookup table (LUT)
    const contrastLut = new Uint8Array(256);
    for (let i = 0; i < 256; i++) {
      const normalized = (i - 128) * contrastBoost + 128;
      contrastLut[i] = Math.max(0, Math.min(255, Math.round(normalized)));
    }

    for (let i = 0; i < len; i += 4) {
      let r = data[i];
      let g = data[i + 1];
      let b = data[i + 2];

      // A. Saturation boost (RGB -> HSL/Luminance -> RGB)
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      r = lum + (r - lum) * satBoost;
      g = lum + (g - lum) * satBoost;
      b = lum + (b - lum) * satBoost;

      // B. Contrast boost using LUT
      const rClamped = Math.max(0, Math.min(255, Math.round(r)));
      const gClamped = Math.max(0, Math.min(255, Math.round(g)));
      const bClamped = Math.max(0, Math.min(255, Math.round(b)));

      data[i] = contrastLut[rClamped];
      data[i + 1] = contrastLut[gClamped];
      data[i + 2] = contrastLut[bClamped];
    }

    ctx.putImageData(imgData, 0, 0);
  }

  // 4. Export as Blob and Data URL
  return new Promise((resolve) => {
    canvas.toBlob((blob) => {
      const url = URL.createObjectURL(blob);
      resolve({
        blob,
        url,
        width: cropW,
        height: cropH
      });
    }, "image/jpeg", 0.95);
  });
}
