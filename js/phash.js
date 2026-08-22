/**
 * Perceptual Hash (pHash) module running 100% on-device in JavaScript.
 * Implements 2D Discrete Cosine Transform (DCT-II) on 32x32 grayscale image canvas,
 * computes 64-bit binary hash from 8x8 low frequency coefficients vs median.
 */

// Precompute 1D DCT-II cosine matrix for size 32
const N = 32;
const c = new Float64Array(N);
for (let i = 1; i < N; i++) c[i] = 1;
c[0] = 1 / Math.sqrt(2);

const cosTable = new Float64Array(N * N);
for (let u = 0; u < N; u++) {
  for (let x = 0; x < N; x++) {
    cosTable[u * N + x] = Math.cos(((2 * x + 1) * u * Math.PI) / (2 * N));
  }
}

/**
 * Computes 2D DCT on 32x32 matrix
 */
function dct2D(matrix32x32) {
  const intermediate = new Float64Array(N * N);
  const dct = new Float64Array(N * N);

  // Row-wise 1D DCT
  for (let y = 0; y < N; y++) {
    for (let u = 0; u < N; u++) {
      let sum = 0;
      for (let x = 0; x < N; x++) {
        sum += matrix32x32[y * N + x] * cosTable[u * N + x];
      }
      intermediate[y * N + u] = sum * (c[u] / 2);
    }
  }

  // Column-wise 1D DCT
  for (let x = 0; x < N; x++) {
    for (let v = 0; v < N; v++) {
      let sum = 0;
      for (let y = 0; y < N; y++) {
        sum += intermediate[y * N + x] * cosTable[v * N + y];
      }
      dct[v * N + x] = sum * (c[v] / 2);
    }
  }

  return dct;
}

/**
 * Computes pHash string (64 characters '0'/'1') from an ImageBitmap or HTMLImageElement
 */
export async function computePHash(imageSource) {
  const canvas = document.createElement("canvas");
  canvas.width = 32;
  canvas.height = 32;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(imageSource, 0, 0, 32, 32);

  const imgData = ctx.getImageData(0, 0, 32, 32).data;
  const gray32x32 = new Float64Array(32 * 32);

  // Convert to grayscale luminance
  for (let i = 0; i < 32 * 32; i++) {
    const idx = i * 4;
    // Standard perceptual luminance formula
    gray32x32[i] = 0.299 * imgData[idx] + 0.587 * imgData[idx + 1] + 0.114 * imgData[idx + 2];
  }

  // 2D DCT
  const dct = dct2D(gray32x32);

  // Extract top-left 8x8 low frequencies (excluding DC term at [0,0] for better luminance invariance)
  const lowFreq = new Float64Array(64);
  let k = 0;
  for (let y = 0; y < 8; y++) {
    for (let x = 0; x < 8; x++) {
      lowFreq[k++] = dct[y * N + x];
    }
  }

  // Compute median excluding DC coefficient
  const sorted = Array.from(lowFreq.slice(1)).sort((a, b) => a - b);
  const median = (sorted[31] + sorted[32]) / 2;

  // Build 64-bit bitstring
  let hashStr = "";
  for (let i = 0; i < 64; i++) {
    hashStr += lowFreq[i] > median ? "1" : "0";
  }

  return hashStr;
}

/**
 * Calculates Hamming distance between two 64-bit pHash strings
 */
export function hammingDistance(hash1, hash2) {
  let dist = 0;
  for (let i = 0; i < 64; i++) {
    if (hash1[i] !== hash2[i]) dist++;
  }
  return dist;
}

/**
 * Filters out duplicate and near-duplicate images using pHash
 * @param {Array<{id: string, hash: string}>} items
 * @param {number} threshold - default 4 (similar to Python imagehash)
 */
export function filterDuplicates(items, threshold = 4) {
  const unique = [];
  const hashes = [];

  for (const item of items) {
    let isDuplicate = false;
    for (const existingHash of hashes) {
      if (hammingDistance(item.hash, existingHash) <= threshold) {
        isDuplicate = true;
        break;
      }
    }
    if (!isDuplicate) {
      hashes.push(item.hash);
      unique.push(item);
    }
  }

  return unique;
}
