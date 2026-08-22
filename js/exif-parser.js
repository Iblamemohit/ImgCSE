/**
 * Client-Side EXIF Metadata & Timestamp Extractor
 * Reads EXIF DateTimeOriginal / CreateDate / ModifyDate directly from file array buffers.
 * Seamlessly parses camera / smartphone filename timestamp conventions (e.g. IMG_YYYYMMDD_HHMMSS).
 * Falls back gracefully to File.lastModified.
 */

/**
 * Extracts accurate timestamp in milliseconds for an uploaded image file
 * @param {File} file
 * @returns {Promise<number>} timestamp in ms
 */
export async function getImageTimestamp(file) {
  // 1. Try reading EXIF APP1 header (JPEG)
  try {
    const buffer = await file.slice(0, 128 * 1024).arrayBuffer();
    const view = new DataView(buffer);

    if (view.getUint16(0, false) === 0xFFD8) {
      const exifDate = parseJpegExifDate(view);
      if (exifDate) {
        const parsed = parseExifDateStringToTimestamp(exifDate);
        if (parsed) return parsed;
      }
    }
  } catch (e) {
    // Ignore and fallback
  }

  // 2. Try parsing timestamp from filename (common for PNG, HEIC, screenshots, mobile camera rolls)
  const fnTimestamp = parseTimestampFromFilename(file.name);
  if (fnTimestamp) return fnTimestamp;

  // 3. Fallback to file's last modified timestamp
  return file.lastModified || Date.now();
}

/**
 * Parses timestamp from typical smartphone / camera filename patterns
 * Examples: IMG_20260613_115423051.png, 20240501_143000.jpg, PXL_20240501_143000
 */
export function parseTimestampFromFilename(filename) {
  if (!filename) return null;

  // Pattern 1: YYYYMMDD_HHMMSS (e.g. IMG_20260613_115423051.png or 20260613_115423)
  const match1 = filename.match(/(\d{4})(\d{2})(\d{2})[_-](\d{2})(\d{2})(\d{2})/);
  if (match1) {
    const year = parseInt(match1[1], 10);
    const month = parseInt(match1[2], 10) - 1;
    const day = parseInt(match1[3], 10);
    const hour = parseInt(match1[4], 10);
    const min = parseInt(match1[5], 10);
    const sec = parseInt(match1[6], 10);
    if (year >= 1995 && year <= 2040 && month >= 0 && month < 12 && day >= 1 && day <= 31 && hour < 24 && min < 60 && sec < 60) {
      const d = new Date(year, month, day, hour, min, sec);
      return d.getTime();
    }
  }

  // Pattern 2: YYYY-MM-DD_HH-MM-SS or YYYY.MM.DD_HH.MM.SS
  const match2 = filename.match(/(\d{4})[-.](\d{2})[-.](\d{2})[_\sT-](\d{2})[-.](\d{2})[-.](\d{2})/);
  if (match2) {
    const year = parseInt(match2[1], 10);
    const month = parseInt(match2[2], 10) - 1;
    const day = parseInt(match2[3], 10);
    const hour = parseInt(match2[4], 10);
    const min = parseInt(match2[5], 10);
    const sec = parseInt(match2[6], 10);
    if (year >= 1995 && year <= 2040 && month >= 0 && month < 12 && day >= 1 && day <= 31) {
      const d = new Date(year, month, day, hour, min, sec);
      return d.getTime();
    }
  }

  return null;
}

function parseJpegExifDate(view) {
  let offset = 2;
  const length = view.byteLength;

  while (offset < length - 4) {
    const marker = view.getUint16(offset, false);
    offset += 2;

    if (marker === 0xFFE1) { // APP1 Marker (EXIF)
      const app1Length = view.getUint16(offset, false);
      offset += 2;

      // Check for "Exif\0\0"
      const exifHeader = view.getUint32(offset, false);
      if (exifHeader === 0x45786966 && view.getUint16(offset + 4, false) === 0x0000) {
        const tiffOffset = offset + 6;
        const isLittleEndian = view.getUint16(tiffOffset, false) === 0x4949;

        const firstIfdOffset = view.getUint32(tiffOffset + 4, isLittleEndian);
        const ifd0 = tiffOffset + firstIfdOffset;

        // Search in IFD0 & Exif SubIFD
        const exifSubIfdOffset = findTagOffset(view, tiffOffset, ifd0, 0x8769, isLittleEndian);
        const targetIfd = exifSubIfdOffset ? tiffOffset + exifSubIfdOffset : ifd0;

        // Tag 0x9003: DateTimeOriginal, 0x9004: DateTimeDigitized, 0x0132: DateTime
        for (const tag of [0x9003, 0x9004, 0x0132]) {
          const dateStr = readStringTag(view, tiffOffset, targetIfd, tag, isLittleEndian);
          if (dateStr) return dateStr;
        }
      }
      break;
    } else if ((marker & 0xFF00) === 0xFF00) {
      const segLength = view.getUint16(offset, false);
      offset += segLength;
    } else {
      break;
    }
  }
  return null;
}

function findTagOffset(view, tiffOffset, ifdOffset, targetTag, isLittleEndian) {
  if (ifdOffset + 2 > view.byteLength) return null;
  const entryCount = view.getUint16(ifdOffset, isLittleEndian);
  let pos = ifdOffset + 2;

  for (let i = 0; i < entryCount; i++) {
    if (pos + 12 > view.byteLength) break;
    const tag = view.getUint16(pos, isLittleEndian);
    if (tag === targetTag) {
      return view.getUint32(pos + 8, isLittleEndian);
    }
    pos += 12;
  }
  return null;
}

function readStringTag(view, tiffOffset, ifdOffset, targetTag, isLittleEndian) {
  if (ifdOffset + 2 > view.byteLength) return null;
  const entryCount = view.getUint16(ifdOffset, isLittleEndian);
  let pos = ifdOffset + 2;

  for (let i = 0; i < entryCount; i++) {
    if (pos + 12 > view.byteLength) break;
    const tag = view.getUint16(pos, isLittleEndian);
    if (tag === targetTag) {
      const count = view.getUint32(pos + 4, isLittleEndian);
      const valueOffset = count > 4 ? tiffOffset + view.getUint32(pos + 8, isLittleEndian) : pos + 8;
      
      let str = "";
      for (let j = 0; j < count - 1; j++) {
        if (valueOffset + j >= view.byteLength) break;
        const charCode = view.getUint8(valueOffset + j);
        if (charCode === 0) break;
        str += String.fromCharCode(charCode);
      }
      return str.trim();
    }
    pos += 12;
  }
  return null;
}

function parseExifDateStringToTimestamp(str) {
  // Format is "YYYY:MM:DD HH:MM:SS"
  const parts = str.split(" ");
  if (parts.length < 2) return null;
  const dateParts = parts[0].split(":");
  const timeParts = parts[1].split(":");
  if (dateParts.length === 3 && timeParts.length === 3) {
    const d = new Date(
      parseInt(dateParts[0], 10),
      parseInt(dateParts[1], 10) - 1,
      parseInt(dateParts[2], 10),
      parseInt(timeParts[0], 10),
      parseInt(timeParts[1], 10),
      parseInt(timeParts[2], 10)
    );
    return d.getTime();
  }
  return null;
}

/**
 * Groups sorted photos into chronological time chapters based on threshold in seconds
 */
export function groupIntoTimeChapters(sortedPhotos, timeGapSeconds = 300) {
  const chapters = [];
  let currentChapter = [];

  for (let i = 0; i < sortedPhotos.length; i++) {
    const photo = sortedPhotos[i];
    if (i === 0) {
      currentChapter.push(photo);
    } else {
      const prevPhoto = sortedPhotos[i - 1];
      const gapSeconds = (photo.timestamp - prevPhoto.timestamp) / 1000;
      if (gapSeconds > timeGapSeconds) {
        chapters.push(currentChapter);
        currentChapter = [photo];
      } else {
        currentChapter.push(photo);
      }
    }
  }

  if (currentChapter.length > 0) {
    chapters.push(currentChapter);
  }

  return chapters;
}
