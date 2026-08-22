/**
 * Client-Side ZIP Packaging & Export Module using JSZip
 * Builds ZIP archives 100% in browser memory and triggers instant download.
 */

/**
 * Triggers a browser file download from a Blob or URL
 */
export function triggerDownload(blobOrUrl, filename) {
  const link = document.createElement("a");
  if (typeof blobOrUrl === "string") {
    link.href = blobOrUrl;
  } else {
    link.href = URL.createObjectURL(blobOrUrl);
  }
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  setTimeout(() => {
    if (typeof blobOrUrl !== "string") {
      URL.revokeObjectURL(link.href);
    }
  }, 2000);
}

/**
 * Creates and downloads a ZIP containing only the Enhanced Best Shots
 */
export async function downloadBestShotsZip(curationResults, onZipProgress = () => {}) {
  if (typeof window.JSZip === "undefined") {
    throw new Error("JSZip library is not loaded.");
  }

  const zip = new window.JSZip();
  const folder = zip.folder("ImgCSE_Best_Shots");

  const bestShots = curationResults.bestShots;
  for (let i = 0; i < bestShots.length; i++) {
    const shot = bestShots[i];
    const num = String(i + 1).padStart(2, "0");
    const filename = `Best_Shot_${num}.jpg`;
    
    // Add enhanced image blob
    folder.file(filename, shot.enhanced.blob);
  }

  onZipProgress(30, "Generating Best Shots archive...");
  const content = await zip.generateAsync({ type: "blob", compression: "DEFLATE" }, (metadata) => {
    onZipProgress(Math.round(metadata.percent), `Packing ZIP archive: ${Math.round(metadata.percent)}%`);
  });

  triggerDownload(content, "ImgCSE_Best_Shots.zip");
}

/**
 * Creates and downloads a ZIP containing the complete hierarchical album
 * with Chapters, Scenes, Best Shots, and Alternates
 */
export async function downloadFullCuratedAlbumZip(curationResults, onZipProgress = () => {}) {
  if (typeof window.JSZip === "undefined") {
    throw new Error("JSZip library is not loaded.");
  }

  const zip = new window.JSZip();
  const root = zip.folder("ImgCSE_Curated_Album");

  let photoCount = 0;
  const chapters = curationResults.chapters;

  for (let cIdx = 0; cIdx < chapters.length; cIdx++) {
    const chapter = chapters[cIdx];
    const chapterFolder = root.folder(`Chapter_${chapter.chapterIndex}`);

    for (let sIdx = 0; sIdx < chapter.scenes.length; sIdx++) {
      const scene = chapter.scenes[sIdx];
      const sceneFolder = chapterFolder.folder(`Scene_${sIdx + 1}`);

      // 1. Enhanced Best Shot
      sceneFolder.file(`ENHANCED_Best_Shot.jpg`, scene.bestShot.enhanced.blob);

      // 2. Raw Best Shot original file
      sceneFolder.file(`RAW_Original_${scene.bestShot.name}`, scene.bestShot.file);
      photoCount++;

      // 3. Alternates
      if (scene.alternates.length > 0) {
        const altFolder = sceneFolder.folder("Alternates");
        for (let aIdx = 0; aIdx < scene.alternates.length; aIdx++) {
          const alt = scene.alternates[aIdx];
          altFolder.file(`Alt_${aIdx + 1}_${alt.name}`, alt.file);
          photoCount++;
        }
      }
    }
  }

  onZipProgress(20, "Compressing curated folders...");
  const content = await zip.generateAsync({ type: "blob", compression: "DEFLATE" }, (metadata) => {
    onZipProgress(Math.round(metadata.percent), `Packaging full album: ${Math.round(metadata.percent)}%`);
  });

  triggerDownload(content, "ImgCSE_Full_Curated_Album.zip");
}
