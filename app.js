/**
 * ImgCSE — Main Frontend Controller
 */

import { runClientCuratorPipeline } from "./js/curator.js?v=7";
import { downloadBestShotsZip, downloadFullCuratedAlbumZip, triggerDownload } from "./js/zip-builder.js?v=7";
import { enhanceImage } from "./js/enhancer.js?v=7";

// Application State
let stagedFiles = [];
let curationResults = null;
let currentModalScene = null;
let currentScenePhotos = [];
let currentModalPhotoIndex = 0;
let isShowingEnhancedInModal = true;
let activeModalRawUrl = null;

// DOM Elements
const screenUpload = document.getElementById("screen-upload");
const screenProcessing = document.getElementById("screen-processing");
const screenResults = document.getElementById("screen-results");

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const browseBtn = document.getElementById("browse-btn");
const stagedPreviewContainer = document.getElementById("staged-preview-container");
const stagedCountText = document.getElementById("staged-count-text");
const stagedThumbsStrip = document.getElementById("staged-thumbs-strip");
const clearStagedBtn = document.getElementById("clear-staged-btn");

const settingsToggle = document.getElementById("settings-toggle");
const settingsPanel = document.getElementById("settings-panel");

const settingBurst = document.getElementById("setting-burst");
const valBurst = document.getElementById("val-burst");

const settingSimilarity = document.getElementById("setting-similarity");
const valSimilarity = document.getElementById("val-similarity");

const settingChapterGap = document.getElementById("setting-chapter-gap");
const valChapterGap = document.getElementById("val-chapter-gap");

const settingVibrance = document.getElementById("setting-vibrance");
const valVibrance = document.getElementById("val-vibrance");

const settingCrop = document.getElementById("setting-crop");
const cropSegmentedBtns = document.querySelectorAll("#crop-segmented-group .segmented-btn");

const startCurationBtn = document.getElementById("start-curation-btn");

// Processing Elements
const progressPercent = document.getElementById("progress-percent");
const progressTitle = document.getElementById("progress-title");
const progressDetail = document.getElementById("progress-detail");
const progressBarFill = document.getElementById("progress-bar-fill");

// Results Elements
const statTotalUploaded = document.getElementById("stat-total-uploaded");
const statBestShots = document.getElementById("stat-best-shots");
const statDuplicatesFiltered = document.getElementById("stat-duplicates-filtered");
const statScenesCount = document.getElementById("stat-scenes-count");
const bestShotsGrid = document.getElementById("best-shots-grid");

const downloadBestZipBtn = document.getElementById("download-best-zip-btn");
const downloadFullAlbumBtn = document.getElementById("download-full-album-btn");
const startOverBtn = document.getElementById("start-over-btn");

// Modal Elements
const compareModal = document.getElementById("compare-modal");
const closeModalBtn = document.getElementById("close-modal-btn");
const modalSceneTitle = document.getElementById("modal-scene-title");
const modalScoreBadge = document.getElementById("modal-score-badge");
const modalPhotoName = document.getElementById("modal-photo-name");
const modalCounterBadge = document.getElementById("modal-counter-badge");
const modalImgOriginal = document.getElementById("modal-img-original");
const modalImgEnhanced = document.getElementById("modal-img-enhanced");
const modalPrevBtn = document.getElementById("modal-prev-btn");
const modalNextBtn = document.getElementById("modal-next-btn");
const toggleViewBtn = document.getElementById("toggle-view-btn");
const toggleViewText = document.getElementById("toggle-view-text");
const modalToggleControls = document.getElementById("modal-toggle-controls");
const modalFilmstrip = document.getElementById("modal-filmstrip");
const modalSetBestBtn = document.getElementById("modal-set-best-btn");
const modalDownloadCurrentBtn = document.getElementById("modal-download-current-btn");
const modalDownloadEnhancedBtn = document.getElementById("modal-download-enhanced-btn");
const toast = document.getElementById("toast");

// ================= Event Listeners =================

// File Browsing & Drop
browseBtn.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", (e) => handleFilesAdded(e.target.files));

// Drag & Drop
["dragenter", "dragover"].forEach(eventName => {
  dropzone.addEventListener(eventName, (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropzone.classList.add("drag-over");
  });
});

["dragleave", "drop"].forEach(eventName => {
  dropzone.addEventListener(eventName, (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropzone.classList.remove("drag-over");
  });
});

dropzone.addEventListener("drop", (e) => {
  const dt = e.dataTransfer;
  if (dt && dt.files && dt.files.length > 0) {
    handleFilesAdded(dt.files);
  }
});

clearStagedBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  stagedFiles = [];
  renderStagedStrip();
});

// Settings Accordion
settingsToggle.addEventListener("click", () => {
  const isExpanded = settingsToggle.getAttribute("aria-expanded") === "true";
  settingsToggle.setAttribute("aria-expanded", !isExpanded);
  settingsPanel.classList.toggle("hidden", isExpanded);
});

// Interactive Sliders Event Listeners
settingBurst.addEventListener("input", () => {
  const val = parseInt(settingBurst.value, 10);
  if (val >= 60) {
    const mins = (val / 60).toFixed(val % 60 === 0 ? 0 : 1);
    valBurst.textContent = `${val}s (${mins}m)`;
  } else {
    valBurst.textContent = `${val} sec`;
  }
});

settingSimilarity.addEventListener("input", () => {
  const val = parseFloat(settingSimilarity.value);
  let label = "Balanced";
  if (val <= 0.15) label = "Pinpoint Strict";
  else if (val <= 0.30) label = "Strict";
  else if (val <= 0.50) label = "Balanced";
  else if (val <= 0.70) label = "Relaxed";
  else label = "Ultra Merged";
  valSimilarity.textContent = `${val.toFixed(2)} (${label})`;
});

settingChapterGap.addEventListener("input", () => {
  valChapterGap.textContent = `${settingChapterGap.value} min`;
});

settingVibrance.addEventListener("input", () => {
  valVibrance.textContent = `+${settingVibrance.value}%`;
});

// Segmented Aspect Ratio Control
cropSegmentedBtns.forEach(btn => {
  btn.addEventListener("click", () => {
    cropSegmentedBtns.forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    settingCrop.value = btn.dataset.value;
  });
});

// Start Curation Button
startCurationBtn.addEventListener("click", () => {
  if (stagedFiles.length === 0) return;
  startCurationProcess();
});

// Start Over Button
startOverBtn.addEventListener("click", () => {
  stagedFiles = [];
  curationResults = null;
  fileInput.value = "";
  renderStagedStrip();
  showScreen("upload");
});

// ZIP Download Buttons
downloadBestZipBtn.addEventListener("click", async () => {
  if (!curationResults) return;
  showToast("Packing Best Shots ZIP...");
  try {
    await downloadBestShotsZip(curationResults, (pct, status) => {
      showToast(status);
    });
    showToast("Downloaded Best Shots ZIP!");
  } catch (err) {
    console.error(err);
    showToast("Error packaging ZIP.");
  }
});

downloadFullAlbumBtn.addEventListener("click", async () => {
  if (!curationResults) return;
  showToast("Packing Full Curated Album ZIP...");
  try {
    await downloadFullCuratedAlbumZip(curationResults, (pct, status) => {
      showToast(status);
    });
    showToast("Downloaded Full Album ZIP!");
  } catch (err) {
    console.error(err);
    showToast("Error packaging full album.");
  }
});

// Modal Events
closeModalBtn.addEventListener("click", closeModal);
compareModal.addEventListener("click", (e) => {
  if (e.target === compareModal) closeModal();
});

modalPrevBtn.addEventListener("click", () => {
  if (currentScenePhotos.length <= 1) return;
  const newIndex = (currentModalPhotoIndex - 1 + currentScenePhotos.length) % currentScenePhotos.length;
  selectModalPhoto(newIndex);
});

modalNextBtn.addEventListener("click", () => {
  if (currentScenePhotos.length <= 1) return;
  const newIndex = (currentModalPhotoIndex + 1) % currentScenePhotos.length;
  selectModalPhoto(newIndex);
});

toggleViewBtn.addEventListener("click", toggleModalComparison);

document.addEventListener("keydown", (e) => {
  if (compareModal.classList.contains("hidden")) return;

  if (e.key === "Escape") {
    closeModal();
  } else if (e.key === "ArrowLeft") {
    modalPrevBtn.click();
  } else if (e.key === "ArrowRight") {
    modalNextBtn.click();
  } else if (e.code === "Space") {
    e.preventDefault();
    toggleModalComparison();
  }
});

// "Set as Best Shot" Action
modalSetBestBtn.addEventListener("click", async () => {
  if (!currentModalScene || currentModalPhotoIndex === 0) return;
  const newBestPhoto = currentScenePhotos[currentModalPhotoIndex];
  const oldBestPhoto = currentModalScene.bestShot;

  // Enhance new best photo if not already enhanced
  if (!newBestPhoto.enhanced) {
    showToast("Enhancing newly selected Best Shot...");
    const cropRatio = settingCrop.value;
    const vibranceBoost = parseInt(settingVibrance.value, 10);
    newBestPhoto.enhanced = await enhanceImage(newBestPhoto.file, newBestPhoto.bbox, { cropRatio, vibranceBoost });
  }

  // 1. Swap positions in the scene: newBest becomes scene.bestShot, rest become alternates
  currentModalScene.bestShot = newBestPhoto;
  currentModalScene.alternates = currentScenePhotos.filter(p => p.id !== newBestPhoto.id);

  // 2. Update global bestShots array
  if (curationResults && curationResults.bestShots) {
    const idxInGlobal = curationResults.bestShots.findIndex(p => p.id === oldBestPhoto.id);
    if (idxInGlobal >= 0) {
      curationResults.bestShots[idxInGlobal] = newBestPhoto;
    }
  }

  // 3. Update currentScenePhotos array with new best shot at index 0
  currentScenePhotos = [newBestPhoto, ...currentModalScene.alternates];

  // 4. Re-render background gallery grid
  renderResultsScreen(curationResults);

  // 5. Re-render modal filmstrip and select the new best shot (index 0)
  renderModalFilmstrip();
  selectModalPhoto(0);

  showToast(`⭐ Selected! This photo is now the Best Shot for Scene ${currentModalScene.sceneNumber}.`);
});

modalDownloadCurrentBtn.addEventListener("click", () => {
  const photo = currentScenePhotos[currentModalPhotoIndex];
  if (!photo) return;
  triggerDownload(photo.file, photo.name);
  showToast(`Downloaded ${photo.name}`);
});

modalDownloadEnhancedBtn.addEventListener("click", () => {
  const bestShot = currentModalScene.bestShot;
  if (!bestShot || !bestShot.enhanced) return;
  triggerDownload(bestShot.enhanced.blob, `Enhanced_${bestShot.name}`);
  showToast("Downloaded Enhanced Best Shot!");
});

// ================= Core Workflow Functions =================

function handleFilesAdded(fileList) {
  const newFiles = Array.from(fileList).filter(f => f.type.startsWith("image/"));
  if (newFiles.length === 0) {
    showToast("Please upload valid image files (JPG, PNG, WebP).");
    return;
  }

  // Merge unique by name and size
  for (const nf of newFiles) {
    if (!stagedFiles.some(sf => sf.name === nf.name && sf.size === nf.size)) {
      stagedFiles.push(nf);
    }
  }

  renderStagedStrip();
}

function renderStagedStrip() {
  if (stagedFiles.length === 0) {
    stagedPreviewContainer.classList.add("hidden");
    startCurationBtn.classList.add("disabled");
    stagedThumbsStrip.innerHTML = "";
    return;
  }

  stagedPreviewContainer.classList.remove("hidden");
  startCurationBtn.classList.remove("disabled");
  stagedCountText.textContent = `${stagedFiles.length} photo${stagedFiles.length === 1 ? "" : "s"} ready for curation`;

  stagedThumbsStrip.innerHTML = "";
  // Show first 12 thumbnails
  const previewSlice = stagedFiles.slice(0, 12);
  previewSlice.forEach(file => {
    const img = document.createElement("img");
    img.className = "staged-thumb";
    const url = URL.createObjectURL(file);
    img.src = url;
    img.onload = () => URL.revokeObjectURL(url);
    stagedThumbsStrip.appendChild(img);
  });
}

async function startCurationProcess() {
  showScreen("processing");

  const options = {
    burstWindowSeconds: parseInt(settingBurst.value, 10),
    similarityThreshold: parseFloat(settingSimilarity.value),
    chapterGapMinutes: parseInt(settingChapterGap.value, 10),
    vibranceBoost: parseInt(settingVibrance.value, 10),
    cropRatio: settingCrop.value
  };

  try {
    curationResults = await runClientCuratorPipeline(
      stagedFiles,
      options,
      (percent, title, detail) => {
        progressPercent.textContent = `${percent}%`;
        progressBarFill.style.width = `${percent}%`;
        progressTitle.textContent = title;
        progressDetail.textContent = detail;
      }
    );

    renderResultsScreen(curationResults);
    showScreen("results");
  } catch (err) {
    console.error("Curation Pipeline Error:", err);
    alert(`Curation could not complete: ${err.message}`);
    showScreen("upload");
  }
}

function renderResultsScreen(results) {
  statTotalUploaded.textContent = results.totalUploaded;
  statBestShots.textContent = results.bestShotsCount;
  statDuplicatesFiltered.textContent = results.duplicatesFiltered;
  statScenesCount.textContent = results.chapters.reduce((acc, c) => acc + c.scenes.length, 0);

  bestShotsGrid.innerHTML = "";

  results.chapters.forEach(chapter => {
    chapter.scenes.forEach(scene => {
      const best = scene.bestShot;
      const card = createPhotoCard(best, scene);
      bestShotsGrid.appendChild(card);
    });
  });
}

function createPhotoCard(photo, scene) {
  const card = document.createElement("div");
  card.className = "photo-card";

  const score = photo.aesthetic ? photo.aesthetic.scoreDisplay : 90;
  const sceneTitle = `Scene ${scene.sceneNumber}`;

  card.innerHTML = `
    <div class="photo-card-media" title="Click to inspect this scene">
      <img src="${photo.enhanced ? photo.enhanced.url : photo.thumbUrl}" alt="${photo.name}" class="photo-card-img" loading="lazy">
      <div class="card-top-badges">
        <span class="badge-label">${sceneTitle}</span>
        <span class="badge-score">⭐ ${score}</span>
      </div>
    </div>
    <div class="card-content">
      <div class="card-title-row">
        <span class="card-scene-name">${sceneTitle}</span>
        <span class="card-meta-text">${scene.alternates.length > 0 ? `${scene.alternates.length} alternate${scene.alternates.length > 1 ? "s" : ""}` : "Solo Shot"}</span>
      </div>
      <div class="card-action-row">
        <button type="button" class="btn-card-action btn-compare-action">
          👁️ Inspect Scene
        </button>
        <button type="button" class="btn-card-action btn-card-download btn-download-action">
          ⬇️ Save Best
        </button>
      </div>
      ${scene.alternates.length > 0 ? `
        <div class="alternates-drawer">
          <div class="alternates-strip" id="alts-${scene.sceneId}"></div>
        </div>
      ` : ""}
    </div>
  `;

  // Bind Card Media and Compare Click
  const cardMedia = card.querySelector(".photo-card-media");
  cardMedia.addEventListener("click", () => openModal(photo, scene));

  const compareBtn = card.querySelector(".btn-compare-action");
  compareBtn.addEventListener("click", () => openModal(photo, scene));

  const downloadBtn = card.querySelector(".btn-download-action");
  downloadBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    triggerDownload(photo.enhanced ? photo.enhanced.blob : photo.file, `Best_Shot_Scene_${scene.sceneNumber}.jpg`);
  });

  // Render Alternates Thumbnails if present
  if (scene.alternates.length > 0) {
    const altsContainer = card.querySelector(`#alts-${scene.sceneId}`);
    scene.alternates.forEach((alt, altIdx) => {
      const thumb = document.createElement("img");
      thumb.className = "alt-thumb";
      thumb.src = alt.thumbUrl;
      thumb.title = `Alternate #${altIdx + 1} (Score: ${alt.aesthetic ? alt.aesthetic.scoreDisplay : "N/A"}) — Click to view`;
      thumb.addEventListener("click", (e) => {
        e.stopPropagation();
        openModal(alt, scene);
      });
      altsContainer.appendChild(thumb);
    });
  }

  return card;
}

// ================= Modal Functions =================

function openModal(initialPhoto, scene) {
  currentModalScene = scene;
  // Build unified list of all photos in this scene (Best Shot first, then Alternates)
  currentScenePhotos = [scene.bestShot, ...scene.alternates];

  let targetIndex = currentScenePhotos.findIndex(p => p.id === initialPhoto.id);
  if (targetIndex < 0) targetIndex = 0;

  // Render the bottom filmstrip carousel
  renderModalFilmstrip();

  // Select and display the target photo
  selectModalPhoto(targetIndex);

  compareModal.classList.remove("hidden");
}

function renderModalFilmstrip() {
  modalFilmstrip.innerHTML = "";

  currentScenePhotos.forEach((photo, idx) => {
    const isBest = idx === 0;
    const item = document.createElement("div");
    item.className = "filmstrip-item";
    item.title = `${isBest ? "⭐ Best Shot" : `Alternate #${idx}`} (Score: ${photo.aesthetic ? photo.aesthetic.scoreDisplay : "N/A"})`;

    item.innerHTML = `
      <img src="${photo.thumbUrl}" alt="${photo.name}" class="filmstrip-img">
      <span class="filmstrip-badge ${isBest ? "best-badge" : ""}">${isBest ? "BEST" : `#${idx}`}</span>
    `;

    item.addEventListener("click", () => selectModalPhoto(idx));
    modalFilmstrip.appendChild(item);
  });
}

function selectModalPhoto(index) {
  currentModalPhotoIndex = index;
  const photo = currentScenePhotos[index];
  const isBestShot = index === 0;

  // Clean up any previous object URL
  if (activeModalRawUrl) {
    URL.revokeObjectURL(activeModalRawUrl);
    activeModalRawUrl = null;
  }

  // Header info
  modalSceneTitle.textContent = `Scene ${currentModalScene.sceneNumber}`;
  const scoreVal = photo.aesthetic ? photo.aesthetic.scoreDisplay : 90;
  modalScoreBadge.textContent = isBestShot ? `⭐ Score: ${scoreVal} (Best Shot)` : `⭐ Score: ${scoreVal} (Alternate #${index})`;
  modalPhotoName.textContent = photo.name;
  modalCounterBadge.textContent = `${index + 1} of ${currentScenePhotos.length}`;

  // Load raw image on-demand
  if (photo.file) {
    activeModalRawUrl = URL.createObjectURL(photo.file);
    modalImgOriginal.src = activeModalRawUrl;
  } else {
    modalImgOriginal.src = photo.thumbUrl;
  }

  // Handle Best Shot enhanced vs raw toggle
  if (isBestShot && photo.enhanced) {
    modalImgEnhanced.src = photo.enhanced.url;
    modalToggleControls.classList.remove("hidden");
    modalDownloadEnhancedBtn.classList.remove("hidden");
    modalSetBestBtn.classList.add("hidden");
    isShowingEnhancedInModal = true;
  } else {
    modalToggleControls.classList.add("hidden");
    modalDownloadEnhancedBtn.classList.add("hidden");
    modalSetBestBtn.classList.remove("hidden");
    isShowingEnhancedInModal = false;
  }

  updateModalToggleState();

  // Highlight active filmstrip item
  const filmstripItems = modalFilmstrip.querySelectorAll(".filmstrip-item");
  filmstripItems.forEach((item, idx) => {
    item.classList.toggle("active", idx === index);
  });
}

function closeModal() {
  compareModal.classList.add("hidden");
  if (activeModalRawUrl) {
    URL.revokeObjectURL(activeModalRawUrl);
    activeModalRawUrl = null;
  }
  currentModalScene = null;
  currentScenePhotos = [];
}

function toggleModalComparison() {
  const isBestShot = currentModalPhotoIndex === 0;
  if (!isBestShot) return;

  isShowingEnhancedInModal = !isShowingEnhancedInModal;
  updateModalToggleState();
}

function updateModalToggleState() {
  const isBestShot = currentModalPhotoIndex === 0;

  if (isBestShot && isShowingEnhancedInModal) {
    modalImgEnhanced.classList.add("active");
    modalImgOriginal.classList.remove("active");
    toggleViewText.textContent = "✨ Showing: Enhanced (4:5 Crop)";
    toggleViewBtn.style.borderColor = "var(--accent-cyan)";
  } else {
    modalImgEnhanced.classList.remove("active");
    modalImgOriginal.classList.add("active");
    toggleViewText.textContent = isBestShot ? "📷 Showing: Original" : `📷 Alternate #${currentModalPhotoIndex}`;
    toggleViewBtn.style.borderColor = "var(--text-muted)";
  }
}

// ================= Helper Utilities =================

function showScreen(screenName) {
  [screenUpload, screenProcessing, screenResults].forEach(s => s.classList.remove("active"));
  if (screenName === "upload") screenUpload.classList.add("active");
  else if (screenName === "processing") screenProcessing.classList.add("active");
  else if (screenName === "results") screenResults.classList.add("active");
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function showToast(message) {
  toast.textContent = message;
  toast.classList.remove("hidden");
  setTimeout(() => {
    toast.classList.add("hidden");
  }, 2800);
}
