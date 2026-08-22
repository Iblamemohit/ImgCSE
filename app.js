/**
 * ImgCSE — Main Frontend Controller (100% On-Device Single Page App)
 */

import { runClientCuratorPipeline } from "./js/curator.js?v=6";
import { downloadBestShotsZip, downloadFullCuratedAlbumZip, triggerDownload } from "./js/zip-builder.js?v=6";

// Application State
let stagedFiles = [];
let curationResults = null;
let currentModalShot = null;
let isShowingEnhancedInModal = true;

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
const modalImgOriginal = document.getElementById("modal-img-original");
const modalImgEnhanced = document.getElementById("modal-img-enhanced");
const toggleViewBtn = document.getElementById("toggle-view-btn");
const toggleViewText = document.getElementById("toggle-view-text");
const modalDownloadEnhancedBtn = document.getElementById("modal-download-enhanced-btn");
const modalDownloadRawBtn = document.getElementById("modal-download-raw-btn");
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
    const mins = (val / 60).toFixed(1).replace(".0", "");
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
  const val = parseInt(settingVibrance.value, 10);
  if (val === 0) valVibrance.textContent = "0% (Raw)";
  else valVibrance.textContent = `+${val}%`;
});

// Segmented Buttons for Crop
cropSegmentedBtns.forEach(btn => {
  btn.addEventListener("click", () => {
    cropSegmentedBtns.forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    settingCrop.value = btn.getAttribute("data-value");
  });
});

// Start Curation
startCurationBtn.addEventListener("click", () => {
  if (stagedFiles.length === 0) return;
  startCurationProcess();
});

// Reset & Curate More
startOverBtn.addEventListener("click", () => {
  stagedFiles = [];
  curationResults = null;
  renderStagedStrip();
  showScreen("upload");
});

// ZIP Download Handlers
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

toggleViewBtn.addEventListener("click", toggleModalComparison);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !compareModal.classList.contains("hidden")) {
    closeModal();
  } else if (e.code === "Space" && !compareModal.classList.contains("hidden")) {
    e.preventDefault();
    toggleModalComparison();
  }
});

modalDownloadEnhancedBtn.addEventListener("click", () => {
  if (!currentModalShot) return;
  triggerDownload(currentModalShot.enhanced.blob, `Enhanced_${currentModalShot.name}`);
});

modalDownloadRawBtn.addEventListener("click", () => {
  if (!currentModalShot) return;
  triggerDownload(currentModalShot.file, `Raw_${currentModalShot.name}`);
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
    img.src = URL.createObjectURL(file);
    img.onload = () => URL.revokeObjectURL(img.src);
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
    <div class="photo-card-media">
      <img src="${photo.enhanced.url}" alt="${photo.name}" class="photo-card-img" loading="lazy">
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
          👁️ Compare
        </button>
        <button type="button" class="btn-card-action btn-card-download btn-download-action">
          ⬇️ Save
        </button>
      </div>
      ${scene.alternates.length > 0 ? `
        <div class="alternates-drawer">
          <div class="alternates-strip" id="alts-${scene.sceneId}"></div>
        </div>
      ` : ""}
    </div>
  `;

  // Bind Card Buttons
  const compareBtn = card.querySelector(".btn-compare-action");
  compareBtn.addEventListener("click", () => openModal(photo, scene));

  const downloadBtn = card.querySelector(".btn-download-action");
  downloadBtn.addEventListener("click", () => {
    triggerDownload(photo.enhanced.blob, `Best_Shot_Scene_${scene.sceneNumber}.jpg`);
  });

  // Render Alternates Thumbnails if present
  if (scene.alternates.length > 0) {
    const altsContainer = card.querySelector(`#alts-${scene.sceneId}`);
    scene.alternates.forEach(alt => {
      const thumb = document.createElement("img");
      thumb.className = "alt-thumb";
      thumb.src = alt.thumbUrl;
      thumb.title = `Alternate shot (Score: ${alt.aesthetic ? alt.aesthetic.scoreDisplay : "N/A"})`;
      thumb.addEventListener("click", () => {
        triggerDownload(alt.file, alt.name);
      });
      altsContainer.appendChild(thumb);
    });
  }

  return card;
}

// ================= Modal Functions =================

function openModal(photo, scene) {
  currentModalShot = photo;
  modalSceneTitle.textContent = `Scene ${scene.sceneNumber} — Comparison`;
  modalScoreBadge.textContent = `Score: ${photo.aesthetic ? photo.aesthetic.scoreDisplay : 90}`;

  // Load raw image on-demand for inspection
  if (photo.file) {
    const rawUrl = URL.createObjectURL(photo.file);
    modalImgOriginal.src = rawUrl;
    currentModalShot._rawModalUrl = rawUrl;
  } else {
    modalImgOriginal.src = photo.thumbUrl;
  }
  modalImgEnhanced.src = photo.enhanced.url;

  isShowingEnhancedInModal = true;
  updateModalToggleState();

  compareModal.classList.remove("hidden");
}

function closeModal() {
  compareModal.classList.add("hidden");
  if (currentModalShot && currentModalShot._rawModalUrl) {
    URL.revokeObjectURL(currentModalShot._rawModalUrl);
    currentModalShot._rawModalUrl = null;
  }
  currentModalShot = null;
}

function toggleModalComparison() {
  isShowingEnhancedInModal = !isShowingEnhancedInModal;
  updateModalToggleState();
}

function updateModalToggleState() {
  if (isShowingEnhancedInModal) {
    modalImgEnhanced.classList.add("active");
    modalImgOriginal.classList.remove("active");
    toggleViewText.textContent = "✨ Showing: Enhanced (4:5 Crop)";
    toggleViewBtn.style.borderColor = "var(--accent-cyan)";
  } else {
    modalImgEnhanced.classList.remove("active");
    modalImgOriginal.classList.add("active");
    toggleViewText.textContent = "📷 Showing: Original";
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
