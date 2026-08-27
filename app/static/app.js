const fileInput = document.getElementById("file-input");
const dropzone = document.getElementById("dropzone");
const gallery = document.getElementById("gallery");
const galleryStatus = document.getElementById("gallery-status");
const healthEl = document.getElementById("health");
const preview = document.getElementById("preview");
const previewImage = document.getElementById("preview-image");
const previewName = document.getElementById("preview-name");
const runBtn = document.getElementById("run-btn");
const clearBtn = document.getElementById("clear-btn");
const resultsPanel = document.getElementById("results-panel");
const banner = document.getElementById("banner");
const bannerTitle = document.getElementById("banner-title");
const bannerCopy = document.getElementById("banner-copy");
const loading = document.getElementById("loading");
const results = document.getElementById("results");
const sgImage = document.getElementById("sg-image");
const yoloImage = document.getElementById("yolo-image");
const sgDets = document.getElementById("sg-dets");
const yoloDets = document.getElementById("yolo-dets");

let selected = null;
let objectUrl = null;

async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (data.models_loaded) {
      healthEl.dataset.state = "ok";
      healthEl.textContent = `${data.device} · models ready`;
    } else {
      healthEl.dataset.state = "err";
      healthEl.textContent = "models not loaded";
    }
  } catch {
    healthEl.dataset.state = "err";
    healthEl.textContent = "api unreachable";
  }
}

function revokePreview() {
  if (objectUrl) {
    URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  }
}

function setSelected(next) {
  revokePreview();
  selected = next;
  objectUrl = next && next.type === "file" ? next.previewUrl : null;
  gallery.querySelectorAll("button").forEach((b) => b.classList.remove("active"));

  if (!next) {
    preview.hidden = true;
    previewImage.removeAttribute("src");
    previewName.textContent = "";
    fileInput.value = "";
    return;
  }

  preview.hidden = false;
  previewImage.src = next.previewUrl;
  previewName.textContent = next.label;
  if (next.type === "example") {
    const match = gallery.querySelector(`[data-filename="${CSS.escape(next.filename)}"]`);
    if (match) match.classList.add("active");
  }
}

function setBusy(busy) {
  runBtn.disabled = busy;
  if (busy) {
    resultsPanel.hidden = false;
    loading.hidden = false;
    results.hidden = true;
    banner.hidden = true;
  } else {
    loading.hidden = true;
  }
}

function hideResults() {
  resultsPanel.hidden = true;
  loading.hidden = true;
  results.hidden = true;
  banner.hidden = true;
}

function renderChips(ul, detections) {
  ul.innerHTML = "";
  if (!detections.length) {
    const li = document.createElement("li");
    li.className = "none";
    li.textContent = "No detections";
    ul.appendChild(li);
    return;
  }
  for (const det of detections) {
    const li = document.createElement("li");
    if (det.label.toLowerCase() === "snake") li.className = "snake";
    li.textContent = `${det.label} ${Math.round(det.confidence * 100)}%`;
    ul.appendChild(li);
  }
}

function showResult(data) {
  setBusy(false);
  resultsPanel.hidden = false;
  results.hidden = false;
  banner.hidden = false;
  banner.className = data.snake_detected ? "banner alert" : "banner ok";
  if (data.snake_detected) {
    bannerTitle.textContent = `Snake detected (${data.snake_count})`;
    bannerCopy.textContent =
      "SnakeGuard boxed the snake. Pretrained YOLOv8s has no snake class, so it cannot draw that box.";
  } else {
    bannerTitle.textContent = "No snake detected";
    bannerCopy.textContent =
      "Both models ran on the same image. Compare COCO-class objects to see that SnakeGuard retained them.";
  }
  sgImage.src = `data:image/jpeg;base64,${data.snakeguard.image_b64}`;
  yoloImage.src = `data:image/jpeg;base64,${data.yolov8.image_b64}`;
  renderChips(sgDets, data.snakeguard.detections);
  renderChips(yoloDets, data.yolov8.detections);
}

async function postJson(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || "Inference failed");
  return data;
}

function selectFile(file) {
  setSelected({
    type: "file",
    file,
    label: file.name,
    previewUrl: URL.createObjectURL(file),
  });
  hideResults();
}

function selectExample(filename) {
  setSelected({
    type: "example",
    filename,
    label: filename,
    previewUrl: `/api/examples/${encodeURIComponent(filename)}`,
  });
  hideResults();
}

async function runComparison() {
  if (!selected) return;
  setBusy(true);
  try {
    if (selected.type === "file") {
      const form = new FormData();
      form.append("file", selected.file);
      const res = await fetch("/api/infer", { method: "POST", body: form });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || "Inference failed");
      showResult(data);
    } else {
      const data = await postJson("/api/infer/example", { filename: selected.filename });
      showResult(data);
    }
  } catch (err) {
    setBusy(false);
    hideResults();
    alert(err.message);
  }
}

async function loadExamples() {
  try {
    const res = await fetch("/api/examples");
    const data = await res.json();
    const examples = data.examples || [];
    gallery.innerHTML = "";
    if (!examples.length) {
      galleryStatus.textContent = "none yet";
      const p = document.createElement("p");
      p.className = "empty";
      p.textContent = "Drop images into test_image/ and refresh.";
      gallery.appendChild(p);
      return;
    }
    galleryStatus.textContent = `${examples.length} available`;
    for (const ex of examples) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.title = ex.filename;
      btn.dataset.filename = ex.filename;
      const img = document.createElement("img");
      img.src = `/api/examples/${encodeURIComponent(ex.filename)}`;
      img.alt = ex.filename;
      btn.appendChild(img);
      btn.addEventListener("click", () => selectExample(ex.filename));
      gallery.appendChild(btn);
    }
  } catch {
    galleryStatus.textContent = "failed to load";
  }
}

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  const file = e.dataTransfer.files[0];
  if (file) selectFile(file);
});
fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  if (file) selectFile(file);
});
runBtn.addEventListener("click", runComparison);
clearBtn.addEventListener("click", () => {
  setSelected(null);
  hideResults();
});

checkHealth();
loadExamples();
