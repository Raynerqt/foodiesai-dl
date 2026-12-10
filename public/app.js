const ORT_WASM_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];
const RESIZE_SHORT = 256;
const CROP_SIZE = 224;

const state = {
  selectedFile: null,
  previewUrl: null,
  classes: [],
  recipesMap: {},
  recipesList: [],
  sessions: new Map(),
  activeAlternatives: [],
  currentModelUsed: "",
  lastInferenceMs: null,
};

const el = {
  navTabs: document.querySelectorAll(".nav-tab"),
  tabPanels: document.querySelectorAll(".tab-panel"),
  modelStatus: document.getElementById("modelStatus"),
  statusText: document.getElementById("statusText"),
  modelSelect: document.getElementById("modelSelect"),
  dropZone: document.getElementById("dropZone"),
  fileInput: document.getElementById("fileInput"),
  dropPlaceholder: document.getElementById("dropPlaceholder"),
  previewContainer: document.getElementById("previewContainer"),
  previewImage: document.getElementById("previewImage"),
  clearBtn: document.getElementById("clearBtn"),
  predictBtn: document.getElementById("predictBtn"),
  errorBox: document.getElementById("errorBox"),
  emptyResult: document.getElementById("emptyResult"),
  loadingResult: document.getElementById("loadingResult"),
  recipeResult: document.getElementById("recipeResult"),
  resRegion: document.getElementById("resRegion"),
  resCategory: document.getElementById("resCategory"),
  resName: document.getElementById("resName"),
  resDesc: document.getElementById("resDesc"),
  resConfidence: document.getElementById("resConfidence"),
  resConfidenceBar: document.getElementById("resConfidenceBar"),
  resModelMeta: document.getElementById("resModelMeta"),
  alternativesList: document.getElementById("alternativesList"),
  resPrep: document.getElementById("resPrep"),
  resCook: document.getElementById("resCook"),
  resServings: document.getElementById("resServings"),
  resDifficulty: document.getElementById("resDifficulty"),
  resIngredients: document.getElementById("resIngredients"),
  resSteps: document.getElementById("resSteps"),
  resTipBox: document.getElementById("resTipBox"),
  resTip: document.getElementById("resTip"),
  catalogSearch: document.getElementById("catalogSearch"),
  categoryFilter: document.getElementById("categoryFilter"),
  catalogGrid: document.getElementById("catalogGrid"),
};

function switchTab(tabId) {
  el.navTabs.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tabId);
  });
  el.tabPanels.forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tabId}`);
  });
}

function showError(message) {
  if (!message) {
    el.errorBox.classList.add("hidden");
    el.errorBox.textContent = "";
    return;
  }
  el.errorBox.textContent = message;
  el.errorBox.classList.remove("hidden");
}

function setSelectedFile(file) {
  showError("");
  if (!file || !file.type.startsWith("image/")) {
    showError("Mohon pilih file gambar yang valid (JPG, PNG, WEBP).");
    return;
  }

  if (state.previewUrl) {
    URL.revokeObjectURL(state.previewUrl);
  }

  state.selectedFile = file;
  state.previewUrl = URL.createObjectURL(file);

  el.previewImage.src = state.previewUrl;
  el.dropPlaceholder.classList.add("hidden");
  el.previewContainer.classList.remove("hidden");
  el.predictBtn.disabled = false;
}

function clearSelectedFile(e) {
  if (e) e.stopPropagation();
  if (state.previewUrl) {
    URL.revokeObjectURL(state.previewUrl);
  }
  state.selectedFile = null;
  state.previewUrl = null;
  el.fileInput.value = "";
  el.previewImage.removeAttribute("src");
  el.previewContainer.classList.add("hidden");
  el.dropPlaceholder.classList.remove("hidden");
  el.predictBtn.disabled = true;
  showError("");
}

function setResultView(mode) {
  el.emptyResult.classList.toggle("hidden", mode !== "empty");
  el.loadingResult.classList.toggle("hidden", mode !== "loading");
  el.recipeResult.classList.toggle("hidden", mode !== "recipe");
}

async function getOrLoadSession(modelName) {
  if (state.sessions.has(modelName)) {
    return state.sessions.get(modelName);
  }

  if (typeof ort === "undefined") {
    throw new Error("Library ONNX Runtime Web belum termuat. Periksa koneksi internetmu.");
  }

  ort.env.wasm.wasmPaths = ORT_WASM_CDN;
  ort.env.wasm.numThreads = 1;

  const modelUrl = `./models/${encodeURIComponent(modelName)}`;
  const session = await ort.InferenceSession.create(modelUrl, {
    executionProviders: ["wasm"],
  });
  state.sessions.set(modelName, session);
  return session;
}

async function decodeImageSource(file) {
  if (typeof createImageBitmap === "function") {
    const bitmap = await createImageBitmap(file);
    return {
      source: bitmap,
      width: bitmap.width,
      height: bitmap.height,
      cleanup: () => bitmap.close(),
    };
  }

  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      resolve({
        source: img,
        width: img.naturalWidth,
        height: img.naturalHeight,
        cleanup: () => URL.revokeObjectURL(url),
      });
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("Gambar tidak dapat dibaca."));
    };
    img.src = url;
  });
}

async function preprocessImageToTensor(file) {
  const decoded = await decodeImageSource(file);
  try {
    const { source, width, height } = decoded;
    if (!width || !height) {
      throw new Error("Dimensi gambar tidak valid.");
    }

    // Samakan persis dengan torchvision: Resize(256) lalu CenterCrop(224)
    const scale = RESIZE_SHORT / Math.min(width, height);
    const resizedW = Math.max(CROP_SIZE, Math.round(width * scale));
    const resizedH = Math.max(CROP_SIZE, Math.round(height * scale));

    const canvas = document.createElement("canvas");
    canvas.width = resizedW;
    canvas.height = resizedH;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(source, 0, 0, resizedW, resizedH);

    const sx = Math.floor((resizedW - CROP_SIZE) / 2);
    const sy = Math.floor((resizedH - CROP_SIZE) / 2);
    const { data } = ctx.getImageData(sx, sy, CROP_SIZE, CROP_SIZE);

    const planeSize = CROP_SIZE * CROP_SIZE;
    const floatData = new Float32Array(3 * planeSize);

    for (let i = 0; i < planeSize; i++) {
      const rgbaIdx = i * 4;
      floatData[i] = (data[rgbaIdx] / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
      floatData[planeSize + i] =
        (data[rgbaIdx + 1] / 255.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
      floatData[2 * planeSize + i] =
        (data[rgbaIdx + 2] / 255.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
    }

    return new ort.Tensor("float32", floatData, [1, 3, CROP_SIZE, CROP_SIZE]);
  } finally {
    decoded.cleanup();
  }
}

function softmax(logits) {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const val = Math.exp(logits[i] - maxVal);
    exps[i] = val;
    sum += val;
  }
  const probs = new Array(logits.length);
  for (let i = 0; i < logits.length; i++) {
    probs[i] = exps[i] / sum;
  }
  return probs;
}

function renderRecipeDetails(recipe, confidencePercent = null, activeClassId = null) {
  el.resRegion.textContent = recipe.region || "Nusantara";
  el.resCategory.textContent = recipe.category || "Kuliner";
  el.resName.textContent = recipe.name;
  el.resDesc.textContent = recipe.description || "";

  if (confidencePercent !== null) {
    el.resConfidence.textContent = `${confidencePercent.toFixed(1)}%`;
    el.resConfidenceBar.style.width = `${Math.min(100, Math.max(2, confidencePercent))}%`;
    const timeSuffix = state.lastInferenceMs !== null ? ` · ${state.lastInferenceMs} ms` : "";
    el.resModelMeta.textContent = `${state.currentModelUsed} · Browser WASM${timeSuffix}`;
  } else {
    el.resConfidence.textContent = "Katalog";
    el.resConfidenceBar.style.width = "100%";
    el.resModelMeta.textContent = `Kelas #${recipe.index} (${recipe.class_id})`;
  }

  el.resPrep.textContent = recipe.prep_time || "-";
  el.resCook.textContent = recipe.cook_time || "-";
  el.resServings.textContent = recipe.servings || "-";
  el.resDifficulty.textContent = recipe.difficulty || "-";

  el.resIngredients.innerHTML = "";
  (recipe.ingredients || []).forEach((item) => {
    const li = document.createElement("li");
    li.className = "ingredient-item";

    const label = document.createElement("label");
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";

    const span = document.createElement("span");
    span.textContent = item;

    label.appendChild(checkbox);
    label.appendChild(span);
    li.appendChild(label);
    el.resIngredients.appendChild(li);
  });

  el.resSteps.innerHTML = "";
  (recipe.steps || []).forEach((step) => {
    const li = document.createElement("li");
    li.textContent = step;
    el.resSteps.appendChild(li);
  });

  if (recipe.tips) {
    el.resTip.textContent = recipe.tips;
    el.resTipBox.classList.remove("hidden");
  } else {
    el.resTipBox.classList.add("hidden");
  }

  el.alternativesList.innerHTML = "";
  if (state.activeAlternatives.length > 0) {
    state.activeAlternatives.forEach((alt) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `alt-pill ${alt.class_id === (activeClassId || recipe.class_id) ? "active" : ""}`;
      btn.textContent = `${alt.name} (${alt.confidence_percent.toFixed(1)}%)`;
      btn.addEventListener("click", () => {
        const recipeObj = state.recipesMap[alt.class_id];
        if (recipeObj) {
          renderRecipeDetails(
            { class_id: alt.class_id, ...recipeObj },
            alt.confidence_percent,
            alt.class_id
          );
        }
      });
      el.alternativesList.appendChild(btn);
    });
  }

  setResultView("recipe");
}

async function runPrediction() {
  if (!state.selectedFile) return;

  showError("");
  setResultView("loading");
  el.predictBtn.disabled = true;

  const modelName = el.modelSelect.value;

  try {
    const t0 = performance.now();
    const [session, inputTensor] = await Promise.all([
      getOrLoadSession(modelName),
      preprocessImageToTensor(state.selectedFile),
    ]);

    const inputName = session.inputNames[0] || "input";
    const outputName = session.outputNames[0] || "logits";
    const outputs = await session.run({ [inputName]: inputTensor });
    const logits = outputs[outputName].data;

    const probs = softmax(logits);
    const ranked = probs
      .map((prob, idx) => ({
        class_id: state.classes[idx],
        class_index: idx,
        confidence: prob,
        confidence_percent: Math.round(prob * 10000) / 100,
      }))
      .sort((a, b) => b.confidence - a.confidence)
      .slice(0, 3)
      .map((item) => {
        const meta = state.recipesMap[item.class_id] || {};
        return {
          ...item,
          name: meta.name || item.class_id,
          region: meta.region || "Nusantara",
          category: meta.category || "Kuliner",
        };
      });

    state.lastInferenceMs = Math.round(performance.now() - t0);
    state.currentModelUsed = modelName;
    state.activeAlternatives = ranked;

    const top = ranked[0];
    const recipe = state.recipesMap[top.class_id];
    if (!recipe) {
      throw new Error(`Resep untuk kelas '${top.class_id}' tidak ditemukan.`);
    }

    renderRecipeDetails(
      { class_id: top.class_id, ...recipe },
      top.confidence_percent,
      top.class_id
    );
  } catch (err) {
    setResultView("empty");
    showError(err.message || "Terjadi kesalahan saat menganalisis gambar.");
  } finally {
    el.predictBtn.disabled = !state.selectedFile;
  }
}

function renderCatalog() {
  const query = el.catalogSearch.value.trim().toLowerCase();
  const category = el.categoryFilter.value;

  const filtered = state.recipesList.filter((item) => {
    const matchCategory = category === "ALL" || item.category === category;
    const matchQuery =
      !query ||
      item.name.toLowerCase().includes(query) ||
      item.region.toLowerCase().includes(query) ||
      item.class_id.toLowerCase().includes(query);
    return matchCategory && matchQuery;
  });

  el.catalogGrid.innerHTML = "";
  if (filtered.length === 0) {
    const empty = document.createElement("p");
    empty.textContent = "Tidak ada resep yang cocok dengan pencarianmu.";
    el.catalogGrid.appendChild(empty);
    return;
  }

  filtered.forEach((item) => {
    const card = document.createElement("article");
    card.className = "catalog-card";

    const top = document.createElement("div");

    const region = document.createElement("span");
    region.className = "badge-region";
    region.textContent = item.region;

    const cat = document.createElement("span");
    cat.className = "badge-category";
    cat.textContent = item.category;

    const title = document.createElement("h3");
    title.textContent = item.name;

    const desc = document.createElement("p");
    desc.textContent = item.description;

    top.appendChild(region);
    top.appendChild(cat);
    top.appendChild(title);
    top.appendChild(desc);

    const footer = document.createElement("div");
    footer.className = "catalog-card-footer";
    footer.innerHTML = `<span>⏱️ ${item.cook_time}</span><span>Lihat Resep →</span>`;

    card.appendChild(top);
    card.appendChild(footer);

    card.addEventListener("click", () => {
      state.activeAlternatives = [];
      state.lastInferenceMs = null;
      renderRecipeDetails(item, null, item.class_id);
      switchTab("detect");
      document.getElementById("resultCard").scrollIntoView({ behavior: "smooth" });
    });

    el.catalogGrid.appendChild(card);
  });
}

async function initApp() {
  el.navTabs.forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  el.dropZone.addEventListener("click", () => el.fileInput.click());
  el.dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      el.fileInput.click();
    }
  });

  el.fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      setSelectedFile(e.target.files[0]);
    }
  });

  el.dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    el.dropZone.classList.add("drag-over");
  });

  el.dropZone.addEventListener("dragleave", () => {
    el.dropZone.classList.remove("drag-over");
  });

  el.dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    el.dropZone.classList.remove("drag-over");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setSelectedFile(e.dataTransfer.files[0]);
    }
  });

  document.addEventListener("paste", (e) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) setSelectedFile(file);
        break;
      }
    }
  });

  el.clearBtn.addEventListener("click", clearSelectedFile);
  el.predictBtn.addEventListener("click", runPrediction);
  el.catalogSearch.addEventListener("input", renderCatalog);
  el.categoryFilter.addEventListener("change", renderCatalog);

  try {
    const [metaRes, recipesRes] = await Promise.all([
      fetch("./models/classes.json"),
      fetch("./data/recipes.json"),
    ]);

    if (!metaRes.ok || !recipesRes.ok) {
      throw new Error("Gagal memuat metadata kelas atau database resep.");
    }

    const meta = await metaRes.json();
    const recipes = await recipesRes.json();

    state.classes = meta.classes || [];
    state.recipesMap = recipes;
    state.recipesList = Object.entries(recipes)
      .map(([class_id, data]) => ({ class_id, ...data }))
      .sort((a, b) => (a.index ?? 999) - (b.index ?? 999));

    if (Array.isArray(meta.available_models) && meta.available_models.length > 0) {
      el.modelSelect.innerHTML = "";
      meta.available_models.forEach((name) => {
        const opt = document.createElement("option");
        opt.value = name;
        opt.textContent = name;
        if (name === meta.default_model) opt.selected = true;
        el.modelSelect.appendChild(opt);
      });
    }

    renderCatalog();

    // Preload model ONNX default agar prediksi pertama langsung cepat
    await getOrLoadSession(el.modelSelect.value);
    el.modelStatus.classList.add("ready");
    el.statusText.textContent = `Siap · ONNX Web · ${state.classes.length} Kelas`;
  } catch (err) {
    el.modelStatus.classList.add("error");
    el.statusText.textContent = "Gagal memuat model ONNX";
    showError(err.message || "Gagal menginisialisasi model ONNX di browser.");
  }
}

initApp();
