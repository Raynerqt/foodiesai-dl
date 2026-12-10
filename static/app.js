const state = {
  selectedFile: null,
  previewUrl: null,
  recipes: [],
  activeAlternatives: [],
  currentModelUsed: "",
  currentDevice: "",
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

function renderRecipeDetails(recipe, confidencePercent = null, activeClassId = null) {
  el.resRegion.textContent = recipe.region || "Nusantara";
  el.resCategory.textContent = recipe.category || "Kuliner";
  el.resName.textContent = recipe.name;
  el.resDesc.textContent = recipe.description || "";

  if (confidencePercent !== null) {
    el.resConfidence.textContent = `${confidencePercent.toFixed(1)}%`;
    el.resConfidenceBar.style.width = `${Math.min(100, Math.max(2, confidencePercent))}%`;
    el.resModelMeta.textContent = `${state.currentModelUsed} · ${state.currentDevice.toUpperCase()}`;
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
      btn.addEventListener("click", () => selectAlternative(alt));
      el.alternativesList.appendChild(btn);
    });
  }

  setResultView("recipe");
}

async function selectAlternative(alt) {
  try {
    const res = await fetch(`/api/recipes/${encodeURIComponent(alt.class_id)}`);
    if (!res.ok) throw new Error("Gagal memuat resep alternatif.");
    const recipe = await res.json();
    renderRecipeDetails(recipe, alt.confidence_percent, alt.class_id);
  } catch (err) {
    showError(err.message || "Terjadi kesalahan saat memuat resep.");
  }
}

async function runPrediction() {
  if (!state.selectedFile) return;

  showError("");
  setResultView("loading");
  el.predictBtn.disabled = true;

  const formData = new FormData();
  formData.append("file", state.selectedFile);
  formData.append("model_name", el.modelSelect.value);
  formData.append("top_k", "3");

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Gagal memproses gambar.");
    }

    state.currentModelUsed = data.model_used;
    state.currentDevice = data.device;
    state.activeAlternatives = data.alternatives || [];

    renderRecipeDetails(
      data.recipe,
      data.prediction.confidence_percent,
      data.prediction.class_id
    );
  } catch (err) {
    setResultView("empty");
    showError(err.message || "Terjadi kesalahan saat menghubungi server.");
  } finally {
    el.predictBtn.disabled = !state.selectedFile;
  }
}

function renderCatalog() {
  const query = el.catalogSearch.value.trim().toLowerCase();
  const category = el.categoryFilter.value;

  const filtered = state.recipes.filter((item) => {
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
    const [healthRes, recipesRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/recipes"),
    ]);

    if (!healthRes.ok) throw new Error("Server health check gagal.");
    const health = await healthRes.json();

    el.modelStatus.classList.add("ready");
    el.statusText.textContent = `Siap · ${health.device.toUpperCase()} · ${health.num_classes} Kelas`;

    if (Array.isArray(health.available_models) && health.available_models.length > 0) {
      el.modelSelect.innerHTML = "";
      health.available_models.forEach((name) => {
        const opt = document.createElement("option");
        opt.value = name;
        opt.textContent = name;
        if (name === health.default_model) opt.selected = true;
        el.modelSelect.appendChild(opt);
      });
    }

    if (recipesRes.ok) {
      const recipesPayload = await recipesRes.json();
      state.recipes = recipesPayload.recipes || [];
      renderCatalog();
    }
  } catch (err) {
    el.modelStatus.classList.add("error");
    el.statusText.textContent = "Server tidak terhubung";
    showError("Gagal memuat status model dari backend FastAPI.");
  }
}

initApp();
