import { type Point, autoCutoffByRegion, buildMask, guidedFilter, selectRegion } from "./matte";

interface RunMeta {
  id: string;
  width: number;
  height: number;
  depthMin: number;
  depthMax: number;
  groundPlane: boolean;
  groundInliers: number;
  ms: number;
}

type View = "cutout" | "mask" | "original";
type Background = "checker" | "white" | "black";

const GUIDED_EPS = 1e-3;
const CHECKER_SIZE = 12;

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const els = {
  status: $<HTMLParagraphElement>("model-status"),
  dropzone: $<HTMLLabelElement>("dropzone"),
  fileInput: $<HTMLInputElement>("file-input"),
  viewer: $<HTMLDivElement>("viewer"),
  canvas: $<HTMLCanvasElement>("canvas"),
  busy: $<HTMLParagraphElement>("busy"),
  newPhoto: $<HTMLButtonElement>("new-photo"),
  background: $<HTMLSelectElement>("background"),
  controls: $<HTMLDivElement>("controls"),
  cutoff: $<HTMLInputElement>("cutoff"),
  cutoffValue: $<HTMLOutputElement>("cutoff-value"),
  cutoffAuto: $<HTMLButtonElement>("cutoff-auto"),
  maxStep: $<HTMLInputElement>("max-step"),
  maxStepValue: $<HTMLOutputElement>("max-step-value"),
  removeGround: $<HTMLInputElement>("remove-ground"),
  groundNote: $<HTMLParagraphElement>("ground-note"),
  groundSlider: $<HTMLDivElement>("ground-slider"),
  groundTolerance: $<HTMLInputElement>("ground-tolerance"),
  groundToleranceValue: $<HTMLOutputElement>("ground-tolerance-value"),
  softness: $<HTMLInputElement>("softness"),
  softnessValue: $<HTMLOutputElement>("softness-value"),
  selection: $<HTMLDivElement>("selection"),
  selectionText: $<HTMLParagraphElement>("selection-text"),
  selectionReset: $<HTMLButtonElement>("selection-reset"),
  export: $<HTMLDivElement>("export"),
  download: $<HTMLButtonElement>("download"),
  info: $<HTMLDivElement>("info"),
  announcer: $<HTMLParagraphElement>("announcer"),
};
const ctx = els.canvas.getContext("2d")!;

const state = {
  run: null as RunMeta | null,
  fileName: "product",
  photo: null as HTMLCanvasElement | null,
  rgba: null as Uint8ClampedArray | null,
  gray: null as Float32Array | null,
  depth: null as Float32Array | null,
  ground: null as Float32Array | null,
  seed: null as Point | null,
  alpha: null as Float32Array | null,
  cutout: null as HTMLCanvasElement | null,
  mask: null as HTMLCanvasElement | null,
  view: "cutout" as View,
};

const announce = (message: string) => {
  els.announcer.textContent = message;
};

// ---------- model status ----------

async function pollStatus() {
  try {
    const { state: modelState, error } = await (await fetch("/api/status")).json();
    els.status.dataset.state = modelState;
    els.status.textContent =
      modelState === "ready" ? "Model ready" : modelState === "failed" ? `Model failed: ${error}` : "Loading model…";
    if (modelState === "loading") setTimeout(pollStatus, 2000);
  } catch {
    els.status.dataset.state = "failed";
    els.status.textContent = "Server unreachable";
  }
}

// ---------- upload ----------

async function handleFile(file: File) {
  els.busy.textContent = "Estimating depth… this takes a few seconds.";
  els.dropzone.hidden = true;
  try {
    const body = new FormData();
    body.append("photo", file);
    const response = await fetch("/api/depth", { method: "POST", body });
    const meta = (await response.json()) as RunMeta & { error?: string };
    if (!response.ok) throw new Error(meta.error ?? response.statusText);

    const base = `/api/runs/${meta.id}`;
    const [photo, depth, ground] = await Promise.all([
      loadImage(`${base}/image.jpg`),
      fetchFloats(`${base}/depth.f32`),
      meta.groundPlane ? fetchFloats(`${base}/plane.f32`) : Promise.resolve(null),
    ]);
    state.fileName = file.name.replace(/\.[^.]+$/, "") || "product";
    loadRun(meta, photo, depth!, ground);
    els.busy.textContent = "";
  } catch (error) {
    els.dropzone.hidden = state.run === null;
    els.busy.textContent = `Could not process the photo: ${(error as Error).message}`;
  }
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("image failed to load"));
    img.src = src;
  });
}

async function fetchFloats(url: string): Promise<Float32Array | null> {
  const response = await fetch(url);
  return response.ok ? new Float32Array(await response.arrayBuffer()) : null;
}

function loadRun(run: RunMeta, image: HTMLImageElement, depth: Float32Array, ground: Float32Array | null) {
  const photo = makeCanvas(run.width, run.height);
  const photoCtx = photo.getContext("2d", { willReadFrequently: true })!;
  photoCtx.drawImage(image, 0, 0, run.width, run.height);
  const rgba = photoCtx.getImageData(0, 0, run.width, run.height).data;
  const gray = new Float32Array(run.width * run.height);
  for (let i = 0; i < gray.length; i++) {
    gray[i] = (0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2]) / 255;
  }

  Object.assign(state, {
    run,
    photo,
    rgba,
    gray,
    depth,
    ground,
    seed: null,
    cutout: makeCanvas(run.width, run.height),
    mask: makeCanvas(run.width, run.height),
  });

  els.cutoff.min = run.depthMin.toFixed(2);
  els.cutoff.max = Math.min(run.depthMax, run.depthMin + 30).toFixed(2);
  els.removeGround.checked = ground !== null;
  els.removeGround.disabled = ground === null;
  els.groundNote.textContent = ground
    ? ""
    : "No floor or table was found in the lower part of this photo, so only the cut-off distance is used.";
  runAutoCutoff();

  els.viewer.hidden = false;
  els.newPhoto.hidden = false;
  els.controls.hidden = false;
  els.selection.hidden = false;
  els.export.hidden = false;
  els.info.innerHTML = `
    <p>${run.width} × ${run.height} px · inference ${(run.ms / 1000).toFixed(1)} s</p>
    <p>${run.groundPlane ? `Floor or table found (${Math.round(run.groundInliers * 100)}% of the lower image)` : "No floor or table found"}</p>
    <p>The PNG is ${run.width} × ${run.height} px, the size the model works at.</p>`;
  resizeCanvas();
  recompute();
  announce("Depth ready. Cutout preview shown.");
}

function makeCanvas(width: number, height: number): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

// ---------- matte ----------

const groundToleranceMetres = () => Number(els.groundTolerance.value) / 100;
const activeGround = () => (els.removeGround.checked ? state.ground : null);
const maxStep = () => Number(els.maxStep.value) / 100;

function runAutoCutoff() {
  const run = state.run!;
  const cutoffMetres = autoCutoffByRegion({
    width: run.width,
    height: run.height,
    depth: state.depth!,
    ground: activeGround(),
    groundToleranceMetres: groundToleranceMetres(),
  }, maxStep());
  els.cutoff.value = String(Number.isFinite(cutoffMetres) ? cutoffMetres : els.cutoff.max);
}

let frame = 0;
function scheduleRecompute() {
  cancelAnimationFrame(frame);
  frame = requestAnimationFrame(recompute);
}

function recompute() {
  const run = state.run;
  if (!run || !state.depth || !state.gray || !state.rgba) return;
  updateLabels();

  const raw = buildMask({
    width: run.width,
    height: run.height,
    depth: state.depth,
    ground: activeGround(),
    cutoffMetres: Number(els.cutoff.value),
    groundToleranceMetres: groundToleranceMetres(),
  });
  const edges = { depth: state.depth, maxStep: maxStep() };
  const mask = selectRegion(raw, run.width, run.height, state.seed, edges);
  const hard = Float32Array.from(mask);
  state.alpha = guidedFilter(state.gray, hard, run.width, run.height, Number(els.softness.value), GUIDED_EPS);

  paintLayers();
  updateSelectionText(mask);
  draw();
}

function paintLayers() {
  const { run, rgba, alpha, cutout, mask } = state;
  if (!run || !rgba || !alpha || !cutout || !mask) return;
  const cutoutImage = new ImageData(run.width, run.height);
  const maskImage = new ImageData(run.width, run.height);
  for (let i = 0; i < alpha.length; i++) {
    const a = Math.round(alpha[i] * 255);
    const o = i * 4;
    cutoutImage.data[o] = rgba[o];
    cutoutImage.data[o + 1] = rgba[o + 1];
    cutoutImage.data[o + 2] = rgba[o + 2];
    cutoutImage.data[o + 3] = a;
    maskImage.data[o] = maskImage.data[o + 1] = maskImage.data[o + 2] = a;
    maskImage.data[o + 3] = 255;
  }
  cutout.getContext("2d")!.putImageData(cutoutImage, 0, 0);
  mask.getContext("2d")!.putImageData(maskImage, 0, 0);
}

function updateLabels() {
  els.cutoffValue.textContent = `${Number(els.cutoff.value).toFixed(2)} m`;
  els.groundToleranceValue.textContent = `${els.groundTolerance.value} cm`;
  els.maxStepValue.textContent = `${els.maxStep.value}%`;
  const softness = Number(els.softness.value);
  els.softnessValue.textContent = softness === 0 ? "Off (hard edge)" : `${softness} px`;
  els.groundSlider.hidden = !els.removeGround.checked;
}

function updateSelectionText(mask: Uint8Array) {
  let selected = 0;
  for (let i = 0; i < mask.length; i++) selected += mask[i];
  const percent = (selected / mask.length) * 100;
  const share = percent < 1 ? "less than 1" : String(Math.round(percent));
  const how = state.seed
    ? "Region picked by your click."
    : "Automatic: the most product-like region (large, centred, clear of the photo's edges). Click the product in the photo to pick another region.";
  els.selectionText.textContent =
    selected === 0
      ? "Nothing selected. Raise the cut-off distance or click the product."
      : `${how} It covers ${share}% of the photo.`;
  els.selectionReset.hidden = state.seed === null;
  els.download.disabled = selected === 0;
}

// ---------- drawing ----------

function view() {
  const { width: cw, height: ch } = els.canvas.getBoundingClientRect();
  const run = state.run!;
  const s = Math.min(cw / run.width, ch / run.height);
  return { s, ox: (cw - run.width * s) / 2, oy: (ch - run.height * s) / 2, w: run.width * s, h: run.height * s };
}

function resizeCanvas() {
  const rect = els.canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  els.canvas.width = Math.round(rect.width * dpr);
  els.canvas.height = Math.round(rect.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}

function draw() {
  const { width, height } = els.canvas.getBoundingClientRect();
  ctx.clearRect(0, 0, width, height);
  if (!state.run || !state.photo) return;
  const { s, ox, oy, w, h } = view();

  if (state.view === "original") {
    ctx.drawImage(state.photo, ox, oy, w, h);
  } else if (state.view === "mask") {
    ctx.drawImage(state.mask!, ox, oy, w, h);
  } else {
    paintBackground(ox, oy, w, h);
    ctx.drawImage(state.cutout!, ox, oy, w, h);
  }

  if (state.seed) {
    const x = ox + state.seed.x * s;
    const y = oy + state.seed.y * s;
    ctx.beginPath();
    ctx.arc(x, y, 7, 0, Math.PI * 2);
    ctx.fillStyle = "#0f766e";
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#fff";
    ctx.stroke();
  }
}

function paintBackground(x: number, y: number, w: number, h: number) {
  const background = els.background.value as Background;
  if (background !== "checker") {
    ctx.fillStyle = background === "white" ? "#ffffff" : "#000000";
    ctx.fillRect(x, y, w, h);
    return;
  }
  ctx.save();
  ctx.beginPath();
  ctx.rect(x, y, w, h);
  ctx.clip();
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(x, y, w, h);
  ctx.fillStyle = "#d6d3d1";
  for (let row = 0; row * CHECKER_SIZE < h; row++) {
    for (let col = row % 2; col * CHECKER_SIZE < w; col += 2) {
      ctx.fillRect(x + col * CHECKER_SIZE, y + row * CHECKER_SIZE, CHECKER_SIZE, CHECKER_SIZE);
    }
  }
  ctx.restore();
}

// ---------- events ----------

els.fileInput.addEventListener("change", () => {
  const file = els.fileInput.files?.[0];
  if (file) handleFile(file);
  els.fileInput.value = "";
});

for (const type of ["dragenter", "dragover"] as const) {
  els.dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    els.dropzone.dataset.dragging = "";
  });
}
els.dropzone.addEventListener("dragleave", () => delete els.dropzone.dataset.dragging);
els.dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  delete els.dropzone.dataset.dragging;
  const file = event.dataTransfer?.files[0];
  if (file) handleFile(file);
});

els.newPhoto.addEventListener("click", () => els.fileInput.click());

for (const radio of document.querySelectorAll<HTMLInputElement>('input[name="view"]')) {
  radio.addEventListener("change", () => {
    state.view = radio.value as View;
    draw();
  });
}
els.background.addEventListener("change", draw);
els.cutoff.addEventListener("input", scheduleRecompute);
els.maxStep.addEventListener("input", scheduleRecompute);
els.softness.addEventListener("input", scheduleRecompute);
els.groundTolerance.addEventListener("input", scheduleRecompute);
els.removeGround.addEventListener("change", () => {
  runAutoCutoff();
  scheduleRecompute();
});
els.cutoffAuto.addEventListener("click", () => {
  runAutoCutoff();
  scheduleRecompute();
  announce(`Cut-off reset to ${Number(els.cutoff.value).toFixed(2)} metres.`);
});
els.selectionReset.addEventListener("click", () => {
  state.seed = null;
  scheduleRecompute();
  announce("Using automatic selection.");
});

els.canvas.addEventListener("click", (event) => {
  if (!state.run) return;
  const rect = els.canvas.getBoundingClientRect();
  const { s, ox, oy } = view();
  const x = (event.clientX - rect.left - ox) / s;
  const y = (event.clientY - rect.top - oy) / s;
  if (x < 0 || y < 0 || x >= state.run.width || y >= state.run.height) return;
  state.seed = { x, y };
  recompute();
  announce(els.download.disabled ? "Nothing at that spot within the cut-off distance." : "Selected the region you clicked.");
});

els.download.addEventListener("click", () => {
  state.cutout?.toBlob((blob) => {
    if (!blob) return;
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `${state.fileName}-cutout.png`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }, "image/png");
});

new ResizeObserver(() => state.run && resizeCanvas()).observe(els.viewer);

pollStatus();
