"use strict";

const { invoke } = window.__TAURI__.core;

const SETTINGS_KEY = "cutopt.settings";
const MASTER_KEY = "cutopt.masterFolder";
const DEFAULT_SETTINGS = { kerf: 3, edge_margin: 0, allow_rotation: true, default_sheet: [1500, 3100] };

const $ = (id) => document.getElementById(id);

const state = {
  input: null, // { name, text }
  settings: loadSettings(),
  // Remembered so the size fields keep their value while the switch is off.
  defaultSize: [1500, 3100],
  masterFolder: localStorage.getItem(MASTER_KEY) || null,
  hasResult: false,
  runSeq: 0,
};

function loadSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "null");
    return { ...DEFAULT_SETTINGS, ...(saved || {}) };
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

// ---------- small helpers ----------

let toastTimer = null;
function toast(message, isError = false) {
  const el = $("toast");
  el.textContent = message;
  el.classList.toggle("app-error", isError);
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, isError ? 9000 : 4000);
}

function hideToast() {
  clearTimeout(toastTimer);
  $("toast").hidden = true;
}

/** Call a Rust command; show the error and return undefined when it fails. */
async function call(command, args) {
  try {
    return await invoke(command, args);
  } catch (error) {
    toast(String(error), true);
    return undefined;
  }
}

function cell(text, className) {
  const td = document.createElement("td");
  td.textContent = text;
  if (className) td.className = className;
  return td;
}

function listInto(container, title, items) {
  container.replaceChildren();
  container.hidden = items.length === 0;
  if (items.length === 0) return;
  const strong = document.createElement("strong");
  strong.textContent = title;
  const ul = document.createElement("ul");
  for (const item of items) {
    const li = document.createElement("li");
    li.textContent = item;
    ul.append(li);
  }
  container.append(strong, ul);
}

// ---------- settings ----------

function showSettings() {
  const s = state.settings;
  if (s.default_sheet) state.defaultSize = s.default_sheet;
  $("set-kerf").value = s.kerf;
  $("set-margin").value = s.edge_margin;
  $("set-rotation").checked = s.allow_rotation;
  $("set-default-on").checked = Boolean(s.default_sheet);
  $("set-default-w").value = state.defaultSize[0];
  $("set-default-h").value = state.defaultSize[1];
  $("set-default-w").disabled = $("set-default-h").disabled = !s.default_sheet;
}

/** Read the form. Returns false and marks the field when a number is not usable. */
function readSettings() {
  let valid = true;
  const number = (id, min, exclusive) => {
    const input = $(id);
    const value = input.value.trim() === "" ? NaN : Number(input.value);
    const ok = Number.isFinite(value) && (exclusive ? value > min : value >= min);
    input.classList.toggle("app-invalid", !ok && !input.disabled);
    if (!ok && !input.disabled) valid = false;
    return value;
  };
  const useDefault = $("set-default-on").checked;
  $("set-default-w").disabled = $("set-default-h").disabled = !useDefault;
  const kerf = number("set-kerf", 0, false);
  const margin = number("set-margin", 0, false);
  const width = number("set-default-w", 0, true);
  const height = number("set-default-h", 0, true);
  if (!valid) return false;
  if (useDefault) state.defaultSize = [width, height];
  state.settings = {
    kerf,
    edge_margin: margin,
    allow_rotation: $("set-rotation").checked,
    default_sheet: useDefault ? [width, height] : null,
  };
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(state.settings));
  return true;
}

let settingsTimer = null;
function onSettingsChanged() {
  const valid = readSettings();
  updateRunButton(valid);
  clearTimeout(settingsTimer);
  // The run takes a fraction of a second, so a shown result follows the settings.
  if (valid && state.hasResult) settingsTimer = setTimeout(run, 350);
}

// ---------- master ----------

async function refreshMaster() {
  const info = await call("master_info", { folder: state.masterFolder });
  if (!info) return;
  $("master-pi").textContent = `${info.pi_codes}件`;
  $("master-stock").textContent = `${info.stock_sizes}件`;
  const source = $("master-source");
  if (!info.folder) {
    source.textContent = "内蔵データ";
  } else if (info.from_folder.length === 0) {
    source.textContent = `内蔵データ (${info.folder} に該当ファイルなし)`;
  } else {
    source.textContent = `${info.folder} (${info.from_folder.join(", ")})`;
  }
  const problems = $("master-problems");
  problems.replaceChildren(...info.problems.map((p) => {
    const li = document.createElement("li");
    li.textContent = p;
    return li;
  }));
  problems.hidden = info.problems.length === 0;
  $("btn-master-reset").hidden = !state.masterFolder;
}

async function setMasterFolder(folder) {
  state.masterFolder = folder;
  if (folder) localStorage.setItem(MASTER_KEY, folder);
  else localStorage.removeItem(MASTER_KEY);
  await refreshMaster();
  if (state.hasResult) run();
}

// ---------- input ----------

function updateRunButton(settingsValid = true) {
  $("btn-run").disabled = !state.input || !settingsValid;
}

function selectTab(name) {
  for (const tab of document.querySelectorAll(".app-tab")) {
    tab.setAttribute("aria-selected", String(tab.dataset.tab === name));
  }
  $("pane-input").hidden = name !== "input";
  $("pane-result").hidden = name !== "result";
  $("result-actions").hidden = name !== "result";
}

function clearResult() {
  state.hasResult = false;
  state.runSeq += 1;
  $("result").replaceChildren();
  $("tab-result-count").textContent = "";
  document.querySelector('.app-tab[data-tab="result"]').disabled = true;
}

/** Take a new panel list, show it on the input tab. Returns true when it parsed. */
async function setInput(input) {
  const preview = await call("preview_input", { text: input.text });
  if (!preview) return false;
  state.input = input;
  clearResult();
  selectTab("input");

  $("input-loaded").hidden = false;
  $("drop").classList.add("app-compact");
  $("input-name").textContent = input.name;
  $("input-summary").textContent = `${preview.panels.length}行 ・ 合計 ${preview.pieces}個`;
  $("tab-input-count").textContent = `${preview.panels.length}行`;
  listInto($("input-warnings"), "読み込めなかった行", preview.warnings);

  const rows = preview.panels.map((p) => {
    const tr = document.createElement("tr");
    tr.append(
      cell(p.id),
      cell(p.name),
      cell(p.pi_code),
      cell(String(p.width), "n"),
      cell(String(p.height), "n"),
      cell(String(p.quantity), "n"),
      cell(p.material || "(未指定)"),
      cell(p.thickness ? String(p.thickness) : "", "n"),
      cell(p.allow_rotation ? "可" : "不可"),
    );
    return tr;
  });
  $("panel-rows").replaceChildren(...rows);
  updateRunButton(readSettings());
  if (preview.panels.length === 0) {
    toast("読み込めるパネルがありませんでした。注意の内容を確認してください。", true);
  }
  return preview.panels.length > 0;
}

async function openFile() {
  const input = await call("pick_input");
  if (input) await setInput(input);
}

async function dropFile(file) {
  const bytes = Array.from(new Uint8Array(await file.arrayBuffer()));
  const text = await call("decode_file", { bytes });
  if (text !== undefined) await setInput({ name: file.name, text });
}

// ---------- run and result ----------

async function run() {
  if (!state.input || !readSettings()) return;
  const seq = ++state.runSeq;
  $("btn-run").disabled = true;
  $("result-stale").hidden = false;
  const output = await call("run_optimize", {
    text: state.input.text,
    name: state.input.name,
    settings: state.settings,
    masterFolder: state.masterFolder,
  });
  // A newer run or a new input has taken over.
  if (seq !== state.runSeq) return;
  $("result-stale").hidden = true;
  updateRunButton(true);
  if (!output) return;

  // The markup is built and escaped by the Rust report module.
  $("result").innerHTML = output.body;
  state.hasResult = true;
  document.querySelector('.app-tab[data-tab="result"]').disabled = false;
  $("tab-result-count").textContent =
    `${output.sheets}枚 ・ ${(output.efficiency * 100).toFixed(1)}%`;
  selectTab("result");
  // A message about an earlier run no longer applies.
  hideToast();
  const unplaced = output.requested - output.placed;
  if (unplaced > 0) toast(`${unplaced}個が未配置です。結果の「未配置」を確認してください。`, true);
}

async function exportResult(kind) {
  const path = await call("export_result", { kind });
  if (path) toast(`保存しました: ${path}`);
}

function zoomSheet(card) {
  const copy = card.cloneNode(true);
  const details = copy.querySelector("details");
  if (details) details.open = true;
  const svg = copy.querySelector("svg");
  if (svg) {
    // Fit the drawing to the window, keeping the sheet's proportions.
    const box = svg.viewBox.baseVal;
    const scale = Math.min(
      (Math.min(window.innerHeight * 0.72, 760)) / box.height,
      (window.innerWidth * 0.5) / box.width,
    );
    svg.setAttribute("width", Math.round(box.width * scale));
    svg.setAttribute("height", Math.round(box.height * scale));
  }
  $("zoom-body").replaceChildren(copy);
  $("zoom").showModal();
}

// ---------- wiring ----------

function wire() {
  $("btn-open").addEventListener("click", openFile);
  $("btn-run").addEventListener("click", run);
  $("btn-sample").addEventListener("click", async () => {
    const sample = await call("sample_input");
    if (sample && await setInput(sample)) run();
  });
  $("btn-paste").addEventListener("click", async () => {
    const text = $("paste").value;
    if (text.trim() === "") {
      toast("貼り付け欄が空です。", true);
      return;
    }
    if (await setInput({ name: "貼り付け入力", text })) $("paste-box").open = false;
  });

  for (const id of ["set-kerf", "set-margin", "set-rotation", "set-default-on", "set-default-w", "set-default-h"]) {
    $(id).addEventListener("input", onSettingsChanged);
  }

  $("btn-master").addEventListener("click", async () => {
    const folder = await call("pick_master_folder");
    if (folder) await setMasterFolder(folder);
  });
  $("btn-master-reset").addEventListener("click", () => setMasterFolder(null));

  for (const tab of document.querySelectorAll(".app-tab")) {
    tab.addEventListener("click", () => selectTab(tab.dataset.tab));
  }
  for (const button of document.querySelectorAll("[data-export]")) {
    button.addEventListener("click", () => exportResult(button.dataset.export));
  }
  $("btn-print").addEventListener("click", () => window.print());

  $("result").addEventListener("click", (event) => {
    if (event.target.closest("details")) return;
    const card = event.target.closest(".sheetcard");
    if (card) zoomSheet(card);
  });
  $("zoom").addEventListener("click", (event) => {
    if (event.target === $("zoom")) $("zoom").close();
  });

  // Files can be dropped anywhere on the window.
  const drop = $("drop");
  window.addEventListener("dragover", (event) => {
    event.preventDefault();
    drop.classList.add("app-over");
  });
  window.addEventListener("dragleave", (event) => {
    if (!event.relatedTarget) drop.classList.remove("app-over");
  });
  window.addEventListener("drop", (event) => {
    event.preventDefault();
    drop.classList.remove("app-over");
    const file = event.dataTransfer && event.dataTransfer.files[0];
    if (file) dropFile(file);
  });

  window.addEventListener("keydown", (event) => {
    if (!(event.ctrlKey || event.metaKey)) return;
    if (event.key === "Enter" && !$("btn-run").disabled) {
      event.preventDefault();
      run();
    } else if (event.key.toLowerCase() === "o") {
      event.preventDefault();
      openFile();
    }
  });
}

async function start() {
  const style = document.createElement("style");
  style.textContent = (await call("report_style")) || "";
  document.head.append(style);
  showSettings();
  wire();
  await refreshMaster();
  document.body.classList.remove("app-loading");
}

start();
