"use strict";

const { invoke } = window.__TAURI__.core;

const SETTINGS_KEY = "cutopt.settings";
const MASTER_KEY = "cutopt.masterFolder";
const MIN_REMNANT_KEY = "cutopt.minRemnant";
const DEFAULT_SETTINGS = {
  kerf: 3,
  edge_margin: 0,
  allow_rotation: true,
  default_sheet: [1500, 3100],
  algorithm: "auto",
  stock_choice: "yield",
  remnants: "first",
};

const $ = (id) => document.getElementById(id);

const state = {
  input: null, // { name, text }
  panels: [],
  panelSort: null, // { key, dir }
  blocks: [], // material blocks of the input
  settings: loadSettings(),
  // Remembered so the size fields keep their value while the switch is off.
  defaultSize: [1500, 3100],
  masterFolder: localStorage.getItem(MASTER_KEY) || null,
  hasResult: false,
  runSeq: 0,
  materials: {
    rows: [], // { _id, enabled, code, material, thickness, width, height, cost, availability, block }
    nextId: 1,
    sort: null, // { key, dir }
    shown: 0, // rows passing the filters
    thickness: null, // set by a material chip, together with the material filter
    history: [],
    source: "builtin",
  },
  aliases: {
    rows: [], // { _id, alias, material }
    nextId: 1,
  },
  remnants: {
    rows: [], // { _id, enabled, id, material, thickness, width, height, quantity, registered_on, source, note }
    nextId: 1,
    sort: null, // { key, dir }
    history: [],
  },
  // Set while the shown result has been applied to the remnant stock:
  // { text, snapshot } where snapshot is the stock before, or null once it
  // has been edited since and the confirmation can no longer be taken back.
  confirmed: null,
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

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (key in node) node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children);
  return node;
}

function cell(text, className) {
  return el("td", className ? { class: className } : {}, text);
}

function listInto(container, title, items) {
  container.replaceChildren();
  container.hidden = items.length === 0;
  if (items.length === 0) return;
  container.append(el("strong", {}, title), el("ul", {}, ...items.map((item) => el("li", {}, item))));
}

const yen = (value) => `¥${Math.round(value).toLocaleString("ja-JP")}`;
const pct = (value) => `${(value * 100).toFixed(1)}%`;

/** Numbers as typed in Japan: full-width digits and thousands separators are fine. */
function parseNumber(text) {
  const half = String(text).trim()
    .replace(/[０-９．－]/g, (c) => String.fromCharCode(c.charCodeAt(0) - 0xfee0))
    .replace(/[,，]/g, "");
  if (half === "") return NaN;
  const value = Number(half);
  return Number.isFinite(value) ? value : NaN;
}

function compareValues(a, b) {
  if (typeof a === "number" && typeof b === "number") return a - b;
  return String(a ?? "").localeCompare(String(b ?? ""), "ja", { numeric: true });
}

/** Sorted copy; rows whose value is empty go last in either direction. */
function sortedBy(rows, sort, valueOf) {
  if (!sort) return rows.slice();
  const empty = (v) => v === null || v === undefined || v === "";
  return rows.slice().sort((x, y) => {
    const a = valueOf(x, sort.key);
    const b = valueOf(y, sort.key);
    if (empty(a) || empty(b)) return empty(a) - empty(b);
    return compareValues(a, b) * sort.dir;
  });
}

/** Header click: ascending, descending, then back to the original order. */
function nextSort(current, key) {
  if (!current || current.key !== key) return { key, dir: 1 };
  return current.dir === 1 ? { key, dir: -1 } : null;
}

function showSort(table, sort) {
  for (const th of table.querySelectorAll("th[data-sort]")) {
    if (sort && th.dataset.sort === sort.key) {
      th.setAttribute("aria-sort", sort.dir === 1 ? "ascending" : "descending");
    } else {
      th.removeAttribute("aria-sort");
    }
  }
}

// ---------- settings ----------

function showSettings() {
  const s = state.settings;
  if (s.default_sheet) state.defaultSize = s.default_sheet;
  $("set-algorithm").value = s.algorithm;
  $("set-stock-choice").value = s.stock_choice;
  $("set-remnants").value = s.remnants;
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
    algorithm: $("set-algorithm").value || "auto",
    stock_choice: $("set-stock-choice").value || "yield",
    remnants: $("set-remnants").value || "first",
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
  if (valid) settingsTimer = setTimeout(rerun, 350);
}

/** Recompute a shown result after something it depends on changed. A
 *  confirmed plan is a record of what was cut and stays as it is. */
function rerun() {
  if (state.hasResult && !state.confirmed) run();
}

// ---------- master ----------

function showMaster(info) {
  $("master-pi").textContent = `${info.pi_codes}件`;
  $("master-stock").textContent = info.stock_enabled === info.stock_sizes
    ? `${info.stock_sizes}件`
    : `${info.stock_sizes}件 (使用 ${info.stock_enabled}件)`;
  const source = $("master-source");
  if (!info.folder) {
    const edited = [
      info.inventory_source === "edited" && "材料表",
      info.mapping_source === "edited" && "色と材質の対応表",
    ].filter(Boolean);
    source.textContent = edited.length > 0
      ? `内蔵データ + このPCで編集した${edited.join("・")}`
      : "内蔵データ";
  } else if (info.from_folder.length === 0) {
    source.textContent = `内蔵データ (${info.folder} に該当ファイルなし)`;
  } else {
    source.textContent = `${info.folder} (${info.from_folder.join(", ")})`;
  }
  const problems = $("master-problems");
  problems.replaceChildren(...info.problems.map((p) => el("li", {}, p)));
  problems.hidden = info.problems.length === 0;
  $("btn-master-reset").hidden = !state.masterFolder;

  state.materials.source = info.inventory_source;
  $("mat-reset").disabled = info.inventory_source !== "edited";
  $("mat-status").textContent = {
    builtin: "内蔵の材料表を使用中",
    edited: "このPCに保存した材料表を使用中",
    folder: "フォルダの材料表を使用中",
  }[info.inventory_source];
  $("tab-materials-count").textContent = `${info.stock_enabled}/${info.stock_sizes}件`;

  $("alias-reset").disabled = info.mapping_source !== "edited";
  $("alias-status").textContent = {
    builtin: "内蔵の対応表を使用中",
    edited: "このPCに保存した対応表を使用中",
    folder: "フォルダの対応表を使用中",
  }[info.mapping_source];
  $("tab-aliases-count").textContent = `${info.aliases}件`;
  $("tab-remnants-count").textContent = `${info.remnant_pieces}枚`;
}

async function refreshMaster() {
  const info = await call("master_info", { folder: state.masterFolder });
  if (info) showMaster(info);
}

async function setMasterFolder(folder) {
  state.masterFolder = folder;
  if (folder) localStorage.setItem(MASTER_KEY, folder);
  else localStorage.removeItem(MASTER_KEY);
  await refreshMaster();
  await loadMaterials();
  await loadAliases();
  await loadRemnants();
  await refreshBlocks();
  rerun();
}

// ---------- materials table ----------

const MAT_COLUMNS = [
  { key: "enabled", type: "check" },
  { key: "code", type: "text" },
  { key: "material", type: "text", name: "材質" },
  { key: "thickness", type: "number", name: "板厚", positive: true },
  { key: "width", type: "number", name: "幅", positive: true },
  { key: "height", type: "number", name: "高さ", positive: true },
  { key: "area", type: "computed" },
  { key: "cost", type: "number", name: "単価" },
  { key: "availability", type: "int", name: "在庫数" },
];
const MAT_EDITABLE = MAT_COLUMNS.filter((c) => c.type !== "computed" && c.type !== "check").map((c) => c.key);

const areaOf = (row) => (row.width * row.height) / 1e6;

function matValue(row, key) {
  if (key === "area") return areaOf(row);
  if (key === "enabled") return row.enabled ? 0 : 1;
  return row[key];
}

function matText(row, key) {
  const value = row[key];
  if (key === "area") return areaOf(row).toFixed(3);
  return value === null || value === undefined ? "" : String(value);
}

function setMaterialRows(rows) {
  const m = state.materials;
  m.rows = rows.map((row) => ({ ...row, _id: m.nextId++ }));
}

async function loadMaterials() {
  const rows = await call("inventory_rows", { folder: state.masterFolder });
  if (!rows) return;
  setMaterialRows(rows);
  state.materials.history = [];
  renderMaterials();
}

function visibleMaterials() {
  const m = state.materials;
  const search = $("mat-search").value.trim().toLowerCase();
  const block = $("mat-filter").value;
  const neededOnly = $("mat-needed").checked && state.blocks.length > 0;
  const needed = new Set(state.blocks.map((b) => `${b.material.toUpperCase()}|${b.thickness}`));
  const rows = m.rows.filter((row) => {
    if (block && row.block !== block) return false;
    if (block && m.thickness !== null && row.thickness !== m.thickness) return false;
    if (neededOnly && !needed.has(`${row.block.toUpperCase()}|${row.thickness}`)) return false;
    if (search && !`${row.code} ${row.material} ${row.block}`.toLowerCase().includes(search)) return false;
    return true;
  });
  return sortedBy(rows, m.sort, matValue);
}

function materialRowElement(row) {
  const tr = el("tr", { dataset: { id: String(row._id) }, class: row.enabled ? "" : "app-off" });
  for (const column of MAT_COLUMNS) {
    if (column.type === "check") {
      tr.append(el("td", { class: "app-center" },
        el("input", { type: "checkbox", checked: row.enabled, dataset: { key: "enabled" }, ariaLabel: "使用する" })));
    } else if (column.type === "computed") {
      tr.append(el("td", { class: "n app-readonly", dataset: { key: column.key } }, matText(row, column.key)));
    } else {
      const numeric = column.type !== "text";
      tr.append(el("td", { class: numeric ? "n" : "" },
        el("input", {
          type: "text",
          value: matText(row, column.key),
          dataset: { key: column.key },
          inputMode: numeric ? "decimal" : "text",
          spellcheck: false,
          ariaLabel: column.name || "資材コード",
        })));
    }
  }
  tr.append(el("td", { class: "app-center" },
    el("button", { type: "button", class: "app-delete", title: "この行を削除", ariaLabel: "この行を削除" }, "×")));
  return tr;
}

function renderMaterials() {
  const m = state.materials;
  // Material choices follow the table.
  const filter = $("mat-filter");
  const chosen = filter.value;
  const blocks = [...new Set(m.rows.map((r) => r.block).filter(Boolean))].sort(compareValues);
  filter.replaceChildren(el("option", { value: "" }, "すべての材質"), ...blocks.map((b) => el("option", { value: b }, b)));
  filter.value = blocks.includes(chosen) ? chosen : "";
  if (!filter.value) m.thickness = null;

  const visible = visibleMaterials();
  const body = $("mat-rows");
  if (visible.length === 0) {
    body.replaceChildren(el("tr", {}, el("td", { colSpan: MAT_COLUMNS.length + 1, class: "app-empty" },
      m.rows.length === 0 ? "材料がありません。「行を追加」か「取り込む」で登録してください。" : "条件に合う材料がありません。")));
  } else {
    body.replaceChildren(...visible.map(materialRowElement));
  }
  showSort($("mat-table"), m.sort);
  m.shown = visible.length;
  showMaterialSummary();
  $("mat-undo").disabled = m.history.length === 0;
  renderNeeds();
  renderAliasChoices();
}

function showMaterialSummary() {
  const m = state.materials;
  const enabled = m.rows.filter((r) => r.enabled).length;
  $("mat-summary").textContent = `${m.rows.length}件中 ${m.shown}件を表示 ・ 使用 ${enabled}件`;
}

/** One chip per material block of the input, with the stock sizes serving it. */
function renderNeeds() {
  const box = $("mat-needs");
  $("mat-needed-wrap").hidden = state.blocks.length === 0;
  box.hidden = state.blocks.length === 0;
  const current = $("mat-filter").value;
  const m = state.materials;
  box.replaceChildren(...state.blocks.map((b) => {
    const active = current === b.material && m.thickness === b.thickness;
    const short = b.stock_sizes === 0;
    const chip = el("button", {
      type: "button",
      class: `app-need${short ? " app-short" : ""}`,
      title: short ? "使用できる鋼板が材料表にありません" : "この材質で絞り込む",
    }, `${b.material} t${b.thickness} ・ ${b.pieces}個 ・ ${short ? "鋼板なし" : `${b.stock_sizes}サイズ`}${b.remnant_pieces > 0 ? ` ・ 残材 ${b.remnant_pieces}枚` : ""}`);
    chip.setAttribute("aria-pressed", String(active));
    chip.addEventListener("click", () => {
      const options = [...$("mat-filter").options].map((o) => o.value);
      if (!options.includes(b.material)) {
        toast(`${b.material} t${b.thickness} に使える鋼板は材料表にありません。`, true);
        return;
      }
      $("mat-filter").value = active ? "" : b.material;
      m.thickness = active ? null : b.thickness;
      renderMaterials();
    });
    return chip;
  }));
  renderAliasNeeds();
}

function pushHistory() {
  const m = state.materials;
  m.history.push(JSON.stringify(m.rows));
  if (m.history.length > 30) m.history.shift();
  $("mat-undo").disabled = false;
}

let saveTimer = null;
let saveSeq = 0;
/** Store the table shortly after the last change, then refresh what depends on it. */
function saveMaterialsSoon() {
  clearTimeout(saveTimer);
  $("mat-status").textContent = "保存中…";
  saveTimer = setTimeout(saveMaterials, 300);
}

async function saveMaterials() {
  clearTimeout(saveTimer);
  const seq = ++saveSeq;
  const m = state.materials;
  const ids = m.rows.map((r) => r._id);
  const rows = m.rows.map(({ _id, ...row }) => row);
  const saved = await call("save_inventory", { folder: state.masterFolder, rows });
  if (seq !== saveSeq) return;
  if (!saved) {
    $("mat-status").textContent = "保存できませんでした";
    return;
  }
  // Rows keep their place; only the material block comes from the backend.
  const byId = new Map(m.rows.map((r) => [r._id, r]));
  let blocksChanged = false;
  saved.rows.forEach((row, i) => {
    const mine = byId.get(ids[i]);
    if (mine && mine.block !== row.block) {
      mine.block = row.block;
      blocksChanged = true;
    }
  });
  showMaster(saved.info);
  if (blocksChanged) renderMaterials();
  await refreshBlocks();
  rerun();
}

function findRow(id) {
  return state.materials.rows.find((r) => r._id === Number(id));
}

/** Check a typed value for a column. Returns { value } or { error }. */
function parseCell(column, text) {
  const trimmed = text.trim();
  if (column.type === "text") {
    if ((column.key === "material" || column.required) && trimmed === "") {
      return { error: `${column.name || "材質"}を入力してください` };
    }
    return { value: trimmed };
  }
  if (column.type === "count") {
    const value = parseNumber(trimmed);
    if (!Number.isInteger(value) || value < 0) return { error: `${column.name}は 0 以上の整数で入力してください` };
    return { value };
  }
  if (column.type === "int") {
    if (trimmed === "") return { value: null };
    const value = parseNumber(trimmed);
    if (!Number.isInteger(value) || value < 0) return { error: `${column.name}は 0 以上の整数か、空欄 (上限なし) で入力してください` };
    return { value };
  }
  const value = parseNumber(trimmed);
  if (Number.isNaN(value) || (column.positive ? value <= 0 : value < 0)) {
    return { error: `${column.name}は${column.positive ? "正の" : " 0 以上の"}数値で入力してください` };
  }
  return { value };
}

function refreshRowCells(tr, row) {
  tr.classList.toggle("app-off", !row.enabled);
  for (const input of tr.querySelectorAll("input[type='text']")) {
    if (document.activeElement !== input) input.value = matText(row, input.dataset.key);
  }
  tr.querySelector("[data-key='area']").textContent = matText(row, "area");
}

function onMaterialChange(event) {
  const input = event.target;
  const tr = input.closest("tr");
  const row = tr && findRow(tr.dataset.id);
  if (!row) return;
  const key = input.dataset.key;
  if (key === "enabled") {
    pushHistory();
    row.enabled = input.checked;
  } else {
    const column = MAT_COLUMNS.find((c) => c.key === key);
    const parsed = parseCell(column, input.value);
    if (parsed.error) {
      toast(parsed.error, true);
      input.value = matText(row, key);
      return;
    }
    if (parsed.value === row[key]) {
      input.value = matText(row, key);
      return;
    }
    pushHistory();
    row[key] = parsed.value;
    input.value = matText(row, key);
  }
  refreshRowCells(tr, row);
  showMaterialSummary();
  saveMaterialsSoon();
}

function focusCell(tr, key) {
  const input = tr && tr.querySelector(`input[data-key='${key}']`);
  if (input) {
    input.focus();
    if (input.type === "text") input.select();
  }
}

function onMaterialKeydown(event) {
  const input = event.target;
  if (!(input instanceof HTMLInputElement) || !input.dataset.key) return;
  const tr = input.closest("tr");
  if (event.key === "Enter" || event.key === "ArrowDown") {
    event.preventDefault();
    focusCell(tr.nextElementSibling, input.dataset.key);
  } else if (event.key === "ArrowUp") {
    event.preventDefault();
    focusCell(tr.previousElementSibling, input.dataset.key);
  } else if (event.key === "Escape" && input.type === "text") {
    const row = findRow(tr.dataset.id);
    if (row) input.value = matText(row, input.dataset.key);
    input.select();
  }
}

function newMaterialRow() {
  const block = $("mat-filter").value;
  const thickness = state.materials.thickness;
  const like = state.materials.rows.find((r) => r.block === block && (thickness === null || r.thickness === thickness));
  return {
    _id: state.materials.nextId++,
    enabled: true,
    code: "",
    material: like ? like.material : block,
    thickness: like ? like.thickness : 0.5,
    width: 1000,
    height: 2000,
    cost: 0,
    availability: null,
    block,
  };
}

/** A block copied from a spreadsheet goes in from the focused cell, row by row. */
function onMaterialPaste(event) {
  const input = event.target;
  if (!(input instanceof HTMLInputElement) || input.type !== "text" || !input.dataset.key) return;
  const text = event.clipboardData ? event.clipboardData.getData("text") : "";
  if (!/[\t\n]/.test(text.replace(/\r?\n$/, ""))) return; // a single value: normal paste
  event.preventDefault();

  const lines = text.replace(/\r/g, "").replace(/\n$/, "").split("\n").map((line) => line.split("\t"));
  const startColumn = MAT_EDITABLE.indexOf(input.dataset.key);
  const visible = visibleMaterials();
  const startRow = visible.findIndex((r) => r._id === Number(input.closest("tr").dataset.id));
  const m = state.materials;
  const before = JSON.stringify(m.rows);
  const errors = [];
  let changed = 0;
  let added = 0;

  lines.forEach((cells, i) => {
    let row = visible[startRow + i];
    if (!row) {
      row = newMaterialRow();
      m.rows.push(row);
      added += 1;
    }
    cells.forEach((value, j) => {
      const key = MAT_EDITABLE[startColumn + j];
      if (!key) return;
      const column = MAT_COLUMNS.find((c) => c.key === key);
      const parsed = parseCell(column, value);
      if (parsed.error) {
        errors.push(`${i + 1}行目: ${parsed.error}`);
      } else if (parsed.value !== row[key]) {
        row[key] = parsed.value;
        changed += 1;
      }
    });
  });

  if (changed === 0 && added === 0) {
    if (errors.length) toast(errors[0], true);
    return;
  }
  m.history.push(before);
  renderMaterials();
  saveMaterialsSoon();
  if (errors.length) {
    toast(`${changed}セルを貼り付けました。入らなかった値が ${errors.length}件あります (${errors[0]})`, true);
  } else {
    toast(`${changed}セルを貼り付けました${added ? ` (${added}行を追加)` : ""}。`);
  }
}

function setEnabledForVisible(enabled) {
  const visible = visibleMaterials().filter((r) => r.enabled !== enabled);
  if (visible.length === 0) return;
  pushHistory();
  for (const row of visible) row.enabled = enabled;
  renderMaterials();
  saveMaterialsSoon();
}

function undoMaterials() {
  const m = state.materials;
  const previous = m.history.pop();
  if (!previous) return;
  m.rows = JSON.parse(previous);
  renderMaterials();
  saveMaterialsSoon();
}

async function importMaterials() {
  const imported = await call("import_inventory", { folder: state.masterFolder });
  if (!imported) return;
  if (imported.rows.length === 0) {
    toast(`「${imported.name}」に読み込める行がありませんでした。${imported.warnings[0] || ""}`, true);
    return;
  }
  $("import-title").textContent = `「${imported.name}」から ${imported.rows.length}件を読み込みました`;
  listInto($("import-warnings"), "読み込めなかった行", imported.warnings);
  const dialog = $("import-dialog");
  const finish = (mode) => {
    dialog.close();
    if (!mode) return;
    const m = state.materials;
    pushHistory();
    const rows = imported.rows.map((row) => ({ ...row, _id: m.nextId++ }));
    m.rows = mode === "replace" ? rows : m.rows.concat(rows);
    $("mat-search").value = "";
    renderMaterials();
    saveMaterialsSoon();
    toast(`${rows.length}件を${mode === "replace" ? "置き換えました" : "追加しました"}。`);
  };
  $("import-replace").onclick = () => finish("replace");
  $("import-append").onclick = () => finish("append");
  $("import-cancel").onclick = () => finish(null);
  dialog.showModal();
}

async function exportMaterials() {
  const rows = state.materials.rows.map(({ _id, ...row }) => row);
  const path = await call("export_inventory", { rows });
  if (path) toast(`保存しました: ${path}`);
}

async function resetMaterials() {
  clearTimeout(saveTimer);
  saveSeq += 1;
  const before = JSON.stringify(state.materials.rows);
  const saved = await call("reset_inventory", { folder: state.masterFolder });
  if (!saved) return;
  state.materials.history.push(before);
  setMaterialRows(saved.rows);
  showMaster(saved.info);
  renderMaterials();
  await refreshBlocks();
  rerun();
  toast("内蔵の材料表に戻しました。「元に戻す」で編集内容を復元できます。");
}

// ---------- colour / alias table ----------

function setAliasRows(rows) {
  const a = state.aliases;
  a.rows = rows.map((row) => ({ ...row, _id: a.nextId++ }));
}

async function loadAliases() {
  const rows = await call("alias_rows", { folder: state.masterFolder });
  if (!rows) return;
  setAliasRows(rows);
  renderAliases();
}

function aliasRowElement(row) {
  const input = (key, label, list) => {
    const field = el("input", {
      type: "text",
      value: row[key],
      dataset: { key },
      spellcheck: false,
      ariaLabel: label,
    });
    // `list` is a read-only property of the element, so it goes in as an attribute.
    if (list) field.setAttribute("list", list);
    return el("td", {}, field);
  };
  return el("tr", { dataset: { id: String(row._id) } },
    input("alias", "色・別名"),
    input("material", "材質", "alias-materials"),
    el("td", { class: "app-center" },
      el("button", { type: "button", class: "app-delete", title: "この行を削除", ariaLabel: "この行を削除" }, "×")));
}

function renderAliases() {
  const a = state.aliases;
  const body = $("alias-rows");
  if (a.rows.length === 0) {
    body.replaceChildren(el("tr", {}, el("td", { colSpan: 3, class: "app-empty" },
      "対応がありません。「行を追加」で登録してください。")));
  } else {
    body.replaceChildren(...a.rows.map(aliasRowElement));
  }
  $("alias-summary").textContent = `${a.rows.length}件`;
  renderAliasNeeds();
}

/** Materials the stock table knows, offered while typing the material. */
function renderAliasChoices() {
  const blocks = [...new Set(state.materials.rows.map((r) => r.block).filter(Boolean))].sort(compareValues);
  $("alias-materials").replaceChildren(...blocks.map((b) => el("option", { value: b })));
}

/** Material blocks of the input that no ticked stock size serves: the names to add here. */
function renderAliasNeeds() {
  const box = $("alias-needs");
  const missing = state.blocks.filter((b) => b.stock_sizes === 0);
  box.hidden = missing.length === 0;
  if (missing.length === 0) return;
  box.replaceChildren(
    el("span", { class: "app-muted" }, "今回の入力で、使える鋼板がない材質: "),
    ...missing.map((b) => el("span", { class: "app-need app-short" }, `${b.material} t${b.thickness} ・ ${b.pieces}個`)),
    el("span", { class: "app-muted" }, " 色の名前であれば、下の表に対応を追加してください。"));
}

let aliasTimer = null;
let aliasSeq = 0;
function saveAliasesSoon() {
  clearTimeout(aliasTimer);
  $("alias-status").textContent = "保存中…";
  aliasTimer = setTimeout(saveAliases, 300);
}

async function saveAliases() {
  clearTimeout(aliasTimer);
  const seq = ++aliasSeq;
  const rows = state.aliases.rows.map(({ _id, ...row }) => row);
  // A row still being typed (one side empty) is kept on screen and saved once complete.
  if (rows.some((r) => (r.alias.trim() === "") !== (r.material.trim() === ""))) {
    $("alias-status").textContent = "色・別名と材質の両方を入力すると保存されます";
    return;
  }
  const saved = await call("save_aliases", { folder: state.masterFolder, rows });
  if (seq !== aliasSeq) return;
  if (!saved) {
    $("alias-status").textContent = "保存できませんでした";
    return;
  }
  showMaster(saved.info);
  $("alias-summary").textContent = `${saved.rows.length}件`;
  // The names decide which stock sizes serve which panels.
  await loadMaterials();
  await refreshBlocks();
  rerun();
}

function onAliasChange(event) {
  const input = event.target.closest("input[data-key]");
  if (!input) return;
  const id = Number(input.closest("tr").dataset.id);
  const row = state.aliases.rows.find((r) => r._id === id);
  if (!row) return;
  row[input.dataset.key] = input.value.trim();
  input.value = row[input.dataset.key];
  saveAliasesSoon();
}

async function resetAliases() {
  const saved = await call("reset_aliases", { folder: state.masterFolder });
  if (!saved) return;
  setAliasRows(saved.rows);
  renderAliases();
  showMaster(saved.info);
  await loadMaterials();
  await refreshBlocks();
  rerun();
  toast("内蔵の対応表に戻しました。");
}

// ---------- remnant stock ----------

const REM_COLUMNS = [
  { key: "enabled", type: "check" },
  { key: "id", type: "text", name: "残材番号", required: true },
  { key: "material", type: "text", name: "材質" },
  { key: "thickness", type: "number", name: "板厚", positive: true },
  { key: "width", type: "number", name: "幅", positive: true },
  { key: "height", type: "number", name: "高さ", positive: true },
  { key: "area", type: "computed" },
  { key: "quantity", type: "count", name: "枚数" },
  { key: "registered_on", type: "text", name: "登録日" },
  { key: "source", type: "text", name: "由来", long: true },
  { key: "note", type: "text", name: "メモ", long: true },
];

const withoutId = (rows) => rows.map(({ _id, ...row }) => row);

/** Today's date on this PC as YYYY-MM-DD. */
function localDate() {
  const now = new Date();
  const two = (n) => String(n).padStart(2, "0");
  return `${now.getFullYear()}-${two(now.getMonth() + 1)}-${two(now.getDate())}`;
}

function setRemnantRows(rows) {
  const r = state.remnants;
  r.rows = rows.map((row) => ({ ...row, _id: r.nextId++ }));
}

async function loadRemnants() {
  const rows = await call("remnant_rows", { folder: state.masterFolder });
  if (!rows) return;
  setRemnantRows(rows);
  state.remnants.history = [];
  renderRemnants();
}

function remnantValue(row, key) {
  if (key === "area") return areaOf(row);
  if (key === "enabled") return row.enabled ? 0 : 1;
  return row[key];
}

function remnantRowElement(row) {
  const tr = el("tr", { dataset: { id: String(row._id) }, class: row.enabled ? "" : "app-off" });
  for (const column of REM_COLUMNS) {
    if (column.type === "check") {
      tr.append(el("td", { class: "app-center" },
        el("input", { type: "checkbox", checked: row.enabled, dataset: { key: "enabled" }, ariaLabel: "使用する" })));
    } else if (column.type === "computed") {
      tr.append(el("td", { class: "n app-readonly", dataset: { key: column.key } }, matText(row, column.key)));
    } else {
      const numeric = column.type !== "text";
      tr.append(el("td", { class: numeric ? "n" : "" },
        el("input", {
          type: "text",
          class: column.long ? "app-long" : "",
          value: matText(row, column.key),
          dataset: { key: column.key },
          inputMode: numeric ? "decimal" : "text",
          spellcheck: false,
          ariaLabel: column.name,
        })));
    }
  }
  tr.append(el("td", { class: "app-center" },
    el("button", { type: "button", class: "app-delete", title: "この行を削除", ariaLabel: "この行を削除" }, "×")));
  return tr;
}

function renderRemnants() {
  const r = state.remnants;
  const body = $("rem-rows");
  if (r.rows.length === 0) {
    body.replaceChildren(el("tr", {}, el("td", { colSpan: REM_COLUMNS.length + 1, class: "app-empty" },
      "残材はまだありません。結果タブの「確定して残材を登録」で端材が入ります。「行を追加」で手入力もできます。")));
  } else {
    body.replaceChildren(...sortedBy(r.rows, r.sort, remnantValue).map(remnantRowElement));
  }
  showSort($("rem-table"), r.sort);
  showRemnantSummary();
  $("rem-undo").disabled = r.history.length === 0;
}

function showRemnantSummary() {
  const rows = state.remnants.rows;
  const pieces = rows.filter((r) => r.enabled).reduce((sum, r) => sum + r.quantity, 0);
  const area = rows.filter((r) => r.enabled).reduce((sum, r) => sum + areaOf(r) * r.quantity, 0);
  $("rem-summary").textContent = `${rows.length}件 ・ 使用できる残材 ${pieces}枚 (${area.toFixed(2)} m²)`;
}

function pushRemnantHistory() {
  const r = state.remnants;
  r.history.push(JSON.stringify(r.rows));
  if (r.history.length > 30) r.history.shift();
  $("rem-undo").disabled = false;
}

let remnantTimer = null;
let remnantSeq = 0;
function saveRemnantsSoon() {
  clearTimeout(remnantTimer);
  $("rem-status").textContent = "保存中…";
  remnantTimer = setTimeout(saveRemnants, 300);
}

async function saveRemnants() {
  clearTimeout(remnantTimer);
  const seq = ++remnantSeq;
  const rows = withoutId(state.remnants.rows);
  // A row still being typed is kept on screen and saved once it has a material.
  if (rows.some((row) => row.material.trim() === "")) {
    $("rem-status").textContent = "材質を入力すると保存されます";
    return;
  }
  const saved = await call("save_remnants", { folder: state.masterFolder, rows });
  if (seq !== remnantSeq) return;
  if (!saved) {
    $("rem-status").textContent = "保存できませんでした";
    return;
  }
  $("rem-status").textContent = "保存しました";
  showMaster(saved.info);
  // The stock no longer matches what the confirmation left, so it cannot be
  // put back by taking the confirmation back.
  if (state.confirmed && state.confirmed.snapshot) {
    state.confirmed.snapshot = null;
    showPlanBar();
  }
  await refreshBlocks();
  rerun();
}

function onRemnantChange(event) {
  const input = event.target;
  const tr = input.closest("tr");
  const row = tr && state.remnants.rows.find((r) => r._id === Number(tr.dataset.id));
  if (!row) return;
  const key = input.dataset.key;
  if (key === "enabled") {
    pushRemnantHistory();
    row.enabled = input.checked;
  } else {
    const column = REM_COLUMNS.find((c) => c.key === key);
    const parsed = parseCell(column, input.value);
    if (parsed.error) {
      toast(parsed.error, true);
      input.value = matText(row, key);
      return;
    }
    if (parsed.value === row[key]) {
      input.value = matText(row, key);
      return;
    }
    pushRemnantHistory();
    row[key] = parsed.value;
    input.value = matText(row, key);
  }
  tr.classList.toggle("app-off", !row.enabled);
  tr.querySelector("[data-key='area']").textContent = matText(row, "area");
  showRemnantSummary();
  saveRemnantsSoon();
}

function onGridKeydown(event) {
  const input = event.target;
  if (!(input instanceof HTMLInputElement) || !input.dataset.key) return;
  const tr = input.closest("tr");
  if (event.key === "Enter" || event.key === "ArrowDown") {
    event.preventDefault();
    focusCell(tr.nextElementSibling, input.dataset.key);
  } else if (event.key === "ArrowUp") {
    event.preventDefault();
    focusCell(tr.previousElementSibling, input.dataset.key);
  }
}

/** The next free number of the form R-0001. */
function nextRemnantNumber() {
  const highest = state.remnants.rows
    .map((r) => /^R-(\d+)$/.exec(r.id))
    .reduce((max, m) => (m ? Math.max(max, Number(m[1])) : max), 0);
  return `R-${String(highest + 1).padStart(4, "0")}`;
}

function addRemnantRow() {
  const r = state.remnants;
  const last = r.rows[r.rows.length - 1];
  pushRemnantHistory();
  const row = {
    _id: r.nextId++,
    enabled: true,
    id: nextRemnantNumber(),
    material: last ? last.material : "",
    thickness: last ? last.thickness : 0.5,
    width: 500,
    height: 500,
    quantity: 1,
    registered_on: localDate(),
    source: "手入力",
    note: "",
  };
  r.rows.push(row);
  r.sort = null;
  renderRemnants();
  const tr = $("rem-rows").querySelector(`tr[data-id='${row._id}']`);
  if (tr) {
    tr.scrollIntoView({ block: "center" });
    focusCell(tr, row.material ? "width" : "material");
  }
  saveRemnantsSoon();
}

function undoRemnants() {
  const r = state.remnants;
  const previous = r.history.pop();
  if (!previous) return;
  r.rows = JSON.parse(previous);
  renderRemnants();
  saveRemnantsSoon();
}

async function exportRemnants() {
  const path = await call("export_remnants", { rows: withoutId(state.remnants.rows) });
  if (path) toast(`保存しました: ${path}`);
}

// ---------- confirming a plan ----------

/** The bar above the result: the confirm button, or what the confirmation did. */
function showPlanBar() {
  $("plan-bar").hidden = !state.hasResult;
  $("plan-open").hidden = Boolean(state.confirmed);
  $("plan-confirmed").hidden = !state.confirmed;
  if (!state.confirmed) return;
  $("plan-confirmed-text").textContent = state.confirmed.text;
  $("btn-unconfirm").hidden = !state.confirmed.snapshot;
}

function minRemnant() {
  const saved = Number(localStorage.getItem(MIN_REMNANT_KEY));
  return Number.isFinite(saved) && saved >= 0 && localStorage.getItem(MIN_REMNANT_KEY) !== null ? saved : 100;
}

function showConfirmCount() {
  const boxes = [...$("confirm-rows").querySelectorAll("input[type=checkbox]")];
  const picked = boxes.filter((b) => b.checked);
  const pieces = picked.reduce((sum, b) => sum + Number(b.dataset.count), 0);
  $("confirm-count").textContent = `${boxes.length}種類中 ${picked.length}種類 ・ ${pieces}枚を登録`;
}

/** Tick the leftovers whose short side reaches the limit in the dialog. */
function tickByMinimum() {
  const limit = parseNumber($("confirm-min").value);
  if (Number.isNaN(limit) || limit < 0) return;
  localStorage.setItem(MIN_REMNANT_KEY, String(limit));
  for (const box of $("confirm-rows").querySelectorAll("input[type=checkbox]")) {
    box.checked = Number(box.dataset.short) >= limit;
  }
  showConfirmCount();
}

async function openConfirmDialog() {
  const preview = await call("carry_over_preview");
  if (!preview) return;
  const used = preview.used.reduce((sum, u) => sum + u.count, 0);
  $("confirm-used").textContent = used === 0
    ? "この計画は残材を使っていません。在庫から引く残材はありません。"
    : `在庫から引く残材: ${preview.used.map((u) => `${u.id} × ${u.count}`).join("、")} (計 ${used}枚)`;
  $("confirm-min").value = minRemnant();
  const rows = preview.groups.map((g, i) => el("tr", {},
    el("td", { class: "app-center" }, el("input", {
      type: "checkbox",
      ariaLabel: "残材在庫に登録する",
      dataset: { index: String(i), count: String(g.count), short: String(Math.min(g.width, g.height)) },
    })),
    cell(g.material),
    cell(String(g.thickness), "n"),
    cell(String(g.width), "n"),
    cell(String(g.height), "n"),
    cell(String(g.count), "n"),
    cell(((g.width * g.height * g.count) / 1e6).toFixed(3), "n"),
    cell(g.from)));
  $("confirm-rows").replaceChildren(...(rows.length > 0 ? rows : [
    el("tr", {}, el("td", { colSpan: 8, class: "app-empty" }, "この計画で残る端材 (各辺 50mm 以上) はありません。")),
  ]));
  tickByMinimum();

  const dialog = $("confirm-dialog");
  $("confirm-cancel").onclick = () => dialog.close();
  $("confirm-ok").onclick = async () => {
    const keep = [...$("confirm-rows").querySelectorAll("input[type=checkbox]")]
      .filter((b) => b.checked)
      .map((b) => preview.groups[Number(b.dataset.index)]);
    dialog.close();
    await confirmPlan(keep);
  };
  dialog.showModal();
}

async function confirmPlan(keep) {
  // What the stock holds right now, to be able to take the confirmation back.
  const before = await call("remnant_rows", { folder: state.masterFolder });
  if (!before) return;
  clearTimeout(remnantTimer);
  remnantSeq += 1;
  const result = await call("confirm_plan", { folder: state.masterFolder, keep, date: localDate() });
  if (!result) return;
  const { done } = result;
  state.confirmed = {
    text: `${localDate()} に確定しました。残材 ${done.used}枚を在庫から引き、${done.added}枚を登録しました。設定や材料表を変えても、この結果は再計算されません。`,
    snapshot: before,
  };
  setRemnantRows(result.rows);
  state.remnants.history = [];
  renderRemnants();
  showMaster(result.info);
  showPlanBar();
  await refreshBlocks();
  if (done.problems.length > 0) {
    toast(`確定しましたが、在庫と合わない点がありました: ${done.problems.join(" / ")}`, true);
  } else {
    toast(`確定しました。残材在庫は ${result.info.remnant_pieces}枚です。`);
  }
}

async function cancelConfirmation() {
  if (!state.confirmed || !state.confirmed.snapshot) return;
  const saved = await call("cancel_confirmation", { folder: state.masterFolder, rows: state.confirmed.snapshot });
  if (!saved) return;
  state.confirmed = null;
  setRemnantRows(saved.rows);
  state.remnants.history = [];
  renderRemnants();
  showMaster(saved.info);
  showPlanBar();
  await refreshBlocks();
  toast("確定を取り消し、残材在庫を元に戻しました。");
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
  $("pane-materials").hidden = name !== "materials";
  $("pane-aliases").hidden = name !== "aliases";
  $("pane-remnants").hidden = name !== "remnants";
  $("pane-result").hidden = name !== "result";
  $("result-actions").hidden = name !== "result";
}

function clearResult() {
  state.hasResult = false;
  state.runSeq += 1;
  $("result").replaceChildren();
  $("compare").hidden = true;
  state.confirmed = null;
  showPlanBar();
  $("tab-result-count").textContent = "";
  document.querySelector('.app-tab[data-tab="result"]').disabled = true;
}

function renderPanels() {
  const rows = sortedBy(state.panels, state.panelSort, (p, key) => p[key]).map((p) => el("tr", {},
    cell(p.id),
    cell(p.name),
    cell(p.pi_code),
    cell(String(p.width), "n"),
    cell(String(p.height), "n"),
    cell(String(p.quantity), "n"),
    cell(p.material || "(未指定)"),
    cell(p.thickness ? String(p.thickness) : "", "n"),
    cell(p.allow_rotation ? "可" : "不可"),
  ));
  $("panel-rows").replaceChildren(...rows);
  showSort($("panel-table"), state.panelSort);
}

/** Take a new panel list, show it on the input tab. Returns true when it parsed. */
async function setInput(input) {
  const preview = await call("preview_input", { text: input.text, masterFolder: state.masterFolder });
  if (!preview) return false;
  state.input = input;
  state.panels = preview.panels;
  state.panelSort = null;
  state.blocks = preview.blocks;
  clearResult();
  selectTab("input");

  $("input-loaded").hidden = false;
  $("drop").classList.add("app-compact");
  $("input-name").textContent = input.name;
  $("input-summary").textContent = `${preview.panels.length}行 ・ 合計 ${preview.pieces}個`;
  $("tab-input-count").textContent = `${preview.panels.length}行`;
  listInto($("input-warnings"), "読み込めなかった行", preview.warnings);
  renderPanels();
  renderMaterials();
  updateRunButton(readSettings());
  if (preview.panels.length === 0) {
    toast("読み込めるパネルがありませんでした。注意の内容を確認してください。", true);
  }
  return preview.panels.length > 0;
}

/** The material blocks of the input depend on the material table too. */
async function refreshBlocks() {
  if (!state.input) return;
  const preview = await call("preview_input", { text: state.input.text, masterFolder: state.masterFolder });
  if (!preview) return;
  state.blocks = preview.blocks;
  renderNeeds();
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

function renderComparison(comparison) {
  const current = state.settings.algorithm;
  const rows = comparison.map((c) => {
    const isCurrent = c.algorithm === current;
    const action = isCurrent
      ? el("span", { class: "app-chosen" }, "選択中")
      : el("button", { type: "button", dataset: { algorithm: c.algorithm } }, "この方式にする");
    return el("tr", { class: isCurrent ? "app-current" : "", dataset: { algorithm: c.algorithm } },
      cell(c.label),
      cell(`${c.sheets}枚`, "n"),
      cell(pct(c.efficiency), "n"),
      cell(`${c.pieces_placed} / ${c.pieces_requested}`, "n"),
      cell(yen(c.cost), "n"),
      el("td", {}, action));
  });
  const table = el("table", { class: "app-table" },
    el("thead", {}, el("tr", {},
      el("th", {}, "アルゴリズム"), el("th", { class: "n" }, "鋼板"), el("th", { class: "n" }, "歩留まり"),
      el("th", { class: "n" }, "配置 / 必要数"), el("th", { class: "n" }, "材料費"), el("th", {}, ""))),
    el("tbody", {}, ...rows));
  const box = $("compare");
  box.replaceChildren(el("h2", {}, "アルゴリズム比較"), el("div", { class: "app-tablewrap" }, table));
  box.hidden = false;
}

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
  renderComparison(output.comparison);
  const firstRun = !state.hasResult;
  state.hasResult = true;
  // A new plan has not been applied to the remnant stock yet.
  state.confirmed = null;
  showPlanBar();
  document.querySelector('.app-tab[data-tab="result"]').disabled = false;
  $("tab-result-count").textContent = output.remnant_sheets > 0
    ? `${output.sheets - output.remnant_sheets}枚 + 残材${output.remnant_sheets}枚 ・ ${pct(output.efficiency)}`
    : `${output.sheets}枚 ・ ${pct(output.efficiency)}`;
  // A rerun caused by editing the material or colour table leaves the user on that tab.
  const editingMaster = !$("pane-materials").hidden || !$("pane-aliases").hidden || !$("pane-remnants").hidden;
  if (firstRun || !editingMaster) selectTab("result");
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
  $("btn-run").addEventListener("click", async () => {
    await run();
    if (state.hasResult) selectTab("result");
  });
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

  for (const id of ["set-remnants", "set-algorithm", "set-stock-choice", "set-kerf", "set-margin", "set-rotation", "set-default-on", "set-default-w", "set-default-h"]) {
    $(id).addEventListener("input", onSettingsChanged);
  }

  $("btn-master").addEventListener("click", async () => {
    const folder = await call("pick_master_folder");
    if (folder) await setMasterFolder(folder);
  });
  $("btn-master-reset").addEventListener("click", () => setMasterFolder(null));

  // Materials table
  const matRows = $("mat-rows");
  matRows.addEventListener("change", onMaterialChange);
  matRows.addEventListener("keydown", onMaterialKeydown);
  matRows.addEventListener("paste", onMaterialPaste);
  matRows.addEventListener("click", (event) => {
    const button = event.target.closest(".app-delete");
    if (!button) return;
    const id = Number(button.closest("tr").dataset.id);
    pushHistory();
    state.materials.rows = state.materials.rows.filter((r) => r._id !== id);
    renderMaterials();
    saveMaterialsSoon();
  });
  $("mat-table").querySelector("thead").addEventListener("click", (event) => {
    const th = event.target.closest("th[data-sort]");
    if (!th) return;
    state.materials.sort = nextSort(state.materials.sort, th.dataset.sort);
    renderMaterials();
  });
  $("mat-filter").addEventListener("input", () => {
    // Picking a material by hand shows all its thicknesses.
    state.materials.thickness = null;
    renderMaterials();
  });
  for (const id of ["mat-search", "mat-needed"]) {
    $(id).addEventListener("input", renderMaterials);
  }
  $("mat-add").addEventListener("click", () => {
    pushHistory();
    const row = newMaterialRow();
    state.materials.rows.push(row);
    // Show the new row whatever the search box says.
    $("mat-search").value = "";
    state.materials.sort = null;
    renderMaterials();
    const tr = $("mat-rows").querySelector(`tr[data-id='${row._id}']`);
    if (tr) {
      tr.scrollIntoView({ block: "center" });
      focusCell(tr, "code");
    }
    saveMaterialsSoon();
  });
  $("mat-undo").addEventListener("click", undoMaterials);
  $("mat-enable-all").addEventListener("click", () => setEnabledForVisible(true));
  $("mat-disable-all").addEventListener("click", () => setEnabledForVisible(false));
  $("mat-import").addEventListener("click", importMaterials);
  $("mat-export").addEventListener("click", exportMaterials);
  $("mat-reset").addEventListener("click", resetMaterials);

  $("panel-table").querySelector("thead").addEventListener("click", (event) => {
    const th = event.target.closest("th[data-sort]");
    if (!th) return;
    state.panelSort = nextSort(state.panelSort, th.dataset.sort);
    renderPanels();
  });

  for (const tab of document.querySelectorAll(".app-tab")) {
    tab.addEventListener("click", () => selectTab(tab.dataset.tab));
  }
  for (const button of document.querySelectorAll("[data-export]")) {
    button.addEventListener("click", () => exportResult(button.dataset.export));
  }
  $("btn-print").addEventListener("click", () => window.print());

  // Colour / alias table
  const aliasRows = $("alias-rows");
  aliasRows.addEventListener("change", onAliasChange);
  aliasRows.addEventListener("click", (event) => {
    const button = event.target.closest(".app-delete");
    if (!button) return;
    const id = Number(button.closest("tr").dataset.id);
    state.aliases.rows = state.aliases.rows.filter((r) => r._id !== id);
    renderAliases();
    saveAliasesSoon();
  });
  $("alias-add").addEventListener("click", () => {
    const a = state.aliases;
    const row = { _id: a.nextId++, alias: "", material: "" };
    a.rows.push(row);
    renderAliases();
    const input = $("alias-rows").querySelector(`tr[data-id="${row._id}"] input[data-key="alias"]`);
    if (input) input.focus();
  });
  $("alias-reset").addEventListener("click", resetAliases);

  // Remnant stock
  const remRows = $("rem-rows");
  remRows.addEventListener("change", onRemnantChange);
  remRows.addEventListener("keydown", onGridKeydown);
  remRows.addEventListener("click", (event) => {
    const button = event.target.closest(".app-delete");
    if (!button) return;
    const id = Number(button.closest("tr").dataset.id);
    pushRemnantHistory();
    state.remnants.rows = state.remnants.rows.filter((r) => r._id !== id);
    renderRemnants();
    saveRemnantsSoon();
  });
  $("rem-table").querySelector("thead").addEventListener("click", (event) => {
    const th = event.target.closest("th[data-sort]");
    if (!th) return;
    state.remnants.sort = nextSort(state.remnants.sort, th.dataset.sort);
    renderRemnants();
  });
  $("rem-add").addEventListener("click", addRemnantRow);
  $("rem-undo").addEventListener("click", undoRemnants);
  $("rem-export").addEventListener("click", exportRemnants);

  // Confirming a plan
  $("btn-confirm").addEventListener("click", openConfirmDialog);
  $("btn-unconfirm").addEventListener("click", cancelConfirmation);
  $("btn-show-remnants").addEventListener("click", () => selectTab("remnants"));
  $("confirm-min").addEventListener("input", tickByMinimum);
  $("confirm-rows").addEventListener("change", showConfirmCount);
  for (const [id, checked] of [["confirm-all", true], ["confirm-none", false]]) {
    $(id).addEventListener("click", () => {
      for (const box of $("confirm-rows").querySelectorAll("input[type=checkbox]")) box.checked = checked;
      showConfirmCount();
    });
  }

  $("compare").addEventListener("click", (event) => {
    const button = event.target.closest("button[data-algorithm]");
    if (!button) return;
    $("set-algorithm").value = button.dataset.algorithm;
    onSettingsChanged();
  });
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
  const choices = (await call("algorithms")) || [];
  $("set-algorithm").replaceChildren(...choices.map((c) => el("option", { value: c.key }, c.label)));
  if (!choices.some((c) => c.key === state.settings.algorithm)) state.settings.algorithm = "auto";
  const stockChoices = (await call("stock_choices")) || [];
  $("set-stock-choice").replaceChildren(...stockChoices.map((c) => el("option", { value: c.key }, c.label)));
  if (!stockChoices.some((c) => c.key === state.settings.stock_choice)) state.settings.stock_choice = "yield";
  const remnantUses = (await call("remnant_uses")) || [];
  $("set-remnants").replaceChildren(...remnantUses.map((c) => el("option", { value: c.key }, c.label)));
  if (!remnantUses.some((c) => c.key === state.settings.remnants)) state.settings.remnants = "first";
  showSettings();
  wire();
  await refreshMaster();
  await loadMaterials();
  await loadAliases();
  await loadRemnants();
  document.body.classList.remove("app-loading");
}

start();
