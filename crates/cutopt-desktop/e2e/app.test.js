// End-to-end check of the desktop app: starts the real binary through
// tauri-driver and works the window like a user. Run with ./run.sh.
const { Builder, By, Capabilities, until } = require('selenium-webdriver');
const fs = require('fs');
const path = require('path');

const app = process.env.CUTOPT_APP;
const work = process.env.CUTOPT_E2E_WORK;
const shots = path.join(__dirname, 'shots');
fs.mkdirSync(shots, { recursive: true });
const sleep = (ms) => new Promise(r => setTimeout(r, ms));
let failures = 0;
const check = (name, ok, detail = '') => { console.log(`${ok ? 'PASS' : 'FAIL'} ${name}${detail ? ' — ' + detail : ''}`); if (!ok) failures++; };

(async () => {
  const caps = new Capabilities();
  caps.set('tauri:options', { application: app });
  caps.setBrowserName('wry');
  const d = await new Builder().withCapabilities(caps).usingServer('http://127.0.0.1:4444/').build();
  const shot = async (name) => fs.writeFileSync(path.join(shots, `${name}.png`), await d.takeScreenshot(), 'base64');
  const text = async (css) => (await d.findElement(By.css(css))).getText();
  const js = (script, ...args) => d.executeScript(script, ...args);
  try {
    await d.wait(async () => !(await js('return document.body.classList.contains("app-loading")')), 15000);
    await sleep(500);
    await shot('01_start');
    check('master info shown', (await text('#master-pi')) === '219件' && (await text('#master-stock')) === '162件', `${await text('#master-pi')} / ${await text('#master-stock')} / ${await text('#master-source')}`);
    check('export buttons hidden on the input tab', await js('return getComputedStyle(document.getElementById("result-actions")).display === "none"'));
    check('run disabled without input', await js('return document.getElementById("btn-run").disabled'));
    check('result tab disabled', await js('return document.querySelector(\'[data-tab="result"]\').disabled'));

    // Sample → parse + run
    await d.findElement(By.id('btn-sample')).click();
    await d.wait(until.elementLocated(By.css('#result .report .sheetcard')), 20000);
    await sleep(400);
    await shot('02_result');
    const cards = await js('return [...document.querySelectorAll("#result .cards .card b")].map(b => b.textContent)');
    check('summary cards', cards[2] === '477 / 477' && cards[3] === '0', JSON.stringify(cards));
    check('tab counts', (await text('#tab-input-count')) === '66行' && /枚 ・ \d+\.\d%/.test(await text('#tab-result-count')), `${await text('#tab-input-count')} | ${await text('#tab-result-count')}`);
    const before = await text('#tab-result-count');
    const nSvg = await js('return document.querySelectorAll("#result svg").length');
    check('sheet drawings rendered', nSvg > 20, `${nSvg} svg`);
    const svgBox = await js('const r = document.querySelector("#result svg").getBoundingClientRect(); return [Math.round(r.width), Math.round(r.height)]');
    check('svg has size', svgBox[0] > 100 && svgBox[1] > 50, svgBox.join('x'));

    // Settings change re-runs
    check('export buttons only on the result tab', await js('return !document.getElementById("result-actions").hidden'));
    const setKerf = (v) => js('const i = document.getElementById("set-kerf"); i.value = arguments[0]; i.dispatchEvent(new Event("input", {bubbles:true}))', v);
    await setKerf("25");
    await d.wait(async () => (await text('#result .sub')).includes('切断代 25mm'), 10000);
    const after = await text('#tab-result-count');
    check('kerf 25 re-runs with a different result', after !== before, `${before} → ${after}`);
    check('settings persisted', (await js('return JSON.parse(localStorage.getItem("cutopt.settings")).kerf')) === 25);

    // Invalid setting blocks the run
    await setKerf("-1");
    await sleep(600);
    check('negative kerf is rejected', await js('return document.getElementById("btn-run").disabled && document.getElementById("set-kerf").classList.contains("app-invalid")'));
    check('result of the last valid setting stays', (await text('#result .sub')).includes('切断代 25mm'));
    await setKerf("3");
    await d.wait(async () => (await text('#result .sub')).includes('切断代 3mm'), 10000);
    check('kerf 3 restores the first result', (await text('#tab-result-count')) === before);

    // Rotation off + default sheet off
    await d.findElement(By.id('set-default-on')).click();
    await d.wait(async () => (await js('return [...document.querySelectorAll("#result .cards .card b")].map(b => b.textContent)[3]')) !== '0', 10000);
    const unplaced = await js('return [...document.querySelectorAll("#result .cards .card b")].map(b => b.textContent)');
    check('no default sheet → unstocked materials unplaced', unplaced[3] === '227', JSON.stringify(unplaced));
    check('size fields disabled', await js('return document.getElementById("set-default-w").disabled'));
    await sleep(300);
    await shot('03_unplaced');
    await d.findElement(By.id('set-default-on')).click();
    await d.wait(async () => (await text('#tab-result-count')) === before, 10000);
    check('unplaced message goes away after a clean run', await js('return document.getElementById("toast").hidden'));

    // Zoom dialog
    await js('document.querySelector("#result .sheetcard").scrollIntoView()');
    await d.findElement(By.css('#result .sheetcard svg')).click();
    await sleep(500);
    check('zoom dialog opens', await js('return document.getElementById("zoom").open'));
    const zoom = await js('const r = document.querySelector("#zoom svg").getBoundingClientRect(); return [Math.round(r.width), Math.round(r.height), document.querySelector("#zoom details").open]');
    check('zoom drawing is large, steps open', zoom[1] > 400 && zoom[2] === true, zoom.join(','));
    await shot('04_zoom');
    await d.findElement(By.css('.app-zoom-close')).click();
    await sleep(300);
    check('zoom dialog closes', !(await js('return document.getElementById("zoom").open')));

    // Input tab
    await d.findElement(By.css('[data-tab="input"]')).click();
    await sleep(300);
    await shot('05_input');
    check('input table rows', (await js('return document.querySelectorAll("#panel-rows tr").length')) === 66);
    // The 1932 × 171 strip is wider than a sheet but fits turned: it is taken, not skipped.
    check('strip that fits turned is accepted', (await js('return [...document.querySelectorAll("#panel-rows tr")].some(tr => tr.children[3].textContent === "1932")')) && (await js('return document.getElementById("input-warnings").hidden')));

    // Paste input
    await d.findElement(By.css('#paste-box summary')).click();
    await js('document.getElementById("paste").value = arguments[0]', 'A-1, 968, 712, 12, SGCC, 6.0\nB-2, 750, 800, 6, SGCC, 6.0\n<img src=x onerror=alert(1)>, 300, 500, 2, KW-90, 0.5, 77131000\n');
    await d.findElement(By.id('btn-paste')).click();
    await d.wait(async () => (await text('#input-name')) === '貼り付け入力', 10000);
    check('pasted rows parsed', (await js('return document.querySelectorAll("#panel-rows tr").length')) === 3, await text('#input-summary'));
    check('result cleared on new input', await js('return document.querySelector(\'[data-tab="result"]\').disabled && document.getElementById("result").children.length === 0'));
    check('markup in an ID is shown as text', (await js('return document.querySelectorAll("#panel-rows img").length')) === 0 && (await text('#panel-rows tr:nth-child(3) td')).startsWith('<img'));
    await d.findElement(By.id('btn-run')).click();
    await d.wait(until.elementLocated(By.css('#result .report .sheetcard')), 10000);
    const pasted = await js('return [...document.querySelectorAll("#result .cards .card b")].map(b => b.textContent)');
    check('pasted input optimized', pasted[2] === '20 / 20', JSON.stringify(pasted));
    check('no markup injected into the report', (await js('return document.querySelectorAll("#result img").length')) === 0);
    await sleep(300);
    await shot('06_pasted_result');

    // Dropped Shift_JIS file
    const sjis = [...fs.readFileSync(path.join(__dirname, 'fixtures', 'sjis_input.tsv'))];
    await js(`
      const file = new File([new Uint8Array(arguments[0])], "現場データ.tsv");
      const dt = new DataTransfer(); dt.items.add(file);
      window.dispatchEvent(new DragEvent("drop", { dataTransfer: dt, bubbles: true, cancelable: true }));
    `, sjis);
    await d.wait(async () => (await text('#input-name')) === '現場データ.tsv', 10000);
    check('dropped Shift_JIS file decoded', (await js('return document.querySelectorAll("#panel-rows tr").length')) === 66 && (await text('#panel-rows tr td:nth-child(2)')) === 'LUXﾊﾟﾈﾙ', await text('#input-summary'));

    // Bad input
    await js('document.getElementById("paste-box").open = true; document.getElementById("paste").value = "name,material\\nfoo,SGCC\\n"');
    await d.findElement(By.id('btn-paste')).click();
    await sleep(800);
    check('bad input shows an error, keeps the old input', (await js('return !document.getElementById("toast").hidden && document.getElementById("toast").classList.contains("app-error")')) && (await text('#input-name')) === '現場データ.tsv', await text('#toast'));
    await shot('07_error');

    // ---- Materials table ----
    const input = (script, ...args) => js(script, ...args);
    const rowCount = () => js('return document.querySelectorAll("#mat-rows tr[data-id]").length');
    const setCell = (rowIndex, key, value) => js(`
      const i = document.querySelectorAll("#mat-rows tr[data-id]")[arguments[0]].querySelector("input[data-key='" + arguments[1] + "']");
      i.focus(); i.value = arguments[2]; i.dispatchEvent(new Event("change", { bubbles: true }));`, rowIndex, key, value);
    const cellValue = (rowIndex, key) => js(`return document.querySelectorAll("#mat-rows tr[data-id]")[arguments[0]].querySelector("[data-key='" + arguments[1] + "']").value`, rowIndex, key);
    const setFilter = (id, value) => js('const e = document.getElementById(arguments[0]); e.value = arguments[1]; e.dispatchEvent(new Event("input", { bubbles: true }))', id, value);

    await d.findElement(By.css('[data-tab="materials"]')).click();
    await sleep(300);
    check('bundled Japanese font is loaded and used', await js('return document.fonts.check(\'14px "BIZ UDPGothic App"\') && getComputedStyle(document.body).fontFamily.startsWith(\'"BIZ UDPGothic App"\')'));
    check('material table lists the registered stock', (await rowCount()) === 162 && (await text('#mat-summary')) === '162件中 162件を表示 ・ 使用 162件', await text('#mat-summary'));
    const chips = await js('return [...document.querySelectorAll("#mat-needs .app-need")].map(c => c.textContent)');
    check('chips show the material blocks of the input', chips.length === 6 && chips.includes('KW90 t0.5 ・ 224個 ・ 31サイズ') && chips.some(c => c.startsWith('材質未指定') && c.endsWith('鋼板なし')), JSON.stringify(chips));
    await shot('09_materials');

    await js('[...document.querySelectorAll("#mat-needs .app-need")].find(c => c.textContent.startsWith("KW90")).click()');
    check('chip filters to one material and thickness', (await rowCount()) === 31 && (await text('#mat-summary')).startsWith('162件中 31件を表示'), await text('#mat-summary'));
    await setFilter('mat-filter', 'KW90');
    check('the material list shows every thickness', (await rowCount()) === 38, `${await rowCount()} rows`);
    await setFilter('mat-filter', '');
    await d.findElement(By.id('mat-needed')).click();
    const needed = await rowCount();
    check('only the stock for this input', needed > 31 && needed < 162, `${needed} rows`);
    await d.findElement(By.id('mat-needed')).click();
    await setFilter('mat-search', '064714');
    check('search by stock code', (await rowCount()) === 1 && (await cellValue(0, 'code')) === '064714');
    await setFilter('mat-search', '');

    await js('document.querySelector(\'#mat-table th[data-sort="width"]\').click()');
    const asc = await cellValue(0, 'width');
    await js('document.querySelector(\'#mat-table th[data-sort="width"]\').click()');
    const desc = await cellValue(0, 'width');
    check('sorting by a column', asc === '868' && desc === '1524' && (await js('return document.querySelector(\'#mat-table th[data-sort="width"]\').getAttribute("aria-sort")')) === 'descending', `${asc} / ${desc}`);
    await js('document.querySelector(\'#mat-table th[data-sort="width"]\').click()');
    check('third click restores the original order', (await cellValue(0, 'code')) === '021251');

    // Untick one row: saved on this PC and reflected in the sidebar.
    await js('document.querySelector("#mat-rows tr[data-id] input[type=checkbox]").click()');
    await d.wait(async () => (await text('#master-stock')) === '162件 (使用 161件)', 8000);
    check('unticking a row is saved', (await text('#tab-materials-count')) === '161/162件' && (await text('#mat-status')) === 'このPCに保存した材料表を使用中' && (await text('#master-source')).includes('このPCで編集'), `${await text('#mat-status')} | ${await text('#master-source')}`);

    // Cell edits
    await setCell(1, 'width', '1000.5');
    check('editing a cell updates the area', (await js('return document.querySelectorAll("#mat-rows tr[data-id]")[1].querySelector("[data-key=area]").textContent')) === (1000.5 * 2456 / 1e6).toFixed(3));
    await setCell(1, 'height', 'abc');
    check('a bad value is refused and the old one stays', (await cellValue(1, 'height')) === '2456' && (await js('return document.getElementById("toast").classList.contains("app-error") && !document.getElementById("toast").hidden')), await text('#toast'));
    await setCell(1, 'availability', '');
    check('empty stock count means no limit', (await cellValue(1, 'availability')) === '');
    await setCell(1, 'width', '１，２００');
    check('full-width digits are accepted', (await cellValue(1, 'width')) === '1200');

    // Add a row, then paste a block copied from a spreadsheet into it.
    await d.findElement(By.id('mat-add')).click();
    await sleep(300);
    check('a row is added and focused', (await rowCount()) === 163 && (await js('const a = document.activeElement; return a.dataset.key === "code" && a.closest("tr") === document.querySelector("#mat-rows tr[data-id]:last-child")')));
    const pasted2 = await js(`
      const target = document.querySelector("#mat-rows tr[data-id]:last-child input[data-key=code]");
      const dt = new DataTransfer();
      dt.setData("text/plain", "P-1\\tKW-90\\t0.5\\t1219\\t2438\\t12000\\t5\\r\\nP-2\\tKW-90\\t0.5\\t914\\t1829\\t9000\\t\\r\\n");
      const ev = new ClipboardEvent("paste", { clipboardData: dt, bubbles: true, cancelable: true });
      target.dispatchEvent(ev);
      return ev.clipboardData ? ev.defaultPrevented : "no clipboardData";`);
    await sleep(300);
    const last2 = await js('return [...document.querySelectorAll("#mat-rows tr[data-id]")].slice(-2).map(tr => [...tr.querySelectorAll("input[type=text]")].map(i => i.value).join("|"))');
    check('a pasted block fills cells and adds rows', pasted2 === true && (await rowCount()) === 164 && last2[0] === 'P-1|KW-90|0.5|1219|2438|12000|5' && last2[1] === 'P-2|KW-90|0.5|914|1829|9000|', `${pasted2} ${JSON.stringify(last2)}`);
    await d.wait(async () => (await text('#master-stock')) === '164件 (使用 163件)', 8000);
    await setFilter('mat-filter', 'KW90');
    check('new KW-90 rows join the KW90 block', (await rowCount()) === 40, `${await rowCount()} rows`);
    await setFilter('mat-filter', '');

    // Delete and undo
    await js('document.querySelector("#mat-rows tr[data-id]:last-child .app-delete").click()');
    check('a row is deleted', (await rowCount()) === 163);
    await d.findElement(By.id('mat-undo')).click();
    check('undo brings it back', (await rowCount()) === 164 && (await cellValue(163, 'code')) === 'P-2');
    await d.wait(async () => (await text('#master-stock')) === '164件 (使用 163件)', 8000);

    // Choosing stock changes the plan: without KW90 stock the block falls back.
    await d.findElement(By.id('btn-run')).click();
    await d.wait(until.elementLocated(By.css('#result .report .sheetcard')), 20000);
    check('result lists the sheets to pull', (await js('return document.querySelector("#result h2").textContent')) === '使用鋼板一覧' && (await js('return [...document.querySelectorAll("#result .tablewrap")][0].querySelectorAll("tbody tr").length')) > 10);
    const kw90Before = await js('return [...document.querySelectorAll("#result .tablewrap")][0].innerText.includes("KW90 0.5X1219X2438") || [...document.querySelectorAll("#result .tablewrap")][0].innerText.includes("KW-90 0.5X")');
    await d.findElement(By.css('[data-tab="materials"]')).click();
    await js('[...document.querySelectorAll("#mat-needs .app-need")].find(c => c.textContent.startsWith("KW90")).click()');
    check('the chip counts the newly registered sizes', (await rowCount()) === 33, `${await rowCount()} rows`);
    await d.findElement(By.id('mat-disable-all')).click();
    await d.wait(async () => (await text('#master-stock')) === '164件 (使用 130件)', 8000);
    await d.wait(async () => (await js('return document.querySelector("#result .warn") ? document.querySelector("#result .warn").innerText : ""')).includes('KW90 t0.5 の在庫がない'), 10000);
    const usage = await js('return [...document.querySelectorAll("#result .tablewrap")][0].innerText');
    check('unticked stock is not cut from', usage.includes('KW90 0.5X1500X3100') && !/KW90 0\.5X(968|1268|1168|1068)X/.test(usage) && (await js('return !document.getElementById("pane-materials").hidden')), `had registered sizes before: ${kw90Before}`);
    check('chip shows the block has no stock now', (await js('return [...document.querySelectorAll("#mat-needs .app-need")].find(c => c.textContent.startsWith("KW90")).textContent')) === 'KW90 t0.5 ・ 224個 ・ 鋼板なし');
    await d.findElement(By.id('mat-enable-all')).click();
    await d.wait(async () => (await text('#master-stock')) === '164件 (使用 163件)', 8000);
    await setFilter('mat-filter', '');

    // Edits survive a restart.
    await js('location.reload()');
    await sleep(1500);
    await d.wait(async () => !(await js('return document.body.classList.contains("app-loading")')), 15000);
    await d.findElement(By.css('[data-tab="materials"]')).click();
    check('edits are kept after a restart', (await text('#master-stock')) === '164件 (使用 163件)' && (await rowCount()) === 164 && (await cellValue(1, 'width')) === '1200' && (await cellValue(162, 'code')) === 'P-1', await text('#master-stock'));
    await d.findElement(By.id('mat-reset')).click();
    await d.wait(async () => (await text('#master-stock')) === '162件', 8000);
    check('back to the built-in table', (await rowCount()) === 162 && (await text('#mat-status')).startsWith('内蔵の材料表を使用中') && (await js('return document.getElementById("mat-reset").disabled')));
    await d.findElement(By.id('mat-undo')).click();
    await d.wait(async () => (await text('#master-stock')) === '164件 (使用 163件)', 8000);
    check('undo restores the edits after a reset', (await rowCount()) === 164);
    await d.findElement(By.id('mat-reset')).click();
    await d.wait(async () => (await text('#master-stock')) === '162件', 8000);

    // ---- Algorithm choice ----
    await d.findElement(By.id('btn-sample')).click();
    await d.wait(until.elementLocated(By.css('#result .report .sheetcard')), 20000);
    await sleep(400);
    const compare = await js('return [...document.querySelectorAll("#compare tbody tr")].map(tr => [tr.dataset.algorithm, tr.children[1].textContent, tr.classList.contains("app-current")])');
    check('comparison lists four algorithms, auto is current and best', compare.length === 4 && compare[0][0] === 'auto' && compare[0][2] === true && compare[0][1] === '135枚' && compare.slice(1).every(c => parseInt(c[1]) >= 135 && !c[2]), JSON.stringify(compare));
    await shot('10_compare');
    await js('document.querySelector(\'#compare button[data-algorithm="bfd"]\').click()');
    await d.wait(async () => (await text('#result .sub')).includes('アルゴリズム BFD'), 10000);
    const bfdCount = await text('#tab-result-count');
    check('choosing an algorithm from the comparison reruns with it', (await js('return document.getElementById("set-algorithm").value')) === 'bfd' && bfdCount.startsWith(compare[2][1]) && (await js('return document.querySelector("#compare tr.app-current").dataset.algorithm')) === 'bfd', bfdCount);
    await js('const s = document.getElementById("set-algorithm"); s.value = "auto"; s.dispatchEvent(new Event("input", { bubbles: true }))');
    await d.wait(async () => (await text('#result .sub')).includes('アルゴリズム 自動'), 10000);
    check('back to automatic', (await text('#tab-result-count')) === '135枚 ・ 74.2%');

    // Panel table sorting
    await d.findElement(By.css('[data-tab="input"]')).click();
    await js('document.querySelector(\'#panel-table th[data-sort="width"]\').click()');
    const widths = await js('return [...document.querySelectorAll("#panel-rows tr")].map(tr => Number(tr.children[3].textContent))');
    check('panel table sorts by a column', widths.length === 66 && widths.every((w, i) => i === 0 || widths[i - 1] <= w), `${widths[0]} … ${widths[65]}`);

    // Stock size choice: fewer sheets instead of least waste
    await d.findElement(By.css('[data-tab="result"]')).click();
    const stockOptions = await js('return [...document.getElementById("set-stock-choice").options].map(o => o.value + ":" + o.textContent)');
    check('stock size choices offered', JSON.stringify(stockOptions) === JSON.stringify(['yield:歩留まり優先', 'pieces:枚数優先']), JSON.stringify(stockOptions));
    const setStockChoice = (v) => js('const s = document.getElementById("set-stock-choice"); s.value = arguments[0]; s.dispatchEvent(new Event("input", { bubbles: true }))', v);
    await setStockChoice('pieces');
    await d.wait(async () => (await text('#result .sub')).includes('鋼板の選び方 枚数優先'), 10000);
    const fewer = await js('return [...document.querySelectorAll("#result .cards .card b")].map(b => b.textContent)');
    check('fewest-sheets choice re-runs with fewer sheets', Number(fewer[1]) < 135 && fewer[2] === '477 / 477', JSON.stringify(fewer));
    check('stock size choice persisted', (await js('return JSON.parse(localStorage.getItem("cutopt.settings")).stock_choice')) === 'pieces');
    await setStockChoice('yield');
    await d.wait(async () => (await text('#result .sub')).includes('鋼板の選び方 歩留まり優先'), 10000);

    // Unused offcuts: table in the report, dashed outlines in the drawings, TSV button
    const offcutRows = await js('const h = [...document.querySelectorAll("#result h2")].find(h => h.textContent.startsWith("未使用の残材")); return h ? h.nextElementSibling.querySelectorAll("tbody tr").length : -1');
    check('unused offcuts are listed in the report', offcutRows > 0, `${offcutRows} rows`);
    check('offcuts are drawn on the sheets', (await js('return document.querySelectorAll("#result svg rect.offcut").length')) > 0);
    check('offcut TSV can be saved', (await js('return document.querySelector(\'#result-actions [data-export="offcuts"]\').textContent')) === '残材TSV');
    await sleep(200);
    await shot('09_offcuts');

    // Colour → material table
    await d.findElement(By.css('[data-tab="aliases"]')).click();
    await sleep(300);
    const builtinAliases = await js('return document.querySelectorAll("#alias-rows tr").length');
    check('alias table lists the built-in names', builtinAliases === 31 && (await text('#tab-aliases-count')) === '31件' && (await js('return [...document.querySelectorAll("#alias-rows tr")].some(tr => tr.querySelector(\'[data-key="alias"]\').value === "KWN-20" && tr.querySelector(\'[data-key="material"]\').value === "SECC")')), `${builtinAliases} rows`);
    check('alias reset disabled for built-in data', await js('return document.getElementById("alias-reset").disabled'));

    // A colour nobody knows is cut from the standard sheet ...
    await js('document.getElementById("paste-box").open = true; document.getElementById("paste").value = arguments[0]', '製造番号\tPI\tW\tH\t数量\t色\t板厚\n900001\t77131000\t892\t571\t4\tZZ-1\t0.5\n');
    await d.findElement(By.css('[data-tab="input"]')).click();
    await d.findElement(By.id('btn-paste')).click();
    await d.wait(async () => (await text('#input-name')) === '貼り付け入力', 10000);
    await d.findElement(By.id('btn-run')).click();
    await d.wait(until.elementLocated(By.css('#result .report .sheetcard')), 10000);
    const unknownColour = await js('return [...document.querySelectorAll("#result .sheetcard header strong")].map(e => e.textContent)');
    check('unknown colour falls back to the standard sheet', unknownColour.every(t => t.startsWith('ZZ-1 ')), JSON.stringify(unknownColour));

    // ... until the table says which material it is cut from.
    await d.findElement(By.css('[data-tab="aliases"]')).click();
    check('alias tab names the material without stock', (await text('#alias-needs')).includes('ZZ-1 t0.5'), (await text('#alias-needs')).replace(/\n/g, ' '));
    await d.findElement(By.id('alias-add')).click();
    const typeAlias = (key, value) => js('const i = document.querySelector("#alias-rows tr:last-child [data-key=" + JSON.stringify(arguments[0]) + "]"); i.value = arguments[1]; i.dispatchEvent(new Event("change", { bubbles: true }))', key, value);
    await typeAlias('alias', 'ZZ-1');
    await sleep(500);
    check('half-filled alias row is not saved yet', (await text('#alias-status')).includes('両方を入力') && (await text('#tab-aliases-count')) === '31件', await text('#alias-status'));
    await typeAlias('material', 'KW90');
    await d.wait(async () => (await text('#tab-aliases-count')) === '32件', 8000);
    await d.wait(async () => (await js('return [...document.querySelectorAll("#result .sheetcard header strong")].every(e => e.textContent.startsWith("KW90 "))')), 10000);
    const mapped = await js('return [...document.querySelectorAll("#result .sheetcard header strong")].map(e => e.textContent)');
    check('alias makes the colour use registered stock, and the result follows', mapped.length > 0 && mapped.every(t => t.startsWith('KW90 0.5X')), JSON.stringify(mapped));
    check('alias edits are kept on this PC', (await text('#alias-status')) === 'このPCに保存した対応表を使用中' && !(await js('return document.getElementById("alias-reset").disabled')), await text('#alias-status'));
    check('alias hint is gone once the material has stock', await js('return document.getElementById("alias-needs").hidden'));
    check('master panel says the colour table was edited', (await text('#master-source')) === '内蔵データ + このPCで編集した色と材質の対応表', await text('#master-source'));
    await shot('10_aliases');

    // A duplicate name is refused and nothing is stored.
    await d.findElement(By.id('alias-add')).click();
    await typeAlias('alias', 'ｚｚ-1');
    await typeAlias('material', 'SECC');
    await sleep(900);
    check('duplicate alias is rejected', (await js('return !document.getElementById("toast").hidden && document.getElementById("toast").classList.contains("app-error")')) && (await text('#toast')).includes('重複') && (await text('#tab-aliases-count')) === '32件', await text('#toast'));

    await d.findElement(By.id('alias-reset')).click();
    await d.wait(async () => (await text('#tab-aliases-count')) === '31件', 8000);
    await sleep(800);
    const afterReset = await js('return [...document.querySelectorAll("#result .sheetcard header strong")].map(e => e.textContent)');
    check('reset goes back to the built-in names', (await js('return document.querySelectorAll("#alias-rows tr").length')) === 31 && afterReset.every(t => t.startsWith('ZZ-1 ')) && (await js('return document.getElementById("alias-reset").disabled')), JSON.stringify(afterReset));

    // Master folder: a remembered folder is used on start and for the run.
    const master = path.join(work, 'master');
    fs.mkdirSync(master, { recursive: true });
    fs.writeFileSync(path.join(master, 'material_inventory.json'), JSON.stringify([
      { material_code: 'X1', material_type: 'KW90', thickness: 0.5, width: 1000, height: 2000 },
    ]));
    await js('localStorage.setItem("cutopt.masterFolder", arguments[0]); location.reload()', master);
    await sleep(1500);
    await d.wait(async () => !(await js('return document.body.classList.contains("app-loading")')), 15000);
    check('remembered master folder is loaded on start', (await text('#master-stock')) === '1件' && (await text('#master-pi')) === '219件' && (await text('#master-source')).includes('material_inventory.json'), await text('#master-source'));
    await d.findElement(By.id('btn-sample')).click();
    await d.wait(until.elementLocated(By.css('#result .report .sheetcard')), 20000);
    await sleep(500);
    const kw90 = await js('return [...document.querySelectorAll("#result .sheetcard header strong")].map(e => e.textContent).filter(t => t.startsWith("KW90"))');
    check('optimization uses the folder inventory', kw90.length > 0 && kw90.every(t => t === 'KW90 0.5X1000X2000'), JSON.stringify([...new Set(kw90)]));
    // The side panel scrolls; bring the button fully into view before clicking it.
    await js('document.getElementById("btn-master-reset").scrollIntoView({ block: "center" })');
    await sleep(200);
    await d.findElement(By.id('btn-master-reset')).click();
    await d.wait(async () => (await text('#master-stock')) === '162件', 8000);
    await sleep(1500);
    const back = await js('return [...document.querySelectorAll("#result .cards .card b")].map(b => b.textContent)');
    check('reset to built-in master re-runs', (await text('#master-source')) === '内蔵データ' && back[1] === '135' && (await js('return localStorage.getItem("cutopt.masterFolder")')) === null, JSON.stringify(back));
    await shot('08_final');

    console.log(failures === 0 ? 'ALL PASSED' : `${failures} FAILED`);
  } catch (e) {
    console.log('EXCEPTION', e.message);
    try { await shot('99_exception'); } catch {}
    failures++;
  } finally {
    await d.quit();
  }
  process.exit(failures ? 1 : 0);
})();
