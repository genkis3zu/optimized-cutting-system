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
    check('summary cards', cards[2] === '473 / 473' && cards[3] === '0', JSON.stringify(cards));
    check('tab counts', (await text('#tab-input-count')) === '65行' && /枚 ・ \d+\.\d%/.test(await text('#tab-result-count')), `${await text('#tab-input-count')} | ${await text('#tab-result-count')}`);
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
    check('no default sheet → unstocked materials unplaced', unplaced[3] === '223', JSON.stringify(unplaced));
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
    check('input table rows', (await js('return document.querySelectorAll("#panel-rows tr").length')) === 65);
    check('skipped row warning', (await text('#input-warnings')).includes('45行目'), (await text('#input-warnings')).replace(/\n/g, ' '));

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
    check('dropped Shift_JIS file decoded', (await js('return document.querySelectorAll("#panel-rows tr").length')) === 65 && (await text('#panel-rows tr td:nth-child(2)')) === 'LUXﾊﾟﾈﾙ', await text('#input-summary'));

    // Bad input
    await js('document.getElementById("paste-box").open = true; document.getElementById("paste").value = "name,material\\nfoo,SGCC\\n"');
    await d.findElement(By.id('btn-paste')).click();
    await sleep(800);
    check('bad input shows an error, keeps the old input', (await js('return !document.getElementById("toast").hidden && document.getElementById("toast").classList.contains("app-error")')) && (await text('#input-name')) === '現場データ.tsv', await text('#toast'));
    await shot('07_error');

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
    await d.findElement(By.id('btn-master-reset')).click();
    await d.wait(async () => (await text('#master-stock')) === '162件', 8000);
    await sleep(1500);
    const back = await js('return [...document.querySelectorAll("#result .cards .card b")].map(b => b.textContent)');
    check('reset to built-in master re-runs', (await text('#master-source')) === '内蔵データ' && back[1] === '134' && (await js('return localStorage.getItem("cutopt.masterFolder")')) === null, JSON.stringify(back));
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
