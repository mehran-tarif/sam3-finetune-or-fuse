"""Build annotate_irf.html (80 tiles, pre-mask v3 embedded; progress kept in IndexedDB). PLAN 2026-12-19 13:40.
usage: python3 irf_build_tool.py   (any cwd)
"""
import base64
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
meta = json.load(open(os.path.join(HERE, "irf_meta.json")))["tiles"]


def b64(p, mime):
    return f"data:{mime};base64," + base64.b64encode(open(os.path.join(HERE, p), "rb").read()).decode()


tiles = [{"id": m["id"], "date": m["date"], "img": b64(m["id"] + ".jpg", "image/jpeg"),
          "pre": b64(m["id"] + "_pre3.png", "image/png"), "th": b64(m["id"] + "_th.jpg", "image/jpeg")} for m in meta]

HTML = r"""<!DOCTYPE html>
<html lang="fa" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>IRF Ranunculus · برچسب‌زنی ۸۰ تکه</title>
<style>
:root{--bg:#0f1115;--panel:#171a21;--card:#1e222b;--line:#2a2f3a;--txt:#e7e9ee;--mut:#9aa3b2;--acc:#7c5cff;--acc2:#b07cff;--ok:#22c55e;--plant:#ff2bd6}
*{box-sizing:border-box}
body{margin:0;height:100vh;display:grid;grid-template-rows:56px 1fr 92px;grid-template-columns:1fr 330px;grid-template-areas:"top top" "main side" "strip side";
  background:var(--bg);color:var(--txt);font:14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Tahoma,sans-serif;overflow:hidden}
header{grid-area:top;display:flex;align-items:center;gap:14px;padding:0 18px;background:var(--panel);border-bottom:1px solid var(--line)}
header h1{font-size:15px;margin:0;font-weight:600}
header .sub{color:var(--mut);font-size:12px;direction:ltr}
.prog{flex:1;max-width:320px;height:8px;background:var(--card);border-radius:99px;overflow:hidden}
.prog>div{height:100%;width:0;background:linear-gradient(90deg,var(--acc),var(--acc2));transition:width .3s}
.chip{background:var(--card);border:1px solid var(--line);border-radius:99px;padding:4px 12px;font-size:12px;color:var(--mut);white-space:nowrap}
.chip b{color:var(--txt);font-variant-numeric:tabular-nums;direction:ltr;display:inline-block}
.chip.saved b{color:var(--ok)}
#main{grid-area:main;position:relative;overflow:auto;direction:ltr;background:radial-gradient(circle at 50% 40%,#161922,#0b0d11)}
#stack{position:relative;margin:24px auto;box-shadow:0 10px 40px rgba(0,0,0,.6);border-radius:6px;overflow:hidden;background:#fff}
#stack canvas{position:absolute;left:0;top:0}
#cdraw{cursor:none}
#main.pan #cdraw{cursor:grab}
aside{grid-area:side;background:var(--panel);border-right:1px solid var(--line);overflow:auto;padding:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px;margin-bottom:12px}
.card h3{margin:0 0 8px;font-size:12px;color:var(--mut);font-weight:600}
.seg{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.btn{appearance:none;border:1px solid var(--line);background:#252a35;color:var(--txt);border-radius:9px;padding:8px 10px;font:inherit;font-size:13px;cursor:pointer;
  display:flex;align-items:center;justify-content:space-between;gap:6px;transition:background .15s}
.btn:hover{background:#2c3240}
.btn.on{background:linear-gradient(135deg,var(--acc),var(--acc2));border-color:transparent;color:#fff}
.btn .k{font-size:11px;opacity:.75;border:1px solid currentColor;border-radius:5px;padding:0 5px;direction:ltr}
.row{display:flex;align-items:center;gap:8px;margin:6px 0}
.row label{flex:0 0 92px;color:var(--mut);font-size:12px}
input[type=range]{flex:1;accent-color:var(--acc)}
.val{min-width:28px;text-align:center;color:var(--mut);font-size:12px}
.primary{background:var(--ok);border-color:transparent;color:#05250f;font-weight:600;justify-content:center}
.primary:hover{background:#2bd667}
.donebtn{justify-content:center}
.donebtn.on{background:var(--ok);color:#05250f}
.def p{margin:4px 0;font-size:12.5px}
.dot{display:inline-block;width:10px;height:10px;border-radius:3px;margin-left:6px;vertical-align:middle}
.keys{display:grid;grid-template-columns:auto 1fr;gap:3px 10px;font-size:12px;color:var(--mut)}
.keys span:nth-child(odd){direction:ltr;text-align:left;color:var(--txt)}
#strip{grid-area:strip;display:flex;gap:8px;padding:8px 14px;overflow-x:auto;background:var(--panel);border-top:1px solid var(--line)}
.th{position:relative;flex:0 0 68px;height:68px;border-radius:9px;overflow:hidden;border:2px solid transparent;cursor:pointer;opacity:.7}
.th:hover{opacity:1}
.th.cur{border-color:var(--acc2);opacity:1}
.th img{width:100%;height:100%;object-fit:cover}
.th .n{position:absolute;bottom:2px;right:4px;font-size:11px;background:rgba(0,0,0,.65);padding:0 5px;border-radius:5px}
.th .ok{position:absolute;top:3px;left:4px;background:var(--ok);color:#05250f;border-radius:99px;width:18px;height:18px;display:none;align-items:center;justify-content:center;font-size:12px;font-weight:700}
.th.done .ok{display:flex}
.toast{position:fixed;bottom:104px;left:50%;transform:translateX(-50%);background:#252a35;border:1px solid var(--line);padding:8px 16px;border-radius:10px;opacity:0;transition:opacity .25s;pointer-events:none}
.toast.show{opacity:1}
.hint{font-size:11.5px;color:var(--mut);margin-top:6px}
#loading{position:fixed;inset:0;background:var(--bg);display:flex;align-items:center;justify-content:center;font-size:16px;z-index:9}
</style></head><body>
<div id="loading">در حال بارگذاری…</div>
<header>
  <h1>برچسب‌زنی · IRF Ranunculus</h1><span class="sub" id="tname"></span>
  <div class="prog"><div id="pbar"></div></div>
  <span class="chip">تمام‌شده <b id="donec">0/80</b></span>
  <span class="chip">زمان این تکه <b id="timer">0:00</b></span>
  <span class="chip">کل زمان <b id="ttotal">0:00</b></span>
  <span class="chip saved" id="savechip">ذخیره <b>✓</b></span>
</header>
<div id="main"><div id="stack"><canvas id="cimg"></canvas><canvas id="cmask"></canvas><canvas id="cdraw"></canvas></div></div>
<aside>
  <div class="card"><h3>ابزار</h3>
    <div class="seg">
      <button class="btn" id="t-brush" onclick="setTool('brush')">🖌️ قلمو <span class="k">B</span></button>
      <button class="btn" id="t-erase" onclick="setTool('erase')">🧽 پاک‌کن <span class="k">E</span></button>
      <button class="btn" id="t-ladd" onclick="setTool('ladd')">➕ کمند افزودن <span class="k">L</span></button>
      <button class="btn" id="t-lerase" onclick="setTool('lerase')">➖ کمند پاک <span class="k">K</span></button>
    </div>
    <div class="hint">کلیک راست همیشه پاک می‌کند. کمند: دور ناحیه بکشید و رها کنید.</div>
    <div class="row"><label>اندازهٔ قلمو</label><input type="range" id="size" min="1" max="60" value="10"><span class="val" id="sizev">10</span></div>
  </div>
  <div class="card"><h3>نمایش</h3>
    <div class="seg">
      <button class="btn" id="v-fill" onclick="setView('fill')">ماسک روی تصویر <span class="k">1</span></button>
      <button class="btn" id="v-line" onclick="setView('line')">فقط مرز <span class="k">2</span></button>
      <button class="btn" id="v-mask" onclick="setView('mask')">فقط ماسک (بقیه سفید) <span class="k">3</span></button>
      <button class="btn" id="v-image" onclick="setView('image')">فقط تصویر، بی‌ماسک <span class="k">4</span></button>
    </div>
    <button class="btn" id="v-col" onclick="toggleColor()" style="width:100%;margin-top:6px">🎨 رنگ ماسک: بنفش / فیروزه‌ای (برای گل‌ها) <span class="k">C</span></button>
    <div class="hint">نگه داشتن <b>H</b>: لحظه‌ای بدون ماسک · <b>Space</b> + کشیدن: جابه‌جایی</div>
    <div class="row"><label>شفافیت ماسک</label><input type="range" id="alpha" min="0" max="100" value="45"><span class="val" id="alphav">45</span></div>
    <div class="seg">
      <button class="btn" onclick="zoomBy(1.25)">بزرگ‌تر <span class="k">+</span></button>
      <button class="btn" onclick="zoomBy(0.8)">کوچک‌تر <span class="k">−</span></button>
      <button class="btn" onclick="setZoom(fitZoom())">اندازهٔ صفحه <span class="k">0</span></button>
      <button class="btn" onclick="undo()">↶ برگشت <span class="k">Z</span></button>
    </div>
    <div class="hint" id="zv"></div>
  </div>
  <div class="card"><h3>این تکه</h3>
    <button class="btn donebtn" id="donebtn" onclick="toggleDone()" style="width:100%">✓ این تکه تمام شد <span class="k">Enter</span></button>
    <div class="seg" style="margin-top:6px">
      <button class="btn" onclick="go(1)">بعدی ← <span class="k">N</span></button>
      <button class="btn" onclick="go(-1)">→ قبلی <span class="k">P</span></button>
    </div>
    <button class="btn" onclick="nextUndone()" style="width:100%;margin-top:6px;justify-content:center">رفتن به اولین تکهٔ تمام‌نشده</button>
    <button class="btn" onclick="resetTile()" style="width:100%;margin-top:6px;justify-content:center;color:var(--mut)">بازگرداندن به ماسک پیشنهادی</button>
  </div>
  <div class="card"><button class="btn primary" onclick="exportAll()" style="width:100%">⬇ دانلود نتیجه (JSON)</button>
    <div class="hint">کار شما خودکار در همین مرورگر ذخیره می‌شود و با بستن صفحه از بین نمی‌رود. هر وقت خواستید (حتی وسط کار) دانلود کنید؛ آخر کار حتماً دانلود کنید.</div></div>
  <div class="card def"><h3>تعریف برچسب</h3>
    <p><span class="dot" style="background:var(--plant)"></span><b>گیاه:</b> همهٔ بخش‌های زندهٔ گیاه، رانونکولوس و علف هرز: برگ، ساقه، غنچه و <b>گل (قرمز و صورتی را دستی اضافه کنید)</b>، حتی در سایه.</p>
    <p><span class="dot" style="background:#555"></span><b>پس‌زمینه:</b> خاک، سنگ، بقایای خشک، چوب‌ها و برچسب‌ها، نشانگر ArUco، لولهٔ آبیاری، دستگاه، دیوارهٔ کرت.</p>
    <p class="hint">خطاهای آشکار را درست کنید؛ هالهٔ یکی‌دو پیکسلی لبه‌ها را رها کنید.</p></div>
  <div class="card"><h3>میان‌برها</h3><div class="keys">
    <span>B / E</span><span>قلمو / پاک‌کن</span><span>L / K</span><span>کمند افزودن / پاک</span><span>[ ]</span><span>اندازهٔ قلمو</span>
    <span>1 2 3 4</span><span>حالت‌های نمایش</span><span>H (نگه دار)</span><span>لحظه‌ای بدون ماسک</span><span>Z</span><span>برگشت</span><span>C</span><span>رنگ ماسک بنفش / فیروزه‌ای</span>
    <span>⌘/Ctrl + اسکرول</span><span>بزرگنمایی</span><span>Space + کشیدن</span><span>جابه‌جایی</span><span>Enter</span><span>تمام شد + بعدی</span><span>N / P</span><span>بعدی / قبلی</span></div></div>
</aside>
<div id="strip"></div>
<div class="toast" id="toast"></div>
<script>
const TILES = __TILES__;
const S = 1024, N = TILES.length, DBN = 'irf_annot_v2';
let cur = 0, tool = 'brush', view = 'fill', zoom = 1, peek = false, undoStack = [], col = [255, 43, 214];
const masks = new Array(N).fill(null), times = new Array(N).fill(0), done = new Array(N).fill(false);
let lastInput = 0, dirty = false, mouse = null, db = null, imgCache = {};
const $ = id => document.getElementById(id);
const cimg = $('cimg'), cmask = $('cmask'), cdraw = $('cdraw'), main = $('main');
for (const c of [cimg, cmask, cdraw]) { c.width = S; c.height = S; }
const gi = cimg.getContext('2d'), gm = cmask.getContext('2d'), gd = cdraw.getContext('2d');

function toast(t) { const e = $('toast'); e.textContent = t; e.classList.add('show'); clearTimeout(e._t); e._t = setTimeout(() => e.classList.remove('show'), 1400); }
function idb() { return new Promise((res, rej) => { const r = indexedDB.open(DBN, 1); r.onupgradeneeded = () => r.result.createObjectStore('t'); r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); }); }
function dbGet(k) { return new Promise(res => { const q = db.transaction('t').objectStore('t').get(k); q.onsuccess = () => res(q.result); q.onerror = () => res(undefined); }); }
function dbPut(k, v) { return new Promise(res => { const tx = db.transaction('t', 'readwrite'); tx.objectStore('t').put(v, k); tx.oncomplete = () => res(true); tx.onerror = () => res(false); }); }
function loadImg(src) { return new Promise(r => { const i = new Image(); i.onload = () => r(i); i.src = src; }); }
async function pngToMask(src) { const i = await loadImg(src); const c = document.createElement('canvas'); c.width = S; c.height = S; const g = c.getContext('2d'); g.drawImage(i, 0, 0);
  const d = g.getImageData(0, 0, S, S).data, m = new Uint8Array(S * S); for (let k = 0; k < S * S; k++) m[k] = d[4 * k] > 127 ? 1 : 0; return m; }
function maskToPng(m) { const c = document.createElement('canvas'); c.width = S; c.height = S; const g = c.getContext('2d'); const id = g.createImageData(S, S);
  for (let k = 0; k < S * S; k++) { const v = m[k] ? 255 : 0; id.data[4*k] = v; id.data[4*k+1] = v; id.data[4*k+2] = v; id.data[4*k+3] = 255; }
  g.putImageData(id, 0, 0); return c.toDataURL('image/png'); }
function fmt(ms) { const s = Math.round(ms / 1000), h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60); return (h ? h + ':' + String(m).padStart(2, '0') : m) + ':' + String(s % 60).padStart(2, '0'); }
async function getMask(i) { if (masks[i]) return masks[i]; const r = await dbGet(TILES[i].id); masks[i] = await pngToMask(r && r.mask ? r.mask : TILES[i].pre); return masks[i]; }
async function saveCur() { if (!masks[cur]) return; await dbPut(TILES[cur].id, { mask: maskToPng(masks[cur]), ms: times[cur], done: done[cur] });
  dirty = false; $('savechip').classList.add('saved'); $('savechip').querySelector('b').textContent = '✓'; }
async function saveMeta(i) { const r = (await dbGet(TILES[i].id)) || {}; r.ms = times[i]; r.done = done[i]; if (!r.mask && masks[i]) r.mask = maskToPng(masks[i]); await dbPut(TILES[i].id, r); }
function markDirty() { if (!dirty) { dirty = true; $('savechip').classList.remove('saved'); $('savechip').querySelector('b').textContent = '…'; } }

function buildStrip() { const st = $('strip'); TILES.forEach((t, i) => { const d = document.createElement('div'); d.className = 'th'; d.id = 'th' + i;
  d.innerHTML = `<img src="${t.th}"><span class="n">${i + 1}</span><span class="ok">✓</span>`; d.onclick = () => goto(i); st.appendChild(d); }); }
async function init() {
  try { db = await idb(); } catch (e) { db = null; }
  if (!db) { alert('ذخیرهٔ خودکار در این مرورگر کار نمی‌کند. لطفاً فایل را با Chrome باز کنید، یا هر چند تکه یک بار «دانلود نتیجه» را بزنید.');
    db = { transaction: () => { const st = { get: () => { const q = {}; setTimeout(() => { q.result = undefined; q.onsuccess && q.onsuccess(); }); return q; },
      put: () => {} }; const tx = { objectStore: () => st }; setTimeout(() => tx.oncomplete && tx.oncomplete()); return tx; } }; }
  for (let i = 0; i < N; i++) { const r = await dbGet(TILES[i].id); if (r) { times[i] = r.ms || 0; done[i] = !!r.done; } }
  buildStrip(); setTool('brush'); setView('fill'); setZoom(fitZoom());
  const first = done.indexOf(false); await show(first < 0 ? 0 : first); $('loading').style.display = 'none';
}
async function show(i) { cur = i; undoStack = []; if (!imgCache[i]) { imgCache = { [i]: await loadImg(TILES[i].img) }; }
  gi.clearRect(0, 0, S, S); gi.drawImage(imgCache[i], 0, 0); await getMask(i); redraw(0, 0, S, S);
  $('tname').textContent = `تکهٔ ${i + 1} از ${N} · ${TILES[i].id}`;
  document.querySelectorAll('.th').forEach((e, j) => { e.classList.toggle('cur', j === i); e.classList.toggle('done', done[j]); });
  $('th' + i).scrollIntoView({ block: 'nearest', inline: 'center' }); updDone(); updTimer(); }
async function goto(i) { if (i < 0 || i >= N) return; await saveCur(); await show(i); }
function go(d) { const j = cur + d; if (j >= N) { toast('این آخرین تکه است'); return; } goto(j); }
function nextUndone() { const j = done.findIndex((x, k) => !x && k !== cur); if (j < 0) toast('همهٔ تکه‌ها تمام شده‌اند 🎉'); else goto(j); }
function redraw(x0, y0, w, h) { x0 = Math.max(0, Math.floor(x0) - 1); y0 = Math.max(0, Math.floor(y0) - 1); w = Math.min(S - x0, Math.ceil(w) + 2); h = Math.min(S - y0, Math.ceil(h) + 2);
  if (w <= 0 || h <= 0 || !masks[cur]) return; const m = masks[cur], id = gm.createImageData(w, h);
  const a = Math.round(2.55 * $('alpha').value), mode = peek ? 'image' : view;
  if (mode !== 'image') for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const X = x + x0, Y = y + y0, p = Y * S + X, k = 4 * (y * w + x);
    if (mode === 'mask') { const v = m[p] ? 0 : 255; id.data[k] = v; id.data[k + 1] = v; id.data[k + 2] = v; id.data[k + 3] = 255; continue; }
    if (!m[p]) continue; let draw = true, aa = a;
    if (mode === 'line') { draw = X === 0 || Y === 0 || X === S - 1 || Y === S - 1 || !m[p - 1] || !m[p + 1] || !m[p - S] || !m[p + S]; aa = 255; }
    if (draw) { id.data[k] = col[0]; id.data[k + 1] = col[1]; id.data[k + 2] = col[2]; id.data[k + 3] = aa; } }
  gm.putImageData(id, x0, y0); }
function fitZoom() { return Math.max(0.2, Math.min((main.clientWidth - 48) / S, (main.clientHeight - 48) / S)); }
function setZoom(z) { zoom = Math.max(0.2, Math.min(8, z)); const st = $('stack'); st.style.width = S * zoom + 'px'; st.style.height = S * zoom + 'px';
  for (const c of [cimg, cmask, cdraw]) { c.style.width = S * zoom + 'px'; c.style.height = S * zoom + 'px'; }
  cmask.style.imageRendering = zoom > 2 ? 'pixelated' : 'auto'; $('zv').textContent = 'بزرگنمایی ' + zoom.toFixed(2) + '×'; drawCursor(); }
function zoomBy(f) { setZoom(zoom * f); }
function setTool(t) { tool = t; ['brush', 'erase', 'ladd', 'lerase'].forEach(b => $('t-' + b).classList.toggle('on', b === t)); drawCursor(); }
function toggleColor() { const cy = col[0] === 0; col = cy ? [255, 43, 214] : [0, 229, 255]; $('v-col').classList.toggle('on', !cy); redraw(0, 0, S, S); toast(cy ? 'رنگ ماسک: بنفش' : 'رنگ ماسک: فیروزه‌ای'); }
function setView(v) { view = v; ['fill', 'line', 'mask', 'image'].forEach(b => $('v-' + b).classList.toggle('on', b === v)); redraw(0, 0, S, S); }
function pushUndo() { undoStack.push(masks[cur].slice()); if (undoStack.length > 30) undoStack.shift(); }
function undo() { if (undoStack.length) { masks[cur] = undoStack.pop(); redraw(0, 0, S, S); markDirty(); toast('برگشت'); } }
async function resetTile() { if (!confirm('ماسک این تکه به پیشنهاد اولیه برگردد؟')) return; pushUndo(); masks[cur] = await pngToMask(TILES[cur].pre); redraw(0, 0, S, S); markDirty(); }
async function toggleDone() { done[cur] = !done[cur]; await saveCur(); document.querySelectorAll('.th')[cur].classList.toggle('done', done[cur]); updDone(); toast(done[cur] ? 'تمام شد ✓' : 'علامت برداشته شد'); }
function updDone() { const n = done.filter(x => x).length; $('donec').textContent = n + '/' + N; $('pbar').style.width = (100 * n / N) + '%'; $('donebtn').classList.toggle('on', done[cur]); }
function updTimer() { $('timer').textContent = fmt(times[cur]); $('ttotal').textContent = fmt(times.reduce((a, b) => a + b, 0)); }
setInterval(() => { if (Date.now() - lastInput < 30000 && !document.hidden) { times[cur] += 1000; updTimer(); } }, 1000);
setInterval(() => { if (dirty) saveCur(); else if (Date.now() - lastInput < 30000) saveMeta(cur); }, 5000);
window.addEventListener('beforeunload', () => { if (dirty) saveCur(); });

function pos(e) { const r = cdraw.getBoundingClientRect(); return [(e.clientX - r.left) / zoom, (e.clientY - r.top) / zoom]; }
let drawing = false, last = null, lasso = [], curVal = 1, curMode = 'brush', panning = false, spaceDown = false, panStart = null;
function drawCursor() { if (drawing && curMode === 'lasso') return; gd.clearRect(0, 0, S, S); if (!mouse || panning) return;
  const r = +$('size').value, er = tool === 'erase' || tool === 'lerase'; gd.lineWidth = 1.5 / zoom;
  if (tool === 'brush' || tool === 'erase') { gd.beginPath(); gd.arc(mouse[0], mouse[1], r, 0, 7); gd.strokeStyle = er ? '#ffb020' : '#00c2ff'; gd.stroke();
    gd.beginPath(); gd.arc(mouse[0], mouse[1], r + 1.5 / zoom, 0, 7); gd.strokeStyle = 'rgba(0,0,0,.6)'; gd.stroke(); }
  else { const L = 8 / zoom; gd.strokeStyle = er ? '#ffb020' : '#00c2ff'; gd.beginPath(); gd.moveTo(mouse[0] - L, mouse[1]); gd.lineTo(mouse[0] + L, mouse[1]);
    gd.moveTo(mouse[0], mouse[1] - L); gd.lineTo(mouse[0], mouse[1] + L); gd.stroke(); } }
function dab(x, y, v) { const r = +$('size').value, m = masks[cur];
  for (let yy = Math.floor(y - r); yy <= y + r; yy++) for (let xx = Math.floor(x - r); xx <= x + r; xx++)
    if (xx >= 0 && yy >= 0 && xx < S && yy < S && (xx - x) ** 2 + (yy - y) ** 2 <= r * r) m[yy * S + xx] = v;
  redraw(x - r, y - r, 2 * r + 1, 2 * r + 1); }
cdraw.addEventListener('contextmenu', e => e.preventDefault());
cdraw.addEventListener('pointerdown', e => { lastInput = Date.now(); if (!masks[cur]) return; cdraw.setPointerCapture(e.pointerId);
  if (spaceDown) { panning = true; panStart = [e.clientX, e.clientY, main.scrollLeft, main.scrollTop]; return; }
  drawing = true; pushUndo(); curMode = (tool === 'ladd' || tool === 'lerase') ? 'lasso' : 'brush';
  curVal = e.button === 2 ? 0 : (tool === 'brush' || tool === 'ladd') ? 1 : 0;
  const p = pos(e); last = p; if (curMode === 'brush') { dab(p[0], p[1], curVal); markDirty(); } else lasso = [p]; });
cdraw.addEventListener('pointermove', e => { lastInput = Date.now(); const p = pos(e); mouse = p;
  if (panning) { main.scrollLeft = panStart[2] - (e.clientX - panStart[0]); main.scrollTop = panStart[3] - (e.clientY - panStart[1]); return; }
  if (!drawing) { drawCursor(); return; }
  if (curMode === 'brush') { const dx = p[0] - last[0], dy = p[1] - last[1], n = Math.max(1, Math.ceil(Math.hypot(dx, dy) / 2));
    for (let i = 1; i <= n; i++) dab(last[0] + dx * i / n, last[1] + dy * i / n, curVal); last = p; drawCursor(); }
  else { lasso.push(p); gd.clearRect(0, 0, S, S); gd.setLineDash([6 / zoom, 4 / zoom]); gd.lineWidth = 2 / zoom; gd.strokeStyle = curVal ? '#00c2ff' : '#ffb020';
    gd.fillStyle = curVal ? 'rgba(0,194,255,.15)' : 'rgba(255,176,32,.15)'; gd.beginPath();
    lasso.forEach((q, i) => i ? gd.lineTo(q[0], q[1]) : gd.moveTo(q[0], q[1])); gd.closePath(); gd.fill(); gd.stroke(); gd.setLineDash([]); } });
cdraw.addEventListener('pointerup', e => { lastInput = Date.now(); if (panning) { panning = false; return; } if (!drawing) return; drawing = false;
  if (curMode === 'lasso' && lasso.length > 2) { const c = document.createElement('canvas'); c.width = S; c.height = S; const g = c.getContext('2d');
    g.beginPath(); lasso.forEach((q, i) => i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1])); g.closePath(); g.fill();
    const d = g.getImageData(0, 0, S, S).data, m = masks[cur]; for (let k = 0; k < S * S; k++) if (d[4 * k + 3] > 127) m[k] = curVal;
    redraw(0, 0, S, S); markDirty(); }
  lasso = []; drawCursor(); });
cdraw.addEventListener('pointerleave', () => { mouse = null; if (!drawing) drawCursor(); });
$('size').oninput = e => { $('sizev').textContent = e.target.value; drawCursor(); };
$('alpha').oninput = e => { $('alphav').textContent = e.target.value; redraw(0, 0, S, S); };
main.addEventListener('wheel', e => { if (e.ctrlKey || e.metaKey) { e.preventDefault(); zoomBy(e.deltaY < 0 ? 1.1 : 0.9); } }, { passive: false });
window.addEventListener('resize', () => setZoom(zoom));
window.addEventListener('keydown', e => { lastInput = Date.now(); const k = e.key.toLowerCase(), sz = $('size');
  if (k === ' ') { e.preventDefault(); if (!spaceDown) { spaceDown = true; main.classList.add('pan'); drawCursor(); } return; }
  if (k === 'h') { if (!peek) { peek = true; redraw(0, 0, S, S); } return; }
  if (e.metaKey || e.ctrlKey) { if (k === 'z') { e.preventDefault(); undo(); } return; }
  if (k === 'b') setTool('brush'); else if (k === 'e') setTool('erase'); else if (k === 'l') setTool('ladd'); else if (k === 'k') setTool('lerase');
  else if (k === '1') setView('fill'); else if (k === '2') setView('line'); else if (k === '3') setView('mask'); else if (k === '4') setView('image');
  else if (k === 'c') toggleColor(); else if (k === 'z') undo(); else if (k === 'n') go(1); else if (k === 'p') go(-1);
  else if (k === 'enter') { (async () => { if (!done[cur]) await toggleDone(); go(1); })(); }
  else if (k === '[') { sz.value = Math.max(1, +sz.value - 2); sz.oninput({ target: sz }); } else if (k === ']') { sz.value = Math.min(60, +sz.value + 2); sz.oninput({ target: sz }); }
  else if (k === '+' || k === '=') zoomBy(1.25); else if (k === '-') zoomBy(0.8); else if (k === '0') setZoom(fitZoom()); });
window.addEventListener('keyup', e => { const k = e.key.toLowerCase();
  if (k === ' ') { spaceDown = false; panning = false; main.classList.remove('pan'); drawCursor(); }
  if (k === 'h') { peek = false; redraw(0, 0, S, S); } });
async function exportAll() { toast('در حال آماده‌سازی فایل…'); await saveCur(); const tiles = [];
  for (let i = 0; i < N; i++) { const r = await dbGet(TILES[i].id); tiles.push({ id: TILES[i].id, active_seconds: Math.round(times[i] / 1000), done: done[i],
    mask_png: r && r.mask ? r.mask : (masks[i] ? maskToPng(masks[i]) : null) }); }
  const out = { protocol: 'PLAN_compag 2026-12-19 13:40 irf 80 tiles first 20 dates (14:05), pre-mask v3', exported: new Date().toISOString(), tiles };
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([JSON.stringify(out)], { type: 'application/json' }));
  a.download = 'irf_annotations_' + new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-') + '.json'; a.click(); toast('فایل دانلود شد'); }
init();
</script></body></html>
"""
open(os.path.join(HERE, "annotate_irf.html"), "w").write(HTML.replace("__TILES__", json.dumps(tiles)))
print("ok", os.path.getsize(os.path.join(HERE, "annotate_irf.html")) // 1024 // 1024, "MB")
