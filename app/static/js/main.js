// Page state, controls and the frame loop. Every state has an address: ?case=gap&b=base&dir=270&q=T&mode=y&cut=26&view=south&lines=0
import * as THREE from '../vendor/three.module.js';
import { OrbitControls } from '../vendor/OrbitControls.js';
import { colour, FIELD, fmt, limits } from './colour.js';
import { caseInfo, floorsOfFamily, heatStatus, invented, kind, loadCase, loadIndex, otherGrid, probe, scaleFor, siteLabel } from './data.js';
import { Pane } from './pane.js';
import { drawChart } from './chart.js';
import { Demo } from './demo.js';
const $ = s => document.querySelector(s), el = (t, a = {}, ...kids) => { const e = Object.assign(document.createElement(t), a); e.append(...kids); return e; };
const query = new URLSearchParams(location.search), still = query.has('still') || matchMedia('(prefers-reduced-motion: reduce)').matches;
const MODES = { z: 'Level (map at one height)', y: 'Cut west to east', x: 'Cut south to north', floors: 'Facades by floor', volume: 'Volume' };
const MAIN = '140';                                                   // wind of the main hour, data/weather/choice.json; used if the address names no direction
const POINTS = ['north', 'north-east', 'east', 'south-east', 'south', 'south-west', 'west', 'north-west'], wind = d => `${POINTS[Math.round(d / 45) % 8]}, ${d}\u00b0`;
const S = { case: query.get('case'), b: query.get('b') || null, dir: query.get('dir'), q: query.get('q') in FIELD ? query.get('q') : 'T', mode: query.get('mode') in MODES ? query.get('mode') : query.has('mode') || query.has('q') || query.has('cut') ? 'z' : 'volume', cut: query.has('cut') ? +query.get('cut') : null, lines: query.get('lines') !== '0', view: query.get('view') || 'iso' };
const errors = []; addEventListener('error', e => errors.push(String(e.message))); addEventListener('unhandledrejection', e => errors.push(String(e.reason?.message || e.reason)));

const canvas = $('#gl'); let renderer; try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true }); } catch (e) { $('#message').textContent = 'This browser cannot draw in 3D (WebGL 2 is missing or switched off).'; $('#message').className = 'bad'; throw e; }
renderer.setClearColor(0xf4f3ef); renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.localClippingEnabled = true;
const camera = new THREE.PerspectiveCamera(34, 1, 5, 4000); camera.up.set(0, 0, 1); const controls = new OrbitControls(camera, canvas); controls.maxPolarAngle = Math.PI / 2 - .01; controls.minDistance = 40; controls.maxDistance = 1500;
const panes = [new Pane(), new Pane()], problems = [null, null]; let cases = [], scale = { top: 1, from: [] }, ready = false, done = -1, seq = 0;
const both = () => S.b ? [0, 1] : [0], main = () => panes[0].D || panes[1].D;

const VIEW = { iso: [-.62, -.95, .78, 2.05], top: [0, -.001, 1, 1.85], south: [-.16, -1, .3, 1.75], west: [-1, -.16, .3, 1.75] };
function look(name) {
  const [x, y, z, r] = VIEW[name] || VIEW.iso, l = Math.hypot(x, y, z), m = main()?.m, s = m ? m.nx * m.cell : 260, far = r * s * Math.max(1, 1.4 / camera.aspect), t = new THREE.Vector3(s / 2, s / 2, name === 'top' ? 0 : name === 'iso' || !VIEW[name] ? 12 : 40);
  controls.target.copy(t); camera.position.set(t.x + x / l * far, t.y + y / l * far, t.z + z / l * far); controls.update();
}
function orbit(deg) { const o = camera.position.clone().sub(controls.target).applyAxisAngle(new THREE.Vector3(0, 0, 1), deg * Math.PI / 180); camera.position.copy(controls.target).add(o); controls.update(); }

const count = m => ({ z: m.nz, y: m.ny, x: m.nx })[S.mode];
function topFloor() { let k = 0; for (const p of both()) { const D = panes[p].D, f = D && (D.fields.speed || D.fields.w || D.fields.T); if (!f) continue; const n = D.m.nx * D.m.ny; for (let i = f.data.length - 1; i >= 0; i--) if (Number.isNaN(f.data[i])) { k = Math.max(k, D.m.z[Math.floor(i / n)] + D.m.dz / 2); break; } } return Math.max(1, Math.floor(k / 3)); }
function range(m) { return S.mode === 'floors' ? [0, topFloor()] : S.mode === 'volume' ? [2, 80] : [0, count(m) - 1]; }
function startCut(m) {                                                // first position: ground level, or through the tallest building if that is near the middle
  if (S.mode === 'z' || S.mode === 'floors') return 0; if (S.mode === 'volume') return S.q === 'w' ? 15 : 12; let best = null, h = 0; const L = m.nx * m.cell;
  for (const b of both().flatMap(i => Object.values(panes[i].D?.site.buildings || {}))) { const c = b.coordinates, n = c.length / 3; let x = 0, y = 0, z = 0; for (let i = 0; i < c.length; i += 3) { x += c[i] / n; y += c[i + 1] / n; z = Math.max(z, c[i + 2]); } if (z > h && x > 0 && y > 0 && x < L && y < L) { h = z; best = { x, y }; } } const p = best ? best[S.mode] / L : .5; return Math.floor((p > .1 && p < .9 ? p : .5) * L / m.cell);
}

async function set(o) {
  const me = ++seq; ready = false; const mode = S.mode, q = S.q; Object.assign(S, o); if (S.b === '' || S.b === undefined) S.b = null; if ((S.mode !== mode || (S.mode === 'volume' && S.q !== q)) && !('cut' in o)) S.cut = null;
  const c = caseInfo(S.case); if (c && !c.directions.includes(S.dir) && !('dir' in o)) S.dir = firstDir(c);
  const got = await Promise.all([S.case, S.b].map(async id => { if (!id) return [null, null]; try { return [await loadCase(id, S.dir), null]; } catch (e) { return [null, e.message]; } })); if (me !== seq) return;      // a newer choice overtook this one
  const D = got.find(g => g[0])?.[0]; let hint = '';
  if (D && S.q === 'T' && got.every(([d]) => !d || (!d.fields.T && !d.bad.T))) { S.q = 'speed'; hint = 'No air temperature was computed for this design. Wind is shown instead.'; } if (S.mode === 'volume' && S.q === 'speed') { if (o.q === 'speed' || !D?.fields.T) { if (o.mode === 'volume') S.q = 'w'; else { S.mode = 'z'; S.cut = null; hint ||= 'The volume view shows warm air or vertical wind. Wind speed is shown on a level.'; } } else S.q = 'T'; }
  const sc = await scaleFor(S.q, [S.case, S.b].filter(Boolean)); if (me !== seq) return; scale = sc;
  got.forEach(([d, e], i) => { panes[i].setData(d); problems[i] = e || d?.bad[S.q] || (d && !d.fields[S.q] ? `${d.label} has no ${S.q === 'T' ? 'air temperature' : FIELD[S.q].name.toLowerCase()} field. Choose another field or design.` : null); });
  if (D) { const [a, b] = range(D.m); if (S.cut === null || !Number.isFinite(S.cut)) S.cut = startCut(D.m); S.cut = Math.round(Math.min(b, Math.max(a, S.cut))); }
  for (const i of both()) panes[i].draw(S, scale.top); $('#stage').classList.toggle('split', !!S.b); size();
  if (o.view) look(o.view); else if (D && 'mode' in o && S.mode !== mode && panes.some((p, i) => both().includes(i) && p.edgeOn(camera))) face();
  controlsNow(D); overlays(); legend(); address(); ready = true; side(me, D, hint);
}
const firstDir = c => c.directions.includes(MAIN) ? MAIN : c.directions.at(-1);
const face = () => look(S.mode === 'x' ? 'west' : 'south');
function address() { if (demo.on) return; const p = new URLSearchParams(); for (const k of ['case', 'b', 'dir', 'q', 'mode', 'cut']) if (S[k] !== null && S[k] !== undefined) p.set(k, S[k]); if (!S.lines) p.set('lines', 0); if (query.has('still')) p.set('still', ''); try { history.replaceState(null, '', `?${p}`); } catch { /* the browser limits the rate; the picture does not depend on it */ } }

function seg(box, name, items, cur, on) {                             // buttons are rebuilt only if the choices change, so the keyboard focus stays
  const old = [...box.querySelectorAll('input')], key = items.map(i => i.v + i.t).join(); if (box.dataset.key !== key) { box.dataset.key = key; box.replaceChildren(...items.map(i => { const r = el('input', { type: 'radio', name, value: i.v }); r.onchange = () => on(i.v); return el('label', {}, r, i.t); })); }
  box.querySelectorAll('input').forEach((r, k) => { r.checked = r.value === String(cur); r.disabled = !!items[k].off; r.parentElement.title = items[k].off || ''; }); return old;
}
function controlsNow(D) {
  const all = both().map(i => panes[i].D).filter(Boolean), any = q => all.some(d => d.fields[q] || d.bad[q]); $('#case').value = S.case; $('#b').value = S.b || ''; [...$('#b').options].forEach(o => { o.disabled = o.value === S.case; });
  seg($('#dirs .seg'), 'dir', (caseInfo(S.case)?.directions || []).map(d => ({ v: d, t: `${d}\u00b0` })), S.dir, v => set({ dir: v })); seg($('#fields .seg'), 'q', Object.entries(FIELD).map(([v, f]) => ({ v, t: f.name, off: D && !any(v) && 'Not computed for this design' })), S.q, v => set({ q: v }));
  seg($('#modes .seg'), 'mode', Object.entries(MODES).map(([v, t]) => ({ v, t })), S.mode, v => set({ mode: v })); $('#lines').checked = S.lines; $('#lines').disabled = !all.some(d => d.lines.length); $('#linesnote').textContent = all.length && !all.some(d => d.lines.length) ? 'not exported for this design' : '';
  const r = $('#cut'); r.disabled = !D; if (!D) return void ($('#cutlabel').textContent = ''); [r.min, r.max] = range(D.m); r.value = S.cut; $('#cutlabel').textContent = cutText(D.m); r.setAttribute('aria-valuetext', cutText(D.m));
}
function cutText(m) {
  const p = (S.cut + .5) * m.cell, top = scale.top, k = Math.floor(((S.cut - .5) * 3 - m.z0) / m.dz), a = m.z0 + k * m.dz;
  return { z: `${m.z[S.cut]} m above ground`, y: `${p} m from the south edge`, x: `${p} m from the west edge`, floors: S.cut ? `Floor ${S.cut}, air between ${a} and ${a + m.dz} m` : 'All floors (move to pick one)', volume: `Hidden: ${S.q === 'w' ? 'vertical wind' : 'air'} below ${fmt(S.cut / 100 * top)} ${FIELD[S.q].unit}` }[S.mode];
}
const tag = (name, k, title = '', more = '') => el('span', { className: `tag ${k}`, title }, `${name}: `, el('b', { textContent: k }), ...(more ? [el('i', { textContent: `, ${more}` })] : []));
const WIND = '3D solver, screening grade, treated as a snapshot', HEAT = 'if this moment held';
function overlays() {
  $('#pane1').hidden = $('#divider').hidden = !S.b;
  for (const i of [0, 1]) { const box = $(`#pane${i}`), D = panes[i].D, id = i ? S.b : S.case, card = box.querySelector('.card'); box.querySelector('h2').textContent = caseInfo(id)?.label || id || ''; card.hidden = !problems[i]; card.textContent = problems[i] ? `Cannot show this view.\n${problems[i]}` : '';
    const t = []; if (D) { if (invented(D)) t.push(el('span', { className: 'tag banner', textContent: 'Test case, not a real place' })); t.push(tag('Buildings', siteLabel(D), D.site.meta?.provenance || D.site.meta?.source || '')); if (id === 'cool') t.push(tag('Ground', 'mocked', 'Buildings and wind of the block as built. Only the heat from the ground of one courtyard and part of the square is lower, by our assumption.')); const w = D.m.fields?.speed || D.m.fields?.w; if (w) t.push(tag('Wind', kind(w.provenance), `${WIND}. Not validated.`, S.b ? 'snapshot, screening grade' : WIND)); if (D.fields.T) t.push(tag("T'", kind(D.m.fields.T.provenance), 'Air temperature above the inflow: the steady answer to one frozen wind field. Not an average and not a forecast.', HEAT)); } box.querySelector('.tags').replaceChildren(...t); }
  $('#compass figcaption').textContent = S.dir ? `Wind from ${wind(+S.dir)}` : ''; $('#arrow').setAttribute('transform', `rotate(${S.dir || 0})`);
}
function legend() {
  const [lo, hi] = limits(S.q, scale.top), s = Array.from({ length: 13 }, (_, i) => `rgb(${colour(S.q, lo + (hi - lo) * i / 12, scale.top)}) ${100 * i / 12}%`), n = v => fmt(v, 2).replace(/\.?0+$/, '');
  $('#legend figcaption').textContent = `${FIELD[S.q].long} (${FIELD[S.q].unit})`; $('#ramp').style.background = `linear-gradient(90deg, ${s})`; $('#ticks').replaceChildren(...[lo, (lo + hi) / 2, hi].map((v, i) => el('span', { textContent: i === 2 ? `${n(v)} or more` : i === 0 && S.q === 'w' ? `${n(v)} or less` : n(v) })));
  $('#solidkey').hidden = !['x', 'y', 'z'].includes(S.mode); $('#scalenote').textContent = `${scale.from.length > 1 ? `One scale for ${scale.from.join(', ')}` : 'One scale'}, all wind directions.${S.mode === 'floors' ? ' Wall colour = air cell in front of the wall.' : S.mode === 'volume' ? ' Colours mix along the line of sight.' : S.b && otherGrid(S.case, S.b) ? ' The tower was solved on another grid: compare patterns, not single cells.' : S.lines && (S.mode === 'x' || S.mode === 'y') && main()?.lines.length ? ' Streamlines: up to 20 m in front of the cut.' : ''}`; $('#legend').hidden = !both().some(i => panes[i].D?.fields[S.q]);
}
function note(D, hint, stale) {
  const other = D ? Object.entries(D.bad).filter(([q]) => q !== S.q).map(([, e]) => e) : [], text = [...new Set([...other, hint, ...(stale ? ['This export is older than its input files. Run app/app.sh export.'] : [])])].filter(Boolean).map(t => /[.?]$/.test(t) ? t : `${t}.`).join(' '), m = $('#message');
  m.hidden = !text; m.textContent = text; m.className = other.length || stale ? 'bad' : '';
}
async function side(me, D, hint) {                                    // the slower part of the panel: chart, heat numbers, messages
  note(D, hint, false); const stat = D ? await heatStatus(D.id, D.dir) : null, series = D?.fields.T ? await floorsOfFamily(D.id, D.dir) : [], own = series.find(s => s.id === D.id); if (me !== seq) return;
  note(D, hint, stat?.stale);
  $('#profile').hidden = !own; if (own) {                             // never the chart of another design under this one's name
    $('#floortag').replaceChildren(tag("T'", own.provenance)); drawChart($('#chart'), $('#table'), $('#tipc'), series, [S.case, S.b], f => set({ mode: 'floors', cut: f })); $('#floornote').textContent = 'Floors of 3 m, cells of 5 m: neighbouring floors can share one cell and then have the same value. Click a floor to see it.'; }
  const rows = []; if (D) { rows.push(['Wind at 10 m', `${fmt(D.m.u_ref, 1)} m/s`], ['Cell size', `${D.m.cell} m`]); if (D.fields.T) { const num = (v, d) => typeof v === 'number' ? fmt(v, d) : 'not stated'; const bulk = stat?.richardson_bulk, ri = stat?.richardson ?? bulk?.Ri, slow = stat?.richardson_slow_quarter?.Ri, pocket = stat?.richardson_pocket; rows.push(['Heat out / heat in', num(stat?.budget, 3)], ['Mixing coefficient K', typeof stat?.K === 'number' ? `${stat.K} m\u00b2/s` : 'not stated'], ['Bulk Richardson number', num(ri, 2)]); if (bulk?.H_m) rows.push(['\u2003from', `${fmt(bulk.dT_K)} K, ${fmt(bulk.H_m, 0)} m, ${fmt(bulk.U_ms, 1)} m/s`]); if (slow) rows.push(['\u2003slowest quarter of the air', num(slow, slow < 1 ? 2 : 0)]); if (typeof pocket?.Ri === 'number') rows.push(['\u2003warmest 20 m patch of air', num(pocket.Ri, pocket.Ri < 1 ? 2 : 1)], ['\u2003from', `${fmt(pocket.dT_K)} K, ${fmt(pocket.H_m, 0)} m, ${fmt(pocket.U_ms, 1)} m/s`]); rows.push(['Buoyancy', 'not included'], ['Meaning of T\'', 'the steady answer to one frozen wind, not an average']); if (ri > .1 || slow > .1 || pocket?.Ri > .1) rows.push(['Caution', 'the Richardson number is not small everywhere: there, warm air would also move the wind']); } }
  $('#facts dl').replaceChildren(...rows.flatMap(([a, b]) => [el('dt', { textContent: a }), el('dd', { textContent: b })])); done = me;
}

// pointer: the same place in both designs, except next to the tower, which has another solver grid
const ray = new THREE.Raycaster();
function tipFill(t, D, p, h, x, y) {
  t.hidden = !p; if (!p) return; const v = (n, a, u) => el('div', { className: 'tipv' }, el('span', { textContent: n }), el('b', { textContent: `${fmt(a)} ${u}` })), rows = p.solid ? [el('div', { textContent: 'Inside a building' })] : [['T', "T'", 'K'], ['speed', 'Speed', 'm/s'], ['w', 'w (up +)', 'm/s']].filter(([q]) => p[q] !== null).map(([q, n, u]) => v(n, p[q], u));
  t.replaceChildren(...(S.b ? [el('strong', { textContent: D.label })] : []), ...rows, el('div', { className: 'tipp', textContent: `x ${h.x.toFixed(0)}, y ${h.y.toFixed(0)}, z ${h.z.toFixed(0)} m` })); t.style.left = `${Math.min(x + 14, innerWidth - 190)}px`; t.style.top = `${Math.min(y + 14, innerHeight - 120)}px`;
}
const hideTips = () => { $('#tip').hidden = $('#tip2').hidden = true; };
canvas.onpointermove = e => {
  if (e.buttons || !ready) return hideTips(); const r = canvas.getBoundingClientRect(), W = S.b ? r.width / 2 : r.width, x = e.clientX - r.left, i = S.b && x >= W ? 1 : 0; ray.setFromCamera(new THREE.Vector2((x - i * W) / W * 2 - 1, 1 - (e.clientY - r.top) / r.height * 2), camera);
  const h = panes[i].hit(ray) || panes[1 - i].hit(ray); if (!h) return hideTips(); for (const k of [0, 1]) { const D = both().includes(k) && !(k !== i && otherGrid(S.case, S.b)) && panes[k].D; tipFill($(k ? '#tip2' : '#tip'), D, D && probe(D, h.x, h.y, h.z), h, e.clientX + (k - i) * W, e.clientY); }
};
canvas.onpointerleave = hideTips; canvas.addEventListener('pointerdown', hideTips);

function size() { const w = canvas.clientWidth, h = canvas.clientHeight, q = renderer.getPixelRatio(); if (canvas.width !== Math.floor(w * q) || canvas.height !== Math.floor(h * q)) renderer.setSize(w, h, false); const a = (S.b ? w / 2 : w) / h; if (Math.abs(a - camera.aspect) > 1e-4) { camera.aspect = a; camera.updateProjectionMatrix(); } }
let last = 0;
function frame(ms) {
  const dt = Math.min(.25, (ms - last) / 1000); last = ms; size(); demo.tick(dt); camera.updateMatrixWorld(); const w = canvas.clientWidth, h = canvas.clientHeight, W = S.b ? w / 2 : w; renderer.setScissorTest(false); renderer.clear();
  for (const i of both()) { if (S.lines && !still) panes[i].move(ms / 1000); if (panes[i].D) panes[i].render(renderer, camera, [i * W, 0, W, h], renderer.getPixelRatio()); }
  const f = camera.getWorldDirection(new THREE.Vector3()), up = Math.hypot(f.x, f.y) < 1e-2 ? new THREE.Vector3(0, 1, 0).applyQuaternion(camera.quaternion) : f, a = Math.atan2(up.x, up.y) * 180 / Math.PI; $('#rose').setAttribute('transform', `rotate(${-a})`); $('#north').setAttribute('transform', `rotate(${a} 0 -43) translate(0 -4)`); $('#edgeon').hidden = !both().some(i => panes[i].edgeOn(camera));
}
const screen = (x, y, z, i = 0) => { camera.updateMatrixWorld(); const v = new THREE.Vector3(x, y, z).project(camera), W = canvas.clientWidth / (S.b ? 2 : 1); return [(v.x + 1) / 2 * W + i * W, (1 - v.y) / 2 * canvas.clientHeight]; };
// helpers for app/smoke.mjs. `pixel` reads what is really on the canvas
function pixel(px, py) { const q = renderer.getPixelRatio(), b = new Uint8Array(4), gl = renderer.getContext(); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.readPixels(Math.floor(px * q), canvas.height - 1 - Math.floor(py * q), 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, b); return [...b.slice(0, 3)]; }
const app = { state: S, set, look, orbit, still, get cases() { return cases; }, grid: () => main()?.m }, demo = new Demo(app);
window.heatvol = { get ready() { return ready; }, get settled() { return ready && done === seq; }, errors, state: S, set, look, demo, screen, pixel, get scale() { return scale; }, grid: () => main()?.m, probe: (x, y, z, i = 0) => panes[i].D && probe(panes[i].D, x, y, z), want: (x, y, z, i = 0) => panes[i].want(x, y, z), roof: (x, y, i = 0) => panes[i].roof(x, y), problems, frames: () => renderer.info.render.frame };

$('#case').onchange = e => set({ case: e.target.value, ...(e.target.value === S.b ? { b: null } : {}) }); $('#b').onchange = e => set({ b: e.target.value || null }); $('#cut').oninput = e => set({ cut: +e.target.value }); $('#lines').onchange = e => set({ lines: e.target.checked });
document.querySelectorAll('[data-view]').forEach(b => b.onclick = () => look(b.dataset.view)); $('#edgeon button').onclick = face; $('#start').onclick = () => demo.start();
try {
  cases = await loadIndex(); if (S.case && !caseInfo(S.case)) { errors.push(`unknown case ${S.case}`); $('#message').textContent = `There is no case "${S.case}".`; S.case = null; } S.case ||= cases[0].id; S.dir ||= firstDir(caseInfo(S.case));
  $('#case').append(...cases.map(c => el('option', { value: c.id, textContent: c.label }))); $('#b').append(el('option', { value: '', textContent: 'nothing' }), ...cases.map(c => el('option', { value: c.id, textContent: c.label }))); if (cases.length < 2) $('#b').disabled = true;
  await set({ ...S, view: S.view }); if (query.has('demo')) demo.start(+query.get('demo') || 0);
} catch (e) { const m = $('#message'); m.hidden = false; m.className = 'bad'; m.textContent = `Cannot start. ${e.message}`; errors.push(e.message); }
renderer.setAnimationLoop(frame);
