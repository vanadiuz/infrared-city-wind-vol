// Loads the web files of design/BUILD_BRIEF.md. Every file is checked against meta.json; a bad file is named, never drawn.
// Arrays are [z,y,x], row 0 south, column 0 west, NaN = solid.
import { niceTop } from './colour.js';
export const FAMILY = ['base', 'gap', 'tower', 'cool'];                       // variants that share one colour scale
export const familyOf = c => FAMILY.includes(c) ? FAMILY : [c];
const NAMES = { base: 'As built', gap: 'Gap', tower: 'Tower', cool: 'Greener ground' }, HIDDEN = ['base-mast'];       // base-mast is a run to measure noise, not a design
export const otherGrid = (a, b) => a !== b && [a, b].includes('tower');      // the tower was solved on another grid: patterns can be compared, single cells cannot
const cache = new Map();
class FileError extends Error {}
function get(url, kind = 'json') {
  if (!cache.has(url)) cache.set(url, (async () => {
    let r; try { r = await fetch(url); } catch { throw new FileError(`No answer from the server for ${url}. Is it still running?`); }
    if (!r.ok) throw new FileError(`File missing: ${url} (HTTP ${r.status})`);
    if (kind === 'bin') return new Float32Array(await cut4(r));
    try { return await r.json(); } catch { throw new FileError(`File is not valid JSON: ${url}`); }
  })().catch(e => { cache.delete(url); throw e; }));
  return cache.get(url);
}
async function cut4(r) { const b = await r.arrayBuffer(); return b.byteLength % 4 ? b.slice(0, b.byteLength - b.byteLength % 4) : b; }

let index;
export async function loadIndex() {
  const j = await get('/data/index.json'); if (!Array.isArray(j.cases) || !j.cases.length) throw new FileError('/data/index.json lists no case. Run the web export first.');
  return index = j.cases.filter(c => !HIDDEN.includes(c.id)).map(c => ({ ...c, label: NAMES[c.id] || c.label || c.id, directions: (c.directions || []).map(String).sort((a, b) => a - b) })).sort((a, b) => rank(a.id) - rank(b.id));
}
const rank = id => { const i = FAMILY.indexOf(id); return i < 0 ? 9 : i; };
export const caseInfo = id => index.find(c => c.id === id);

async function loadMeta(id, dir) {
  const url = `/data/${id}/${dir}/meta.json`, m = await get(url);
  for (const k of ['nx', 'ny', 'nz', 'cell']) if (!(m[k] > 0)) throw new FileError(`${url} has no valid "${k}"`);
  if (!Array.isArray(m.z) || m.z.length !== m.nz) throw new FileError(`${url}: "z" does not have ${m.nz} levels`);
  const dz = m.nz > 1 ? m.z[1] - m.z[0] : m.cell; if (m.z.some((z, k) => Math.abs(z - m.z[0] - k * dz) > .01)) throw new FileError(`${url}: levels are not evenly spaced, the viewer cannot draw them`);
  return { ...m, dz, z0: m.z[0] - dz / 2 };
}
async function loadField(id, dir, m, q) {
  const f = m.fields?.[q]; if (!f) return null;                       // not exported: normal for a case without heat
  const url = `/data/${id}/${dir}/${f.file}`, a = await get(url, 'bin'), n = m.nx * m.ny * m.nz;
  if (a.length !== n) throw new FileError(`Wrong size: ${url} has ${a.length} numbers, the grid needs ${n}`);
  return { ...f, data: a };
}
export async function loadCase(id, dir) {                             // one design and one wind direction
  const c = caseInfo(id); if (!c) throw new FileError(`There is no case "${id}" in /data/index.json`);
  if (!c.directions.includes(dir)) throw new FileError(`${c.label} was not computed for wind from ${dir}\u00b0`);
  const [site, m] = await Promise.all([get(`/data/${id}/buildings.json`), loadMeta(id, dir)]), D = { id, dir, label: c.label, site, m, fields: {}, bad: {}, floors: null, lines: null };
  await Promise.all(['speed', 'w', 'T'].map(async q => { try { D.fields[q] = await loadField(id, dir, m, q); } catch (e) { D.fields[q] = null; D.bad[q] = e.message; } }));
  if (c.has_heat && !m.fields?.T) D.bad.T = `The index promises a temperature field, but ${id}/${dir}/meta.json has no "T"`;
  const opt = async (name, on) => { if (on === false || (m.files && !m.files.includes(name))) return null; try { return await get(`/data/${id}/${dir}/${name}`); } catch (e) { return null; } };
  const [L, F] = await Promise.all([opt('lines.json'), D.fields.T ? opt('floors.json') : null]);
  D.lines = (L?.lines || []).slice(0, 140).filter(l => l.p?.length > 1 && l.p.length === l.s?.length);      // sorted by the API: the first ones are a fair sample
  D.floors = tidyFloors(F, m); return D;
}
function tidyFloors(F, m) {                                           // accepts a list or {floors:[...]}
  const a = Array.isArray(F) ? F : F?.floors; if (!Array.isArray(a)) return null; const num = (...v) => v.find(x => typeof x === 'number');
  const out = a.map((f, i) => ({ floor: num(f.floor, i + 1), z: num(f.z_m, f.z, (i + .5) * 3), mean: num(f.T_mean, f.mean, f.T), p90: num(f.T_p90, f.p90), cells: f.cells, level: f.level })).filter(f => Number.isFinite(f.mean));
  return out.length ? { list: out, provenance: kind(F.provenance?.T ?? F.provenance), note: F.note || F.method } : null;
}
export async function floorsOfFamily(id, dir) {
  const out = []; for (const c of familyOf(id)) { const i = caseInfo(c); if (!i?.has_heat || !i.directions.includes(dir)) continue; try { const D = await loadCase(c, dir); if (D.floors) out.push({ id: c, label: i.label, ...D.floors }); } catch { /* the design itself reports this when it is shown */ } }
  return out;
}

// One scale for all designs and all directions of a family: the 99.5th percentile, rounded up. In a comparison: both families.
const tops = new Map();
export async function scaleFor(q, ids) {
  const all = [...new Set(ids.flatMap(familyOf))].filter(caseInfo), key = q + all; if (tops.has(key)) return tops.get(key);
  let top = 0; for (const c of all) for (const d of caseInfo(c).directions) try {
    const f = await loadField(c, d, await loadMeta(c, d), q); if (!f) continue; const v = []; for (const x of f.data) if (x === x) v.push(Math.abs(x)); v.sort((a, b) => a - b); top = Math.max(top, v[Math.floor(v.length * .995)] || 0);
  } catch { /* a damaged file must not hide the good ones */ }
  const s = { top: niceTop(top), from: all.map(c => caseInfo(c).label) }; tops.set(key, s); return s;
}

export const at = (m, i, j, k) => (k * m.ny + j) * m.nx + i;
export function cellAt(m, x, y, z) { const i = Math.floor(x / m.cell), j = Math.floor(y / m.cell), k = Math.floor((z - m.z0) / m.dz); return i < 0 || j < 0 || k < 0 || i >= m.nx || j >= m.ny || k >= m.nz ? null : [i, j, k]; }
export function probe(D, x, y, z) {
  const c = cellAt(D.m, x, y, z); if (!c) return null; const n = at(D.m, ...c), v = q => { const a = D.fields[q]?.data[n]; return a === undefined || Number.isNaN(a) ? null : a; };
  return { cell: c, speed: v('speed'), w: v('w'), T: v('T'), solid: Number.isNaN((D.fields.speed || D.fields.w || D.fields.T)?.data[n]) };
}
const KINDS = ['real', 'model', 'mocked'];
export function kind(p) { const t = String(p ?? '').toLowerCase().split(/[(:]/)[0].trim(); return KINDS.includes(t) ? t : 'mocked'; }      // "real + design change" and unknown texts: the weakest input wins
export function siteLabel(D) { const s = D.site.meta || {}; return /synthetic|invented/i.test(s.source || '') ? 'mocked' : kind(s.provenance); }
export const invented = D => /synthetic|invented/i.test(D.site.meta?.source || '');
export async function heatStatus(id, dir) {                           // budget, Richardson number, K and stale flags come from the server
  try { const s = (await get('/api/status')).cases?.[id]; return s ? { stale: s.stale, why: s.stale_why || [], ...(s.heat?.[dir] || {}) } : null; } catch { return null; }
}
