// Air temperature in front of the facades, floor by floor. Built with DOM calls only: file content never becomes markup.
import { fmt } from './colour.js';
const NS = 'http://www.w3.org/2000/svg', svg = (t, a = {}, text) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (text !== undefined) e.textContent = text; return e; };
const slot = id => ({ gap: 1, tower: 2, cool: 3 })[id] ?? 0;
export function drawChart(box, table, tip, series, shown, onFloor) {
  const n = Math.max(...series.map(s => s.list.at(-1).floor)), raw = Math.max(...series.flatMap(s => s.list.map(f => f.mean))), step = [.05, .1, .2, .25, .5, 1, 2, 5, 10].find(s => raw / s <= 4) || 20, hi = Math.max(step, Math.ceil(raw / step - .02) * step);
  const W = 296, H = 196, L = 28, R = 12, T = 18, B = 34, X = v => L + v / hi * (W - L - R), Y = f => H - B - (n > 1 ? (f - 1) / (n - 1) : .5) * (H - B - T), g = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': "Mean temperature excess in front of the facades for each floor" });
  for (let v = 0; v <= hi + 1e-9; v += step) g.append(svg('path', { class: 'grid', d: `M${X(v)} ${T - 4}V${H - B + 5}` }), svg('text', { x: X(v), y: H - 15, 'text-anchor': 'middle' }, String(+v.toFixed(2))));
  for (const f of new Set([1, Math.round((n + 1) / 2), n])) g.append(svg('text', { x: L - 8, y: Y(f) + 4, 'text-anchor': 'end' }, f));
  g.append(svg('text', { x: 0, y: 9 }, 'Floor'), svg('text', { x: W - R, y: H - 2, 'text-anchor': 'end' }, "mean T' (K)"));
  for (const s of series) { const c = `c${slot(s.id)}${shown.includes(s.id) ? '' : ' dim'}`; g.append(svg('path', { class: `line ${c}`, d: 'M' + s.list.map(f => `${X(f.mean).toFixed(1)} ${Y(f.floor).toFixed(1)}`).join('L') })); s.list.forEach(f => g.append(svg('circle', { class: `dot ${c}`, r: 2.6, cx: X(f.mean), cy: Y(f.floor) }))); }
  const hair = svg('path', { class: 'hair', d: '' }); g.append(hair); const near = e => { const r = g.getBoundingClientRect(), y = (e.clientY - r.top) / r.height * H; return Math.min(n, Math.max(1, Math.round(1 + (H - B - y) / (H - B - T) * (n - 1)))); };
  g.onpointermove = e => { const f = near(e); hair.setAttribute('d', `M${L} ${Y(f)}H${W - R}`); tip.replaceChildren(Object.assign(document.createElement('strong'), { textContent: `Floor ${f}` }), ...series.map(s => { const q = s.list.find(x => x.floor === f); return Object.assign(document.createElement('div'), { textContent: `${s.label}: ${q ? `${fmt(q.mean)} K` : 'no such floor'}` }); })); tip.hidden = false; const r = g.getBoundingClientRect(); tip.style.left = `${r.left - 190}px`; tip.style.top = `${e.clientY - 20}px`; };
  g.onpointerleave = () => { hair.setAttribute('d', ''); tip.hidden = true; }; g.onclick = e => onFloor(near(e)); box.replaceChildren(g);
  if (series.length > 1) { const k = document.createElement('div'); k.className = 'key'; for (const s of series) { const v = svg('svg', { viewBox: '0 0 18 8' }); v.append(svg('path', { class: `line c${slot(s.id)}`, d: 'M1 4H17' })); const l = document.createElement('span'); l.append(v, s.label); k.append(l); } box.append(k); }
  const row = (tag, cells) => { const r = document.createElement('tr'); cells.forEach((c, i) => r.append(Object.assign(document.createElement(i ? tag : 'th'), { textContent: c }))); return r; };
  table.replaceChildren(row('th', ['Floor', ...series.map(s => `${s.label} (K)`)]), ...Array.from({ length: n }, (_, i) => row('td', [i + 1, ...series.map(s => { const f = s.list.find(x => x.floor === i + 1); return f ? fmt(f.mean) : ''; })])));
}
