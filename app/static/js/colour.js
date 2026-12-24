// The three colour scales. One hue for amount, two hues with grey in the middle for sign. Same as design/C/08, section 3.
const hex = l => l.map(h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)));
export const RAMP = {
  speed: hex(['#e6f1fe', '#b9d8fb', '#83baf4', '#4c9aee', '#2370cd', '#1757ac', '#0e3d7e']),
  T: hex(['#fff0e4', '#fdd3b8', '#fbb088', '#f47230', '#cf5317', '#9f3b0d', '#6b2606']),
  w: hex(['#1757ac', '#338ced', '#9dc8f7', '#efefef', '#f5aaaa', '#e25556', '#a32526']),
};
export const SOLID = [112, 116, 122];                                 // buildings inside a cut: a grey that no scale contains
export const FIELD = {
  T: { name: "Warm air, T'", long: "Air temperature above the inflow, T'", unit: 'K' },
  speed: { name: 'Wind speed', long: 'Wind speed', unit: 'm/s' },
  w: { name: 'Vertical wind', long: 'Vertical wind w: blue sinks, red rises', unit: 'm/s' },
};
export const limits = (q, top) => q === 'w' ? [-top, top] : [0, top]; // always symmetric for w, so that grey means "no vertical wind"
export function colour(q, v, top) {                                   // value -> [r,g,b], 0 to 255; the ends are clamped
  const r = RAMP[q], [lo, hi] = limits(q, top), t = Math.min(1, Math.max(0, (v - lo) / (hi - lo))) * (r.length - 1), i = Math.min(r.length - 2, Math.floor(t));
  return r[i].map((a, k) => Math.round(a + (r[i + 1][k] - a) * (t - i)));
}
export function niceTop(v) {                                          // round the end of the scale up to a readable number
  if (!(v > 0)) return 1; const p = 10 ** Math.floor(Math.log10(v)); return +([1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find(s => s * p >= v * .999) * p).toPrecision(3);
}
export const fmt = (v, d = 2) => (Object.is(+v.toFixed(d), -0) ? 0 : v).toFixed(d).replace('-', '\u2212');
