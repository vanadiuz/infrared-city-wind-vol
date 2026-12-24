// One design in 3D. World axes are the tile frame: x east, y north, z up, metres. No axis is turned or flipped anywhere.
import * as THREE from '../vendor/three.module.js';
import { colour, RAMP, SOLID } from './colour.js';
import { at, probe } from './data.js';
const RGB = THREE.SRGBColorSpace, NORMAL = { x: 0, y: 1, z: 2 };
const drop = g => { for (const o of [...g.children]) { g.remove(o); o.geometry?.dispose(); if (o.material) { o.material.map?.dispose(); o.material.uniforms?.field?.value?.dispose(); o.material.dispose(); } } };

const VERT = `out vec3 P; void main() { P = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
// Ray march, front to back. The field texture holds (value, 1) in air and (0, 0) in solids, so red/green is a mean over air only.
const FRAG = `precision highp float; precision highp sampler3D; in vec3 P; out vec4 colour;
uniform sampler3D field; uniform sampler2D depth; uniform vec3 lo, hi, eye; uniform vec2 screen, origin; uniform mat4 unproject; uniform vec3 ramp[7]; uniform float top, level; uniform bool sign2;
vec3 paint(float t) { float a = clamp(t, 0.0, 1.0) * 6.0; int i = int(min(a, 5.0)); return mix(ramp[i], ramp[i + 1], a - float(i)); }
void main() {
  vec3 d = normalize(P - eye), inv = 1.0 / d, a = (lo - eye) * inv, b = (hi - eye) * inv, n = min(a, b), f = max(a, b);
  float t0 = max(max(max(n.x, n.y), n.z), 0.0), t1 = min(min(f.x, f.y), f.z);
  vec2 uv = (gl_FragCoord.xy - origin) / screen; vec4 q = unproject * vec4(vec3(uv, texture(depth, uv).r) * 2.0 - 1.0, 1.0); t1 = min(t1, distance(q.xyz / q.w, eye));
  float h = 2.5, j = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))); vec4 sum = vec4(0.0);
  for (float t = t0 + h * j; t < t1 && sum.a < 0.97; t += h) {
    vec2 s = texture(field, (eye + d * t - lo) / (hi - lo)).rg; if (s.g < 0.3) continue; float v = s.r / s.g / top, m = abs(v);
    float o = smoothstep(level, level + 0.35, m) * 0.085 * h * (0.35 + 0.65 * min(m, 1.0)); if (o <= 0.0) continue;
    vec3 c = paint(sign2 ? v * 0.5 + 0.5 : v); sum += vec4(c * o, o) * (1.0 - sum.a);
  }
  if (sum.a < 0.004) discard; colour = vec4(sum.rgb / sum.a, sum.a);
}`;

export class Pane {
  constructor() {
    const s = this.scene = new THREE.Scene(); s.add(new THREE.HemisphereLight(0xffffff, 0xb4b1a8, 2.3)); const sun = new THREE.DirectionalLight(0xffffff, 1.5); sun.position.set(-150, -260, 300); s.add(sun);
    this.site = new THREE.Group(); this.cut = new THREE.Group(); this.flow = new THREE.Group(); s.add(this.site, this.cut, this.flow);
    this.section = new THREE.Plane(); this.near = new THREE.Plane(); this.below = new THREE.Plane(new THREE.Vector3(0, 0, -1), 0); this.above = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0); this.D = null; this.plane = null;
  }
  setData(D) { if (this.D === D) return; this.D = D; drop(this.site); drop(this.flow); drop(this.cut); this.plane = null; if (D) { this.drawSite(); this.drawLines(); } }
  get size() { const m = this.D.m; return [m.nx * m.cell, m.ny * m.cell, m.z0 + m.nz * m.dz]; }

  drawSite() {
    const [W, H] = this.size, list = Object.values(this.D.site.buildings || {});
    const outside = m => { const b = [1e9, 1e9, -1e9, -1e9], c = m.coordinates; for (let i = 0; i < c.length; i += 3) { b[0] = Math.min(b[0], c[i]); b[1] = Math.min(b[1], c[i + 1]); b[2] = Math.max(b[2], c[i]); b[3] = Math.max(b[3], c[i + 1]); } return b[2] <= 0 || b[3] <= 0 || b[0] >= W || b[1] >= H; };          // a house on the edge belongs to the grid, otherwise it would cover the cut
    const m = this.D.m, f = this.D.fields.speed || this.D.fields.w || this.D.fields.T, foot = new Uint8Array(m.nx * m.ny * 4);          // footprints on the ground: they stay visible when a cut opens the model
    for (let i = 0; i < m.nx * m.ny; i++) foot.set(f && Number.isNaN(f.data[i]) ? [198, 196, 189, 255] : [233, 232, 227, 255], 4 * i);
    const map = new THREE.DataTexture(foot, m.nx, m.ny); map.colorSpace = RGB; map.needsUpdate = true; const ground = new THREE.Mesh(new THREE.PlaneGeometry(W, H), new THREE.MeshBasicMaterial({ map })); ground.position.set(W / 2, H / 2, -.4); this.site.add(ground);
    const rim = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints([[0, 0], [W, 0], [W, H], [0, H]].map(p => new THREE.Vector3(...p, -.2))), new THREE.LineBasicMaterial({ color: 0xa9a79f })); this.site.add(rim);
    const join = ms => {                                              // many houses, one draw call
      const parts = ms.map(m => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(m.coordinates, 3)); g.setIndex(m.indices); const f = g.toNonIndexed(); f.computeVertexNormals(); g.dispose(); return f; });
      const all = k => { const n = parts.reduce((a, g) => a + g.attributes[k].array.length, 0), o = new Float32Array(n); let p = 0; for (const g of parts) { o.set(g.attributes[k].array, p); p += g.attributes[k].array.length; } return new THREE.BufferAttribute(o, 3); };
      const g = new THREE.BufferGeometry(); g.setAttribute('position', all('position')); g.setAttribute('normal', all('normal')); return [g, parts];
    };
    const mat = o => new THREE.MeshLambertMaterial({ side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1, ...o });
    const [gi, parts] = join(list.filter(m => !outside(m))), [go] = join(list.filter(outside));
    this.solid = new THREE.Mesh(gi, mat({ color: 0xd3d1ca })); this.context = new THREE.Mesh(go, mat({ color: 0xeeede9 }));
    this.few = parts.length <= 12; const pts = []; for (const p of parts) { const e = new THREE.EdgesGeometry(p, 25); for (const v of e.attributes.position.array) pts.push(v); e.dispose(); }
    const eg = new THREE.BufferGeometry(); eg.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3)); this.edges = new THREE.LineSegments(eg, new THREE.LineBasicMaterial({ color: 0x77756d, transparent: true, opacity: .8 }));
    this.ghostEdges = new THREE.LineSegments(eg, new THREE.LineBasicMaterial({ color: 0x77756d, transparent: true, opacity: .3 }));       // above a level cut only the edges, and only for a few houses: walls or many edges would change the colours of the data
    this.site.add(this.context, this.solid, this.edges, this.ghostEdges);
  }
  drawLines() {
    this.tracks = this.D.lines; if (!this.tracks.length) return; const pos = [], col = [], c = new THREE.Color(), top = Math.max(1e-6, ...this.tracks.map(l => l.s.reduce((a, b) => Math.max(a, b), 0)));
    for (const l of this.tracks) for (let i = 1; i < l.p.length; i++) for (const k of [i - 1, i]) { pos.push(...l.p[k]); const r = colour('speed', top * (.45 + .55 * l.s[k] / top), top); c.setRGB(r[0] / 255, r[1] / 255, r[2] / 255, RGB); col.push(c.r, c.g, c.b); }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3)); this.flow.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: .6 })));
    const h = new THREE.BufferGeometry(); h.setAttribute('position', new THREE.BufferAttribute(new Float32Array(this.tracks.length * 3), 3)); this.heads = new THREE.Points(h, new THREE.PointsMaterial({ color: 0x0e3d7e, size: 3.4 })); this.heads.frustumCulled = false; this.flow.add(this.heads); this.move(0);
  }
  move(t) {                                                           // dots that show the direction of the flow; not particles
    if (!this.D || !this.tracks?.length) return; const a = this.heads.geometry.attributes.position;
    this.tracks.forEach((l, i) => { const n = l.p.length - 1, f = (t * 6 + i * 13.7) % n, k = Math.floor(f), A = l.p[k], B = l.p[k + 1]; a.setXYZ(i, ...A.map((v, q) => v + (B[q] - v) * (f - k))); }); a.needsUpdate = true;
  }

  // S = {q, mode, cut, lines}, top = end of the colour scale
  draw(S, top) {
    drop(this.cut); this.plane = null; this.volume = null; if (!this.D) return; this.S = { ...S }; this.top = top; const f = this.D.fields[S.q], m = this.D.m;
    if (S.mode === 'floors') { if (f) this.drawFacades(S, f, top); } else if (S.mode === 'volume') { if (f) this.drawVolume(S, f, top); } else if (f) this.drawCut(S, f, top);
    const vertical = S.mode === 'x' || S.mode === 'y', level = S.mode === 'z', zc = level ? m.z[S.cut] + .2 : 0, voxels = S.mode === 'floors' && !!f;
    this.mid = vertical ? (S.cut + .5) * m.cell : null; this.below.constant = zc; this.above.constant = -zc;
    const clip = (o, on, planes) => { o.visible = on; o.material.clippingPlanes = planes; o.material.needsUpdate = true; };
    const sec = vertical ? [this.section] : null; clip(this.solid, !voxels, level ? [this.below] : sec); clip(this.edges, !voxels, level ? [this.below] : sec); clip(this.context, true, sec); clip(this.ghostEdges, level && this.few, [this.above]);
    this.flow.visible = S.lines; for (const o of this.flow.children) { o.material.clippingPlanes = vertical ? [this.near] : null; o.material.needsUpdate = true; }
  }
  aim(camera) {                                                       // a vertical cut opens the model: the half towards the camera is not drawn
    if (this.mid === null || !this.S || !this.D) return; const a = this.S.mode, s = Math.sign(this.mid - camera.position[a]) || 1; this.section.normal.set(a === 'x' ? s : 0, a === 'y' ? s : 0, 0); this.section.constant = -s * this.mid + .05; this.near.normal.copy(this.section.normal); this.near.constant = -s * this.mid + 20;       // lines: only those less than 20 m in front of the cut
  }
  drawCut(S, f, top) {
    const m = this.D.m, [nu, nv] = { z: [m.nx, m.ny], y: [m.nx, m.nz], x: [m.ny, m.nz] }[S.mode], px = new Uint8Array(nu * nv * 4);
    for (let b = 0; b < nv; b++) for (let a = 0; a < nu; a++) { const v = f.data[S.mode === 'z' ? at(m, a, b, S.cut) : S.mode === 'y' ? at(m, a, S.cut, b) : at(m, S.cut, a, b)]; px.set([...(Number.isNaN(v) ? SOLID : colour(S.q, v, top)), 255], 4 * (b * nu + a)); }
    const t = new THREE.DataTexture(px, nu, nv); t.colorSpace = RGB; t.magFilter = t.minFilter = THREE.NearestFilter; t.needsUpdate = true;       // nearest: show the cells of the solver, invent nothing between them
    const W = nu * m.cell, lo = S.mode === 'z' ? 0 : m.z0, hi = S.mode === 'z' ? nv * m.cell : m.z0 + nv * m.dz, c = S.mode === 'z' ? m.z[S.cut] : (S.cut + .5) * m.cell, geo = new THREE.PlaneGeometry(1, 1), P = geo.attributes.position;
    for (let i = 0; i < 4; i++) { const a = (P.getX(i) + .5) * W, b = lo + (P.getY(i) + .5) * (hi - lo); P.setXYZ(i, ...(S.mode === 'z' ? [a, b, c] : S.mode === 'y' ? [a, c, b] : [c, a, b])); }   // corners in tile metres, no rotation that could go wrong
    geo.computeBoundingSphere(); this.plane = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ map: t, side: THREE.DoubleSide })); this.cut.add(this.plane);
    this.corners = [[0, lo], [W, lo], [W, hi], [0, hi]].map(([a, b]) => new THREE.Vector3(...(S.mode === 'z' ? [a, b, c] : S.mode === 'y' ? [a, c, b] : [c, a, b])));
    this.cut.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(this.corners), new THREE.LineBasicMaterial({ color: 0x55534c })));
  }
  drawFacades(S, f, top) {                                            // the solver's own building cells; each wall face has the colour of the air cell in front of it
    const m = this.D.m, d = f.data, pos = [], col = [], lin = [], c = new THREE.Color(), only = S.cut ? Math.floor(((S.cut - .5) * 3 - m.z0) / m.dz) : null, solid = (i, j, k) => k < m.nz && Number.isNaN(d[at(m, i, j, k)]), put = (q, r) => { c.setRGB(r[0] / 255, r[1] / 255, r[2] / 255, RGB); for (const v of [0, 1, 2, 0, 2, 3]) { pos.push(...q[v]); col.push(c.r, c.g, c.b); } };
    for (let k = 0; k < m.nz; k++) for (let j = 0; j < m.ny; j++) for (let i = 0; i < m.nx; i++) {
      if (!solid(i, j, k)) continue; const x = i * m.cell, y = j * m.cell, z = m.z0 + k * m.dz, X = x + m.cell, Y = y + m.cell, Z = z + m.dz; if (!solid(i, j, k + 1)) put([[x, y, Z], [X, y, Z], [X, Y, Z], [x, Y, Z]], [222, 220, 214]);
      for (const [di, dj, q, e, grey] of [[-1, 0, [[x, Y, z], [x, y, z], [x, y, Z], [x, Y, Z]], [0, 1], 196], [1, 0, [[X, y, z], [X, Y, z], [X, Y, Z], [X, y, Z]], [0, 1], 196], [0, -1, [[x, y, z], [X, y, z], [X, y, Z], [x, y, Z]], [1, 0], 208], [0, 1, [[X, Y, z], [x, Y, z], [x, Y, Z], [X, Y, Z]], [1, 0], 208]]) {
        const a = i + di, b = j + dj, open = a >= 0 && b >= 0 && a < m.nx && b < m.ny; if (open && solid(a, b, k)) continue;
        put(q, open && (only === null || k === only) ? colour(S.q, d[at(m, a, b, k)], top) : [grey, grey, grey - 6]); if (!solid(i, j, k + 1)) lin.push(...q[2], ...q[3]);
        for (const s of [1, -1]) { const u = i + e[0] * s, v = j + e[1] * s, end = u < 0 || v < 0 || u >= m.nx || v >= m.ny || !solid(u, v, k) || (open && u + di >= 0 && v + dj >= 0 && u + di < m.nx && v + dj < m.ny && solid(u + di, v + dj, k)); if (end) { const g = q.filter(p => e[0] ? p[0] === (s > 0 ? X : x) : p[1] === (s > 0 ? Y : y)); lin.push(...g[0], ...g[1]); } }
      }
    }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3)); this.cut.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 })));
    const l = new THREE.BufferGeometry(); l.setAttribute('position', new THREE.Float32BufferAttribute(lin, 3)); this.cut.add(new THREE.LineSegments(l, new THREE.LineBasicMaterial({ color: 0x6b6961 })));
  }
  drawVolume(S, f, top) {
    const m = this.D.m, n = m.nx * m.ny * m.nz, half = THREE.DataUtils.toHalfFloat, a = new Uint16Array(2 * n), one = half(1); for (let i = 0; i < n; i++) { const v = f.data[i]; if (v === v) { a[2 * i] = half(v); a[2 * i + 1] = one; } }
    const t = new THREE.Data3DTexture(a, m.nx, m.ny, m.nz); t.format = THREE.RGFormat; t.type = THREE.HalfFloatType; t.minFilter = t.magFilter = THREE.LinearFilter; t.unpackAlignment = 1; t.needsUpdate = true;
    const [W, H, Z] = this.size, u = { field: t, depth: null, lo: new THREE.Vector3(0, 0, m.z0), hi: new THREE.Vector3(W, H, Z), eye: new THREE.Vector3(), screen: new THREE.Vector2(), origin: new THREE.Vector2(), unproject: new THREE.Matrix4(), top, level: S.cut / 100, sign2: S.q === 'w', ramp: RAMP[S.q].map(c => new THREE.Vector3(...c.map(v => v / 255))) };
    const g = new THREE.BoxGeometry(W, H, Z - m.z0); g.translate(W / 2, H / 2, (Z + m.z0) / 2);
    this.volume = new THREE.Mesh(g, new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: VERT, fragmentShader: FRAG, uniforms: Object.fromEntries(Object.entries(u).map(([k, value]) => [k, { value }])), side: THREE.BackSide, transparent: true, depthTest: false, depthWrite: false })); this.volume.renderOrder = 5; this.cut.add(this.volume);
    const box = new THREE.LineSegments(new THREE.EdgesGeometry(g), new THREE.LineBasicMaterial({ color: 0xb4b2aa, transparent: true, opacity: .55 })); this.cut.add(box);
  }
  render(renderer, camera, rect, ratio) {                             // rect: x, y from the bottom, w, h in CSS pixels
    const [x, y, w, h] = rect; this.aim(camera);
    if (this.volume) {                                                // depth of the buildings first, so that the air behind a house stays behind it
      const W = Math.max(1, Math.floor(w * ratio)), H = Math.max(1, Math.floor(h * ratio)), u = this.volume.material.uniforms;
      if (!this.target) { this.target = new THREE.WebGLRenderTarget(W, H, { depthTexture: new THREE.DepthTexture(W, H, THREE.UnsignedIntType) }); } else if (this.target.width !== W || this.target.height !== H) this.target.setSize(W, H);
      const was = [this.cut.visible, this.flow.visible]; this.cut.visible = this.flow.visible = false; renderer.setScissorTest(false); renderer.setRenderTarget(this.target); renderer.clear(); renderer.render(this.scene, camera); renderer.setRenderTarget(null); [this.cut.visible, this.flow.visible] = was;
      u.depth.value = this.target.depthTexture; u.eye.value.copy(camera.position); u.screen.value.set(W, H); u.origin.value.set(x * ratio, y * ratio); u.unproject.value.copy(camera.matrixWorld).multiply(camera.projectionMatrixInverse);
    }
    renderer.setScissorTest(true); renderer.setViewport(x, y, w, h); renderer.setScissor(x, y, w, h); renderer.render(this.scene, camera);
  }
  hit(ray) { return this.plane ? ray.intersectObject(this.plane)[0]?.point : null; }
  // test helpers: the colour that belongs at a point, and the highest building over a point
  want(x, y, z) { const p = this.D && probe(this.D, x, y, z); return !p ? null : p.solid ? SOLID : colour(this.S.q, p[this.S.q], this.top); }
  roof(x, y) { const r = new THREE.Raycaster(new THREE.Vector3(x, y, 1000), new THREE.Vector3(0, 0, -1)); this.scene.updateMatrixWorld(); return r.intersectObjects([this.solid, this.context])[0]?.point.z ?? null; }
  edgeOn(camera) { if (this.mid === null || !this.D) return false; const d = camera.getWorldDirection(new THREE.Vector3()); return Math.abs(d.getComponent(NORMAL[this.S.mode])) < .17; }
}
