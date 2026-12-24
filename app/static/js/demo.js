// The guided demo. Scenes are in scenes.json. A scene that needs a design or a field that is not exported is left out, and the card says so.
const $ = s => document.querySelector(s), smooth = t => t * t * (3 - 2 * t);
export class Demo {
  constructor(app) { this.app = app; this.on = false; $('#d-next').onclick = () => this.go(this.i + 1); $('#d-prev').onclick = () => this.go(this.i - 1); $('#d-pause').onclick = () => this.pause(); $('#d-stop').onclick = () => this.stop();
    addEventListener('keydown', e => { if (!this.on) return; if (e.key === 'Escape') this.stop(); else if (e.key === 'ArrowRight' && e.target.type !== 'range' && e.target.type !== 'radio') this.go(this.i + 1); else if (e.key === 'ArrowLeft' && e.target.type !== 'range' && e.target.type !== 'radio') this.go(this.i - 1); else if (e.key === ' ' && e.target === document.body) { e.preventDefault(); this.pause(); } }); }
  async start(first = 0) {
    this.all ||= await (await fetch('scenes.json')).json(); const { cases, state } = this.app, has = id => cases.find(c => c.id === id), main = has('base') || has(state.case) || cases[0], dir = main.directions.includes(state.dir) ? state.dir : main.directions.at(-1);
    this.scenes = []; this.left = []; for (const s of this.all) { const id = s.case === 'main' ? main.id : s.case, need = [id, ...(s.b ? [s.b] : [])].map(has), ok = need.every(c => c && c.directions.includes(dir) && (!s.heat || c.has_heat)); if (ok) this.scenes.push({ ...s, state: { b: null, ...s.state, case: id, ...(s.b ? { b: s.b } : {}), dir } }); else this.left.push(s.title); }
    if (!this.scenes.length) return; this.before = { ...state }; this.on = true; this.paused = false; document.body.classList.add('demo'); $('#demo').hidden = false; await this.go(first);
  }
  async go(i) {
    if (!this.on) return; if (i >= this.scenes.length) return this.stop(); this.i = Math.max(0, i); const s = this.scenes[this.i], n = this.scenes.length, turn = this.turn = (this.turn || 0) + 1; this.t = 0;
    $('#d-title').textContent = s.title; $('#d-text').textContent = s.text; $('#d-step').textContent = `${this.i + 1} of ${n}`; $('#d-prev').disabled = !this.i; $('#d-next').textContent = this.i === n - 1 ? 'Finish' : 'Next';
    $('#d-left').textContent = this.left.length ? `Left out, because the data is not exported: ${this.left.join('; ')}.` : ''; $('#d-left').hidden = !this.left.length; $('#d-pause').textContent = this.paused ? 'Play' : 'Pause';
    this.busy = true; await this.app.set({ ...s.state, view: s.view }); if (turn === this.turn) this.busy = false;
  }
  pause() { this.paused = !this.paused; $('#d-pause').textContent = this.paused ? 'Play' : 'Pause'; }
  stop() { if (!this.on) return; this.on = false; this.turn++; document.body.classList.remove('demo'); $('#demo').hidden = true; this.app.set({ ...this.before, view: 'iso' }); $('#start').focus(); }
  tick(dt) {                                                          // called for every frame
    if (!this.on || this.busy) return; const s = this.scenes[this.i]; if (!this.paused) this.t += dt; const f = Math.min(1, this.t / s.seconds); $('#d-bar').style.width = `${100 * f}%`; if (this.paused) return;
    if (s.sweep && !this.app.still) { const m = this.app.grid(), n = m && { x: m.nx, y: m.ny, z: m.nz }[this.app.state.mode], [a, b] = s.sweep; if (n) { const k = Math.min(n - 1, Math.round((a + (b - a) * smooth(f)) * (n - 1))); if (k !== this.app.state.cut) this.app.set({ cut: k }); } }
    if (s.orbit && !this.app.still) this.app.orbit(s.orbit * dt / s.seconds); if (f >= 1) this.go(this.i + 1);
  }
}
