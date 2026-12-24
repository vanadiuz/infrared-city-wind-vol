"""Lane L7b: the viewer. The browser tests need Google Chrome and tools-node; they are skipped without them."""
import contextlib, json, os, pathlib, re, shutil, socket, subprocess, sys, time, urllib.request
import numpy as np
import pytest
from tests import l7b_sample as sample

REPO = pathlib.Path(__file__).resolve().parents[1]; STATIC = REPO / "app/static"
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
WIND = REPO / "results/twobox/wind/field3d_270.bin.gz"
browser = pytest.mark.skipif(not (pathlib.Path(CHROME).exists() and (REPO / "tools-node/node_modules/puppeteer-core").exists() and WIND.exists() and shutil.which("node")), reason="needs Chrome, tools-node and the two-box wind")

@contextlib.contextmanager
def server(root):
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    p = subprocess.Popen([sys.executable, str(REPO / "app/server.py")], env={**os.environ, "HEATVOL_ROOT": str(root), "HEATVOL_PORT": str(port)}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try: urllib.request.urlopen(url + "/health", timeout=1); break
            except OSError: time.sleep(.1)
        else: pytest.fail("server did not start")
        yield url
    finally: p.terminate(); p.wait(10)

def smoke(url, root, *more): return subprocess.run(["node", str(REPO / "app/smoke.mjs"), url, "--root", str(root), "--out", str(root / "shots"), *more], capture_output=True, text=True, timeout=280)

def real_twobox(root):
    """The real wind file as source, web files made from it by the sample writer (its own decoder, no project code)."""
    for d in ("results/twobox/wind", "data/site", "results/web"): (root / d).mkdir(parents=True)
    shutil.copy(WIND, root / "results/twobox/wind"); shutil.copy(REPO / "data/site/twobox.json", root / "data/site"); web = root / "results/web"; sample.twobox(web)
    (web / "index.json").write_text(json.dumps({"cases": [{"id": "twobox", "label": "Two boxes", "directions": [270], "has_heat": False}]})); return web

def test_no_outside_address_and_no_inline_script():
    for f in [STATIC / "index.html", STATIC / "style.css", STATIC / "scenes.json", *(STATIC / "js").glob("*.js")]:
        found = set(re.findall(r"(?:https?:)?//[a-z0-9.-]+\.[a-z]{2,}", f.read_text())) - {"http://www.w3.org"}      # the SVG namespace is a name, not a request
        assert not found, f"{f.name}: {found}"
    html = (STATIC / "index.html").read_text(); assert not re.search(r"<script(?![^>]*src=)|\son\w+=|importmap", html)

def test_library_is_local_and_unchanged():
    assert subprocess.run(["shasum", "-a", "256", "-c", "SHA256SUMS"], cwd=STATIC / "vendor", capture_output=True).returncode == 0
    assert "from 'three'" not in (STATIC / "vendor/OrbitControls.js").read_text()

def test_tour_is_three_minutes_with_short_captions():
    s = json.loads((STATIC / "scenes.json").read_text()); assert sum(x["seconds"] for x in s) == 180
    for x in s: assert len(x["text"].split()) <= x["seconds"] * 2.4, x["title"]                      # about 145 words a minute
    assert any("not validated" in x["text"] for x in s) and any("mocked" in x["text"] for x in s)

@browser
@pytest.mark.slow
def test_viewer_shows_the_values_of_the_solver_file(tmp_path):
    real_twobox(tmp_path)
    with server(tmp_path) as url: r = smoke(url, tmp_path)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-500:]; assert "values equal the solver file" in r.stdout

@browser
@pytest.mark.slow
def test_smoke_test_notices_a_mirrored_field(tmp_path):
    web = real_twobox(tmp_path); f = web / "twobox/270/w.f32"; m = json.loads((f.parent / "meta.json").read_text()); a = np.fromfile(f, "<f4").reshape(m["nz"], m["ny"], m["nx"]); a[:, ::-1].tofile(f)
    with server(tmp_path) as url: r = smoke(url, tmp_path)
    assert r.returncode == 1 and re.search(r"FAIL +twobox 270: values equal", r.stdout), r.stdout[-2000:]

@browser
@pytest.mark.slow
def test_damaged_and_missing_files_are_named(tmp_path):
    (tmp_path / "results/web").mkdir(parents=True); sample.make(tmp_path / "results/web", broken=True); js = tmp_path / "t.cjs"
    js.write_text("""const pp = require(process.argv[2]); (async () => { const b = await pp.launch({ executablePath: process.argv[3], headless: true, args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--no-first-run'] }); try { const p = await b.newPage(), o = {};
      for (const q of ['case=broken&dir=270&q=T', 'case=broken&dir=270&q=w', 'case=broken&dir=270&q=speed', 'case=twobox&q=T&mode=volume', 'case=twobox&b=base&dir=90&q=speed']) { await p.goto(process.argv[4] + '/?still&' + q); await p.waitForFunction(() => window.heatvol?.settled, { timeout: 60000 });
        o[q] = await p.evaluate(() => ({ cards: [...document.querySelectorAll('.card')].map(c => c.hidden ? '' : c.textContent), note: document.querySelector('#message').textContent, q: heatvol.state.q, mode: heatvol.state.mode, t: document.querySelector('#fields input[value=T]').disabled, e: heatvol.errors })); }
      console.log(JSON.stringify(o)); } finally { await b.close(); } })();""")
    with server(tmp_path) as url: r = subprocess.run(["node", str(js), str(REPO / "tools-node/node_modules/puppeteer-core"), CHROME, url], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr; o = list(json.loads(r.stdout).values()); assert not any(x["e"] for x in o)
    assert "File missing: /data/broken/270/T.f32" in o[0]["cards"][0]; assert "Wrong size: /data/broken/270/w.f32" in o[1]["cards"][0]
    assert o[2]["cards"][0] == "" and "T.f32" in o[2]["note"]                                         # the good field is still shown, the bad ones are named
    assert o[3]["q"] in ("speed", "w") and o[3]["t"] and "No air temperature" in o[3]["note"] and o[3]["cards"][0] == ""
    assert "not computed for wind from 90" in o[4]["cards"][0] and o[4]["cards"][1] == ""             # one side fails, the other is shown
