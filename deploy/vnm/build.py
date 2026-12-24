"""Static public build of the local viewer: no server, no keys, relative addresses. Usage: build.py  (writes deploy/vnm/viewer)"""
import json, pathlib, shutil, urllib.request
R = pathlib.Path(__file__).resolve().parents[2]; OUT = R / 'deploy/vnm/viewer'; CASES = ['base', 'gap', 'tower', 'cool']
if OUT.exists(): shutil.rmtree(OUT)
shutil.copytree(R / 'app/static', OUT, ignore=shutil.ignore_patterns('vendor.sh', '.DS_Store', '._*'))
p = OUT / 'js/data.js'; s = p.read_text()
n = s.count("'/data/") + s.count('`/data/'); assert n >= 2, n
s = s.replace("'/data/", "'data/").replace('`/data/', '`data/')
assert s.count("'/api/status'") == 1; s = s.replace("'/api/status'", "'data/status.json'")
assert '/api/' not in s; p.write_text(s)
idx = json.loads((R / 'results/web/index.json').read_text()); idx['cases'] = [c for c in idx['cases'] if c['id'] in CASES]; assert len(idx['cases']) == 4
css = OUT / 'style.css'; css.write_text(css.read_text() + '''
@media (max-width:600px) { header { padding:0 12px; gap:8px } h1 { font-size:15px } #sub { display:none } #start { margin-left:auto; padding:6px 10px; font-size:13px; white-space:nowrap }
.over { max-width:calc(100% - 112px)!important } .over .tags { display:flex; flex-wrap:wrap; gap:4px } .over .tags * { white-space:normal!important } .over .tags { font-size:11px }
#compass { transform:scale(.8); transform-origin:top right } }
''')
(OUT / 'data').mkdir(); (OUT / 'data/index.json').write_text(json.dumps(idx))
for c in CASES: shutil.copytree(R / 'results/web' / c, OUT / 'data' / c, ignore=shutil.ignore_patterns('sources.json', '.*'))
st = json.load(urllib.request.urlopen('http://127.0.0.1:8042/api/status')); st['cases'] = {c: st['cases'][c] for c in CASES}
assert not any(v['stale'] for v in st['cases'].values()), 'stale data'
(OUT / 'data/status.json').write_text(json.dumps({'cases': st['cases']}))
env = [l.split('=', 1)[1].strip().strip('"\'') for l in (R / '.env').read_text().splitlines() if 'KEY' in l and '=' in l]
for f in OUT.rglob('*'):
    if f.is_file():
        b = f.read_bytes(); assert not any(k.encode() in b for k in env if len(k) > 8), f'KEY in {f}'
        assert b'/Users/' not in b and b'api-test' not in b and b'modal.run' not in b, f'private text in {f}'
print('ok', n, sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) / 1e6, 'MB')
