"""All locations. HEATVOL_ROOT redirects data, results, runs and out (tests, synthetic data). Coordinator owns this file."""
import os, pathlib
REPO = pathlib.Path(__file__).resolve().parents[2]
ROOT = pathlib.Path(os.environ.get("HEATVOL_ROOT", REPO)).resolve()
SITE, WEATHER = ROOT / "data/site", ROOT / "data/weather"
RESULTS, RUNS, OUT = ROOT / "results", ROOT / "runs", ROOT / "out"
def ensure(path):
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True); return path
