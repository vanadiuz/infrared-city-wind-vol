# Frozen contract (v1). Every part of the plan and every lane follows this
Product: **heatvol**, "Where does the heat go?" Wind and air temperature in the volume of one Vienna block.
Only the coordinator changes this file. Report a problem with it; do not work around it silently.

## Site and cases
- Default site: 256 m square around Volkertplatz, 1020 Vienna (centre **48.22322 N, 16.38653 E**, verified by design part A: flat, heights < 100 m, closed courtyards).
- Cases: `base` (as built), `gap` (one opening in a closed block), `tower` (one taller building, < 100 m). Test cases: `empty`, `twobox` (exists on disk), `mirror`, `rot90`.
- Wind directions: 4 per run, from site weather. Wind speed at 10 m. Hot summer day; exact hours picked from weather data and recorded.

## Frames and units
- Working frame "tile": origin = SW corner of the site square, x east, y north, z up, metres. SDK uses the same. 3D API request: subtract size/2 from x and y.
- Arrays are `[z, y, x]`, row 0 south, column 0 west, cell centres at (i+0.5)*cell. Solid or missing = NaN. SI units, temperatures in degC, excess T' in K.
- Wind direction = where it comes FROM.

## Package `src/heatvol/` and owners
| Lane | Modules | Writes |
|---|---|---|
| L1 Site | `site.py`, `variants.py` | `data/site/<case>.json` (id -> {coordinates, indices} in tile frame + meta) |
| L2 Wind 3D | `lbm.py`, `field3d.py`, `runplan.py` | `results/<case>/wind/`, `runs/RUNS.jsonl` |
| L3 SDK | `sdk_runs.py`, `weather.py`, `walls.py` | `results/<case>/sdk/*.npz`, `data/weather/*.json` |
| L4 Heat solver | `grid.py`, `project.py`, `transport.py`, `closure.py` | `results/<case>/heat/T_<dir>.npz` |
| L5 Verification | `checks.py`, `tests/` | `results/checks/report.json` |
| L6 Analysis | `compare.py`, `floors.py`, `figures.py` | `results/figures/*.png`, `results/summary.json` |
| L7 Local app | `app/` (FastAPI + static three.js viewer, 127.0.0.1:8042) | `results/web/<case>/` |

## Core interfaces
```python
@dataclass
class WindField:   # field3d.load_wind(case, direction, u_ref) -> WindField
    u: np.ndarray; v: np.ndarray; w: np.ndarray   # m/s [z,y,x], NaN = invalid
    cell: float; z: np.ndarray; direction: int; u_ref: float; source: str
@dataclass
class HeatInputs:  # walls.build_inputs(case, hour) -> HeatInputs
    q_ground: np.ndarray   # W/m2 [y,x]
    q_roof: np.ndarray     # W/m2 [y,x]
    q_wall: dict           # {"xm","xp","ym","yp"}: W/m2 [z,y,x] on the fluid cell touching that face
    t_air: float; provenance: dict   # field -> "real" | "model" | "mocked"
@dataclass
class HeatResult:  # transport.solve(wind, inputs, K) -> HeatResult
    T: np.ndarray; budget: float; richardson: float; meta: dict
```
Provenance labels: `real` (measured or solver output), `model` (Infrared SDK model), `mocked` (our assumption). Every figure shows them.

## Gates
G0 contract and fixtures; G1 geometry checked (north up, closed meshes); G2 wind on disk and decoded; G3 heat solver passes all checks; G4 variants compared above the noise floor; G5 app demo and tests green; G6 no keys anywhere.

## Decisions v1.1 (coordinator, 2026-12-24). They win over anything older in design/
1. Dataclasses `WindField`, `HeatInputs`, `HeatResult` live only in `heatvol/types.py`. Import them, no copies.
2. Paths come only from `heatvol/paths.py`. One variable, `HEATVOL_ROOT`, redirects data, results, runs and out; synthetic data never goes into the real tree.
3. Provenance is exactly one of `real`, `model`, `mocked`. Details go into a separate `note`. The weakest input wins (mocked < model < real), so T' is `mocked` while K or any flux is mocked.
4. Solver top: use levels with z <= 125 m everywhere.
5. Richardson number: only the definition of design part B (`transport.py`); always state T', H and U with it.
6. In `results/<case>/sdk/`, the `*.json` files come from the 3D API (L2) and the `*.npz` files from the SDK (L3).
7. `T_<dir>.npz` is the main result only. Sensitivity runs get a suffix, for example `T_270__K5.npz`.
8. SDK ledger: `runs/TOKENS.jsonl`. 3D ledger: `runs/RUNS.jsonl`.
9. Every lane writes its own `tests/test_<lane>_*.py`; `tests/conftest.py` belongs to the test lane.
10. `app/`, `scripts/` are at the top level. The field is 260 m wide on a 256 m site; keep all cells.
11. Each lane owns its own files.
12. Wall keys name the outward normal of the wall: `xm` = wall that looks west, `xp` east, `ym` south, `yp` north. The flux sits on the air cell in front of it.
13. Quote the Richardson number for the canopy AND for the warmest sheltered pocket. The canopy mean alone hides where passive heat fails.
14. Fourth case `cool`: geometry and 3D wind of `base`, with lower ground heat flux on courtyard C2 and on the open square (unsealed, planted ground; flux mocked). Same wind means no wind noise, and it costs no 3D run. Its heat goes to `results/cool/heat/`.
15. SDK against 3D wind: always also compare each model normalised by its own undisturbed speed at 1.75 m, because the inflow profiles differ.
16. OWNER DECISION: treat the 3D wind field as a SNAPSHOT, not a time average. The API does not say which it is, so write "we treat it as a snapshot", never "it is one". Consequences: T' is the steady answer to a frozen wind ("if this moment held"), not an average or a forecast; no T' result is called a mean condition; a design effect from two wind runs is an indication from one pair of snapshots, even above the noise floor; state the flushing time of a pocket next to its T'. `cool` against `base` shares one frozen wind, so that difference is free of wind noise but still belongs to that one moment. The same caveat applies to SDK against 3D wind. Proposed improvement: the API should return the averaging time, mean u, v, w, their variance and turbulent fluxes.
