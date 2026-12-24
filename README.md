# infrared-city-wind-vol

Wind and warm air in the **volume** of a city block, not only on the ground.

![The block around Volkertplatz, Vienna. Orange: air warmer than the incoming wind](docs/block.png)

**Live 3D view:** https://vania-novikau.me/infrared-city/

The package `heatvol` takes a 3D wind field (u, v, w in 5 m cells) and lets it carry the heat of walls, roofs and ground through the air. The result is T', the air temperature above that of the incoming wind, in front of every floor. The site is 256 m around Volkertplatz in Vienna, on 26 June, 15:00, of a typical year (33.7 °C, wind 5 m/s from 140°).

Four versions of the block are in the viewer: as built (`base`), one house removed (`gap`), one house raised to 60 m (`tower`), and greener ground (`cool`).

## Method

1. Correct the wind so that no air appears or disappears in a cell (`project.py`).
2. Build the heat sources of walls, roofs and ground (`walls.py`).
3. Solve the steady balance `∇·(u T') = ∇·(K ∇T') + q / (ρ cp Δ)` (`transport.py`).
4. Check it against exact solutions, a second solver, budgets, mirrored and turned cases, and planted errors (`checks.py`).
5. Compare designs only above the noise between two runs of the same city (`compare.py`).

## Real, model or mocked

| Part | Label |
|---|---|
| Buildings, weather, output of the 3D wind solver | real |
| Wall temperature | model (Infrared SDK) |
| The three designs, heat of ground and roofs, wall heat transfer factor, mixing K | mocked |
| Air temperature T' | mocked, because it depends on the mocked inputs |

`real` does not mean validated. The wind is screening grade and is treated as a snapshot of one moment. Nothing here was compared with a measurement. Warm air does not push the wind in this model, and that fails in calm courtyards. **Do not use the numbers for a real project.**

## Run it

Python 3.12. The scripts are written for macOS (zsh).

```sh
python3.12 -m venv .venv && .venv/bin/pip install -r scripts/requirements.txt
app/app.sh start                          # viewer on http://127.0.0.1:8042, no key and no internet needed
app/app.sh stop
.venv/bin/python scripts/test_lanes.py    # all tests, in parallel parts
```

The viewer data of all four versions and the synthetic two-box case are included. The raw wind fields and SDK results of the Vienna block are not, so `scripts/run_all.sh` can rebuild only the two-box case from this repository.

New wind or SDK runs need your own access to the Infrared tools: fill in `.env` as in `.env.example`. The SDK version used (1.3.0rc9) is a preview and is not on PyPI. Without it, new site downloads and SDK runs do not work, and a few tests fail.

## Folders

| Folder | Content |
|---|---|
| `src/heatvol/` | site, wind decoder, heat solver, checks, comparison, export |
| `app/` | local viewer (FastAPI and three.js) |
| `tests/`, `scripts/` | tests and commands |
| `data/` | geometry of all cases, weather of the hour |
| `results/` | viewer data, two-box case |
| `design/CONTRACT.md` | frames, units, interfaces and decisions |
| `deploy/vnm/` | static build of the viewer for a website |

Arrays are `[z, y, x]`, row 0 is south, column 0 is west. Wind direction is where the wind comes from.

## Credits

By Vania Novikau, December 2026. The code was written by Claude agents.

- Wind, wall temperatures and building download: preview tools by [Infrared City](https://infrared.city). This is not an Infrared City publication.
- Buildings: [Overture Maps Foundation](https://overturemaps.org), © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, ODbL. The geometry was cleaned and cut.
- [three.js](https://threejs.org), MIT license, in `app/static/vendor`.

## License

The code is under the [MIT license](LICENSE). It does not cover the building data (ODbL, see Credits), the output of the Infrared City tools in `results/`, or three.js, which has its own MIT license.
