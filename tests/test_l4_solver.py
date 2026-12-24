"""Lane L4: grid, projection, transport, closure. Exact solutions first, then the real two-box wind if it is on disk."""
import json
import numpy as np, pytest
from heatvol import field3d, paths, transport
from heatvol.closure import diffusivity
from heatvol.grid import divergence
from heatvol.transport import RHO_CP, Transport, from_wind, mocked_uniform_inputs, roof_cells, solve, source, wall_mask
from heatvol.types import WindField

def synthetic_block(n=20, nz=12, cell=5.0, seed=0):
    """SYNTHETIC wind: noisy westerly around one off-centre block. Not divergence-free on purpose."""
    r = np.random.default_rng(seed); s = np.zeros((nz, n, n), bool); s[:4, 6:12, 8:12] = True
    q = [np.where(s, np.nan, m + 0.3 * r.standard_normal(s.shape)) for m in (4.0, 0.0, 0.0)]
    return WindField(*q, cell, (np.arange(nz) + 0.5) * cell, 270, 5.0, "synthetic")

@pytest.fixture(scope="module")
def block(): return synthetic_block()

@pytest.fixture(scope="module")
def twobox():
    if not (paths.RESULTS / "twobox/wind/field3d_270.bin.gz").exists(): pytest.skip("two-box wind not on disk")
    return transport.crop(field3d.load_wind("twobox", 270, 5.0))

def test_masks_and_source_power(block):
    fl = block.fluid; assert wall_mask(fl, "xm")[0, 7, 7] and wall_mask(fl, "xp")[0, 7, 12]       # west wall is heated from the west side
    assert wall_mask(fl, "ym")[0, 5, 9] and wall_mask(fl, "yp")[0, 12, 9] and roof_cells(fl)[7, 9] == 4
    S = source(fl, mocked_uniform_inputs(fl, 1, 1, 1), 5.0)
    assert {k: v.sum() / 25 for k, v in S.items()} == dict(ground=400 - 24, roof=24, wall_xm=24, wall_xp=24, wall_ym=16, wall_yp=16)

def test_misplaced_heat_is_an_error(block):
    i = mocked_uniform_inputs(block.fluid); i.q_wall = {k: np.roll(q, 1, 2) for k, q in i.q_wall.items()}
    with pytest.raises(ValueError): source(block.fluid, i, 5.0)

def test_both_wall_key_readings_give_the_same_heat(block):
    """L3's draft names the face of the air cell, design B the outward normal. Mixed readings are an error."""
    a = mocked_uniform_inputs(block.fluid); b = mocked_uniform_inputs(block.fluid); b.q_wall = {transport.FLIP[k]: q for k, q in a.q_wall.items()}
    ra, rb = solve(block, a, 2.0), solve(block, b, 2.0); assert np.array_equal(ra.T, rb.T, equal_nan=True)
    assert (ra.meta["wall_keys_of_input"], rb.meta["wall_keys_of_input"]) == ("outward_normal", "air_cell_face")
    b.q_wall["xm"], b.q_wall["xp"] = b.q_wall["xp"], b.q_wall["xm"]
    with pytest.raises(ValueError): source(block.fluid, b, 5.0)

def test_projection_removes_divergence(block):
    F, fl, info = from_wind(block); assert info["div_rms_before"] > 0.1 and np.abs(divergence(F) * fl).max() < 1e-8

def test_sealed_pocket_is_reported():
    w = synthetic_block(); s = np.isnan(w.u); s[:4, 8:10, 9:11] = False; s[3, 8:10, 9:11] = True
    for q in (w.u, w.v, w.w): q[~s & np.isnan(q)] = 0.0
    r = solve(w, mocked_uniform_inputs(w.fluid), 2.0)
    assert r.meta["projection"]["sealed_cells"] == 12 and r.meta["power_dropped_W"] > 0 and abs(r.budget - 1) < 1e-6 and np.isnan(r.T[0, 8, 9])

@pytest.mark.parametrize("scheme", ["upwind", "vanleer"])
def test_budget_positivity_and_hottest_cell(block, scheme):
    i = mocked_uniform_inputs(block.fluid); r = solve(block, i, 2.0, scheme); T = np.nan_to_num(r.T)
    assert abs(r.budget - 1) < 1e-6 and r.meta["converged"] and T.min() > -1e-9 * T.max()
    assert sum(source(block.fluid, i, 5.0).values()).ravel()[T.argmax()] > 0                        # a maximum needs a source

@pytest.mark.parametrize("scheme", ["upwind", "vanleer"])
def test_maximum_principle_without_sources(block, scheme):
    """Inflow alternates between 0 and 1, no heat: the solution must stay inside [0, 1]. Constant inflow stays constant."""
    F, fl, _ = from_wind(block); tr = Transport(F, fl, 5.0, 0.2, scheme, t_in=1.0); assert np.allclose(tr.solve(np.zeros(fl.shape))[fl], 1.0, atol=1e-7)
    t_in = (tr.b // 20 % 20 // 3 % 2).astype(float); tr.rhs_b = np.bincount(tr.b, np.maximum(-tr.ub, 0) * t_in, tr.N)
    T = tr.solve(np.zeros(fl.shape))[fl]; assert tr.converged and T.min() > -1e-6 and T.max() < 1 + 1e-6 and np.ptp(T) > 0.5

def test_conduction_profile_is_exact():
    n, h, K, q = 20, 5.0, 2.0, 100.0; F = [np.zeros((n + 1, 1, 1)), np.zeros((n, 2, 1)), np.zeros((n, 1, 2))]
    top = np.zeros((n, 1, 1)); top[-1] = 2 * K * h; S = np.zeros((n, 1, 1)); S[0] = q * h * h / 1206.0
    T = Transport(F, np.ones((n, 1, 1), bool), h, K, "upwind", sink=top).solve(S).ravel()
    assert np.allclose(T, q / 1206.0 / K * (n * h - (np.arange(n) + 0.5) * h), rtol=1e-9)

def test_empty_site_matches_boundary_layer_theory():
    from scipy.special import erfc
    U, K, q, n, h = 5.0, 2.0, 200.0, 40, 5.0; one = np.ones((20, n, 5)).transpose(0, 2, 1)
    w = WindField(U * one, 0 * one, 0 * one, h, (np.arange(20) + 0.5) * h, 270, U, "synthetic"); r = solve(w, mocked_uniform_inputs(w.fluid, q, 0, 0), K)
    x = (np.arange(n) + 0.5) * h; d = np.sqrt(K * x / U)[:, None]; e = ((np.arange(200) + 0.5) * h / 200)[None] / (2 * d)
    exact = (q / RHO_CP / K * 2 * d * (np.exp(-e * e) / np.sqrt(np.pi) - e * erfc(e))).mean(1)
    assert np.all(np.abs(r.T[0, 2] / exact - 1)[5:] < 0.06) and abs(r.budget - 1) < 1e-6

def plume_K(scheme, U=2.0, K=2.0, h=5.0, n=72, nz=25):
    """Point source, uniform wind at 45 deg to the grid: cross-wind variance grows as 2 K_eff x / U."""
    c = U / np.sqrt(2); F = [np.zeros((nz + 1, n, n)), np.full((nz, n + 1, n), c), np.full((nz, n, n + 1), c)]; S = np.zeros((nz, n, n)); S[nz // 2, 12, 12] = 1000.0
    T = Transport(F, np.ones(S.shape, bool), h, K, scheme).solve(S).sum(0); j, i = np.mgrid[:n, :n] - 12; al, cr = (i + j) * h / np.sqrt(2), (j - i) * h / np.sqrt(2); xs, v = [], []
    for a in np.unique(al.round(6)):
        if 50 <= a <= 150: m = np.abs(al - a) < 1e-3; xs.append(a); v.append((T[m] * cr[m] ** 2).sum() / T[m].sum())
    return np.polyfit(xs, v, 1)[0] * U / 2

def test_numerical_diffusion_is_known_and_small():
    up, vl = plume_K("upwind"), plume_K("vanleer"); print("K_eff at 45 deg, physical 2.0:", up, vl)
    assert abs(up / (2.0 + 2.0 * 5 / 2 / np.sqrt(2)) - 1) < 1e-3 and vl / 2.0 - 1 < 0.10

def flip_y(w): return WindField(w.u[:, ::-1], -w.v[:, ::-1], w.w[:, ::-1], w.cell, w.z, (180 - w.direction) % 360, w.u_ref, w.source)
def test_mirror_and_rotation(block):
    a = solve(block, mocked_uniform_inputs(block.fluid), 2.0).T; m = flip_y(block); b = solve(m, mocked_uniform_inputs(m.fluid), 2.0).T[:, ::-1]
    r = lambda q: np.rot90(q, 1, (2, 1)); t = WindField(-r(block.v), r(block.u), r(block.w), 5.0, block.z, 180, 5.0, "synthetic"); c = np.rot90(solve(t, mocked_uniform_inputs(t.fluid), 2.0).T, -1, (2, 1))
    assert np.nanmax(np.abs(a - b)) < 1e-5 * np.nanmax(a) and np.nanmax(np.abs(a - c)) < 1e-5 * np.nanmax(a)

def test_closures_are_bounded_and_labelled(block):
    for k in ("constant", "height", "mixing"):
        K, m = diffusivity(block, k); f = block.fluid; assert K[f].min() >= 0.05 and K[f].max() <= 20 and not K[~f].any() and "mocked" in m["label"]

def test_weakest_label_wins(block):
    i = mocked_uniform_inputs(block.fluid); assert solve(block, i, 2.0).meta["provenance"]["T"] == "mocked" and transport.weakest(["real", "model"]) == "model"
    i.provenance["q_roof"] = "guess"
    with pytest.raises(ValueError): solve(block, i, 2.0)

def test_command_line_format(block, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RESULTS", tmp_path); monkeypatch.setattr(field3d, "load_wind", lambda c, d, u, *a: block)
    transport.main(["synth", "270", "--mocked", "--K", "2", "5"]); d = np.load(tmp_path / "synth/heat/T_270.npz"); m = json.loads(str(d["meta"]))
    assert (tmp_path / "synth/heat/T_270__K5.npz").exists() and d["T"].shape == d["u"].shape == (12, 20, 20) and d["z"].max() <= 125 and float(d["cell"]) == 5
    assert m["K"] == 2 and abs(m["budget"] - 1) < 1e-6 and {"dT_K", "H_m", "U_ms"} < set(m["richardson_bulk"]) and "numerical_this_scheme" in m["K_canopy"]

def test_twobox_real_wind(twobox):
    r = solve(twobox, mocked_uniform_inputs(twobox.fluid), 2.0); assert abs(r.budget - 1) < 1e-6 and r.meta["converged"]
    assert r.meta["T_min"] > -1e-9 and r.meta["projection"]["change_relative"] < 0.03 and r.meta["seconds"] < 60

def test_light_wells_are_found_by_level():
    from heatvol.grid import light_wells
    f = np.ones((3, 12, 12), bool); f[:2, 2:9, 2:9] = False; f[:, 4, 4] = True; f[:, 6:8, 5:8] = True; w = light_wells(f, 4)      # a shaft, and a 6-cell yard
    assert w[:2, 4, 4].all() and w.sum() == 2 and light_wells(f, 6)[0].sum() == 7

def test_exchange_matches_the_exact_column():
    """One column, no wind, T' = 0 at the top: flux q = q0 - h T'(cell), so T' = q0 / (h + K / L) with L = height above the first centre."""
    n, c, K, q0, h = 20, 5.0, 2.0, 100.0, 12.0; F = [np.zeros((n + 1, 1, 1)), np.zeros((n, 2, 1)), np.zeros((n, 1, 2))]
    sink = np.zeros((n, 1, 1)); sink[-1] = 2 * K * c; sink[0] += h * c * c / RHO_CP; S = np.zeros((n, 1, 1)); S[0] = q0 * c * c / RHO_CP
    T = Transport(F, np.ones((n, 1, 1), bool), c, K, "upwind", sink=sink).solve(S).ravel(); assert abs(T[0] / (q0 / (h + RHO_CP * K / (n * c - c / 2))) - 1) < 1e-9

def test_exchange_budget_uses_the_net_flux(block):
    i = mocked_uniform_inputs(block.fluid); s = source(block.fluid, i, 5.0); hA = {k: np.where(v > 0, 12.0 * 25, 0.0) for k, v in s.items()}
    a, b = solve(block, i, 2.0), solve(block, i, 2.0, exchange=hA); m = b.meta; assert abs(b.budget - 1) < 1e-6 and m["converged"]
    assert m["power_net_W"] < m["power_gross_W"] and np.nanmax(b.T - a.T) < 1e-9 and np.nanmax(b.T) < 200 / 12     # never warmer than the surface
    z = solve(block, i, 2.0, exchange={k: 0 * v for k, v in hA.items()}); assert np.allclose(z.T, a.T, equal_nan=True)
    with pytest.raises(ValueError): solve(block, i, 2.0, exchange={"wall": -hA["ground"]})

def test_mocked_fallback_is_an_error_unless_allowed(block, tmp_path, monkeypatch):
    from heatvol import walls
    def build(*a, **k): i = mocked_uniform_inputs(block.fluid); i.provenance.update(t_wall="mocked", sun_ground="model"); return i, {}
    monkeypatch.setattr(walls, "build", build); monkeypatch.setattr(paths, "RESULTS", tmp_path); monkeypatch.setattr(field3d, "load_wind", lambda c, d, u, *a: block)
    with pytest.raises(SystemExit, match="t_wall"): transport.main(["synth", "270"])
    assert not (tmp_path / "synth").exists()
    transport.main(["synth", "270", "--allow-mocked-fallback"]); assert (tmp_path / "synth/heat/T_270.npz").exists()

def test_flushing_times_of_a_uniform_stream():
    """Uniform wind through a box of length L: air time = L / U. With all heat released inside, content / input is the mean age."""
    U, c, n = 4.0, 5.0, 16; one = np.ones((6, n, n)); w = WindField(U * one, 0 * one, 0 * one, c, (np.arange(6) + 0.5) * c, 270, U, "synthetic"); F, fl, _ = from_wind(w)
    tr = Transport(F, fl, c, 1e-6, "upwind"); S = np.zeros(fl.shape); S[:, :, 4] = 1.0; T = tr.solve(S); reg = np.zeros_like(fl); reg[:, :, 4:12] = True
    f = transport.flushing(tr, T, S * RHO_CP, w, reg, 20.0); assert abs(f["air_s"] - 8 * c / U) < 1e-3 and abs(f["heat_s"] - 8 * c / U) < 1e-2 and f["eddy_s"] == 5.0

def test_metadata_states_the_snapshot_reading(block):
    m = solve(block, mocked_uniform_inputs(block.fluid), 2.0).meta; assert m["wind_basis"] == "treated as snapshot" and "not a turbulence value" in m["K_meaning"]
    assert {"canopy", "warmest_pocket"} <= set(m["time_scales"]) and abs(m["time_scales"]["canopy"]["Ri"] - m["richardson"]) < 1e-9
    assert abs(m["time_scales"]["warmest_pocket"]["Ri"] / m["richardson_pocket"]["Ri"] - 1) < 1e-9
