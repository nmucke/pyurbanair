"""Generator vs seed ensemble: metric helpers and the per-geometry evaluation.

Synthetic fields only (no GPU, weights or data).
"""

from __future__ import annotations

import compute_fm_ensemble as ce
import numpy as np
import pytest
from omegaconf import OmegaConf

NZ, NY, NX = 6, 12, 16
SPACING = (4.0, 4.0, 4.0)


def _fluid() -> np.ndarray:
    fluid = np.ones((NZ, NY, NX), dtype=bool)
    fluid[:3, 3:7, 4:9] = False  # one building, 3 levels (12 m) tall
    return fluid


def _ensemble(rng: np.random.Generator, n: int, scale: float = 1.0, bias: float = 0.0):
    base = np.linspace(1.0, 5.0, NZ)[None, None, :, None, None]
    f = scale * rng.normal(size=(n, 3, NZ, NY, NX))
    f[:, 0] += base[:, 0] + bias
    return f.astype(np.float32)


def _cfg():
    return OmegaConf.create(
        {
            "num_points": 400,
            "rank_bins": 4,
            "ground_band_m": 4.0,
            "wall_distance_edges_m": [0, 4, 8],
            "num_splits": 3,
            "ensemble_sizes": [2, 4, 8],
            "heights_m": [2.0, 18.0],
            "correlation_heights_m": [2.0, 18.0],
            "correlation_max_lag_cells": 5,
            "above_band_m": [14.0, 24.0],
        }
    )


def _moments(f: np.ndarray, fluid: np.ndarray) -> dict:
    return ce.moments4(f, ce.speed(f), fluid)


def test_speed() -> None:
    f = np.zeros((1, 3, 1, 1, 2), dtype=np.float32)
    f[0, 0, 0, 0] = [3.0, 0.0]
    f[0, 1, 0, 0] = [4.0, 1.0]
    np.testing.assert_allclose(ce.speed(f)[0, 0, 0, 0], [5.0, 1.0])


def test_spread_skill_and_ratios_of_equal_distributions() -> None:
    rng = np.random.default_rng(0)
    fluid = _fluid()
    real, same = _ensemble(rng, 400), _ensemble(rng, 400)
    m_r, m_s = _moments(real, fluid), _moments(same, fluid)
    ssr = ce.spread_skill(m_s, m_r)
    assert ssr.shape == (5,)
    np.testing.assert_allclose(ssr[:3], 1.0, atol=0.02)
    np.testing.assert_allclose(
        ce.spread_stats(m_s, m_r)["std_ratio"][:3], 1.0, atol=0.02
    )
    # Sampling noise only: E (mu_S - mu_R)^2 = 2 sigma^2 / n.
    np.testing.assert_allclose(ce.mean_rmse(m_s, m_r)[:3], np.sqrt(2 / 400), rtol=0.1)


def test_spread_skill_detects_under_dispersion_and_bias() -> None:
    rng = np.random.default_rng(1)
    fluid = _fluid()
    real = _moments(_ensemble(rng, 300), fluid)
    narrow = _moments(_ensemble(rng, 300, scale=0.5), fluid)
    biased = _moments(_ensemble(rng, 300, bias=1.0), fluid)
    assert ce.spread_skill(narrow, real)[3 + 1] < 0.7  # uvw pooled
    assert ce.spread_stats(narrow, real)["std_ratio"][4] == pytest.approx(0.5, abs=0.03)
    assert ce.mean_rmse(biased, real)[0] == pytest.approx(1.0, abs=0.05)
    assert ce.spread_skill(biased, real)[0] < 0.8


def test_flatness() -> None:
    flat = ce.flatness(np.full((2, 4), 10.0))
    np.testing.assert_allclose(flat["ri"], 0.0)
    np.testing.assert_allclose(flat["outer"], 0.5)
    u = ce.flatness(np.array([[10.0, 0.0, 0.0, 10.0]]))
    np.testing.assert_allclose(u["ri"], 1.0)
    np.testing.assert_allclose(u["outer"], 1.0)


def test_grouped_ranks_and_crps() -> None:
    rng = np.random.default_rng(2)
    ens = rng.normal(size=(50, 2, 300))
    truth = rng.normal(size=(30, 2, 300))
    groups = np.repeat([0, 1, 2], 100)
    counts = ce.grouped_ranks(ens, truth, groups, 4, 5, False, 0)
    assert counts.shape == (2, 4, 5)
    np.testing.assert_allclose(counts[:, :3].sum(axis=-1), 30 * 100)
    assert (counts[:, 3] == 0).all()
    crps = ce.grouped_crps(ens, truth, groups, 4, False)
    assert np.isnan(crps[:, 3]).all()
    # CRPS of N(0, 1) against itself: 1 / sqrt(pi).
    np.testing.assert_allclose(crps[:, :3], 1 / np.sqrt(np.pi), rtol=0.1)


def test_height_band() -> None:
    np.testing.assert_array_equal(
        ce.height_band(np.array([2.0, 10.0, 14.0, 30.0]), 16.0, 10.0), [0, 0, 1, 2]
    )


def test_two_point_correlation_and_length() -> None:
    rng = np.random.default_rng(3)
    # AR(1) along x with coefficient a: R(r) = a^r, integral length ~ dx / (-ln a).
    a, n, ny, nx = 0.8, 20, 30, 400
    x = np.zeros((n, 1, ny, nx))
    x[..., 0] = rng.normal(size=(n, 1, ny))
    for i in range(1, nx):
        x[..., i] = a * x[..., i - 1] + np.sqrt(1 - a**2) * rng.normal(size=(n, 1, ny))
    fluid = np.ones((ny, nx), dtype=bool)
    r = ce.two_point_correlation(x, fluid, 30, -1)
    assert r.shape == (1, 31)
    np.testing.assert_allclose(r[0, :4], a ** np.arange(4), atol=0.03)
    # Along y the columns are independent: R(1) ~ 0.
    assert abs(ce.two_point_correlation(x, fluid, 3, -2)[0, 1]) < 0.05
    length = ce.integral_length(r, 4.0)
    assert length.shape == (1,)
    assert length[0] == pytest.approx(4.0 * (0.5 + a / (1 - a)), rel=0.15)
    # A building cell drops out of the pairs, not the whole row.
    fluid[:, 10] = False
    assert np.isfinite(ce.two_point_correlation(x, fluid, 3, -1)).all()


def test_integral_length_zero_crossing() -> None:
    r = np.array([1.0, 0.5, -0.5, 0.2])
    # trapezoid 0..1 = 0.75 dx, then half of (0.5 x 0.5 dx) to the crossing.
    assert ce.integral_length(r[None], 1.0)[0] == pytest.approx(0.75 + 0.125)


def test_bulk_values() -> None:
    fluid = _fluid()
    f = np.zeros((2, 3, NZ, NY, NX), dtype=np.float32)
    f[:, 0] = 3.0
    f[:, 1] = 3.0
    b = ce.bulk_values(f, fluid, [0, 5])
    np.testing.assert_allclose(b["speed"], np.sqrt(18.0), rtol=1e-6)
    np.testing.assert_allclose(b["direction"], 45.0)


def test_histories() -> None:
    torch = pytest.importorskip("torch")
    base = torch.tensor([[10.0, 6.0], [12.0, 7.0], [14.0, 8.0]])
    h = ce._histories(base, [5.0, 9.0], 1)
    assert h.shape == (2, 3, 2)
    assert (h[:, :, 0] == 14.0).all()
    assert (h[0, :, 1] == 5.0).all() and (h[1, :, 1] == 9.0).all()


def test_evaluate_geometry_floor_and_dispersion() -> None:
    rng = np.random.default_rng(4)
    fluid = _fluid()
    real = _ensemble(rng, 32)
    stacks = {
        "real": real,
        "generated": _ensemble(rng, 32, scale=0.5),
        "ae_recon": real + 0.05 * rng.normal(size=real.shape).astype(np.float32),
    }
    result, ds = ce.evaluate_geometry(stacks, fluid, SPACING, _cfg(), 0)
    gen, ae = result["scalars"]["generated"], result["scalars"]["ae_recon"]
    assert gen["std_ratio_uvw"] == pytest.approx(0.5, abs=0.05)
    assert gen["ssr_uvw"] < 0.8
    assert gen["crps_ratio_uvw"] > 1.0
    assert ae["std_ratio_uvw"] == pytest.approx(1.0, abs=0.05)
    assert ae["energy_distance_rel"] < gen["energy_distance_rel"]
    # Under-dispersed: the members pile up in the outer rank bins.
    assert gen["rank_outer_u"] > result["scalars"]["real"]["rank_outer_u"] + 0.1
    half = result["split_half"]
    assert half["real"]["std_ratio_uvw"]["mean"] == pytest.approx(1.0, abs=0.1)
    assert half["generated"]["std_ratio_uvw"]["mean"] < 0.6
    conv = result["convergence"]
    assert set(conv["real"]) == {"2", "4", "8"}
    assert (
        conv["generated"]["8"]["ssr_uvw"]["mean"] < conv["real"]["8"]["ssr_uvw"]["mean"]
    )
    assert ds["plane_h"].shape == (3, 2, 4, 2, NY, NX)
    assert ds["plane_xz"].shape == (3, 2, 4, NZ, NX)
    assert ds["rank_band"].shape == (3, 4, 3, 4)
    assert ds["rank_all"].sel(source="real").sum() == 32 * result["num_points"] * 4
    np.testing.assert_allclose(ds["fluid_xz"].values, fluid[:, 3])  # tallest at y=3
    assert ds["profile_reynolds"].shape == (3, 3, 3, NZ)
    # The tke profile of the half-spread generator is a quarter of the real one.
    tke = ds["profile_tke"]
    ratio = np.nanmean(tke.sel(source="generated") / tke.sel(source="real"))
    assert ratio == pytest.approx(0.25, abs=0.05)
    assert np.isfinite(ds["integral_length"].values).all()


def test_ensemble_moments_match_ge() -> None:
    from neural_surrogates import generator_evaluation as ge

    rng = np.random.default_rng(5)
    fluid = _fluid()
    f = _ensemble(rng, 7)
    a, b = ce.ensemble_moments(f, fluid), ge.ensemble_moments(f, fluid)
    np.testing.assert_allclose(a["mean"], b["mean"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(a["var"], b["var"], rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(a["z"], b["z"])
    assert a["n"] == 7 and a["nz"] == NZ


def test_two_point_correlation_matches_direct() -> None:
    rng = np.random.default_rng(6)
    f = rng.normal(size=(3, 2, 9, 11))
    fluid = rng.random((9, 11)) > 0.2
    for axis in (-1, -2):
        r = ce.two_point_correlation(f, fluid, 4, axis)
        for lag in range(5):
            if axis == -1:
                a, b = f[..., :, : 11 - lag], f[..., :, lag:]
                both = fluid[:, : 11 - lag] & fluid[:, lag:]
            else:
                a, b = f[..., : 9 - lag, :], f[..., lag:, :]
                both = fluid[: 9 - lag] & fluid[lag:]
            a, b = a[..., both], b[..., both]
            want = (a * b).sum(axis=(0, 2)) / np.sqrt(
                (a * a).sum(axis=(0, 2)) * (b * b).sum(axis=(0, 2))
            )
            np.testing.assert_allclose(r[:, lag], want, rtol=1e-10)


def test_figures_and_tables(tmp_path) -> None:
    import json

    import plot_fm_ensemble as pe
    import style
    import xarray as xr

    style.apply_style()
    rng = np.random.default_rng(7)
    fluid = _fluid()
    root = tmp_path / "fm_ensemble"
    root.mkdir()
    cfg = _cfg()
    cfg.ensemble_sizes = [2, 4, 8, 16]
    for sample, seen in ((0, True), (3, False)):
        real = _ensemble(rng, 32)
        stacks = {
            "real": real,
            "generated": _ensemble(rng, 32, scale=0.8),
            "ae_recon": real + 0.05 * rng.normal(size=real.shape).astype(np.float32),
        }
        result, ds = ce.evaluate_geometry(stacks, fluid, SPACING, cfg, sample)
        result |= {
            "sample": sample,
            "traj": sample,
            "geometry": f"XX-YY-V{sample}_d00",
            "seen_in_training": seen,
            "num_steps": 50,
            "sampler": "euler",
            "conditioning": {
                "params": ["inflow_angle", "velocity_magnitude"],
                "history_rows": [[10.0, 6.0]] * 12,
            },
        }
        (root / f"sample_{sample:04d}.json").write_text(
            json.dumps(ce.to_native(result))
        )
        ds.to_netcdf(root / f"sample_{sample:04d}.nc")
        n = 10
        xr.Dataset(
            {
                "sweep": (("condition",), ["speed"] * 5 + ["angle"] * 5),
                "speed_in": (("condition",), [5, 6, 7, 8, 9] + [6] * 5),
                "angle_in": (("condition",), [10] * 5 + [-40, -20, 0, 20, 40]),
                "bulk_speed": (
                    ("condition", "band_bulk", "draw"),
                    rng.random((n, 2, 4)) + 5,
                ),
                "bulk_direction": (
                    ("condition", "band_bulk", "draw"),
                    rng.random((n, 2, 4)),
                ),
                "profile_speed": (("condition", "z"), rng.random((n, NZ))),
            },
            coords={"band_bulk": ["pedestrian", "above"]},
            attrs={"sample": sample, "speed_ref": 6.0, "angle_ref": 10.0},
        ).to_netcdf(root / f"cond_{sample:04d}.nc")
    summary = ce.summarize(root)
    assert summary["n"] == {"all": 2, "unseen": 1, "seen": 1}
    gen = summary["all"]["generator"]
    assert set(gen) >= {
        "rmse_mu_half",
        "bias_mu",
        "rho_tke",
        "ssr",
        "ri_speed",
        "crps_ratio",
        "ed",
    }
    assert gen["rho_tke"][0] == pytest.approx(0.64, abs=0.08)  # 0.8^2
    assert summary["all"]["udales"]["bias_mu"] == [0.0, 0.0]
    (root / "summary.json").write_text(json.dumps(summary))
    res, dss, cond = pe.read_results(root)
    figs = tmp_path / "figs"
    info = pe.plot_maps(res[1], dss[1], [2.0], "X", figs / "maps.pdf")
    assert info["vertical_exaggeration"] == 2.0
    pe.plot_turbulence(res, dss, figs / "turb.pdf")
    pe.plot_conditioning(res, dss, cond, figs / "cond.pdf")
    assert len(list(figs.glob("*.pdf"))) == 3
    ri = pe.band_reliability(dss)
    assert set(ri) > {"all"} and all(0 <= v <= 2 for v in ri.values())
    table = pe.summary_table(res, summary)
    assert table.count(r"\\") == 1 + 7 and "nan" not in table and "CRPS" not in table
    single = {
        "trajectories": [
            {"traj": r["traj"], "scalars": {"generated": {"w1": 0.05, "lsd": -1.5}}}
            for r in res
        ]
    }
    per = pe.per_geometry_table(res, summary, single)
    assert "Unseen (1)" in per and r"\checkmark" in per and "$-$1.50" in per


def test_num_formatting() -> None:
    import plot_fm_ensemble as pe

    assert pe.num(-0.0004, 3) == "0.000"
    assert pe.num(-0.25, 2) == "$-$0.25"
    assert pe.num(float("nan"), 2) == "--"


def test_q_criterion_solid_rotation_and_strain() -> None:
    z, y, x = np.meshgrid(*(np.arange(5.0),) * 3, indexing="ij")
    rot = np.stack([-y, x, 0 * z])  # omega_z = 2: Q = 0.5 * 2 = 1
    strain = np.stack([x, -y, 0 * z])  # pure strain: Q = -1
    assert ce.q_criterion(rot, (1.0, 1.0, 1.0))[2, 2, 2] == pytest.approx(1.0)
    assert ce.q_criterion(strain, (1.0, 1.0, 1.0))[2, 2, 2] == pytest.approx(-1.0)


def test_evaluate_states_floor_and_dispersion() -> None:
    rng = np.random.default_rng(6)
    fluid = _fluid()
    real = _ensemble(rng, 32)
    stacks = {
        "real": real,
        "generated": _ensemble(rng, 32, scale=0.5),
        "ae_recon": real + 0.05 * rng.normal(size=real.shape).astype(np.float32),
    }
    result, ds = ce.evaluate_states(stacks, fluid, SPACING, 2.0, _cfg(), 0)
    half = {
        a: {k: v["mean"] for k, v in result["split_half"][a].items()} for a in ce.ARMS
    }
    assert result["k_c"] == 3 and result["levels_m"] == [2.0, 14.0]
    for key in ("pdf_w1_vel", "pdf_w1_vort"):
        assert half["real"][key] < half["ae_recon"][key] < half["generated"][key]
    for key in ("vort_tail_ratio", "vortex_volume_ratio"):
        assert half["real"][key] == pytest.approx(1.0, abs=0.1)
        assert half["generated"][key] < 0.8
    assert half["real"]["spec_lsd"] < half["generated"]["spec_lsd"]
    # Half the spread: W1 = |s_1 - s_2| E|Z| / u_ref = 0.5 sqrt(2/pi) / 2.
    assert result["full"]["generated"]["pdf_w1_vel"] == pytest.approx(0.2, rel=0.1)
    assert ds["hist_vel"].shape == (3, 2, 3, len(ce.VEL_EDGES) - 1)
    assert ds["spectrum"].sizes["k"] == NY // 2
    assert (np.diff(ds["q_ccdf"].values, axis=-1) <= 0).all()
