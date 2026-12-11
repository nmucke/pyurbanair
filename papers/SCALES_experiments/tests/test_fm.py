"""Generator results: metric helpers, the per-trajectory accumulator, the
summary and every figure / table, on tiny synthetic fields (no GPU, model
weights or data)."""

from __future__ import annotations

import json
import pathlib

import compute_fm as cf
import numpy as np
import pytest
import xarray as xr
from neural_surrogates import generator_evaluation as ge
from omegaconf import OmegaConf

NZ, NY, NX = 8, 16, 20
SPACING = (4.0, 4.0, 4.0)
Z = 2.0 + 4.0 * np.arange(NZ)
T, SEEDS = 4, 2
SWEEP = {"euler": [2, 50], "heun": [1]}


def _fluid() -> np.ndarray:
    fluid = np.ones((NZ, NY, NX), dtype=bool)
    fluid[:3, 4:9, 5:10] = False  # one building, 3 levels tall
    return fluid


def _fields(
    rng: np.random.Generator, n: int, scale: float = 1.0, shift: float = 0.0
) -> np.ndarray:
    base = np.linspace(1.0, 5.0, NZ)[None, :, None, None]
    f = scale * rng.normal(size=(n, 3, NZ, NY, NX))
    f[:, 0] += base
    return (f + shift).astype(np.float32)


# --- pure helpers ---------------------------------------------------------


def test_select_and_shift_times() -> None:
    assert cf.select_times(120, 4) == [24, 48, 71, 95]
    assert cf.shifted_times([24, 115], 6, 120) == [30, 109]


def test_level_cells_weights_sum_to_fluid_cells() -> None:
    fluid = _fluid()
    cells, lev, wt = cf.level_cells(fluid, 50, np.random.default_rng(0))
    assert fluid.reshape(-1)[cells].all()
    np.testing.assert_allclose(np.bincount(lev, weights=wt), fluid.sum(axis=(1, 2)))
    assert np.bincount(lev).max() == 50


def test_weighted_w1() -> None:
    rng = np.random.default_rng(1)
    a = rng.normal(size=2000)
    assert cf.weighted_w1(a, a + 0.3) == pytest.approx(0.3, rel=1e-9)
    b = rng.normal(size=1500)
    assert cf.weighted_w1(a, b) == pytest.approx(ge.wasserstein_1(a, b), rel=1e-9)
    # Integer weights act like repeated values.
    w = rng.integers(1, 4, size=a.size)
    assert cf.weighted_w1(a, b, w) == pytest.approx(
        ge.wasserstein_1(np.repeat(a, w), b), rel=1e-9
    )


def test_pair_distances_and_draw_stats() -> None:
    fluid = _fluid()
    f = np.zeros((3, 3, NZ, NY, NX))
    f[1] += 1.0
    f[2] += 3.0
    d, lag = cf.pair_distances(f, fluid)
    np.testing.assert_allclose(d, [1.0, 3.0, 2.0])
    np.testing.assert_array_equal(lag, [1, 2, 1])
    draws = np.stack([f[:2], f[1:]])  # (S=2, T=2, ...)
    st = cf.draw_stats(draws, fluid)
    np.testing.assert_allclose(st["pair_dist"], [[1.0], [2.0]])
    # Unbiased variance of (0, 1) and (1, 3): 0.5 and 2, mean 1.25.
    np.testing.assert_allclose(st["var"], 1.25)


def test_profiles_from_sums() -> None:
    rng = np.random.default_rng(2)
    fluid = _fluid()
    f = _fields(rng, 5)
    m = fluid[None].astype(float)
    s, s2 = (f * m).sum(axis=(3, 4)), (f.astype(float) ** 2 * m).sum(axis=(3, 4))
    p = cf.profile_from_sums(s, s2, fluid.sum(axis=(1, 2)).astype(float))
    ref = ge.profiles(f, fluid)
    np.testing.assert_allclose(p["mean"], ref["mean"], rtol=1e-6)
    np.testing.assert_allclose(p["rms"], ref["rms"], rtol=1e-5)


# --- accumulator, scalars, summary ------------------------------------------


def make_trajectory(traj: int, rng: np.random.Generator) -> tuple[xr.Dataset, dict]:
    fluid = _fluid()
    cells, lev, wt = cf.level_cells(fluid, 30, rng)
    times = list(range(10, 10 + 2 * T, 2))
    real = _fields(rng, T)
    acc = cf.TrajectoryAccumulator(real, fluid, SPACING, Z, cells, lev, wt, times)
    for o in (1, 6):
        acc.add_shift(o, _fields(rng, T), [t + o for t in times])
    acc.add("ae_recon", -1, real + 0.01, times)
    scale = {
        "generated": 0.9,
        "const_history": 0.8,
        "shuffled_history": 0.9,
        "mean_inflow": 0.9,
    }
    for src in cf.SEEDED:
        shift = 1.0 if src == "mean_inflow" else 0.0
        acc.add_draws(
            src, np.stack([_fields(rng, T, scale[src], shift) for _ in range(SEEDS)])
        )
    for how, ks in SWEEP.items():
        for k in ks:
            acc.add(f"{how}{k}", 0, _fields(rng, T, 0.3 if k < 5 else 0.9), times)
    d = 6
    lat = {
        n: ge.latent_moments(rng.normal(size=(T, d, 2, 2, 2))) for n in ("real", "gen")
    }
    return (
        acc.dataset(
            {
                "traj": traj,
                "geometry": f"XX-YY-U{traj}_d00",
                "sample": f"sample_{traj:04d}",
                "inflow_speed_mean": 6.0,
                "inflow_angle_mean": 10.0,
                "spinup_time_s": 600.0 + 100 * traj,
                "num_steps": 50,
                "sampler": "euler",
                "num_noise_seeds": SEEDS,
            },
            latents=lat,
        ),
        lat,
    )


def test_accumulator_and_scalars() -> None:
    rng = np.random.default_rng(3)
    ds, _ = make_trajectory(0, rng)
    assert (ds["sample_source"].values == "generated").sum() == SEEDS * T
    assert ds["draw_pair_dist"].shape == (len(cf.SEEDED), T, 1)
    sc = cf.trajectory_scalars(ds, 6)
    assert sc["real"]["profile_rmse"] == pytest.approx(0.0, abs=1e-12)
    assert sc["real"]["w1"] == pytest.approx(0.0, abs=1e-12)
    assert sc["real"]["div_ratio"] == pytest.approx(1.0)
    assert sc["real"]["tke_ratio"] == pytest.approx(1.0)
    # The AE row is the truth + 1 cm/s: W1 and mean-profile RMSE = 0.01.
    assert sc["ae_recon"]["profile_rmse"] == pytest.approx(0.01, rel=1e-3)
    assert sc["ae_recon"]["w1"] == pytest.approx(0.01, abs=2e-3)
    # Mean inflow is shifted by 1 m/s everywhere.
    assert sc["mean_inflow"]["profile_rmse"] == pytest.approx(1.0, abs=0.1)
    assert sc["generated"]["profile_rmse"] < 0.2
    for key in (
        "spread",
        "short_var_ratio",
        "profile_rmse_seed_std",
        "lsd",
        "stress_rmse",
    ):
        assert key in sc["generated"]
    # Fields at 0.8 x the noise: variance ratio near 0.64 vs independent noise.
    assert sc["const_history"]["short_var_ratio"] == pytest.approx(0.64, rel=0.1)
    assert "spread" not in sc["ae_recon"]


def make_results(root: pathlib.Path, n_traj: int = 3) -> None:
    """A complete synthetic results/fm (traj files, latents, slices, timing)."""
    rng = np.random.default_rng(0)
    out, bulk = root / "fm", root / "latents"
    (out / "traj").mkdir(parents=True)
    bulk.mkdir(parents=True)
    fluid = _fluid()
    y, x = 2.0 + 4.0 * np.arange(NY), 2.0 + 4.0 * np.arange(NX)
    for t in range(n_traj):
        ds, lat = make_trajectory(t, rng)
        ds.to_netcdf(out / "traj" / f"traj_{t:02d}.nc")
        np.savez(
            bulk / f"latent_traj_{t:02d}.npz",
            **{f"real_{k}": v for k, v in lat["real"].items()},
            **{f"gen_{k}": v for k, v in lat["gen"].items()},
        )
        real = _fields(rng, 1)[0]
        cf.write_slices(
            cf.slices_dataset(
                {
                    "setup": "realistic",
                    "traj": t,
                    "geometry": f"XX-YY-U{t}_d00",
                    "time_index": 60,
                    "time_s": 300.0,
                    "inflow_angle_deg": 15.0,
                    "inflow_speed": 6.0,
                    "dx": 4.0,
                    "dy": 4.0,
                    "dz": 4.0,
                },
                Z,
                y,
                x,
                [2.0, 10.0, 30.0],
                fluid,
                real,
                real + 0.1,
                _fields(rng, 4),
                _fields(rng, 5),
                3,
            ),
            out / "slices" / f"realistic_traj_{t:02d}.nc",
        )
    rows = [
        {
            "sampler": h,
            "num_steps": k,
            "nfe": k * (2 if h == "heun" else 1),
            "seconds_per_sample": 0.01 * k + 0.3,
            "peak_gib": 1.0,
        }
        for h, ks in SWEEP.items()
        for k in ks
    ]
    ens = {
        "generator": {
            k: [0.5, 0.1]
            for k in ("rmse_mu_half", "bias_mu", "rho_tke", "ssr", "ri_speed")
        },
        "udales": {
            k: [1.0, 0.0]
            for k in ("rmse_mu_half", "bias_mu", "rho_tke", "ssr", "ri_speed")
        },
    }
    (root / "fm_ensemble").mkdir()
    (root / "fm_ensemble" / "summary.json").write_text(
        json.dumps({"all": ens, "unseen": ens, "seen": ens})
    )
    (out / "timing.json").write_text(
        json.dumps(
            {
                "rows": rows,
                "ae_seconds": 0.25,
                "ae_peak_gib": 0.5,
                "weights_gib": 0.3,
                "device": "cpu",
                "grid": [NZ, NY, NX],
                "traj": 0,
                "batch_size": 1,
                "repeats": 3,
            }
        )
    )


def _cfg(tmp_path: pathlib.Path) -> OmegaConf:
    return OmegaConf.create(
        {
            "seed": 0,
            "data_dir": str(tmp_path / "no_data"),
            "results_dir": str(tmp_path / "results"),
            "figures_dir": str(tmp_path / "figures"),
            "tables_dir": str(tmp_path / "tables"),
            "generator": {
                "model_dir": str(tmp_path / "no_model"),
                "num_noise_seeds": SEEDS,
                "reference_offset": 6,
                "reference_offsets": [1, 6],
                "n_bins": 20,
                "snapshots_per_trajectory": T,
                "values_per_level": 30,
                "sweep": SWEEP,
                "bulk_dir": str(tmp_path / "results" / "latents"),
            },
            "figures": {
                "time_index": 60,
                "heights_m": [30.0],
                "sample_trajectories": [0, 1],
            },
        }
    )


def test_summarize_and_plot_everything(tmp_path: pathlib.Path) -> None:
    import plot_fm

    make_results(tmp_path / "results")
    cfg = _cfg(tmp_path)
    s = cf.summarize(cfg, tmp_path / "results" / "fm", tmp_path / "results" / "latents")
    assert s["num_trajectories"]["all"] == 3
    a = s["across"]["all"]
    assert a["real"]["w1"]["mean"] == pytest.approx(0.0, abs=1e-12)
    assert (
        a["mean_inflow"]["profile_rmse"]["mean"]
        > a["generated"]["profile_rmse"]["mean"]
    )
    assert s["spinup_time_s"]["max"] == 800.0
    pooled = xr.load_dataset(tmp_path / "results" / "fm" / "pooled.nc")
    assert pooled["mean"].sel(group="generated:-1").shape == (3, NZ)
    assert pooled["lat_eig_real"].size == 6

    plot_fm.run(cfg)
    figs = tmp_path / "figures"
    for name in ("fm_step_sweep", "fm_profiles", "fm_spectra", "fm_samples"):
        assert (figs / f"{name}.pdf").stat().st_size > 0, name
        assert (figs / f"{name}.png").exists()
    assert pooled["traj_rms"].sel(group="generated:-1").shape == (3, 3, NZ)
    tables = tmp_path / "tables"
    main = (tables / "fm_accuracy.tex").read_text()
    assert (
        r"\begin{tabular}" in main
        and "begin{table}" not in main
        and "textbf" not in main
    )
    # header, two block titles, 3 + 3 metric rows
    assert main.count(r"\\") == 1 + 2 + 3 + 3
    text = (tables / "fm_statistics.tex").read_text()
    assert r"\bottomrule" in text and "nan" not in text
    # two header lines, uDALES, autoencoder, generator and three ablations
    assert text.count(r"\\") == 2 + 6
    for name in ("fm_conditioning", "fm_latent", "fm_training"):
        assert not (figs / f"{name}.pdf").exists(), name
    assert not (tables / "fm_cost.tex").exists()
    assert "pm$.0" not in main and "cm/s" not in main


def test_pm_drops_zero_std() -> None:
    import plot_fm

    assert plot_fm.pm(1.0, 0.004, 2) == "1.00"
    assert plot_fm.pm(0.0741, 0.0302, 3) == r"0.074{\scriptsize$\pm$0.030}"
