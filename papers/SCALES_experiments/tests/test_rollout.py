"""Rollout results: the comparison config, the per-trajectory reductions and
every figure / table, from synthetic run dirs (no GPU, weights or data)."""

from __future__ import annotations

import pathlib

import compute_rollout as cr
import numpy as np
import plot_rollout as pr
import pytest
import xarray as xr
import yaml
from omegaconf import OmegaConf

N, NZ, NY, NX, NKH, NBIN, NS = 10, 6, 8, 12, 5, 7, 3


def _model_dir(root: pathlib.Path, name: str, data: str) -> str:
    d = root / name
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(
        yaml.safe_dump(
            {"dataset": {"root_dir": f"/x/{data}"}, "architecture": {"_target_": "a.B"}}
        )
    )
    return str(d)


def _cfg(tmp_path: pathlib.Path) -> OmegaConf:
    w = tmp_path / "w"
    real = [
        {
            "name": "SCALES",
            "dir": _model_dir(w, "dft_b_r", "real"),
            "regime": "pre-trained",
        },
        {
            "name": "SCALES-S",
            "dir": _model_dir(w, "dft_s_r", "real"),
            "regime": "pre-trained",
        },
        {
            "name": "Local-FNO",
            "dir": _model_dir(w, "lfno_r", "real"),
            "regime": "pre-trained",
        },
    ]
    bcn = [
        {"name": "SCALES (zero-shot)", "dir": real[0]["dir"], "regime": "zero-shot"},
        {"name": "Local-FNO (zero-shot)", "dir": real[2]["dir"], "regime": "zero-shot"},
        {
            "name": "Local-FNO (fine-tuned)",
            "dir": _model_dir(w, "lfno_b", "bcn"),
            "regime": "fine-tuned",
        },
    ]
    return OmegaConf.create(
        {
            "device": "cpu",
            "split": "test",
            "results_dir": str(tmp_path / "results"),
            "figures_dir": str(tmp_path / "figures"),
            "tables_dir": str(tmp_path / "tables"),
            "rollout": {
                "max_steps": N,
                "bulk_dir": str(tmp_path / "bulk"),
                "inlet_turbulence": {"enabled": True, "seed": None, "apply": "output"},
                "periodic_y": True,
                "metrics": {
                    "acc_threshold": 0.5,
                    "pedestrian_level": 0,
                    "horizons": [1, 5],
                },
                "slice_leads": [1, N],
                "table_leads": [2, N],
                "plot": {
                    "main_exclude": ["SCALES-S"],
                    "full_exclude": {"barcelona": ["SCALES-S"]},
                    "main_case": ["realistic", 0],
                    "main_models": ["SCALES", "Local-FNO"],
                    "main_lead": 2,
                    "main_table_leads": [5, 10],
                    "slice_leads": [2, N],
                    "spectra_lead": N,
                    "init_names": {},
                    "slice_cases": {
                        "realistic": {"sample": 1, "models": ["SCALES", "Local-FNO"]},
                        "barcelona": {
                            "sample": 0,
                            "models": [
                                "SCALES (zero-shot)",
                                "Local-FNO (zero-shot)",
                                "Local-FNO (fine-tuned)",
                            ],
                        },
                    },
                },
                "setups": {
                    "realistic": {
                        "title": "UrbanTALES test",
                        "data_dir": "data",
                        "solver_seconds_per_step": None,
                        "figure_samples": [0, 1],
                        "models": real,
                    },
                    "barcelona": {
                        "title": "Barcelona",
                        "data_dir": "bdata",
                        "solver_seconds_per_step": 12.0,
                        "figure_samples": [0],
                        "models": bcn,
                    },
                },
            },
        }
    )


def test_comparison_config(tmp_path: pathlib.Path) -> None:
    cfg = _cfg(tmp_path)
    out = cr.comparison_config(cfg, "barcelona")
    assert out.paths.results_dir == str(tmp_path / "results" / "rollout" / "barcelona")
    assert len(out.models) == 3 and out.max_steps == N and out.data_dir == "bdata"
    assert out.inlet_turbulence.enabled and out.inlet_turbulence.seed is None
    assert out.periodic_y and out.figures.sample == 0
    # SCALES gets comparison.yaml's per-architecture defaults (replace mode)
    assert out.model_defaults.TadpoleTimeStepper.inlet_turbulence.mode == "replace"
    assert dict(out.display_names) == {
        "dft_b_r": "SCALES (zero-shot)",
        "lfno_r": "Local-FNO (zero-shot)",
        "lfno_b": "Local-FNO (fine-tuned)",
    }
    assert (
        out.regimes.lfno_b == "fine-tuned"
        and out.metrics.solver_seconds_per_step == 12.0
    )
    # one training-data group per run_models.py call
    groups = {e["group"] for e in cr.model_entries(cfg, "barcelona")}
    assert groups == {"real", "bcn"}
    only = cr.comparison_config(cfg, "barcelona", group="bcn")
    assert list(only.models) == [cfg.rollout.setups.barcelona.models[2].dir]
    assert "defaults" not in out


def test_plane_row_through_tallest_building() -> None:
    fluid = np.ones((NZ, NY, NX), dtype=bool)
    fluid[:3, 1, 2:9] = False  # long low block
    fluid[:5, 4, 6] = False  # the tallest roof, at rows 4 and 6
    fluid[:5, 6, 6] = False
    fluid[:2, 6, 1:4] = False  # row 6 cuts more building cells
    assert cr.plane_row(fluid) == 6


def test_reductions() -> None:
    rng = np.random.default_rng(0)
    truth = rng.normal(size=(4, 3, NZ, NY, NX)).astype(np.float32) + 2.0
    pred = truth + 0.5  # constant error 0.5 in every component
    fluid = np.ones((NZ, NY, NX), bool)
    fluid[0, :2] = False
    fluid[1] = False  # an all-solid level
    err2 = ((pred - truth) ** 2).sum(axis=1)
    lev = cr.level_rmse(err2, fluid)
    assert lev.shape == (4, NZ) and np.isnan(lev[:, 1]).all()
    np.testing.assert_allclose(lev[:, [0, 2, 3]], 0.5, rtol=1e-6)
    bins = np.zeros((NZ, NY, NX), int)
    bins[3:] = 2
    b = cr.binned_rmse(err2, bins, fluid, 3)
    np.testing.assert_allclose(b[:, [0, 2]], 0.5, rtol=1e-6)
    assert np.isnan(b[:, 1]).all()
    rel = cr.relative_l2(pred, truth, fluid)
    ref = np.sqrt(
        (np.where(fluid, err2, 0).sum(axis=(1, 2, 3)))
        / np.where(fluid, (truth**2).sum(1), 0).sum(axis=(1, 2, 3))
    )
    np.testing.assert_allclose(rel, ref, rtol=1e-6)
    stats = cr.pedestrian_stats(pred, 0)
    speed = np.sqrt((pred[:, :, 0].astype(float) ** 2).sum(axis=1))
    np.testing.assert_allclose(stats["mean_speed"], speed.mean(axis=0), rtol=1e-6)
    np.testing.assert_allclose(
        stats["tke"],
        0.5 * truth[:, :, 0].astype(float).var(axis=0).sum(axis=0),
        rtol=1e-5,
    )
    assert cr.masked_rmse(np.ones(4), np.zeros(4), np.array([1, 0, 1, 0], bool)) == 1.0


def test_table_helpers() -> None:
    t = 5.0 * np.arange(1, 11)
    assert pr.window_mask(t, "win", 12.0).all()
    assert pr.window_mask(t, "h1", 12.0).sum() == 2  # 5 s, 10 s
    assert np.flatnonzero(pr.window_mask(t, "L3", 12.0)).tolist() == [2]
    c = np.array([[3.0, 4.0, 0.0], [1.0, 1.0, 1.0]])
    np.testing.assert_allclose(
        pr.aggregate(c, np.array([1, 1, 0], bool), "rms"), [np.sqrt(12.5), 1.0]
    )
    np.testing.assert_allclose(pr.aggregate(c, np.ones(3, bool), "mean"), [7 / 3, 1.0])
    acc = np.array([[0.9, 0.6, 0.4], [0.9, 0.8, 0.7]])
    h, cens = pr.acc_horizon(acc, np.array([5.0, 10.0, 15.0]), 0.5)
    assert h.tolist() == [15.0, 15.0] and cens.tolist() == [False, True]
    rng = np.random.default_rng(3)
    base = rng.random(8)
    vals = {"a": base, "b": base + 0.5 + 0.01 * rng.random(8), "c": base + 1.0}
    assert pr.significant_best(vals, "min") == {"a"}
    assert (
        pr.significant_best(vals, "min", floor=np.full(8, 0.6)) == set()
    )  # below the floor
    assert (
        pr.significant_best({"a": base, "b": base + 0.01 * rng.normal(size=8)}, "min")
        == set()
    )
    assert pr.significant_best({"a": base - 1.0, "b": base + 3.0}, 0.0) == {
        "a"
    }  # |value - 0|
    assert pr.decimals([0.0123, 0.02]) == 4 and pr.decimals([12.3]) == 1
    assert (
        pr.cell(np.array([1.0, 3.0]), 1, bold=True)
        == r"\textbf{2.0{\scriptsize$\pm$1.0}}"
    )
    assert (
        pr.cell(np.array([1.0, 2.0, 9.0]), 1, spread="range")
        == r"2.0{\scriptsize\,[1.0, 9.0]}"
    )
    assert pr.ge(r"\textbf{5}") == r"\textbf{$\ge$5}"
    assert pr.number(-0.001, 2) == "0.00"
    # a bold mean that prints like another model's gets one more digit
    tie = {"a": np.array([1.04, 1.04]), "b": np.array([1.01, 1.01])}
    assert (
        pr.untie(tie, ["a", "b"], {"b"}, 1) == 2
        and pr.untie(tie, ["a", "b"], set(), 1) == 1
    )
    assert pr.inside_runs(np.array([1, 1, 1, 0, 1, 0, 1, 1, 1], bool)).tolist() == [
        1,
        1,
        1,
        0,
        0,
        0,
        1,
        1,
        1,
    ]


def _run_dir(cfg: OmegaConf, key: str, rng: np.random.Generator) -> None:
    """What compute_rollout.py leaves for plot_rollout.py."""
    run_dir = pathlib.Path(cfg.results_dir) / "rollout" / key
    entries = cr.model_entries(cfg, key)
    labels = [e["label"] for e in entries]
    run_dir.mkdir(parents=True)
    OmegaConf.save(cr.comparison_config(cfg, key), run_dir / "config.yaml")
    (run_dir / "models.yaml").write_text(
        yaml.safe_dump(
            {
                lb: {
                    "model_dir": f"/m/{lb}",
                    "n_parameters": 10**6 * (i + 1),
                    "seconds_per_step": 0.1,
                }
                for i, lb in enumerate(labels)
            },
            sort_keys=False,
        )
    )
    sources = [*labels, "persistence", "truth"]
    S = len(sources)
    lead = np.arange(1, N + 1)
    growth = np.array([1.0 + i for i in range(S - 1)] + [np.nan])[:, None] * 0.05 * lead
    z = 4.0 * np.arange(NZ) + 2.0
    xr.Dataset(
        {
            **{
                f"spectrum_{v}": (("source", "lead", "kh"), rng.random((S, N, NKH)))
                for v in ("u", "w")
            },
            "pdf": (("source", "pdf_lead", "var", "bin"), rng.random((S, 2, 3, NBIN))),
            "pdf_bin_centre": (
                ("var", "bin"),
                np.tile(np.linspace(-1, 1, NBIN), (3, 1)),
            ),
            **{
                f"profile_{p}": (("source", "z"), rng.random((S, NZ)))
                for p in ("mean_u", "tke", "uw")
            },
        },
        coords={
            "source": sources,
            "lead": lead,
            "kh": np.geomspace(0.1, 3.0, NKH),
            "pdf_lead": [1, N],
            "var": ["u", "v", "w"],
            "z": z,
            "z_over_H": ("z", z / 8.0),
        },
    ).to_netcdf(run_dir / "metrics.nc")
    (run_dir / "per_sample").mkdir()
    (run_dir / "slices").mkdir()
    edges = np.array([0, 4, 8, np.inf])
    for s in range(NS):
        curves = {
            k: (("source", "lead"), growth * (1 + 0.1 * s))
            for k in (
                "rmse",
                "rel_l2",
                "rmse_pedestrian",
                "vorticity_rmse",
                "tke",
                "integral_length",
                "divergence_rms",
            )
        }
        curves |= {
            k: (("source", "lead"), 1 - growth) for k in ("acc", "acc_pedestrian")
        }
        for k in ("tke", "integral_length", "divergence_rms"):
            curves[k] = (("source", "lead"), np.where(np.isnan(growth), 1.0, growth))
        attrs = {
            "sample": s,
            "start": 1,
            "geometry": f"AA-BB-U{s}_d00",
            "seen_in_training": int(s == 0),
            "ny": NY,
            "nx": NX,
            "mean_building_height_m": 8.0,
            "inflow_speed_mean": 5.0,
            "inflow_angle_mean": 10.0,
            "ref_H": 8.0,
            "ref_u_ref": 2.0,
            "ref_T": 9.0,
            "ref_z_c": 18.0,
            **{
                f"stat_{k}__{src}": float(rng.random()) - (0.5 if "db" in k else 0)
                for k in (
                    "mean_u_rmse",
                    "tke_rmse",
                    "profile_rmse_uw",
                    "spectra_db_u_mid",
                    "spectra_db_u_near_cutoff",
                    "spectra_db_w_mid",
                    "wasserstein_u",
                )
                for src in [*labels, "persistence"]
            },
        }
        xr.Dataset(
            {
                **curves,
                "spectrum_u": (
                    ("source", "lead", "kh"),
                    rng.random((S, N, NKH + s))[:, :, : NKH + s],
                ),
                "rmse_level": (("source", "lead", "z"), rng.random((S, N, NZ))),
                "rmse_wall": (("source", "lead", "wall_bin"), rng.random((S, N, 3))),
                "ped_mean_speed_rmse": (("source",), rng.random(S)),
                "ped_tke_rmse": (("source",), rng.random(S)),
            },
            coords={
                "source": sources,
                "lead": lead,
                "lead_time": ("lead", 5.0 * lead),
                "kh": np.arange(NKH + s, dtype=float),
                "z": z,
                "wall_lo": ("wall_bin", edges[:-1]),
                "wall_hi": ("wall_bin", edges[1:]),
            },
            attrs=attrs,
        ).to_netcdf(run_dir / "per_sample" / f"sample_{s:04d}.nc")
    (run_dir / "skill").mkdir()
    ssrc = [*labels, "persistence", "timemean"]
    for s in range(NS):
        g = (
            np.array([1.0 + i for i in range(len(ssrc))])[:, None]
            * lead
            * (1 + 0.1 * s)
        )
        acc = 1 - 0.05 * g
        acc[-1] = np.nan  # the time mean has no anomaly
        xr.Dataset(
            {
                "nrmse": (("source", "lead"), g),
                "nrmse_ped": (("source", "lead"), 1.5 * g),
                "acc_full": (("source", "lead"), acc),
                "acc_ped_full": (("source", "lead"), acc),
                **{
                    f"profile_{k}_{h}": (("z",), rng.random(NZ))
                    for k in ("mean_u", "tke", "uw")
                    for h in ("first", "second")
                },
            },
            coords={"source": ssrc, "lead": lead},
            attrs={
                "sample": s,
                "u_in": 4.0,
                "floor_ped_speed_ms": 0.1,
                "trajectory_frames": 120,
            },
        ).to_netcdf(run_dir / "skill" / f"sample_{s:04d}.nc")
    fluid = np.ones((2, NY, NX), dtype=bool)
    fluid[0, 3:5, 4:7] = False
    fluid_xz = np.ones((NZ, NX), dtype=bool)
    fluid_xz[:3, 4:7] = False
    names = ["truth", *labels, "persistence"]
    for s in sorted(
        {
            int(cfg.rollout.plot.slice_cases[key].sample),
            *cfg.rollout.setups[key].figure_samples,
        }
    ):
        xr.Dataset(
            {
                "speed": (
                    ("source", "lead", "level", "y", "x"),
                    5 + rng.random((len(names), 2, 2, NY, NX)),
                ),
                "speed_xz": (
                    ("source", "lead", "height", "x"),
                    5 + rng.random((len(names), 2, NZ, NX)),
                ),
                "mean_speed_ped": (
                    ("source", "y", "x"),
                    5 + rng.random((len(names), NY, NX)),
                ),
                "fluid": (("level", "y", "x"), fluid),
                "fluid_xz": (("height", "x"), fluid_xz),
            },
            coords={
                "source": names,
                "lead": [2, N],
                "level": [0, 3],
                "z": ("level", [2.0, 14.0]),
                "height": z,
                "y": 4.0 * np.arange(NY),
                "x": 4.0 * np.arange(NX) + 2.0,
            },
            attrs={
                "sample": int(s),
                "geometry": "AA-BB-U0_d00",
                "seen_in_training": 0,
                "inflow_angle_deg": 10.0,
                "u_ref": 2.0,
                "y_vertical_m": 14.0,
                "y_vertical_index": 3,
                "dx": 4.0,
            },
        ).to_netcdf(run_dir / "slices" / f"sample_{int(s):04d}.nc")


def test_plot_rollout_renders_everything(tmp_path: pathlib.Path) -> None:
    rng = np.random.default_rng(0)
    cfg = _cfg(tmp_path)
    for key in cfg.rollout.setups:
        _run_dir(cfg, key, rng)
    pr.run(cfg)

    figures = tmp_path / "figures"
    stems = [
        "rollout_main",
        "rollout_curves",
        "rollout_profiles",
        "rollout_mean_speed",
        "rollout_wall_height",
        "rollout_slices_barcelona",
    ]
    for stem in stems:
        assert (figures / f"{stem}.pdf").stat().st_size > 0, stem
        assert (figures / f"{stem}.png").exists()
    assert sorted(p.stem for p in figures.glob("*.pdf")) == sorted(
        stems
    )  # exactly the paper's floats

    tables = tmp_path / "tables"
    main = (tables / "rollout_main.tex").read_text()
    body = [ln for ln in main.splitlines() if not ln.startswith("%")]
    assert body[1].startswith(r"\begin{tabular}{l") and body[-1] == r"\end{tabular}"
    rows = [
        r
        for r in body
        if r.endswith(r"\\") and "&" in r and not r.startswith(r"\multicolumn")
    ]
    names = [r.split(" & ")[0] for r in rows[2:]]
    # SCALES-S is left out of the main table; zero-shot / fine-tuned are marked
    assert names == [
        "SCALES",
        "Local-FNO",
        "Persistence",
        "Time mean",
        "uDALES floor",
        r"SCALES\,{\scriptsize ZS}",
        r"Local-FNO\,{\scriptsize ZS}",
        r"Local-FNO\,{\scriptsize FT}",
        "Persistence",
        "Time mean",
        "uDALES floor",
    ]
    assert all(r.count("&") == 5 for r in rows[1:])
    # nRMSE at lead 5 = 5 (1 + 0.1 s): 5.5 +- 0.4; SCALES beats Local-FNO in every trajectory: bold
    assert rows[2].startswith(r"SCALES & 1.0M & \textbf{5.5{\scriptsize$\pm$0.4}}")
    assert (
        "textbf" not in rows[4] and rows[5].split(" & ")[4] == "--"
    )  # persistence, time mean (no t_ACC)
    assert rows[6].endswith(r"2.5{\scriptsize$\pm$0.0} \\")  # floor: 100 * 0.1 / 4

    for key in cfg.rollout.setups:
        full = (tables / f"rollout_full_{key}.tex").read_text()
        assert full.count(r"\begin{tabular}") == full.count(r"\end{tabular}") == 1
        assert r"\begin{table}" not in full and r"\caption" not in full
        assert "Parameters" not in full and "Floor" in full and "Time mean" in full
        assert (
            "ACC$_\\mathrm{ped}$" not in full
            and "omega" not in full
            and "E_{w'}" not in full
        )
    assert "SCALES-S" not in (tables / "rollout_full_barcelona.tex").read_text()
    full = (tables / "rollout_full_realistic.tex").read_text()
    assert (
        r"nRMSE, 25\,s (\%) $\downarrow$" in full
        and r"$\to1$" in full
        and "median" not in full
    )
    # one per-trajectory table, a block per setup: window nRMSE of the models and the time mean only
    per = (tables / "rollout_per_trajectory.tex").read_text()
    assert per.count(r"\begin{tabular}") == 1 and "textbf" not in per
    assert (
        "AA-BB-U1" in per
        and "Barcelona 3" in per
        and "Persistence" not in per
        and "angle" not in per
    )
    assert r"\emph{UrbanTALES test} & SCALES & SCALES-S" in per and " & ZS & " in per


def test_values_reads_every_table_key(tmp_path: pathlib.Path) -> None:
    rng = np.random.default_rng(1)
    cfg = _cfg(tmp_path)
    _run_dir(cfg, "realistic", rng)
    res = pr.read_setup(pathlib.Path(cfg.results_dir) / "rollout" / "realistic")
    assert res["per"].sizes["sample"] == NS and res["T_mean"] == pytest.approx(9.0)
    for key, *_ in pr.FULL_ROWS:
        v = pr.values(res, key, "dft_b_r")
        assert v.shape == (NS,) and np.isfinite(v).all(), key
    assert np.isnan(pr.values(res, "t_acc", "timemean")).all()
    assert np.isfinite(pr.values(res, "nrmse@L5", "timemean")).all()
    np.testing.assert_allclose(pr.values(res, "ped_speed", "floor"), 100 * 0.1 / 4.0)
    # RMSE over t <= T-bar = 9 s: lead 1 (5 s) only
    np.testing.assert_allclose(
        pr.values(res, "nrmse@h1", "dft_b_r"), 1 + 0.1 * np.arange(NS)
    )


def test_skill_sums() -> None:
    rng = np.random.default_rng(2)
    truth = rng.normal(size=(3, 3, NZ, NY, NX)).astype(np.float32)
    mean = truth.mean(axis=0)
    mask = np.ones((NZ, NY, NX), bool)
    mask[0] = False
    sums = cr.anomaly_sums(truth, truth, mean, mask)
    np.testing.assert_allclose(sums[:, 0], 0.0)
    np.testing.assert_allclose(cr.acc_from_sums(sums), 1.0)
    flipped = cr.anomaly_sums(
        2 * mean - truth, truth, mean, mask
    )  # the anomaly reversed
    np.testing.assert_allclose(cr.acc_from_sums(flipped), -1.0, rtol=1e-6)
    assert np.isnan(
        cr.acc_from_sums(
            cr.anomaly_sums(np.broadcast_to(mean, truth.shape), truth, mean, mask)
        )
    ).all()
