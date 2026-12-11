"""Autoencoder accuracy: metrics, per-trajectory evaluation, aggregation and
figures/tables, on tiny synthetic fields (no GPU, model weights or data)."""

from __future__ import annotations

import json
import pathlib

import compute_ae as ca
import numpy as np
import plot_ae
import pytest
import xarray as xr
from omegaconf import OmegaConf

NZ, NY, NX = 8, 16, 20
DZ = DX = 4.0
SPACING = (DZ, DX, DX)
EDGES = np.array([0, 4, 8, 12, 16, np.inf])


def _fluid() -> np.ndarray:
    fluid = np.ones((NZ, NY, NX), dtype=bool)
    fluid[:3, 4:8, 5:9] = False  # a 12 m building
    return fluid


def _states(rng: np.random.Generator, n: int, noise: float = 0.1) -> tuple:
    truth = rng.normal(size=(n, 3, NZ, NY, NX)).astype(np.float32)
    truth[:, 0] += 5.0
    recon = truth + noise * rng.normal(size=truth.shape).astype(np.float32)
    return truth, recon


def test_with_speed_appends_norm():
    f = np.zeros((3, 1, 1, 2))
    f[0, ..., 0], f[1, ..., 0], f[2, ..., 1] = 3.0, 4.0, -2.0
    out = ca.with_speed(f)
    assert out.shape == (4, 1, 1, 2)
    np.testing.assert_allclose(out[3, 0, 0], [5.0, 2.0])


def test_metrics_from_sums_known_values():
    truth = np.array([[[[1.0, 2.0, 3.0, 4.0]]]])  # (V=1, z, y, x)
    recon = truth + np.array([1.0, -1.0, 1.0, -1.0])
    fluid = np.ones((1, 1, 4), dtype=bool)
    s = ca.snapshot_sums(truth, recon, fluid)
    m = ca.metrics_from_sums(s)
    np.testing.assert_allclose(m["rmse"], [1.0])
    np.testing.assert_allclose(m["rel_l2"], [np.sqrt(4 / 30)])
    np.testing.assert_allclose(m["r2"], [1 - 4 / 5])  # SST = 5
    # recon = (2, 1, 4, 3): same variance as the truth.
    np.testing.assert_allclose(ca.variance_ratio(s), [1.0])


def test_sums_ignore_solid_cells():
    truth = np.ones((1, 1, 1, 3))
    recon = np.array([[[[1.0, 1.0, 100.0]]]])
    fluid = np.array([[[True, True, False]]])
    s = ca.snapshot_sums(truth, recon, fluid)
    assert s["count"][0] == 2 and s["sse"][0] == 0.0
    lv = ca.level_sums(truth, recon, fluid)
    assert lv["sse"][0, 0] == 0.0 and lv["count"][0] == 2


def test_psnr_and_building_heights():
    assert ca.psnr(0.1, 10.0) == pytest.approx(40.0)
    h = ca.building_heights(_fluid(), DZ)
    assert h["max_building_height_m"] == 12.0
    assert h["mean_building_height_m"] == 12.0
    assert h["plan_area_fraction"] == pytest.approx(16 / (NY * NX))


def test_wall_distance_and_bins():
    fluid = np.ones((1, 1, 6), dtype=bool)
    fluid[0, 0, 0] = False
    d = ca.wall_distance(fluid, (4.0, 4.0, 4.0))
    np.testing.assert_allclose(d[0, 0], [0, 4, 8, 12, 16, 20])
    np.testing.assert_array_equal(ca.distance_bins(d, EDGES)[0, 0], [0, 0, 1, 2, 3, 4])
    assert np.isinf(ca.wall_distance(np.ones((2, 2, 2), bool), SPACING)).all()


def test_binned_sums_add_up_to_level_sums():
    rng = np.random.default_rng(0)
    fluid = _fluid()
    truth, recon = _states(rng, 1)
    t4, r4 = ca.with_speed(truth[0]), ca.with_speed(recon[0])
    bins = ca.distance_bins(ca.wall_distance(fluid, SPACING), EDGES)
    b = ca.binned_sums(t4, r4, fluid, bins, len(EDGES) - 1)
    lv = ca.level_sums(t4, r4, fluid)
    for key in ("sse", "sum", "sum2", "rsum", "rsum2"):
        np.testing.assert_allclose(b[key].sum(axis=-1), lv[key], rtol=1e-10)
    np.testing.assert_allclose(b["count"].sum(axis=-1), lv["count"])


def test_abs_error_quantile():
    err = np.linspace(0.001, 1.0, 100001)[None]
    counts = ca.abs_error_histogram(err)
    assert counts.sum() == err.size
    q = ca.histogram_quantile(counts, 0.999)[0]
    assert q == pytest.approx(0.999, rel=0.015)
    assert ca.histogram_quantile(counts, 1.0)[0] == pytest.approx(1.0, rel=0.015)


def test_line_spectra_parseval_and_lines():
    rng = np.random.default_rng(0)
    f = rng.normal(size=(3, 4, 6, 32))  # (C, z, y, x)
    fluid = np.ones((4, 6, 32), bool)
    fluid[0, 2, 5] = False  # one x-row and one y-line on level 0 not fully fluid
    for axis, n_lines, n in (("x", 4 * 6 - 1, 32), ("y", 4 * 32 - 1, 6)):
        k, e, lines = ca.line_spectra(f, fluid, np.arange(4), axis, DX)
        assert lines == n_lines
        assert k[0] == pytest.approx(2 * np.pi / (n * DX))
        # sum_k E dk = summed line variance (line mean removed).
        if axis == "x":
            ok = fluid.all(axis=-1)
            var = f[:, ok].var(axis=-1).sum(axis=-1)
        else:
            ok = fluid.all(axis=-2)
            var = np.moveaxis(f, -2, -1)[:, ok].var(axis=-1).sum(axis=-1)
        np.testing.assert_allclose(e.sum(axis=-1) * k[0], var, rtol=1e-10)
    k, e, lines = ca.line_spectra(f, np.zeros((4, 6, 32), bool), np.arange(4), "x", DX)
    assert lines == 0 and not e.any()


def test_spectral_summaries():
    k = np.arange(1, 11, dtype=float)
    et = np.ones((2, 10))
    er = et.copy()
    er[1] *= 10.0
    np.testing.assert_allclose(ca.log_spectral_distance(er, et), [0.0, 10.0])
    er2 = et.copy()
    er2[:, 5:] = 0.5  # half the energy above k = 5
    np.testing.assert_allclose(ca.band_energy_ratio(k, er2, et, 5.0), [0.5, 0.5])
    np.testing.assert_allclose(ca.band_energy_ratio(k, er2, et), [0.75, 0.75])
    common = ca.to_common_k(k, 1 / k[None] ** 2, k[1:-1] + 0.5)
    np.testing.assert_allclose(common[0], 1 / (k[1:-1] + 0.5) ** 2, rtol=1e-12)


def test_log_spectral_distance_logk():
    k = np.arange(0, 65, dtype=float)  # linear FFT grid, k = 0 ignored
    et = 1 / (1 + k[None]) ** 2
    uniform = 0.5 * et
    np.testing.assert_allclose(
        ca.log_spectral_distance_logk(k, uniform, et),
        ca.log_spectral_distance(uniform[:, 1:], et[:, 1:]),
    )
    high = et.copy()
    high[:, k > 32] *= 0.1  # deficit on the top half of the linear grid only
    logk = ca.log_spectral_distance_logk(k, high, et)[0]
    assert 0 < logk < ca.log_spectral_distance(high[:, 1:], et[:, 1:])[0]


def test_physics_sums_exact_for_identical_and_divergence_free():
    rng = np.random.default_rng(2)
    fluid = np.ones((6, 8, 8), bool)
    interior = ca.sm.interior_cells(fluid)
    z, y, x = np.meshgrid(*(np.arange(n) * DX for n in fluid.shape), indexing="ij")
    f = np.stack([y, x, np.zeros_like(x)]).astype(
        float
    )  # u = y, v = x: div 0, omega_z = 0
    p = ca.physics_sums(f, f, interior, SPACING)
    assert p["div_ms_true"] == pytest.approx(0.0) and p["omega_err_ms"] == 0.0
    g = np.stack([-y, x, np.zeros_like(x)]).astype(float)  # omega_z = 2
    p = ca.physics_sums(g, f, interior, SPACING)
    assert p["omega_ms_true"] == pytest.approx(4.0)
    assert p["omega_err_ms"] == pytest.approx(4.0)
    h = f + 0.0 * rng.normal(size=f.shape)
    h[0] = h[0] + x  # du/dx = 1
    assert ca.physics_sums(f, h, interior, SPACING)["div_ms_recon"] == pytest.approx(
        1.0
    )


def test_temporal_sums_known_values():
    fluid = np.ones((1, 1, 2), bool)
    t = np.zeros((4, 3, 1, 1, 2))
    t[:, 0, 0, 0, 0] = [1, -1, 1, -1]  # var 1 -> TKE 0.5 in cell 0
    r = 0.5 * t
    r[:, 1] += 2.0  # constant offset in v: mean error 2, no variance
    s = ca.temporal_sums(t, r, fluid)
    np.testing.assert_allclose(s["tke_true"], [0.5])
    np.testing.assert_allclose(s["tke_recon"], [0.125])
    np.testing.assert_allclose(s["mean_sse"][:, 0], [0.0, 8.0, 0.0])
    np.testing.assert_allclose(s["tke_sse"], [0.375**2])
    assert s["count"][0] == 2


def test_histogram2d_counts_all_pairs():
    rng = np.random.default_rng(1)
    t = rng.normal(size=(2, 5000))
    counts, edges = ca.histogram2d(t, t, bins=20)
    assert counts.shape == (2, 20, 20) and edges.shape == (2, 21)
    assert counts.sum() >= 0.99 * t.size
    assert np.allclose(counts[0], np.diag(np.diag(counts[0])))  # perfect recon


def test_snapshot_times():
    assert ca.snapshot_times(5, None) == [0, 1, 2, 3, 4]
    assert ca.snapshot_times(720, 120)[:3] == [0, 6, 12]
    assert len(ca.snapshot_times(720, 120)) == 120


MODELS = {"tadpole_ae_b_realistic": 0.05, "tadpole_ae_s_realistic": 0.1}
DATASETS = ("urbantales", "barcelona")


def _model_info(name: str) -> dict:
    return {
        "name": name,
        "parameters": 1_000_000,
        # CR (values per component / latent values) 8 for B, 16 for S
        "latent": {
            "tile_shape": [4, 8, 8],
            "latent_tile_shape": [8 if "_b_" in name else 4, 1, 2, 2],
        },
        "latent_cell_m": 32.0,
    }


def _write_results(root: pathlib.Path) -> dict:
    summaries = {}
    for name, noise in MODELS.items():
        for d in DATASETS:
            out = root / "ae" / name / d
            out.mkdir(parents=True)
            for traj in range(3):
                rng = np.random.default_rng([0, traj])
                truth, recon = _states(rng, 4, noise)
                ds = ca.evaluate_trajectory(
                    truth,
                    recon,
                    _fluid(),
                    SPACING,
                    DZ * (np.arange(NZ) + 0.5),
                    np.arange(4) * 5.0,
                    np.full(4, 5.0),
                    np.full(4, 10.0 * traj),
                    EDGES,
                    50,
                    rng,
                    {
                        "traj": traj,
                        "sample": f"{traj:04d}",
                        "geometry": f"XX-T{traj}_d90",
                    },
                )
                ds.to_netcdf(out / f"traj_{traj:02d}.nc")
            seen = {"XX-T1_d90"} if d == "urbantales" else set()
            summaries[(name, d)] = ca.aggregate(out, _model_info(name), seen, d)
    return summaries


def test_evaluate_and_aggregate(tmp_path):
    s = _write_results(tmp_path)[("tadpole_ae_b_realistic", "urbantales")]
    a = s["across"]["all"]
    assert s["num_trajectories"] == {"all": 3, "seen": 1, "unseen": 2}
    assert a["rmse_u"]["mean"] == pytest.approx(0.05, rel=0.1)
    assert a["nrmse_uvw"]["mean"] == pytest.approx(0.05 / 5.0, rel=0.1)
    assert a["r2_u"]["mean"] > 0.99
    assert 0.9 < a["var_ratio_u"]["mean"] < 1.1
    assert a["p999_u"]["mean"] > a["rmse_u"]["mean"]
    assert a["div_ratio"]["mean"] > 1.0  # white noise adds divergence
    assert 0.9 < a["tke_ratio"]["mean"] < 1.1
    assert "lsd_x_above_u" in a and "eratio_sub_y_canopy_uvw" in a
    t = s["trajectories"][1]
    assert t["seen_in_training"] and t["inflow_angle_mean"] == 10.0
    assert t["line_coverage"]["x_above"] == pytest.approx(1.0)
    with xr.open_dataset(
        tmp_path / "ae/tadpole_ae_b_realistic/urbantales/pooled.nc"
    ) as p:
        assert p["level_sse"].shape == (3, 4, NZ)
        assert p["wall_count"].shape == (3, NZ, len(EDGES) - 1)
        assert np.isfinite(p["pooled_true_x_above"].values).all()
        assert p["hist_counts"].values.sum() > 0
        # Pooled per-level sums give the pooled RMSE.
        rmse_u = np.sqrt(
            p["level_sse"].sel(variable="u").sum() / p["level_count"].sum()
        )
    assert float(rmse_u) == pytest.approx(
        s["pooled"]["per_variable"]["u"]["rmse"], rel=1e-9
    )


def test_plot_ae_renders_everything(tmp_path):
    _write_results(tmp_path / "results")
    cfg = OmegaConf.create(
        {
            "results_dir": str(tmp_path / "results"),
            "figures_dir": str(tmp_path / "figures"),
            "tables_dir": str(tmp_path / "tables"),
            "autoencoder": {
                "models": [f"model_weights/{m}" for m in MODELS],
                "labels": {
                    "tadpole_ae_b_realistic": "B",
                    "tadpole_ae_s_realistic": "S",
                },
                "datasets": {
                    "urbantales": {"title": "UrbanTALES test"},
                    "barcelona": {"title": "Barcelona (zero-shot)"},
                },
            },
        }
    )
    baseline = {
        d: {
            "label": "POD, 8x",
            "cr": 8,
            "n_snapshots": 12,
            "nrmse_pct": [3.0, 0.1],
            "rel_l2_w_pct": [20.0, 1.0],
            "rho_E": [0.5, 0.01],
        }
        for d in DATASETS
    }
    (tmp_path / "results" / "ae_ablation").mkdir()
    (tmp_path / "results" / "ae_ablation" / "main_baseline.json").write_text(
        json.dumps(baseline)
    )
    plot_ae.run(cfg)
    assert sorted(p.name for p in (tmp_path / "tables").iterdir()) == [
        "ae_accuracy.tex",
        "ae_accuracy_full.tex",
    ]
    names = ["ae_main"]
    for name in names:
        for ext in ("pdf", "png"):
            assert (tmp_path / "figures" / f"{name}.{ext}").stat().st_size > 0
    acc = (tmp_path / "tables" / "ae_accuracy.tex").read_text()
    # header + 2 dataset rows + (baseline, B) per dataset: S (CR 16) is left out
    assert acc.count(r"\\") == 7 and r"\toprule" in acc and "POD & " in acc
    assert "\nS & " not in acc and "\nB & " in acc
    assert acc.count(r"\textbf") == 2 * 3  # B vs the baseline, per column
    for name in ("ae_accuracy_full",):
        text = (tmp_path / "tables" / f"{name}.tex").read_text()
        assert r"\bottomrule" in text and "nan" not in text


def test_seen_in_training_matches_identical_stl_files(tmp_path):
    (tmp_path / "geometries").mkdir()
    for name, content in [("A_d00", b"a"), ("A_d90", b"a"), ("B_d00", b"b")]:
        (tmp_path / "geometries" / f"{name}.stl").write_bytes(content)
    (tmp_path / "geometries.csv").write_text(
        "split,sample,stl_file\ntrain,0000,A_d00.stl\ntest,0000,A_d90.stl\n"
        "test,0001,B_d00.stl\n"
    )
    assert plot_ae.seen_in_training(tmp_path) == {"A_d90"}
    assert plot_ae.seen_in_training(tmp_path / "missing") == set()


def test_trajectory_labels_and_pm():
    names = ["KO-SE-V3_d00", "Val-AU-Mel-U11_d00", "KO-SE-V3_d90"]
    assert plot_ae.trajectory_labels(names, "urbantales") == [
        "KO-SE-V3 (0°)",
        "AU-Mel-U11",
        "KO-SE-V3 (90°)",
    ]
    assert plot_ae.trajectory_labels(names[:2], "barcelona") == [
        "Barcelona 1",
        "Barcelona 2",
    ]
    assert plot_ae.pm({"mean": 0.9746, "std": 0.0004}, 1.0, 3) == (
        "0.9746{\\scriptsize$\\pm$0.0004}"
    )
    assert plot_ae.pm([0.5, 0.00001], 1.0, 2) == "0.500"
