"""Autoencoder ablation metrics and baselines on tiny synthetic fields (no GPU,
model weights or data)."""

from __future__ import annotations

import compute_ae_ablation as ab
import numpy as np
import pytest


def _fields(rng: np.random.Generator, shape=(32, 64, 96)) -> tuple:
    truth = rng.normal(size=(3, *shape)).astype(np.float32)
    truth[0] += 5.0
    fluid = np.ones(shape, dtype=bool)
    fluid[:5, 10:20, 30:40] = False
    return truth, fluid


def test_metrics_known_values():
    """The definitions of compute_ae.py / appendices/ae_results.tex."""
    truth = np.array([[[[1.0, 2.0, 3.0, 4.0]]]] * 4)  # (V=4, z, y, x)
    recon = truth + np.array([1.0, -1.0, 1.0, -1.0])
    fluid = np.ones((1, 1, 4), dtype=bool)
    s = ab.snapshot_sums(truth, recon, fluid)
    m = ab.metrics_from_sums(s)
    np.testing.assert_allclose(m["rmse"], 1.0)
    np.testing.assert_allclose(m["rel_l2"], np.sqrt(4 / 30))
    np.testing.assert_allclose(m["r2"], 1 - 4 / 5)  # SST = 5
    out = ab.summarize(s, m["rel_l2"][None], 10.0)
    assert out["rmse_velocity"] == pytest.approx(1.0)
    assert out["psnr_db"] == pytest.approx(20.0)
    sp = ab.with_speed(np.array([3.0, 4.0, 0.0]).reshape(3, 1, 1, 1))
    assert sp[3, 0, 0, 0] == pytest.approx(5.0)


def test_inner_face_distance():
    d = ab.inner_face_distance(96, 32)
    assert d[31] == 0 and d[32] == 0 and d[30] == 1 and d[33] == 1
    assert d[0] == 31 and d[16] == 15
    assert np.all(np.isinf(ab.inner_face_distance(32, 32)))
    # A partial last tile still has an inner face at 32.
    assert ab.inner_face_distance(48, 32)[32] == 0


def _part(acc: ab.Accumulator) -> dict:
    """An Accumulator's cache as summarize reads it back."""
    snaps = {k: np.stack(v) for k, v in acc.snap.items()}
    return (
        {k: np.asarray(v) for k, v in acc.d.items()}
        | snaps
        | {"rel_l2": np.stack(acc.rel), "times": np.asarray(acc.times)}
    )


def test_jump_ratios_detect_tile_offsets():
    rng = np.random.default_rng(1)
    truth, fluid = _fields(rng)
    # Pure noise: jumps are equally wrong everywhere.
    acc = ab.Accumulator(4.0)
    acc.add(truth, truth + 0.1 * rng.normal(size=truth.shape), fluid)
    m = ab.jump_metrics(acc.d)
    for v in m["jump_ratio"].values():
        assert v == pytest.approx(1.0, rel=0.1)
    # A constant offset per tile: errors jump only across tile faces.
    off = rng.normal(size=(3, 2, 2, 3))
    err = np.kron(off, np.ones((1, 16, 32, 32)))
    acc = ab.Accumulator(4.0)
    acc.add(truth, truth + err + 0.01 * rng.normal(size=truth.shape), fluid)
    m = ab.jump_metrics(acc.d)
    assert all(v > 10 for v in m["jump_ratio"].values())
    assert all(
        v == pytest.approx(1.0, rel=0.2)
        for k, v in m["latent_jump_ratio"].items()
        if k != "z"
    )


def test_trajectory_metrics_follow_compute_ae():
    rng = np.random.default_rng(7)
    truth, fluid = _fields(rng)
    acc = ab.Accumulator(4.0)
    for t in range(3):
        acc.add(truth, truth + 0.2 * (t + 1), fluid, time=t)
    part = _part(acc)
    u_in = np.array([2.0, 4.0, 4.0])
    m = ab.trajectory_metrics(part, u_in, 10.0)
    # MSE_n = (0.2 (n + 1))^2 on every fluid cell of u, v, w.
    mse = (0.2 * np.arange(1, 4)) ** 2
    assert m["rmse_uvw"] == pytest.approx(np.sqrt(mse.mean()))
    assert m["nrmse_uvw"] == pytest.approx(np.sqrt((mse / u_in**2).mean()))
    assert m["psnr"] == pytest.approx(20 * np.log10(10.0 / m["rmse_uvw"]))
    # A constant offset leaves the fluctuation spectra (line mean removed) exact.
    assert m["rho_E"] == pytest.approx(1.0, abs=1e-6) and m["lsd_y"] == pytest.approx(
        0.0, abs=1e-6
    )
    s = ab.across([m, m | {"rmse_uvw": m["rmse_uvw"] + 2}])
    assert s["rmse_uvw"]["std"] == pytest.approx(1.0)


def test_tile_position_sums_split_full_and_partial_tiles():
    rng = np.random.default_rng(2)
    truth, fluid = _fields(rng, (32, 48, 80))  # partial tiles in y and x
    recon = truth + 1.0
    out = ab.tile_position_sums(truth, recon, fluid, ab.TILE)
    corner = fluid[:, 32:, 64:].sum()  # partial along y and x: in both
    total = sum(out[f"pos_count_{k}"].sum() for k in ("full", "partial_y", "partial_x"))
    assert total == fluid.sum() + corner
    assert out["pos_count_partial_x"][:, :, 16:].sum() == 0  # padding beyond x = 80
    # Full tiles: y tile 0 and x tiles 0, 1 of 2 z tiles (fluid minus the building).
    assert out["pos_count_full"].sum() == fluid[:, :32, :64].sum()
    np.testing.assert_allclose(
        out["pos_sse_full"].sum(), 3 * out["pos_count_full"].sum()
    )


def test_edge_classes_and_metrics():
    shape = (32, 128, 176)  # x: 5 full tiles + one 16-cell padded tile
    cls = ab.edge_classes(shape, ab.TILE)
    assert cls["x_last"][0, 0, 160:].all() and not cls["x_last"][0, 0, :160].any()
    assert cls["core"][0, 32:96, 32:160].all() and not cls["core"][0, 0].any()
    rng = np.random.default_rng(3)
    truth = rng.normal(size=(3, *shape)).astype(np.float32)
    fluid = np.ones(shape, dtype=bool)
    recon = truth.copy()
    recon[..., 160:] += 2.0
    recon[..., 32:160] += 1.0
    acc = ab.Accumulator(4.0)
    acc.add(truth, recon, fluid)
    e = ab.edge_metrics([_part(acc)])
    assert e["x_padded"]["x_last"]["ratio_to_core"] == pytest.approx(2.0)
    assert e["x_padded"]["x_first"]["rmse_velocity"] == pytest.approx(0.0)
    assert e["y_full"]["trajectories"] == 1


def test_baselines_keep_low_modes_and_compress():
    rng = np.random.default_rng(4)
    shape = (32, 64, 64)
    fluid = np.ones(shape, dtype=bool)
    z, y, x = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    smooth = np.stack([np.cos(2 * np.pi * x / 64.0)] * 3).astype(np.float32)
    for per_tile in (False, True):
        rec = ab.dct_lowpass(smooth, fluid, (2, 2, 2), per_tile)
        assert np.abs(rec - smooth).max() < (0.2 if per_tile else 1e-3)
    noise = rng.normal(size=(3, *shape)).astype(np.float32)
    rec = ab.dct_lowpass(noise, fluid, (2, 2, 2), per_tile=False)
    # Orthonormal DCT: 1/8 of the modes keep ~1/8 of white-noise energy.
    assert (rec**2).sum() / (noise**2).sum() == pytest.approx(1 / 8, rel=0.05)
    for kind in ("fluid_linear", "linear", "cubic"):
        const = np.full((3, *shape), 2.0, dtype=np.float32)
        out = ab.pool_upsample(const, fluid, (2, 2, 4), kind)
        np.testing.assert_allclose(out, const, atol=1e-5)
    # Fluid-weighted pooling ignores the (zero) building cells next to fluid.
    fl = fluid.copy()
    fl[:, :, :8] = False
    const = np.where(fl, 2.0, 0.0)[None].repeat(3, 0).astype(np.float32)
    out = ab.pool_upsample(const, fl, (2, 2, 2), "fluid_linear")
    np.testing.assert_allclose(out[:, fl], 2.0, atol=1e-5)
    assert set(ab.baseline_variants({16: [[2, 2, 4]]})) == {
        "pool_fluid_linear_r16_224",
        "pool_linear_r16_224",
        "pool_cubic_r16_224",
        "dct_tile_r16_224",
        "dct_domain_r16_224",
    }


def test_tiles_round_trip_and_working_space():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(3, 32, 48, 80))
    rows = ab.tiles_of(x)
    assert rows.shape == (3 * 2 * 2 * 3, 16 * 32 * 32)
    np.testing.assert_array_equal(ab.untile(rows, x.shape), x)
    fluid = np.ones(x.shape[1:], dtype=bool)
    mean, std = np.array([5.0, 0.0, 0.0]), np.array([2.0, 3.0, 0.5])
    w = ab.to_working(x, fluid, mean, std)
    np.testing.assert_allclose(ab.from_working(w, fluid, mean, std), x)


def test_latent_statistics():
    rng = np.random.default_rng(6)
    cl, n = 8, 400
    mu = rng.normal(size=(3, n, cl)) * np.r_[np.ones(4), np.full(4, 0.01)]
    part = {
        "n": np.full(3, float(n)),
        "mu_sum": mu.sum(axis=1),
        "mu_sum2": (mu**2).sum(axis=1),
        "var_sum": np.full((3, cl), 0.25 * n),
        "kl_sum": np.ones((3, cl)) * n,
        "mu_hist": np.zeros((3, 10)),
        "mu_edges": np.linspace(-1, 1, 11),
        "logsig_hist": np.zeros((3, 10)),
        "sig_edges": np.linspace(-1, 1, 11),
        "tok_mu": mu.reshape(-1, cl).astype(np.float16),
        "tok_comp": np.repeat(np.arange(3), n).astype(np.int8),
        "tok_height": np.zeros(3 * n, dtype=np.int8),
        "tok_solid": np.zeros(3 * n, dtype=np.float32),
        "tok_inside": np.ones(3 * n, dtype=np.float32),
        "tok_sigma": np.full(3 * n, 0.5, dtype=np.float32),
    }
    st = ab.latent_statistics([part])
    assert st["active_fraction"] == pytest.approx(0.5)
    assert st["posterior_std_median"] == pytest.approx(0.5)
    assert st["z_hist"].sum() > 0.99 * 3 * n * cl
    assert st["binned"][0, 0, 2] == 3 * n
