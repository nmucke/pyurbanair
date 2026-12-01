"""Long-rollout analysis helpers (compute_rollout_extra.py) on synthetic data
(no GPU, weights or data)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from compute_rollout_extra import (
    PAIRS,
    Reducer,
    block_bounds,
    combine_blocks,
    crossing_lead,
    is_stable,
    level_profile,
    map_errors,
    pedestrian_maps,
    statistic_errors,
    window_spectrum,
)

RNG = np.random.default_rng(0)
NZ, NY, NX = 4, 8, 6


def _fluid() -> np.ndarray:
    fluid = np.ones((NZ, NY, NX), bool)
    fluid[:2, 2:4, 2:4] = False  # one building, two levels tall
    return fluid


def test_block_bounds_cover_the_window() -> None:
    b = block_bounds(718, 6)
    assert b[0][0] == 0 and b[-1][1] == 718 and len(b) == 6
    assert all(hi == lo2 for (_, hi), (lo2, _) in zip(b[:-1], b[1:]))
    assert block_bounds(118, 2) == [(0, 59), (59, 118)]


def test_combine_blocks_equals_pooled_moments() -> None:
    x = (
        RNG.normal(size=(30, 3, NZ, NY, NX))
        + np.linspace(0, 2, 30)[:, None, None, None, None]
    )
    bounds = block_bounds(30, 3)
    means, covs, counts = [], [], []
    for lo, hi in bounds:
        blk = x[lo:hi]
        m = blk.mean(0)
        means.append(m)
        covs.append(
            np.stack([(blk[:, i] * blk[:, j]).mean(0) - m[i] * m[j] for i, j in PAIRS])
        )
        counts.append(hi - lo)
    mean, cov = combine_blocks(np.array(means), np.array(covs), counts)
    np.testing.assert_allclose(mean, x.mean(0), atol=1e-12)
    ref = np.stack(
        [
            ((x[:, i] - x[:, i].mean(0)) * (x[:, j] - x[:, j].mean(0))).mean(0)
            for i, j in PAIRS
        ]
    )
    np.testing.assert_allclose(cov, ref, atol=1e-12)


def test_reducer_matches_numpy() -> None:
    fluid = _fluid()
    n = 6
    truth = RNG.normal(size=(n, 3, NZ, NY, NX)).astype(np.float32) * fluid
    pred = (truth + 0.3 * RNG.normal(size=truth.shape)).astype(np.float32) * fluid
    mean = truth.mean(0)
    red = Reducer(fluid, mean, [0, 2], n, 2, torch.device("cpu"))
    for k in range(n):
        red.add(k, torch.from_numpy(pred[k]), torch.from_numpy(truth[k]))
    f = fluid
    rmse = np.sqrt(((pred - truth) ** 2)[:, :, f].mean(axis=(1, 2)))
    np.testing.assert_allclose(red.curves["rmse"], rmse, rtol=1e-5)
    ped = np.sqrt(((pred - truth) ** 2)[:, :, 0][:, :, f[0]].mean(axis=(1, 2)))
    np.testing.assert_allclose(red.curves["rmse_ped"], ped, rtol=1e-5)
    pp, tp = (pred - mean)[:, :, f], (truth - mean)[:, :, f]
    acc = (pp * tp).sum((1, 2)) / np.sqrt((pp**2).sum((1, 2)) * (tp**2).sum((1, 2)))
    np.testing.assert_allclose(red.curves["acc"], acc, rtol=1e-5)
    np.testing.assert_allclose(
        red.curves["ke"], 0.5 * (pred**2).sum(1)[:, f].mean(1), rtol=1e-5
    )
    np.testing.assert_allclose(red.curves["fe"], (pp**2).sum(1).mean(1), rtol=1e-5)
    np.testing.assert_allclose(
        red.curves["max_speed"], np.sqrt((pred**2).sum(1))[:, f].max(1), rtol=1e-5
    )
    np.testing.assert_allclose(red.block_mean[1], pred[3:].mean(0), atol=1e-6)
    np.testing.assert_allclose(
        red.block_cov[0, 4],
        (pred[:3, 0] * pred[:3, 2]).mean(0) - pred[:3, 0].mean(0) * pred[:3, 2].mean(0),
        atol=1e-5,
    )
    np.testing.assert_array_equal(red.planes[:, :, 1], pred[:, :, 2])


def test_statistic_errors_zero_for_identical_and_scaled_tke() -> None:
    fluid = _fluid()
    mean = RNG.normal(size=(3, NZ, NY, NX))
    cov = np.abs(RNG.normal(size=(6, NZ, NY, NX)))
    e = statistic_errors((mean, cov), (mean, cov), fluid, 2.0)
    assert (
        e["mean_rmse"] == 0
        and e["tke_rmse"] == 0
        and e["tke_ratio"] == pytest.approx(1)
    )
    assert e["mean_rel_l2"] == 0 and e["tke_rel_l2"] == 0
    e = statistic_errors((mean + 1.0, 2 * cov), (mean, cov), fluid, 2.0)
    assert e["mean_rmse"] == pytest.approx(0.5)
    assert e["tke_ratio"] == pytest.approx(2.0)
    tke = 0.5 * cov[:3].sum(0)
    assert e["tke_rmse"] == pytest.approx(np.sqrt(np.mean(tke[fluid] ** 2)) / 4)
    assert e["tke_rel_l2"] == pytest.approx(1.0)
    assert e["mean_rel_l2"] == pytest.approx(
        np.sqrt(3 * fluid.sum() / (mean[:, fluid] ** 2).sum())
    )


def test_level_profile_ignores_solid_cells() -> None:
    fluid = _fluid()
    field = np.where(fluid, 1.0, 99.0) * np.arange(1, NZ + 1)[:, None, None]
    np.testing.assert_allclose(level_profile(field, fluid), np.arange(1, NZ + 1))


def test_pedestrian_maps_and_errors() -> None:
    speed = RNG.uniform(size=(200, NY, NX))
    m, p = pedestrian_maps(speed)
    np.testing.assert_allclose(p, np.quantile(speed, 0.95, axis=0))
    np.testing.assert_allclose(m, speed.mean(0))
    fl = np.ones((NY, NX), bool)
    e = map_errors((m + 0.2, p - 0.4), (m, p), fl, 2.0)
    assert e["ped_mean_rmse"] == pytest.approx(0.1)
    assert e["ped_p95_rmse"] == pytest.approx(0.2) and e[
        "ped_p95_bias"
    ] == pytest.approx(-0.2)


def test_window_spectrum_variance() -> None:
    plane = RNG.normal(size=(50, 16, 5))
    fluid2d = np.ones((16, 5), bool)
    k, e = window_spectrum(plane, fluid2d, 4.0)
    prime = plane - plane.mean(0)
    var = (prime - prime.mean(axis=1, keepdims=True)).var(axis=1).mean()
    assert np.sum(e * (k[1] - k[0])) == pytest.approx(var, rel=1e-10)


def test_crossing_and_stability() -> None:
    ref = np.full(10, 1.0)
    assert crossing_lead(np.linspace(0.1, 2.0, 10), ref) == (6, False)  # 1.156 > 1
    assert crossing_lead(np.full(10, 0.5), ref) == (10, True)
    assert crossing_lead(np.r_[0.5, np.nan, 0.5], np.ones(3)) == (2, False)
    late = slice(5, 10)
    truth = {"fe": np.ones(10)}
    good = {"rmse": np.ones(10), "fe": np.full(10, 1.5), "ke": np.ones(10)}
    assert is_stable(good, truth, late)
    assert not is_stable(good | {"fe": np.full(10, 0.3)}, truth, late)
    assert not is_stable(good | {"rmse": np.r_[np.ones(9), np.nan]}, truth, late)


def test_ranking_and_paired_p() -> None:
    from compute_rollout_extra import paired_p, ranking

    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    b = a + np.array([0.9, 1.1, 1.0, 0.95, 1.05])  # consistently worse
    c = a + RNG.normal(0, 0.01, 5)
    r = ranking({"b": b, "a": a, "c": c})
    assert [x["model"] for x in r][0] in ("a", "c") and r[-1]["model"] == "b"
    assert r[-1]["p_vs_next"] is None
    assert paired_p(a, b) < 1e-3
    assert np.isnan(paired_p(a, a))


def test_reducer_resume_matches_uninterrupted() -> None:
    fluid = _fluid()
    n = 6
    truth = RNG.normal(size=(n, 3, NZ, NY, NX)).astype(np.float32) * fluid
    pred = (truth + 0.3 * RNG.normal(size=truth.shape)).astype(np.float32) * fluid
    mean = truth.mean(0)
    cpu = torch.device("cpu")
    full = Reducer(fluid, mean, [0, 2], n, 2, cpu)
    for k in range(n):
        full.add(k, torch.from_numpy(pred[k]), torch.from_numpy(truth[k]))
    first = Reducer(fluid, mean, [0, 2], n, 2, cpu)
    for k in range(2):
        first.add(k, torch.from_numpy(pred[k]), torch.from_numpy(truth[k]))
    second = Reducer(fluid, mean, [0, 2], n, 2, cpu)
    second.load_state(first.state())
    for k in range(2, n):
        second.add(k, torch.from_numpy(pred[k]), torch.from_numpy(truth[k]))
    for c in full.curves:
        np.testing.assert_allclose(second.curves[c], full.curves[c])
    np.testing.assert_allclose(second.block_mean, full.block_mean)
    np.testing.assert_allclose(second.block_cov, full.block_cov)
    np.testing.assert_array_equal(second.planes, full.planes)
