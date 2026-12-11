"""Autoencoder field figures: plane selection, windows and the whole
plotting run, on tiny synthetic fields (no GPU, model weights or data)."""

from __future__ import annotations

import pathlib

import compute_ae_fields as caf
import numpy as np
import plot_ae_fields as paf
import pytest
from omegaconf import OmegaConf

NZ, NY, NX = 8, 40, 48
DZ = DX = 4.0
HEIGHTS = [2.0, 10.0, 18.0]


def _fluid() -> np.ndarray:
    fluid = np.ones((NZ, NY, NX), dtype=bool)
    fluid[:3, 10:18, 12:20] = False  # 12 m building
    fluid[:5, 24:30, 30:34] = False  # 20 m tower
    return fluid


def test_tallest_building_and_rows():
    fluid = _fluid()
    y, x, h = caf.tallest_building(fluid, DZ)
    assert h == 20.0
    assert 24 <= y < 30 and 30 <= x < 34
    assert caf.densest_row(fluid) in range(NY // 4, 3 * NY // 4)
    np.testing.assert_array_equal(
        caf.nearest_levels(2.0 + 4 * np.arange(NZ), [2, 9, 100]), [0, 2, 7]
    )


def test_planes_shapes_and_values():
    rng = np.random.default_rng(0)
    truth = rng.normal(size=(3, NZ, NY, NX)).astype(np.float32)
    recon = truth + 1.0
    sl = caf.planes(truth, recon, _fluid(), [0, 2], [5, 7], 11)
    assert sl["truth_h"].shape == (2, 3, NY, NX)
    assert sl["truth_xz"].shape == (2, 3, NZ, NX)
    assert sl["truth_yz"].shape == (3, NZ, NY)
    np.testing.assert_array_equal(sl["truth_xz"][1, 2], truth[2, :, 7])
    np.testing.assert_array_equal(sl["recon_yz"], truth[:, :, :, 11] + 1.0)
    assert sl["fluid_xz"].shape == (2, NZ, NX)


def test_crop_and_zoom_windows():
    fluid = np.ones((NY, NX), dtype=bool)
    fluid[30:36, 36:44] = False
    ys, xs = paf.crop_window(fluid, (10, 12))
    assert (ys.stop - ys.start, xs.stop - xs.start) == (10, 12)
    assert ys.stop <= NY and xs.stop <= NX  # shifted inside the plane
    field = np.zeros((NY, NX))
    field[4:12, 6:14] = np.random.default_rng(1).normal(size=(8, 8))
    fluid2 = np.ones((NY, NX), dtype=bool)
    zy, zx = paf.zoom_window(field, fluid2, 8, min_fluid=0.0, max_fluid=1.0)
    assert abs(zy.start - 4) <= 1 and abs(zx.start - 6) <= 1


def test_names_ticks_and_building_edges():
    layouts = ["AR-BA-U1", "KO-SE-V3", "KO-SE-V3"]
    assert paf.trajectory_name("barcelona", 0, "barcelona", [], 3.0) == "Barcelona 1"
    assert paf.trajectory_name("realistic", 0, "AR-BA-U1_d00", layouts, 3) == "AR-BA-U1"
    assert (
        paf.trajectory_name("realistic", 2, "KO-SE-V3_d90", layouts, -6.2)
        == "KO-SE-V3 (90°)"
    )
    np.testing.assert_allclose(paf.limit_ticks(-0.5, 0.5), [-0.5, -0.25, 0, 0.25, 0.5])
    np.testing.assert_allclose(paf.limit_ticks(0, 15), [0, 5, 10, 15])
    # One 2 x 3 building in a 6 x 6 grid of 1 m cells: four straight edges.
    solid = np.zeros((6, 6), dtype=bool)
    solid[1:3, 2:5] = True
    segs = paf.edge_segments(solid, (0.0, 6.0, 0.0, 6.0))
    assert len(segs) == 4
    lengths = sorted(float(np.abs(s[1] - s[0]).sum()) for s in segs)
    assert lengths == [2.0, 2.0, 3.0, 3.0]
    assert any(np.allclose(s, [[2, 1], [2, 3]]) for s in segs)


def _write_case(
    root: pathlib.Path, setup: str, traj: int, model: str, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    fluid = _fluid()
    truth = rng.normal(size=(3, NZ, NY, NX)).astype(np.float32)
    truth[0] += 5.0
    recon = truth + (0.1 if model == "B" else 0.2) * rng.normal(size=truth.shape)
    z = 2.0 + DZ * np.arange(NZ)
    y, x = 2.0 + DX * np.arange(NY), -62.0 + DX * np.arange(NX)
    levels = caf.nearest_levels(z, HEIGHTS)
    ty, tx, th = caf.tallest_building(fluid, DZ)
    rows = [ty, caf.densest_row(fluid)]
    caf.write_planes(
        root / setup / f"traj_{traj:02d}_{model}.nc",
        caf.planes(truth, recon, fluid, levels, rows, tx),
        z,
        y,
        x,
        levels,
        {
            "setup": setup,
            "traj": traj,
            "geometry": "barcelona" if setup == "barcelona" else f"XX-Y-U{traj}_d00",
            "model": model,
            "time_s": 300.0,
            "time_index": 60,
            "inflow_angle_deg": 15.0 * traj - 10.0,
            "inflow_speed_ms": 6.0,
            "tallest_y_index": ty,
            "tallest_x_index": tx,
            "tallest_height_m": th,
            "xz_rows": rows,
            "xz_y_m": [float(y[r]) for r in rows],
            "yz_x_m": float(x[tx]),
            "tile_shape": [4, 32, 32],
            "dz": DZ,
            "dy": DX,
            "dx": DX,
        },
    )


@pytest.fixture
def results(tmp_path: pathlib.Path) -> pathlib.Path:
    root = tmp_path / "results" / "ae_fields"
    for t in range(3):
        _write_case(root, "realistic", t, "B", t)
    for t in range(2):
        _write_case(root, "barcelona", t, "B", 10 + t)
    for setup in ("realistic", "barcelona"):
        _write_case(root, setup, 0, "S", 20)
    return tmp_path


def test_plot_run_writes_main_panels(results: pathlib.Path):
    figures = results / "figures"
    case = ["realistic", 0]
    bcn = ["barcelona", 0]
    cfg = OmegaConf.create(
        {
            "results_dir": str(results / "results"),
            "figures_dir": str(figures),
            "autoencoder_fields": {
                "setups": {"realistic": {"data_dir": str(results / "no_data")}},
                "plot": {
                    "main_cases": [case, ["realistic", 1], bcn],
                    "main_height_m": 2.0,
                    "main_zoom_m": None,
                    "zoom_size_m": 40.0,
                    "main_panel_h_in": 0.62,
                    "error_m_s": 0.5,
                    "main_slots": 2,
                },
            },
        }
    )
    info = paf.run(cfg)
    assert not figures.exists() or not list(figures.glob("*.pdf"))
    assert (results / "results" / "ae_fields" / "main_slots_cases.nc").exists()
    assert info["main_slots"]["emax"] == 0.5
