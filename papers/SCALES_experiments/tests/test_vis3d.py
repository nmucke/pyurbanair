"""3D-figure helpers of plot_vis3d.py on synthetic fields (no GPU, OpenGL or data)."""

from __future__ import annotations

import numpy as np
import plot_vis3d as pv


def _grid(n: int = 12, h: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c = (np.arange(n) - n / 2) * h
    return np.meshgrid(c, c, c, indexing="ij")  # z, y, x


def test_q_criterion_rotation_shear_strain() -> None:
    z, y, x = _grid()
    sp = (0.5, 0.5, 0.5)
    om = 2.0
    zero = np.zeros_like(x)
    # Solid-body rotation about z: S = 0, Q = Omega^2.
    q = pv.q_criterion(-om * y, om * x, zero, sp)
    assert np.allclose(q, om**2)
    # Simple shear: rotation and strain balance, Q = 0.
    q = pv.q_criterion(3.0 * y, zero, zero, sp)
    assert np.allclose(q, 0.0)
    # Planar strain u = a x, v = -a y: Q = -a^2.
    q = pv.q_criterion(1.5 * x, -1.5 * y, zero, sp)
    assert np.allclose(q, -(1.5**2))


def test_drop_small_regions() -> None:
    m = np.zeros((4, 10, 10), bool)
    m[0, 0, 0] = True  # 1 cell
    m[1:3, 4:7, 4:7] = True  # 18 cells
    out = pv.drop_small_regions(m, 5)
    assert not out[0, 0, 0] and out[1:3, 4:7, 4:7].all() and out.sum() == 18


def test_solid_surface_single_cube() -> None:
    solid = np.zeros((3, 3, 3), bool)
    solid[0, 1, 1] = True
    edges = [
        np.arange(4) * 2.0,
        np.arange(4) * 4.0,
        np.arange(4) * 4.0,
    ]  # z, y, x faces
    v, f, n = pv.solid_surface(solid, edges)
    assert len(f) == 10  # 5 faces (no ground face), 2 triangles each
    tri = v[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    # Counter-clockwise from outside: the winding normal is the outward normal.
    assert np.all((cross * n).sum(axis=1) > 0)
    centre = np.array([6.0, 6.0, 1.0])  # (x, y, z) of the cube centre
    assert np.all(((tri.mean(axis=1) - centre) * n).sum(axis=1) > 0)
    area = 0.5 * np.linalg.norm(cross, axis=1).sum()
    assert np.isclose(area, 4 * 4 + 4 * (4 * 2))  # roof + 4 walls
    assert np.allclose(np.sort(np.unique(v[:, 2])), [0.0, 2.0])


def test_solid_surface_hides_shared_faces() -> None:
    solid = np.zeros((2, 3, 4), bool)
    solid[0, 1, 1:3] = True  # two cells side by side along x
    edges = [np.arange(3.0), np.arange(4.0), np.arange(5.0)]
    _, f, _ = pv.solid_surface(solid, edges)
    assert len(f) == 2 * (2 + 2 + 2 + 2)  # 2 roofs, 2 x-ends, 4 y-sides


def test_cell_edges_and_frame() -> None:
    assert np.allclose(pv.cell_edges(np.array([2.0, 6.0, 10.0])), [0.0, 4.0, 8.0, 12.0])
    lo, hi = np.array([0.0, 0.0, 0.0]), np.array([10.0, 20.0, 5.0])
    edges = pv.frame_edges(lo, hi, eye=np.array([-50.0, -50.0, 30.0]))
    assert (
        len(edges) == 5
    )  # 3 vertical edges (not the near one), 2 top edges at the far corner
    near = np.array([0.0, 0.0])
    assert not any(
        np.allclose(a[:2], near) and np.allclose(b[:2], near) for a, b in edges
    )


def test_camera_projects_into_image() -> None:
    lo, hi = np.array([0.0, 0.0, 0.0]), np.array([800.0, 600.0, 128.0])
    cam = pv.Camera(lo, hi, azim=250.0, elev=25.0, width=400, height=300)
    corners = np.array(
        [[x, y, z] for x in (0, 800) for y in (0, 600) for z in (0, 128)], float
    )
    px = cam.project(corners)
    assert np.all(px >= -1) and np.all(px[:, 0] <= 401) and np.all(px[:, 1] <= 301)
    # Up is up: the top of a vertical edge is drawn above (smaller row) its foot.
    assert px[1, 1] < px[0, 1]
