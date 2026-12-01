"""3D figures of the SCALES paper: rendered views of whole 3D velocity fields.

Config: configs/scales.yaml, block `vis3d.plot` (and `figures_dir`). Reads only
`{results_dir}/vis3d/rollout_*.nc` and `ae_*.nc` (compute_vis3d.py).

The renders need pyrender with NVIDIA EGL (headless OpenGL on the GPU), which
the pixi envs do not carry; run this script with the venv of
requirements-vis3d.txt (README, "3D figures"):

    PYOPENGL_PLATFORM=egl /export/scratch1/ntm/tools/vis3d-venv/bin/python \
        papers/SCALES_experiments/plot_vis3d.py

Figures (`plot.figures`; default only `hero`):

`hero` (`{figures_dir}/vis3d_hero.pdf` + .png, single column): one uDALES
frame of `plot.hero.case` at lead `plot.hero.lead` of compute_rollout.py's
rollout: the buildings (exposed faces of the solid cells, flat light grey)
and isosurfaces of the Q-criterion Q = (|Omega|^2 - |S|^2) / 2 of the
velocity smoothed by a Gaussian of `plot.smooth_sigma_cells` cells, at
Q = `plot.hero.q_threshold` (U_in / `plot.q_length_m`)^2 with U_in the
trajectory-mean inflow speed (regions of fewer than `plot.min_region_cells`
cells above it dropped), coloured by |u|, with a vertical colour bar.

`ae_q` (`{figures_dir}/ae_qcriterion.pdf` + .png, text width): rows = the
cases of `vis3d.autoencoder.cases` (the snapshots of the AE field figure),
columns = uDALES and its autoencoder reconstruction; per row one camera and
one Q threshold, the `plot.ae_q.q_percentile` percentile of the uDALES Q over
the fluid cells (velocity smoothed by `plot.ae_q.smooth_sigma_cells`; 0: Q
straight from the central differences), the same rendering as `hero`, one
shared horizontal |u| colour bar. Panels are padded to one size.

Rendering: per-face colours on the buildings (flat), smooth shading on the
isosurfaces, one shadow-casting sun (8192 px shadow map) and a fill light,
`plot.supersample` x supersampling then LANCZOS downscaling to `plot.dpi` at
print size, composited on white. The domain box is outlined by its far edges (with the domain height); the inflow
arrow is the inflow direction at the shown frame projected through the camera
at the domain centre; the scale bar lies on the ground along the front edge.
Facts for the captions go to `{results_dir}/vis3d/plot_info.json`.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
from typing import Any, Sequence

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import hydra  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import style  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib import colors  # noqa: E402
from omegaconf import DictConfig  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

OUTLINE = [pe.withStroke(linewidth=1.6, foreground="white")]


# ---------------------------------------------------------------------------
# Fields and meshes (pure numpy, tested)
# ---------------------------------------------------------------------------


def q_criterion(
    u: np.ndarray, v: np.ndarray, w: np.ndarray, spacing: Sequence[float]
) -> np.ndarray:
    """Q = (|Omega|^2 - |S|^2) / 2 (s^-2) of (z, y, x) velocity components on
    a grid of `spacing` (dz, dy, dx), second-order central differences
    (one-sided at the domain faces). S and Omega are the symmetric and
    antisymmetric parts of the velocity gradient; Q > 0 where rotation
    dominates strain."""
    g = np.empty((3, 3) + u.shape)  # g[i, j] = d u_i / d x_j, i, j in (x, y, z)
    for i, comp in enumerate((u, v, w)):
        dz, dy, dx = np.gradient(comp.astype(np.float64), *spacing)
        g[i] = dx, dy, dz
    s = 0.5 * (g + g.transpose(1, 0, *range(2, g.ndim)))
    o = 0.5 * (g - g.transpose(1, 0, *range(2, g.ndim)))
    return 0.5 * ((o**2).sum(axis=(0, 1)) - (s**2).sum(axis=(0, 1)))


def drop_small_regions(mask: np.ndarray, min_cells: int) -> np.ndarray:
    """`mask` without its face-connected regions of fewer than `min_cells`."""
    from scipy import ndimage

    labels, n = ndimage.label(mask)
    if n == 0:
        return mask
    size = np.bincount(labels.ravel())
    keep = size >= min_cells
    keep[0] = False
    return keep[labels]


def cell_edges(centres: np.ndarray) -> np.ndarray:
    """Cell faces (n + 1) of a uniform grid of cell centres (n)."""
    d = float(np.median(np.diff(centres)))
    return np.concatenate([centres - d / 2, [centres[-1] + d / 2]])


def solid_surface(
    solid: np.ndarray, edges: Sequence[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exposed faces of the solid cells of a (z, y, x) mask as triangles:
    vertices (N, 3) in world (x, y, z), faces (M, 3) wound counter-clockwise
    seen from outside, and the outward normal (M, 3) of each face. Faces
    towards a fluid cell or the domain sides and top are kept; the bottom
    faces (on the ground) are not. `edges` = cell faces along z, y, x."""
    verts, faces, normals = [], [], []
    n_verts = 0
    pad = np.pad(solid, 1, constant_values=False)
    for axis in range(3):
        for sign in (-1, 1):
            if axis == 0 and sign == -1:
                continue  # the ground
            nb = np.roll(pad, -sign, axis=axis)[1:-1, 1:-1, 1:-1]
            idx = np.argwhere(solid & ~nb)  # (K, 3) cells with this face exposed
            if len(idx) == 0:
                continue
            other = [a for a in range(3) if a != axis]
            corners = []
            for db, dc in ((0, 0), (1, 0), (1, 1), (0, 1)):
                c = idx.copy()
                c[:, axis] += sign > 0
                c[:, other[0]] += db
                c[:, other[1]] += dc
                corners.append(c)
            quad = np.stack(corners, axis=1)  # (K, 4, 3) edge indices (z, y, x)
            world = np.stack(
                [
                    edges[2][quad[..., 2]],
                    edges[1][quad[..., 1]],
                    edges[0][quad[..., 0]],
                ],
                axis=-1,
            )
            normal = np.zeros(3)
            normal[2 - axis] = sign  # world axis of index axis (z, y, x) -> (x, y, z)
            k = len(idx)
            base = n_verts + 4 * np.arange(k)[:, None]
            tri = np.concatenate([base + [0, 1, 2], base + [0, 2, 3]])
            v = world.reshape(-1, 3)
            # Wind every triangle so that its normal points outward.
            n_tri = np.cross(
                v[tri[:, 1] - n_verts] - v[tri[:, 0] - n_verts],
                v[tri[:, 2] - n_verts] - v[tri[:, 0] - n_verts],
            )
            flip = n_tri @ normal < 0
            tri[flip] = tri[flip][:, ::-1]
            verts.append(v)
            faces.append(tri)
            normals.append(np.tile(normal, (len(tri), 1)))
            n_verts += len(v)
    return np.concatenate(verts), np.concatenate(faces), np.concatenate(normals)


def isosurface(
    field: np.ndarray,
    level: float,
    coords: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Marching-cubes isosurface of a (z, y, x) cell-centred field on the grid
    `coords` (z, y, x centres): vertices (N, 3) in world (x, y, z), faces, and
    the vertices in fractional cell indices (z, y, x) for sampling."""
    from skimage import measure

    if not (field.max() > level > field.min()):
        return np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3))
    vi, faces, _, _ = measure.marching_cubes(field, level)
    world = np.stack(
        [
            np.interp(vi[:, a], np.arange(len(c)), c)
            for a, c in zip((2, 1, 0), (coords[2], coords[1], coords[0]))
        ],
        axis=1,
    )
    return world, faces, vi


def sample(field: np.ndarray, index_coords: np.ndarray) -> np.ndarray:
    """Trilinear values of a (z, y, x) field at fractional cell indices (N, 3)."""
    from scipy import ndimage

    return ndimage.map_coordinates(field, index_coords.T, order=1, mode="nearest")


def speed(ds: xr.Dataset, **sel: Any) -> np.ndarray:
    s = ds.sel(**sel)
    return np.sqrt(s["u"].values ** 2 + s["v"].values ** 2 + s["w"].values ** 2)


def smoothed_q(ds: xr.Dataset, sigma: float, **sel: Any) -> np.ndarray:
    """Q-criterion of the Gaussian-smoothed velocity (s^-2), -inf in solids."""
    from scipy import ndimage

    s = ds.sel(**sel)
    fluid = ds["fluid"].values.astype(bool)
    comps = []
    for c in ("u", "v", "w"):
        f = np.where(fluid, s[c].values, 0.0)
        comps.append(
            ndimage.gaussian_filter(f, sigma, mode="nearest") if sigma > 0 else f
        )
    spacing = [float(np.median(np.diff(ds[d].values))) for d in ("z", "y", "x")]
    q = q_criterion(*comps, spacing)
    return np.where(fluid, q, -np.inf)


# ---------------------------------------------------------------------------
# Camera and rendering
# ---------------------------------------------------------------------------


def look_at(
    eye: np.ndarray, target: np.ndarray, up: Sequence[float] = (0.0, 0.0, 1.0)
) -> np.ndarray:
    fwd = eye - target  # the camera looks down its -z
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(up, fwd)
    right = right / np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = (
        right,
        np.cross(fwd, right),
        fwd,
        eye,
    )
    return pose


def view_direction(azim: float, elev: float) -> np.ndarray:
    """Unit vector from the target to the eye (azimuth from +x, degrees)."""
    a, e = np.radians(azim), np.radians(elev)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


class Camera:
    """A perspective camera at (`azim`, `elev`) fitted to a world box."""

    def __init__(
        self,
        lo: np.ndarray,
        hi: np.ndarray,
        azim: float,
        elev: float,
        width: int,
        height: int,
        yfov_deg: float = 26.0,
        margin: float = 1.02,
    ) -> None:
        self.width, self.height = width, height
        self.yfov = np.radians(yfov_deg)
        self.aspect = width / height
        target = (lo + hi) / 2
        target[2] = lo[2]
        corners = np.array(
            [
                [x, y, z]
                for x in (lo[0], hi[0])
                for y in (lo[1], hi[1])
                for z in (lo[2], hi[2])
            ]
        )
        d = view_direction(azim, elev)
        # Smallest distance that keeps every corner inside the frustum.
        dist = np.linalg.norm(hi - lo)
        for _ in range(60):
            self.pose = look_at(target + d * dist, target)
            px = self.project(corners)
            need = max(
                np.abs(px[:, 0] - width / 2).max() / (width / 2),
                np.abs(px[:, 1] - height / 2).max() / (height / 2),
            )
            if abs(need - 1.0) < 1e-3:
                break
            dist *= need
        self.pose = look_at(target + d * dist * margin, target)

    def projection(self) -> np.ndarray:
        f = 1.0 / np.tan(self.yfov / 2)
        n, far = 1.0, 1e5
        return np.array(
            [
                [f / self.aspect, 0, 0, 0],
                [0, f, 0, 0],
                [0, 0, (far + n) / (n - far), 2 * far * n / (n - far)],
                [0, 0, -1, 0],
            ]
        )

    def project(self, points: np.ndarray) -> np.ndarray:
        """Pixel (column, row) of world points (N, 3); row 0 at the top."""
        p = (
            np.c_[points, np.ones(len(points))]
            @ np.linalg.inv(self.pose).T
            @ self.projection().T
        )
        ndc = p[:, :2] / p[:, 3:4]
        return np.c_[
            (ndc[:, 0] + 1) / 2 * self.width, (1 - ndc[:, 1]) / 2 * self.height
        ]


def render(
    meshes: list[dict[str, Any]],
    camera: Camera,
    supersample: int,
    sun: Sequence[float],
    scene_size: float,
) -> np.ndarray:
    """RGB uint8 image (camera.height, camera.width) of `meshes` (dicts:
    vertices, faces, colors (per face (M, 4) or per vertex (N, 4) uint8),
    smooth) on white, lit by a shadow-casting sun and a fill light."""
    import pyrender
    import pyrender.constants
    import trimesh
    from PIL import Image
    from pyrender import RenderFlags

    pyrender.constants.SHADOW_TEX_SZ = 8192

    def scene_of() -> Any:
        scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0, 0.0], ambient_light=[0.38] * 3)
        for m in meshes:
            if len(m["faces"]) == 0:
                continue
            tm = trimesh.Trimesh(m["vertices"], m["faces"], process=False)
            col = m["colors"]
            if m.get("smooth"):
                tm.visual.vertex_colors = col
            else:
                tm.visual.face_colors = col
            scene.add(pyrender.Mesh.from_trimesh(tm, smooth=bool(m.get("smooth"))))
        centre = camera.pose[:3, 3] - camera.pose[:3, 2] * scene_size
        scene.add(
            pyrender.DirectionalLight(color=np.ones(3), intensity=2.6),
            pose=look_at(centre + view_direction(*sun) * scene_size, centre),
        )
        scene.add(
            pyrender.DirectionalLight(color=np.ones(3), intensity=0.8),
            pose=look_at(
                centre + view_direction(sun[0] + 160.0, 40.0) * scene_size, centre
            ),
        )
        cam = pyrender.PerspectiveCamera(
            yfov=camera.yfov, aspectRatio=camera.aspect, znear=1.0, zfar=1e5
        )
        scene.add(cam, pose=camera.pose)
        return scene

    ss = int(supersample)
    r = pyrender.OffscreenRenderer(camera.width * ss, camera.height * ss)
    try:
        lit, _ = r.render(
            scene_of(), flags=RenderFlags.SHADOWS_DIRECTIONAL | RenderFlags.RGBA
        )
    finally:
        r.delete()
    img = Image.fromarray(lit).resize((camera.width, camera.height), Image.LANCZOS)
    bg = Image.new("RGB", img.size, (255, 255, 255))
    bg.paste(img, mask=img.split()[3])
    return np.asarray(bg)


def content_box(images: Sequence[np.ndarray], pad: int) -> tuple[int, int, int, int]:
    """(r0, r1, c0, c1) bounding the non-white pixels of all `images`."""
    content = np.zeros(images[0].shape[:2], bool)
    for im in images:
        content |= (im < 248).any(axis=2)
    rows, cols = np.flatnonzero(content.any(axis=1)), np.flatnonzero(
        content.any(axis=0)
    )
    h, w = content.shape
    return (
        max(rows[0] - pad, 0),
        min(rows[-1] + pad + 1, h),
        max(cols[0] - pad, 0),
        min(cols[-1] + pad + 1, w),
    )


# ---------------------------------------------------------------------------
# Scene content
# ---------------------------------------------------------------------------


def rgba(
    values: np.ndarray, cmap: Any, norm: colors.Normalize, alpha: float = 1.0
) -> np.ndarray:
    c = cmap(norm(values))
    c[..., 3] = alpha
    return (c * 255).astype(np.uint8)


def building_mesh(
    ds: xr.Dataset, exaggeration: float, keep: np.ndarray | None = None
) -> dict[str, Any]:
    solid = ~ds["fluid"].values.astype(bool)
    if keep is not None:
        solid &= keep
    edges = [cell_edges(ds[d].values.astype(float)) for d in ("z", "y", "x")]
    v, f, _ = solid_surface(solid, edges)
    v[:, 2] *= exaggeration
    col = np.tile(
        np.array(colors.to_rgba(style.BUILDING_COLOR_3D)) * 255, (len(f), 1)
    ).astype(np.uint8)
    return {"vertices": v, "faces": f, "colors": col}


def iso_mesh(
    q: np.ndarray,
    threshold: float,
    spd: np.ndarray,
    coords: Sequence[np.ndarray],
    cmap: Any,
    norm: colors.Normalize,
    exaggeration: float,
    min_cells: int,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Isosurface Q = threshold (small regions dropped) coloured by |u|."""
    keep = drop_small_regions(q > threshold, min_cells)
    q = np.where(keep | (q <= threshold), q, threshold - 1.0)
    q = np.where(np.isfinite(q), q, threshold - 10 * abs(threshold) - 1.0)
    v, f, vi = isosurface(q, threshold, coords)
    v[:, 2] *= exaggeration
    vals = sample(spd, vi) if len(vi) else np.zeros(0)
    info = {"cells_above": int(keep.sum()), "faces": int(len(f))}
    return {
        "vertices": v,
        "faces": f,
        "colors": rgba(vals, cmap, norm),
        "smooth": True,
    }, info


def ground_mesh(ds: xr.Dataset, z: float = -0.05) -> dict[str, Any]:
    xe, ye = cell_edges(ds["x"].values.astype(float)), cell_edges(
        ds["y"].values.astype(float)
    )
    v = np.array(
        [[xe[0], ye[0], z], [xe[-1], ye[0], z], [xe[-1], ye[-1], z], [xe[0], ye[-1], z]]
    )
    f = np.array([[0, 1, 2], [0, 2, 3]])
    return {
        "vertices": v,
        "faces": f,
        "colors": (np.tile(colors.to_rgba(style.GROUND_COLOR_3D), (2, 1)) * 255).astype(
            np.uint8
        ),
    }


def frame_edges(
    lo: np.ndarray, hi: np.ndarray, eye: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Edges of the domain box away from the viewer: the vertical edges at
    every corner but the one nearest `eye` and the top edges meeting the
    farthest corner (they frame the domain height without crossing it)."""
    corners = [np.array([x, y]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]
    dist = [np.linalg.norm(c - eye[:2]) for c in corners]
    near, far = corners[int(np.argmin(dist))], corners[int(np.argmax(dist))]
    edges = [
        (np.r_[c, lo[2]], np.r_[c, hi[2]])
        for c in corners
        if not np.array_equal(c, near)
    ]
    for c in corners:
        if np.sum(c != far) == 1:
            edges.append((np.r_[far, hi[2]], np.r_[c, hi[2]]))
    return edges


def frame_mesh(
    edges: list[tuple[np.ndarray, np.ndarray]], radius: float, color: str
) -> dict[str, Any]:
    import trimesh

    parts = [
        trimesh.creation.cylinder(radius=radius, segment=np.array([a, b]), sections=8)
        for a, b in edges
    ]
    m = trimesh.util.concatenate(parts)
    col = (np.tile(colors.to_rgba(color), (len(m.faces), 1)) * 255).astype(np.uint8)
    return {
        "vertices": np.asarray(m.vertices),
        "faces": np.asarray(m.faces),
        "colors": col,
    }


def domain_box(ds: xr.Dataset, exaggeration: float) -> tuple[np.ndarray, np.ndarray]:
    xe, ye = cell_edges(ds["x"].values.astype(float)), cell_edges(
        ds["y"].values.astype(float)
    )
    ze = cell_edges(ds["z"].values.astype(float))
    return np.array([xe[0], ye[0], 0.0]), np.array(
        [xe[-1], ye[-1], ze[-1] * exaggeration]
    )


# ---------------------------------------------------------------------------
# Figure helpers
# ---------------------------------------------------------------------------


def panel_image(ax: plt.Axes, img: np.ndarray) -> None:
    ax.imshow(
        img, interpolation="none"
    )  # native pixels in the PDF (rendered at plot.dpi)
    ax.set_xlim(-0.5, img.shape[1] - 0.5)
    ax.set_ylim(img.shape[0] - 0.5, -0.5)
    style.field_axes(ax)


def inflow_arrow(
    ax: plt.Axes,
    camera: Camera,
    centre: np.ndarray,
    angle_deg: float,
    length_in: float = 0.2,
) -> None:
    """The inflow direction (deg from +x) projected through the camera at the
    domain centre, drawn as a 2D arrow in the lower right corner."""
    a = np.radians(angle_deg)
    p = camera.project(
        np.array([centre, centre + 50.0 * np.array([np.cos(a), np.sin(a), 0.0])])
    )
    d = (p[1] - p[0]) * [1, -1]  # pixel rows grow downwards
    d = d / np.linalg.norm(d)
    fig = ax.figure
    pos = ax.get_position()
    w_in, h_in = pos.width * fig.get_figwidth(), pos.height * fig.get_figheight()
    dx, dy = 0.5 * length_in * d[0] / w_in, 0.5 * length_in * d[1] / h_in
    cx, cy = 0.95 - 0.6 * length_in / w_in, 0.1 + 0.6 * length_in / h_in
    ax.annotate(
        "",
        xy=(cx + dx, cy + dy),
        xytext=(cx - dx, cy - dy),
        xycoords="axes fraction",
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.35,head_width=0.18",
            color="#111111",
            lw=0.9,
            shrinkA=0,
            shrinkB=0,
            path_effects=[pe.withStroke(linewidth=2.0, foreground="white")],
        ),
        zorder=7,
    )
    ax.annotate(
        "inflow",
        xy=(cx, cy - 0.6 * length_in / h_in),
        xycoords="axes fraction",
        ha="center",
        va="top",
        fontsize=6,
        path_effects=OUTLINE,
        zorder=7,
    )


def ground_scale_bar(
    ax: plt.Axes,
    camera: Camera,
    box: tuple[int, int, int, int],
    start: np.ndarray,
    end: np.ndarray,
    label: str,
) -> None:
    """A bar between two ground points, projected, labelled below."""
    p = camera.project(np.array([start, end])) - [box[2], box[0]]
    ax.plot(
        p[:, 0],
        p[:, 1],
        color="#111111",
        lw=1.1,
        solid_capstyle="butt",
        path_effects=[pe.withStroke(linewidth=2.4, foreground="white")],
        zorder=6,
    )
    ax.annotate(
        label,
        xy=p.mean(axis=0),
        xytext=(0, -3),
        textcoords="offset points",
        fontsize=6,
        ha="center",
        va="top",
        path_effects=OUTLINE,
        zorder=6,
    )


def speed_colorbar(
    fig: plt.Figure, cax: plt.Axes, cmap: Any, norm: colors.Normalize, **kw: Any
) -> Any:
    from plot_ae_fields import SPEED_LABEL, colorbar

    im = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    return colorbar(fig, im, cax, SPEED_LABEL, **kw)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def scene_q(
    ds: xr.Dataset,
    source: str,
    lead: int,
    threshold: float,
    pc: DictConfig,
    cmap: Any,
    norm: colors.Normalize,
    camera: Camera | None = None,
    sigma: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    ex = float(pc.vertical_exaggeration)
    coords = [ds[d].values.astype(float) for d in ("z", "y", "x")]
    sel = (
        {"source": source}
        if "lead" not in ds.dims
        else {"source": source, "lead": lead}
    )
    spd = speed(ds, **sel)
    q = smoothed_q(ds, float(pc.smooth_sigma_cells) if sigma is None else sigma, **sel)
    iso, info = iso_mesh(
        q, threshold, spd, coords, cmap, norm, ex, int(pc.min_region_cells)
    )
    meshes = [ground_mesh(ds), building_mesh(ds, ex), iso]
    if camera is not None:
        lo, hi = domain_box(ds, ex)
        meshes.append(
            frame_mesh(
                frame_edges(lo, hi, camera.pose[:3, 3]),
                float(pc.frame_radius_m),
                style.FRAME_COLOR_3D,
            )
        )
    return meshes, info


def render_row(
    ds: xr.Dataset, scenes: list[list[dict[str, Any]]], cam: Camera, pc: DictConfig
) -> tuple[list[np.ndarray], tuple[int, int, int, int]]:
    """Render the scenes of one row and crop them to their common content."""
    lo, hi = domain_box(ds, float(pc.vertical_exaggeration))
    images = [
        render(
            m, cam, int(pc.supersample), tuple(pc.sun), float(np.linalg.norm(hi - lo))
        )
        for m in scenes
    ]
    box = content_box(images, int(0.01 * cam.width))
    return [im[box[0] : box[1], box[2] : box[3]] for im in images], box


def assemble(
    row: dict[str, Any],
    width: float,
    cmap: Any,
    norm: colors.Normalize,
    path: pathlib.Path,
) -> None:
    """One rendered panel (row dict: images, ds, cam, box, angle) at `width`
    inches with the inflow arrow, scale bar and a vertical |u| colour bar on
    the right."""
    img = row["images"][0]
    panel_w = width - 0.5
    fig_h = img.shape[0] / img.shape[1] * panel_w
    fig = plt.figure(figsize=(width, fig_h))
    ax = fig.add_axes([0.0, 0.0, panel_w / width, 1.0])
    panel_image(ax, img)
    decorate(ax, row)
    pos = ax.get_position()
    cax = fig.add_axes(
        [
            pos.x1 + 0.08 / width,
            pos.y0 + 0.15 * pos.height,
            0.07 / width,
            0.6 * pos.height,
        ]
    )
    speed_colorbar(fig, cax, cmap, norm)
    style.save(fig, path)


def plot_hero(
    cfg: DictConfig, results: pathlib.Path, out: pathlib.Path, info: dict
) -> None:
    pc = cfg.vis3d.plot
    hc = pc.hero
    setup, sample = str(hc.case[0]), int(hc.case[1])
    ds = xr.open_dataset(
        results / "vis3d" / f"rollout_{setup}_traj_{sample:02d}.nc"
    ).load()
    u_in = float(ds.attrs["u_in"])
    q_abs = float(hc.q_threshold) * (u_in / float(pc.q_length_m)) ** 2
    cmap = plt.get_cmap(style.CMAP_SPEED)
    norm = colors.Normalize(0.0, float(hc.speed_max_m_s))
    lo, hi = domain_box(ds, float(pc.vertical_exaggeration))
    w = style.COLUMN_WIDTH * float(hc.width_fraction)
    cam = Camera(
        lo,
        hi,
        float(hc.camera.azim),
        float(hc.camera.elev),
        int(w * pc.dpi),
        int(w * pc.dpi * 0.72),
    )
    meshes, mi = scene_q(ds, "truth", int(hc.lead), q_abs, pc, cmap, norm, cam)
    images, box = render_row(ds, [meshes], cam, pc)
    li = list(ds["lead"].values).index(int(hc.lead))
    row = {
        "ds": ds,
        "cam": cam,
        "box": box,
        "images": images,
        "angle": float(ds["inflow_angle_deg"].values[li]),
        "exaggeration": float(pc.vertical_exaggeration),
    }
    assemble(row, w, cmap, norm, out / "vis3d_hero.pdf")
    info["hero"] = {
        "case": [setup, sample],
        "lead": int(hc.lead),
        "lead_time_s": float(ds["lead_time"].values[li]),
        "frame": int(ds.attrs["start"]) + int(hc.lead),
        "q_threshold_norm": float(hc.q_threshold),
        "q_threshold_s-2": q_abs,
        "u_in_m_s": u_in,
        "iso": mi,
        "inflow_angle_deg": row["angle"],
    }


def pad_images(
    images: Sequence[np.ndarray],
    boxes: Sequence[tuple[int, int, int, int]],
    height: int,
    width: int,
) -> tuple[list[np.ndarray], list[tuple[int, int, int, int]]]:
    """Centre each image on a white (height, width) canvas; the crop boxes
    (r0, r1, c0, c1) shifted so that projecting through them still lands on
    the padded pixels."""
    out, shifted = [], []
    for im, b in zip(images, boxes):
        top, left = (height - im.shape[0]) // 2, (width - im.shape[1]) // 2
        canvas = np.full((height, width, 3), 255, np.uint8)
        canvas[top : top + im.shape[0], left : left + im.shape[1]] = im
        out.append(canvas)
        shifted.append(
            (b[0] - top, b[0] - top + height, b[2] - left, b[2] - left + width)
        )
    return out, shifted


def plot_ae_q(
    cfg: DictConfig, results: pathlib.Path, out: pathlib.Path, info: dict
) -> None:
    pc = cfg.vis3d.plot
    ac = pc.ae_q
    ex = float(pc.vertical_exaggeration)
    cmap = plt.get_cmap(style.CMAP_SPEED)
    norm = colors.Normalize(0.0, float(ac.speed_max_m_s))
    sigma = float(ac.smooth_sigma_cells)
    cbar_h = 0.42  # inches below the panels for the colour bar
    col_w = style.TEXT_WIDTH / 2
    px_w = int(col_w * pc.dpi)
    rows, out_info = [], {}
    for k, case in enumerate(cfg.vis3d.autoencoder.cases):
        setup, traj = str(case[0]), int(case[1])
        ds = xr.open_dataset(
            results / "vis3d" / f"ae_{setup}_traj_{traj:02d}.nc"
        ).load()
        cam_c = ac.cameras[setup]
        lo, hi = domain_box(ds, ex)
        cam = Camera(
            lo,
            hi,
            float(cam_c.azim),
            float(cam_c.elev),
            px_w,
            int(px_w * float(ac.aspect)),
        )
        fluid = ds["fluid"].values.astype(bool)
        q_truth = smoothed_q(ds, sigma, source="truth")
        thr = float(np.percentile(q_truth[fluid], float(ac.q_percentile)))
        scenes, mi = [], {}
        for src in ("truth", "recon"):
            m, mi[src] = scene_q(ds, src, 0, thr, pc, cmap, norm, cam, sigma=sigma)
            scenes.append(m)
        images, box = render_row(ds, scenes, cam, pc)
        rows.append(
            {
                "ds": ds,
                "cam": cam,
                "box": box,
                "images": images,
                "angle": float(ds.attrs["inflow_angle_deg"]),
                "exaggeration": ex,
            }
        )
        out_info[f"{setup}_{traj}"] = {
            "geometry": str(ds.attrs["geometry"]),
            "time_index": int(ds.attrs["time_index"]),
            "time_s": float(ds.attrs["time_s"]),
            "q_percentile": float(ac.q_percentile),
            "q_threshold_s-2": thr,
            "u_in_m_s": float(ds.attrs["u_in"]),
            "inflow_angle_deg": float(ds.attrs["inflow_angle_deg"]),
            "inflow_speed_m_s": float(ds.attrs["inflow_speed"]),
            "rmse_m_s": float(ds.attrs["rmse_m_s"]),
            "smooth_sigma_cells": sigma,
            "iso": mi,
        }
    hgt = max(r["images"][0].shape[0] for r in rows)
    wid = max(r["images"][0].shape[1] for r in rows)
    for r in rows:
        r["images"], boxes = pad_images(r["images"], [r["box"]] * 2, hgt, wid)
        r["box"] = boxes[0]
    gap = 0.24  # inches above each row for the column titles / panel labels
    panel_h = hgt / wid * col_w
    fig_h = len(rows) * (panel_h + gap) + cbar_h
    fig = plt.figure(figsize=(style.TEXT_WIDTH, fig_h))
    titles = ("uDALES", "Autoencoder (B)")
    names = [str(n) for n in ac.row_names]
    letter = iter("abcdefgh")
    for i, r in enumerate(rows):
        y0 = (fig_h - (i + 1) * (panel_h + gap)) / fig_h
        for j, img in enumerate(r["images"]):
            ax = fig.add_axes([j * 0.5, y0, 0.5, panel_h / fig_h])
            panel_image(ax, img)
            decorate(ax, r)
            ax.text(
                0.5,
                1.0,
                f"{titles[j]}, {names[i]}",
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=7,
            )
            ax.text(
                0.02,
                1.0,
                f"({next(letter)})",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=7,
                fontweight="bold",
            )
    cax = fig.add_axes([0.35, 0.55 * cbar_h / fig_h, 0.3, 0.06 / fig_h])
    speed_colorbar(fig, cax, cmap, norm, orientation="horizontal")
    style.save(fig, out / "ae_qcriterion.pdf")
    info["ae_q"] = out_info


def decorate(ax: plt.Axes, r: dict[str, Any], bar_m: float = 200.0) -> None:
    """Inflow arrow and a scale bar along the domain edge nearest the camera."""
    ds, cam, box = r["ds"], r["cam"], r["box"]
    lo, hi = domain_box(ds, 1.0)
    centre = (lo + hi) / 2
    centre[2] = 0.0
    inflow_arrow(ax, cam, centre, r["angle"])
    # The front corner (largest image row) and the edge from it that runs
    # most horizontally in the image; the bar ends 20 m from that corner.
    corners = np.array([[x, y, 0.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
    rows = cam.project(corners)[:, 1]
    c = corners[int(np.argmax(rows))]
    best = None
    for axis in (0, 1):
        other = c.copy()
        other[axis] = lo[axis] if c[axis] == hi[axis] else hi[axis]
        p = cam.project(np.array([c, other]))
        slope = abs(p[1, 1] - p[0, 1]) / max(abs(p[1, 0] - p[0, 0]), 1e-9)
        if best is None or slope < best[0]:
            best = (slope, other)
    assert best is not None
    unit = (best[1] - c) / np.linalg.norm(best[1] - c)
    start = c + 20.0 * unit
    ground_scale_bar(ax, cam, box, start, start + bar_m * unit, f"{bar_m:g} m")
    # Domain height at the top of the farthest vertical frame edge.
    ex = float(r.get("exaggeration", 1.0))
    eye = cam.pose[:3, 3]
    far = corners[int(np.argmax(np.linalg.norm(corners[:, :2] - eye[:2], axis=1)))]
    top = cell_edges(ds["z"].values.astype(float))[-1]
    p = cam.project(np.array([[far[0], far[1], top * ex]]))[0] - [box[2], box[0]]
    ax.annotate(
        f"{top:g} m",
        xy=p,
        xytext=(2, 0),
        textcoords="offset points",
        fontsize=6,
        ha="left",
        va="center",
        color="#555555",
        path_effects=OUTLINE,
        zorder=6,
    )


def run(cfg: DictConfig) -> None:
    style.apply_style()
    results = REPO / cfg.results_dir
    out = REPO / cfg.figures_dir
    info: dict[str, Any] = {}
    figures = {"hero": plot_hero, "ae_q": plot_ae_q}
    for name in cfg.vis3d.plot.figures:
        figures[str(name)](cfg, results, out, info)
    path = results / "vis3d" / "plot_info.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(old | {k: v for k, v in info.items() if v}, indent=1))
    print(f"Saved the 3D figure in {out}")


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
