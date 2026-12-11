"""3D figures of the SCALES time-stepper rollouts (rendered scenes).

Rendering runs on the CPU with Mesa's software rasteriser (llvmpipe) in the
pyrender venv of requirements-vis3d.txt, never on the GPU:

    cd /export/scratch1/ntm/pyurbanair && \
    __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
    LIBGL_ALWAYS_SOFTWARE=1 PYOPENGL_PLATFORM=egl LP_NUM_THREADS=4 OMP_NUM_THREADS=4 \
    /export/scratch1/ntm/tools/vis3d-venv/bin/python papers/SCALES_experiments/plot_stepper_3d.py \
        hydra.run.dir=.temp/stepper_figs/hydra_3d

The script aborts unless the GL renderer string contains "llvmpipe". Options
(defaults in DEFAULTS below) are overridden as `+stepper_3d.<key>=<value>`,
e.g. `+stepper_3d.figures=[q_main]`, `+stepper_3d.force=true` (re-render
every panel), `+stepper_3d.force_fields=true` (re-extract the 3D fields).

Reads (read only): `{results_dir}/vis3d/rollout_*.nc` (compute_vis3d.py), the
full 50-step rollout states `{rollout.bulk_dir}/<setup>/rollouts/<label>/`,
the uDALES states `{rollout.setups.<setup>.data_dir}/state/test/`, and the
full-length rollout reductions `{rollout_extra.bulk_dir}/<setup>/<source>/
traj_XX.nc` (block_cov, block_count) with `<setup>/truth/reference_XX.json`.
Paris (`rollout_extra.paris`, all models zero-shot; data access through
paris.py): the case `map_case` in the subdomain `zooms[paris_zoom]` (896 m, the
Barcelona domain size): single leads of `paris.truth_fields_file` (uDALES) and
`<model folder>/traj_00_fields.nc`, and the zoom slab of block_cov of traj_00.nc.

Cache-only: the raw data of UrbanTALES / Barcelona are no longer local. Their
panels come from render3d/ (the hashes of their settings are unchanged), H and
the TKE volumes from the previous render3d/info.json; fields3d_{realistic,
barcelona}_*.nc and vis3d/ hold their velocities. Never force them.

Caches, `{results_dir}/rollout_figs/`:
  fields3d_<setup>_traj<NN>.nc  u, v, w (entry, z, y, x; m/s) of single leads
                                read from the full rollout states (entry =
                                "<label>@<lead>")
  paris/fields3d_<case>_traj00_<zoom>.nc  the same for the Paris subdomain plus
                                a one-cell margin (so Q equals that of the
                                full domain); entries "<folder>@<lead>"
  render3d/<figure>__<panel>__<hash>.png  every rendered panel (uncropped),
                                keyed by a hash of all its settings
  render3d/info.json            settings, thresholds, enclosed volumes

Sources (rows) are those of the 2D field figures (plot_stepper_fields.py):
uDALES, SCALES-S, SCALES, SSRolling, Local-FNO; on Barcelona the fine-tuned
models, then SCALES zero-shot as a marked last row.

Figures, manuscripts/scales_copy/figures/results/stepper/ (PDF + PNG):
  stepper_3d_q_main      Q-criterion isosurfaces at lead 50 (250 s, the last
                         full 3D state): rows = cases (UrbanTALES AU-Bri-V1
                         traj 3, Barcelona traj 0), columns = uDALES, SCALES,
                         SSRolling; a third row Paris (zoom A) with an inset
                         of the whole Paris domain marking the subdomain
  stepper_3d_q_evolution, stepper_3d_q_evolution_barcelona, stepper_3d_q_evolution_paris
                         rows = sources, columns = leads 1, 10, 50
                         (`evolution_cases` selects which are drawn)
  stepper_3d_tke         isosurfaces of the time-mean resolved TKE / U_in^2
                         of the full-length rollouts (block_cov), coloured by
                         height: rows = sources, columns = cases (Paris:
                         zoom A of the full-length rollouts, all blocks)

Q-criterion: of the unsmoothed velocity (central differences), at the
`q_percentile` percentile of the uDALES Q over the fluid cells of the same
case and lead (so the uDALES surface always encloses 100 - q_percentile % of
the fluid; on Paris over the fluid of the rendered subdomain), connected
regions under vis3d.plot.min_region_cells cells dropped, coloured by |u| / U_in. The corner of a model panel gives its volume
above the threshold relative to uDALES (before the region filter).

Rendering: plot_vis3d.render (sun with an 8192 px shadow map, fill light,
vis3d.plot dpi / supersample), ~4-8 s per panel at 700 dpi x 3.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys
import time
from typing import Any, Callable

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import hydra  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib import colors  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import plot_vis3d as pv  # noqa: E402
import style  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
FIG_DIR = REPO / "manuscripts" / "scales_copy" / "figures" / "results" / "stepper"
PREFIX = "stepper_3d"

DEFAULTS = OmegaConf.create(
    {
        "force": False,
        "force_fields": False,
        "out_dir": None,  # figure directory (null: the manuscript's)
        "figures": ["q_main", "q_evolution", "tke"],
        # Print dpi and supersampling (null: vis3d.plot's).
        "dpi": None,
        "supersample": None,
        "speed_max": 1.2,  # |u| / U_in, the 2 m limit of the 2D field figures
        "q_percentile": 95.0,  # of the uDALES Q over the fluid cells
        "camera": {"azim": 300.0, "elev": 25.0},
        "aspect": 0.72,
        "realistic_traj": 3,
        "barcelona_traj": 0,
        "paris_zoom": "A",  # the rendered subdomain (rollout_extra.paris.zooms)
        "evolution_cases": [
            "realistic",
            "barcelona",
            "paris",
        ],  # the q_evolution figures to draw
        "leads": [1, 10, 50],
        "tke": {"threshold": 0.04, "height_max_m": 100.0},
    }
)

TRUTH = "truth"
ZERO_SHOT = "SCALES\n(zero-shot)"
CASE_NAMES = {
    "realistic": "UrbanTALES",
    "barcelona": "Barcelona",
    "paris": "Paris (zero-shot)",
}
# (row header, rollout label of the 50-step states, source of the full-length
# reductions) per case.
SOURCES = {
    "realistic": [
        ("uDALES", TRUTH, "uDALES"),
        ("SCALES-S", "dft_s_realistic", "SCALES-S"),
        ("SCALES", "dft_b_realistic", "SCALES"),
        ("SSRolling", "ssrolling_realistic", "SSRolling"),
        ("Local-FNO", "local_fno_realistic", "Local-FNO"),
    ],
    "barcelona": [
        ("uDALES", TRUTH, "uDALES"),
        ("SCALES-S", "dft_s_barcelona", "SCALES-S (fine-tuned)"),
        ("SCALES", "dft_b_barcelona", "SCALES (fine-tuned)"),
        ("SSRolling", "ssrolling_barcelona", "SSRolling"),
        ("Local-FNO", "local_fno_barcelona", "Local-FNO"),
        (ZERO_SHOT, "dft_b_realistic", "SCALES"),
    ],
}
MAIN_COLUMNS = ["uDALES", "SCALES", "SSRolling"]
U_IN = r"U_\mathrm{in}"
INFO: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


class Case:
    """One trajectory: geometry, reference scales and lazy velocity fields."""

    def __init__(
        self, cfg: DictConfig, setup: str, traj: int, force_fields: bool
    ) -> None:
        self.cfg, self.setup, self.traj = cfg, setup, traj
        results = REPO / cfg.results_dir
        self.vis = xr.open_dataset(
            results / "vis3d" / f"rollout_{setup}_traj_{traj:02d}.nc"
        )
        self.geo = xr.Dataset(
            {"fluid": self.vis["fluid"].load()},
            coords={d: self.vis[d].values for d in ("z", "y", "x")},
        )
        self.fluid = self.geo["fluid"].values.astype(bool)
        self.bulk = pathlib.Path(cfg.rollout_extra.bulk_dir) / setup
        ref = self.bulk / "truth" / f"reference_{traj:02d}.json"
        # Cache-only when the raw data is gone: H from the previous info.json.
        self.ref = (
            json.loads(ref.read_text()) if ref.exists() else {"H": INFO[setup]["H_m"]}
        )
        self.u_in = float(self.vis.attrs["u_in"])
        self.geometry = str(self.vis.attrs["geometry"])
        self.cache = results / "rollout_figs" / f"fields3d_{setup}_traj{traj:02d}.nc"
        self.force_fields = force_fields
        self._fields: dict[str, np.ndarray] | None = None

    def angle(self, lead: int) -> float:
        leads = list(self.vis["lead"].values)
        return float(
            self.vis["inflow_angle_deg"].values[
                leads.index(lead) if lead in leads else 1
            ]
        )

    def _extract(self, label: str, lead: int) -> np.ndarray:
        if label == "truth":
            path = (
                REPO
                / self.cfg.rollout.setups[self.setup].data_dir
                / "state"
                / "test"
                / f"sample_{self.traj:04d}.nc"
            )
            ds = xr.open_dataset(path)
            fr = ds.isel(time=int(self.vis.attrs["start"]) + lead)
            return np.stack([fr[c].values for c in ("u", "v", "w")]).astype(np.float32)
        path = (
            pathlib.Path(self.cfg.rollout.bulk_dir)
            / self.setup
            / "rollouts"
            / label
            / f"sample_{self.traj:04d}.nc"
        )
        ds = xr.open_dataset(path)
        k = int(np.flatnonzero(ds["lead"].values == lead)[0])
        fr = ds.isel(time=k)
        return np.stack([fr[c].values for c in ("u", "v", "w")]).astype(np.float32)

    def _load_cache(self) -> dict[str, np.ndarray]:
        if self._fields is None:
            self._fields = {}
            if self.cache.exists() and not self.force_fields:
                with xr.open_dataset(self.cache) as ds:
                    for e in ds["entry"].values:
                        self._fields[str(e)] = np.stack(
                            [ds[c].sel(entry=e).values for c in ("u", "v", "w")]
                        )
        return self._fields

    def ensure(self, entries: list[tuple[str, int]]) -> None:
        """Extract the (label, lead) fields missing from the cache and rewrite it."""
        have = self._load_cache()
        missing = [
            (lab, ld)
            for lab, ld in entries
            if f"{lab}@{ld}" not in have and not self.in_vis(lab, ld)
        ]
        if not missing:
            return
        for lab, ld in missing:
            print(
                f"  extracting {self.setup} traj {self.traj} {lab} lead {ld}",
                flush=True,
            )
            have[f"{lab}@{ld}"] = self._extract(lab, ld)
        keys = sorted(have)
        arr = np.stack([have[k] for k in keys])  # (entry, 3, z, y, x)
        ds = xr.Dataset(
            {
                c: (("entry", "z", "y", "x"), arr[:, i])
                for i, c in enumerate(("u", "v", "w"))
            },
            coords={"entry": keys, **{d: self.geo[d].values for d in ("z", "y", "x")}},
            attrs={
                "setup": self.setup,
                "traj": self.traj,
                "note": "single leads of the 50-step rollouts (plot_stepper_3d.py); truth@0 = start frame",
            },
        )
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache.with_suffix(".tmp.nc")
        enc = {
            c: {"zlib": True, "complevel": 4, "least_significant_digit": 3}
            for c in ("u", "v", "w")
        }
        ds.to_netcdf(tmp, encoding=enc)
        tmp.replace(self.cache)

    def in_vis(self, label: str, lead: int) -> bool:
        return label in self.vis["source"].values and lead in self.vis["lead"].values

    def vel(self, label: str, lead: int) -> np.ndarray:
        """(3, z, y, x) velocity of `label` at `lead`."""
        if self.in_vis(label, lead):
            s = self.vis.sel(source=label, lead=lead)
            return np.stack([s[c].values for c in ("u", "v", "w")]).astype(np.float32)
        self.ensure([(label, lead)])
        return self._load_cache()[f"{label}@{lead}"]

    def q(self, label: str, lead: int) -> np.ndarray:
        """Q-criterion (s^-2) of the unsmoothed velocity, -inf in solids."""
        return pv.smoothed_q(self.panel_ds(self.vel(label, lead)), 0.0)

    def panel_ds(self, vel: np.ndarray) -> xr.Dataset:
        ds = self.geo.copy()
        for i, c in enumerate(("u", "v", "w")):
            ds[c] = (("z", "y", "x"), vel[i])
        return ds

    def stats_source(self, name: str) -> xr.Dataset:
        return xr.open_dataset(self.bulk / name / f"traj_{self.traj:02d}.nc")

    def has_stats(self, name: str) -> bool:
        return (self.bulk / name / f"traj_{self.traj:02d}.nc").exists()


def time_mean_tke(ds: xr.Dataset) -> np.ndarray:
    """Block-count weighted mean of the per-block 0.5 (uu + vv + ww)."""
    cnt = ds["block_count"].values.astype(float)
    k = np.zeros(ds["block_cov"].shape[2:])
    for b in range(len(cnt)):
        cov = ds["block_cov"].isel(block=b)
        k += (
            cnt[b]
            * 0.5
            * sum(cov.sel(pair=p).values.astype(np.float64) for p in ("uu", "vv", "ww"))
        )
    return k / cnt.sum()


class ParisCase(Case):
    """The Paris case (`rollout_extra.paris.map_case`, zero-shot) in the subdomain
    `paris.zooms[zoom]` (the Barcelona domain size): single leads of the
    per-lead full states (uDALES: paris.truth_fields_file), cached with a
    one-cell margin so that the Q-criterion of the subdomain equals that of
    the whole domain; time-mean TKE from the reductions traj_00.nc."""

    PAD = 1

    def __init__(self, cfg: DictConfig, zoom: str, force_fields: bool) -> None:
        import paris

        self.paris, self.cfg, self.traj = paris, cfg, 0
        self.setup = str(cfg.rollout_extra.paris.map_case)
        y0, x0, side = (float(v) for v in cfg.rollout_extra.paris.zooms[zoom])
        z, y, x = paris.grid(cfg, self.setup)
        iy, ix, n = round(y0 / paris.DX), round(x0 / paris.DX), round(side / paris.DX)
        self.box = (slice(iy, iy + n), slice(ix, ix + n))
        self.pbox = (
            slice(iy - self.PAD, iy + n + self.PAD),
            slice(ix - self.PAD, ix + n + self.PAD),
        )
        self.pcoords = {"z": z, "y": y[self.pbox[0]], "x": x[self.pbox[1]]}
        self.pfluid = paris.fluid(cfg, self.setup)[:, self.pbox[0], self.pbox[1]]
        self.fluid = self.crop(self.pfluid)
        self.geo = xr.Dataset(
            {"fluid": (("z", "y", "x"), self.fluid.astype(np.int8))},
            coords={"z": z, "y": y[self.box[0]], "x": x[self.box[1]]},
        )
        self.ref = paris.reference(cfg, self.setup)
        self.u_in = float(self.ref["U_in"])
        self.geometry = f"paris zoom {zoom} {cfg.rollout_extra.paris.zooms[zoom]}"
        self._angle = paris.inflow_angle(cfg, self.setup)
        self.cache = paris.cache_dir(cfg) / f"fields3d_{self.setup}_traj00_{zoom}.nc"
        self.force_fields = force_fields
        self._fields = None

    def crop(self, a: np.ndarray) -> np.ndarray:
        """The subdomain of a padded (..., y, x) array."""
        return a[..., self.PAD : -self.PAD, self.PAD : -self.PAD]

    def angle(self, lead: int) -> float:
        return float(self._angle[self.paris.START + lead])

    def in_vis(self, label: str, lead: int) -> bool:
        return False

    def _extract(self, label: str, lead: int) -> np.ndarray:
        p = self.paris
        f = p.Fields(
            p.truth_fields_file(self.cfg, self.setup)
            if label == TRUTH
            else p.fields_file(self.cfg, self.setup, label)
        )
        try:
            return f.lead(lead)[:, :, self.pbox[0], self.pbox[1]]
        finally:
            f.close()

    def ensure(self, entries: list[tuple[str, int]]) -> None:
        # The cache holds the padded subdomain: write it on padded coordinates.
        geo, self.geo = self.geo, xr.Dataset(coords=self.pcoords)
        try:
            super().ensure(entries)
        finally:
            self.geo = geo

    def vel(self, label: str, lead: int) -> np.ndarray:
        return self.crop(super().vel(label, lead))

    def q(self, label: str, lead: int) -> np.ndarray:
        ds = xr.Dataset(
            {"fluid": (("z", "y", "x"), self.pfluid.astype(np.int8))},
            coords=self.pcoords,
        )
        for i, c in enumerate(("u", "v", "w")):
            ds[c] = (("z", "y", "x"), super().vel(label, lead)[i])
        return self.crop(pv.smoothed_q(ds, 0.0))

    def stats_source(self, name: str) -> xr.Dataset:
        with xr.open_dataset(self.paris.reductions(self.cfg, self.setup, name)) as ds:
            out = (
                ds[["block_cov", "block_count"]]
                .isel(y=self.box[0], x=self.box[1])
                .load()
            )
            return out.assign_coords(lead=ds["lead"].values)

    def has_stats(self, name: str) -> bool:
        return self.paris.reductions(self.cfg, self.setup, name).exists()


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def check_llvmpipe() -> str:
    import pyrender
    from OpenGL.GL import GL_RENDERER, glGetString

    r = pyrender.OffscreenRenderer(16, 16)
    try:
        name = glGetString(GL_RENDERER).decode()
    finally:
        r.delete()
    if "llvmpipe" not in name:
        raise SystemExit(
            f"GL renderer is {name!r}, not llvmpipe: set the Mesa variables of the docstring"
        )
    return name


class Renderer:
    def __init__(self, cfg: DictConfig, sc: DictConfig) -> None:
        self.pc = cfg.vis3d.plot
        self.sc = sc
        self.dir = REPO / cfg.results_dir / "rollout_figs" / "render3d"
        self.dir.mkdir(parents=True, exist_ok=True)

    def panel(
        self,
        fig: str,
        name: str,
        key: dict[str, Any],
        cam: pv.Camera,
        scene_size: float,
        build: Callable[[], list[dict[str, Any]]],
    ) -> np.ndarray:
        """The cached render of a panel, or render `build()`'s meshes and cache it."""
        from PIL import Image

        full = {
            "key": key,
            "v": 3,
            "dpi": int(self.sc.dpi),
            "ss": int(self.sc.supersample),
            "sun": list(self.pc.sun),
            "cam": [cam.width, cam.height, np.round(cam.pose, 4).tolist()],
        }
        h = hashlib.sha1(
            json.dumps(full, sort_keys=True, default=str).encode()
        ).hexdigest()[:10]
        path = self.dir / f"{fig}__{name}__{h}.png"
        if path.exists() and not self.sc.force:
            return np.asarray(Image.open(path).convert("RGB"))
        t0 = time.time()
        img = pv.render(
            build(), cam, int(self.sc.supersample), tuple(self.pc.sun), scene_size
        )
        Image.fromarray(img).save(path)
        print(f"  rendered {fig}/{name}: {time.time() - t0:.1f} s", flush=True)
        return img


def base_meshes(geo: xr.Dataset, cam: pv.Camera, pc: DictConfig) -> list[dict]:
    lo, hi = pv.domain_box(geo, 1.0)
    return [
        pv.ground_mesh(geo),
        pv.building_mesh(geo, 1.0),
        pv.frame_mesh(
            pv.frame_edges(lo, hi, cam.pose[:3, 3]),
            float(pc.frame_radius_m),
            style.FRAME_COLOR_3D,
        ),
    ]


def make_camera(geo: xr.Dataset, sc: DictConfig, width_in: float) -> pv.Camera:
    lo, hi = pv.domain_box(geo, 1.0)
    px = int(width_in * int(sc.dpi))
    return pv.Camera(
        lo,
        hi,
        float(sc.camera.azim),
        float(sc.camera.elev),
        px,
        int(px * float(sc.aspect)),
    )


def scene_size(geo: xr.Dataset) -> float:
    lo, hi = pv.domain_box(geo, 1.0)
    return float(np.linalg.norm(hi - lo))


def iso_panel(
    R: Renderer,
    fig: str,
    name: str,
    key: dict[str, Any],
    case: Case,
    cam: pv.Camera,
    field: Callable[[], np.ndarray],
    thr: float,
    colour: Callable[[], np.ndarray],
    cmap: Any,
    norm: colors.Normalize,
) -> np.ndarray:
    """A panel with the isosurface `field()` = thr (-inf in solids) coloured by `colour()`."""
    pc = R.pc
    key = {
        **key,
        "setup": case.setup,
        "traj": case.traj,
        "thr": thr,
        "min": int(pc.min_region_cells),
        "clim": [norm.vmin, norm.vmax],
    }

    def build() -> list[dict]:
        coords = [case.geo[d].values.astype(float) for d in ("z", "y", "x")]
        iso, _ = pv.iso_mesh(
            field(), thr, colour(), coords, cmap, norm, 1.0, int(pc.min_region_cells)
        )
        return base_meshes(case.geo, cam, pc) + [iso]

    return R.panel(fig, name, key, cam, scene_size(case.geo), build)


# ---------------------------------------------------------------------------
# Figure layout
# ---------------------------------------------------------------------------

LEFT = 0.3  # inches for the row headers
PANEL_WIDTH = (style.TEXT_WIDTH - LEFT) / 3
INSET_WIDTH = 0.7  # inches: the Paris domain overview in the corner of a Paris panel


def grid_figure(
    path: pathlib.Path,
    images: list[list[np.ndarray | None]],
    row_labels: list[str],
    col_titles: list[str],
    notes: list[list[str]],
    decos: dict[tuple[int, int], dict[str, Any]],
    cbar: dict[str, Any],
    marked_last_row: bool = False,
    insets: dict[tuple[int, int], tuple[np.ndarray, str]] | None = None,
) -> None:
    """Panels (rows x cols, None = empty) cropped to their common content;
    row headers on the left, column headers on top, `notes` in the top right
    corner of the panels, the inflow arrow / scale bar / domain height on the
    panels of `decos` (decorate's row dict without box), one colour bar below.
    `marked_last_row` sets the last row apart by a rule (the zero-shot row);
    `insets` = (image, label) drawn in the lower left corner of a panel."""
    from plot_ae_fields import colorbar

    flat = [im for row in images for im in row if im is not None]
    box = pv.content_box(flat, int(0.01 * flat[0].shape[1]))
    box = (max(box[0] - int(0.03 * flat[0].shape[0]), 0),) + box[
        1:
    ]  # room for the domain-height label
    nr, nc = len(images), len(images[0])
    pw = PANEL_WIDTH
    ph = (box[1] - box[0]) / (box[3] - box[2]) * pw
    width = LEFT + nc * pw
    top, gap, bottom, mark = 0.16, 0.04, 0.42, 0.1
    fig_h = top + nr * (ph + gap) + bottom + (mark if marked_last_row else 0.0)
    fig = plt.figure(figsize=(width, fig_h))
    for r in range(nr):
        y_top = (
            top + r * (ph + gap) + (mark if marked_last_row and r == nr - 1 else 0.0)
        )
        y0 = 1 - (y_top + ph) / fig_h
        if marked_last_row and r == nr - 1:
            yl = 1 - (y_top - 0.5 * (mark + gap)) / fig_h
            fig.add_artist(plt.Line2D([0.01, 0.99], [yl, yl], color="#888888", lw=0.5))
        fig.text(
            0.5 * LEFT / width,
            y0 + 0.5 * ph / fig_h,
            row_labels[r],
            rotation=90,
            ha="center",
            va="center",
            fontsize=7,
            linespacing=1.0,
        )
        for c in range(nc):
            im = images[r][c]
            if im is None:
                continue
            ax = fig.add_axes([(LEFT + c * pw) / width, y0, pw / width, ph / fig_h])
            pv.panel_image(ax, im[box[0] : box[1], box[2] : box[3]])
            if notes[r][c]:
                ax.text(
                    0.985,
                    0.97,
                    notes[r][c],
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=6,
                )
            if (r, c) in decos:
                pv.decorate(ax, {**decos[(r, c)], "box": box})
            if insets and (r, c) in insets:
                ins, label = insets[(r, c)]
                ins = ins[
                    slice(*pv.content_box([ins], 2)[:2]),
                    slice(*pv.content_box([ins], 2)[2:]),
                ]
                w = INSET_WIDTH / pw
                iax = ax.inset_axes(
                    [0.0, 0.0, w, w * ins.shape[0] / ins.shape[1] * pw / ph]
                )
                pv.panel_image(iax, ins)
                iax.text(
                    0.5,
                    1.0,
                    label,
                    transform=iax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=5,
                )
    for c in range(nc):
        fig.text(
            (LEFT + (c + 0.5) * pw) / width,
            1 - 0.5 * top / fig_h,
            col_titles[c],
            ha="center",
            va="center",
            fontsize=7,
        )
    wfrac = 2.0 / width
    cax = fig.add_axes(
        [(LEFT + 0.5 * nc * pw) / width - wfrac / 2, 0.24 / fig_h, wfrac, 0.06 / fig_h]
    )
    sm = plt.cm.ScalarMappable(norm=cbar["norm"], cmap=cbar["cmap"])
    colorbar(
        fig, sm, cax, cbar["label"], orientation="horizontal", **cbar.get("kw", {})
    )
    style.save(fig, path)
    print(f"Saved {path}", flush=True)


def lead_s(lead: int) -> str:
    return f"{5 * lead:g} s"


def deco(case: Case, cam: pv.Camera, lead: int) -> dict[str, Any]:
    return {"ds": case.geo, "cam": cam, "angle": case.angle(lead), "exaggeration": 1.0}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


class QPanels:
    """Q-criterion panels of a case: thresholds from uDALES per lead, the
    enclosed volume of every source and the rendered panels."""

    def __init__(self, R: Renderer, sc: DictConfig, case: Case) -> None:
        self.R, self.sc, self.case = R, sc, case
        self.cam = make_camera(case.geo, sc, PANEL_WIDTH)
        self.cmap = plt.get_cmap(style.CMAP_SPEED)
        self.norm = colors.Normalize(0.0, float(sc.speed_max))
        self.cbar = {
            "cmap": self.cmap,
            "norm": self.norm,
            "label": rf"$|\mathbf{{u}}|/{U_IN}$",
        }
        self._q: dict[tuple[str, int], np.ndarray] = {}
        self.info = INFO.setdefault("q", {}).setdefault(case.setup, {})

    def q(self, label: str, lead: int) -> np.ndarray:
        if (label, lead) not in self._q:
            self._q[(label, lead)] = self.case.q(label, lead)
        return self._q[(label, lead)]

    def threshold(self, lead: int) -> float:
        thr = float(
            np.percentile(
                self.q(TRUTH, lead)[self.case.fluid], float(self.sc.q_percentile)
            )
        )
        h = float(self.case.ref["H"])
        self.info.setdefault(f"lead_{lead}", {}).update(
            {
                "q_threshold_s-2": thr,
                "q_threshold_Uin2_H2": thr * (h / self.case.u_in) ** 2,
            }
        )
        return thr

    def panel(self, label: str, lead: int) -> tuple[np.ndarray, str]:
        """The rendered panel and its note: the volume above the threshold
        relative to uDALES (empty for uDALES)."""
        case, thr = self.case, self.threshold(lead)
        frac = float((self.q(label, lead)[case.fluid] > thr).mean())
        rel = frac / (1 - float(self.sc.q_percentile) / 100)
        self.info[f"lead_{lead}"][label] = {
            "fluid_fraction_above": frac,
            "relative_to_uDALES": rel,
        }
        img = iso_panel(
            self.R,
            "q",
            f"{case.setup}{case.traj}_{label.replace(' ', '_')}_{lead}",
            {"kind": "q", "label": label, "lead": lead},
            case,
            self.cam,
            lambda: self.q(label, lead),
            thr,
            lambda: np.sqrt((case.vel(label, lead) ** 2).sum(0)) / case.u_in,
            self.cmap,
            self.norm,
        )
        if label != TRUTH:
            self._q.pop((label, lead), None)
        return img, ("" if label == TRUTH else f"{rel:.2f}")


def fig_q_main(sc: DictConfig, R: Renderer, cases: dict[str, Case]) -> None:
    lead = int(sc.leads[-1])
    images, notes, decos, insets = [], [], {}, {}
    for r, (setup, case) in enumerate(cases.items()):
        qp = QPanels(R, sc, case)
        labels = {h: lab for h, lab, _ in SOURCES[setup]}
        row = [qp.panel(labels[h], lead) for h in MAIN_COLUMNS]
        images.append([p[0] for p in row])
        notes.append([p[1] for p in row])
        decos[(r, 0)] = deco(case, qp.cam, lead)
        if isinstance(case, ParisCase):
            insets[(r, 0)] = overview_panel(R, sc, case)
    grid_figure(
        pathlib.Path(sc.out_dir) / f"{PREFIX}_q_main.pdf",
        images,
        [CASE_NAMES[s] for s in cases],
        MAIN_COLUMNS,
        notes,
        decos,
        qp.cbar,
        insets=insets,
    )


def fig_q_evolution(sc: DictConfig, R: Renderer, cases: dict[str, Case]) -> None:
    leads = [int(x) for x in sc.leads]
    for setup, case in cases.items():
        if setup not in sc.evolution_cases:
            continue
        qp = QPanels(R, sc, case)
        case.ensure([(lab, ld) for _, lab, _ in SOURCES[setup] for ld in leads])
        rows = [[qp.panel(lab, ld) for ld in leads] for _, lab, _ in SOURCES[setup]]
        insets = (
            {(0, 0): overview_panel(R, sc, case)}
            if isinstance(case, ParisCase)
            else None
        )
        suffix = "" if setup == "realistic" else f"_{setup}"
        grid_figure(
            pathlib.Path(sc.out_dir) / f"{PREFIX}_q_evolution{suffix}.pdf",
            [[p[0] for p in row] for row in rows],
            [h for h, _, _ in SOURCES[setup]],
            [lead_s(ld) for ld in leads],
            [[p[1] for p in row] for row in rows],
            {(0, 0): deco(case, qp.cam, 10)},
            qp.cbar,
            marked_last_row=SOURCES[setup][-1][0] == ZERO_SHOT,
            insets=insets,
        )


def overview_panel(
    R: Renderer, sc: DictConfig, case: "ParisCase"
) -> tuple[np.ndarray, str]:
    """The buildings of the whole Paris domain with the rendered subdomain as a
    red box (an inset of INSET_WIDTH) and its label."""
    p = case.paris
    z, y, x = p.grid(case.cfg, case.setup)
    geo = xr.Dataset(
        {"fluid": (("z", "y", "x"), p.fluid(case.cfg, case.setup).astype(np.int8))},
        coords={"z": z, "y": y, "x": x},
    )
    cam = make_camera(geo, sc, INSET_WIDTH)
    (lo, hi), top = pv.domain_box(case.geo, 1.0), pv.domain_box(geo, 1.0)[1]
    ring = [
        ((lo[0], lo[1]), (hi[0], lo[1])),
        ((hi[0], lo[1]), (hi[0], hi[1])),
        ((hi[0], hi[1]), (lo[0], hi[1])),
        ((lo[0], hi[1]), (lo[0], lo[1])),
    ]
    edges = [(np.r_[a, 0.0], np.r_[a, hi[2]]) for a, _ in ring]
    edges += [(np.r_[a, h], np.r_[b, h]) for h in (1.0, hi[2]) for a, b in ring]
    img = R.panel(
        "overview",
        f"{case.setup}_{sc.paris_zoom}",
        {"kind": "overview", "box": [lo.tolist(), hi.tolist()]},
        cam,
        scene_size(geo),
        lambda: base_meshes(geo, cam, R.pc) + [pv.frame_mesh(edges, 25.0, "#D62728")],
    )
    return img, rf"Paris, {top[0] / 1000:.1f} km $\times$ {top[1] / 1000:.1f} km"


def fig_tke(sc: DictConfig, R: Renderer, cases: dict[str, Case]) -> None:
    tc = sc.tke
    cmap, norm = plt.get_cmap("viridis"), colors.Normalize(0.0, float(tc.height_max_m))
    cbar = {
        "cmap": cmap,
        "norm": norm,
        "label": "height $z$ (m)",
        "kw": {"extend": "max"},
    }
    thr = float(tc.threshold)
    headers = [h for h, _, _ in SOURCES["barcelona"]]
    images: list[list[np.ndarray | None]] = [[None] * len(cases) for _ in headers]
    notes = [[""] * len(cases) for _ in headers]
    decos = {}
    for c, (setup, case) in enumerate(cases.items()):
        cam = make_camera(case.geo, sc, PANEL_WIDTH)
        decos[(0, c)] = deco(case, cam, 10)
        height = np.broadcast_to(
            case.geo["z"].values.astype(float)[:, None, None], case.fluid.shape
        )
        info = INFO.setdefault("tke", {}).setdefault(setup, {})
        fracs = {}
        for h, _, src in SOURCES[setup]:
            if case.has_stats(src):
                with case.stats_source(src) as ds:
                    k = np.where(case.fluid, time_mean_tke(ds) / case.u_in**2, -np.inf)
                    info["leads"] = int(ds.sizes["lead"])
                    info["blocks"] = int(ds.sizes["block"])
                fracs[h] = float((k[case.fluid] > thr).mean())
            else:  # cache-only: the volume from the previous info.json, the panel from render3d/
                k = None
                fracs[h] = float(info[src]["fluid_fraction_above"])
            r = headers.index(h)
            images[r][c] = iso_panel(
                R,
                "tke",
                f"{setup}{case.traj}_{src.replace(' ', '_')}",
                {"kind": "tke", "src": src},
                case,
                cam,
                lambda k=k: k,
                thr,
                lambda: height,
                cmap,
                norm,
            )
            rel = fracs[h] / fracs["uDALES"]
            notes[r][c] = (
                "" if h == "uDALES" else (f"{rel:.2f}" if rel < 10 else f"{rel:.0f}")
            )
            info[src] = {"fluid_fraction_above": fracs[h], "relative_to_uDALES": rel}
    grid_figure(
        pathlib.Path(sc.out_dir) / f"{PREFIX}_tke.pdf",
        images,
        headers,
        [CASE_NAMES[s] for s in cases],
        notes,
        decos,
        cbar,
        marked_last_row=True,
    )


FIGURES = {"q_main": fig_q_main, "q_evolution": fig_q_evolution, "tke": fig_tke}


def run(cfg: DictConfig) -> None:
    style.apply_style()
    sc = OmegaConf.merge(DEFAULTS, cfg.get("stepper_3d") or {})
    sc.dpi = int(cfg.vis3d.plot.dpi if sc.dpi is None else sc.dpi)
    sc.supersample = int(
        cfg.vis3d.plot.supersample if sc.supersample is None else sc.supersample
    )
    sc.out_dir = str(FIG_DIR if sc.out_dir is None else REPO / sc.out_dir)
    R = Renderer(cfg, sc)
    # Start from the previous info.json: the cache-only cases (raw data gone)
    # take H and the TKE volumes from it.
    if (R.dir / "info.json").exists():
        INFO.update(json.loads((R.dir / "info.json").read_text()))
    INFO["gl_renderer"] = check_llvmpipe()
    print(f"GL renderer: {INFO['gl_renderer']}", flush=True)
    cases = {
        "realistic": Case(
            cfg, "realistic", int(sc.realistic_traj), bool(sc.force_fields)
        ),
        "barcelona": Case(
            cfg, "barcelona", int(sc.barcelona_traj), bool(sc.force_fields)
        ),
        "paris": ParisCase(cfg, str(sc.paris_zoom), bool(sc.force_fields)),
    }
    SOURCES["paris"] = [("uDALES", TRUTH, "uDALES")] + [
        (h, f, f) for h, f in cases["paris"].paris.folders(cfg).items()
    ]
    for c in cases.values():
        INFO[c.setup] = {
            "traj": c.traj,
            "u_in_m_s": c.u_in,
            "H_m": float(c.ref["H"]),
            "geometry": c.geometry,
            "inflow_angle_deg_lead10": c.angle(10),
        }
    INFO["settings"] = OmegaConf.to_container(sc)
    for name in sc.figures:
        t0 = time.time()
        FIGURES[str(name)](sc, R, cases)
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)
    (R.dir / "info.json").write_text(json.dumps(INFO, indent=1, default=str))


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
