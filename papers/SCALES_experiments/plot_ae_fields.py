"""Panels of the main autoencoder field figure (reads only results/ae_fields/),
and the field-plotting helpers shared by plot_fm.py, plot_rollout.py and the
other plot scripts.

    pixi run -e dev python papers/SCALES_experiments/plot_ae_fields.py

Settings: configs/scales.yaml, `autoencoder_fields.plot`. Maps show fluid
cells only (buildings flat grey), in metres; error = reconstruction - uDALES
(signed, m/s), on a symmetric diverging scale. Writes
`{results_dir}/ae_fields/main_slots_cases.nc`: the panels of the main field
figure (|u| of uDALES and the reconstruction at `main_height_m` for
`main_cases`, fluid mask, coordinates, crop and zoom windows as index ranges,
colour limits, column list: crop triplet, zoom of uDALES and autoencoder,
`main_slots` empty columns), which plot_fm.py draws with `plot_main` as
ae_fm_fields_main.pdf (generator draws in the slots), and `plot_info.json`:
the colour limits and the numbers of those panels.
"""

from __future__ import annotations

import csv
import hashlib
import logging
import pathlib
from typing import Any, Callable, Sequence

import hydra
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import style
import xarray as xr
from matplotlib import colors
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from omegaconf import DictConfig

L = style.SOURCE_LABELS
COMPONENTS = ("u", "v", "w")
SPEED_LABEL = r"$|\mathbf{u}|$ (m/s)"
ERROR_LABEL = "error (m/s)"
TRUTH, RECON = L["real"], L["ae_recon"]
OUTLINE = [pe.withStroke(linewidth=1.4, foreground="white")]
DATASETS = {"realistic": "UrbanTALES test", "barcelona": "Barcelona (zero-shot)"}
# compute_ae.py's dataset folder of each setup (trajectory-mean inflow).
AE_DATASET = {"realistic": "urbantales", "barcelona": "barcelona"}


# ---------------------------------------------------------------------------
# Field helpers (pure numpy, tested)
# ---------------------------------------------------------------------------


def speed(f: np.ndarray) -> np.ndarray:
    """|u| over the component axis (-3) of (..., 3, a, b) slices."""
    return np.sqrt((np.asarray(f) ** 2).sum(axis=-3))


def nice_ceil(x: float) -> float:
    """Round up to a round number (colour-bar limits)."""
    mag = 10 ** np.floor(np.log10(x))
    steps = (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10)
    return float(next(m * mag for m in steps if m * mag >= x * (1 - 1e-9)))


def crop_window(
    fluid: np.ndarray, size: tuple[int, int], center: tuple[int, int] | None = None
) -> tuple[slice, slice]:
    """(y, x) slices of a `size` window (cells) centred on `center` or on the
    centroid of the built cells, shifted to stay inside the plane."""
    ny, nx = fluid.shape
    sy, sx = min(size[0], ny), min(size[1], nx)
    if center is None:
        ys, xs = np.nonzero(~np.asarray(fluid, dtype=bool))
        center = (int(ys.mean()), int(xs.mean())) if ys.size else (ny // 2, nx // 2)
    y0 = int(np.clip(center[0] - sy // 2, 0, ny - sy))
    x0 = int(np.clip(center[1] - sx // 2, 0, nx - sx))
    return slice(y0, y0 + sy), slice(x0, x0 + sx)


def zoom_window(
    field: np.ndarray,
    fluid: np.ndarray,
    size: int,
    within: tuple[slice, slice] | None = None,
    min_fluid: float = 0.55,
    max_fluid: float = 0.85,
) -> tuple[slice, slice]:
    """(y, x) slices of the `size` x `size` window (inside `within`) with the
    largest variance of `field` over its fluid cells (jets next to wakes),
    among windows whose fluid fraction lies in [min_fluid, max_fluid] (street
    canyons, not open margins or solid blocks; any window if none
    qualifies); windows on a size/8 lattice."""
    ny, nx = field.shape
    ys, xs = within if within is not None else (slice(0, ny), slice(0, nx))
    f = np.asarray(fluid, dtype=bool)
    step = max(size // 8, 1)
    cands = []
    for y0 in range(ys.start, max(ys.stop - size, ys.start) + 1, step):
        for x0 in range(xs.start, max(xs.stop - size, xs.start) + 1, step):
            m = f[y0 : y0 + size, x0 : x0 + size]
            vals = field[y0 : y0 + size, x0 : x0 + size][m]
            score = float(vals.var()) if vals.size > 1 else -np.inf
            frac = m.mean()
            cands.append((min_fluid <= frac <= max_fluid, score, y0, x0))
    _, _, y0, x0 = max(cands)
    return slice(y0, y0 + size), slice(x0, x0 + size)


def seen_in_training(data_dir: str | pathlib.Path) -> set[str]:
    """Test geometries whose STL file is byte-identical to a train/val one
    (empty if the dataset's geometries.csv is not available)."""
    root = pathlib.Path(data_dir)
    index = root / "geometries.csv"
    if not index.exists():
        return set()
    with open(index) as f:
        rows = list(csv.DictReader(f))

    def digest(stl: str) -> str:
        return hashlib.md5((root / "geometries" / stl).read_bytes()).hexdigest()

    other = {digest(r["stl_file"]) for r in rows if r["split"] != "test"}
    return {
        r["stl_file"].removesuffix(".stl")
        for r in rows
        if r["split"] == "test" and digest(r["stl_file"]) in other
    }


def geometry_label(name: str) -> str:
    """'KO-SE-V3_d90' -> 'KO-SE-V3' (the `_dXX` suffix names the UrbanTALES
    wind direction; the STL files of one layout are identical); 'Val-' marks
    the UrbanTALES validation subset, not our split."""
    base, _, rot = name.rpartition("_d")
    name = base if base and rot.isdigit() else name
    return name.removeprefix("Val-")


def degrees(angle: float) -> str:
    """'-6°' with a typographic minus."""
    return f"{angle:.0f}°".replace("-", "−")


def trajectory_name(
    setup: str, traj: int, geometry: str, layouts: Sequence[str], angle: float
) -> str:
    """The name of a test trajectory in every figure and table: Barcelona
    trajectories 1-based ('Barcelona 1'), UrbanTALES ones by layout, a layout
    with several trajectories (`layouts`: the layout of every trajectory of
    the split) followed by its inflow angle ('KO-SE-V3 (3°)')."""
    if setup == "barcelona":
        return f"Barcelona {traj + 1}"
    name = geometry_label(geometry)
    if list(layouts).count(name) > 1:
        # The corpus run-direction tag, as plot_ae.trajectory_labels.
        rot = geometry.rpartition("_d")[2]
        name += f" ({int(rot)}°)" if rot.isdigit() else f" ({degrees(angle)})"
    return name


def limit_ticks(lo: float, hi: float) -> np.ndarray:
    """Colour-bar ticks that include both limits: 5, 4, 6 or 3 evenly spaced
    values with a round spacing (1, 1.5, 2, 2.5, 3, 5 or 6 times a power of
    ten; none if there is no such)."""
    for n in (4, 3, 5, 2):
        step = (hi - lo) / n
        mant = step / 10 ** np.floor(np.log10(step))
        if any(abs(mant - m) < 1e-6 for m in (1, 1.5, 2, 2.5, 3, 5, 6, 10)):
            return np.round(np.linspace(lo, hi, n + 1), 6)
    return np.array([])


def edge_segments(solid: np.ndarray, extent: Sequence[float]) -> list[np.ndarray]:
    """Line segments (x, y in data units) along the cell faces between solid
    and fluid cells of a (y, x) mask drawn with `extent` (x0, x1, y0, y1),
    merged into straight runs."""
    s = np.asarray(solid, dtype=bool)
    ny, nx = s.shape
    x0, x1, y0, y1 = extent
    dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
    segs = []

    def runs(flags: np.ndarray) -> list[tuple[int, int]]:
        d = np.diff(np.concatenate([[0], flags.astype(np.int8), [0]]))
        return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))

    vert = s[:, 1:] != s[:, :-1]  # face between columns j and j + 1
    for j in range(nx - 1):
        for a, b in runs(vert[:, j]):
            x = x0 + (j + 1) * dx
            segs.append(np.array([[x, y0 + a * dy], [x, y0 + b * dy]]))
    horiz = s[1:] != s[:-1]
    for i in range(ny - 1):
        for a, b in runs(horiz[i]):
            y = y0 + (i + 1) * dy
            segs.append(np.array([[x0 + a * dx, y], [x0 + b * dx, y]]))
    return segs


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


class Case:
    """One stored snapshot (setup, trajectory) with its reconstructions."""

    def __init__(self, root: pathlib.Path, setup: str, traj: int) -> None:
        self.recon: dict[str, xr.Dataset] = {}
        for path in sorted((root / setup).glob(f"traj_{traj:02d}_*.nc")):
            with xr.open_dataset(path) as ds:
                self.recon[str(ds.attrs["model"])] = ds.load()
        if not self.recon:
            raise FileNotFoundError(f"no results for {setup} traj {traj} in {root}")
        self.ds = next(iter(self.recon.values()))
        self.setup, self.traj = setup, traj
        a = self.ds.attrs
        self.geometry = str(a["geometry"])
        self.angle = float(a["inflow_angle_deg"])
        self.dx, self.dy, self.dz = float(a["dx"]), float(a["dy"]), float(a["dz"])
        self.x, self.y, self.z = (self.ds[c].values for c in ("x", "y", "z"))
        # Display name (`trajectory_name`); run() sets it with the layouts of
        # the whole split and the trajectory-mean inflow angle.
        self.name = trajectory_name(setup, traj, self.geometry, [], self.angle)

    def label(self, seen: set[str], short: bool = False) -> str:
        """'AU-Bri-V1\\n(unseen)', 'Barcelona 1\\n(zero-shot)'; `short`: the
        name only."""
        if short:
            return self.name
        if self.setup == "barcelona":
            return f"{self.name}\n(zero-shot)"
        mark = "seen" if self.geometry in seen else "unseen"
        return f"{self.name}\n({mark})"

    def dataset_label(self, seen: set[str], sep: str = ", ") -> str:
        """'UrbanTALES test, AU-Bri-V1 (unseen)', 'Barcelona (zero-shot),
        Barcelona 1'."""
        if self.setup == "barcelona":
            return f"{DATASETS['barcelona']}{sep}{self.name}"
        return f"{DATASETS['realistic']}{sep}{self.label(seen).replace(chr(10), ' ')}"

    def level(self, height: float) -> int:
        h = self.ds["height"].values
        i = int(np.argmin(np.abs(h - height)))
        if abs(h[i] - height) > 1e-3:
            raise KeyError(f"height {height} not stored (have {list(h)})")
        return i

    def horizontal(self, height: float, model: str = "B") -> dict[str, np.ndarray]:
        """(3, y, x) truth and recon components and the (y, x) fluid mask."""
        k = self.level(height)
        return {
            "truth": self.ds["truth_h"].values[k],
            "recon": self.recon[model]["recon_h"].values[k],
            "fluid": self.ds["fluid_h"].values[k].astype(bool),
        }

    def extent(self) -> tuple[float, float, float, float]:
        return (
            self.x[0] - self.dx / 2,
            self.x[-1] + self.dx / 2,
            self.y[0] - self.dy / 2,
            self.y[-1] + self.dy / 2,
        )

    def limits(self, win: tuple[slice, slice]) -> tuple[float, ...]:
        ys, xs = win
        return (
            self.x[xs.start] - self.dx / 2,
            self.x[xs.stop - 1] + self.dx / 2,
            self.y[ys.start] - self.dy / 2,
            self.y[ys.stop - 1] + self.dy / 2,
        )


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------


def cmap_with_buildings(name: str) -> colors.Colormap:
    return plt.get_cmap(name).with_extremes(bad=style.BUILDING_COLOR)


def show(
    ax: plt.Axes,
    field: np.ndarray,
    fluid: np.ndarray,
    cmap: str,
    vmin: float,
    vmax: float,
    extent: Sequence[float] | None = None,
    window: Sequence[float] | None = None,
    solid: np.ndarray | None = None,
) -> Any:
    """A masked field (buildings grey with a dark outline) in metres, cropped
    to `window` (x0, x1, y0, y1) if given; `solid`: the cells outlined as
    buildings (default: the non-fluid cells)."""
    solid = ~np.asarray(fluid, dtype=bool) if solid is None else solid
    if extent is not None and np.any(solid):
        ax.add_collection(
            LineCollection(
                edge_segments(solid, extent),
                colors=style.BUILDING_EDGE_COLOR,
                linewidths=style.BUILDING_EDGE_WIDTH,
                capstyle="projecting",
                zorder=3,
                rasterized=True,
            )
        )
    im = ax.imshow(
        np.where(fluid, field, np.nan),
        origin="lower",
        cmap=cmap_with_buildings(cmap),
        vmin=vmin,
        vmax=vmax,
        extent=extent,
        interpolation="nearest",
        rasterized=True,
    )
    style.field_axes(ax)
    if window is not None:
        ax.set_xlim(window[0], window[1])
        ax.set_ylim(window[2], window[3])
    return im


def colorbar(fig: plt.Figure, im: Any, cax: plt.Axes, label: str, **kw: Any) -> Any:
    """A thin colour bar whose ticks include both limits (`limit_ticks`).
    Arrows mark the saturated ends (both for symmetric scales, the top
    for scales from 0)."""
    lo, hi = im.get_clim()
    if "extend" not in kw:
        kw["extend"] = "both" if lo == -hi else "max"
    if kw.get("extend"):
        kw.setdefault("extendfrac", 0.04)
    cb = fig.colorbar(im, cax=cax, **kw)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(width=0.4, length=2, labelsize=6, pad=1)
    cb.set_label(label, fontsize=6.5, labelpad=1.5)
    ticks = limit_ticks(lo, hi)
    if kw.get("orientation") == "horizontal" and len(ticks) > 4:
        ticks = ticks[::2] if len(ticks) % 2 else ticks
    if len(ticks):
        cb.set_ticks(ticks)
        cb.set_ticklabels([f"{t:g}".replace("-", "−") for t in ticks])
    else:
        cb.locator = plt.MaxNLocator(3 if kw.get("orientation") == "horizontal" else 4)
        cb.update_ticks()
    return cb


def scale_bar(
    ax: plt.Axes, length_m: float, color: str = "#111111", top: bool = False
) -> None:
    """A `length_m` bar in the lower right corner (data units are metres)."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    pad_x, pad_y = 0.05 * (x1 - x0), 0.07 * (y1 - y0)
    if top:  # bar near the top, label below it
        y0, pad_y = y1, -0.25 * (y1 - y0)
    xe = x1 - pad_x
    ax.plot(
        [xe - length_m, xe],
        [y0 + pad_y] * 2,
        color=color,
        lw=1.3,
        solid_capstyle="butt",
        path_effects=[pe.withStroke(linewidth=2.6, foreground="white")],
        zorder=6,
    )
    ax.text(
        xe - length_m / 2,
        y0 + pad_y + 0.025 * (y1 - y0),
        f"{length_m:g} m",
        ha="center",
        va="bottom",
        fontsize=5.5,
        color=color,
        path_effects=OUTLINE,
        zorder=6,
    )


def inflow_arrow(ax: plt.Axes, angle_deg: float, length_in: float = 0.17) -> None:
    """The inflow direction (deg from +x), centred near the upper left corner."""
    fig = ax.figure
    pos = ax.get_position()
    w_in = pos.width * fig.get_figwidth()
    h_in = pos.height * fig.get_figheight()
    a = np.deg2rad(angle_deg)
    dx = 0.5 * length_in * np.cos(a) / w_in
    dy = 0.5 * length_in * np.sin(a) / h_in
    cx, cy = 0.04 + 0.6 * length_in / w_in, 1 - 0.04 - 0.6 * length_in / h_in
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


ZOOM_COLOR = "#D81B60"


def box(ax: plt.Axes, lim: Sequence[float], color: str = ZOOM_COLOR) -> None:
    ax.add_patch(
        Rectangle(
            (lim[0], lim[2]),
            lim[1] - lim[0],
            lim[3] - lim[2],
            fill=False,
            ec=color,
            lw=0.8,
            zorder=5,
        )
    )


def axes_grid(
    fig: plt.Figure,
    left: float,
    top: float,
    widths: Sequence[float],
    heights: Sequence[float],
    wgap: Sequence[float],
    hgap: Sequence[float],
) -> list[list[plt.Axes]]:
    """Axes at absolute positions (inches from the top left): `widths[j]`,
    `heights[i]`, the gap before column j / row i in `wgap` / `hgap`."""
    W, H = fig.get_figwidth(), fig.get_figheight()
    rows = []
    y = top
    for i, h in enumerate(heights):
        y += hgap[i]
        x = left
        row = []
        for j, w in enumerate(widths):
            x += wgap[j]
            row.append(fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H]))
            x += w
        y += h
        rows.append(row)
    return rows


def cax_at(fig: plt.Figure, x: float, y: float, w: float, h: float) -> plt.Axes:
    """A colour-bar axes at (x, y) inches from the top left, size w x h."""
    W, H = fig.get_figwidth(), fig.get_figheight()
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


# ---------------------------------------------------------------------------
# Main-text figure
# ---------------------------------------------------------------------------


def main_case_fields(
    case: Case,
    height: float,
    crop_aspect: float,
    zoom_m: float,
    zoom: Any,
) -> dict[str, Any]:
    """The panels of one main-figure row: |u| of truth and reconstruction on
    a crop of aspect (width / height) `crop_aspect` spanning the domain height
    (or width), and a zoom window of `zoom_m` metres (`zoom`: (y0, x0) m or
    None for the most variable street-canyon window). `recon` is model B."""
    hz = case.horizontal(height)
    t, r, fluid = speed(hz["truth"]), speed(hz["recon"]), hz["fluid"]
    ny, nx = fluid.shape
    sy = min(ny, int(round(nx / crop_aspect)))
    sx = min(nx, int(round(sy * crop_aspect)))
    sy = min(ny, int(round(sx / crop_aspect)))
    crop = crop_window(fluid, (sy, sx))
    n = int(round(zoom_m / case.dx))
    if zoom is None:
        zwin = zoom_window(t, fluid, n, within=crop)
    else:
        y0 = int(np.argmin(np.abs(case.y - zoom[0])))
        x0 = int(np.argmin(np.abs(case.x - zoom[1])))
        zwin = (slice(y0, y0 + n), slice(x0, x0 + n))
    return {
        "truth": t,
        "recon": r,
        "fluid": fluid,
        "crop": crop,
        "zoom": zwin,
    }


def save_main_cases(
    path: pathlib.Path, cases: Sequence[Case], rows: Sequence[dict], attrs: dict
) -> None:
    """The main-figure panels, one NetCDF group-free file: variables per row
    index r (`truth_r`, `recon_r`, `fluid_r`, coordinates `x_r`, `y_r`) and
    the windows / colour limits in attrs."""
    data: dict[str, Any] = {}
    a = dict(attrs)
    for i, (case, row) in enumerate(zip(cases, rows)):
        dims = (f"y_{i}", f"x_{i}")
        data[f"truth_{i}"] = (dims, row["truth"].astype(np.float32))
        data[f"recon_{i}"] = (dims, row["recon"].astype(np.float32))
        data[f"fluid_{i}"] = (dims, row["fluid"].astype(np.int8))
        data[f"x_{i}"] = (f"x_{i}", case.x)
        data[f"y_{i}"] = (f"y_{i}", case.y)
        for key in ("crop", "zoom"):
            ys, xs = row[key]
            a[f"{key}_{i}"] = [ys.start, ys.stop, xs.start, xs.stop]
        a[f"setup_{i}"], a[f"traj_{i}"] = case.setup, case.traj
        a[f"geometry_{i}"] = case.geometry
        a[f"name_{i}"] = case.name
        a[f"label_{i}"] = row["label"]
        a[f"inflow_angle_deg_{i}"] = case.angle
        a[f"time_s_{i}"] = float(case.ds.attrs["time_s"])
        a[f"vmax_{i}"] = row["vmax"]
    path.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset(data, attrs=a).to_netcdf(path)


MAIN_LAYOUT = dict(label_w=0.30, top=0.27, gap=0.03, group_gap=0.09, cb_w=0.80)


def main_crop_aspect(columns: Sequence[str], panel_h: float, width: float) -> float:
    """Crop aspect (width / height) at which the main grid fills `width`:
    zoom columns are square, every other column (crops, slots) has the crop
    aspect."""
    lay = MAIN_LAYOUT
    gaps = _main_gaps(columns, set())
    avail = width - lay["cb_w"] - sum(gaps)
    n_zoom = sum(c.startswith("zoom") for c in columns)
    return (avail / panel_h - n_zoom) / (len(columns) - n_zoom)


def _main_gaps(columns: Sequence[str], extra: Any) -> list[float]:
    lay = MAIN_LAYOUT
    out = []
    for j, col in enumerate(columns):
        if j == 0:
            out.append(lay["label_w"])
            continue
        out.append(
            lay["group_gap"] if _group(col) != _group(columns[j - 1]) else lay["gap"]
        )
    return out


def _group(col: str) -> str:
    key = col.removeprefix("zoom_")
    if col.startswith("zoom"):
        return "zoom"
    if key in ("truth", "recon", "error") or key.startswith(("recon_", "error_")):
        return "crop"
    return "extra"


def _main_field(row: dict, key: str) -> np.ndarray:
    """'truth', 'recon[_M]' or 'error[_M]' (= recon[_M] - truth) of a row."""
    if key.startswith("error"):
        return row["recon" + key.removeprefix("error")] - row["truth"]
    return row[key]


def plot_main(
    cases: Sequence[Case],
    rows: Sequence[dict],
    labels: Sequence[str],
    emax: float,
    path: pathlib.Path,
    columns: Sequence[str] = ("truth", "recon", "error", "zoom_truth", "zoom_recon"),
    panel_h: float = 0.62,
    crop_aspect: float = 1.0,
    zoom_m: float = 160.0,
    extra: dict[str, Callable[[plt.Axes, int], None] | None] | None = None,
    group_titles: dict[str, str] | None = None,
    titles: dict[str, str] | None = None,
    notes: dict[tuple[int, str], str] | None = None,
) -> None:
    """Rows = cases, columns from `columns`: 'truth', 'recon', 'error' (crop),
    'zoom_truth', 'zoom_recon', 'zoom_error' (zoom window), 'recon_M' /
    'error_M' (and their zoom_) for a row with a `recon_M` map, or any key
    of `extra` (drawn by that callback with (axes, row); a `None` callback
    leaves the column empty, reserving its space). `titles` overrides the
    column titles (keys without 'zoom_'); `notes[(row, column)]` is written
    in the lower left corner of that panel. Groups (crop, zoom, extra) are
    separated by a gap and headed by `group_titles`. One speed bar over all
    rows when every row has the same `vmax` (else one per row) and one error
    bar on the right. Width `style.TEXT_WIDTH`."""
    extra = extra or {}
    lay = MAIN_LAYOUT
    titles = {"truth": TRUTH, "recon": RECON, "error": "error"} | (titles or {})
    group_titles = group_titles or {
        "crop": "",
        "zoom": f"zoom ({zoom_m:g} m $\\times$ {zoom_m:g} m)",
        "extra": "",
    }
    widths = [
        panel_h if c.startswith("zoom") else panel_h * crop_aspect for c in columns
    ]
    wgap = _main_gaps(columns, extra)
    top, hg = lay["top"], 0.04
    hgap = [top] + [hg] * (len(rows) - 1)
    width = style.TEXT_WIDTH
    height = top + len(rows) * panel_h + hg * (len(rows) - 1) + 0.02
    fig = plt.figure(figsize=(width, height))
    grid = axes_grid(fig, 0.0, 0.0, widths, [panel_h] * len(rows), wgap, hgap)
    cb_x = sum(widths) + sum(wgap) + 0.07
    shared = len({float(r["vmax"]) for r in rows}) == 1
    im_e = im = None
    for i, (case, row, axes) in enumerate(zip(cases, rows, grid)):
        fl = row["fluid"]
        ext = case.extent()
        crop, zoom = case.limits(row["crop"]), case.limits(row["zoom"])
        for j, (col, ax) in enumerate(zip(columns, axes)):
            key = col.removeprefix("zoom_")
            if col in extra:
                cb = extra[col]
                if cb is None:
                    ax.set_axis_off()
                else:
                    cb(ax, i)
            else:
                win = zoom if col.startswith("zoom") else crop
                f = _main_field(row, key)
                if key.startswith("error"):
                    im_e = show(ax, f, fl, style.CMAP_SIGNED, -emax, emax, ext, win)
                else:
                    im = show(ax, f, fl, style.CMAP_SPEED, 0.0, row["vmax"], ext, win)
                if col == "truth":
                    box(ax, zoom)
                    inflow_arrow(ax, case.angle, 0.16)
                    scale_bar(ax, 100.0)
                if col == "zoom_truth":
                    scale_bar(ax, 40.0)
                if col.startswith("zoom"):
                    for s in ax.spines.values():
                        s.set_visible(True)
                        s.set_edgecolor(ZOOM_COLOR)
                        s.set_linewidth(0.7)
            if i == 0 and col not in extra:
                ax.set_title(titles.get(key, key), pad=2, fontsize=7)
            if (notes or {}).get((i, col)):
                ax.text(
                    0.03,
                    0.03,
                    notes[(i, col)],
                    transform=ax.transAxes,
                    ha="left",
                    va="bottom",
                    fontsize=5.5,
                    path_effects=OUTLINE,
                    zorder=8,
                )
            if j == 0:
                ax.text(
                    -0.04,
                    0.5,
                    labels[i],
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    rotation=90,
                    fontsize=6.5,
                    linespacing=1.0,
                )
        if not shared and im is not None:
            y_row = top + i * (panel_h + hg)
            colorbar(
                fig,
                im,
                cax_at(fig, cb_x, y_row + 0.05, 0.055, panel_h - 0.10),
                SPEED_LABEL if i == len(rows) // 2 else "",
            )
    if shared and im is not None:
        colorbar(
            fig,
            im,
            cax_at(fig, cb_x, top + 0.05, 0.055, height - top - 0.12),
            SPEED_LABEL,
        )
    # Group headers with a rule.
    for g in ("crop", "zoom", "extra"):
        idx = [j for j, c in enumerate(columns) if _group(c) == g]
        title = group_titles.get(g, "")
        if not idx or not title:
            continue
        x0 = grid[0][idx[0]].get_position().x0
        x1 = grid[0][idx[-1]].get_position().x1
        yy = 1 - 0.135 / height
        fig.add_artist(
            plt.Line2D(
                [x0, x1], [yy, yy], transform=fig.transFigure, color="#555555", lw=0.5
            )
        )
        fig.text(
            (x0 + x1) / 2,
            yy + 0.015 / height,
            title,
            ha="center",
            va="bottom",
            fontsize=7,
        )
    if im_e is not None:
        colorbar(
            fig,
            im_e,
            cax_at(fig, cb_x + 0.40, top + 0.05, 0.055, height - top - 0.12),
            ERROR_LABEL,
        )
    style.save(fig, path)


ZOOM_ERROR_COLUMNS = (
    "truth",
    "recon",
    "error",
    "zoom_truth",
    "zoom_recon",
    "zoom_error",
)


def square_crop_around(
    fluid: np.ndarray, zoom: tuple[slice, slice], margin: int = 4
) -> tuple[slice, slice]:
    """The largest square `crop_window` of the plane, shifted (where the plane
    allows) so that it holds the `zoom` window with `margin` cells to spare."""
    n = min(fluid.shape)
    crop = list(crop_window(fluid, (n, n)))
    for k, (c, z) in enumerate(zip(crop, zoom)):
        hi = fluid.shape[k] - n
        lo = int(np.clip(c.start, z.stop + margin - n, z.start - margin))
        lo = int(np.clip(lo, 0, hi))
        crop[k] = slice(lo, lo + n)
    return crop[0], crop[1]


def plot_main_zoom_errors(root: pathlib.Path, path: pathlib.Path) -> dict:
    """The main field figure of `root/main_slots_cases.nc` without generator
    draws: crop triplet and zoom triplet (uDALES, reconstruction, error), all
    panels square and of one size (the crops become the largest square
    holding the zoom window) filling `style.TEXT_WIDTH`. RMSE of |u| over the
    fluid cells of each error panel in its corner."""
    nc = xr.load_dataset(root / "main_slots_cases.nc")
    a = nc.attrs
    n_rows = sum(1 for k in a if k.startswith("setup_"))
    cases, rows = [], []
    for i in range(n_rows):
        cases.append(Case(root, str(a[f"setup_{i}"]), int(a[f"traj_{i}"])))
        zm = a[f"zoom_{i}"]
        fluid = nc[f"fluid_{i}"].values.astype(bool)
        zoom = (slice(int(zm[0]), int(zm[1])), slice(int(zm[2]), int(zm[3])))
        rows.append(
            {
                "truth": nc[f"truth_{i}"].values,
                "recon": nc[f"recon_{i}"].values,
                "fluid": fluid,
                "crop": square_crop_around(fluid, zoom),
                "zoom": zoom,
                "vmax": float(a[f"vmax_{i}"]),
                "label": str(a[f"label_{i}"]),
            }
        )
    columns = list(ZOOM_ERROR_COLUMNS)
    lay = MAIN_LAYOUT
    panel_h = (style.TEXT_WIDTH - lay["cb_w"] - sum(_main_gaps(columns, set()))) / len(
        columns
    )
    notes, info = {}, []
    for i, r in enumerate(rows):
        err = r["recon"] - r["truth"]
        rmse = {}
        for col, win in (("error", r["crop"]), ("zoom_error", r["zoom"])):
            e = err[win][r["fluid"][win]]
            rmse[col] = float(np.sqrt(np.mean(e**2)))
            notes[(i, col)] = f"RMSE {rmse[col]:.2f} m/s"
        info.append(
            {
                "case": f"{cases[i].setup} traj {cases[i].traj}",
                "crop_cells_yx": [[s.start, s.stop] for s in r["crop"]],
                "zoom_cells_yx": [[s.start, s.stop] for s in r["zoom"]],
                "rmse_speed_crop": rmse["error"],
                "rmse_speed_zoom": rmse["zoom_error"],
            }
        )
    plot_main(
        cases,
        rows,
        [r["label"] for r in rows],
        float(a["emax"]),
        path,
        columns=columns,
        panel_h=panel_h,
        crop_aspect=1.0,
        zoom_m=float(a["zoom_size_m"]),
        notes=notes,
    )
    return {"panel_in": panel_h, "rows": info}


def component_limits(values: np.ndarray, q: float = 0.2) -> tuple[float, float]:
    """Colour limits of a velocity component: its `q` and 100 - `q`
    percentiles rounded outward (`nice_ceil`), symmetric if the values
    change sign on both sides of the range by a similar amount."""
    lo, hi = np.percentile(values, [q, 100 - q])
    up = nice_ceil(abs(hi)) if hi > 0 else 0.0
    down = -nice_ceil(abs(lo)) if lo < 0 else 0.0
    if down < 0 < up and max(up, -down) <= 2 * min(up, -down):
        up = max(up, -down)
        down = -up
    return float(down), float(up)


def plot_components(
    cases: Sequence[Case],
    labels: Sequence[str],
    height: float,
    emax: float,
    path: pathlib.Path,
) -> dict:
    """u, v, w (rows) at `height` of every case (column group: uDALES,
    reconstruction, error) on the whole plane. The components in the field
    map (style.CMAP_SPEED) with one scale per component over all cases; the
    errors (reconstruction - uDALES) on the signed error scale of the main
    figure (style.CMAP_SIGNED, +-`emax`), one bar for all rows. Returns the
    colour limits and the RMSE per component and case."""
    n_groups = len(cases)
    label_w, cb_w = 0.25, 1.0
    gap, group_gap = 0.03, 0.1
    width = style.TEXT_WIDTH
    panel_w = (
        width - label_w - cb_w - group_gap * (n_groups - 1) - gap * 2 * n_groups
    ) / (3 * n_groups)
    hz = [c.horizontal(height) for c in cases]
    aspect = max(h["fluid"].shape[0] / h["fluid"].shape[1] for h in hz)
    panel_h = aspect * panel_w
    top = 0.32
    hgap = [top, 0.05, 0.05]
    widths, wgap = [], []
    for g in range(n_groups):
        for i in range(3):
            widths.append(panel_w)
            wgap.append(label_w if g == 0 and i == 0 else group_gap if i == 0 else gap)
    height_in = top + 3 * panel_h + 0.1 + 0.03
    fig = plt.figure(figsize=(width, height_in))
    grid = axes_grid(fig, 0, 0, widths, [panel_h] * 3, wgap, hgap)
    titles = [TRUTH, RECON, "error"]
    info: dict[str, Any] = {"error_m_s": emax}
    im_e = None
    for r, comp in enumerate(COMPONENTS):
        lo, hi = component_limits(
            np.concatenate([h["truth"][r][h["fluid"]] for h in hz])
        )
        info[comp] = {"limits": [lo, hi], "rmse": []}
        for g, (c, h) in enumerate(zip(cases, hz)):
            fl = h["fluid"]
            t, rc = h["truth"][r], h["recon"][r]
            info[comp]["rmse"].append(float(np.sqrt(np.mean((rc - t)[fl] ** 2))))
            for i, f in enumerate((t, rc, rc - t)):
                ax = grid[r][3 * g + i]
                if i < 2:
                    im = show(ax, f, fl, style.CMAP_SPEED, lo, hi, c.extent())
                else:
                    im_e = show(ax, f, fl, style.CMAP_SIGNED, -emax, emax, c.extent())
                ax.set_anchor("N")
                if r == 0:
                    ax.set_title(titles[i], pad=2, fontsize=7)
                    if i == 0:
                        inflow_arrow(ax, c.angle, 0.15)
                        if g == 0:
                            scale_bar(ax, 200.0)
            if g == 0:
                grid[r][0].text(
                    -0.08,
                    0.5,
                    style.VARIABLE_LABELS[comp],
                    transform=grid[r][0].transAxes,
                    ha="right",
                    va="center",
                    fontsize=8,
                )
        y = top + r * (panel_h + 0.05)
        colorbar(
            fig,
            im,
            cax_at(fig, width - cb_w + 0.08, y + 0.05, 0.06, panel_h - 0.1),
            f"{style.VARIABLE_LABELS[comp]} (m/s)",
            extend="both",
        )
    if im_e is not None:
        colorbar(
            fig,
            im_e,
            cax_at(fig, width - cb_w + 0.58, top + 0.05, 0.06, 3 * panel_h + 0.1 - 0.1),
            ERROR_LABEL,
        )
    for g in range(n_groups):
        a0, a1 = grid[0][3 * g], grid[0][3 * g + 2]
        x0, x1 = a0.get_position().x0, a1.get_position().x1
        yy = 1 - 0.17 / height_in
        fig.add_artist(
            plt.Line2D(
                [x0, x1], [yy, yy], transform=fig.transFigure, color="#555555", lw=0.5
            )
        )
        fig.text(
            (x0 + x1) / 2,
            yy + 0.02 / height_in,
            labels[g],
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    style.save(fig, path)
    return info


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def mean_inflow_angles(ae_dir: pathlib.Path, setup: str) -> dict[int, float]:
    """Trajectory-mean inflow angle (deg) per trajectory from compute_ae.py's
    summary (the values of tables/ae_per_trajectory.tex); empty if absent."""
    path = ae_dir / AE_DATASET[setup] / "summary.json"
    if not path.exists():
        return {}
    import json

    rows = json.loads(path.read_text())["trajectories"]
    return {int(t["traj"]): float(t["inflow_angle_mean"]) for t in rows}


def run(cfg: DictConfig) -> dict:
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    style.apply_style()
    ev = cfg.autoencoder_fields
    pc = ev.plot
    root = pathlib.Path(cfg.results_dir) / "ae_fields"
    seen = seen_in_training(ev.setups.realistic.data_dir)
    emax = float(pc.error_m_s)
    # Layouts of every UrbanTALES test trajectory (names with an inflow angle
    # where a layout has several) and the trajectory-mean inflow angles.
    layouts = [
        geometry_label(str(xr.open_dataset(p).attrs["geometry"]))
        for p in sorted((root / "realistic").glob("traj_*_B.nc"))
    ]
    main_dir = ev.get("models", {}).get(ev.get("main_model", "B"))
    ae_dir = pathlib.Path(cfg.results_dir) / "ae" / pathlib.Path(str(main_dir)).name
    angles = {s: mean_inflow_angles(ae_dir, s) if main_dir else {} for s in AE_DATASET}
    cache: dict[tuple[str, int], Case] = {}

    def case(setup: str, traj: int) -> Case:
        key = (str(setup), int(traj))
        if key not in cache:
            c = Case(root, *key)
            angle = angles[c.setup].get(c.traj, c.angle)
            c.name = trajectory_name(c.setup, c.traj, c.geometry, layouts, angle)
            cache[key] = c
        return cache[key]

    info: dict[str, Any] = {
        "error_m_s": emax,
        "angle_source": {
            s: "trajectory mean (results/ae)" if angles[s] else "snapshot"
            for s in angles
        },
    }

    # Panels of the main-text figure (drawn by plot_fm.py): one speed scale.
    mcases = [case(s, t) for s, t in pc.main_cases]
    mlabels = [c.dataset_label(seen, "\n") for c in mcases]
    height = float(pc.main_height_m)
    zooms = list(pc.main_zoom_m) if pc.main_zoom_m is not None else [None] * len(mcases)
    panel_h = float(pc.main_panel_h_in)
    slots = {f"slot_{k + 1}": None for k in range(int(pc.main_slots))}
    columns = ["truth", "recon", "error", "zoom_truth", "zoom_recon"] + list(slots)
    aspect = main_crop_aspect(columns, panel_h, style.TEXT_WIDTH)
    rows = [
        main_case_fields(c, height, aspect, float(pc.zoom_size_m), z)
        for c, z in zip(mcases, zooms)
    ]
    vmax = nice_ceil(
        np.percentile(np.concatenate([r["truth"][r["fluid"]] for r in rows]), 99.8)
    )
    for row, lab in zip(rows, mlabels):
        row["vmax"] = vmax
        row["label"] = lab
    crop_err = [
        ((r["recon"] - r["truth"])[r["crop"]])[r["fluid"][r["crop"]]] for r in rows
    ]
    rmse = [float(np.sqrt(np.mean(e**2))) for e in crop_err]
    save_main_cases(
        root / "main_slots_cases.nc",
        mcases,
        rows,
        {
            "height_m": height,
            "emax": emax,
            "zoom_size_m": float(pc.zoom_size_m),
            "crop_aspect": aspect,
            "panel_h_in": panel_h,
            "columns": list(columns),
        },
    )
    info["main_slots"] = {
        "cases": [f"{c.setup} traj {c.traj} ({c.name})" for c in mcases],
        "time_index": [int(c.ds.attrs["time_index"]) for c in mcases],
        "time_s": [float(c.ds.attrs["time_s"]) for c in mcases],
        "inflow_snapshot": [
            [round(c.angle, 1), round(float(c.ds.attrs["inflow_speed_ms"]), 2)]
            for c in mcases
        ],
        "vmax": vmax,
        "emax": emax,
        "crop_aspect": aspect,
        "crop_cells_yx": [[[s.start, s.stop] for s in r["crop"]] for r in rows],
        "zoom_cells_yx": [[[s.start, s.stop] for s in r["zoom"]] for r in rows],
        "grid_yx": [list(r["fluid"].shape) for r in rows],
        "fluid_fraction_zoom": [float(r["fluid"][r["zoom"]].mean()) for r in rows],
        "rmse_speed_crop": rmse,
        "p99_abs_err_crop": [float(np.percentile(np.abs(e), 99)) for e in crop_err],
        "fraction_beyond_emax_crop": [
            float(np.mean(np.abs(e) > emax)) for e in crop_err
        ],
    }

    import json

    (root / "plot_info.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps(info, indent=1, default=str))
    print(f"Saved the main field figure's panels in {root}")
    return info


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
