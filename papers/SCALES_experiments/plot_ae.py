"""Figures and tables of the autoencoder accuracy (reads only results/ae/).

    pixi run -e dev python papers/SCALES_experiments/plot_ae.py

Reads `{results_dir}/ae/<model>/<dataset>/{summary.json,pooled.nc}` of every
model and dataset of the `autoencoder` config block (written by compute_ae.py)
and, if present, the equal-compression baseline of the ablation agent
(`{results_dir}/ae_ablation/main_baseline.json`). Writes into `figures_dir`
(PDF + PNG preview):

  ae_main.pdf          appendix (column): spanwise spectrum ratio above the
                       buildings; error vs wall distance on the building levels

The appendix figures ae_error_height.pdf, ae_error_wall.pdf and
ae_spectra.pdf (`plot_error_height`, `plot_error_wall`, `plot_spectra`) are
written by plot_ae_appendix.py.

and into `tables_dir` the tabular bodies ae_accuracy.tex (main: the
equal-compression baseline and B) and ae_accuracy_full.tex (appendix). Prints
the nRMSE on the seen and unseen UrbanTALES layouts (appendix text). All
"a ± b" values are the mean ± population std across the test trajectories of
the per-trajectory values.

Conventions: datasets are named by `autoencoder.datasets.<d>.title`, models
by `autoencoder.labels`; "building levels" are the levels holding a solid
cell (up to the trajectory's tallest building), "above" the levels above.
"""

from __future__ import annotations

import json
import logging
import pathlib
import warnings
from typing import Any

import hydra
import matplotlib.pyplot as plt
import numpy as np
import style
import xarray as xr
from compute_ae import seen_in_training  # noqa: F401  (re-exported for tests)
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from omegaconf import DictConfig

C = style.SOURCE_COLORS
L = style.SOURCE_LABELS
VARIABLES = ("u", "v", "w", "speed")
COMPONENTS = ("u", "v", "w")
SPEED_LABEL = r"$|\mathbf{u}|$ (m/s)"
ERROR_LABEL = "error (m/s)"
DATASET_LS = {"urbantales": "-", "barcelona": (0, (3, 1.5))}
MS = r"m\,s$^{-1}$"  # units in tables
TRUTH_LINE = dict(color=C["real"], lw=0.9, zorder=5)
BAND_NAMES = {"canopy": "building levels", "above": "above buildings"}
BAND_LS = {"canopy": "-", "above": (0, (1.2, 1.2))}
# Above the buildings the nearest wall-distance bins hold only the cells right
# above the tallest roofs: bins with an upper edge <= this (m) are left out.
ABOVE_MIN_DISTANCE = 8.0
# Spectra panels: (direction, band, component or None for u + v + w).
SPECTRA_PANELS = [
    ("x", "canopy", None),
    ("x", "above", None),
    ("y", "canopy", None),
    ("y", "above", None),
    ("y", "above", "v"),
]


# ---------------------------------------------------------------------------
# Helpers (also used by plot_rollout.py and plot_ae_fields.py)
# ---------------------------------------------------------------------------


def geometry_label(name: str) -> str:
    """'KO-SE-V3_d90' -> 'KO-SE-V3'. The UrbanTALES `_dXX` suffix names the
    wind direction of the original UrbanTALES run; the STL files of one layout
    are identical, so the suffix is not a rotation of the geometry."""
    base, _, rot = name.rpartition("_d")
    name = base if base and rot.isdigit() else name
    # 'Val-' marks the UrbanTALES validation subset, not our split.
    return name.removeprefix("Val-")


def trajectory_labels(geometries: list[str], dataset: str) -> list[str]:
    """Display names of a dataset's test trajectories, in split order:
    'Barcelona 1..n' for the single Barcelona layout, else the layout name,
    with the UrbanTALES run direction ('KO-SE-V3 (0°)', '(90°)') when a
    layout occurs more than once."""
    if dataset == "barcelona":
        return [f"Barcelona {i + 1}" for i in range(len(geometries))]
    base = [geometry_label(g) for g in geometries]
    out = []
    for g, b in zip(geometries, base):
        if base.count(b) > 1:
            rot = g.rpartition("_d")[2]
            b += f" ({int(rot)}°)" if rot.isdigit() else ""
        out.append(b)
    return out


def short_baseline_label(label: str) -> str:
    """The method name of a baseline label for the main table: 'POD per
    tile, 8x' -> 'POD', 'DCT low-pass per domain, 8x (...)' -> 'DCT'."""
    return label.split()[0].rstrip(",")


def fmt(x: Any, digits: int = 3) -> str:
    """A table number with `digits` significant digits; '--' when missing."""
    if x is None or not np.isfinite(x):
        return "--"
    if x == 0:
        return "0"
    mag = int(np.floor(np.log10(abs(x))))
    return f"{x:.{max(digits - 1 - mag, 0)}f}"


def cmap_with_buildings(name: str) -> colors.Colormap:
    return plt.get_cmap(name).with_extremes(bad=style.BUILDING_COLOR)


def show(
    ax: plt.Axes,
    field: np.ndarray,
    fluid: np.ndarray,
    cmap: str,
    vmin: float,
    vmax: float,
) -> Any:
    im = ax.imshow(
        np.where(fluid, field, np.nan),
        origin="lower",
        cmap=cmap_with_buildings(cmap),
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    style.field_axes(ax)
    return im


def colorbar(fig: plt.Figure, im: Any, cax: plt.Axes, label: str, **kw: Any) -> Any:
    cb = fig.colorbar(im, cax=cax, **kw)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(width=0.4, length=2, labelsize=6.5)
    cb.set_label(label, fontsize=7, labelpad=2)
    if not isinstance(im.norm, colors.LogNorm):
        cb.locator = plt.MaxNLocator(4)
        cb.update_ticks()
    return cb


def nice_ceil(x: float) -> float:
    """Round up to a round number (colour-bar limits)."""
    mag = 10 ** np.floor(np.log10(x))
    steps = (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10)
    return float(next(m * mag for m in steps if m * mag >= x * (1 - 1e-9)))


def tag(ax: plt.Axes, letter: str) -> None:
    """Bold (a), (b), ... above the top-left corner, clear of tick labels."""
    ax.annotate(
        f"({letter})",
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(-3, 5),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontweight="bold",
    )


# ---------------------------------------------------------------------------
# Reading results
# ---------------------------------------------------------------------------


def read_results(ae_dir: pathlib.Path, models: list[str], datasets: list[str]) -> dict:
    """{(model, dataset): {"summary": dict, "pooled": Dataset}} of every pair
    that compute_ae.py has aggregated."""
    out = {}
    for m in models:
        for d in datasets:
            folder = ae_dir / m / d
            if not (folder / "summary.json").exists():
                continue
            with xr.open_dataset(folder / "pooled.nc") as ds:
                pooled = ds.load()
            out[(m, d)] = {
                "summary": json.loads((folder / "summary.json").read_text()),
                "pooled": pooled,
            }
    return out


def model_line(model: str, labels: dict[str, str], dataset: str | None = None) -> dict:
    """Colour per model (style.AE_MODEL_LINES by display name), line style per
    dataset when `dataset` is given, else solid (dashed marks zero-shot in the
    time-stepper figures, so the sizes differ by colour only; B on top)."""
    spec = dict(style.AE_MODEL_LINES[labels[model]])
    spec["ls"] = "-" if dataset is None else DATASET_LS[dataset]
    return spec


def stat(summary: dict, key: str, group: str = "all") -> dict[str, float]:
    return summary["across"][group][key]


def names(cfg: Any) -> tuple[dict[str, str], dict[str, str]]:
    """(model labels by folder name, dataset titles by key)."""
    titles = {k: str(v.title) for k, v in cfg.autoencoder.datasets.items()}
    return dict(cfg.autoencoder.labels), titles


def row_label(ax: plt.Axes, text: str) -> None:
    """A dataset name rotated left of a row of panels."""
    ax.annotate(
        text,
        xy=(0, 0.5),
        xycoords="axes fraction",
        xytext=(-34, 0),
        textcoords="offset points",
        rotation=90,
        ha="right",
        va="center",
        fontsize=8,
    )


def model_handles(models: list[str], labels: dict[str, str], lw: float = 1.0) -> list:
    return [
        Line2D([], [], lw=lw, label=labels[m], **model_line(m, labels)) for m in models
    ]


# ---------------------------------------------------------------------------
# Error against height (appendix)
# ---------------------------------------------------------------------------


def level_profiles(p: xr.Dataset) -> dict[str, np.ndarray]:
    """Per variable and level: RMSE, sigma of the truth, RMSE / sigma and the
    variance ratio recon / truth, pooled over trajectories (variable, z), and
    RMSE / sigma per trajectory (traj, variable, z); NaN on levels without
    fluid cells."""

    def calc(sse: Any, s1: Any, s2: Any, r1: Any, r2: Any, n: Any) -> tuple:
        with np.errstate(divide="ignore", invalid="ignore"):
            rmse = np.sqrt(sse / n)
            var_t = np.maximum(s2 / n - (s1 / n) ** 2, 0)
            var_r = np.maximum(r2 / n - (r1 / n) ** 2, 0)
            return rmse, np.sqrt(var_t), rmse / np.sqrt(var_t), var_r / var_t

    keys = ("level_sse", "level_sum", "level_sum2", "level_rsum", "level_rsum2")
    rmse, sigma, nrmse, vret = calc(
        *[p[k].sum("traj").values for k in keys],
        p["level_count"].sum("traj").values[None],
    )
    per = calc(*[p[k].values for k in keys], p["level_count"].values[:, None, :])
    empty = p["level_count"].sum("traj").values == 0
    for a in (rmse, nrmse, vret):
        a[:, empty] = np.nan
    return {
        "z": p["z"].values,
        "rmse": rmse,
        "sigma": sigma,
        "nrmse": nrmse,
        "var_ret": vret,
        "nrmse_traj": per[2],
    }


def height_marks(ax: plt.Axes, p: xr.Dataset, label: bool, left: bool = False) -> None:
    """Grey band up to the mean building height (mean over trajectories),
    dotted line at the tallest building, labelled if `label`."""
    h_mean = float(p["mean_building_height"].mean())
    h_max = float(p["max_building_height"].max())
    ax.axhspan(0, h_mean, color="#EEEEEE", lw=0, zorder=0)
    ax.axhline(h_max, color="#9A9A9A", lw=0.5, ls=(0, (1, 1.5)), zorder=1)
    if label:
        tr = ax.get_yaxis_transform()
        x = 0.03 if left else 0.97
        kw = dict(
            transform=tr, ha="left" if left else "right", fontsize=6, color="#666666"
        )
        ax.text(x, h_mean / 2, "mean $h$", va="center", **kw)
        ax.text(x, h_max + 1.5, "max. $h$", va="bottom", **kw)


def z_axis(ax: plt.Axes) -> None:
    ax.set_ylim(0, 130)
    ax.set_yticks([0, 32, 64, 96, 128])
    ax.tick_params(pad=1.5)


def band(
    ax: plt.Axes, z: np.ndarray, per: np.ndarray, spec: dict, alpha: float
) -> None:
    """Mean over trajectories (line) and their range (shading) of a profile."""
    keep = np.isfinite(per).any(axis=0)
    ax.fill_betweenx(
        z[keep],
        np.nanmin(per[:, keep], 0),
        np.nanmax(per[:, keep], 0),
        color=spec["color"],
        alpha=alpha,
        lw=0,
        zorder=2,
    )
    with warnings.catch_warnings():  # levels without fluid cells stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(per, 0)
    ax.plot(mean, z, **{"lw": 1.0, **spec})


def plot_error_height(
    res: dict, models: list[str], datasets: list[str], cfg: Any, path: pathlib.Path
) -> None:
    """RMSE / sigma(z) per variable (columns) vs height, rows = datasets,
    every model: mean over trajectories and their range. The top level of w
    is left out (sigma_w -> 0 under the lid)."""
    labels, titles = names(cfg)
    fig, axes = plt.subplots(
        len(datasets),
        4,
        figsize=(style.TEXT_WIDTH, 1.55 * len(datasets) + 0.4),
        sharey=True,
        sharex="col",
        squeeze=False,
    )
    for r, d in enumerate(datasets):
        for c, v in enumerate(VARIABLES):
            ax = axes[r, c]
            for m in models[::-1]:
                if (m, d) not in res:
                    continue
                prof = level_profiles(res[(m, d)]["pooled"])
                per = prof["nrmse_traj"][:, c].copy()
                if v == "w":
                    per[:, -1] = np.nan
                alpha = 0.2 if m == models[0] else 0.12
                band(ax, prof["z"], per, model_line(m, labels), alpha)
            height_marks(ax, res[(models[0], d)]["pooled"], label=c == 2)
            ax.set_xlim(left=0)
            z_axis(ax)
            if r == 0:
                ax.set_title(style.VARIABLE_LABELS[v], pad=2)
            if r == len(datasets) - 1:
                ax.set_xlabel(r"RMSE / $\sigma(z)$", labelpad=1)
            if c == 0:
                ax.set_ylabel("$z$ (m)", labelpad=1)
                row_label(ax, titles[d])
            tag(ax, "abcdefgh"[4 * r + c])
    fig.legend(
        handles=model_handles(models, labels),
        loc="upper center",
        ncol=len(models),
        bbox_to_anchor=(0.5, 1.0),
        borderaxespad=0.0,
    )
    h = fig.get_figheight()
    fig.subplots_adjust(
        left=0.1, right=0.99, bottom=0.42 / h, top=1 - 0.4 / h, wspace=0.12, hspace=0.35
    )
    style.save(fig, path)


# ---------------------------------------------------------------------------
# Wall distance
# ---------------------------------------------------------------------------


def wall_curves(
    p: xr.Dataset, band_name: str, d_min: float = 0.0
) -> dict[str, np.ndarray]:
    """RMSE over u, v, w (m/s), RMSE / sigma (sigma² = mean over the
    components of the truth's variance in the bin) and cell count per
    wall-distance bin, on the building levels (k < k_c of each trajectory) or
    above them, pooled over trajectories. Bins with fewer than 1000 cells or
    an upper edge <= `d_min` are NaN."""
    k_c = p["k_c"].values
    z_idx = np.arange(p.sizes["z"])
    mask = (
        (z_idx[None] < k_c[:, None])
        if band_name == "canopy"
        else (z_idx[None] >= k_c[:, None])
    )
    w = xr.DataArray(mask.astype(float), dims=("traj", "z"))

    def tot(name: str) -> np.ndarray:
        return (p[name] * w).sum(("traj", "z")).values

    n = tot("wall_count")  # (bins,)
    sse = tot("wall_sse")[:3].sum(0)
    s1, s2 = tot("wall_sum")[:3], tot("wall_sum2")[:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        rmse = np.sqrt(sse / (3 * n))
        var = (s2 / n - (s1 / n) ** 2).mean(axis=0)
        nrmse = rmse / np.sqrt(var)
    drop = (n < 1000) | (p["dist_edge"].values[1:] <= d_min)
    rmse[drop] = np.nan
    nrmse[drop] = np.nan
    return {"rmse": rmse, "nrmse": nrmse, "count": n}


def wall_x(edges: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Plot positions (bin centres; the open last bin one bin width further)
    and tick labels of the wall-distance bins."""
    e = np.asarray(edges, float)
    x = 0.5 * (e[:-1] + np.where(np.isfinite(e[1:]), e[1:], e[:-1]))
    x[-1] = e[-2] + 0.5 * (e[-2] - e[-3])
    return x, [f">{e[-2]:g}"]


def wall_ticks(ax: plt.Axes, edges: np.ndarray) -> None:
    x, last = wall_x(edges)
    ax.set_xticks([4, 16, 32, 64, x[-1]])
    ax.set_xticklabels(["4", "16", "32", "64", last[0]])
    ax.set_xlim(0, x[-1] + 8)


def plot_error_wall(
    res: dict, models: list[str], datasets: list[str], cfg: Any, path: pathlib.Path
) -> None:
    """RMSE and RMSE / sigma vs wall distance, one row across the text width:
    per dataset (group with a header) the two panels; colour = model, solid =
    building levels, dotted = above them (from ABOVE_MIN_DISTANCE)."""
    labels, titles = names(cfg)
    n = len(datasets)
    height = 1.95
    fig = plt.figure(figsize=(style.TEXT_WIDTH, height))
    ratios = [r for _ in datasets for r in (1, 1, 0.08)][:-1]
    gs = fig.add_gridspec(
        1,
        len(ratios),
        width_ratios=ratios,
        left=0.07,
        right=0.99,
        bottom=0.36 / height,
        top=1 - 0.6 / height,
        wspace=0.42,
    )
    # Columns: two panels per dataset, an empty spacer column between datasets.
    axes = [[fig.add_subplot(gs[0, 3 * r + c]) for c in range(2)] for r in range(n)]
    top = [0.0, 0.0]
    for r, d in enumerate(datasets):
        for c, key in enumerate(("rmse", "nrmse")):
            ax = axes[r][c]
            for m in models:
                if (m, d) not in res:
                    continue
                p = res[(m, d)]["pooled"]
                x, _ = wall_x(p["dist_edge"].values)
                for b in ("canopy", "above"):
                    cv = wall_curves(p, b, ABOVE_MIN_DISTANCE if b == "above" else 0.0)
                    spec = model_line(m, labels) | {"ls": BAND_LS[b]}
                    ax.plot(x, cv[key], **{"marker": "o", "ms": 1.6, "lw": 0.9, **spec})
                    top[c] = max(top[c], float(np.nanmax(cv[key])))
            wall_ticks(ax, res[(models[0], d)]["pooled"]["dist_edge"].values)
            ax.tick_params(pad=1.5)
            ax.set_xlabel("wall distance (m)", labelpad=1)
            ax.set_ylabel(
                "RMSE (m/s)" if key == "rmse" else r"RMSE / $\sigma$", labelpad=1
            )
            tag(ax, "abcd"[2 * r + c])
    for r in range(n):
        for c in range(2):
            axes[r][c].set_ylim(0, 1.05 * top[c])
    # Dataset headers with a rule over each pair of panels.
    for r, d in enumerate(datasets):
        x0 = axes[r][0].get_position().x0
        x1 = axes[r][1].get_position().x1
        yy = 1 - 0.36 / height
        fig.add_artist(
            plt.Line2D(
                [x0, x1], [yy, yy], transform=fig.transFigure, color="#555555", lw=0.5
            )
        )
        fig.text(
            (x0 + x1) / 2,
            yy + 0.02 / height,
            titles[d],
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    # Line style = height band here, so the model handles are solid.
    handles = [
        Line2D([], [], lw=1.0, label=labels[m], **(model_line(m, labels) | {"ls": "-"}))
        for m in models
    ] + [
        Line2D([], [], color="#555555", lw=0.9, ls=BAND_LS[b], label=BAND_NAMES[b])
        for b in ("canopy", "above")
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        bbox_to_anchor=(0.53, 1.0),
        borderaxespad=0.0,
        columnspacing=1.2,
        handlelength=1.8,
    )
    style.save(fig, path)


# ---------------------------------------------------------------------------
# Spectra
# ---------------------------------------------------------------------------


def spectrum_marks(
    ax: plt.Axes, latent_cell: float, dx: float, text: bool, y: float = 0.03
) -> None:
    """Dotted line at the wavelength of two latent cells, the small-eddy band
    (wavelengths 16-32 m) shaded and the wavelengths below 16 m (excluded from
    the small-eddy energy) hatched up to the right axis limit; labelled (if
    `text`) at axes height `y` (bottom-aligned, or top-aligned when y > 0.5).
    The marks are fixed in metres: `dx` does not move them."""
    k16, k32, k_lat = 2 * np.pi / 16, 2 * np.pi / 32, np.pi / latent_cell
    tr = ax.get_xaxis_transform()
    ax.axvline(k_lat, color="#9A9A9A", lw=0.5, ls=(0, (2, 2)), zorder=1)
    ax.axvspan(k32, k16, color="#000000", alpha=0.07, lw=0, zorder=0)
    # add_artist, not axvspan: the open-ended span must not widen the x limits.
    ax.add_artist(
        Rectangle(
            (k16, 0),
            1e3 * k16,
            1,
            transform=tr,
            facecolor="none",
            edgecolor="#C8C8C8",
            hatch="//////",
            hatch_linewidth=0.3,
            lw=0,
            zorder=0,
        )
    )
    if text:
        for k, name in (
            (k_lat * 1.07, f"{2 * latent_cell:g} m"),
            (k32 * 1.03, "16–32 m"),
        ):
            ax.text(
                k,
                y,
                name,
                transform=tr,
                fontsize=6,
                color="#7A7A7A",
                ha="left",
                va="top" if y > 0.5 else "bottom",
                linespacing=0.9,
            )


def pooled_spectrum(
    p: xr.Dataset, source: str, key: str, comp: str | None
) -> np.ndarray:
    e = p[f"pooled_{source}_{key}"]
    return (e.sum("component") if comp is None else e.sel(component=comp)).values


def ratio_axis(ax: plt.Axes, top: float = 10.0) -> None:
    """Log axis of a spectrum ratio from 0.1 to `top`, ticks at powers of 10."""
    ax.set_ylim(0.1, top)
    ticks = [10.0**e for e in range(-1, min(int(np.log10(top)), 2) + 1)]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()


def plot_spectra(
    res: dict, models: list[str], datasets: list[str], cfg: Any, path: pathlib.Path
) -> None:
    """Pooled spectra of SPECTRA_PANELS (columns) with the ratio to uDALES
    below, rows = datasets; uDALES black, colour = model."""
    labels, titles = names(cfg)
    n = len(datasets)
    height = 1.85 * n + 0.45
    fig = plt.figure(figsize=(style.TEXT_WIDTH, height))
    gs = fig.add_gridspec(
        3 * n - 1,
        len(SPECTRA_PANELS),
        height_ratios=([2.2, 1.1, 0.5] * n)[:-1],
        left=0.085,
        right=0.99,
        bottom=0.36 / height,
        top=1 - 0.5 / height,
        wspace=0.42,
        hspace=0.14,
    )
    k_lim = {}
    for direction in ("x", "y"):
        ks = [res[(models[0], d)]["pooled"][f"k_{direction}"].values for d in datasets]
        k_lim[direction] = (min(k[0] for k in ks), max(k[-1] for k in ks))
    v_max = max(
        np.nanmax(
            pooled_spectrum(res[(m, d)]["pooled"], "recon", "y_above", "v")
            / pooled_spectrum(res[(m, d)]["pooled"], "true", "y_above", "v")
        )
        for m in models
        for d in datasets
        if (m, d) in res
    )
    v_top = 10.0 ** np.ceil(np.log10(v_max * 1.05))
    for r, d in enumerate(datasets):
        p0 = res[(models[0], d)]["pooled"]
        info = res[(models[0], d)]["summary"]["model_info"]
        step = res[(models[0], d)]["summary"]["trajectories"][0]["dx_m"]
        for c, (direction, b, comp) in enumerate(SPECTRA_PANELS):
            key = f"{direction}_{b}"
            ax = fig.add_subplot(gs[3 * r, c])
            axr = fig.add_subplot(gs[3 * r + 1, c], sharex=ax)
            k = p0[f"k_{direction}"].values
            et = pooled_spectrum(p0, "true", key, comp)
            ax.loglog(k, et, **TRUTH_LINE)
            for m in models:
                if (m, d) not in res:
                    continue
                er = pooled_spectrum(res[(m, d)]["pooled"], "recon", key, comp)
                spec = model_line(m, labels)
                ax.loglog(k, er, **{"lw": 0.9, **spec})
                axr.loglog(k, er / et, **{"lw": 0.9, **spec})
            axr.axhline(1.0, color=C["real"], lw=0.5)
            for a in (ax, axr):
                spectrum_marks(
                    a,
                    info["latent_cell_m"],
                    step,
                    text=a is axr and c == 0 and r == 0,
                    y=0.97,
                )
                a.tick_params(pad=1.5, labelsize=6.5)
                a.set_xlim(*k_lim[direction])
                a.minorticks_off()
            ax.tick_params(labelbottom=False)
            ratio_axis(axr, v_top if comp == "v" else 10.0)
            ax.yaxis.set_major_locator(plt.LogLocator(numticks=4))
            ax.minorticks_off()
            if r == 0:
                what = "$u+v+w$" if comp is None else f"${comp}$"
                ax.set_title(
                    f"{what}, ${direction}$,\n{BAND_NAMES[b]}",
                    pad=3,
                    fontsize=7,
                    linespacing=1.0,
                )
            if c == 0:
                ax.set_ylabel(r"$E(k)$ (m$^3$/s$^2$)", labelpad=1, fontsize=7)
                axr.set_ylabel("ratio", labelpad=1, fontsize=7)
                row_label(ax, titles[d])
            if r == n - 1:
                axr.set_xlabel(f"$k_{direction}$ (rad/m)", labelpad=1)
            else:
                axr.tick_params(labelbottom=False)
            tag(ax, "abcdefghij"[r * len(SPECTRA_PANELS) + c])
    handles = [Line2D([], [], label=L["real"], **TRUTH_LINE)] + model_handles(
        models, labels, 0.9
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.0),
        borderaxespad=0.0,
    )
    style.save(fig, path)


# ---------------------------------------------------------------------------
# Main-text figure
# ---------------------------------------------------------------------------


def plot_main(
    res: dict,
    models: list[str],
    datasets: list[str],
    cfg: Any,
    path: pathlib.Path,
    direction: str = "y",
) -> None:
    """(a) spectrum ratio recon / uDALES along `direction` above the
    buildings, u, v, w energies summed; (b) RMSE / sigma vs wall distance on
    the building levels. Colour = model, line style = dataset."""
    labels, titles = names(cfg)
    fig, axes = plt.subplots(1, 2, figsize=(style.COLUMN_WIDTH, 1.75))
    ax = axes[0]
    for m in models:
        for d in datasets:
            if (m, d) not in res:
                continue
            p = res[(m, d)]["pooled"]
            k = p[f"k_{direction}"].values
            er = pooled_spectrum(p, "recon", f"{direction}_above", None)
            et = pooled_spectrum(p, "true", f"{direction}_above", None)
            ax.loglog(k, er / et, lw=0.9, **model_line(m, labels, d))
    info = res[(models[0], datasets[0])]["summary"]["model_info"]
    ax.axhline(1.0, color=C["real"], lw=0.5)
    dx = res[(models[0], datasets[0])]["summary"]["trajectories"][0]["dx_m"]
    spectrum_marks(ax, info["latent_cell_m"], dx, text=True)
    ax.set_xlim(k[0], k[-1])
    ax.set_ylim(0.15, 3)
    ax.set_yticks([0.2, 0.5, 1, 2])
    ax.set_yticklabels(["0.2", "0.5", "1", "2"])
    ax.minorticks_off()
    ax.set_xlabel(f"wavenumber $k_{direction}$ (rad/m)", labelpad=1)
    ax.set_ylabel(r"$E_\mathrm{AE}/E_\mathrm{uDALES}$", labelpad=1)
    ax = axes[1]
    for m in models:
        for d in datasets:
            if (m, d) not in res:
                continue
            p = res[(m, d)]["pooled"]
            x, _ = wall_x(p["dist_edge"].values)
            cv = wall_curves(p, "canopy")
            ax.plot(
                x, cv["nrmse"], marker="o", ms=1.6, lw=0.9, **model_line(m, labels, d)
            )
    wall_ticks(ax, res[(models[0], datasets[0])]["pooled"]["dist_edge"].values)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("wall distance (m)", labelpad=1)
    ax.set_ylabel(r"RMSE / $\sigma$ (building levels)", labelpad=1)
    for i, a in enumerate(axes):
        a.tick_params(pad=1.5)
        tag(a, "ab"[i])
    handles = [
        Line2D([], [], lw=1.0, color=model_line(m, labels)["color"], label=labels[m])
        for m in models
    ] + [
        Line2D([], [], lw=0.9, color="#555555", ls=DATASET_LS[d], label=titles[d])
        for d in datasets
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.55, 1.03),
        borderaxespad=0.0,
        handlelength=1.6,
        columnspacing=0.8,
        fontsize=6.5,
    )
    fig.subplots_adjust(left=0.14, right=0.99, bottom=0.22, top=0.84, wspace=0.42)
    style.save(fig, path)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def pm(s: dict[str, float] | list[float], scale: float = 1.0, digits: int = 2) -> str:
    """'mean ± std' (std in scriptsize) with `digits` decimals; one more
    decimal when the std would round to zero, no ± if it still does. `s` is a
    summary stat dict or a [mean, std] pair."""
    mean, std = (s["mean"], s["std"]) if isinstance(s, dict) else (s[0], s[1])
    mean, std = scale * mean, scale * std
    if round(std, digits) == 0:
        digits += 1
    if round(std, digits) == 0:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f}{{\\scriptsize$\\pm${std:.{digits}f}}}"


def best_flags(values: list[float], best: str) -> list[bool]:
    if best == "min":
        b = np.nanmin(values)
    elif best == "max":
        b = np.nanmax(values)
    else:  # closest to the target value
        t = float(best)
        b = values[int(np.nanargmin([abs(v - t) for v in values]))]
    return [v == b for v in values]


def bold(text: str, flag: bool) -> str:
    return f"\\textbf{{{text}}}" if flag else text


def header_comment(
    res: dict, models: list[str], datasets: list[str], what: str
) -> list[str]:
    lines = [
        f"% {what}",
        "% Produced by papers/SCALES_experiments/plot_ae.py from results/ae (compute_ae.py).",
    ]
    for d in datasets:
        for m in models:
            if (m, d) in res:
                s = res[(m, d)]["summary"]
                lines.append(
                    f"% {m} on {d}: {s['num_trajectories']['all']} trajectories, "
                    f"{s['pooled']['num_snapshots']} whole snapshots, fluid cells only."
                )
    lines.append(
        "% a +- b: mean +- population std across trajectories of the per-trajectory values."
    )
    return lines


def compression(info: dict) -> float:
    """Values per velocity component of an encoder tile over the stored latent
    values of that tile (the ablation tables' definition: 8 for B, 16 for S)."""
    lat = info["latent"]
    return float(np.prod(lat["tile_shape"]) / np.prod(lat["latent_tile_shape"]))


# Main table: (summary key, baseline json key, header, scale, decimals, best).
MAIN_COLUMNS = [
    ("nrmse_uvw", "nrmse_pct", r"nRMSE (\%)$\downarrow$", 100.0, 2, "min"),
    (
        "rel_l2_w",
        "rel_l2_w_pct",
        r"$L_2^{\mathrm{rel}}(w)$ (\%)$\downarrow$",
        100.0,
        1,
        "min",
    ),
    ("eratio_small_y_above_uvw", "rho_E", r"$\rho_E\to1$", 1.0, 2, "1"),
]


def read_baseline(results_dir: pathlib.Path) -> dict:
    path = results_dir / "ae_ablation" / "main_baseline.json"
    return json.loads(path.read_text()) if path.exists() else {}


def accuracy_table(
    res: dict, models: list[str], datasets: list[str], cfg: Any, baseline: dict
) -> str:
    """Main-text tabular: per dataset block, the equal-compression baseline
    (if given) and the autoencoder with the baseline's compression ratio (every
    model without a baseline): MAIN_COLUMNS. Bold: the better of the rows."""
    labels, titles = names(cfg)
    crs = {float(b["cr"]) for b in baseline.values()}

    def shown(m: str, d: str) -> bool:
        return (m, d) in res and (
            not crs or compression(res[(m, d)]["summary"]["model_info"]) in crs
        )

    kept = [m for m in models if any(shown(m, d) for d in datasets)]
    lines = header_comment(res, kept, datasets, "Autoencoder accuracy (main text).")
    lines += [
        "% Rows: the best baseline with the autoencoder's compression ratio (CR = 8 values per velocity component of an",
        "% encoder tile over its stored latent values) and the autoencoder. Baseline rows: results/ae_ablation/",
        "% main_baseline.json (compute_ae_ablation.py: the best 8x baseline by nRMSE; on Barcelona POD is left out",
        "% because its fit uses the other trajectories of the same geometry), the rows of tables/ae_baselines.tex.",
        "% nRMSE: RMSE over u, v, w in % of the snapshot's inflow speed U_in, rms over snapshots.",
        "% L2rel(w): ||w_rec - w|| / ||w|| per snapshot, mean over snapshots, in %. rho_E: energy of the",
        "% reconstruction over that of uDALES at wavelengths below 8 cells (32 m; k_y > 2 pi / 32 m), u + v + w,",
        "% spanwise lines above the buildings (1 = exact). Bold: better of the two rows.",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{l" + "c" * len(MAIN_COLUMNS) + "}",
        r"\toprule",
        "Method & " + " & ".join(c[2] for c in MAIN_COLUMNS) + r" \\",
    ]
    n_cols = 1 + len(MAIN_COLUMNS)
    for d in datasets:
        rows = []  # (name, {key: [mean, std]})
        base = baseline.get(d)
        if base is not None:
            rows.append(
                (
                    short_baseline_label(str(base["label"])),
                    {c[0]: [v / c[3] for v in base[c[1]]] for c in MAIN_COLUMNS},
                )
            )
        for m in models[::-1]:
            if not shown(m, d):
                continue
            s = res[(m, d)]["summary"]
            vals = {
                c[0]: [stat(s, c[0])["mean"], stat(s, c[0])["std"]]
                for c in MAIN_COLUMNS
            }
            rows.append((labels[m], vals))
        lines += [
            r"\midrule",
            rf"\multicolumn{{{n_cols}}}{{l}}{{\emph{{{titles[d]}}}}} \\",
        ]
        for i, (name, vals) in enumerate(rows):
            cells = [name]
            for key, _, _, scale, dig, best in MAIN_COLUMNS:
                flag = (
                    len(rows) > 1
                    and best_flags([rw[1][key][0] for rw in rows], best)[i]
                )
                cells.append(bold(pm(vals[key], scale, dig), flag))
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


FULL_COLUMNS = [
    ("nrmse", r"nRMSE (\%)", 100.0, 2),
    ("rel_l2", r"$L_2^{\mathrm{rel}}$", 1.0, 3),
    ("p999", rf"$|e|_{{99.9}}$ ({MS})", 1.0, 2),
    ("var_ratio", r"$\hat\sigma^2/\sigma^2$", 1.0, 3),
]


def full_accuracy_table(
    res: dict, models: list[str], datasets: list[str], cfg: Any
) -> str:
    labels, titles = names(cfg)
    names_v = {
        "uvw": "$u,v,w$",
        "u": "$u$",
        "v": "$v$",
        "w": "$w$",
        "speed": r"$|\mathbf{u}|$",
    }
    lines = header_comment(
        res, models, datasets, "Autoencoder accuracy per variable (appendix)."
    )
    lines += [
        "% Row u,v,w: pooled over the three components (headline nRMSE of the main table).",
        "% nRMSE: RMSE in % of the inflow speed U_in; |e|_99.9: 99.9th percentile of the absolute error over the",
        "% trajectory's cells and snapshots; sigma-hat^2/sigma^2: variance of the reconstructed over the true values.",
    ]
    for d in datasets:
        for m in models:
            if (m, d) in res:
                pl = res[(m, d)]["summary"]["pooled"]
                lines.append(
                    f"% pooled over all cells and snapshots, {m} on {d}: RMSE_uvw {pl['rmse_uvw']:.4f} m/s, "
                    f"nRMSE_uvw {100 * pl['nrmse_uvw']:.3f} %"
                )
    lines += [
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{ll" + "c" * len(FULL_COLUMNS) + "}",
        r"\toprule",
        "AE & Var. & " + " & ".join(c[1] for c in FULL_COLUMNS) + r" \\",
    ]
    for d in datasets:
        lines += [
            r"\midrule",
            rf"\multicolumn{{{2 + len(FULL_COLUMNS)}}}{{l}}{{\emph{{{titles[d]}}}}} \\",
        ]
        for m in models[::-1]:
            if (m, d) not in res:
                continue
            s = res[(m, d)]["summary"]
            for i, v in enumerate(("uvw",) + VARIABLES):
                cells = [labels[m] if i == 0 else "", names_v[v]]
                for key, _, scale, dig in FULL_COLUMNS:
                    cells.append(pm(stat(s, f"{key}_{v}"), scale, dig))
                lines.append(" & ".join(cells) + r" \\")
            lines.append(r"\addlinespace")
        lines.pop()
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


# (summary key, header, scale, decimals): the symbols of the physical-consistency
# metrics, used by plot_fm.py's generator tables.
PHYS_COLUMNS = [
    ("div_rms_true", r"$\|\nabla\!\cdot\mathbf u\|$ (s$^{-1}$)", 1.0, 4),
    ("div_ratio", r"$\rho_{\nabla\cdot}\to1$", 1.0, 2),
    ("omega_rel_rmse", r"$\epsilon_\omega\downarrow$", 1.0, 3),
    ("enstrophy_ratio", r"$\rho_{\Omega}\to1$", 1.0, 3),
    ("tke_ratio", r"$\rho_{\sigma_t^2}\to1$", 1.0, 3),
    ("tke_rel_rmse", r"$\epsilon_{\sigma_t^2}\downarrow$", 1.0, 3),
    ("mean_rel_l2", r"$\epsilon_{\bar{\mathbf u}}$ (\%)$\downarrow$", 100.0, 2),
]
# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(cfg: DictConfig) -> None:
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    style.apply_style()
    ev = cfg.autoencoder
    models = [pathlib.Path(m).name for m in ev.models]
    datasets = list(ev.datasets)
    results = pathlib.Path(cfg.results_dir)
    res = read_results(results / "ae", models, datasets)
    models = [m for m in models if any((m, d) in res for d in datasets)]
    datasets = [d for d in datasets if any((m, d) in res for m in models)]
    figures = pathlib.Path(cfg.figures_dir)
    tables = pathlib.Path(cfg.tables_dir)
    tables.mkdir(parents=True, exist_ok=True)

    plot_main(res, models, datasets, cfg, figures / "ae_main.pdf")
    baseline = read_baseline(results)
    (tables / "ae_accuracy.tex").write_text(
        accuracy_table(res, models, datasets, cfg, baseline)
    )
    (tables / "ae_accuracy_full.tex").write_text(
        full_accuracy_table(res, models, datasets, cfg)
    )
    labels, _ = names(cfg)
    for m in models:  # seen vs unseen UrbanTALES layouts (quoted in the appendix text)
        if (m, "urbantales") not in res:
            continue
        s = res[(m, "urbantales")]["summary"]
        parts = []
        for g in ("unseen", "seen"):
            if g not in s["across"]:
                continue
            h = np.mean(
                [
                    t["max_building_height_m"]
                    for t in s["trajectories"]
                    if t["seen_in_training"] == (g == "seen")
                ]
            )
            st = stat(s, "nrmse_uvw", g)
            parts.append(
                f"{g} ({s['num_trajectories'][g]}): nRMSE {100 * st['mean']:.2f} ± "
                f"{100 * st['std']:.2f} %, mean tallest building {h:.0f} m"
            )
        print(f"{labels[m]}, UrbanTALES test: " + "; ".join(parts))
    print(f"Saved autoencoder figures in {figures} and tables in {tables}")


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
