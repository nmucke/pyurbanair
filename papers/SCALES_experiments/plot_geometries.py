"""The test geometries of the SCALES paper on one page: every distinct
UrbanTALES test layout, Barcelona and Paris, as top-down building-height maps.

    pixi run -e dev python papers/SCALES_experiments/plot_geometries.py

Config: configs/scales.yaml (`results_dir`, `autoencoder.models`); the figure
settings are the module constants below. CPU only, no training data needed.

Reads, from `results_dir`:
- `ae/<first autoencoder>/urbantales/summary.json`: the layout name and the
  seen/unseen flag of every UrbanTALES test trajectory (compute_ae.py);
  trajectories that share a layout are drawn once;
- `rollout_figs/fields_gallery_realistic_XX.nc`: the simulation grid (cell
  centres x, y) of each UrbanTALES trajectory (plot_rollout_extra.py);
- `rollout_figs/fields_barcelona_00.nc`, `rollout_figs/paris/fields_paris.nc`:
  the 3D fluid mask of the Barcelona and Paris domains;
and the UrbanTALES height rasters `geometries/urbantales/raw/realistic/
<layout>_topo` (1 m; scripts/tools/download_urbantales_geometries.py). A
raster sits at x >= RASTER_X0_M, y >= 0 of the simulation frame, as
scripts/tools/rasters_to_stl.py meshes it. Barcelona and Paris heights are
the top of the highest solid cell of each column of the 4 m grid (Paris:
the runs of geometries/paris/buildings.stl, roofs shifted to height above
ground; never the raw sea-level Mesh_Paris_geometry_simplified.stl).

All panels share one horizontal scale (M_PER_IN metres per inch) and one
height colour scale. Rows: the unseen UrbanTALES layouts, the seen ones, and
Paris with Barcelona.

Writes FIGURE (PDF + PNG preview) and prints the panels and their sizes.
"""

from __future__ import annotations

import json
import logging
import pathlib
from typing import Any

import hydra
import matplotlib.pyplot as plt
import numpy as np
import style
import xarray as xr
from matplotlib import colors
from omegaconf import DictConfig
from plot_ae_fields import geometry_label, scale_bar

REPO = pathlib.Path(__file__).resolve().parents[2]
FIGURE = REPO / "manuscripts/scales_copy/figures/results/geometries.pdf"
RASTER_DIR = REPO / "geometries/urbantales/raw/realistic"
# Upstream margin rasters_to_stl.py puts in front of each raster (its
# --inflow-margin default); the domain adds its padding around that frame.
RASTER_X0_M = 40.0
DX_M = 4.0  # simulation grid spacing
M_PER_IN = 770.0  # horizontal scale of every panel
HEIGHT_MAX_M = 70.0  # top of the colour scale (Paris: 68 m)
CMAP = colors.ListedColormap(plt.get_cmap("viridis")(np.linspace(0.0, 0.93, 256)))
GROUND_COLOR = "#EDEDED"
FRAME_COLOR = "#555555"
GAP_IN = 0.12  # minimum gap between panels in a row
TITLE_IN = 0.27  # two title lines above each panel
HEADER_IN = 0.17  # row header above the titles


def mask_heights(fluid: np.ndarray, dz: float = DX_M) -> np.ndarray:
    """Building height (m) per column of a (z, y, x) fluid mask: the top of
    its highest solid cell, 0 where the column is all fluid."""
    solid = ~fluid.astype(bool)
    top = solid.shape[0] - np.argmax(solid[::-1], axis=0)
    return np.where(solid.any(axis=0), top * dz, 0.0)


def domain_extent(x: np.ndarray, y: np.ndarray) -> tuple[float, ...]:
    """(x0, x1, y0, y1) of the cells with centres x, y."""
    return (x[0] - DX_M / 2, x[-1] + DX_M / 2, y[0] - DX_M / 2, y[-1] + DX_M / 2)


def load_panels(cfg: DictConfig) -> list[dict[str, Any]]:
    """One dict per panel: name, group, heights, their extent and the domain."""
    results = REPO / cfg.results_dir
    figs = results / "rollout_figs"
    model = pathlib.Path(cfg.autoencoder.models[0]).name
    summary = json.loads(
        (results / "ae" / model / "urbantales" / "summary.json").read_text()
    )
    panels: dict[str, dict[str, Any]] = {}
    for t in summary["trajectories"]:
        name = geometry_label(t["geometry"])
        if name in panels:
            panels[name]["trajectories"] += 1
            continue
        grid = xr.open_dataset(figs / f"fields_gallery_realistic_{t['traj']:02d}.nc")
        domain = domain_extent(grid.x.values, grid.y.values)
        z = np.loadtxt(RASTER_DIR / f"{t['geometry']}_topo")
        ny, nx = z.shape
        panels[name] = dict(
            name=name,
            group="seen" if t["seen_in_training"] else "unseen",
            trajectories=1,
            heights=z,
            extent=(RASTER_X0_M, RASTER_X0_M + nx, 0.0, float(ny)),
            domain=domain,
        )
    out = list(panels.values())
    for name, path in (
        ("Barcelona", figs / "fields_barcelona_00.nc"),
        ("Paris", figs / "paris" / "fields_paris.nc"),
    ):
        ds = xr.open_dataset(path)
        ext = domain_extent(ds.x.values, ds.y.values)
        out.append(
            dict(
                name=name,
                group=name.lower(),
                trajectories=None,
                heights=mask_heights(ds.fluid.values),
                extent=ext,
                domain=ext,
            )
        )
    return out


def size_label(p: dict[str, Any]) -> str:
    x0, x1, y0, y1 = p["domain"]
    return f"{x1 - x0:.0f} × {y1 - y0:.0f} m"


def draw(ax: plt.Axes, p: dict[str, Any], norm: colors.Normalize) -> Any:
    """Ground, buildings coloured by height, and the domain frame; the data
    origin is the domain's lower left corner."""
    x0, x1, y0, y1 = p["domain"]
    e = p["extent"]
    ext = (e[0] - x0, e[1] - x0, e[2] - y0, e[3] - y0)
    ax.add_patch(plt.Rectangle((0, 0), x1 - x0, y1 - y0, fc=GROUND_COLOR, lw=0))
    h = np.ma.masked_less_equal(p["heights"], 0.0)
    im = ax.imshow(
        h,
        origin="lower",
        extent=ext,
        cmap=CMAP,
        norm=norm,
        interpolation="nearest",
        zorder=2,
    )
    ax.add_patch(
        plt.Rectangle(
            (0, 0), x1 - x0, y1 - y0, fc="none", ec=FRAME_COLOR, lw=0.5, zorder=3
        )
    )
    ax.set_xlim(0, x1 - x0)
    ax.set_ylim(0, y1 - y0)
    style.field_axes(ax)
    return im


def inflow_legend(ax: plt.Axes) -> None:
    """Arrows of the mean inflow directions (-45, 0, 45 deg from +x); the
    inflow enters every domain through its left face."""
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 0.5)
    ax.axis("off")
    ax.plot([0.08, 0.08], [-0.42, 0.42], color=FRAME_COLOR, lw=0.8)
    for a in (-45.0, 0.0, 45.0):
        r = np.deg2rad(a)
        ax.annotate(
            "",
            xy=(0.08 + 0.3 * np.cos(r), 0.3 * np.sin(r) * 1.2),
            xytext=(0.08, 0.0),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.3,head_width=0.15",
                color="#111111",
                lw=0.7,
                shrinkA=0,
                shrinkB=0,
            ),
        )
    ax.text(
        0.45,
        0.0,
        "Inflow through\nthe left face,\n−45° to 45°",
        ha="left",
        va="center",
        fontsize=6.5,
        linespacing=1.15,
    )


def plot(panels: list[dict[str, Any]], path: pathlib.Path) -> dict:
    width = style.TEXT_WIDTH
    norm = colors.Normalize(0.0, HEIGHT_MAX_M)

    def size_in(p: dict[str, Any]) -> tuple[float, float]:
        x0, x1, y0, y1 = p["domain"]
        return (x1 - x0) / M_PER_IN, (y1 - y0) / M_PER_IN

    by = {
        g: [p for p in panels if p["group"] == g]
        for g in ("unseen", "seen", "barcelona", "paris")
    }
    rows = [
        (
            f"UrbanTALES test layouts unseen in training ({len(by['unseen'])})",
            by["unseen"],
        ),
        (
            f"UrbanTALES test layouts seen in training, new inflow "
            f"({len(by['seen'])} layouts, "
            f"{sum(p['trajectories'] for p in by['seen'])} trajectories)",
            by["seen"],
        ),
    ]
    paris, barcelona = by["paris"][0], by["barcelona"][0]
    pw, ph = size_in(paris)
    bw, bh = size_in(barcelona)
    row_h = [max(size_in(p)[1] for p in ps) for _, ps in rows]
    height = sum(HEADER_IN + TITLE_IN + h + 0.08 for h in row_h) + TITLE_IN + ph
    fig = plt.figure(figsize=(width, height))

    def add_axes(x: float, top: float, w: float, h: float) -> plt.Axes:
        """Axes at x (in) from the left whose top is `top` (in) from the top."""
        return fig.add_axes((x / width, 1 - (top + h) / height, w / width, h / height))

    top = 0.0
    info: dict[str, Any] = {}
    for (header, ps), h_row in zip(rows, row_h):
        fig.text(0.0, 1 - top / height, header, ha="left", va="top", fontweight="bold")
        top += HEADER_IN + TITLE_IN
        ws = [size_in(p)[0] for p in ps]
        gap = max(GAP_IN, (width - sum(ws)) / (len(ps) - 1))
        x = 0.0
        for i, (p, w) in enumerate(zip(ps, ws)):
            ax = add_axes(x, top, w, size_in(p)[1])
            draw(ax, p, norm)
            n = p["trajectories"]
            title = p["name"] + (f" ({n} traj.)" if n and n > 1 else "")
            ax.set_title(
                f"{title}\n{size_label(p)}", pad=2, fontsize=7, linespacing=1.1
            )
            if i == 0:
                scale_bar(ax, 200.0)
            info[p["name"]] = dict(
                group=p["group"], size_m=size_label(p), trajectories=n
            )
            x += w + gap
        top += h_row + 0.08
    top += TITLE_IN
    ax = add_axes(0.0, top, pw, ph)
    im = draw(ax, paris, norm)
    ax.set_title(f"Paris, {size_label(paris)}", pad=2, fontsize=7)
    scale_bar(ax, 500.0)
    # Barcelona at the same scale to the right of Paris, the colour bar below.
    xb = width - bw
    ax = add_axes(xb, top, bw, bh)
    draw(ax, barcelona, norm)
    ax.set_title(
        f"Barcelona\n{size_label(barcelona)}", pad=2, fontsize=7, linespacing=1.1
    )
    scale_bar(ax, 200.0)
    cax = add_axes(xb, top + bh + 0.42, bw, 0.08)
    cb = fig.colorbar(
        im, cax=cax, orientation="horizontal", ticks=np.arange(0, HEIGHT_MAX_M + 1, 10)
    )
    cb.set_label("Building height (m)", fontsize=7, labelpad=2)
    cb.outline.set_linewidth(0.4)
    cax.tick_params(labelsize=6, width=0.4, length=2)
    inflow_legend(add_axes(xb, top + bh + 0.95, bw, 0.55))
    for p in (paris, barcelona):
        info[p["name"]] = dict(group=p["group"], size_m=size_label(p))
    style.save(fig, path)
    return {"figure_in": [width, round(height, 2)], "panels": info}


def run(cfg: DictConfig) -> dict:
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    style.apply_style()
    info = plot(load_panels(cfg), FIGURE)
    print(json.dumps(info, indent=1))
    print(f"Saved {FIGURE}")
    return info


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
