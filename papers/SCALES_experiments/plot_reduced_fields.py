"""Compact main-text field figure of the reduced (8-page) SCALES manuscript.

    pixi run -e dev --as-is python papers/SCALES_experiments/plot_reduced_fields.py

Pedestrian-height (z = 2 m) wind speed |u| / U_in from the caches of
plot_stepper_fields.py (results/rollout_figs/paris/fields_paris.nc and
results/rollout_figs/fields_barcelona_00.nc; never recomputed here), with
the colour maps and limits of its fig:rollout-fields (plot_stepper_fields.LIM):

  row 1  Paris (zero-shot, map case `rollout_extra.paris.map_case`) at the last
         lead (read from the cache): (a) uDALES and (b) SCALES on the whole plane with
         the zoom boxes A and B of `rollout_extra.paris.zooms`, then a 2 x 2
         block of the zooms (rows A, B; columns uDALES, SCALES);
  row 2  Barcelona (test trajectory 0) at the last lead (718 = 3590 s):
         (c) building heights (plot_geometries), (d) uDALES, (e) SCALES
         zero-shot, (f) SCALES fine-tuned, (g, h) the speed error of (e, f).

Corner numbers: nRMSE of plot_stepper_fields.plane_nrmse (RMSE over u, v, w on
the fluid cells of the plane or zoom, in % of that state's inflow speed). The
whole Paris plane's value is printed in (b), the zoom values in the SCALES
zoom panels, the Barcelona values in (g, h).

Writes manuscripts/scales_copy_reduced/figures/results/stepper/
stepper_fields_compact.pdf (+ .png) and prints every number in the figure.
"""

from __future__ import annotations

import json
import logging
import pathlib
from typing import Any

import hydra
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import plot_geometries as geo
import plot_stepper_fields as sf
import style
from matplotlib import colors
from matplotlib.patches import Rectangle
from omegaconf import DictConfig
from plot_ae_fields import cax_at, colorbar, inflow_arrow

FIGURE = (
    sf.REPO
    / "manuscripts/scales_copy_reduced/figures/results/stepper/stepper_fields_compact.pdf"
)
DPI = 500  # raster resolution of the maps in the PDF
FS = 6.5  # smallest font (pt)
OUTLINE = [pe.withStroke(linewidth=1.6, foreground="white")]
BOXES = ("A", "B")
ZOOM_NAMES = {"A": "zoom A", "B": "zoom B"}
FINE, ZS = (
    "SCALES (fine-tuned)",
    "SCALES",
)  # Barcelona sources (plot_stepper_fields.COLUMNS)

# Layout (inches): page width, gaps, title lines.
W = style.TEXT_WIDTH
RIGHT = 0.50  # colour-bar column
GAP = 0.04
HEAD = 0.14  # block title line
TITLE = 0.14  # panel title line
ROW_GAP = 0.07


def scale_bar(ax: plt.Axes, length_m: float, color: str = "#111111") -> None:
    """plot_ae_fields.scale_bar with a FS-pt label (lower right corner)."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xe, y = x1 - 0.05 * (x1 - x0), y0 + 0.07 * (y1 - y0)
    ax.plot(
        [xe - length_m, xe],
        [y, y],
        color=color,
        lw=1.3,
        solid_capstyle="butt",
        path_effects=[pe.withStroke(linewidth=2.6, foreground="white")],
        zorder=6,
    )
    ax.text(
        xe - length_m / 2,
        y + 0.025 * (y1 - y0),
        f"{length_m / 1000:g} km" if length_m >= 1000 else f"{length_m:g} m",
        ha="center",
        va="bottom",
        fontsize=FS,
        color=color,
        path_effects=OUTLINE,
        zorder=6,
    )


def corner(ax: plt.Axes, text: str, right: bool = False, top: bool = False) -> None:
    ax.text(
        0.97 if right else 0.03,
        0.97 if top else 0.03,
        text,
        transform=ax.transAxes,
        ha="right" if right else "left",
        va="top" if top else "bottom",
        fontsize=FS,
        zorder=10,
        bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.85),
    )


def boxes(ax: plt.Axes, zooms: dict[str, Any]) -> None:
    for name in BOXES:
        y0, x0, side = zooms[name]
        for ec, lw in (("#111111", 1.4), ("white", 0.7)):
            ax.add_patch(
                Rectangle((x0, y0), side, side, fill=False, ec=ec, lw=lw, zorder=9)
            )
        ax.text(
            x0 + 45,
            y0 + side - 45,
            name,
            ha="left",
            va="top",
            fontsize=FS,
            fontweight="bold",
            zorder=10,
            bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85),
        )


def cbar(
    fig: plt.Figure, im: Any, x: float, y: float, h: float, label: str, **kw: Any
) -> Any:
    cb = sf.sym_ticks(colorbar(fig, im, cax_at(fig, x, y, 0.065, h), label, **kw))
    cb.ax.tick_params(labelsize=FS)
    cb.set_label(label, fontsize=FS + 0.5, labelpad=1.5)
    return cb


def plot(cfg: DictConfig) -> dict[str, Any]:
    pc = sf.paris_case(cfg, False)
    bc = sf.Case(
        "barcelona",
        sf.cached(
            sf.REPO / cfg.results_dir / "rollout_figs" / "fields_barcelona_00.nc",
            False,
            None,
        ),
        sf.angle_of(sf.REPO / cfg.results_dir, "barcelona", sf.TRAJ["barcelona"]),
    )
    (lo, hi), e = sf.LIM["speed"][0], sf.LIM["err"]
    info: dict[str, Any] = {}

    # Row 1 sizes: two full-domain panels (aspect ar) and a 2 x 2 zoom block
    # as tall as they are, ending at W - RIGHT.
    ar = pc.c.sizes["y"] / pc.c.sizes["x"]
    zl = 0.17  # space for the zoom row labels
    fw = (W - RIGHT - zl - 2 * GAP) / (
        2 + ar
    )  # 2 fw + 2 zs + zl + 3 GAP, 2 zs = ar fw - GAP
    fh = ar * fw
    zs = (fh - GAP) / 2
    # Row 2: six square panels, (c) followed by its height colour bar.
    hb = 0.40  # height colour bar + its labels after (c)
    sg = 0.10  # extra gap between the speed and the error panels
    p2 = (W - RIGHT - hb - 3 * GAP - sg - GAP) / 6
    y1 = HEAD + TITLE
    y2 = y1 + fh + ROW_GAP + HEAD + 2 * TITLE - 0.03
    H = y2 + p2 + 0.02
    fig = plt.figure(figsize=(W, H))

    def add(x: float, y: float, w: float, h: float) -> plt.Axes:
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    def title(ax: plt.Axes, text: str, label: str | None = None) -> None:
        ax.set_title(
            (rf"$\mathbf{{({label})}}$ " if label else "") + text,
            fontsize=7,
            pad=2,
            linespacing=0.95,
        )

    # ---- Row 1: Paris ----------------------------------------------------
    lead = pc.last()
    u_n = float(pc.c["u_state"].sel(lead=lead))
    fig.text(
        0,
        1 - 0.005 / H,
        f"Paris (zero-shot), {sf.tlabel(lead)}",
        ha="left",
        va="top",
        fontsize=7.5,
        fontweight="bold",
    )
    truth, pred = pc.plane(sf.TRUTH, lead, 0), pc.plane("SCALES", lead, 0)
    fluid = pc.fluid(0)
    nr = sf.plane_nrmse(pred, truth, fluid, u_n)
    info["paris"] = dict(
        case=pc.c.attrs["case"],
        lead=lead,
        t_s=sf.DT * lead,
        U_in=pc.u_in,
        u_state=u_n,
        angle_deg=pc.angle,
        nrmse_full=nr,
    )
    xs = [0.0, fw + GAP]
    for j, (src, f) in enumerate(((sf.TRUTH, truth), ("SCALES", pred))):
        ax = add(xs[j], y1, fw, fh)
        im = sf.panel(
            ax,
            sf.speed(f, 0) / pc.u_in,
            fluid,
            style.CMAP_SPEED,
            lo,
            hi,
            pc.extent,
            outline=False,
        )
        boxes(ax, pc.zooms)
        title(ax, "uDALES" if j == 0 else "SCALES", "ab"[j])
        if j == 0:
            inflow_arrow(ax, pc.angle, 0.22)
            scale_bar(ax, 1000.0)
        else:
            corner(ax, f"nRMSE {nr:.1f}%")
    xz = 2 * fw + GAP + zl + GAP
    for r, name in enumerate(BOXES):
        k = pc.zoom(name)
        t, p, fl = k.plane(sf.TRUTH, lead, 0), k.plane("SCALES", lead, 0), k.fluid(0)
        info["paris"][f"nrmse_zoom_{name}"] = sf.plane_nrmse(p, t, fl, u_n)
        yy = y1 + r * (zs + GAP)
        for j, f in enumerate((t, p)):
            ax = add(xz + j * (zs + GAP), yy, zs, zs)
            sf.panel(
                ax, sf.speed(f, 0) / k.u_in, fl, style.CMAP_SPEED, lo, hi, k.extent
            )
            if r == 0:
                title(ax, "uDALES" if j == 0 else "SCALES")
            if j == 1:
                corner(ax, f"nRMSE {info['paris'][f'nrmse_zoom_{name}']:.1f}%")
            elif r == 1:
                scale_bar(ax, 200.0)
        fig.text(
            (xz - 0.03) / W,
            1 - (yy + zs / 2) / H,
            ZOOM_NAMES[name],
            rotation=90,
            ha="right",
            va="center",
            fontsize=7,
        )
    cbar(fig, im, W - RIGHT + 0.06, y1 + 0.05 * fh, 0.9 * fh, sf.SPEED_N, extend="max")

    # ---- Row 2: Barcelona ------------------------------------------------
    lead = bc.last()
    u_n = float(bc.c["u_state"].sel(lead=lead))
    fig.text(
        0,
        1 - (y1 + fh + ROW_GAP) / H,
        f"Barcelona, {sf.tlabel(lead)}",
        ha="left",
        va="top",
        fontsize=7.5,
        fontweight="bold",
    )
    fluid = bc.fluid(0)
    truth = bc.plane(sf.TRUTH, lead, 0)
    info["barcelona"] = dict(
        traj=sf.TRAJ["barcelona"],
        lead=lead,
        t_s=sf.DT * lead,
        U_in=bc.u_in,
        u_state=u_n,
        angle_deg=bc.angle,
    )
    # (c) building heights
    heights = geo.mask_heights(bc.c["fluid"].values)
    ext = geo.domain_extent(bc.c["x"].values, bc.c["y"].values)
    norm = colors.Normalize(0.0, geo.HEIGHT_MAX_M)
    ax = add(0.0, y2, p2, p2)
    imh = geo.draw(ax, dict(heights=heights, extent=ext, domain=ext), norm)
    for a in ax.images:
        a.set_rasterized(True)
    title(ax, "buildings", "c")
    scale_bar(ax, 200.0)
    info["barcelona"]["height_m"] = [
        float(heights[heights > 0].min()),
        float(heights.max()),
    ]
    cax = cax_at(fig, p2 + 0.05, y2 + 0.05 * p2, 0.065, 0.9 * p2)
    cb = fig.colorbar(imh, cax=cax, ticks=np.arange(0, geo.HEIGHT_MAX_M + 1, 20))
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(width=0.4, length=2, labelsize=FS, pad=1)
    cb.set_label("height (m)", fontsize=FS + 0.5, labelpad=1.5)
    x = p2 + hb
    cols = [
        (sf.TRUTH, "uDALES", "d"),
        (ZS, "SCALES\nzero-shot", "e"),
        (FINE, "SCALES\nfine-tuned", "f"),
    ]
    for j, (src, name, lab) in enumerate(cols):
        ax = add(x + j * (p2 + GAP), y2, p2, p2)
        sf.panel(
            ax,
            sf.speed(bc.plane(src, lead, 0), 0) / bc.u_in,
            fluid,
            style.CMAP_SPEED,
            lo,
            hi,
            bc.extent,
        )
        title(ax, name, lab)
        if j == 0:
            inflow_arrow(ax, bc.angle, 0.2)
    x += 3 * (p2 + GAP) + sg
    for j, (src, name, lab) in enumerate(cols[1:]):
        p = bc.plane(src, lead, 0)
        ax = add(x + j * (p2 + GAP), y2, p2, p2)
        ime = sf.panel(
            ax,
            (sf.speed(p, 0) - sf.speed(truth, 0)) / bc.u_in,
            fluid,
            style.CMAP_SIGNED,
            -e,
            e,
            bc.extent,
        )
        title(ax, "error\n" + ("zero-shot" if src == ZS else "fine-tuned"), "gh"[j])
        val = sf.plane_nrmse(p, truth, fluid, u_n)
        info["barcelona"]["nrmse_zero_shot" if src == ZS else "nrmse_fine_tuned"] = val
        corner(ax, f"nRMSE {val:.1f}%")
    cbar(fig, ime, W - RIGHT + 0.06, y2 + 0.05 * p2, 0.9 * p2, sf.ERR_N, extend="both")

    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=DPI)
    fig.savefig(FIGURE.with_suffix(".png"), dpi=DPI)
    plt.close(fig)
    info["figure_in"] = [W, round(H, 3)]
    info["panels_in"] = dict(
        full=[round(fw, 3), round(fh, 3)], zoom=round(zs, 3), barcelona=round(p2, 3)
    )
    return info


def run(cfg: DictConfig) -> dict[str, Any]:
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    style.apply_style()
    plt.rcParams["savefig.bbox"] = None  # keep the designed size
    info = plot(cfg)
    print(json.dumps(info, indent=1, default=float))
    print(f"Saved {FIGURE}")
    return info


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
