"""Individual spin-up generator draws next to individual uDALES seed-ensemble
members, for the SCALES paper.

    pixi run -e dev python papers/SCALES_experiments/plot_fm_examples.py

Config: configs/scales.yaml (`seed`, `results_dir`, `generator_ensemble`:
`ensemble_dir`, `cache_dir`); the figure settings are the module constants
below. Reads, per geometry in SAMPLES, the uDALES members
`{ensemble_dir}/state/sample_XXXX/member_*.nc`, the cached generator draws
`{cache_dir}/sample_XXXX_generated.npy` (memory-mapped; only the shown draws
are read) and the ensemble std of |u| at z = 2 m from compute_fm_ensemble.py
(`{results_dir}/fm_ensemble/sample_XXXX.nc`, `.json`; the x-z std is
computed here from all members and draws). NUM_EXAMPLES members
and NUM_EXAMPLES draws per geometry are drawn at random (seed: `seed` and the
sample, not chosen by eye).

Rows: one block per geometry, |u| at z = HEIGHT_M on a CROP_CELLS square
around the built area (plot_ae_fields.crop_window), and below it u in the
x-z plane through the tallest building of the crop's central rows (up to
XZ_TOP_M, vertically exaggerated by EXAGGERATION). Columns: the members, the draws,
and the per-cell ensemble std over all members / all draws (|u| in the map,
u in the x-z plane). Colour scales are shared within a block.

Writes FIGURE (PDF + PNG preview) and prints the chosen members / draws.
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
from omegaconf import DictConfig
from plot_ae import trajectory_labels
from plot_ae_fields import (
    axes_grid,
    cax_at,
    colorbar,
    crop_window,
    inflow_arrow,
    nice_ceil,
    scale_bar,
    show,
)

REPO = pathlib.Path(__file__).resolve().parents[2]
FIGURE = REPO / "manuscripts/scales_copy/figures/results/fm_examples.pdf"
# One unseen (AU-Bri-V1) and one seen (KO-SE-V3, 0 deg) layout.
SAMPLES = (3, 2)
NUM_EXAMPLES = 3
HEIGHT_M = 2.0
CROP_CELLS = 88
XZ_TOP_M = 64.0
EXAGGERATION = 2.0
CMAP_STD = "magma"  # as plot_fm_ensemble.py
L = style.SOURCE_LABELS


def seed_for(*keys: int) -> int:
    """compute_fm_ensemble.seed_for: a seed that depends only on `keys`."""
    return int(np.random.SeedSequence([int(k) for k in keys]).generate_state(1)[0])


def load_geometry(cfg: DictConfig, sample: int) -> dict[str, Any]:
    """The shown members and draws (u, v, w at the map level and in the x-z
    plane), the fluid mask and the ensemble std planes of one geometry."""
    ec = cfg.generator_ensemble
    key = f"sample_{sample:04d}"
    members = sorted((REPO / ec.ensemble_dir / "state" / key).glob("member_*.nc"))
    gen = np.load(pathlib.Path(ec.cache_dir) / f"{key}_generated.npy", mmap_mode="r")
    stats = xr.load_dataset(REPO / cfg.results_dir / "fm_ensemble" / f"{key}.nc")
    res = json.loads(
        (REPO / cfg.results_dir / "fm_ensemble" / f"{key}.json").read_text()
    )
    rng = np.random.default_rng(seed_for(int(cfg.seed), sample))
    pick_m = np.sort(rng.choice(len(members), NUM_EXAMPLES, replace=False))
    pick_g = np.sort(rng.choice(len(gen), NUM_EXAMPLES, replace=False))
    with xr.open_dataset(members[0]) as ds:
        fluid = ds["blanking"].values == 0
        dx = float(ds["xt"].values[1] - ds["xt"].values[0])
    z_m = (np.arange(fluid.shape[0]) + 0.5) * dx
    k = int(np.argmin(np.abs(z_m - HEIGHT_M)))
    # Crop around the built area; x-z plane through the tallest building of
    # the crop's central half (rows).
    ys, xs = crop_window(fluid[k], (CROP_CELLS, CROP_CELLS))
    q = CROP_CELLS // 4
    col_h = (~fluid[:, ys.start + q : ys.stop - q, xs]).sum(axis=0)
    y_xz = ys.start + q + int(np.unravel_index(int(np.argmax(col_h)), col_h.shape)[0])
    real, draws, xz_all = [], [], {"real": [], "generated": []}
    for i, path in enumerate(members):
        with xr.open_dataset(path) as ds:
            if i in pick_m:
                f = np.stack([ds[c].values[0] for c in ("u", "v", "w")])
                real.append({"h": f[:, k], "xz": f[0, :, y_xz]})
            xz_all["real"].append(ds["u"].values[0, :, y_xz])
    for i in pick_g:
        f = np.asarray(gen[i])
        draws.append({"h": f[:, k], "xz": f[0, :, y_xz]})
    xz_all["generated"] = list(np.asarray(gen[:, 0, :, y_xz]))
    std = {
        s: {
            "h": stats["plane_h"]
            .sel(source=s, stat="std", var="speed")
            .sel(height=z_m[k], method="nearest")
            .values,
            "xz": np.std(np.stack(xz_all[s]).astype(np.float64), axis=0, ddof=1),
        }
        for s in ("real", "generated")
    }
    c = res["conditioning"]
    row = c["history_rows"][-1]
    return {
        "sample": sample,
        "geometry": res["geometry"],
        "seen": res["seen_in_training"],
        "angle": row[c["params"].index("inflow_angle")],
        "speed_in": row[c["params"].index("velocity_magnitude")],
        "members": [members[i].stem for i in pick_m],
        "draws": [int(i) for i in pick_g],
        "n_members": len(members),
        "n_draws": len(gen),
        "real": real,
        "generated": draws,
        "std": std,
        "fluid": fluid,
        "dx": dx,
        "k": k,
        "y_xz": y_xz,
        "crop": (ys, xs),
        "height_m": float(z_m[k]),
    }


def plot(geoms: list[dict], labels: list[str], path: pathlib.Path) -> dict:
    n = NUM_EXAMPLES
    label_w, gap, group_gap, cb_w = 0.30, 0.03, 0.08, 0.50
    n_panels = 2 * n + 2
    panel = (
        style.TEXT_WIDTH - label_w - 2 * cb_w - 2 * group_gap - gap * (n_panels - 3)
    ) / n_panels
    widths = [panel] * n_panels
    wgap = [label_w] + [gap] * (n - 1) + [group_gap] + [gap] * (n - 1) + [cb_w, gap]
    kz = int(round(XZ_TOP_M / geoms[0]["dx"]))
    xz_h = panel * EXAGGERATION * kz / CROP_CELLS
    top, block_gap, sub_gap = 0.30, 0.12, 0.03
    heights, hgap = [], []
    for b in range(len(geoms)):
        heights += [panel, xz_h]
        hgap += [top if b == 0 else block_gap, sub_gap]
    fig_h = sum(heights) + sum(hgap) + 0.02
    fig = plt.figure(figsize=(style.TEXT_WIDTH, fig_h))
    grid = axes_grid(fig, 0.0, 0.0, widths, heights, wgap, hgap)
    x_cb1 = label_w + 2 * n * panel + group_gap + gap * (2 * n - 2) + 0.05
    x_cb2 = style.TEXT_WIDTH - cb_w + 0.05
    info = []
    for b, (g, lab) in enumerate(zip(geoms, labels)):
        fluid, dx = g["fluid"], g["dx"]
        nz, ny, nx = fluid.shape
        ys, xs = g["crop"]
        ext = (0.0, nx * dx, 0.0, ny * dx)
        win = (xs.start * dx, xs.stop * dx, ys.start * dx, ys.stop * dx)
        ext_xz = (0.0, nx * dx, 0.0, nz * dx)
        win_xz = (xs.start * dx, xs.stop * dx, 0.0, kz * dx)
        fl_h, fl_xz = fluid[g["k"]], fluid[:, g["y_xz"]]
        fields = g["real"] + g["generated"]
        spd = [np.sqrt((f["h"] ** 2).sum(axis=0)) for f in fields]
        vmax = nice_ceil(
            np.percentile(
                np.concatenate([s[ys, xs][fl_h[ys, xs]] for s in spd[:n]]), 99.8
            )
        )
        u_ref = np.concatenate([f["xz"][:kz, xs][fl_xz[:kz, xs]] for f in fields[:n]])
        lo = -nice_ceil(max(-float(np.percentile(u_ref, 0.5)), 0.1))
        hi = nice_ceil(float(np.percentile(u_ref, 99.5)))
        std_vals = np.concatenate(
            [
                np.concatenate(
                    [
                        g["std"][s]["h"][ys, xs][fl_h[ys, xs]],
                        g["std"][s]["xz"][:kz, xs][fl_xz[:kz, xs]],
                    ]
                )
                for s in ("real", "generated")
            ]
        )
        smax = nice_ceil(np.percentile(std_vals, 99.5))
        top_row, xz_row = grid[2 * b], grid[2 * b + 1]
        # Sequential labels: the member / draw indices mean nothing to the reader.
        titles = (
            [f"run {i + 1}" for i in range(n)]
            + [f"draw {i + 1}" for i in range(n)]
            + [L["real"], L["generated"]]
        )
        for j in range(n_panels):
            if j < 2 * n:
                im = show(
                    top_row[j], spd[j], fl_h, style.CMAP_SPEED, 0.0, vmax, ext, win
                )
                im_u = show(
                    xz_row[j],
                    fields[j]["xz"],
                    fl_xz,
                    style.CMAP_SPEED,
                    lo,
                    hi,
                    ext_xz,
                    win_xz,
                )
            else:
                s = ("real", "generated")[j - 2 * n]
                im_s = show(
                    top_row[j], g["std"][s]["h"], fl_h, CMAP_STD, 0.0, smax, ext, win
                )
                show(
                    xz_row[j],
                    g["std"][s]["xz"],
                    fl_xz,
                    CMAP_STD,
                    0.0,
                    smax,
                    ext_xz,
                    win_xz,
                )
            xz_row[j].set_aspect(EXAGGERATION)
            # The x-z plane's trace on the map.
            top_row[j].axhline(
                (g["y_xz"] + 0.5) * dx,
                color="white",
                lw=0.5,
                ls=(0, (2, 1.5)),
                zorder=4,
            )
            top_row[j].set_title(titles[j], pad=1.5, fontsize=6.5)
        inflow_arrow(top_row[0], g["angle"], 0.16)
        scale_bar(top_row[0], 100.0)
        top_row[0].text(
            -0.06,
            0.5,
            lab,
            transform=top_row[0].transAxes,
            ha="right",
            va="center",
            rotation=90,
            fontsize=6.5,
            linespacing=1.0,
        )
        xz_row[0].text(
            -0.06,
            0.5,
            "$x$–$z$",
            transform=xz_row[0].transAxes,
            ha="right",
            va="center",
            rotation=90,
            fontsize=6.5,
        )
        y_top = sum(heights[: 2 * b]) + sum(hgap[: 2 * b + 1])
        colorbar(
            fig,
            im,
            cax_at(fig, x_cb1, y_top + 0.04, 0.05, panel - 0.12),
            r"$|\mathbf{u}|$ (m/s)",
        )
        y_xz = y_top + panel + sub_gap
        cb = colorbar(
            fig,
            im_u,
            cax_at(fig, x_cb1, y_xz + 0.02, 0.05, xz_h - 0.02),
            "$u$ (m/s)",
            extend="both",
        )
        cb.set_ticks([lo, hi])
        cb.set_ticklabels([f"{t:g}".replace("-", "−") for t in (lo, hi)])
        colorbar(
            fig,
            im_s,
            cax_at(fig, x_cb2, y_top + 0.04, 0.05, panel + sub_gap + xz_h - 0.04),
            "std (m/s)",
        )
        info.append(
            {
                "sample": g["sample"],
                "geometry": g["geometry"],
                "label": lab,
                "members": g["members"],
                "draws": g["draws"],
                "n_members": g["n_members"],
                "n_draws": g["n_draws"],
                "inflow_angle_deg": g["angle"],
                "inflow_speed_ms": g["speed_in"],
                "height_m": g["height_m"],
                "x_z_plane_y_m": (g["y_xz"] + 0.5) * dx,
                "crop_cells_yx": [[ys.start, ys.stop], [xs.start, xs.stop]],
                "speed_vmax": vmax,
                "u_limits": [lo, hi],
                "std_max": smax,
            }
        )
    # Group headers with a rule.
    for (a, c), title in (
        ((0, n - 1), f"{L['real']} (independent runs)"),
        ((n, 2 * n - 1), f"{L['generated']} (independent draws)"),
        ((2 * n, 2 * n + 1), "ensemble std, all runs / draws"),
    ):
        x0 = grid[0][a].get_position().x0
        x1 = grid[0][c].get_position().x1
        yy = 1 - 0.12 / fig_h
        fig.add_artist(
            plt.Line2D(
                [x0, x1], [yy, yy], transform=fig.transFigure, color="#555555", lw=0.5
            )
        )
        fig.text(
            (x0 + x1) / 2,
            yy + 0.015 / fig_h,
            title,
            ha="center",
            va="bottom",
            fontsize=7,
        )
    style.save(fig, path)
    return {"panel_in": panel, "x_z_height_in": xz_h, "geometries": info}


def run(cfg: DictConfig) -> dict:
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    style.apply_style()
    geoms = [load_geometry(cfg, s) for s in SAMPLES]
    names = trajectory_labels(
        [
            json.loads(p.read_text())["geometry"]
            for p in sorted(
                (REPO / cfg.results_dir / "fm_ensemble").glob("sample_*.json")
            )
        ],
        "urbantales",
    )
    labels = [
        f"{names[g['sample']]}\n({'seen' if g['seen'] else 'unseen'})" for g in geoms
    ]
    info = plot(geoms, labels, FIGURE)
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
