"""Figures and tables of the generator vs the uDALES seed ensemble.

    pixi run -e dev python papers/SCALES_experiments/plot_fm_ensemble.py

Reads only `{results_dir}/fm_ensemble/` (compute_fm_ensemble.py; its
summary.json holds the per-geometry summary quantities) and, for the merged
per-geometry table, `{results_dir}/fm/summary.json` (compute_fm.py). Writes
into `figures_dir` (PDF + PNG preview):

  fm_ens_maps.pdf         ensemble mean and std of |U| on geometry
                          `plot.map_sample`: uDALES / generator / difference at
                          `plot.map_heights_m` and in the x-z plane through the
                          tallest building
  fm_ens_turbulence.pdf   RMSE of the ensemble mean vs ensemble size, rho_TKE
                          profiles, rank histogram of |U|, integral length
                          scales
  fm_ens_conditioning.pdf bulk speed and direction vs the inflow speed and
                          angle (constant-history sweeps)

and into `tables_dir`: fm_ensemble.tex (summary) and fm_per_geometry.tex
(single-sample and ensemble metrics per test geometry). Earlier outputs that
this script no longer makes (STALE) are removed. Prints the vertical
exaggeration of the x-z planes and the RI of |U| per height and wall-distance
band (for the caption) and writes them to {results_dir}/fm_ensemble/plot_info.json.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import hydra
import matplotlib.pyplot as plt
import numpy as np
import style
import xarray as xr
from matplotlib.lines import Line2D
from omegaconf import DictConfig
from plot_ae import colorbar, nice_ceil, trajectory_labels
from plot_ae_fields import inflow_arrow, scale_bar

C = style.SOURCE_COLORS
VAR_LABEL = {"u": "$u$", "v": "$v$", "w": "$w$", "speed": r"$|\mathbf{u}|$"}
LINE = {
    "real": dict(color=C["real"], ls="-", lw=1.0, zorder=5),
    "generated": dict(color=C["generated"], ls="-", lw=1.0, zorder=4),
    "ae_recon": dict(color=C["ae_recon"], ls=(0, (3, 1.2)), lw=0.9, zorder=3),
}
CMAP_STD = "magma"
GEN_MARKERS = ("o", "s", "^", "D")
# Outputs of earlier versions of this script (removed by run()).
STALE = ["fm_ens_rank.pdf", "fm_ens_rank.png", "fm_ens_rank_bands.tex"]


# ---------------------------------------------------------------------------
# Reading and formatting
# ---------------------------------------------------------------------------


def read_results(
    root: pathlib.Path,
) -> tuple[list[dict], list[xr.Dataset], list[xr.Dataset]]:
    """Per-geometry scalars and arrays (sorted by sample) and the sweeps."""
    res = [json.loads(p.read_text()) for p in sorted(root.glob("sample_*.json"))]
    dss = [xr.load_dataset(root / f"sample_{r['sample']:04d}.nc") for r in res]
    cond = [xr.load_dataset(p) for p in sorted(root.glob("cond_*.nc"))]
    return res, dss, cond


def labels_of(res: list[dict]) -> list[str]:
    """Display names (plot_ae.trajectory_labels: 'KO-SE-V3 (0°)' / '(90°)')."""
    return trajectory_labels([r["geometry"] for r in res], "urbantales")


def inflow(r: dict) -> tuple[float, float]:
    """(speed, angle) of the geometry's constant conditioning."""
    c = r["conditioning"]
    row = c["history_rows"][-1]
    return (
        row[c["params"].index("velocity_magnitude")],
        row[c["params"].index("inflow_angle")],
    )


def num(x: Any, d: int, tex: bool = True) -> str:
    """Fixed decimals, no '-0.000', '$-$' for negatives in LaTeX, '--' if missing."""
    if x is None or not np.isfinite(x):
        return "--"
    v = round(float(x), d) + 0.0
    s = f"{abs(v):.{d}f}"
    return ("$-$" if tex else "-") + s if v < 0 else s


def pm(mean: float, std: float, d: int) -> str:
    """'mean{\\scriptsize±std}'; the ± is dropped when the std rounds to zero."""
    if not np.isfinite(mean):
        return "--"
    if round(float(std), d) == 0:
        return num(mean, d)
    return f"{num(mean, d)}{{\\scriptsize$\\pm${num(std, d)}}}"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _img(
    ax: plt.Axes,
    field: np.ndarray,
    extent: list[float],
    cmap: str,
    vmin: float,
    vmax: float,
) -> Any:
    im = ax.imshow(
        field,
        origin="lower",
        cmap=plt.get_cmap(cmap).with_extremes(bad=style.BUILDING_COLOR),
        vmin=vmin,
        vmax=vmax,
        extent=extent,
        interpolation="nearest",
    )
    style.field_axes(ax)
    return im


def _end_ticks(cb: Any, lo: float, hi: float) -> None:
    """Colour-bar ticks at both ends and the middle."""
    cb.set_ticks([lo, 0.5 * (lo + hi), hi])
    cb.set_ticklabels(
        [
            num(t, 1 if hi < 2 else 0, tex=False).replace("-", "−")
            for t in (lo, 0.5 * (lo + hi), hi)
        ]
    )


def plot_maps(
    r: dict,
    ds: xr.Dataset,
    heights: list[float],
    label: str,
    path: pathlib.Path,
    exaggeration: float = 2.0,
) -> dict[str, float]:
    """Ensemble mean / std of |U|: uDALES, generator, generator - uDALES at
    `heights` and in the x-z plane (vertically exaggerated by
    `exaggeration`). Returns the plotted limits and the exaggeration."""
    sp = ds["plane_h"].sel(var="speed")
    lev = [int(np.argmin(np.abs(ds["height"].values - h))) for h in heights]
    x, y, z = ds["x"].values, ds["y"].values, ds["z"].values
    dx = float(x[1] - x[0])
    lx, ly = len(x) * dx, len(y) * dx
    zmax = 80.0
    kz = int(np.searchsorted(z, zmax))
    xz = ds["plane_xz"].sel(var="speed")[..., :kz, :]
    vmax, dmax = {}, {}
    for st in ("mean", "std"):
        both = np.concatenate(
            [
                np.concatenate(
                    [
                        sp.sel(source=s, stat=st).values[lev].ravel(),
                        xz.sel(source=s, stat=st).values.ravel(),
                    ]
                )
                for s in ("real", "generated")
            ]
        )
        vmax[st] = nice_ceil(float(np.nanmax(both)))
        diff = np.concatenate(
            [
                (sp.sel(source="generated", stat=st) - sp.sel(source="real", stat=st))
                .values[lev]
                .ravel(),
                (
                    xz.sel(source="generated", stat=st) - xz.sel(source="real", stat=st)
                ).values.ravel(),
            ]
        )
        dmax[st] = nice_ceil(float(np.nanpercentile(np.abs(diff), 99.5)))
    col_w = 0.98
    map_h = col_w * ly / lx
    xz_w = 3 * col_w + 0.1
    xz_h = xz_w * exaggeration * (kz * dx) / lx
    n = len(lev)
    fig = plt.figure(figsize=(style.TEXT_WIDTH, n * map_h + 3 * xz_h + 1.45))
    gs = fig.add_gridspec(
        n + 4,
        7,
        height_ratios=[map_h] * n + [xz_h, xz_h, xz_h, 0.07],
        width_ratios=[1, 1, 1, 0.1, 1, 1, 1],
        hspace=0.32,
        wspace=0.05,
        left=0.045,
        right=0.995,
        top=0.93,
        bottom=0.075,
    )
    titles = ("uDALES", "Generator", r"Generator $-$ uDALES")
    cmaps = {"mean": style.CMAP_SPEED, "std": CMAP_STD}
    ims: dict = {}
    first = None
    letters = iter("abcdef")
    for half, stat in enumerate(("mean", "std")):
        c0 = 0 if half == 0 else 4
        for row, k in enumerate(lev):
            fl = ds["fluid_h"].values[k]
            real = np.where(fl, sp.sel(source="real", stat=stat).values[k], np.nan)
            gen = np.where(fl, sp.sel(source="generated", stat=stat).values[k], np.nan)
            for j, (f, cm, lo, hi) in enumerate(
                (
                    (real, cmaps[stat], 0, vmax[stat]),
                    (gen, cmaps[stat], 0, vmax[stat]),
                    (gen - real, style.CMAP_SIGNED, -dmax[stat], dmax[stat]),
                )
            ):
                ax = fig.add_subplot(gs[row, c0 + j])
                ims[(stat, j)] = _img(ax, f, [0, lx, 0, ly], cm, lo, hi)
                if row == 0:
                    ax.set_title(titles[j], fontsize=7, pad=2)
                if j == 0:
                    style.panel_label(ax, next(letters))
                    if half == 0:
                        ax.text(
                            -0.05,
                            0.5,
                            f"$z = {ds['height'].values[k]:g}$ m",
                            transform=ax.transAxes,
                            rotation=90,
                            ha="right",
                            va="center",
                        )
                if first is None:
                    first = ax
        flz = ds["fluid_xz"].values[:kz]
        real = np.where(flz, xz.sel(source="real", stat=stat).values, np.nan)
        gen = np.where(flz, xz.sel(source="generated", stat=stat).values, np.nan)
        for j, (f, cm, lo, hi) in enumerate(
            (
                (real, cmaps[stat], 0, vmax[stat]),
                (gen, cmaps[stat], 0, vmax[stat]),
                (gen - real, style.CMAP_SIGNED, -dmax[stat], dmax[stat]),
            )
        ):
            ax = fig.add_subplot(gs[n + j, c0 : c0 + 3])
            _img(ax, f, [0, lx, 0, kz * dx], cm, lo, hi)
            ax.set_aspect(exaggeration)
            ax.set_title(
                f"{titles[j]}, $x$–$z$ plane at $y = {ds.attrs['y_xz_m']:.0f}$ m",
                fontsize=6.5,
                pad=1.5,
                loc="left",
            )
            if j == 0:
                style.panel_label(ax, next(letters))
        fig.text(
            0.045 + half * 0.5 + 0.23,
            0.99,
            ("ensemble mean of " if stat == "mean" else "ensemble std of ")
            + VAR_LABEL["speed"],
            ha="center",
            va="top",
            fontsize=8,
        )
        for j, lab in (
            (0, f"{stat} of " + VAR_LABEL["speed"] + " (m/s)"),
            (2, "difference (m/s)"),
        ):
            cax = fig.add_subplot(
                gs[n + 3, c0 + 2] if j == 2 else gs[n + 3, c0 : c0 + 2]
            )
            pos = cax.get_position()
            cax.set_position(
                [pos.x0 + 0.08 * pos.width, pos.y0, 0.84 * pos.width, pos.height]
            )
            cb = colorbar(
                fig,
                ims[(stat, j)],
                cax,
                lab,
                orientation="horizontal",
                extend="both" if j == 2 else "neither",
            )
            lo, hi = (-dmax[stat], dmax[stat]) if j == 2 else (0, vmax[stat])
            _end_ticks(cb, lo, hi)
    scale_bar(first, 100.0)
    inflow_arrow(first, inflow(r)[1])
    style.save(fig, path)
    return {
        "vertical_exaggeration": exaggeration,
        "mean_vmax": vmax["mean"],
        "std_vmax": vmax["std"],
        "mean_dmax": dmax["mean"],
        "std_dmax": dmax["std"],
        "xz_top_m": kz * dx,
    }


def _rank_density(counts: np.ndarray) -> np.ndarray:
    return counts / (counts.sum(axis=-1, keepdims=True) / counts.shape[-1])


def reliability(counts: np.ndarray) -> float:
    p = counts / counts.sum()
    return float(np.abs(p - 1.0 / len(p)).sum())


def plot_turbulence(res: list[dict], dss: list[xr.Dataset], path: pathlib.Path) -> None:
    """(a) RMSE of the ensemble mean vs ensemble size, (b) rho_TKE(z) per
    geometry, (c) rank histogram of |U| summed over the geometries, (d)
    integral lengths."""
    fig, axes = plt.subplots(
        1,
        4,
        figsize=(style.TEXT_WIDTH, 1.85),
        gridspec_kw=dict(width_ratios=[1.1, 0.9, 1.1, 1.0]),
    )
    # (a) convergence
    ax = axes[0]
    sizes = sorted(int(m) for m in res[0]["convergence"]["real"])
    for s in ("real", "generated"):
        vals = np.array(
            [
                [r["convergence"][s][str(m)]["mean_rmse_uvw"]["mean"] for m in sizes]
                for r in res
            ]
        )
        ax.plot(sizes, vals.mean(axis=0), marker="o", ms=2.3, **LINE[s])
        ax.fill_between(
            sizes,
            vals.min(axis=0),
            vals.max(axis=0),
            color=LINE[s]["color"],
            alpha=0.12,
            lw=0,
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(m) for m in sizes])
    ax.set_yticks([0.2, 0.3, 0.5, 0.8])
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("ensemble size $m$")
    ax.set_ylabel(r"RMSE$_\mu$ (m/s)", labelpad=1)
    # (b) rho_TKE profiles
    ax = axes[1]
    z = dss[0]["z"].values
    top = z <= 100.0
    curves = []
    for r, d in zip(res, dss):
        ratio = (
            d["profile_tke"].sel(source="generated")
            / d["profile_tke"].sel(source="real")
        ).values
        curves.append(ratio)
        ax.plot(
            ratio[top],
            z[top],
            color=C["generated"],
            lw=0.45,
            alpha=0.7,
            ls="-" if r["seen_in_training"] else (0, (2, 1.2)),
        )
    ax.plot(np.nanmean(curves, axis=0)[top], z[top], color=C["generated"], lw=1.4)
    ax.axvline(1.0, color=C["real"], lw=0.7, zorder=0)
    ax.set_xlim(0.4, 1.4)
    ax.set_ylim(0, 100)
    ax.set_xticks([0.5, 1.0])
    ax.set_xlabel(r"$\rho_{\mathrm{TKE}}(z)$")
    ax.set_ylabel("$z$ (m)", labelpad=1)
    # (c) rank histogram of |U|
    ax = axes[2]
    xb = np.arange(dss[0].sizes["bin"])
    edge = np.r_[xb - 0.5, xb[-1] + 0.5]
    counts = {
        s: sum(d["rank_all"].sel(source=s, var="speed").values for d in dss)
        for s in ("real", "generated", "ae_recon")
    }
    dens = {s: _rank_density(c) for s, c in counts.items()}
    ax.bar(xb, dens["generated"], 0.8, color=C["generated"], alpha=0.85, lw=0)
    ax.step(
        edge,
        np.r_[dens["real"], dens["real"][-1]],
        where="post",
        color=C["real"],
        lw=0.9,
    )
    ax.step(
        edge,
        np.r_[dens["ae_recon"], dens["ae_recon"][-1]],
        where="post",
        color=C["ae_recon"],
        lw=0.9,
        ls=(0, (3, 1.2)),
    )
    ax.text(
        0.5,
        0.98,
        f"RI {num(reliability(counts['generated']), 2, tex=False)}",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=6.5,
    )
    ax.set_xticks(xb)
    ax.set_xticklabels([str(b + 1) for b in xb])
    ax.set_xlabel(r"rank bin of $|\mathbf{u}|$")
    ax.set_ylabel("density (1 = flat)", labelpad=1)
    ax.set_ylim(0, 1.65)
    # (d) integral lengths
    ax = axes[3]
    lev = dss[0]["corr_level"].values
    show = [lev[0], lev[min(2, len(lev) - 1)]]
    for comp in ("u", "v", "w"):
        for dr, mk in (("x", "o"), ("y", "s")):
            for h in show:
                lr = [
                    float(
                        d["integral_length"].sel(
                            source="real", comp=comp, corr_level=h, direction=dr
                        )
                    )
                    for d in dss
                ]
                lg = [
                    float(
                        d["integral_length"].sel(
                            source="generated", comp=comp, corr_level=h, direction=dr
                        )
                    )
                    for d in dss
                ]
                ax.scatter(
                    lr,
                    lg,
                    s=5,
                    marker=mk,
                    facecolor="none",
                    edgecolor=C["generated"],
                    lw=0.5,
                    alpha=0.8,
                )
    hi = 60.0
    ax.plot([0, hi], [0, hi], color="#888888", lw=0.5, zorder=0)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xticks([0, 25, 50])
    ax.set_yticks([0, 25, 50])
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\ell_{\mathrm{ref}}$ (m)")
    ax.set_ylabel(r"$\ell_{\mathrm{gen}}$ (m)", labelpad=2)
    ax.legend(
        handles=[
            Line2D(
                [],
                [],
                ls="",
                marker=m,
                ms=3,
                mfc="none",
                mec=C["generated"],
                label=f"along ${d}$",
            )
            for m, d in (("o", "x"), ("s", "y"))
        ],
        loc="lower right",
        handletextpad=0.1,
        borderaxespad=0.1,
    )
    fig.legend(
        handles=[
            Line2D([], [], **LINE["real"], label="uDALES (c: leave one out)"),
            Line2D([], [], **LINE["generated"], label="Generator"),
            Line2D([], [], **LINE["ae_recon"], label="Autoencoder"),
            Line2D([], [], color=C["generated"], lw=0.5, label="seen layout"),
            Line2D(
                [],
                [],
                color=C["generated"],
                lw=0.5,
                ls=(0, (2, 1.2)),
                label="unseen layout",
            ),
            Line2D([], [], color=C["generated"], lw=1.4, label="mean of geometries"),
        ],
        loc="upper center",
        ncol=6,
        bbox_to_anchor=(0.5, 1.08),
        columnspacing=1.0,
    )
    for i, a in enumerate(axes):
        style.panel_label(a, "abcd"[i])
    fig.tight_layout(w_pad=0.9)
    style.save(fig, path)


def band_reliability(dss: list[xr.Dataset]) -> dict[str, float]:
    """RI of |U| (generator) per height band and wall-distance bin, counts
    summed over the geometries (for the caption of fm_ens_turbulence)."""
    out = {
        "all": reliability(
            sum(d["rank_all"].sel(source="generated", var="speed").values for d in dss)
        )
    }
    for var, dim in (("rank_band", "band"), ("rank_wall", "wall_bin")):
        for b in dss[0][dim].values:
            c = sum(
                d[var].sel({"source": "generated", "var": "speed", dim: b}).values
                for d in dss
            )
            out[f"{dim}:{b}"] = reliability(c)
    return out


def plot_conditioning(
    res: list[dict], dss: list[xr.Dataset], cond: list[xr.Dataset], path: pathlib.Path
) -> None:
    """Bulk speed and direction vs the inflow (constant-history sweeps)."""
    fig, axes = plt.subplots(1, 4, figsize=(style.TEXT_WIDTH, 1.65))
    names = dict(zip([r["sample"] for r in res], labels_of(res)))
    for b, band in enumerate(("above", "pedestrian")):
        ax_s, ax_a = axes[2 * b], axes[2 * b + 1]
        for i, c in enumerate(cond):
            mk, fill = GEN_MARKERS[i % len(GEN_MARKERS)], i == 0
            sel = c["sweep"].values == "speed"
            sp = c["bulk_speed"].sel(band_bulk=band).values[sel]
            ax_s.errorbar(
                c["speed_in"].values[sel],
                sp.mean(axis=1),
                yerr=sp.std(axis=1),
                color=C["generated"],
                marker=mk,
                ms=2.5,
                lw=0.8,
                capsize=1.2,
                elinewidth=0.5,
                mfc=C["generated"] if fill else "white",
            )
            sel = c["sweep"].values == "angle"
            dr = c["bulk_direction"].sel(band_bulk=band).values[sel]
            ax_a.errorbar(
                c["angle_in"].values[sel],
                dr.mean(axis=1),
                yerr=dr.std(axis=1),
                color=C["generated"],
                marker=mk,
                ms=2.5,
                lw=0.8,
                capsize=1.2,
                elinewidth=0.5,
                mfc=C["generated"] if fill else "white",
            )
            d = next(
                x for x, r in zip(dss, res) if r["sample"] == int(c.attrs["sample"])
            )
            for ax, var, xin in (
                (ax_s, "bulk_speed", c.attrs["speed_ref"]),
                (ax_a, "bulk_direction", c.attrs["angle_ref"]),
            ):
                v = d[var].sel(source="real", band_bulk=band).values
                v = v[np.isfinite(v)]
                ax.errorbar(
                    [xin],
                    [v.mean()],
                    yerr=[v.std()],
                    color=C["real"],
                    marker=mk,
                    ms=3.2,
                    mfc=C["real"] if fill else "white",
                    capsize=1.2,
                    elinewidth=0.5,
                    zorder=6,
                    ls="",
                )
        ax_a.plot([-45, 45], [-45, 45], color="#888888", lw=0.5, zorder=0)
        if band == "above":
            ax_s.plot([5, 10], [5, 10], color="#888888", lw=0.5, zorder=0)
        ax_s.set_xlabel(r"$U_\mathrm{in}$ (m/s)")
        ax_a.set_xlabel(r"$\varphi_\mathrm{in}$ (°)")
        ax_s.set_ylabel(r"mean $|\mathbf{u}|$ (m/s)", labelpad=1)
        ax_a.set_ylabel("mean direction (°)", labelpad=1)
        where = "$z$ = 60–100 m" if band == "above" else "$z = 2$ m"
        for ax in (ax_s, ax_a):
            ax.set_title(where, fontsize=7, pad=2)
        ax_a.set_xticks([-45, 0, 45])
        ax_s.set_xticks([5, 7.5, 10])
        ax_s.set_xticklabels(["5", "7.5", "10"])
    handles = []
    for i, c in enumerate(cond):
        mk, fill = GEN_MARKERS[i % len(GEN_MARKERS)], i == 0
        name = names.get(int(c.attrs["sample"]), "")
        handles.append(
            Line2D(
                [],
                [],
                color=C["generated"],
                marker=mk,
                ms=3,
                lw=0.8,
                mfc=C["generated"] if fill else "white",
                label=f"Generator, {name}",
            )
        )
        handles.append(
            Line2D(
                [],
                [],
                color=C["real"],
                marker=mk,
                ms=3,
                ls="",
                mfc=C["real"] if fill else "white",
                label=f"uDALES, {name}",
            )
        )
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        bbox_to_anchor=(0.5, 1.1),
        columnspacing=1.0,
        handletextpad=0.3,
    )
    for i, ax in enumerate(axes):
        style.panel_label(ax, "abcd"[i])
    fig.tight_layout(w_pad=0.6)
    style.save(fig, path)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

SOURCES_SUMMARY = (
    ("udales", "uDALES"),
    ("generator", "Generator"),
    ("autoencoder", "Autoencoder"),
)
# (summary key, row label, decimals, uDALES entry: None = its measured value,
# else the string; "--" where the metric is zero or undefined by construction)
SUMMARY_ROWS = (
    ("rmse_mu_half", r"RMSE$_\mu$ (m\,s$^{-1}$) $\downarrow$", 3, None),
    ("bias_mu", r"$b_\mu$ (m\,s$^{-1}$) $\downarrow$", 3, "--"),
    ("rho_tke", r"$\rho_{\mathrm{TKE}}$ ($\to$1)", 2, None),
    ("r_sigma", r"$r_\sigma$ $\uparrow$", 2, None),
    ("ssr", r"SSR ($\to$1)", 2, None),
    ("ri_speed", r"RI$_{|\mathbf{u}|}$ $\downarrow$", 2, "--"),
    ("ell_ratio", r"$\rho_\ell$ ($\to$1)", 2, "--"),
)


def summary_table(res: list[dict], summary: dict) -> str:
    n = summary["n"]["all"]
    members = sorted({r["scalars"]["real"]["n_members"] for r in res})
    draws = res[0]["scalars"]["generated"]["n_members"]
    lines = [
        "% Generator vs uDALES seed ensemble (appendix; single column, \\small).",
        "% Produced by papers/SCALES_experiments/plot_fm_ensemble.py from results/fm_ensemble/summary.json"
        " (compute_fm_ensemble.py).",
        f"% {n} test geometries, {'/'.join(map(str, members))} uDALES members, {draws} generator draws"
        f" ({res[0]['num_steps']} Euler steps); conditioning = the members' constant inflow at the first frame.",
        "% a +- b: mean +- population std across the geometries of the per-geometry values.",
        "% RMSE_mu, r_sigma: matched halves (31/32 vs 31/32 members, 8 random splits; uDALES = half vs"
        " half, the sampling floor; Autoencoder = reconstructions of half A vs uDALES half B).",
        "% b_mu = sqrt(max(RMSE_mu^2 - floor^2, 0)) per geometry. rho_TKE, SSR, RI, rho_ell:"
        " all members (uDALES rho_TKE, SSR: measured half vs half, as in tables/fm_accuracy.tex).",
        "% uDALES '--': zero or undefined by construction (b_mu, RI of the leave-one-out ranks, rho_ell).",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lccc@{}}",
        r"\toprule",
        r" & uDALES & Generator & Autoencoder \\",
        r"\midrule",
    ]
    s = summary["all"]
    for key, label, d, fixed in SUMMARY_ROWS:
        cells = []
        for src, _ in SOURCES_SUMMARY:
            if src == "udales" and fixed is not None:
                cells.append(fixed)
            elif key in s[src]:
                cells.append(pm(*s[src][key], d))
            else:
                cells.append("--")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def per_geometry_table(res: list[dict], summary: dict, single: dict) -> str:
    """Merged per-geometry table: single-sample metrics (results/fm) and the
    ensemble metrics (results/fm_ensemble)."""
    names = labels_of(res)
    by_traj = {int(t["traj"]): t for t in single["trajectories"]}
    pg = summary["per_geometry"]
    cols = (  # (getter, decimals)
        (lambda r: by_traj[r["traj"]]["scalars"]["generated"]["w1"], 3),
        (lambda r: by_traj[r["traj"]]["scalars"]["generated"]["lsd"], 2),
        (lambda r: pg[f"sample_{r['sample']:04d}"]["generator"]["bias_mu"], 3),
        (lambda r: pg[f"sample_{r['sample']:04d}"]["generator"]["rho_tke"], 2),
        (lambda r: pg[f"sample_{r['sample']:04d}"]["generator"]["ssr"], 2),
    )
    settings = single.get("settings", {})
    lines = [
        "% Generator per test geometry (appendix; full width).",
        "% Produced by papers/SCALES_experiments/plot_fm_ensemble.py from results/fm/summary.json (compute_fm.py)"
        " and results/fm_ensemble/summary.json (compute_fm_ensemble.py).",
        "% The two blocks use different inflow: single sample = 12 snapshots of the test trajectory, each conditioned"
        " on its true, fluctuating inflow history",
        f"% ({settings.get('num_noise_seeds', 4)} draws per snapshot); ensemble = 64 draws vs 63-64 uDALES"
        " seed-ensemble members at the trajectory's first frame, constant inflow.",
        "% Seen: identical STL in the training/validation split. h_max: tallest building. W1: 1-Wasserstein"
        " distance of the fluid-cell velocities (m/s); LSD: log-spectral distance (dB);",
        "% b_mu = sqrt(max(RMSE_mu^2 - floor^2, 0)), RMSE_mu: RMSE of the ensemble mean at matched halves (31/32"
        " members), floor = uDALES half vs half;",
        "% rho_TKE: summed ensemble variance ratio; SSR: spread-skill ratio."
        " Bottom rows: mean +- population std across the geometries of each group.",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lcrccccc@{}}",
        r"\toprule",
        r" & & & \multicolumn{2}{c}{Single sample} & \multicolumn{3}{c}{Ensemble} \\",
        r"\cmidrule(lr){4-5}\cmidrule(l){6-8}",
        r"Geometry & Seen & $h_{\max}$ & $W_1$ & LSD & $b_\mu$ & $\rho_{\mathrm{TKE}}$ & SSR \\",
        r" & & (m) & (m\,s$^{-1}$) & (dB) & (m\,s$^{-1}$) & & \\",
        r"\midrule",
    ]
    for r, name in zip(res, names):
        seen = r"\checkmark" if r["seen_in_training"] else "--"
        cells = [num(f(r), d) for f, d in cols]
        lines.append(
            f"{name} & {seen} & {r['heights']['max_building_height_m']:.0f} & "
            + " & ".join(cells)
            + r" \\"
        )
    lines.append(r"\midrule")
    for flag, label in ((False, "Unseen"), (True, "Seen"), (None, "All")):
        group = [r for r in res if flag is None or r["seen_in_training"] == flag]
        cells = [
            pm(
                float(np.mean([f(r) for r in group])),
                float(np.std([f(r) for r in group])),
                d,
            )
            for f, d in cols
        ]
        lines.append(f"{label} ({len(group)}) & & & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def run(cfg: DictConfig) -> None:
    style.apply_style()
    root = pathlib.Path(cfg.results_dir) / "fm_ensemble"
    figs, tables = pathlib.Path(cfg.figures_dir), pathlib.Path(cfg.tables_dir)
    res, dss, cond = read_results(root)
    if not res:
        raise FileNotFoundError(
            f"no results in {root}; run compute_fm_ensemble.py first"
        )
    summary = json.loads((root / "summary.json").read_text())
    pc = cfg.generator_ensemble.plot
    pick = [i for i, r in enumerate(res) if r["sample"] == int(pc.map_sample)]
    i_map = pick[0] if pick else 0
    info = plot_maps(
        res[i_map],
        dss[i_map],
        list(pc.map_heights_m),
        labels_of(res)[i_map],
        figs / "fm_ens_maps.pdf",
    )
    info["map_geometry"] = labels_of(res)[i_map]
    print(f"maps: {info}")
    plot_turbulence(res, dss, figs / "fm_ens_turbulence.pdf")
    info["ri_speed_bands"] = band_reliability(dss)
    print(f"RI of |U| per band: {info['ri_speed_bands']}")
    (root / "plot_info.json").write_text(json.dumps(info, indent=2))
    if cond:
        plot_conditioning(res, dss, cond, figs / "fm_ens_conditioning.pdf")
    tables.mkdir(parents=True, exist_ok=True)
    for name in STALE:
        (tables if name.endswith(".tex") else figs).joinpath(name).unlink(
            missing_ok=True
        )
    (tables / "fm_ensemble.tex").write_text(summary_table(res, summary))
    single_path = pathlib.Path(cfg.results_dir) / "fm" / "summary.json"
    if single_path.exists():
        single = json.loads(single_path.read_text())
        (tables / "fm_per_geometry.tex").write_text(
            per_geometry_table(res, summary, single)
        )
    else:
        print(f"{single_path} missing: fm_per_geometry.tex not written")
    print(f"{len(res)} geometries; figures in {figs}, tables in {tables}")


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
