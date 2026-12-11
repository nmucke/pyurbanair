"""Figures and tables of the spin-up generator results (reads only results/).

    pixi run -e dev python papers/SCALES_experiments/plot_fm.py

Reads `{results_dir}/fm/` (compute_fm.py: summary.json, pooled.nc,
slices/), `{results_dir}/ae_fields/` (the main
field figure's panels, compute_ae_fields.py / plot_ae_fields.py) and
`{results_dir}/fm_ensemble/summary.json` (the seed-ensemble block of the main
table, compute_fm_ensemble.py). Writes into `figures_dir` (PDF + PNG preview):

  ae_fm_fields_main.pdf  main (figure*): plot_ae_fields' main grid with two
                         generator draws in the slot columns (same snapshot,
                         plane and colour scale; Barcelona zero-shot)
  fm_step_sweep.pdf      appendix (column): W1, LSD and seconds per sample vs
                         velocity evaluations, Euler and Heun
  fm_profiles.pdf        appendix: per-trajectory <u>, u/v/w_rms, <u'u'> and
                         <u'w'> profiles normalised by the inflow speed (mean
                         and std across trajectories)
  fm_spectra.pdf         appendix: spectra along y per component, with
                         ratios to uDALES
  fm_samples.pdf         appendix: |u| / U_in of uDALES / autoencoder / 3
                         draws at `figures.heights_m` on the layouts
                         `figures.sample_trajectories`, and their x-z planes

and into `tables_dir` the tabulars fm_accuracy.tex (main) and fm_statistics.tex
(appendix). Earlier outputs that this script no longer makes
(STALE) are removed. "a ± b": mean ± population std across the test
trajectories of the per-trajectory values (a generated source's
per-trajectory value is the mean over its noise seeds, each scored with 12
samples like uDALES). Units: m/s.
"""

from __future__ import annotations

import json
import logging
import pathlib
from typing import Any, Sequence

import hydra
import matplotlib.pyplot as plt
import numpy as np
import style
import xarray as xr
from matplotlib import ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from omegaconf import DictConfig
from plot_ae import PHYS_COLUMNS as AE_PHYS_COLUMNS
from plot_ae import nice_ceil, trajectory_labels
from plot_ae_fields import (
    Case,
    axes_grid,
    cax_at,
    colorbar,
    crop_window,
    inflow_arrow,
    plot_main,
    show,
    speed,
)

REPO = pathlib.Path(__file__).resolve().parents[2]
C = style.SOURCE_COLORS
L = style.SOURCE_LABELS
COMPONENTS = ("u", "v", "w")
ABLATIONS = ("const_history", "shuffled_history", "mean_inflow")
ABL_LABELS = {
    "const_history": "constant history",
    "shuffled_history": "shuffled history",
    "mean_inflow": "mean inflow",
}
LINE = {
    "real": dict(color=C["real"], lw=1.0, zorder=5),
    "ae_recon": dict(color=C["ae_recon"], lw=1.0, ls=(0, (3, 1.5)), zorder=4),
    "generated": dict(color=C["generated"], lw=1.0, zorder=3),
}
# Symbols of the autoencoder tables (plot_ae.PHYS_COLUMNS), by summary key.
AE_SYMBOL = {key: header for key, header, _, _ in AE_PHYS_COLUMNS}
SPEED_NORM_LABEL = r"$|\mathbf{u}|/U_\mathrm{in}$"
# Outputs of earlier versions of this script (removed by run()).
STALE = [
    "figures:fm_main",
    "figures:fm_histograms",
    "figures:fm_diversity",
    "figures:fm_samples_1",
    "figures:fm_samples_2",
    "figures:fm_statistics",
    "figures:samples",
    "figures:fm_samples_more",
    "tables:fm_accuracy_full",
    "tables:fm_physics",
    "tables:fm_step_sweep",
    "tables:fm_per_trajectory",
    "figures:fm_conditioning",
    "figures:fm_latent",
    "figures:fm_training",
    "tables:fm_cost",
]


# ---------------------------------------------------------------------------
# Reading and formatting
# ---------------------------------------------------------------------------


def read_results(fm_dir: pathlib.Path) -> dict[str, Any]:
    """summary.json, pooled.nc and the slice files of fm/."""
    slices = {}
    for p in sorted((fm_dir / "slices").glob("*_traj_*.nc")):
        setup, _, traj = p.stem.partition("_traj_")
        slices[(setup, int(traj))] = xr.load_dataset(p)
    return {
        "summary": json.loads((fm_dir / "summary.json").read_text()),
        "pooled": xr.load_dataset(fm_dir / "pooled.nc"),
        "slices": slices,
    }


def traj_names(summary: dict) -> dict[int, str]:
    """Trajectory -> display name (plot_ae.trajectory_labels: 'KO-SE-V3 (0°)')."""
    trajs = sorted(summary["trajectories"], key=lambda t: t["traj"])
    names = trajectory_labels([t["geometry"] for t in trajs], "urbantales")
    return {t["traj"]: n for t, n in zip(trajs, names)}


def stat(summary: dict, source: str, key: str, group: str = "all") -> dict[str, float]:
    return summary["across"][group][source][key]


def shift_source(summary: dict) -> str:
    return f"real_shift{summary['settings']['reference_offset']}"


def shift_seconds(summary: dict) -> float:
    s = summary["settings"]
    return float(s["reference_offset"] * s["snapshot_dt_s"])


def group(source: str, seed: int = -1) -> str:
    return f"{source}:{seed}"


def pm(mean: float, std: float | None, dig: int) -> str:
    """'mean{\\scriptsize±std}' with `dig` decimals; the ± is dropped when the
    std rounds to zero at that precision."""
    if std is None or not np.isfinite(std):
        return f"{mean:.{dig}f}"
    if round(std, dig) > 0:
        return f"{mean:.{dig}f}{{\\scriptsize$\\pm${std:.{dig}f}}}"
    return f"{mean:.{dig}f}"


def pm_stat(s: dict[str, float], dig: int, scale: float = 1.0) -> str:
    return pm(scale * s["mean"], scale * s["std"], dig)


def log_labels(ax: plt.Axes, axis: str = "y") -> None:
    """Plain-number labels on a log axis, at 1, 2, 5 x 10^n."""
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
    a.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(ticker.NullFormatter())


def legend_handles(sources: Sequence[str] = ("real", "ae_recon", "generated")) -> list:
    return [
        Line2D(
            [], [], **{k: v for k, v in LINE[s].items() if k != "zorder"}, label=L[s]
        )
        for s in sources
    ]


# ---------------------------------------------------------------------------
# Main figure: generator draws in plot_ae_fields' slot columns
# ---------------------------------------------------------------------------


def plot_fields_combined(cfg: DictConfig, res: dict, path: pathlib.Path) -> dict:
    """plot_ae_fields.plot_main of `ae_fields/main_slots_cases.nc` with the
    slot columns filled by generator draws of the same snapshot and plane."""
    root = REPO / cfg.results_dir / "ae_fields"
    nc = xr.load_dataset(root / "main_slots_cases.nc")
    a = nc.attrs
    columns = list(np.atleast_1d(a["columns"]))
    n_rows = sum(1 for k in a if k.startswith("setup_"))
    cases, rows, labels, gens, info = [], [], [], [], []
    height = float(a["height_m"])
    for i in range(n_rows):
        setup, traj = str(a[f"setup_{i}"]), int(a[f"traj_{i}"])
        sl = res["slices"].get((setup, traj))
        if sl is None:
            raise FileNotFoundError(f"no generator slices for {setup} traj {traj}")
        if abs(float(sl.attrs["time_s"]) - float(a[f"time_s_{i}"])) > 1e-3:
            raise ValueError(
                f"{setup} {traj}: generator snapshot {sl.attrs['time_s']} s, "
                f"figure snapshot {a[f'time_s_{i}']} s"
            )
        cases.append(Case(root, setup, traj))
        c, zm = a[f"crop_{i}"], a[f"zoom_{i}"]
        row = {
            "truth": nc[f"truth_{i}"].values,
            "recon": nc[f"recon_{i}"].values,
            "fluid": nc[f"fluid_{i}"].values.astype(bool),
            "crop": (slice(int(c[0]), int(c[1])), slice(int(c[2]), int(c[3]))),
            "zoom": (slice(int(zm[0]), int(zm[1])), slice(int(zm[2]), int(zm[3]))),
            "vmax": float(a[f"vmax_{i}"]),
            "label": str(a[f"label_{i}"]),
        }
        rows.append(row)
        labels.append(row["label"])
        h = int(np.argmin(np.abs(sl["height"].values - height)))
        assert abs(sl["height"].values[h] - height) < 1e-3
        fl_g = sl["fluid_h"].values[h].astype(bool)
        assert (fl_g == row["fluid"]).all(), "generator plane and figure plane differ"
        g = speed(sl["gen_h"].values[:, :, h])
        gens.append(g)
        crop, fl = row["crop"], row["fluid"]
        info.append(
            {
                "setup": setup,
                "traj": traj,
                "time_s": float(sl.attrs["time_s"]),
                "rms_draw_minus_truth_crop": [
                    float(np.sqrt(np.mean(((gi - row["truth"])[crop])[fl[crop]] ** 2)))
                    for gi in g
                ],
                "mean_speed_crop": {
                    "uDALES": float(row["truth"][crop][fl[crop]].mean()),
                    "draws": [float(gi[crop][fl[crop]].mean()) for gi in g],
                },
                "zero_shot": setup == "barcelona",
            }
        )

    def slot(d: int) -> Any:
        def draw(ax: plt.Axes, i: int) -> None:
            case, row = cases[i], rows[i]
            show(
                ax,
                gens[i][d],
                row["fluid"],
                style.CMAP_SPEED,
                0.0,
                row["vmax"],
                case.extent(),
                case.limits(row["crop"]),
            )
            if i == 0:
                ax.set_title(f"draw {d + 1}", pad=2, fontsize=7)

        return draw

    crop_err = [
        ((r["recon"] - r["truth"])[r["crop"]])[r["fluid"][r["crop"]]] for r in rows
    ]
    slots = [c for c in columns if c.startswith("slot_")]
    zm_m = float(a["zoom_size_m"])
    plot_main(
        cases,
        rows,
        labels,
        float(a["emax"]),
        path,
        columns=columns,
        panel_h=float(a["panel_h_in"]),
        crop_aspect=float(a["crop_aspect"]),
        zoom_m=zm_m,
        extra={s: slot(j) for j, s in enumerate(slots)},
        group_titles={
            "crop": "",
            "zoom": f"zoom ({zm_m:g} m $\\times$ {zm_m:g} m)",
            "extra": "Generator (unpaired samples)",
        },
        notes={
            (i, "error"): f"RMSE {float(np.sqrt(np.mean(e**2))):.2f} m/s"
            for i, e in enumerate(crop_err)
        },
    )
    return {"rows": info}


# ---------------------------------------------------------------------------
# Appendix figures
# ---------------------------------------------------------------------------


SWEEP_STYLE = {
    "euler": dict(color=C["generated"], marker="o", ls="-"),
    "heun": dict(color=style.FM_HEUN_COLOR, marker="s", ls=(0, (3, 1.2))),
}


def plot_step_sweep(res: dict, path: pathlib.Path) -> None:
    """Metrics (mean over trajectories; bars: std across trajectories of the
    paired difference to Euler with the main step count) and seconds per
    sample vs velocity evaluations, Euler and Heun; AE and floor lines."""
    s = res["summary"]
    a = s["across"]["all"]
    st = s["settings"]
    base = f"{st['sampler']}{st['num_steps']}"
    trajs = s["trajectories"]
    timing = s.get("timing") or {}
    trows = {(r["sampler"], r["num_steps"]): r for r in timing.get("rows", [])}
    ref = shift_source(s)
    panels = (
        ("w1", "$W_1$ (m/s)"),
        ("lsd", "LSD (dB)"),
        ("seconds", "seconds per sample"),
    )
    fig, axes = plt.subplots(1, len(panels), figsize=(style.COLUMN_WIDTH, 1.55))
    for ax, (key, lab) in zip(axes, panels):
        for how, ks in st["sweep"].items():
            nfe = [k * (2 if how == "heun" else 1) for k in ks]
            if key == "seconds":
                y = [
                    trows.get((how, k), {}).get("seconds_per_sample", np.nan)
                    for k in ks
                ]
                ax.plot(nfe, y, ms=2.5, lw=0.9, **SWEEP_STYLE[how])
                continue
            y = [a[f"{how}{k}"][key]["mean"] for k in ks]
            e = [
                np.std(
                    [
                        t["scalars"][f"{how}{k}"][key] - t["scalars"][base][key]
                        for t in trajs
                    ]
                )
                for k in ks
            ]
            ax.errorbar(
                nfe,
                y,
                yerr=e,
                ms=2.5,
                lw=0.9,
                capsize=1.2,
                elinewidth=0.5,
                **SWEEP_STYLE[how],
            )
        if key == "seconds":
            if "ae_seconds" in timing:
                ax.axhline(timing["ae_seconds"], color=C["ae_recon"], ls="--", lw=0.8)
            ax.set_ylim(bottom=0)
        else:
            ax.axhline(a["ae_recon"][key]["mean"], color=C["ae_recon"], ls="--", lw=0.8)
            ax.axhline(a[ref][key]["mean"], color=C["real"], ls=":", lw=0.9)
            ax.set_yscale("log")
            log_labels(ax)
        ax.set_xscale("log")
        ax.set_xlim(0.7, 150)
        ax.set_xlabel("velocity evals", labelpad=1)
        ax.set_ylabel(lab, labelpad=1)
        ax.set_xticks([1, 10, 100])
        ax.set_xticklabels(["1", "10", "100"])
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.tick_params(pad=1.5)
    for i, ax in enumerate(axes):
        style.panel_label(ax, "abc"[i])
    handles = [
        Line2D([], [], ms=2.5, lw=0.9, label="Euler", **SWEEP_STYLE["euler"]),
        Line2D([], [], ms=2.5, lw=0.9, label="Heun", **SWEEP_STYLE["heun"]),
        Line2D(
            [],
            [],
            color=C["ae_recon"],
            ls="--",
            lw=0.8,
            label="Autoencoder (c: encode + decode)",
        ),
        Line2D(
            [],
            [],
            color=C["real"],
            ls=":",
            lw=0.9,
            label=f"uDALES $+{shift_seconds(s):g}$ s",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        borderaxespad=0,
        columnspacing=1.0,
        handlelength=1.8,
    )
    fig.subplots_adjust(wspace=0.75, left=0.11, right=0.99, bottom=0.24, top=0.93)
    style.save(fig, path)


def traj_band(
    ax: plt.Axes,
    p: xr.Dataset,
    var: str,
    src: str,
    sel: dict,
    z: np.ndarray,
    band: bool,
    **kw: Any,
) -> None:
    """Mean across trajectories of a per-trajectory normalised profile; with
    `band`, shaded ± the std across trajectories of the paired difference to
    uDALES (so only how the source departs from uDALES, not the spread of the
    layouts themselves, sets the width)."""
    v = p[var].sel(group=group(src), **sel).values  # (traj, z)
    m = np.nanmean(v, axis=0)
    if band:
        sd = np.nanstd(v - p[var].sel(group=group("real"), **sel).values, axis=0)
        ax.fill_betweenx(z, m - sd, m + sd, color=kw["color"], alpha=0.25, lw=0)
    ax.plot(m, z, **kw)


def plot_profiles(res: dict, path: pathlib.Path) -> None:
    """<u>/U_in, u_c,rms/U_in, <u'u'>/U_in^2 and <u'w'>/U_in^2 per trajectory,
    averaged over the trajectories (generator shaded ± the std across
    trajectories of its paired difference to uDALES)."""
    p = res["pooled"]
    z = p["z"].values
    stress = r"$\langle {0}^{{\prime}}{1}^{{\prime}}\rangle/U_\mathrm{{in}}^2$"
    specs = (
        [("traj_mean", {"component": "u"}, r"$\langle u\rangle/U_\mathrm{in}$")]
        + [
            ("traj_rms", {"component": c}, rf"${c}_\mathrm{{rms}}/U_\mathrm{{in}}$")
            for c in COMPONENTS
        ]
        + [("traj_stress", {"pair": pr}, stress.format(*pr)) for pr in ("uu", "uw")]
    )
    fig, axes = plt.subplots(2, 3, figsize=(style.TEXT_WIDTH, 3.0))
    for i, (ax, (var, sel, xl)) in enumerate(zip(axes.flat, specs)):
        for src in ("real", "ae_recon", "generated"):
            traj_band(
                ax,
                p,
                var,
                src,
                sel,
                z,
                band=src == "generated",
                **{k: v for k, v in LINE[src].items()},
            )
        ax.set_xlabel(xl, labelpad=1)
        ax.set_ylim(0, 128)
        ax.set_yticks([0, 32, 64, 96, 128])
        if i % 3:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("$z$ (m)", labelpad=1)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(4))
        ax.tick_params(pad=1.5)
        ax.minorticks_off()
        style.panel_label(ax, "abcdef"[i])
    handles = legend_handles() + [
        Patch(
            color=C["generated"],
            alpha=0.25,
            lw=0,
            label="± std of the paired difference",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        borderaxespad=0,
    )
    fig.subplots_adjust(
        hspace=0.5, wspace=0.12, left=0.07, right=0.98, bottom=0.11, top=0.95
    )
    style.save(fig, path)


def plot_spectra(
    res: dict, path: pathlib.Path, band: str = "above", direction: str = "y"
) -> None:
    """Spectra along `direction` per component on the `band` levels (mean
    over trajectories on the smallest domain's wavenumbers) and their ratios
    to uDALES."""
    p = res["pooled"]
    fig = plt.figure(figsize=(style.TEXT_WIDTH, 2.2))
    gs = fig.add_gridspec(
        2,
        3,
        height_ratios=[1.4, 0.8],
        hspace=0.12,
        wspace=0.42,
        left=0.08,
        right=0.99,
        bottom=0.15,
        top=0.9,
    )
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(3)] for r in (0, 1)])
    var = f"spec_{direction}_{band}"
    k = p[f"k_{direction}_{band}"].values
    real = p[var].sel(group=group("real")).values
    for c, comp in enumerate(COMPONENTS):
        ax, axr = axes[0, c], axes[1, c]
        for src in ("real", "ae_recon", "generated"):
            e = p[var].sel(group=group(src)).values[c]
            ax.loglog(k, e, **LINE[src])
            if src != "real":
                axr.loglog(k, e / real[c], **LINE[src])
        axr.axhline(1.0, color=C["real"], lw=0.5)
        ax.set_xlim(k[0], k[-1])
        axr.set_xlim(k[0], k[-1])
        ax.set_xticklabels([])
        ax.set_ylabel(rf"$E_{{{comp}}}(k_{direction})$ (m$^3$/s$^2$)", labelpad=1)
        axr.set_ylabel("ratio", labelpad=1)
        axr.set_xlabel(rf"$k_{direction}$ (rad/m)", labelpad=1)
        for a in (ax, axr):
            a.minorticks_off()
            a.tick_params(pad=1.5)
        style.panel_label(ax, "abc"[c])
    # Log ratio axis per panel: 0.25-4, widened to powers of 2 where a curve
    # leaves that range (v near the Nyquist wavenumber).
    for axr in axes[1]:
        r = np.concatenate(
            [np.asarray(ln.get_ydata(), float) for ln in axr.get_lines()]
        )
        r = r[np.isfinite(r)]
        r = r[r > 0]
        lo = 2.0 ** np.floor(np.log2(min(0.25, r.min() / 1.1)))
        hi = 2.0 ** np.ceil(np.log2(max(4.0, r.max() * 1.1)))
        ticks = list(2.0 ** np.arange(np.log2(lo), np.log2(hi) + 1))
        ticks = ticks[:: int(np.ceil(len(ticks) / 5))]
        axr.set_ylim(lo, hi)
        axr.set_yticks(ticks)
        axr.set_yticklabels([f"{t:g}" for t in ticks])
    fig.legend(
        handles=legend_handles(),
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        borderaxespad=0,
    )
    style.save(fig, path)


def square_crop(fluid: np.ndarray) -> tuple[slice, slice]:
    n = min(fluid.shape)
    return crop_window(fluid, (n, n))


def plot_samples(
    res: dict,
    trajs: Sequence[int],
    heights: Sequence[float],
    vertical: Sequence[int],
    path: pathlib.Path,
    exaggeration: float = 2.0,
) -> None:
    """|u| / U_in (U_in: the snapshot's inflow speed) at each height (column
    blocks) for `trajs` (rows): uDALES, autoencoder and three unpaired draws
    on a square window; below, x-z planes through the tallest building of
    `vertical` with `exaggeration` x vertical stretch. One colour scale per
    height block and one for the planes."""
    s = res["summary"]
    seen = {t["geometry"] for t in s["trajectories"] if t["seen_in_training"]}
    names = traj_names(s)
    sl = {t: res["slices"][("realistic", t)] for t in set(trajs) | set(vertical)}
    cols = ("uDALES", "Autoencoder", "draw 1", "draw 2", "draw 3")
    n_c = len(cols)
    lab_w, gap, bgap = 0.27, 0.025, 0.12
    pw = (
        style.TEXT_WIDTH
        - lab_w
        - 0.02
        - bgap * (len(heights) - 1)
        - gap * (n_c - 1) * len(heights)
    ) / (n_c * len(heights))
    half, zmax = 50, 20  # cells: 400 m in x, 80 m in z
    vw = (style.TEXT_WIDTH - lab_w - 0.02 - gap * (n_c - 1)) / n_c
    vh = vw * exaggeration * (zmax * 4.0) / (2 * half * 4.0)
    top = 0.42
    y_cb = top + len(trajs) * (pw + gap) + 0.04
    y_v = y_cb + 0.72
    height = y_v + len(vertical) * (vh + 0.05) + 0.42
    fig = plt.figure(figsize=(style.TEXT_WIDTH, height))
    widths, wgap = [], []
    for b in range(len(heights)):
        for j in range(n_c):
            widths.append(pw)
            wgap.append(lab_w if (b == 0 and j == 0) else (bgap if j == 0 else gap))
    grid = axes_grid(
        fig, 0.0, top, widths, [pw] * len(trajs), wgap, [0.0] + [gap] * (len(trajs) - 1)
    )
    W = fig.get_figwidth()

    def header(x0: float, x1: float, y_in: float, text: str) -> None:
        yy = 1 - y_in / height
        fig.add_artist(
            plt.Line2D(
                [x0, x1], [yy, yy], transform=fig.transFigure, color="#555555", lw=0.5
            )
        )
        fig.text(
            (x0 + x1) / 2,
            yy + 0.01 / height,
            text,
            ha="center",
            va="bottom",
            fontsize=7,
        )

    for b, hgt in enumerate(heights):
        fields = {}
        for t in trajs:
            d = sl[t]
            u_in = float(d.attrs["inflow_speed"])
            h = int(np.argmin(np.abs(d["height"].values - hgt)))
            fl = d["fluid_h"].values[h].astype(bool)
            win = square_crop(d["fluid_h"].values[0].astype(bool))
            fields[t] = (
                fl[win],
                [
                    speed(d["real_h"].values[:, h])[win] / u_in,
                    speed(d["ae_h"].values[:, h])[win] / u_in,
                ]
                + [speed(d["gen_h"].values[k, :, h])[win] / u_in for k in range(3)],
            )
        vmax = nice_ceil(
            np.percentile(
                np.concatenate([f[1][0][f[0]] for f in fields.values()]), 99.5
            )
        )
        for r, t in enumerate(trajs):
            fl, fs = fields[t]
            for j, f in enumerate(fs):
                ax = grid[r][b * n_c + j]
                im = show(ax, f, fl, style.CMAP_SPEED, 0.0, vmax)
                if r == 0:
                    ax.set_title(cols[j], pad=2, fontsize=7)
            if b == 0:
                g = sl[t].attrs["geometry"]
                ax0 = grid[r][0]
                ax0.text(
                    -0.05,
                    0.5,
                    f"{names[t]}\n({'seen' if g in seen else 'unseen'})",
                    transform=ax0.transAxes,
                    rotation=90,
                    ha="right",
                    va="center",
                    fontsize=6.2,
                    linespacing=1.0,
                )
                inflow_arrow(ax0, float(sl[t].attrs["inflow_angle_deg"]), 0.14)
        x0 = grid[0][b * n_c].get_position().x0
        x1 = grid[0][b * n_c + n_c - 1].get_position().x1
        header(x0, x1, 0.12, f"$z$ = {hgt:g} m")
        g0 = grid[0][b * n_c + 2].get_position().x0
        header(g0, x1, 0.25, "Generator (unpaired samples)")
        cax = cax_at(fig, x0 * W + 0.3 * (x1 - x0) * W, y_cb, 0.4 * (x1 - x0) * W, 0.06)
        colorbar(fig, im, cax, SPEED_NORM_LABEL, orientation="horizontal")
    vgrid = axes_grid(
        fig,
        0.0,
        y_v,
        [vw] * n_c,
        [vh] * len(vertical),
        [lab_w] + [gap] * (n_c - 1),
        [0.0] + [0.05] * (len(vertical) - 1),
    )
    vals = []
    for t in vertical:
        d = sl[t]
        u_in = float(d.attrs["inflow_speed"])
        xb = int(np.argmin(np.abs(d["x"].values - float(d.attrs["x_tallest_m"]))))
        xs = slice(max(0, xb - half), min(d["x"].size, xb + half))
        fl = d["fluid_xz"].values[:zmax, xs].astype(bool)
        fs = [
            speed(d["real_xz"].values[:, :zmax, xs]) / u_in,
            speed(d["ae_xz"].values[:, :zmax, xs]) / u_in,
        ] + [speed(d["gen_xz"].values[k, :, :zmax, xs]) / u_in for k in range(3)]
        vals.append((t, d, fl, fs))
    vmax = nice_ceil(np.percentile(np.concatenate([v[3][0][v[2]] for v in vals]), 99.5))
    for r, (t, d, fl, fs) in enumerate(vals):
        for j, f in enumerate(fs):
            ax = vgrid[r][j]
            im = show(ax, f, fl, style.CMAP_SPEED, 0.0, vmax)
            ax.set_aspect("auto")
            if r == 0:
                ax.set_title(cols[j], pad=2, fontsize=7)
        vgrid[r][0].text(
            -0.05,
            0.5,
            names[t],
            transform=vgrid[r][0].transAxes,
            rotation=90,
            ha="right",
            va="center",
            fontsize=6.0,
        )
    header(
        vgrid[0][0].get_position().x0,
        vgrid[0][-1].get_position().x1,
        y_v - 0.2,
        f"x-z planes through the tallest building ($z \\leq$ 80 m, 400 m in $x$, "
        f"vertical exaggeration {exaggeration:g}$\\times$)",
    )
    cax = cax_at(
        fig, lab_w + 1.5 * vw, y_v + len(vertical) * (vh + 0.05) + 0.06, 2 * vw, 0.06
    )
    colorbar(fig, im, cax, SPEED_NORM_LABEL, orientation="horizontal")
    style.save(fig, path)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def header(s: dict, what: str) -> list[str]:
    st = s["settings"]
    n = s["num_trajectories"]["all"]
    return [
        f"% {what}",
        "% Produced by papers/SCALES_experiments/plot_fm.py from results/fm (compute_fm.py).",
        f"% UrbanTALES test: {n} trajectories x {st['snapshots_per_trajectory']} snapshots; generator: "
        f"{st['num_noise_seeds']} draws per snapshot ({st['sampler']}, {st['num_steps']} steps), scored per seed "
        "(12 samples, like uDALES) and averaged over the seeds.",
        "% a +- b: mean +- population std across trajectories of the per-trajectory values. Units m/s.",
    ]


def paired(s: dict, a: str, b: str, key: str) -> tuple[float, float]:
    """Mean and std across trajectories of the per-trajectory difference a - b."""
    d = [t["scalars"][a][key] - t["scalars"][b][key] for t in s["trajectories"]]
    return float(np.mean(d)), float(np.std(d))


# (summary key, row label, decimals) of the test-trajectory block.
MAIN_ROWS = [
    ("w1", r"$W_1$ (m\,s$^{-1}$)$\downarrow$", 3),
    ("lsd", r"LSD (dB)$\downarrow$", 2),
    ("div_ratio", AE_SYMBOL.get("div_ratio", r"$\rho_{\nabla\cdot}\to1$"), 2),
]
# (ensemble summary key, row label, decimals) of the seed-ensemble block.
ENSEMBLE_ROWS = [
    ("rmse_mu_half", r"RMSE of mean (m\,s$^{-1}$)$\downarrow$", 3),
    ("rho_tke", r"$\rho_{\mathrm{TKE}}\to1$", 2),
    ("ssr", r"SSR$\to1$", 2),
]


def accuracy_table(s: dict, ens: dict | None) -> str:
    """Main tabular, transposed: metrics as rows; columns uDALES floor and
    generator; blocks: test trajectories, seed ensemble."""
    ref = shift_source(s)
    st = s["settings"]
    n_snap = s["num_trajectories"]["all"] * st["snapshots_per_trajectory"]
    u = s["across"].get("unseen", {})
    lines = header(
        s, "Generator accuracy (main text), transposed: metrics as rows."
    ) + [
        f"% Test-trajectory block: uDALES column = the same snapshots {shift_seconds(s):g} s later (sampling floor).",
        "% W1: 1-Wasserstein distance of the fluid-cell values, mean over u, v, w; LSD: log-spectral distance of the",
        "% u+v+w spectra along x and y above the canopy (mean of both); rho_div: RMS divergence over uDALES' (interior",
        "% cells, central differences).",
        "% Seed-ensemble block: from results/fm_ensemble/summary.json (compute_fm_ensemble.py; 64 uDALES members vs",
        "% 64 draws per geometry; uDALES column: the measured uDALES half-vs-half value of that metric, as in",
        "% tables/fm_ensemble.tex).",
    ]
    if u:
        lines.append(
            f"% Unseen layouts only ({s['num_trajectories']['unseen']} trajectories), generator: "
            + ", ".join(
                f"{k} {u['generated'][k]['mean']:.3f} +- {u['generated'][k]['std']:.3f}"
                for k, _, _ in MAIN_ROWS
            )
            + "; floor: "
            + ", ".join(f"{k} {u[ref][k]['mean']:.3f}" for k, _, _ in MAIN_ROWS)
            + "."
        )
    if ens is not None and "unseen" in ens:
        g = ens["unseen"].get("generator", {})
        lines.append(
            "% Unseen layouts only, seed ensemble, generator: "
            + ", ".join(
                f"{k} {g[k][0]:.3f} +- {g[k][1]:.3f}"
                for k, _, _ in ENSEMBLE_ROWS
                if k in g
            )
            + "."
        )
    pairs = []
    for key in ("profile_rmse", "w1", "lsd", "div_ratio"):
        m, sd = paired(s, "generated", "const_history", key)
        pairs.append(f"{key} {m:+.4f} +- {sd:.4f}")
    lines.append(
        "% Paired generator - constant history (same noise), mean +- std across trajectories of the "
        "per-trajectory difference: " + "; ".join(pairs) + "."
    )
    lines += [
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{@{}lcc@{}}",
        r"\toprule",
        r" & uDALES & Generator \\",
        r"\midrule",
        rf"\multicolumn{{3}}{{@{{}}l}}{{\emph{{UrbanTALES test ({n_snap} snapshots $\times$ {st['num_noise_seeds']} draws)}}}} \\",
    ]
    for key, label, dig in MAIN_ROWS:
        cells = [label] + [
            pm_stat(stat(s, src, key), dig) for src in (ref, "generated")
        ]
        lines.append(" & ".join(cells) + r" \\")
    if ens is not None:
        a = ens["all"]
        lines += [
            r"\midrule",
            r"\multicolumn{3}{@{}l}{\emph{Seed ensemble (64 members vs 64 draws)}} \\",
        ]
        for key, label, dig in ENSEMBLE_ROWS:

            def cell(src: str) -> str:
                v = a.get(src, {}).get(key)
                return "--" if v is None else pm(float(v[0]), float(v[1]), dig)

            lines.append(
                " & ".join([label, cell("udales"), cell("generator")]) + r" \\"
            )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


# Statistics table columns: (summary key, header, unit, decimals, scale).
STAT_COLUMNS = [
    ("profile_rmse", r"Mean$\downarrow$", r"(m\,s$^{-1}$)", 3, 1.0),
    ("rms_profile_rmse", r"RMS$\downarrow$", r"(m\,s$^{-1}$)", 3, 1.0),
    ("w1", r"$W_1\downarrow$", r"(m\,s$^{-1}$)", 3, 1.0),
    ("lsd", r"LSD$\downarrow$", "(dB)", 2, 1.0),
    ("eratio_small_y_above_uvw", r"$\rho_E\to1$", "", 2, 1.0),
    ("div_ratio", AE_SYMBOL.get("div_ratio", r"$\rho_{\nabla\cdot}\to1$"), "", 2, 1.0),
    ("mean_rel_l2", r"$\epsilon_{\bar{\mathbf u}}\downarrow$", r"(\%)", 1, 100.0),
    ("short_var_ratio", r"$\rho_{\sigma^2}\to1$", "", 2, 1.0),
]


def statistics_table(s: dict) -> str:
    ref = shift_source(s)
    div = np.array([t["real_div_rms"] for t in s["trajectories"]])
    rows = [
        (ref, rf"uDALES, $+{shift_seconds(s):g}$\,s"),
        ("ae_recon", "Autoencoder (paired)"),
        ("generated", "Generator"),
        *[(a, rf"\quad {ABL_LABELS[a]}") for a in ABLATIONS],
    ]
    lines = header(s, "Generator statistics (appendix, full width).") + [
        "% Mean / RMS: count-weighted RMSE of the mean / fluctuation-RMS vertical profiles of u, v, w; W1: 1-Wasserstein",
        "% distance of the fluid-cell values, mean over u, v, w; LSD: u+v+w spectra above the canopy, mean of x and y;",
        "% rho_E: energy at wavelengths below 8 cells (32 m) along y above the canopy over uDALES'; rho_div: RMS",
        "% divergence over uDALES' on interior cells (compute_ae.physics_sums with a generated field in place of the",
        "% reconstruction); eps_bar-u: relative L2 error of the 12-snapshot mean field (%, one draw per snapshot, one",
        "% seed). rho_sigma2: per-cell variance over the draws of one history over",
        f"% 0.5 (u_t - u_(t+{shift_seconds(s):g} s))^2 of uDALES (fluid mean).",
        f"% uDALES' own RMS divergence on this stencil: {div.mean():.4f} +- {div.std():.4f} 1/s.",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}l" + "c" * len(STAT_COLUMNS) + "@{}}",
        r"\toprule",
        " & " + " & ".join(c[1] for c in STAT_COLUMNS) + r" \\",
        " & " + " & ".join(c[2] for c in STAT_COLUMNS) + r" \\",
        r"\midrule",
    ]
    for i, (src, label) in enumerate(rows):
        a = s["across"]["all"][src]
        cells = [label] + [
            pm_stat(a[key], dig, scale) if key in a else "--"
            for key, _, _, dig, scale in STAT_COLUMNS
        ]
        lines.append(" & ".join(cells) + r" \\")
        if i == 1:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------


def run(cfg: DictConfig) -> dict:
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    style.apply_style()
    res = read_results(REPO / cfg.results_dir / "fm")
    s = res["summary"]
    figs = REPO / cfg.figures_dir
    tables = REPO / cfg.tables_dir
    tables.mkdir(parents=True, exist_ok=True)
    fc = cfg.figures
    info: dict[str, Any] = {}
    for item in STALE:
        kind, name = item.split(":")
        folder = figs if kind == "figures" else tables
        for ext in (".pdf", ".png") if kind == "figures" else (".tex",):
            (folder / f"{name}{ext}").unlink(missing_ok=True)

    if (REPO / cfg.results_dir / "ae_fields" / "main_slots_cases.nc").exists():
        try:
            info["fields"] = plot_fields_combined(
                cfg, res, figs / "ae_fm_fields_main.pdf"
            )
        except FileNotFoundError as error:
            print(f"ae_fm_fields_main.pdf not written: {error}")
    plot_step_sweep(res, figs / "fm_step_sweep.pdf")
    plot_profiles(res, figs / "fm_profiles.pdf")
    plot_spectra(res, figs / "fm_spectra.pdf")
    real = sorted(t for (setup, t) in res["slices"] if setup == "realistic")
    rows = [t for t in fc.sample_trajectories if t in real]
    plot_samples(
        res, rows, [float(h) for h in fc.heights_m], rows, figs / "fm_samples.pdf"
    )
    ens_path = REPO / cfg.results_dir / "fm_ensemble" / "summary.json"
    ens = json.loads(ens_path.read_text()) if ens_path.exists() else None
    if ens is None:
        print(f"{ens_path} missing: fm_accuracy.tex without the seed-ensemble block")
    (tables / "fm_accuracy.tex").write_text(accuracy_table(s, ens))
    (tables / "fm_statistics.tex").write_text(statistics_table(s))
    (REPO / cfg.results_dir / "fm" / "plot_info.json").write_text(
        json.dumps(info, indent=1)
    )
    print(f"Saved generator figures in {figs} and tables in {tables}")
    return info


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
