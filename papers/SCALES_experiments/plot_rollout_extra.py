"""Figures and tables of the time-stepper analysis (reads only results/rollout_extra/).

    pixi run -e dev python papers/SCALES_experiments/plot_rollout_extra.py

Reads what compute_rollout_extra.py wrote under `{results_dir}/rollout_extra/`
and, for the generator row of the cost table, `{results_dir}/fm/{timing,training}.json`
(compute_fm.py). Line styles are plot_rollout.py's. Writes into `figures_dir`
(PDF + PNG preview), all appendix:

  rollout_long_curves.pdf   (column) nRMSE (% of U_in) and fluctuation-energy
                            ratio vs lead time over the full trajectories
  rollout_ablation.pdf      (column) SCALES inference settings
  rollout_generated_init.pdf  SCALES from a generator sample vs from uDALES

and into `tables_dir` rollout_long.tex, rollout_cost.tex and rollout_inlet.tex.
With `+rollout_extra.plot_extras=true` also the floats outside the paper:
rollout_long_stats.pdf, rollout_long_maps_<setup>.pdf, rollout_starts.pdf,
rollout_long_seen.tex, rollout_speedup_column.tex, rollout_ablation.tex,
rollout_generated_init.tex.
"a ± b": mean ± population std across trajectories.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import hydra
import matplotlib.pyplot as plt
import numpy as np
import plot_rollout as pr  # one line-style map for every rollout figure
import style
import xarray as xr
from matplotlib.lines import Line2D
from omegaconf import DictConfig
from plot_ae import cmap_with_buildings, colorbar, fmt, nice_ceil, pm, tag

LINES: dict[str, dict] = {
    "Climatology": {k: v for k, v in pr.line("Time mean").items() if k != "lw"},
    "Persistence": {k: v for k, v in pr.line("Persistence").items() if k != "lw"},
    "floor": dict(color="#9AA6AC", ls=(0, (2, 1.5)), zorder=4),
    "uDALES": {k: v for k, v in pr.line("uDALES").items() if k != "lw"},
    # the autoencoder reconstruction: grey dashes, not the SCALES teal
    "AE": dict(color="#7F7F7F", ls=(0, (6, 2)), zorder=2),
}
TRUTH, PERSISTENCE, CLIMATOLOGY, FLOOR = "uDALES", "Persistence", "Climatology", "floor"
AE_LABEL = "Autoencoder reconstruction"
E_LABEL = r"$e^{\prime}/e^{\prime}_{\mathrm{uDALES}}$"  # stacked: no detached subscript
E_TEX = r"$e'/e'_{\mathrm{uDALES}}$"
FLOOR_LABEL = "uDALES, other window"
ULAB = r"$U_\mathrm{in}$"
NRMSE = r"nRMSE (% of $U_\mathrm{in}$)"
TIME_MEAN = "Time mean"
HEADER = "% Produced by papers/SCALES_experiments/plot_rollout_extra.py from results/rollout_extra (compute_rollout_extra.py)."


def read(path: pathlib.Path) -> Any:
    if path.suffix == ".json":
        return json.loads(path.read_text()) if path.exists() else None
    if not path.exists():
        return None
    with xr.open_dataset(path) as ds:
        return ds.load()


def display(name: str, zero_shot: list[str]) -> str:
    """Legend name (zero-shot models are marked in the row / block title)."""
    return name


def setup_title(meta: dict, sep: str = " ") -> str:
    zs = meta.get("zero_shot", [])
    return str(meta["title"]) + (
        f"{sep}({', '.join(zs)} zero-shot, baselines fine-tuned)" if zs else ""
    )


def log_ticks(ax: plt.Axes, axis: str = "x") -> None:
    from matplotlib import ticker

    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(ticker.LogLocator(numticks=4))
    a.set_minor_formatter(ticker.NullFormatter())


def line(name: str) -> dict:
    """plot_rollout.line for models (solid; dashed only for zero-shot
    baselines; SCALES-S purple dotted), LINES for the references."""
    if name in LINES:
        return dict(LINES[name])
    return {k: v for k, v in pr.line(name).items() if k != "lw"}


def models_of(curves: xr.Dataset) -> list[str]:
    return [
        str(s)
        for s in curves.source.values
        if s not in (TRUTH, PERSISTENCE, CLIMATOLOGY)
    ]


def shade(
    ax: plt.Axes, x: np.ndarray, per: np.ndarray, spec: dict, alpha: float = 0.12
) -> None:
    lo, hi = np.nanmin(per, axis=0), np.nanmax(per, axis=0)
    ok = np.isfinite(lo) & np.isfinite(hi)
    ax.fill_between(x[ok], lo[ok], hi[ok], color=spec["color"], alpha=alpha, lw=0)


# ---------------------------------------------------------------------------
# Long rollouts
# ---------------------------------------------------------------------------


def plot_long_curves(res: dict, path: pathlib.Path) -> None:
    """Column figure, rows: setups; columns: nRMSE and fe / fe_uDALES vs lead
    time (the regimes are in the caption)."""
    setups = list(res)
    fig, axes = plt.subplots(
        len(setups),
        2,
        figsize=(style.COLUMN_WIDTH, 1.5 * len(setups) + 0.6),
        squeeze=False,
    )
    handles: dict[str, Any] = {}
    for r, name in enumerate(setups):
        c, meta = res[name]["curves"], res[name]["long"]
        zs = meta.get("zero_shot", [])
        t = c.lead_time_s.values / 60.0
        for src in [*models_of(c), PERSISTENCE, CLIMATOLOGY]:
            spec = line(src)
            lab = TIME_MEAN if src == CLIMATOLOGY else display(src, zs)
            for j, key in enumerate(("rmse", "fe_ratio")):
                if key == "fe_ratio" and src in (PERSISTENCE, CLIMATOLOGY):
                    continue
                per = c[key].sel(source=src).values
                mean = np.nanmean(per, axis=0) if np.isfinite(per).any() else per[0]
                ax = axes[r, j]
                (h,) = ax.plot(
                    t,
                    mean,
                    lw=1.0 if src not in (PERSISTENCE, CLIMATOLOGY) else 0.9,
                    **{k: v for k, v in spec.items()},
                    label=lab,
                )
                if src not in (PERSISTENCE, CLIMATOLOGY):
                    shade(ax, t, per, spec)
                handles.setdefault(lab, h)
        if "ae_rmse" in c:
            ae = c["ae_rmse"].values
            ok = np.isfinite(ae).any(axis=0)
            (h,) = axes[r, 0].plot(
                t[ok], np.nanmean(ae, axis=0)[ok], lw=0.9, **LINES["AE"], label=AE_LABEL
            )
            handles.setdefault(AE_LABEL, h)
        axes[r, 1].axhline(1.0, color=style.SOURCE_COLORS["real"], lw=0.7, zorder=1)
        from matplotlib import ticker

        axes[r, 1].set_yscale("log")
        axes[r, 1].yaxis.set_major_locator(
            ticker.FixedLocator([0.5, 1, 2, 5, 10, 20, 50, 100])
        )
        axes[r, 1].yaxis.set_major_formatter(
            ticker.FuncFormatter(lambda v, _: f"{v:g}")
        )
        axes[r, 1].yaxis.set_minor_formatter(ticker.NullFormatter())
        # nRMSE: the scale of the stable models (an unstable one leaves the panel)
        ok = [np.nanmean(c["rmse"].sel(source=m).values, axis=0) for m in models_of(c)]
        top = max(float(np.nanmax(v)) for v in ok if float(np.nanmax(v)) < 40)
        top = max(
            top,
            float(
                np.nanmax(np.nanmean(c["rmse"].sel(source=CLIMATOLOGY).values, axis=0))
            ),
        )
        axes[r, 0].set_ylim(0, nice_ceil(1.25 * top))
        axes[r, 0].set_ylabel(NRMSE)
        axes[r, 1].set_ylabel(E_LABEL)
        for ax in axes[r]:
            ax.set_xlim(0, t[-1])
        axes[r, 0].annotate(
            str(meta["title"]),
            xy=(0, 0.5),
            xycoords="axes fraction",
            xytext=(-26, 0),
            textcoords="offset points",
            rotation=90,
            ha="right",
            va="center",
        )
    for ax in axes[-1]:
        ax.set_xlabel("lead time (min)")
    for i, ax in enumerate(axes.ravel()):
        tag(ax, "abcdefghij"[i])
    order = [k for k in handles if k not in ("Persistence", TIME_MEAN, AE_LABEL)]
    order += [k for k in ("Persistence", TIME_MEAN, AE_LABEL) if k in handles]
    seen_labels: list[str] = []
    hs = []
    for k in order:
        if k in seen_labels:
            continue
        seen_labels.append(k)
        hs.append(handles[k])
    fig.legend(
        hs,
        seen_labels,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.0),
        fontsize=6,
        handlelength=2.2,
        columnspacing=0.8,
    )
    fig.tight_layout(
        rect=(0, 0, 1, 1 - 0.36 / fig.get_figheight()), h_pad=0.8, w_pad=0.8
    )
    style.save(fig, path)


PROFILE_SCALE = {"profile_mean_u": 1.0, "profile_tke": 1.0, "profile_uw": 1e3}


def plot_long_stats(res: dict, path: pathlib.Path) -> None:
    """Rows: setups; columns: late-window profiles of mean u, TKE, -u'w'
    (trajectory mean), spectrum of u' at the canopy top, pedestrian speed PDF."""
    setups = list(res)
    fig, axes = plt.subplots(
        len(setups),
        5,
        figsize=(style.TEXT_WIDTH, 1.7 * len(setups) + 0.45),
        squeeze=False,
    )
    handles: dict[str, Any] = {}
    for r, name in enumerate(setups):
        st, meta = res[name]["stats"], res[name]["long"]
        zs = meta.get("zero_shot", [])
        z = st.z.values
        srcs = [str(s) for s in st.stat_source.values]
        order = [TRUTH, FLOOR] + [s for s in srcs if s not in (TRUTH, FLOOR)]
        for src in order:
            spec = dict(LINES["uDALES"]) if src == TRUTH else line(src)
            lab = (
                "uDALES"
                if src == TRUTH
                else FLOOR_LABEL if src == FLOOR else display(src, zs)
            )
            lw = 1.1 if src == TRUTH else 0.9
            for j, key in enumerate(("profile_mean_u", "profile_tke", "profile_uw")):
                prof = (
                    np.nanmean(st[key].sel(stat_source=src).values, axis=0)
                    * PROFILE_SCALE[key]
                )
                (h,) = axes[r, j].plot(prof, z, lw=lw, **spec, label=lab)
            k = st.kappa.values
            e = np.nanmean(st["spectrum_u"].sel(stat_source=src).values, axis=0)
            ok = np.isfinite(e) & (e > 0)
            axes[r, 3].loglog(k[ok], e[ok], lw=lw, **spec)
            axes[r, 4].plot(
                st.speed_centre.values,
                st["pdf_speed"].sel(stat_source=src).values,
                lw=lw,
                **spec,
            )
            handles.setdefault(lab, h)
        # Axis ranges from uDALES and the stable models (an unstable one may leave the panel).
        sc = meta["scalars"]
        shown = [
            s
            for s in order
            if s in (TRUTH, FLOOR)
            or sc.get(s, {}).get("stable", {}).get("mean", 0) >= 0.5
        ]
        for j, key in enumerate(("profile_mean_u", "profile_tke", "profile_uw")):
            vals = PROFILE_SCALE[key] * np.concatenate(
                [np.nanmean(st[key].sel(stat_source=s).values, axis=0) for s in shown]
            )
            lo, hi = np.nanmin(vals), np.nanmax(vals)
            pad = 0.08 * (hi - lo)
            axes[r, j].set_xlim(
                min(lo - pad, 0) if key != "profile_mean_u" else lo - pad, hi + pad
            )
        zmax = float(
            z[
                np.isfinite(
                    np.nanmean(
                        st["profile_mean_u"].sel(stat_source=TRUTH).values, axis=0
                    )
                )
            ].max()
        )
        for j, xl in enumerate(
            (
                rf"$\bar u/${ULAB}",
                rf"$k/${ULAB}$^2$",
                rf"$-\overline{{u'w'}}/${ULAB}$^2\times10^3$",
            )
        ):
            axes[r, j].set_ylim(0, zmax + 2)
            axes[r, j].set_xlabel(xl)
        axes[r, 0].set_ylabel("height (m)")
        log_ticks(axes[r, 3], "x")
        log_ticks(axes[r, 3], "y")
        for j in range(3):
            axes[r, j].xaxis.set_major_locator(plt.MaxNLocator(3))
        axes[r, 3].set_xlabel(r"$\kappa_y$ (rad/m)")
        axes[r, 3].set_ylabel(rf"$E_{{u'}}/${ULAB}$^2$ (m/rad)")
        axes[r, 4].set_xlabel(rf"$|\mathbf{{u}}|_{{2\,\mathrm{{m}}}}/${ULAB}")
        axes[r, 4].set_ylabel("PDF")
        axes[r, 4].set_ylim(bottom=0)
        axes[r, 0].annotate(
            setup_title(meta, "\n"),
            xy=(0, 0.5),
            xycoords="axes fraction",
            xytext=(-30, 0),
            textcoords="offset points",
            rotation=90,
            ha="right",
            va="center",
        )
    for i, ax in enumerate(axes.ravel()):
        tag(ax, "abcdefghijkl"[i])
    labs = list(handles)
    fig.legend(
        [handles[k] for k in labs],
        labs,
        loc="upper center",
        ncol=min(len(labs), 6),
        bbox_to_anchor=(0.5, 1.0),
        handlelength=2.2,
        columnspacing=1.2,
    )
    fig.tight_layout(
        rect=(0, 0, 1, 1 - 0.32 / fig.get_figheight()), h_pad=0.9, w_pad=0.6
    )
    style.save(fig, path)


def plot_long_maps(res: dict, name: str, path: pathlib.Path) -> None:
    """Pedestrian-level mean and 95th-percentile speed over the late window of
    one trajectory, and the 95th-percentile difference to uDALES."""
    st, meta = res[name]["stats"], res[name]["long"]
    if "map_mean" not in st:
        return
    zs = meta.get("zero_shot", [])
    srcs = [str(s) for s in st.map_source.values]
    order = [s for s in [TRUTH, FLOOR] if s in srcs] + [
        s for s in srcs if s not in (TRUTH, FLOOR)
    ]
    fluid = st.map_fluid.values.astype(bool)
    ny, nx = fluid.shape
    ncol = len(order)
    w = style.TEXT_WIDTH
    panel = (w - 0.55) / ncol
    fig = plt.figure(figsize=(w, 3 * panel * ny / nx + 0.45))
    gs = fig.add_gridspec(
        3, ncol + 1, width_ratios=[1] * ncol + [0.05], wspace=0.05, hspace=0.12
    )
    vmax = nice_ceil(float(np.nanpercentile(st.map_p95.values[:, fluid], 99.5)))
    emax = nice_ceil(
        float(
            np.nanpercentile(
                np.abs(
                    st.map_p95.values[:, fluid]
                    - st.map_p95.sel(map_source=TRUTH).values[fluid]
                ),
                99,
            )
        )
    )
    for j, src in enumerate(order):
        lab = (
            "uDALES"
            if src == TRUTH
            else (
                "uDALES,\nother window"
                if src == FLOOR
                else display(src, zs).replace(" (", "\n(")
            )
        )
        for i, key in enumerate(("map_mean", "map_p95")):
            ax = fig.add_subplot(gs[i, j])
            im = ax.imshow(
                np.where(fluid, st[key].sel(map_source=src).values, np.nan),
                origin="lower",
                cmap=cmap_with_buildings(style.CMAP_SPEED),
                vmin=0,
                vmax=vmax,
            )
            style.field_axes(ax)
            if i == 0:
                ax.set_title(lab, fontsize=7)
            if j == 0:
                ax.set_ylabel(["mean", r"95th pct."][i], fontsize=7)
                ax.yaxis.set_visible(True)
                ax.set_yticks([])
            if j == ncol - 1:
                colorbar(
                    fig,
                    im,
                    fig.add_subplot(gs[i, ncol]),
                    r"$|\mathbf{u}|$ (m/s)",
                    extend="max",
                )
        ax = fig.add_subplot(gs[2, j])
        if src == TRUTH:
            ax.axis("off")
            continue
        d = (
            st.map_p95.sel(map_source=src).values
            - st.map_p95.sel(map_source=TRUTH).values
        )
        im = ax.imshow(
            np.where(fluid, d, np.nan),
            origin="lower",
            cmap=cmap_with_buildings(style.CMAP_SIGNED),
            vmin=-emax,
            vmax=emax,
        )
        style.field_axes(ax)
        if j == 1:
            ax.set_ylabel("95th pct. $-$ uDALES", fontsize=7)
            ax.yaxis.set_visible(True)
            ax.set_yticks([])
        if j == ncol - 1:
            colorbar(fig, im, fig.add_subplot(gs[2, ncol]), "difference (m/s)")
    style.save(fig, path)


STAT_COLUMNS = [  # key, header, scale, decimals, best
    ("fe_ratio", E_TEX, 1.0, 2, "1"),
    ("mean_rmse", r"$\bar{\mathbf{u}}$ (\%)$\downarrow$", 100.0, 2, "min"),
    ("tke_rmse", r"$k/U_\mathrm{in}^2\times10^3\downarrow$", 1e3, 2, "min"),
    ("ped_p95_rmse", r"$U^{95}_{2\mathrm{m}}$ (\%)$\downarrow$", 100.0, 2, "min"),
    (
        "spectra_db_u_near_cutoff",
        r"$E_{u'}^{8\text{--}16\,\mathrm{m}}$ (dB)",
        1.0,
        1,
        "0",
    ),
]


# Columns whose uDALES other-window floor is meaningful (turbulence
# statistics): bold also needs the best model to beat the floor there.
FLOOR_COLUMNS = ("tke_rmse", "ped_p95_rmse", "spectra_db_u_near_cutoff")


def significant_best(
    sc: dict, models: list[str], key: str, best: str, floor: dict | None = None
) -> str | None:
    """The best model on `key` if a two-sided paired t-test over the
    trajectories against the runner-up gives p < 0.05 (on |value - target|
    for a target column) and, if `floor` (the floor's stat) is given, its
    mean beats the floor's; else None."""
    from scipy.stats import ttest_rel

    vals = {
        m: np.asarray(sc[m][key]["per_traj"], float) for m in models if key in sc[m]
    }
    if len(vals) < 2:
        return None
    score = {
        m: v if best == "min" else np.abs(v - float(best)) for m, v in vals.items()
    }
    order = sorted(score, key=lambda m: np.nanmean(score[m]))
    a, b = score[order[0]], score[order[1]]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return None
    if ttest_rel(a[ok], b[ok]).pvalue >= 0.05:
        return None
    if floor is not None and np.isfinite(floor.get("mean", np.nan)):
        f = floor["mean"] if best == "min" else abs(floor["mean"] - float(best))
        if not np.nanmean(a) < f:
            return None
    return order[0]


def best_of(vals: list[float], best: str) -> float:
    ok = [v for v in vals if np.isfinite(v)]
    if not ok:
        return np.nan
    if best == "min":
        return min(ok)
    t = float(best)
    return min(ok, key=lambda v: abs(v - t))


def cell(stat: dict | None, scale: float, digits: int, bold: bool) -> str:
    if stat is None or not np.isfinite(stat.get("mean", np.nan)):
        return "--"
    text = pm(stat, scale, digits)
    if text.startswith("-"):
        text = "$-$" + text[1:]
    return f"\\textbf{{{text}}}" if bold else text


def long_table(res: dict) -> str:
    lines = [
        "% Long rollouts (whole trajectories): late-window statistics against uDALES over the same window.",
        HEADER,
        "% Late window: UrbanTALES leads 60-118 (295 s), Barcelona leads 361-718 (30 min); floor row: uDALES",
        "% over the first window of the same run (leads 1-59 / 1-360) against its late window.",
        "% stable: finite and late-window fluctuation energy within a factor 2 of uDALES (count / trajectories).",
        "% e'/e'_uDALES: late-window mean fluctuation energy |u - u_bar|^2 about uDALES' time mean, over uDALES'.",
        "% Normalisation: U_in = trajectory-mean inflow speed (not u_ref of the core tables). RMSE over the fluid",
        "% cells of the late-window mean velocity (u_bar) and of the per-cell 95th percentile of the 2 m speed (U95),",
        "% in % of U_in; RMSE of the resolved TKE field k = 0.5 sum_c var_t(u_c), / U_in^2; E: spanwise spectral",
        "% energy of u' at the canopy top, 8-16 m, dB vs uDALES. Each source's statistics are about its own late-window mean.",
        "% Every finite rollout is included in the statistics, also those flagged unstable (Local-FNO).",
        "% Bold: the best model when it beats the runner-up in a paired t test over the trajectories (p < 0.05) and,",
        "% for the turbulence statistics (k, U95, E), beats the other-window floor; no floor condition",
        "% for e'/e'_uDALES and the time-mean velocity (the floor mixes two inflow periods there); else nothing bold.",
        "% a +- b: mean +- population std across trajectories.",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lc" + "c" * len(STAT_COLUMNS) + "}",
        r"\toprule",
        "Model & stable & " + " & ".join(c[1] for c in STAT_COLUMNS) + r" \\",
    ]
    ncols = 2 + len(STAT_COLUMNS)
    for name, r in res.items():
        sc, meta = r["long"]["scalars"], r["long"]
        zs = meta.get("zero_shot", [])
        models = [m for m in sc if m != FLOOR]
        lines += [
            r"\midrule",
            rf"\multicolumn{{{ncols}}}{{l}}{{\emph{{{setup_title(meta)}}}}} \\",
        ]
        sig = {
            c[0]: significant_best(
                sc,
                models,
                c[0],
                c[4],
                sc[FLOOR].get(c[0]) if c[0] in FLOOR_COLUMNS else None,
            )
            for c in STAT_COLUMNS
        }
        for m in models:
            s = sc[m]
            stable = f"{int(round(s['stable']['mean'] * s['stable']['n']))}/{s['stable']['n']}"
            cells = [
                cell(s.get(k), f, d, sig[k] == m) for k, _, f, d, _ in STAT_COLUMNS
            ]
            lines.append(f"{display(m, zs)} & {stable} & " + " & ".join(cells) + r" \\")
        f = sc[FLOOR]
        cells = [
            "--" if k == "fe_ratio" else cell(f.get(k), sc_, d, False)
            for k, _, sc_, d, _ in STAT_COLUMNS
        ]
        lines.append(
            r"\textit{uDALES, other window} & -- & " + " & ".join(cells) + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def seen_table(r: dict) -> str:
    sc = r["long"]["scalars"]
    keys = [
        ("mean_rmse", r"$\bar{\mathbf{u}}$ (\%)", 100.0, 2),
        ("tke_rmse", r"$k\times10^3$", 1e3, 2),
        ("ped_p95_rmse", r"$U^{95}_{2\mathrm{m}}$ (\%)", 100.0, 2),
        ("rmse_late", r"nRMSE$_W$ (\%)", 1.0, 1),
    ]
    seen = r["long"]["meta"]["seen"]
    n_seen = len(seen)
    n_all = len(r["long"]["meta"]["geometries"])
    lines = [
        "% Long rollouts on UrbanTALES: late-window statistics on test layouts seen / unseen in training.",
        HEADER,
        f"% seen: STL byte-identical to a training/validation layout ({n_seen} of {n_all}); unseen: the rest.",
        "% RMSE_W: RMS over the late window of the instantaneous nRMSE (% of U_in). a +- b: mean +- std across trajectories.",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{l" + "cc" * len(keys) + "}",
        r"\toprule",
        " & "
        + " & ".join(rf"\multicolumn{{2}}{{c}}{{{h}}}" for _, h, _, _ in keys)
        + r" \\",
        "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(keys))),
        "Model & " + " & ".join(["seen", "unseen"] * len(keys)) + r" \\",
        r"\midrule",
    ]
    for m in [k for k in sc if k != FLOOR] + [FLOOR]:
        cells = []
        for k, _, f, d in keys:
            for g in ("_seen", "_unseen"):
                v = sc[m].get(g, {}).get(k)
                cells.append(cell(v, f, d, False) if v else "--")
        name = r"\textit{uDALES, other window}" if m == FLOOR else m
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------


def cost_table(
    cost: dict, res: dict, fm_timing: dict | None, fm_training: dict | None = None
) -> tuple[str, str]:
    lines = [
        "% Inference cost per model on one RTX 3090 (float32 states, batch 1): median wall time per step of",
        "% 10 CUDA-synchronised steps after 2 warm-up steps, on the largest UrbanTALES test grid and on Barcelona;",
        "% GPU time per simulated hour = s/step x 720 (5 s per step); peak = peak allocated GPU memory incl. weights.",
        "% Max domain: largest Barcelona start state tiled periodically to n x n x 32 cells that fit in 24 GB",
        "% (tried n = 128, 224, 320, 448, 640, 896). Parameters: all weights; SCALES includes its encoder and decoder.",
        "% Generator row: one sample (50 Euler steps, decoding included), time per sample, not per step; its",
        "% parameters include its frozen autoencoder copy;",
        "% dagger: its peak memory is on the largest UrbanTALES test grid (32 x 256 x 224), not on Barcelona.",
        HEADER,
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Model & Params (M) & \multicolumn{2}{c}{s/step} & GPU min / sim.\,h & Peak (GiB) & Max $n_x{=}n_y$ \\",
        r"\cmidrule(lr){3-4}",
        r" & & UrbanTALES & Barcelona & Barcelona & Barcelona & \\",
        r"\midrule",
    ]
    names = list(dict.fromkeys([k.split("/", 1)[1] for k in cost if "/" in k]))
    for m in names:
        rl, bc = cost.get(f"realistic/{m}"), cost.get(f"barcelona/{m}")
        tiled = [
            v
            for k, v in cost.items()
            if k.startswith("tiled_")
            and k.endswith("/" + m)
            and v.get("status") == "ok"
        ]
        largest = max((v["grid"][1] for v in tiled), default=None)
        ref = bc or rl
        if ref is None:
            continue
        params = ref.get("n_parameters", np.nan) / 1e6
        cells = [
            m,
            f"{params:.1f}",
            fmt(rl["seconds_per_step"], 2) if rl and rl.get("status") == "ok" else "--",
            fmt(bc["seconds_per_step"], 2) if bc and bc.get("status") == "ok" else "--",
            (
                fmt(bc["seconds_per_step"] * 720 / 60, 2)
                if bc and bc.get("status") == "ok"
                else "--"
            ),
            fmt(bc["peak_gib"], 2) if bc and bc.get("status") == "ok" else "--",
            str(largest) if largest else "--",
        ]
        lines.append(" & ".join(cells) + r" \\")
    if fm_timing:
        row = [
            r
            for r in fm_timing["rows"]
            if r["sampler"] == "euler" and r["num_steps"] == 50
        ]
        if row:
            g = fm_timing["grid"]
            n_gen = (fm_training or {}).get("parameters_total")
            gen_params = f"{n_gen / 1e6:.1f}" if n_gen else "--"
            lines += [
                r"\midrule",
                f"Generator (1 state, 50 Euler) & {gen_params} & {fmt(row[0]['seconds_per_sample'], 2)} & -- & -- & "
                f"{fmt(row[0]['peak_gib'] + fm_timing['weights_gib'], 2)}$^\\dagger$ & -- \\\\",
            ]
            lines.insert(
                7,
                f"% Generator row from results/fm/timing.json (compute_fm.py), grid {g}.",
            )
    sc = cost.get("barcelona/SCALES", {})
    if sc.get("split_s"):
        share = (sc["split_s"]["encoder"] + sc["split_s"]["decoder"]) / sc[
            "seconds_per_step"
        ]
        lines.insert(
            9,
            f"% SCALES on Barcelona: encoder + decoder take {100 * share:.1f}% of a step, the latent stepper "
            f"{100 * sc['split_s']['stepper'] / sc['seconds_per_step']:.1f}% (cost_raw.json split_s).",
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    main = [
        "% Candidate main-table column: GPU seconds per 5 s step on Barcelona (224 x 224 x 32), RTX 3090, float32.",
        HEADER,
    ] + [
        f"% {m}: {fmt(cost[f'barcelona/{m}']['seconds_per_step'], 3)} s/step"
        for m in names
        if cost.get(f"barcelona/{m}", {}).get("status") == "ok"
    ]
    return "\n".join(lines) + "\n", "\n".join(main) + "\n"


# ---------------------------------------------------------------------------
# Ablation, generated init, start frames
# ---------------------------------------------------------------------------


ABLATION_LINES = {
    "SCALES": dict(color=style.SOURCE_COLORS["ae_recon"], ls="-"),
    "SCALES/no-inlet": dict(color="#E69F00", ls=(0, (4, 1.5))),
    "SCALES/add-inlet": dict(color="#6A3D9A", ls=(0, (1.5, 1))),
    "SCALES/non-periodic": dict(color="#56B4E9", ls=(0, (5, 1.5, 1, 1.5))),
}
ABLATION_LABELS = {
    "SCALES": "SCALES (replace, periodic)",
    "SCALES/no-inlet": "no inlet turbulence",
    "SCALES/add-inlet": "inlet turbulence added",
    "SCALES/non-periodic": "not $y$-periodic",
}


def plot_ablation(curves: xr.Dataset, path: pathlib.Path) -> None:
    """Column figure: SCALES inference settings over whole UrbanTALES
    trajectories, (a) nRMSE and (b) fluctuation-energy ratio vs lead."""
    fig, axes = plt.subplots(1, 2, figsize=(style.COLUMN_WIDTH, 2.1))
    handles = []
    t = curves.lead_time_s.values / 60
    for src, spec in ABLATION_LINES.items():
        if src not in curves.source.values:
            continue
        for j, key in enumerate(("rmse", "fe_ratio")):
            per = curves[key].sel(source=src).values
            (h,) = axes[j].plot(
                t, np.nanmean(per, axis=0), lw=1.0, **spec, label=ABLATION_LABELS[src]
            )
        handles.append(h)
    (h,) = axes[0].plot(
        t,
        np.nanmean(curves.rmse.sel(source=CLIMATOLOGY).values, axis=0),
        lw=0.8,
        **LINES["Climatology"],
        label=TIME_MEAN,
    )
    handles.append(h)
    if "ae_rmse" in curves:
        ae = curves.ae_rmse.values
        ok = np.isfinite(ae).any(axis=0)
        (h,) = axes[0].plot(
            t[ok], np.nanmean(ae, axis=0)[ok], lw=0.8, **LINES["AE"], label=AE_LABEL
        )
        handles.append(h)
    axes[0].set_ylabel(NRMSE)
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylabel(E_LABEL)
    axes[1].axhline(1, color="k", lw=0.6)
    for i, ax in enumerate(axes):
        ax.set_xlabel("lead time (min)")
        ax.set_xlim(0, t[-1])
        tag(ax, "ab"[i])
    fig.legend(
        handles,
        [h.get_label() for h in handles],
        loc="upper center",
        ncol=2,
        fontsize=6,
        bbox_to_anchor=(0.5, 1.0),
        handlelength=2.0,
        columnspacing=1.0,
        handletextpad=0.4,
    )
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 / fig.get_figheight()), w_pad=0.8)
    style.save(fig, path)


def inlet_table(js: dict, inlet: xr.Dataset) -> str:
    """Mode x model: window nRMSE, nRMSE at 50 s, window ACC, e'/e'; the
    new-realisation group; the time-mean and persistence references."""
    v = js["variants"]
    lines = [
        "% Inlet-turbulence fairness matrix on the UrbanTALES test split: every model under every mode of the",
        "% uDALES inlet-turbulence injection (configs/comparison.yaml inlet_turbulence: off; added = the truth run's",
        "% realisation added to every predicted frame; replaced = it replaces the prediction's own fluctuations about",
        "% its y-mean where the frame's new inflow reached), and every model in replace mode with a new realisation",
        f"% (a fresh seed, not the truth run's). {js['window']}. The core comparison uses replace for every model.",
        "% ACC about uDALES' full-trajectory mean; e'/e'_uDALES: fluctuation energy over uDALES', mean over the leads.",
        "% Time mean: the full-trajectory uDALES mean as a constant prediction; persistence: the start frame.",
        "% Bold: only the window nRMSE is tested: the best model of a group when a paired t-test over the trajectories",
        "% against the runner-up gives p < 0.05. a +- b: mean +- population std across the 10 trajectories.",
        HEADER,
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Inlet turb. & Model & nRMSE$_{\mathrm{win}}$ (\%)$\downarrow$ & nRMSE$_{50\,\mathrm{s}}$ (\%)$\downarrow$ & ACC$_{\mathrm{win}}\uparrow$ & "
        + E_TEX
        + r" \\",
    ]
    groups: dict[str, list[str]] = {}
    for label, d in v.items():
        groups.setdefault(d["mode"], []).append(label)
    names = {"off": "off", "add": "added", "replace": "replaced"}
    for mode, labels in groups.items():
        if "seed" in mode and not mode.startswith("replace"):
            continue  # superseded (an earlier default mode)
        rank = js["rankings"].get(mode, [])
        sig = (
            rank[0]["model"]
            if rank and rank[0]["p_vs_next"] is not None and rank[0]["p_vs_next"] < 0.05
            else None
        )
        lines.append(r"\midrule")
        title = names.get(mode, "new realisation")
        for k, label in enumerate(labels):
            d = v[label]
            lines.append(
                f"{title if k == 0 else ''} & {d['model']} & {cell(d['nrmse_window'], 1.0, 1, d['model'] == sig)} & "
                f"{cell(d['nrmse_50s'], 1.0, 1, False)} & {cell(d['acc_window'], 1.0, 2, False)} & "
                f"{cell(d['fe_ratio_window'], 1.0, 2, False)} \\\\"
            )
    refs = js.get("references") or {}
    if refs:
        lines.append(r"\midrule")
        for name, d in refs.items():
            lines.append(
                f"\\multicolumn{{2}}{{l}}{{\\textit{{{name}}}}} & {cell(d['nrmse_window'], 1.0, 1, False)} & "
                f"{cell(d['nrmse_50s'], 1.0, 1, False)} & {cell(d['acc_window'], 1.0, 2, False)} & -- \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


ABL_COLUMNS = [
    ("rmse_late", r"nRMSE$_W\downarrow$", 1.0, 1, "min"),
    ("fe_ratio", E_TEX, 1.0, 2, "1"),
    ("mean_rmse", r"$\bar{\mathbf{u}}$ (\%)$\downarrow$", 100.0, 2, "min"),
    ("tke_ratio", r"$\rho_{\sigma_t^2}$", 1.0, 2, "1"),
    ("ped_p95_rmse", r"$U^{95}_{2\mathrm{m}}$ (\%)$\downarrow$", 100.0, 2, "min"),
    (
        "spectra_db_u_near_cutoff",
        r"$E_{u'}^{8\text{--}16\,\mathrm{m}}$ (dB)",
        1.0,
        1,
        "0",
    ),
]


def ablation_table(abl: dict, curves: xr.Dataset) -> str:
    sc = abl["scalars"]
    lines = [
        "% Inference ablations on the UrbanTALES test split (10 trajectories, 118 leads from frame 1).",
        HEADER,
        "% Reference rows: SCALES (replace-mode inlet turbulence, y-periodic), Local-FNO and SSRolling (inlet",
        "% turbulence added, y-periodic by construction). RMSE_50: RMS of the trajectory-mean nRMSE (% of U_in)",
        "% curve over leads 1-50; RMSE_W: RMS over the late window (leads 60-118). Other columns as rollout_long.tex.",
        "% a +- b: mean +- population std across trajectories.",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llc" + "c" * len(ABL_COLUMNS) + "}",
        r"\toprule",
        r"Model & Variant & nRMSE$_{50}\downarrow$ & "
        + " & ".join(c[1] for c in ABL_COLUMNS)
        + r" \\",
        r"\midrule",
    ]
    for src in curves.source.values:
        src = str(src)
        if src in (TRUTH, PERSISTENCE, CLIMATOLOGY) or src not in sc:
            continue
        model, _, variant = src.partition("/")
        variant = variant or ("reference")
        r50 = np.sqrt(
            np.nanmean(np.nanmean(curves.rmse.sel(source=src).values, axis=0)[:50] ** 2)
        )
        cells = [cell(sc[src].get(k), f, d, False) for k, _, f, d, _ in ABL_COLUMNS]
        lines.append(
            f"{model} & {variant} & {fmt(r50, 3)} & " + " & ".join(cells) + r" \\"
        )
    if "ae_rmse" in curves:
        ae = np.nanmean(curves.ae_rmse.values, axis=0)
        lines.append(r"\midrule")
        lines.append(
            f"Autoencoder & ceiling & {fmt(np.sqrt(np.nanmean(ae[:50] ** 2)), 3)} & "
            f"{fmt(np.sqrt(np.nanmean(ae[59:] ** 2)), 3)} & "
            + " & ".join(["--"] * (len(ABL_COLUMNS) - 1))
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def plot_generated(gen: dict, path: pathlib.Path) -> None:
    """Columns: fe ratio vs lead (truth-init vs generator-init); late-window
    TKE profile; per setup a row."""
    setups = list(gen)
    fig, axes = plt.subplots(
        len(setups),
        3,
        figsize=(style.TEXT_WIDTH, 1.6 * len(setups) + 0.4),
        squeeze=False,
    )
    handles: dict[str, Any] = {}
    for r, name in enumerate(setups):
        c, st, meta = gen[name]["curves"], gen[name]["stats"], gen[name]["meta"]
        t = c.lead_time_s.values / 60
        srcs = models_of(c)
        for src in srcs:
            gi = "generated" in src
            spec = dict(
                color=(
                    style.SOURCE_COLORS["generated"]
                    if gi
                    else style.SOURCE_COLORS["ae_recon"]
                ),
                ls=(0, (4, 1.5)) if src.endswith("1)") else "-",
            )
            lab = "SCALES from generator sample" if gi else "SCALES from uDALES frame"
            for j, key in enumerate(("rmse", "fe_ratio")):
                per = c[key].sel(source=src).values
                (h,) = axes[r, j].plot(
                    t, np.nanmean(per, axis=0), lw=1.0, **spec, label=lab
                )
                shade(axes[r, j], t, per, spec, 0.1)
            handles.setdefault(lab, h)
            prof = np.nanmean(st.profile_tke.sel(stat_source=src).values, axis=0)
            axes[r, 2].plot(prof, st.z.values, lw=1.0, **spec)
        clim = np.nanmean(c.rmse.sel(source=TRUTH).values, axis=0) * np.nan
        del clim
        for src, lab in ((TRUTH, "uDALES"), (FLOOR, FLOOR_LABEL)):
            spec = dict(LINES["uDALES"]) if src == TRUTH else dict(LINES["floor"])
            prof = np.nanmean(st.profile_tke.sel(stat_source=src).values, axis=0)
            (h,) = axes[r, 2].plot(prof, st.z.values, lw=1.0, **spec, label=lab)
            handles.setdefault(lab, h)
        zt = st.z.values[
            np.isfinite(
                np.nanmean(st.profile_tke.sel(stat_source=TRUTH).values, axis=0)
            )
        ]
        axes[r, 2].set_ylim(0, zt.max() + 2)
        axes[r, 1].axhline(1, color="k", lw=0.6)
        axes[r, 0].set_ylabel(NRMSE)
        axes[r, 0].set_ylim(bottom=0)
        axes[r, 1].set_ylabel(E_LABEL)
        axes[r, 2].set_xlabel(rf"$k/${ULAB}$^2$ (late window)")
        axes[r, 2].set_ylabel("height (m)")
        for ax in axes[r, :2]:
            ax.set_xlim(0, t[-1])
        axes[r, 0].annotate(
            meta,
            xy=(0, 0.5),
            xycoords="axes fraction",
            xytext=(-30, 0),
            textcoords="offset points",
            rotation=90,
            ha="right",
            va="center",
        )
    for ax in axes[-1, :2]:
        ax.set_xlabel("lead time (min)")
    for i, ax in enumerate(axes.ravel()):
        tag(ax, "abcdef"[i])
    labs = list(handles)
    fig.legend(
        [handles[k] for k in labs],
        labs,
        loc="upper center",
        ncol=len(labs),
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()), w_pad=1.0)
    style.save(fig, path)


GEN_COLUMNS = [  # key, header, decimals, scale
    ("rmse_late", r"nRMSE$_W$", 1, 1.0),
    ("fe_ratio", E_TEX, 2, 1.0),
    ("mean_rmse", r"$\bar{\mathbf{u}}$ (\%)", 2, 100.0),
    ("tke_ratio", r"$\rho_{\sigma_t^2}$", 2, 1.0),
    ("tke_rmse", r"$k\times10^3$", 2, 1e3),
    ("ped_p95_rmse", r"$U^{95}_{2\mathrm{m}}$ (\%)", 2, 100.0),
    ("spectra_db_u_near_cutoff", r"$E_{u'}^{8\text{--}16\,\mathrm{m}}$ (dB)", 1, 1.0),
]


def generated_table(gen: dict) -> str:
    lines = [
        "% SCALES started from a generator sample (lg_b_realistic, 50 Euler steps, true inflow history and geometry",
        "% at the start frame) vs from uDALES' start frame; late-window statistics against uDALES as in rollout_long.tex.",
        "% Init e'/e'_uDALES: fluctuation energy of the start state about uDALES' time mean over that of uDALES' start frame.",
        HEADER,
        "% a +- b: mean +- population std across trajectories (and generator draws).",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lc" + "c" * len(GEN_COLUMNS) + "}",
        r"\toprule",
        r"Start state & Init "
        + E_TEX
        + " & "
        + " & ".join(c[1] for c in GEN_COLUMNS)
        + r" \\",
    ]
    for name, g in gen.items():
        sc, init = g["res"]["scalars"], g["res"]["init"]
        lines += [
            r"\midrule",
            rf"\multicolumn{{{2 + len(GEN_COLUMNS)}}}{{l}}{{\emph{{{g['meta']}}}}} \\",
        ]
        rows: dict[str, dict] = {}
        for src in sc:
            if src == FLOOR:
                continue
            key = "generator sample" if "generated" in src else "uDALES frame"
            for k, v in sc[src].items():
                if isinstance(v, dict) and "per_traj" in v:
                    rows.setdefault(key, {}).setdefault(k, []).extend(v["per_traj"])
        from compute_rollout_extra import across

        for key, d in rows.items():
            first = pm(init["fe_ratio"], 1.0, 2) if key == "generator sample" else "1"
            cells = [
                cell(across(d[k]) if k in d else None, f, dg, False)
                for k, _, dg, f in GEN_COLUMNS
            ]
            lines.append(f"{key} & {first} & " + " & ".join(cells) + r" \\")
        f = sc[FLOOR]
        cells = [
            "--" if k in ("rmse_late", "fe_ratio") else cell(f.get(k), sc_, dg, False)
            for k, _, dg, sc_ in GEN_COLUMNS
        ]
        lines.append(
            r"\textit{uDALES, other window} & -- & " + " & ".join(cells) + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def plot_starts(ds: xr.Dataset, js: dict, path: pathlib.Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(style.COLUMN_WIDTH, 1.7))
    t = ds.lead.values * 5.0 / 60
    handles = []
    for src in [str(s) for s in ds.source.values]:
        spec = line(src)
        r = ds.rmse.sel(source=src)
        (h,) = axes[0].plot(
            t,
            r.mean(("start", "traj")).values,
            lw=1.0,
            **spec,
            label=TIME_MEAN if src == CLIMATOLOGY else src,
        )
        handles.append(h)
        if src in js:
            # spread across start frames (std over starts, then mean over
            # trajectories) and across trajectories (std over trajectories,
            # then mean over starts), per lead
            s_start = r.std("start").mean("traj").values
            s_traj = r.std("traj").mean("start").values
            axes[1].plot(t, s_start, lw=1.0, **spec)
            axes[1].plot(t, s_traj, lw=0.7, color=spec["color"], ls=(0, (1, 1)))
    axes[0].set_ylabel(NRMSE)
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylabel("std of nRMSE (%)")
    axes[1].set_ylim(bottom=0)
    extra = [
        Line2D([], [], color="k", lw=1.0, label="across start frames"),
        Line2D([], [], color="k", lw=0.7, ls=(0, (1, 1)), label="across trajectories"),
    ]
    axes[1].legend(handles=extra, loc="upper left", fontsize=6, handlelength=1.8)
    for i, ax in enumerate(axes):
        ax.set_xlabel("lead time (min)")
        ax.set_xlim(0, t[-1])
        tag(ax, "ab"[i])
    fig.legend(
        handles,
        [h.get_label() for h in handles],
        loc="upper center",
        ncol=5,
        fontsize=6.5,
        bbox_to_anchor=(0.5, 1.0),
        handlelength=1.8,
        columnspacing=0.8,
    )
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.28 / fig.get_figheight()), w_pad=0.8)
    style.save(fig, path)


# ---------------------------------------------------------------------------


def run(cfg: DictConfig) -> None:
    style.apply_style()
    # Floats outside the paper (stats, maps, starts figure and the extra
    # tables) only with `+rollout_extra.plot_extras=true`.
    extras = bool(cfg.rollout_extra.get("plot_extras", False))
    root = pathlib.Path(cfg.results_dir) / "rollout_extra"
    figures = pathlib.Path(cfg.figures_dir)
    tables = pathlib.Path(cfg.tables_dir)
    tables.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, sc in cfg.rollout_extra.setups.items():
        long = read(root / str(name) / "long.json")
        if long is None:
            continue
        long["title"] = str(sc.title)
        res[str(name)] = {
            "long": long,
            "curves": read(root / str(name) / "curves.nc"),
            "stats": read(root / str(name) / "stats.nc"),
        }
    if res:
        plot_long_curves(res, figures / "rollout_long_curves.pdf")
        if extras:
            plot_long_stats(res, figures / "rollout_long_stats.pdf")
            for name in res:
                plot_long_maps(res, name, figures / f"rollout_long_maps_{name}.pdf")
        (tables / "rollout_long.tex").write_text(long_table(res))
        if extras and "realistic" in res and res["realistic"]["long"]["meta"]["seen"]:
            (tables / "rollout_long_seen.tex").write_text(seen_table(res["realistic"]))
    cost = read(root / "cost_raw.json")
    if cost:
        table, column = cost_table(
            cost,
            res,
            read(pathlib.Path(cfg.results_dir) / "fm" / "timing.json"),
            read(pathlib.Path(cfg.results_dir) / "fm" / "training.json"),
        )
        (tables / "rollout_cost.tex").write_text(table)
        if extras:
            (tables / "rollout_speedup_column.tex").write_text(column)
    abl, ac = read(root / "ablation.json"), read(root / "ablation_curves.nc")
    ij, inl = read(root / "inlet.json"), read(root / "inlet.nc")
    if abl and ac is not None:
        plot_ablation(ac, figures / "rollout_ablation.pdf")
    if extras and abl and ac is not None:
        (tables / "rollout_ablation.tex").write_text(ablation_table(abl, ac))
    if ij and inl is not None:
        (tables / "rollout_inlet.tex").write_text(inlet_table(ij, inl))
    gen = {}
    for name, sc in cfg.rollout_extra.setups.items():
        g = read(root / str(name) / "generated.json")
        if g is None:
            continue
        zs = list(sc.get("zero_shot", []) or [])
        title = str(sc.title) + (" (zero-shot)" if zs else "")
        gen[str(name)] = {
            "res": g,
            "curves": read(root / str(name) / "generated_curves.nc"),
            "stats": read(root / str(name) / "generated_stats.nc"),
            "meta": title,
        }
    if gen:
        plot_generated(gen, figures / "rollout_generated_init.pdf")
        if extras:
            (tables / "rollout_generated_init.tex").write_text(generated_table(gen))
    js, sd = read(root / "starts.json"), read(root / "starts.nc")
    if extras and js and sd is not None:
        plot_starts(sd, js, figures / "rollout_starts.pdf")
    print(f"Saved the figures in {figures} and the tables in {tables}")


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
