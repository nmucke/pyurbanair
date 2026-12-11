"""Compact versions of two rollout figures for the 8-page copy of the paper
(manuscripts/scales_copy_reduced): the same curves as plot_stepper_stats.py
(`spectra`, left column) and plot_stepper_starts.py (`skill`, nRMSE and
small-eddy columns; `maps_ped_barcelona`), on a smaller selection and layout.

    OMP_NUM_THREADS=4 pixi run -e dev --as-is python papers/SCALES_experiments/plot_reduced_curves.py
    ... plot_reduced_curves.py '+reduced_curves.only=[spectra,starts]'

Config: configs/scales.yaml, as the two scripts above. Reads only their caches
(nothing is recomputed while they are up to date):
  {results_dir}/rollout_figs/stats_parts/<setup>/window_XXXX.nc and
  {results_dir}/rollout_figs/paris/<case>/stats_window.nc
      the first-250-s window statistics (plot_stepper_stats.load_windows /
      load_paris): spectra E_u + E_v + E_w along y above the buildings
  {results_dir}/rollout_figs/long_reductions/<setup>/<source>.nc and
  {results_dir}/rollout_figs/paris/long_reductions/<source>.nc
      the full-length rollouts' reductions (plot_stepper_metrics.load_long of
      plot_stepper_starts.start_sources)
  {results_dir}/rollout_figs/starts_fields_barcelona_00.nc
      the start-state maps of plot_stepper_starts.cache_fields

Figures (manuscripts/scales_copy_reduced/figures/results/stepper/, PDF + PNG,
saved at their exact size):
  stepper_spectra_compact   column: spectra and their ratio to uDALES, first
                            250 s; uDALES, SCALES, SSRolling, Local-FNO
  stepper_starts_compact    column: SCALES from the uDALES start frame, a
                            generator sample and the cold start; nRMSE and
                            small-eddy energy against lead time
  stepper_starts_wide       figure*: |u|/U_in at 2 m of Barcelona 1 from the
                            three starts and the nRMSE row of starts_compact
Prints the numbers quoted in the text (nRMSE and small-eddy energy at the
first step, the lead time from which a start stays within 1 point of the
uDALES-start nRMSE).
"""

from __future__ import annotations

import logging
import pathlib
from typing import Any

import hydra
import matplotlib.pyplot as plt
import numpy as np
import plot_rollout as pr
import plot_stepper_fields as sf
import plot_stepper_metrics as psm
import plot_stepper_starts as pst
import plot_stepper_stats as pss
import style
from matplotlib import ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from omegaconf import DictConfig

REPO = pathlib.Path(__file__).resolve().parents[2]
FIGURES = REPO / "manuscripts/scales_copy_reduced/figures/results/stepper"
TRUTH = "uDALES"
SETUPS = ("realistic", "barcelona", pss.PARIS)
COL_TITLES = {
    "realistic": "UrbanTALES test",
    "barcelona": "Barcelona",
    pss.PARIS: "Paris (zero-shot)",
}
MODELS = ("SCALES", "SSRolling", "Local-FNO")
# The spectra of each column: display name of plot_stepper_stats -> (model, dashed).
SPECTRA_SOURCES = {
    "realistic": {m: (m, False) for m in MODELS},
    "barcelona": {f"{m} (fine-tuned)": (m, False) for m in MODELS}
    | {"SCALES (zero-shot)": ("SCALES", True)},
    pss.PARIS: {f"{m} (zero-shot)": (m, False) for m in MODELS},
}
# The starts of each column: plot_stepper_starts.start_sources key -> start kind (KINDS).
START_KEYS = {
    "realistic": {
        "uDALES start": "uDALES init",
        "generator start": "generated init 0",
        "cold start": "cold init",
    },
    "barcelona": {
        f"{k} (fine-tuned)": v
        for k, v in {
            "uDALES start": "uDALES init",
            "generator start": "generated init 0",
            "cold start": "cold init",
        }.items()
    },
    pss.PARIS: {
        f"{k} (zero-shot)": v
        for k, v in {
            "uDALES start": "uDALES init",
            "generator start": "generated init 0",
            "cold start": "cold init",
        }.items()
    },
}
TIME_MEAN = psm.REFS["Climatology"]  # "Time mean"
NRMSE_LIM = (0.0, 30.0)
EDDY_LIM = (-15.0, 2.0)
K16, K32 = 2 * np.pi / 16, 2 * np.pi / 32
TICK = 6.5
LABEL = 7.0
GREY_TEXT = "#6A6A6A"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def save(fig: plt.Figure, name: str) -> None:
    """PDF + PNG at the exact figure size (no tight bounding box)."""
    path = FIGURES / f"{name}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"savefig.bbox": "standard"}):  # style.apply_style sets "tight"
        fig.savefig(path)
        fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    print(f"saved {path}", flush=True)


def axes_at(
    fig: plt.Figure, x: float, y: float, w: float, h: float, **kw: Any
) -> plt.Axes:
    """Axes at (x, y) inches from the top left, w x h inches."""
    W, H = fig.get_size_inches()
    return fig.add_axes((x / W, 1 - (y + h) / H, w / W, h / H), **kw)


def ticks(ax: plt.Axes) -> None:
    ax.tick_params(labelsize=TICK, pad=1.5, length=2.0, width=0.5)


def band_marks(ax: plt.Axes) -> None:
    """The small-eddy band (16-32 m) lightly shaded, the wavelengths below 16 m
    lightly hatched (plot_ae.spectrum_marks without the 128 m line)."""
    tr = ax.get_xaxis_transform()
    ax.axvspan(K32, K16, color="#000000", alpha=0.06, lw=0, zorder=0)
    ax.add_artist(
        Rectangle(
            (K16, 0),
            1e3 * K16,
            1,
            transform=tr,
            facecolor="none",
            edgecolor="#D8D8D8",
            hatch="//////",
            hatch_linewidth=0.3,
            lw=0,
            zorder=0,
        )
    )


def spectrum_line(model: str | None, dashed: bool) -> dict:
    if model is None:
        return dict(color=style.SOURCE_COLORS["real"], lw=0.9, ls="-", zorder=5)
    d = pr.line(model)
    return dict(
        color=d["color"],
        lw=0.8,
        ls=pr.ZERO_SHOT_LS if dashed else "-",
        zorder=4 if model == "SCALES" else 3,
    )


def start_line(kind: str) -> dict:
    return dict(
        color=pst.KINDS[kind][1],
        lw=0.9,
        ls="-",
        zorder=4 if kind == "uDALES init" else 3,
    )


def time_axis(
    ax: plt.Axes, t_end: float, label: bool = True, long_label: bool = True
) -> None:
    """Logarithmic lead time from the first step (5 s) to the rollout's end,
    ticks at 5 s, 50 s, 5 min and 50 min (unlabelled without `long_label`,
    where it would crowd the next panel's 5 s); a faint line at 250 s."""
    ax.set_xscale("log")
    ax.set_xlim(psm.DT, t_end)
    tk = {5: "5 s", 50: "50 s", 300: "5 min", 3000: "50 min" if long_label else ""}
    ax.set_xticks([t for t in tk if t <= t_end])
    ax.set_xticklabels([lab for t, lab in tk.items() if t <= t_end] if label else [])
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.axvline(psm.T_TABLE, color="#E2E2E2", lw=0.4, zorder=0)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def spectra_curves(
    cfg: DictConfig,
) -> dict[str, dict[str | None, tuple[np.ndarray, np.ndarray]]]:
    """setup -> {display name (uDALES: None) -> (k, E)}: plot_stepper_stats.
    pooled_spectrum over the first 250 s above the buildings (the left column
    of stepper_stats_spectra), for the sources of SPECTRA_SOURCES."""
    out = {}
    for setup in SETUPS:
        windows = (
            pss.load_paris(cfg)[0]
            if setup == pss.PARIS
            else pss.load_windows(cfg, setup, 1)
        )
        have = {str(s) for s in windows[0].source.values}
        names = [TRUTH, *[n for n in SPECTRA_SOURCES[setup] if n in have]]
        missing = set(SPECTRA_SOURCES[setup]) - have
        if missing:
            logging.warning("%s: no window statistics of %s", setup, sorted(missing))
        out[setup] = {
            (None if n == TRUTH else n): pss.pooled_spectrum(
                windows, n, "y", "above", None
            )
            for n in names
        }
        out[setup]["_n"] = len(windows)  # type: ignore[assignment]
    return out


def start_curves(cfg: DictConfig) -> dict[str, dict[str, Any]]:
    """setup -> {start kind | TIME_MEAN -> load_long curves}, as
    plot_stepper_starts.fig_start_long (generator: draws averaged)."""
    out = {}
    for setup in SETUPS:
        srcs = pst.start_sources(cfg, setup)
        keep = {key: srcs[key] for key in START_KEYS[setup] if key in srcs}
        curves = psm.load_long(cfg, setup, keep | {TIME_MEAN: ["Climatology"]})
        out[setup] = {START_KEYS[setup][k]: curves[k] for k in keep} | {
            TIME_MEAN: curves[TIME_MEAN]
        }
        out[setup]["_draws"] = len(
            srcs.get(
                next(k for k in START_KEYS[setup] if k.startswith("generator")), []
            )
        )
    return out


def mean_std(c: Any, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lead time (s) and the trajectory mean and std of the log_smooth'ed
    curves (plot_stepper_metrics.long_figure)."""
    v = psm.log_smooth(c[key].values)
    with np.errstate(all="ignore"):
        return c.lead.values * psm.DT, np.nanmean(v, axis=0), np.nanstd(v, axis=0)


# ---------------------------------------------------------------------------
# Figure 1: spectra
# ---------------------------------------------------------------------------


def fig_spectra(data: dict) -> None:
    W, H = style.COLUMN_WIDTH, 2.3
    left, right, gap = 0.43, 0.04, 0.07
    pw = (W - left - right - 2 * gap) / 3
    y_top, h_top, vgap, h_rat = 0.4, 1.05, 0.05, 0.5
    fig = plt.figure(figsize=(W, H))
    ks = [k for s in ("realistic", "barcelona") for k in (data[s][None][0],)]
    k_lim = (min(k[0] for k in ks), max(k[-1] for k in ks))
    lo = min(
        np.nanmin(e[1])
        for d in data.values()
        for n, e in d.items()
        if n != "_n" and (n is None or not psm.is_lfno(n))
    )
    hi = max(
        np.nanmax(e[1])
        for d in data.values()
        for n, e in d.items()
        if n != "_n" and (n is None or not psm.is_lfno(n))
    )
    top = bottom = None
    for j, setup in enumerate(SETUPS):
        x = left + j * (pw + gap)
        ax = axes_at(fig, x, y_top, pw, h_top, sharey=top)
        axr = axes_at(fig, x, y_top + h_top + vgap, pw, h_rat, sharex=ax, sharey=bottom)
        top, bottom = top or ax, bottom or axr
        k, et = data[setup][None]
        for name, (model, dashed) in SPECTRA_SOURCES[setup].items():
            if name not in data[setup]:
                continue
            kk, e = data[setup][name]
            st = spectrum_line(model, dashed)
            ax.loglog(kk, e, **st)
            axr.loglog(kk, e / et, **st)
        ax.loglog(k, et, **spectrum_line(None, False))
        axr.axhline(1.0, color=style.SOURCE_COLORS["real"], lw=0.5, zorder=1)
        for a in (ax, axr):
            band_marks(a)
            a.set_xlim(*k_lim)
            ticks(a)
        ax.set_ylim(lo / 2, hi * 6)
        ax.yaxis.set_major_locator(ticker.LogLocator(numticks=4))
        ax.yaxis.set_minor_locator(ticker.NullLocator())
        axr.set_ylim(0.1, 10)
        axr.set_yticks([0.1, 1, 10])
        axr.set_yticklabels(["0.1", "1", "10"])
        axr.yaxis.set_minor_locator(ticker.NullLocator())
        axr.xaxis.set_major_locator(ticker.LogLocator(numticks=4))
        axr.xaxis.set_minor_locator(ticker.NullLocator())
        ax.tick_params(labelbottom=False)
        if j:
            ax.tick_params(labelleft=False)
            axr.tick_params(labelleft=False)
        ax.set_title(COL_TITLES[setup], fontsize=LABEL, pad=2)
        if j == 0:
            ax.set_ylabel(r"$E(k_y)$ (m$^3$/s$^2$)", fontsize=LABEL, labelpad=1)
            axr.set_ylabel("ratio", fontsize=LABEL, labelpad=1)
            ax.text(
                K32 * 0.94,
                0.98,
                "16–32 m",
                transform=ax.get_xaxis_transform(),
                fontsize=TICK,
                color=GREY_TEXT,
                ha="right",
                va="top",
            )
    fig.text(
        (left + 1.5 * pw + gap) / W,
        0.02 / H,
        r"$k_y$ (rad/m)",
        ha="center",
        va="bottom",
        fontsize=LABEL,
    )
    hs = [Line2D([], [], label=TRUTH, **spectrum_line(None, False))]
    hs += [
        Line2D([], [], label=m, **(spectrum_line(m, False) | dict(lw=1.0)))
        for m in MODELS
    ]
    hs.append(
        Line2D(
            [],
            [],
            label="SCALES zero-shot (Barcelona)",
            **(spectrum_line("SCALES", True) | dict(lw=1.0)),
        )
    )
    fig.legend(
        handles=hs,
        loc="upper center",
        bbox_to_anchor=((left + 1.5 * pw + gap) / W, 1.0),
        ncol=3,
        fontsize=TICK,
        handlelength=1.8,
        columnspacing=0.9,
        handletextpad=0.4,
        labelspacing=0.15,
        borderaxespad=0.1,
    )
    save(fig, "stepper_spectra_compact")


# ---------------------------------------------------------------------------
# Figure 2 / 3: the three start states
# ---------------------------------------------------------------------------


def starts_row(
    fig: plt.Figure,
    data: dict,
    key: str,
    xs: list[float],
    y: float,
    pw: float,
    h: float,
    xlabels: bool,
    titles: bool,
    long_label: bool = True,
) -> list[plt.Axes]:
    """One row (nRMSE or small_eddy_db) of the start-state curves, a panel
    per setup at xs; shared y."""
    axes: list[plt.Axes] = []
    for j, setup in enumerate(SETUPS):
        ax = axes_at(fig, xs[j], y, pw, h, sharey=axes[0] if axes else None)
        d = data[setup]
        t_end = (
            max(float(c.lead.values[-1]) for n, c in d.items() if n != "_draws")
            * psm.DT
        )
        for kind in [k for k in pst.KINDS if k in d]:
            t, m, s = mean_std(d[kind], key)
            st = start_line(kind)
            ax.plot(t, m, **st)
            ax.fill_between(
                t,
                m - s,
                m + s,
                color=st["color"],
                alpha=0.1,
                lw=0,
                zorder=st["zorder"] - 0.5,
            )
        if key == "nrmse":
            t, m, _ = mean_std(d[TIME_MEAN], key)
            ax.plot(t, m, color="#7A7A7A", lw=0.6, ls=(0, (5, 1.2, 1, 1.2)), zorder=2)
            ax.set_ylim(*NRMSE_LIM)
            ax.yaxis.set_major_locator(ticker.MultipleLocator(10))
        else:
            ax.axhline(0.0, color=style.SOURCE_COLORS["real"], lw=0.5, zorder=1)
            ax.set_ylim(*EDDY_LIM)
            ax.set_yticks([-15, -10, -5, 0])
        time_axis(ax, t_end, xlabels, long_label)
        ticks(ax)
        if j:
            ax.tick_params(labelleft=False)
        if titles:
            ax.set_title(COL_TITLES[setup], fontsize=LABEL, pad=2)
        axes.append(ax)
    return axes


def start_handles() -> list[Line2D]:
    hs = [
        Line2D([], [], label=pst.KINDS[k][0], **(start_line(k) | dict(lw=1.1)))
        for k in ("uDALES init", "generated init 0", "cold init")
    ]
    return hs + [
        Line2D(
            [], [], label="time mean", color="#7A7A7A", lw=0.8, ls=(0, (5, 1.2, 1, 1.2))
        )
    ]


def fig_starts(data: dict) -> None:
    W, H = style.COLUMN_WIDTH, 2.5
    left, right, gap = 0.41, 0.04, 0.2
    pw = (W - left - right - 2 * gap) / 3
    xs = [left + j * (pw + gap) for j in range(3)]
    y0, h, vgap = 0.33, 0.9, 0.08
    fig = plt.figure(figsize=(W, H))
    a = starts_row(fig, data, "nrmse", xs, y0, pw, h, xlabels=False, titles=True)
    b = starts_row(
        fig, data, "small_eddy_db", xs, y0 + h + vgap, pw, h, xlabels=True, titles=False
    )
    a[0].set_ylabel("nRMSE (%)", fontsize=LABEL, labelpad=2)
    b[0].set_ylabel(
        "small-eddy\nenergy (dB)", fontsize=LABEL, labelpad=1, linespacing=1.0
    )
    fig.text(
        (left + 1.5 * pw + gap) / W,
        0.02 / H,
        "lead time",
        ha="center",
        va="bottom",
        fontsize=LABEL,
    )
    fig.legend(
        handles=start_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        fontsize=TICK,
        handlelength=1.6,
        columnspacing=0.8,
        handletextpad=0.4,
        borderaxespad=0.1,
    )
    save(fig, "stepper_starts_compact")


MAP_ROWS = [
    (TRUTH, "uDALES"),
    ("generated__SCALES (fine-tuned)_draw0", "SCALES,\ngenerator\nstart"),
    ("cold__SCALES (fine-tuned)", "SCALES,\ncold\nstart"),
]
MAP_LEADS = [0, 10, 50]


def fig_starts_wide(cfg: DictConfig, data: dict) -> None:
    """Left: |u|/U_in at 2 m of Barcelona 1 (plot_stepper_starts.
    maps_ped_barcelona's cache: SCALES fine-tuned) at 0, 50 and 250 s; right:
    both rows of stepper_starts_compact."""
    results = REPO / cfg.results_dir
    c = sf.cached(
        results
        / "rollout_figs"
        / f"starts_fields_barcelona_{sf.TRAJ['barcelona']:02d}.nc",
        False,
        lambda p: pst.cache_fields(cfg, "barcelona", p),
    )
    k = sf.Case("barcelona", c, sf.angle_of(results, "barcelona", sf.TRAJ["barcelona"]))
    W, H = style.TEXT_WIDTH, 2.7
    fig = plt.figure(figsize=(W, H))
    aspect = k.c.sizes["y"] / k.c.sizes["x"]
    head, lab_w, mgap, bottom = 0.3, 0.5, 0.03, 0.03
    mh = (H - head - bottom - 2 * mgap) / 3
    mw = mh / aspect
    lo, hi = sf.LIM["speed"][0]
    fluid = k.fluid(0)
    im = None
    for j, lead in enumerate(MAP_LEADS):
        x = lab_w + j * (mw + mgap)
        for r, (src, lab) in enumerate(MAP_ROWS):
            ax = axes_at(fig, x, head + r * (mh + mgap), mw, mh)
            im = (
                sf.panel(
                    ax,
                    sf.speed(k.plane(src, lead, 0), 0) / k.u_in,
                    fluid,
                    style.CMAP_SPEED,
                    lo,
                    hi,
                    k.extent,
                )
                or im
            )
            if r == 0:
                ax.set_title(sf.tlabel(lead), fontsize=LABEL, pad=2)
                if j == 0:
                    pst.inflow_arrow(ax, k.angle)
            if j == 0:
                fig.text(
                    (lab_w - 0.05) / W,
                    1 - (head + r * (mh + mgap) + mh / 2) / H,
                    lab,
                    ha="right",
                    va="center",
                    fontsize=LABEL,
                    multialignment="center",
                    linespacing=1.0,
                )
    grid_h = 3 * mh + 2 * mgap
    fig.text(
        (lab_w + 1.5 * mw + mgap) / W,
        1 - 0.02 / H,
        "Barcelona, $z = 2$ m",
        ha="center",
        va="top",
        fontsize=LABEL,
    )
    xc = lab_w + 3 * mw + 2 * mgap + 0.05
    cax = axes_at(fig, xc, head + 0.1 * grid_h, 0.06, 0.8 * grid_h)
    cb = fig.colorbar(im, cax=cax, extend="max")
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(width=0.4, length=2, labelsize=TICK, pad=1)
    cb.set_ticks([0, 0.4, 0.8, 1.2])
    cb.set_label(sf.SPEED_N, fontsize=LABEL, labelpad=2)
    # Right: both rows of stepper_starts_compact ("50 min" unlabelled: no crowding).
    x0 = xc + 0.06 + 0.78
    right, gap = 0.04, 0.1
    pw = (W - x0 - right - 2 * gap) / 3
    xs = [x0 + j * (pw + gap) for j in range(3)]
    y0, vgap = 0.36, 0.09
    h = (H - y0 - vgap - 0.3) / 2
    a = starts_row(
        fig, data, "nrmse", xs, y0, pw, h, xlabels=False, titles=True, long_label=False
    )
    b = starts_row(
        fig,
        data,
        "small_eddy_db",
        xs,
        y0 + h + vgap,
        pw,
        h,
        xlabels=True,
        titles=False,
        long_label=False,
    )
    a[0].set_ylabel("nRMSE (%)", fontsize=LABEL, labelpad=2)
    b[0].set_ylabel(
        "small-eddy\nenergy (dB)", fontsize=LABEL, labelpad=1, linespacing=1.0
    )
    fig.text(
        (x0 + 1.5 * pw + gap) / W,
        0.02 / H,
        "lead time",
        ha="center",
        va="bottom",
        fontsize=LABEL,
    )
    fig.legend(
        handles=start_handles(),
        loc="upper center",
        bbox_to_anchor=((x0 + 1.5 * pw + gap) / W, 1.0),
        ncol=4,
        fontsize=TICK,
        handlelength=1.6,
        columnspacing=0.8,
        handletextpad=0.4,
        borderaxespad=0.1,
    )
    save(fig, "stepper_starts_wide")


# ---------------------------------------------------------------------------
# Figure 4: skill of the models from the uDALES start frame
# ---------------------------------------------------------------------------

# The models of each column: plot_stepper_metrics.model_sources name -> (model, dashed).
SKILL_SOURCES = {
    "realistic": {m: (m, False) for m in MODELS},
    "barcelona": {f"{m} (fine-tuned)": (m, False) for m in MODELS}
    | {"SCALES (zero-shot)": ("SCALES", True)},
    pss.PARIS: {f"{m} (zero-shot)": (m, False) for m in MODELS},
}
PERSIST = psm.REFS["Persistence"]
REF_STYLE = {
    TIME_MEAN: dict(color="#7A7A7A", lw=0.6, ls=(0, (5, 1.2, 1, 1.2)), zorder=2),
    PERSIST: dict(color="#9AA6AC", lw=0.7, ls=(0, (1, 1.2)), zorder=2),
}


def skill_curves(cfg: DictConfig) -> dict[str, dict[str, Any]]:
    """setup -> {model_sources name | reference -> load_long curves} (as
    plot_stepper_metrics.fig_long)."""
    out = {}
    for setup in SETUPS:
        srcs = psm.model_sources(cfg, setup)
        keep = {n: srcs[n] for n in SKILL_SOURCES[setup] if n in srcs}
        missing = set(SKILL_SOURCES[setup]) - set(keep)
        if missing:
            logging.warning("%s: no full-length rollouts of %s", setup, sorted(missing))
        out[setup] = psm.load_long(
            cfg, setup, keep | {v: [k] for k, v in psm.REFS.items()}
        )
    return out


def fig_skill(data: dict) -> None:
    W, H = style.COLUMN_WIDTH, 2.4
    left, right, gap = 0.42, 0.04, 0.09
    pw = (W - left - right - 2 * gap) / 3
    xs = [left + j * (pw + gap) for j in range(3)]
    y0, h, vgap = 0.4, 0.82, 0.08
    fig = plt.figure(figsize=(W, H))
    rows: dict[str, list[plt.Axes]] = {"nrmse": [], "acc": []}
    for r, key in enumerate(rows):
        for j, setup in enumerate(SETUPS):
            d = data[setup]
            ax = axes_at(
                fig,
                xs[j],
                y0 + r * (h + vgap),
                pw,
                h,
                sharey=rows[key][0] if rows[key] else None,
            )
            t_end = max(float(c.lead.values[-1]) for c in d.values()) * psm.DT
            for name, (model, dashed) in SKILL_SOURCES[setup].items():
                if name not in d:
                    continue
                t, m, sd = mean_std(d[name], key)
                st = spectrum_line(model, dashed) | dict(lw=0.75)
                ax.plot(t, m, **st)
                if model != "Local-FNO" and not dashed:
                    ax.fill_between(
                        t,
                        m - sd,
                        m + sd,
                        color=st["color"],
                        alpha=0.1,
                        lw=0,
                        zorder=st["zorder"] - 0.5,
                    )
            if key == "nrmse":
                for ref in (TIME_MEAN, PERSIST):
                    t, m, _ = mean_std(d[ref], key)
                    ax.plot(t, m, **REF_STYLE[ref])
                ax.set_ylim(0, 25)
                ax.yaxis.set_major_locator(ticker.MultipleLocator(10))
            else:
                ax.axhline(0.5, color="#BBBBBB", lw=0.5, zorder=1)
                ax.set_ylim(0, 1)
                ax.set_yticks([0, 0.5, 1])
                ax.set_yticklabels(["0", "0.5", "1"])
            time_axis(ax, t_end, key == "acc", long_label=False)
            ticks(ax)
            if j:
                ax.tick_params(labelleft=False)
            if r == 0:
                ax.set_title(COL_TITLES[setup], fontsize=LABEL, pad=2)
            rows[key].append(ax)
    rows["nrmse"][0].set_ylabel("nRMSE (%)", fontsize=LABEL, labelpad=2)
    rows["acc"][0].set_ylabel(
        "anomaly\ncorrelation", fontsize=LABEL, labelpad=2, linespacing=1.0
    )
    fig.text(
        (left + 1.5 * pw + gap) / W,
        0.02 / H,
        "lead time",
        ha="center",
        va="bottom",
        fontsize=LABEL,
    )
    hs = [
        Line2D([], [], label=m, **(spectrum_line(m, False) | dict(lw=1.0)))
        for m in MODELS
    ]
    hs.append(
        Line2D(
            [],
            [],
            label="SCALES zero-shot (Barcelona)",
            **(spectrum_line("SCALES", True) | dict(lw=1.0)),
        )
    )
    hs += [
        Line2D([], [], label="time mean", **(REF_STYLE[TIME_MEAN] | dict(lw=0.8))),
        Line2D([], [], label="persistence", **(REF_STYLE[PERSIST] | dict(lw=0.9))),
    ]
    fig.legend(
        handles=hs,
        loc="upper center",
        bbox_to_anchor=((left + 1.5 * pw + gap) / W, 1.0),
        ncol=3,
        fontsize=TICK,
        handlelength=1.6,
        columnspacing=0.8,
        handletextpad=0.4,
        labelspacing=0.15,
        borderaxespad=0.1,
    )
    save(fig, "stepper_skill_compact")


def report_skill(data: dict) -> None:
    print("\n== skill (uDALES start frame) ==")
    for setup, d in data.items():
        tm_t, tm, _ = mean_std(d[TIME_MEAN], "nrmse")
        for name in SKILL_SOURCES[setup]:
            if name not in d:
                continue
            c = d[name]
            t, m, _ = mean_std(c, "nrmse")
            raw = np.nanmean(c["nrmse"].values, 0)
            below = m < tm
            first_above = int(np.argmin(below)) if not below.all() else None
            last_below = np.nonzero(below)[0]
            acc_t, acc, _ = mean_std(c, "acc")
            a_bad = np.nonzero(acc < 0.5)[0]
            print(
                f"{setup:9s} {name:24s} n_traj {c.sizes['traj']}; below time mean until "
                + (
                    f"{t[first_above - 1]:.0f} s (first above at {t[first_above]:.0f} s)"
                    if first_above
                    else "the end"
                )
                + (
                    f", last below at {t[last_below[-1]]:.0f} s"
                    if len(last_below)
                    else ""
                )
                + f"; nRMSE 50 s {m[9]:.1f} (raw {raw[9]:.1f}), 250 s {m[49]:.1f} (raw {raw[49]:.1f})"
                + f"; smoothed max {np.nanmax(m):.1f}, min {np.nanmin(m):.1f}"
                + f"; ACC smoothed min {np.nanmin(acc):.2f}"
                + (
                    f"; ACC first < 0.5 at {acc_t[a_bad[0]]:.0f} s"
                    if len(a_bad)
                    else "; ACC stays >= 0.5"
                )
            )
            if setup == "barcelona":
                sel = (c.lead.values * psm.DT) > 1800
                print(
                    f"          last half hour (leads {int(c.lead.values[sel][0])}-{int(c.lead.values[-1])}): "
                    f"mean nRMSE {np.nanmean(raw[sel]):.2f} %"
                )
        print(
            f"{setup:9s} time mean smoothed {np.nanmin(tm):.1f}-{np.nanmax(tm):.1f}; persistence 50 s "
            f"{mean_std(d[PERSIST], 'nrmse')[1][9]:.1f}, 250 s {mean_std(d[PERSIST], 'nrmse')[1][49]:.1f}"
        )
        if setup == "barcelona":
            sel = (d[TIME_MEAN].lead.values * psm.DT) > 1800
            print(
                f"          last half hour time mean {np.nanmean(np.nanmean(d[TIME_MEAN]['nrmse'].values, 0)[sel]):.2f} %"
            )


# ---------------------------------------------------------------------------
# Numbers for the text
# ---------------------------------------------------------------------------


def report(spec: dict, starts: dict) -> None:
    from compute_rollout_aligned import band_db

    print("\n== spectra (first 250 s, above the buildings) ==")
    for setup, d in spec.items():
        k, et = d[None]
        print(
            f"{setup}: {d['_n']} trajectories, {len(k)} wavenumbers {k[0]:.4f}-{k[-1]:.4f} rad/m"
        )
        for name in SPECTRA_SOURCES[setup]:
            if name in d:
                kk, e = d[name]
                r = e / et
                band = (kk > K32) & (kk <= K16 * (1 + 1e-9))
                print(
                    f"  {name:24s} pooled band dB {band_db(kk, e, et):+.2f}; ratio in band {r[band].min():.3f}-{r[band].max():.3f};"
                    f" ratio range {np.nanmin(r):.3f}-{np.nanmax(r):.3f}; below 0.1: {int((r < 0.1).sum())}, above 10: {int((r > 10).sum())}"
                )
    print("\n== starts ==")
    for setup, d in starts.items():
        print(f"{setup}: generator draws averaged {d['_draws']}")
        ref_t, ref_m, _ = mean_std(d["uDALES init"], "nrmse")
        for kind in [k for k in pst.KINDS if k in d]:
            c = d[kind]
            raw = c["nrmse"].values
            print(
                f"  {kind:18s} n_traj {c.sizes['traj']}, leads {int(c.lead.values[0])}-{int(c.lead.values[-1])};"
                f" small-eddy levels {c.attrs.get('small_eddy_levels')}"
            )
            print(
                f"    nRMSE lead 1 (5 s): {np.nanmean(raw[:, 0]):.1f} +- {np.nanstd(raw[:, 0]):.1f} %;"
                f" lead 10 (50 s): {np.nanmean(raw[:, 9]):.1f} %; lead 50 (250 s): {np.nanmean(raw[:, 49]):.1f} %;"
                f" max of the smoothed mean: {np.nanmax(mean_std(c, 'nrmse')[1]):.1f} %"
            )
            se = c["small_eddy_db"].values
            print(
                f"    small-eddy dB lead 1: {np.nanmean(se[:, 0]):+.2f} +- {np.nanstd(se[:, 0]):.2f};"
                f" lead 10: {np.nanmean(se[:, 9]):+.2f}; lead 50: {np.nanmean(se[:, 49]):+.2f}"
            )
            if kind != "uDALES init":
                t, m, _ = mean_std(c, "nrmse")
                diff = np.abs(m - ref_m)
                first = np.argmax(diff < 1) if (diff < 1).any() else None
                bad = np.nonzero(diff >= 1)[0]
                stay = bad[-1] + 1 if len(bad) else 0
                print(
                    (
                        f"    within 1 pt of uDALES start (smoothed means): first at {t[first]:.0f} s"
                        if first is not None
                        else "    never within 1 pt"
                    ),
                    end="",
                )
                print(
                    f"; stays within from {t[stay]:.0f} s"
                    if stay < len(t)
                    else "; does not stay within"
                )
                # unsmoothed trajectory means too
                rm = np.nanmean(raw, 0) - np.nanmean(
                    d["uDALES init"]["nrmse"].values, 0
                )
                bad = np.nonzero(np.abs(rm) >= 1)[0]
                stay = bad[-1] + 1 if len(bad) else 0
                print(
                    f"    (unsmoothed: stays within from {t[stay]:.0f} s)"
                    if stay < len(t)
                    else "    (unsmoothed: never stays)"
                )
                out = m > NRMSE_LIM[1]
                if out.any():
                    print(
                        f"    clipped above {NRMSE_LIM[1]:.0f} %: until {t[np.nonzero(out)[0][-1]]:.0f} s"
                    )
                out = m < EDDY_LIM[0]
        t, m, _ = mean_std(d[TIME_MEAN], "nrmse")
        print(
            f"  time mean nRMSE (smoothed): {np.nanmin(m):.1f}-{np.nanmax(m):.1f} %; lead 1 {m[0]:.1f} %"
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(cfg: DictConfig) -> None:
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    style.apply_style()
    opts = cfg.get("reduced_curves", {}) or {}
    only = set(opts.get("only", []) or [])
    psm.read_inflow(cfg)
    spec = spectra_curves(cfg) if not only or "spectra" in only else {}
    starts = start_curves(cfg) if not only or only & {"starts", "wide"} else {}
    skill = skill_curves(cfg) if not only or "skill" in only else {}
    if spec:
        fig_spectra(spec)
    if starts and (not only or "starts" in only):
        fig_starts(starts)
    if starts and (not only or "wide" in only):
        fig_starts_wide(cfg, starts)
    if skill:
        fig_skill(skill)
        report_skill(skill)
    report(spec, starts)


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
