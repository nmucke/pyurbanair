"""Figures: error and skill of the time-stepper rollouts against lead time.

    OMP_NUM_THREADS=4 pixi run -e dev --as-is python papers/SCALES_experiments/plot_stepper_metrics.py
    # only some figures
    ... plot_stepper_metrics.py '+stepper_metrics.only=[skill,energy]'

Config: configs/scales.yaml (`results_dir`, `split`, `rollout_extra`). Reads:

  {results_dir}/rollout/<setup>/      the 50-step rollouts' scores
                                      (plot_rollout.read_setup: per_sample/,
                                      skill/, models.yaml)
  {rollout_extra.bulk_dir}/<setup>/<source>/traj_XX.nc
                                      the full-length rollouts' reductions
                                      (compute_rollout_extra.py), reduced once
                                      per folder (`reduce_source`) into
                                      {results_dir}/rollout_figs/long_reductions/
                                      and again whenever a folder's files change;
                                      without the raw folders (moved away) the
                                      cache is used as is
  Paris (paris.py; rows "Paris (zero-shot)" of skill, energy, height, wall):
    {rollout_extra.bulk_dir}/<case>/<folder>/traj_00.nc of the three cases,
                                      the trajectories 0, 1, 2 of setup PARIS,
                                      reduced into {results_dir}/rollout_figs/paris/long_reductions/
    {results_dir}/rollout_figs/paris/<case>/heat.nc
                                      rmse_level / rmse_wall of leads 1..50
                                      (compute_paris_long.py); the Paris row of
                                      height / wall is left out until it exists
  {results_dir}/rollout_figs/summary/rollout_extra/
                                      compute_rollout_extra.py's summaries
                                      (curves.nc, starts.nc, inlet.nc, cost.json)
                                      for stability, starts, inlet and cost;
                                      falls back to {results_dir}/rollout_extra/

Definitions follow the metrics appendix (manuscripts/scales_copy/appendices/
metrics.tex) and carry the names of the rollout table: the nRMSE of a state is
in % of that state's inflow speed U_n; the anomaly correlation is about the
uDALES trajectory mean; the small-eddy energy is the table's
(compute_rollout_aligned.band_db: E_u + E_v + E_w on fully fluid spanwise
lines, 16-32 m band, dB relative to uDALES) of every state; the TKE is about
each source's own block mean. Lines are means over the trajectories, bands
+- one std across trajectories (solid lines and Paris; none for Local-FNO). Colour =
model in the order SCALES-S, SCALES, SSRolling, Local-FNO; solid = fine-tuned
or UrbanTALES, dashed = zero-shot; dotted / dash-dotted = the references.

Full-length figures (`skill`, `energy`; twins in plot_stepper_starts.py): one
row per setup to the end of its rollouts, logarithmic lead time, a line at
250 s (the rollout table's window). Data that a later run adds are picked up by
rerunning:
  <bulk>/barcelona/<model> (zero-shot)/   further zero-shot models (dashed)
  <bulk>/<setup>/<source>/traj_XX_spectra.nc, <bulk>/<setup>/truth/traj_XX_spectra.nc
      per lead the spanwise spectrum summed over all levels above the
      buildings and `tke` (`read_spectra`): the small-eddy energy then uses
      all those levels instead of the canopy-top level k_c (the only one in
      traj_XX.nc; the panel is marked provisional), and the TKE is a curve
      instead of one value per block (block_cov)

Figures (manuscripts/scales_copy/figures/results/stepper/stepper_metrics_*.pdf + .png):
  skill              full length: nRMSE, anomaly correlation, small-eddy energy
  energy             full length: kinetic energy, TKE and peak speed over uDALES'
  skill_score        skill relative to the time-mean and persistence forecasts
  components         per-component nRMSE and ACC vs lead
  physical           vorticity error, divergence, TKE and integral-length ratio vs lead
  height             nRMSE by height and lead (heat maps per model)
  wall               nRMSE by wall distance and lead (heat maps per model)
  seen_unseen        UrbanTALES: seen vs unseen layouts, per trajectory
  per_trajectory     nRMSE at 50 s and 250 s of every trajectory
  barcelona_regimes  Barcelona, 50 steps: zero-shot vs fine-tuned per model
  stability          full-length rollouts: fluctuation energy and peak speed per trajectory
  starts             start-frame sensitivity
  inlet              inlet-turbulence modes
  cost               accuracy vs inference cost
  scorecard          the rollout-table metrics of the 50-step rollouts as a heat map
"""

from __future__ import annotations

import json
import logging
import pathlib
import warnings
from typing import Any, Sequence

import hydra
import matplotlib.pyplot as plt
import numpy as np
import paris
import plot_rollout as pr
import style
import xarray as xr
from compute_rollout_aligned import band_db
from make_rollout_tables_scales_copy import align, aligned, div_ratio
from matplotlib import colors as mcolors
from matplotlib import ticker
from matplotlib.lines import Line2D
from omegaconf import DictConfig

REPO = pathlib.Path(__file__).resolve().parents[2]
FIGURES = REPO / "manuscripts/scales_copy/figures/results/stepper"
PREFIX = "stepper_metrics_"
ORDER = ["SCALES-S", "SCALES", "SSRolling", "Local-FNO"]
TITLES = {"realistic": "UrbanTALES test", "barcelona": "Barcelona"}
# Paris (paris.py): one more row of the full-length and heat-map figures, its
# three cases taken as trajectories; every model zero-shot.
PARIS = "paris"
ROW_TITLES = TITLES | {PARIS: "Paris (zero-shot)"}
# Display names of the full-length rollouts' sources on Barcelona.
LONG_NAMES = {
    "SCALES": "SCALES (zero-shot)",
    "Local-FNO": "Local-FNO (fine-tuned)",
    "SSRolling": "SSRolling (fine-tuned)",
}
REFS = {"Persistence": "Persistence", "Climatology": "Time mean"}
NRMSE = "nRMSE (%)"
W, DT = style.TEXT_WIDTH, 5.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def order_key(name: str) -> tuple:
    base = pr.base_name(name)
    return (ORDER.index(base) if base in ORDER else 9, "fine" in name)


def sty(name: str) -> dict:
    """Colour = model; solid = fine-tuned or UrbanTALES, dashed = zero-shot.
    Dotted and dash-dotted lines are the references only (plot_rollout.REF_LINES)."""
    d = pr.line(name)
    if name not in pr.REF_LINES:
        d["ls"] = pr.ZERO_SHOT_LS if name.endswith("(zero-shot)") else "-"
    return d


def is_lfno(name: str) -> bool:
    return pr.base_name(name) == "Local-FNO"


def draw(
    ax: plt.Axes,
    t: np.ndarray,
    curves: np.ndarray,
    name: str,
    band: bool = True,
    **kw: Any,
) -> None:
    """Trajectory mean (+- std band) of (traj, lead) curves; remembered for `fit`."""
    st = sty(name) | kw
    with np.errstate(all="ignore"):
        m, s = np.nanmean(curves, axis=0), np.nanstd(curves, axis=0)
    ax.plot(t, m, **st)
    if band and not is_lfno(name) and name not in pr.REF_LINES:
        ax.fill_between(
            t,
            m - s,
            m + s,
            color=st["color"],
            alpha=0.12,
            lw=0,
            zorder=st.get("zorder", 3) - 0.5,
        )
    if not hasattr(ax, "_drawn"):
        ax._drawn = []  # type: ignore[attr-defined]
    ax._drawn.append((name, m))  # type: ignore[attr-defined]


def fit(
    ax: plt.Axes,
    lo: float | None = 0.0,
    pad: float = 1.12,
    include: Sequence[float] = (),
) -> None:
    """y range of the curves other than Local-FNO; a note if it leaves the axis."""
    drawn = getattr(ax, "_drawn", [])
    vals = [m[np.isfinite(m)] for n, m in drawn if not is_lfno(n)]
    vals = (
        np.concatenate([*vals, np.asarray(include, float)])
        if vals
        else np.asarray(include, float)
    )
    if ax.get_yscale() == "log":
        a, b = vals[vals > 0].min() / pad, vals.max() * pad
    else:
        b = vals.max() + (pad - 1) * (
            vals.max() - min(vals.min(), lo if lo is not None else vals.min())
        )
        a = lo if lo is not None else vals.min() - (pad - 1) * (vals.max() - vals.min())
    ax.set_ylim(a, b)
    out = any(
        is_lfno(n) and np.isfinite(m).any() and (np.nanmax(m) > b or np.nanmin(m) < a)
        for n, m in drawn
    )
    if out:
        pr.note(ax, "Local-FNO leaves the axis")


def handles(names: Sequence[str], refs: Sequence[str] = ()) -> list[Line2D]:
    names = [n for n in names if n not in pr.REF_LINES]
    out = [
        Line2D([], [], label=b, **sty(b))
        for b in sorted({pr.base_name(n) for n in names}, key=order_key)
    ]
    if any(n.endswith("(zero-shot)") for n in names):
        out.append(
            Line2D(
                [], [], label="zero-shot", color="#777777", ls=pr.ZERO_SHOT_LS, lw=1.0
            )
        )
        out.append(Line2D([], [], label="fine-tuned", color="#777777", ls="-", lw=1.0))
    return out + [Line2D([], [], label=r, **pr.line(r)) for r in refs]


def legend(fig: plt.Figure, hs: list[Line2D], ncol: int = 8, y: float = 1.0) -> None:
    fig.legend(
        handles=hs,
        loc="lower center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        handlelength=2.2,
        columnspacing=1.0,
        borderaxespad=0.0,
        fontsize=6.5,
    )


def row_label(ax: plt.Axes, text: str, dx: float = -30) -> None:
    ax.annotate(
        text,
        xy=(0, 0.5),
        xycoords="axes fraction",
        xytext=(dx, 0),
        textcoords="offset points",
        rotation=90,
        ha="right",
        va="center",
        fontsize=7.5,
    )


def tags(axes: Any) -> None:
    for i, ax in enumerate(np.ravel(axes)):
        ax.text(
            0.0,
            1.03,
            f"({'abcdefghijklmnopqrstuvwx'[i]})",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontweight="bold",
            fontsize=7,
        )


def labels_of(res: dict, regime: str | None = None) -> list[str]:
    labs = [
        s
        for s in res["labels"]
        if regime is None or res["names"][s].endswith(f"({regime})")
    ]
    return sorted(labs, key=lambda s: order_key(res["names"][s]))


def default_labels(res: dict, setup: str) -> list[str]:
    return labels_of(res) if setup == "realistic" else labels_of(res, "fine-tuned")


def to_nrmse(res: dict, var: str, source: str) -> np.ndarray:
    """A per_sample curve stored / u_ref in % of each state's inflow speed U_n: (sample, lead[, ...])."""
    v = res["per"][var].sel(source=source).values
    scale = (
        100 * res["u_ref"][:, None] / res["aligned"]["inflow_speed"].values
    )  # (sample, lead)
    return v * scale.reshape(*scale.shape, *([1] * (v.ndim - 2)))


def lead_time(res: dict) -> np.ndarray:
    return res["per"]["lead_time"].values


def save(fig: plt.Figure, name: str) -> None:
    style.save(fig, FIGURES / f"{PREFIX}{name}.pdf")


INFLOW: dict[str, np.ndarray] = (
    {}
)  # setup -> (trajectory, frame) inflow speed, filled in run()


def per_state(
    setup: str, nrmse: np.ndarray, trajs: Sequence[int], start: int = 1
) -> np.ndarray:
    """(traj, lead) nRMSE in % of the trajectory-mean inflow speed (compute_rollout_extra.py)
    -> in % of each state's inflow speed U_n (metrics appendix); lead k is frame start + k.
    """
    out = np.array(nrmse, dtype=float)
    for i, t in enumerate(trajs):
        u = INFLOW[setup][int(t)]
        n = min(out.shape[-1], len(u) - start - 1)
        out[i, :n] = out[i, :n] * u.mean() / u[start + 1 : start + 1 + n]
    return out


def long_name(setup: str, s: str) -> str:
    return REFS.get(s, LONG_NAMES.get(s, s) if setup == "barcelona" else s)


def long_models(c: xr.Dataset, setup: str) -> list[str]:
    ms = [
        str(s)
        for s in c.source.values
        if s not in ("uDALES", "Persistence", "Climatology")
    ]
    return sorted(ms, key=lambda s: order_key(long_name(setup, s)))


# ---------------------------------------------------------------------------
# 50-step rollouts
# ---------------------------------------------------------------------------


def fig_skill_score(s50: dict) -> None:
    """1 - MSE / MSE_ref against the time-mean and the persistence forecast."""
    fig, axes = plt.subplots(2, 2, figsize=(W, 3.7), sharex=True)
    names: list[str] = []
    for r, (setup, res) in enumerate(s50.items()):
        t, sk = lead_time(res), res["skill"]
        for j, ref in enumerate((pr.TIMEMEAN, pr.PERSISTENCE)):
            ax = axes[r, j]
            den = sk["nrmse"].sel(source=ref).values ** 2
            for s in labels_of(res):
                nm = res["names"][s]
                draw(
                    ax,
                    t,
                    1 - sk["nrmse"].sel(source=s).values ** 2 / den,
                    nm,
                    band=setup == "realistic",
                )
                names.append(nm)
            ax.axhline(0, color="#555555", lw=0.6, zorder=1)
            ax.set_ylim(-1.0, 1.0)
            ax.set_xscale("log")
            ax.set_xlim(t[0], t[-1])
            if any(is_lfno(n) and np.nanmin(m) < -1 for n, m in ax._drawn):  # type: ignore[attr-defined]
                pr.note(ax, "Local-FNO leaves the axis")
            ax.set_ylabel("skill score")
        row_label(axes[r, 0], TITLES[setup])
    axes[0, 0].set_title("against the time-mean forecast", fontsize=7.5, pad=14)
    axes[0, 1].set_title("against persistence", fontsize=7.5, pad=14)
    for ax in axes[-1]:
        ax.set_xlabel("lead time (s)")
    tags(axes)
    fig.tight_layout(h_pad=1.0, w_pad=1.0)
    legend(fig, handles(names))
    save(fig, "skill_score")


def fig_components(s50: dict) -> None:
    fig, axes = plt.subplots(4, 3, figsize=(W, 6.6), sharex=True)
    names: list[str] = []
    for i, (setup, res) in enumerate(s50.items()):
        t = lead_time(res)
        for j, c in enumerate("uvw"):
            a, b = axes[2 * i, j], axes[2 * i + 1, j]
            for s in [*default_labels(res, setup), pr.PERSISTENCE]:
                nm = res["names"][s]
                draw(a, t, to_nrmse(res, f"rmse_{c}", s), nm)
                draw(b, t, res["per"][f"acc_{c}"].sel(source=s).values, nm)
                names.append(nm)
            a.set_ylabel(f"nRMSE of ${c}$ (%)")
            b.set_ylabel(f"ACC of ${c}$")
            a.set_xlim(0, t[-1])
            b.set_ylim(-0.05, 1.0)
        tops = []
        for j in range(3):
            fit(axes[2 * i, j])
            tops.append(axes[2 * i, j].get_ylim()[1])
        for j in range(3):
            axes[2 * i, j].set_ylim(0, max(tops))
        row_label(axes[2 * i, 0], TITLES[setup])
        row_label(axes[2 * i + 1, 0], TITLES[setup])
    for ax in axes[-1]:
        ax.set_xlabel("lead time (s)")
    tags(axes)
    fig.tight_layout(h_pad=0.9, w_pad=1.0)
    legend(fig, handles([n for n in names if n != "Persistence"], ["Persistence"]))
    save(fig, "components")


def fig_physical(s50: dict) -> None:
    cols = (
        ("vorticity_rmse", r"vorticity RMSE ($U_n/H$)", False),
        ("divergence_rms", "divergence ratio", False),
        ("tke", "fluctuation energy / uDALES", False),
        ("integral_length", "integral length / uDALES", False),
    )
    fig, axes = plt.subplots(2, 4, figsize=(W, 3.6), sharex=True)
    names: list[str] = []
    for r, (setup, res) in enumerate(s50.items()):
        t, per = lead_time(res), res["per"]
        for j, (key, lab, with_truth) in enumerate(cols):
            ax = axes[r, j]
            ratio = key in ("tke", "integral_length", "divergence_rms")
            for s in default_labels(res, setup) + ([pr.TRUTH] if with_truth else []):
                nm = res["names"][s]
                v = per[key].sel(source=s).values
                if ratio:
                    v = v / per[key].sel(source=pr.TRUTH).values
                else:  # stored in u_ref / H
                    v = (
                        v
                        * res["u_ref"][:, None]
                        / res["aligned"]["inflow_speed"].values
                    )
                draw(ax, t, v, nm)
                names.append(nm)
            if ratio:
                ax.axhline(1, color=style.SOURCE_COLORS["real"], lw=0.7, zorder=1)
                fit(ax, lo=None, include=(0.0, 1.1))
            else:
                fit(ax)
            ax.set_xlim(0, t[-1])
            if r == 0:
                ax.set_title(lab, fontsize=7, pad=14)
        row_label(axes[r, 0], TITLES[setup])
    for ax in axes[-1]:
        ax.set_xlabel("lead time (s)")
    tags(axes)
    fig.tight_layout(h_pad=1.0, w_pad=0.8)
    legend(fig, handles([n for n in names if n != "uDALES"], ["uDALES"]))
    save(fig, "physical")


def paris_heat(cfg: DictConfig) -> xr.Dataset | None:
    """Paris' rmse_level / rmse_wall (compute_paris_long.py) of the three
    cases (case, source, lead, bin) in % of each state's inflow speed; None
    until every case is computed."""
    paths = [paris.cache_dir(cfg, c) / "heat.nc" for c in paris.cases(cfg)]
    if not all(p.exists() for p in paths):
        print("Paris heat maps missing: run compute_paris_long.py", flush=True)
        return None
    parts = [xr.load_dataset(p) for p in paths]
    out = xr.concat(
        [100 * d[["rmse_level", "rmse_wall"]] / d["u_state"] for d in parts], "case"
    )
    return out.assign_coords(lead_time=("lead", DT * out.lead.values)).assign_attrs(
        H=float(np.mean([d.attrs["H"] for d in parts])),
        z_c=float(np.mean([d.attrs["z_c"] for d in parts])),
    )


def heat_figure(s50: dict, var: str, name: str, ph: xr.Dataset | None = None) -> None:
    """nRMSE by lead and height (`rmse_level`) or wall distance (`rmse_wall`);
    with `ph` (paris_heat) a third row, Paris (zero-shot), on the same colour scale."""
    data, rows = {}, []
    for setup, res in s50.items():
        labs = default_labels(res, setup)
        for s in labs:
            with np.errstate(all="ignore"):
                data[setup, s] = np.nanmean(
                    to_nrmse(res, var, s), axis=0
                )  # (lead, bin)
        per = res["per"]
        h_c = (
            float(np.mean(per["attr_ref_z_c"].values))
            if "attr_ref_z_c" in per
            else None
        )
        rows.append(
            (
                setup,
                lead_time(res),
                [(res["names"][s], data[setup, s]) for s in labs],
                per["z"].values,
                float(np.mean(per["attr_ref_H"].values)),
                h_c,
                np.atleast_2d(per["wall_lo"].values)[0],
                np.atleast_2d(per["wall_hi"].values)[0],
            )
        )
    # The colour scale of UrbanTALES and Barcelona (Paris is drawn on it).
    vmax = float(
        np.nanpercentile(
            np.concatenate(
                [v.ravel() for (_, s), v in data.items() if "local_fno" not in s]
            ),
            99.5,
        )
    )
    vmax = float(pr.nice_ceil(vmax))
    if ph is not None:
        rows.append(
            (
                PARIS,
                ph["lead_time"].values,
                [
                    (f"{m} (zero-shot)", ph[var].sel(source=m).mean("case").values)
                    for m in ORDER
                ],
                ph["z"].values,
                ph.attrs["H"],
                ph.attrs["z_c"],
                ph["wall_lo"].values,
                ph["wall_hi"].values,
            )
        )
    fig, axes = plt.subplots(
        len(rows), 4, figsize=(W, 0.1 + 1.8 * len(rows)), sharex=True, sharey=True
    )
    for r, (setup, t, panels, z, h_m, h_c, lo, hi) in enumerate(rows):
        for j, (title, v) in enumerate(panels):
            ax = axes[r, j]
            v = v.T
            if var == "rmse_level":
                im = ax.pcolormesh(
                    t,
                    z,
                    v,
                    cmap=style.CMAP_ERROR,
                    vmin=0,
                    vmax=vmax,
                    shading="nearest",
                    rasterized=True,
                )
                ax.axhline(h_m, color="white", lw=0.6, ls=(0, (3, 2)))
                if h_c:
                    ax.axhline(h_c, color="white", lw=0.6, ls=(0, (1, 1.5)))
            else:
                nb = v.shape[0]
                im = ax.pcolormesh(
                    t,
                    np.arange(nb),
                    v,
                    cmap=style.CMAP_ERROR,
                    vmin=0,
                    vmax=vmax,
                    shading="nearest",
                    rasterized=True,
                )
                ax.set_yticks(np.arange(nb)[::2])
                ax.set_yticklabels(
                    [
                        f"{a:g}–{b:g}" if np.isfinite(b) else f">{a:g}"
                        for a, b in zip(lo, hi)
                    ][::2],
                    fontsize=6,
                )
            ax.set_title(title, fontsize=7, pad=3)
        axes[r, 0].set_ylabel(
            "height $z$ (m)" if var == "rmse_level" else "wall distance (m)"
        )
        row_label(axes[r, 0], ROW_TITLES[setup], -30 if var == "rmse_level" else -40)
    for ax in axes[-1]:
        ax.set_xlabel("lead time (s)")
    fig.tight_layout(h_pad=0.8, w_pad=0.6, rect=(0, 0, 0.93, 1))
    cax = fig.add_axes([0.945, 0.2, 0.012, 0.6])
    cb = fig.colorbar(im, cax=cax, extend="max")
    cb.set_label(NRMSE, fontsize=7)
    cb.ax.tick_params(labelsize=6)
    save(fig, name)


def fig_seen_unseen(res: dict) -> None:
    labs = labels_of(res)
    fig, axes = plt.subplots(2, 4, figsize=(W, 3.6), sharex=True, sharey="row")
    t, sk = lead_time(res), res["skill"]
    seen = res["per"]["attr_seen_in_training"].values.astype(bool)
    groups = (("unseen layouts", ~seen, "#D55E00"), ("seen layouts", seen, "#0072B2"))
    for j, s in enumerate(labs):
        for r, key in enumerate(("nrmse", "acc_full")):
            ax = axes[r, j]
            v = sk[key].sel(source=s).values
            for lab, mask, col in groups:
                for row in v[mask]:
                    ax.plot(t, row, color=col, lw=0.4, alpha=0.45)
                ax.plot(
                    t, v[mask].mean(0), color=col, lw=1.3, label=f"{lab} ({mask.sum()})"
                )
            ref = sk[key].sel(source=pr.PERSISTENCE).values.mean(0)
            ax.plot(t, ref, **pr.line("Persistence"))
            if key == "nrmse":
                ax.plot(
                    t,
                    sk[key].sel(source=pr.TIMEMEAN).values.mean(0),
                    **pr.line("Time mean"),
                )
            ax.set_xlim(0, t[-1])
        axes[0, j].set_title(res["names"][s], fontsize=7.5, pad=3)
        axes[1, j].set_xlabel("lead time (s)")
    top = 1.25 * max(
        float(sk["nrmse"].sel(source=s).values.max())
        for s in labs
        if "local_fno" not in s
    )
    axes[0, 0].set_ylim(0, top)
    for j, s in enumerate(labs):
        if float(sk["nrmse"].sel(source=s).values.max()) > top:
            pr.note(axes[0, j], "curves leave the axis")
    axes[1, 0].set_ylim(-0.05, 1)
    axes[0, 0].set_ylabel(NRMSE)
    axes[1, 0].set_ylabel("ACC")
    hs = [
        Line2D([], [], color=c, lw=1.3, label=f"{lab} ({m.sum()}): mean")
        for lab, m, c in groups
    ]
    hs += [
        Line2D([], [], color="#777777", lw=0.4, label="single trajectories"),
        Line2D([], [], label="Persistence", **pr.line("Persistence")),
        Line2D([], [], label="Time mean", **pr.line("Time mean")),
    ]
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    legend(fig, hs)
    save(fig, "seen_unseen")


def fig_per_trajectory(s50: dict) -> None:
    fig, axes = plt.subplots(
        2, 2, figsize=(W, 4.4), sharey="row", gridspec_kw=dict(width_ratios=[10, 5.6])
    )
    markers = {"SCALES-S": "v", "SCALES": "o", "SSRolling": "s", "Local-FNO": "D"}
    names: list[str] = []
    for j, (setup, res) in enumerate(s50.items()):
        sk = res["skill"]
        n = sk.sizes["sample"]
        seen = res["per"]["attr_seen_in_training"].values.astype(bool)
        geo = [str(g).rsplit("_d", 1)[0] for g in res["per"]["attr_geometry"].values]
        if setup == "realistic":
            idx = sorted(range(n), key=lambda i: (seen[i], i))
            xt = [f"{geo[i]}{'' if seen[i] else '*'}" for i in idx]
        else:
            idx = list(range(n))
            xt = [f"Barcelona {i + 1}\n{res['u_in'][i]:.1f} m/s" for i in idx]
        labs = labels_of(res)
        for r, lead in enumerate((10, 50)):
            ax = axes[r, j]
            for k, s in enumerate(labs):
                nm = res["names"][s]
                v = sk["nrmse"].sel(source=s, lead=lead).values[idx]
                zs = nm.endswith("(zero-shot)")
                off = (k - (len(labs) - 1) / 2) * (0.8 / len(labs))
                ax.plot(
                    np.arange(n) + off,
                    v,
                    ls="none",
                    marker=markers[pr.base_name(nm)],
                    ms=3.2,
                    mfc="white" if zs else pr.line(nm)["color"],
                    mec=pr.line(nm)["color"],
                    mew=0.8,
                    clip_on=True,
                )
                names.append(nm)
            for ref in (pr.PERSISTENCE, pr.TIMEMEAN):
                v = sk["nrmse"].sel(source=ref, lead=lead).values[idx]
                ax.hlines(
                    v,
                    np.arange(n) - 0.42,
                    np.arange(n) + 0.42,
                    **{
                        k_: v_
                        for k_, v_ in pr.line(res["names"][ref]).items()
                        if k_ != "ls"
                    },
                    linestyles=[pr.line(res["names"][ref])["ls"]],
                )
            for x in np.arange(n - 1) + 0.5:
                ax.axvline(x, color="#EEEEEE", lw=0.5, zorder=0)
            ax.set_xticks(np.arange(n))
            ax.set_xticklabels(
                xt if r == 1 else [],
                rotation=35 if setup == "realistic" else 0,
                ha="right" if setup == "realistic" else "center",
                fontsize=6,
            )
            ax.set_xlim(-0.5, n - 0.5)
            ax.text(
                0.01,
                0.97,
                f"{TITLES[setup]}, lead {lead} ({lead * DT:.0f} s)",
                transform=ax.transAxes,
                va="top",
                fontsize=7,
            )
        if setup == "realistic":
            axes[1, j].set_xlabel("* layout not seen in training", fontsize=6.5)
    for r in range(2):
        tops = [
            float(
                np.nanmax(
                    res["skill"]["nrmse"]
                    .sel(
                        source=[s for s in labels_of(res) if "local_fno" not in s]
                        + [pr.PERSISTENCE],
                        lead=ld,
                    )
                    .values
                )
            )
            for res in s50.values()
            for ld in ((10, 50)[r],)
        ]
        axes[r, 0].set_ylim(0, 1.2 * max(tops))
        axes[r, 0].set_ylabel(NRMSE)
    hs = [
        Line2D(
            [],
            [],
            ls="none",
            marker=markers[b],
            mfc=pr.line(b)["color"],
            mec=pr.line(b)["color"],
            ms=3.5,
            label=b,
        )
        for b in ORDER
    ]
    hs += [
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            mfc="white",
            mec="#555555",
            ms=3.5,
            label="zero-shot (open)",
        ),
        Line2D([], [], label="Persistence", **pr.line("Persistence")),
        Line2D([], [], label="Time mean", **pr.line("Time mean")),
    ]
    fig.tight_layout(h_pad=0.6, w_pad=0.8)
    legend(fig, hs)
    save(fig, "per_trajectory")


def fig_barcelona_regimes(res: dict) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(W, 3.6), sharex=True, sharey="row")
    t, sk = lead_time(res), res["skill"]
    by = {res["names"][s]: s for s in res["labels"]}
    for j, base in enumerate(ORDER):
        for r, key in enumerate(("nrmse", "acc_full")):
            ax = axes[r, j]
            for reg in ("zero-shot", "fine-tuned"):
                nm = f"{base} ({reg})"
                v = sk[key].sel(source=by[nm]).values
                st = sty(nm)
                ax.plot(t, v.mean(0), **st)
                if reg == "fine-tuned" and not is_lfno(nm):
                    ax.fill_between(
                        t,
                        v.mean(0) - v.std(0),
                        v.mean(0) + v.std(0),
                        color=st["color"],
                        alpha=0.12,
                        lw=0,
                    )
            ax.plot(
                t,
                sk[key].sel(source=pr.PERSISTENCE).values.mean(0),
                **pr.line("Persistence"),
            )
            if key == "nrmse":
                ax.plot(
                    t,
                    sk[key].sel(source=pr.TIMEMEAN).values.mean(0),
                    **pr.line("Time mean"),
                )
            ax.set_xlim(0, t[-1])
            if key == "acc_full":
                ax.axhline(0.5, color="#BBBBBB", lw=0.5, zorder=1)
        axes[0, j].set_title(base, fontsize=7.5, pad=3)
        axes[1, j].set_xlabel("lead time (s)")
    top = 1.3 * float(sk["nrmse"].sel(source=pr.PERSISTENCE).values.mean(0).max())
    axes[0, 0].set_ylim(0, top)
    pr.note(axes[0, ORDER.index("Local-FNO")], "curves leave the axis")
    axes[1, 0].set_ylim(-0.05, 1)
    axes[0, 0].set_ylabel(NRMSE)
    axes[1, 0].set_ylabel("Anomaly correlation")
    hs = [
        Line2D(
            [],
            [],
            color="#555555",
            ls=pr.ZERO_SHOT_LS,
            lw=1,
            label="zero-shot (pre-trained on UrbanTALES)",
        ),
        Line2D([], [], color="#555555", ls="-", lw=1, label="fine-tuned on Barcelona"),
        Line2D([], [], label="Persistence", **pr.line("Persistence")),
        Line2D([], [], label="Time mean", **pr.line("Time mean")),
    ]
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    legend(fig, hs)
    save(fig, "barcelona_regimes")


# ---------------------------------------------------------------------------
# Full-length rollouts and variants (compute_rollout_extra.py summaries)
# ---------------------------------------------------------------------------


def fig_stability(extra: pathlib.Path) -> None:
    """Per-trajectory fluctuation-energy ratio and peak-speed ratio."""
    curves = {s: xr.load_dataset(extra / s / "curves.nc") for s in TITLES}
    ncol = max(len(long_models(c, s)) for s, c in curves.items())
    fig, axes = plt.subplots(4, ncol, figsize=(W, 5.6), sharey="row")
    for i, (setup, c) in enumerate(curves.items()):
        t = c.lead_time_s.values / 60.0
        ms = long_models(c, setup)
        for j in range(ncol):
            for r, key in enumerate(("fe_ratio", "max_speed_ratio")):
                ax = axes[2 * i + r, j]
                if j >= len(ms):
                    ax.set_axis_off()
                    continue
                nm = long_name(setup, ms[j])
                v = c[key].sel(source=ms[j]).values
                for row in v:
                    ax.plot(t, row, color=pr.line(nm)["color"], lw=0.5, alpha=0.7)
                ratio_axis(ax, 0.2, 10) if key == "fe_ratio" else ratio_axis(ax, 0.5, 5)
                if np.nanmax(v) > ax.get_ylim()[1]:
                    pr.note(ax, "curves leave the axis")
                ax.set_xlim(0, t[-1])
                if r == 0:
                    ax.set_title(nm, fontsize=6.5, pad=3)
                if 2 * i + r == 3:
                    ax.set_xlabel("lead time (min)")
        axes[2 * i, 0].set_ylabel("fluct. energy / uDALES", fontsize=7)
        axes[2 * i + 1, 0].set_ylabel("max speed / uDALES", fontsize=7)
        row_label(axes[2 * i, 0], TITLES[setup])
        row_label(axes[2 * i + 1, 0], TITLES[setup])
    fig.tight_layout(h_pad=0.7, w_pad=0.5)
    save(fig, "stability")


def fig_starts(extra: pathlib.Path) -> None:
    ds = xr.load_dataset(extra / "starts.nc")
    ds["rmse"] = (
        ds["rmse"].dims,
        np.stack(
            [
                np.stack(
                    [
                        per_state(
                            "realistic",
                            ds["rmse"].sel(source=s, start=st).values,
                            ds.traj.values,
                            int(st),
                        )
                        for st in ds.start.values
                    ]
                )
                for s in ds.source.values
            ]
        ),
    )
    models = sorted([str(s) for s in ds.source.values if s not in REFS], key=order_key)
    starts = [int(s) for s in ds.start.values]
    cmap = plt.get_cmap("viridis")
    cols = [cmap(x) for x in np.linspace(0.0, 0.85, len(starts))]
    fig, axes = plt.subplots(
        2, len(models) + 1, figsize=(W, 3.6), sharex=True, sharey="row"
    )
    t = ds.lead.values * DT
    for j, m in enumerate([*models, "Persistence"]):
        for r, key in enumerate(("rmse", "acc")):
            ax = axes[r, j]
            for k, st in enumerate(starts):
                v = ds[key].sel(source=m, start=st).values
                ax.plot(t, np.nanmean(v, 0), color=cols[k], lw=1.0)
            if key == "rmse":
                ax.plot(
                    t,
                    np.nanmean(ds[key].sel(source="Climatology").values, axis=(0, 1)),
                    **pr.line("Time mean"),
                )
            ax.set_xlim(0, t[-1])
            ax.set_xticks([0, 100, 200])
        axes[0, j].set_title(m, fontsize=7.5, pad=3)
        axes[1, j].set_xlabel("lead time (s)")
    top = 1.15 * float(
        np.nanmax(
            np.nanmean(
                ds["rmse"]
                .sel(source=[m for m in models if not is_lfno(m)] + ["Persistence"])
                .values,
                axis=2,
            )
        )
    )
    axes[0, 0].set_ylim(0, top)
    for j, m in enumerate(models):
        if is_lfno(m):
            pr.note(axes[0, j], "curves leave the axis")
    axes[1, 0].set_ylim(-0.05, 1)
    axes[0, 0].set_ylabel(NRMSE)
    axes[1, 0].set_ylabel("ACC")
    hs = [
        Line2D([], [], color=cols[k], lw=1, label=f"start frame {st} ({st * DT:.0f} s)")
        for k, st in enumerate(starts)
    ]
    hs.append(Line2D([], [], label="Time mean", **pr.line("Time mean")))
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    legend(fig, hs, ncol=5)
    save(fig, "starts")


def fig_inlet(extra: pathlib.Path) -> None:
    ds = xr.load_dataset(extra / "inlet.nc")
    ds["nrmse"] = (
        ds["nrmse"].dims,
        np.stack(
            [
                per_state(
                    "realistic", ds["nrmse"].sel(variant=v).values, ds.traj.values
                )
                for v in ds.variant.values
            ]
        ),
    )
    models = sorted(dict.fromkeys(str(m) for m in ds.model.values), key=order_key)
    modes = {
        "off": ("no inlet turbulence", "#999999", "-"),
        "add": ("added", "#E69F00", "-"),
        "replace": ("replaced (default)", "#0072B2", "-"),
        "replace-seed0": ("replaced, other realisation", "#0072B2", (0, (2, 1.5))),
        "add-seed0": ("added, other realisation", "#E69F00", (0, (2, 1.5))),
    }
    fig, axes = plt.subplots(
        3, len(models), figsize=(W, 4.9), sharex=True, sharey="row"
    )
    t = ds.lead.values * DT
    used = []
    for j, m in enumerate(models):
        for v_ in [
            str(v)
            for v in ds.variant.values
            if str(ds.model.sel(variant=v).values) == m
        ]:
            mode = str(ds.mode.sel(variant=v_).values)
            lab, col, ls = modes[mode]
            used.append(mode)
            for r, key in enumerate(("nrmse", "acc", "fe_ratio")):
                axes[r, j].plot(
                    t,
                    np.nanmean(ds[key].sel(variant=v_).values, 0),
                    color=col,
                    ls=ls,
                    lw=1.0,
                )
        axes[0, j].set_title(m, fontsize=7.5, pad=3)
        axes[2, j].set_xlabel("lead time (s)")
        axes[0, j].set_xlim(0, t[-1])
        axes[0, j].set_xticks([0, 100, 200])
    keep = [
        str(v)
        for v in ds.variant.values
        if not is_lfno(str(ds.model.sel(variant=v).values))
    ]
    axes[0, 0].set_ylim(
        0, 1.15 * float(np.nanmax(np.nanmean(ds["nrmse"].sel(variant=keep).values, 1)))
    )
    axes[1, 0].set_ylim(-0.05, 1)
    for j in range(len(models)):
        ratio_axis(axes[2, j], 0.2, 5)
        if is_lfno(models[j]):
            pr.note(axes[0, j], "curves leave the axis")
            pr.note(axes[2, j], "curves leave the axis")
    axes[0, 0].set_ylabel(NRMSE)
    axes[1, 0].set_ylabel("ACC")
    axes[2, 0].set_ylabel("fluct. energy / uDALES")
    hs = [
        Line2D([], [], color=modes[k][1], ls=modes[k][2], lw=1, label=modes[k][0])
        for k in modes
        if k in used
    ]
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    legend(fig, hs, ncol=5)
    save(fig, "inlet")


def fig_cost(s50: dict, extra: pathlib.Path) -> None:
    cost = json.loads((extra / "cost.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.5), sharey=True)
    key = {"realistic": "urbantales", "barcelona": "barcelona"}
    for ax, (setup, res) in zip(axes, s50.items()):
        sk = res["skill"]
        for s in labels_of(res):
            nm = res["names"][s]
            base = pr.base_name(nm)
            if base not in cost:
                continue
            x = cost[base]["s_per_step"][key[setup]]
            col, zs = pr.line(nm)["color"], nm.endswith("(zero-shot)")
            for lead, mk in ((10, "o"), (50, "s")):
                v = sk["nrmse"].sel(source=s, lead=lead).values
                y = float(v.mean())
                if y > ax.get_ylim()[1] and False:
                    continue
                ax.errorbar(
                    x, y, yerr=float(v.std()), color=col, lw=0.7, capsize=1.5, zorder=3
                )
                ax.plot(
                    x,
                    y,
                    marker=mk,
                    ms=4.5,
                    mfc="white" if zs else col,
                    mec=col,
                    mew=0.9,
                    ls="none",
                    zorder=4,
                )
            if not zs:
                ax.text(
                    x,
                    0.03 + 0.13 * (ORDER.index(base) % 2),
                    f"{base}, {cost[base]['params_m']:.0f} M",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    fontsize=6,
                    color=col,
                )
        ax.set_xscale("log")
        ax.set_xlim(0.1, 0.8)
        ax.set_xticks([0.1, 0.2, 0.4, 0.8])
        ax.set_xticklabels(["0.1", "0.2", "0.4", "0.8"])
        ax.minorticks_off()
        ax.set_xlabel("inference time per 5 s step (s)")
        ax.set_title(TITLES[setup], fontsize=7.5, pad=3)
    top = 1.25 * max(
        float(res["skill"]["nrmse"].sel(source=s, lead=50).values.mean())
        for res in s50.values()
        for s in labels_of(res)
        if "local_fno" not in s
    )
    axes[0].set_ylim(0, top)
    axes[0].set_ylabel(NRMSE)
    hs = [
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            mfc="#555555",
            mec="#555555",
            ms=4,
            label="lead 10 (50 s)",
        ),
        Line2D(
            [],
            [],
            ls="none",
            marker="s",
            mfc="#555555",
            mec="#555555",
            ms=4,
            label="lead 50 (250 s)",
        ),
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            mfc="white",
            mec="#555555",
            ms=4,
            label="open: zero-shot",
        ),
    ]
    fig.tight_layout(w_pad=0.8)
    legend(fig, hs)
    save(fig, "cost")


SCORE_ROWS = (
    ("nrmse@L5", "nRMSE, 25 s (%)", 0.0),
    ("nrmse@L10", "nRMSE, 50 s (%)", 0.0),
    ("nrmse@win", "nRMSE (%)", 0.0),
    ("nrmse_ped@win", "nRMSE at 2 m (%)", 0.0),
    ("acc_full@win", "anomaly correlation", 1.0),
    ("aligned:mean_rel_l2", "mean-velocity error (%)", 0.0),
    ("aligned:tke_rel_l2", "TKE error (%)", 0.0),
    ("aligned:small_eddy_db", "small-eddy energy (dB)", 0.0),
    ("div_ratio", "divergence ratio", 1.0),
)


def score_values(res: dict, key: str, source: str) -> np.ndarray:
    """(sample,) values with the definitions of the rollout table (metrics appendix)."""
    if key.startswith("aligned:"):
        return (
            100 * aligned(res, key[8:], source)
            if key.endswith("l2")
            else aligned(res, key[8:], source)
        )
    if key == "div_ratio":
        return div_ratio(res, source)
    var, win = key.split("@")
    v = res["skill"][var].sel(source=source).values
    if win.startswith("L"):
        return v[:, int(win[1:]) - 1]
    return np.sqrt((v**2).mean(axis=1)) if var.startswith("nrmse") else v.mean(axis=1)


def fig_scorecard(s50: dict) -> None:
    """The rollout-table metrics of the 50-step rollouts (trajectory means),
    every model and regime; colour = distance from the exact value, scaled
    per row by the worst model other than Local-FNO."""
    fig, axes = plt.subplots(
        1, 2, figsize=(W, 3.0), gridspec_kw=dict(width_ratios=[5, 9])
    )
    for ax, (setup, res) in zip(axes, s50.items()):
        cols = [*labels_of(res), pr.PERSISTENCE]
        val = np.array(
            [
                [
                    (
                        np.nanmean(score_values(res, k, s))
                        if not (s == pr.PERSISTENCE and k == "aligned:small_eddy_db")
                        else np.nan
                    )
                    for s in cols
                ]
                for k, *_ in SCORE_ROWS
            ]
        )
        dist = np.abs(val - np.array([r[2] for r in SCORE_ROWS])[:, None])
        keep = [j for j, s in enumerate(cols[:-1]) if not is_lfno(res["names"][s])]
        with np.errstate(all="ignore"):
            norm = dist / np.nanmax(dist[:, keep], axis=1, keepdims=True)
        ax.imshow(np.clip(norm, 0, 1.3), cmap="YlOrRd", vmin=0, vmax=2.0, aspect="auto")
        for i in range(val.shape[0]):
            for j in range(val.shape[1]):
                v = val[i, j]
                txt = (
                    "–"
                    if not np.isfinite(v)
                    else (
                        f"{v:.2f}"
                        if abs(v) < 10
                        else f"{v:.1f}" if abs(v) < 100 else f"{v:.0f}"
                    )
                )
                ax.text(j, i, txt, ha="center", va="center", fontsize=6)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(
            [res["names"][s].replace(" (", "\n(") for s in cols], fontsize=5.5
        )
        ax.set_yticks(range(len(SCORE_ROWS)))
        ax.set_yticklabels(
            [r[1] for r in SCORE_ROWS] if setup == "realistic" else [], fontsize=6.5
        )
        ax.tick_params(length=0)
        ax.axvline(len(cols) - 1.5, color="white", lw=2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{TITLES[setup]}: 50-step rollouts", fontsize=7.5, pad=4)
    fig.tight_layout(w_pad=0.6)
    save(fig, "scorecard")


# ---------------------------------------------------------------------------
# Full-length rollouts: per-source reductions (cached) and the two figure
# types, "skill" and "energy", shared with plot_stepper_starts.py
# ---------------------------------------------------------------------------

TRUTH_DIR = "uDALES"
LONG_COLS = {
    "skill": (
        ("nrmse", NRMSE),
        ("acc", "Anomaly correlation"),
        ("small_eddy_db", "Small-eddy energy (dB)"),
    ),
    "energy": (
        ("ke_ratio", "Kinetic energy / uDALES"),
        ("tke_ratio", "TKE / uDALES"),
        ("max_speed_ratio", "Peak speed / uDALES"),
    ),
}
T_TABLE = 250.0  # s: the window of the rollout table
# Axis limits shared by the model and the start-state figures: the error and
# skill columns, and the ratios to uDALES, tight around the sources that stay
# near uDALES (a note names a curve beyond the axis).
LONG_YLIMS = {
    "nrmse": (0, 25),
    "acc": (-0.05, 1),
    "ke_ratio": (0.9, 1.15),
    "tke_ratio": (0.7, 1.2),
    "max_speed_ratio": (0.85, 1.15),
}
# Reference line of a column: its value and whether it is the exact value (black) or a threshold (grey).
LONG_REF = {
    "acc": (0.5, False),
    "small_eddy_db": (0.0, True),
    "ke_ratio": (1.0, True),
    "tke_ratio": (1.0, True),
    "max_speed_ratio": (1.0, True),
}


def read_inflow(cfg: DictConfig) -> None:
    """INFLOW: the inflow speed of every stored frame (the param files)."""
    for k in TITLES:
        folder = REPO / cfg.rollout_extra.setups[k].data_dir / "param" / cfg.split
        INFLOW[k] = [
            xr.load_dataset(f)["velocity_magnitude"].values.astype(float)
            for f in sorted(folder.glob("sample_*.nc"))
        ]


def line_spectrum(planes: np.ndarray, dy: float) -> tuple[np.ndarray, np.ndarray]:
    """One-sided spanwise spectrum summed over the components of (..., 3, y, x)
    fully fluid planes, averaged over the x lines: k (rad/m), E (..., nk) with
    sum(E) dk = the line variance (the metrics appendix' definition)."""
    ny = planes.shape[-2]
    f = np.fft.rfft(planes - planes.mean(axis=-2, keepdims=True), axis=-2)
    w = np.full(f.shape[-2], 2.0)
    w[0] = 0.0
    if ny % 2 == 0:
        w[-1] = 1.0
    dk = 2 * np.pi / (ny * dy)
    e = (np.abs(f) ** 2).mean(axis=-1) * w / ny**2 / dk  # (..., 3, nk)
    return 2 * np.pi * np.fft.rfftfreq(ny, dy), e.sum(axis=-2)


def read_spectra(path: pathlib.Path) -> dict[str, tuple]:
    """A per-lead spectra file traj_XX_spectra.nc: the spanwise spectrum per
    lead summed over the levels above the buildings, (lead[, component], k)
    with its wavenumber coordinate (rad/m), and `tke` (lead), the resolved TKE
    about the source's own block mean."""
    with xr.open_dataset(path) as ds:
        e = next(
            ds[v] for v in ds.data_vars if "lead" in ds[v].dims and ds[v].ndim >= 2
        )
        e = e.sum("component") if "component" in e.dims else e
        kdim = next(d for d in e.dims if d != "lead")
        out = {
            "spec_all": (
                ("lead", "kidx_all"),
                e.transpose("lead", kdim).values.astype(np.float32),
            ),
            "k_all": ("kidx_all", ds[kdim].values.astype(float)),
        }
        if "tke" in ds:
            out["tke_lead"] = ("lead", ds["tke"].values.astype(float))
    return out


def reduce_source(cfg: DictConfig, setup: str, source: str) -> xr.Dataset:
    """(traj, lead | block | kidx) reductions of one folder of full-length
    rollouts, <bulk>/<setup>/<source>/traj_XX.nc (compute_rollout_extra.py):
    nrmse (% of each state's inflow speed), acc, ke, max_speed; tke_block, the
    fluid mean of k = 0.5 sum_c var(u_c) about the source's own block mean
    (block_cov); spec_kc, the spanwise spectrum of every lead at the canopy-top
    level k_c (planes). With traj_XX_spectra.nc next to it (uDALES: in truth/)
    also spec_all and tke_lead (read_spectra). Cached per folder in
    {results_dir}/rollout_figs/long_reductions/ and redone when its inputs
    change; used as is when the raw rollouts are gone. Paris (setup PARIS):
    <bulk>/<case>/<source>/traj_00.nc of the three cases (paris.py), which are
    the trajectories 0, 1, 2, cached in {results_dir}/rollout_figs/paris/long_reductions/.
    """
    if setup == PARIS:
        cases = paris.cases(cfg)
        files = [paris.reductions(cfg, c, source) for c in cases]
        cache = paris.cache_dir(cfg) / "long_reductions" / f"{source}.nc"
        trajs, spectra = list(range(len(cases))), [None] * len(cases)
        ref_of = lambda t: paris.reference(cfg, cases[t])  # noqa: E731
        inflow_of = lambda t: paris.inflow(cfg, cases[t])  # noqa: E731
        fluid_of = lambda t: paris.fluid(cfg, cases[t])  # noqa: E731
    else:
        bulk = pathlib.Path(cfg.rollout_extra.bulk_dir) / setup
        spec_dir = bulk / ("truth" if source == TRUTH_DIR else source)
        files = sorted((bulk / source).glob("traj_[0-9][0-9].nc"))
        files = [*files, *sorted(spec_dir.glob("traj_*_spectra.nc"))]
        cache = (
            REPO
            / cfg.results_dir
            / "rollout_figs"
            / "long_reductions"
            / setup
            / f"{source}.nc"
        )
        trajs = [int(p.stem[-2:]) for p in files if not p.stem.endswith("_spectra")]
        spectra = [spec_dir / f"traj_{t:02d}_spectra.nc" for t in trajs]
        states = sorted(
            (
                REPO / cfg.rollout_extra.setups[setup].data_dir / "state" / cfg.split
            ).glob("sample_*.nc")
        )
        ref_of = lambda t: json.loads(
            (bulk / "truth" / f"reference_{t:02d}.json").read_text()
        )  # noqa: E731
        inflow_of = lambda t: INFLOW[setup][t]  # noqa: E731

        def fluid_of(t: int) -> np.ndarray:
            with xr.open_dataset(states[t]) as st:
                return st["blanking"].values == 0

    inputs = json.dumps([[p.name, p.stat().st_mtime_ns] for p in files])
    if cache.exists():
        with xr.open_dataset(cache) as ds:
            if (
                ds.attrs["inputs"] == inputs or not files
            ):  # no raw rollouts (moved away): the cache as is
                return ds.load()
    rows = []
    for traj, path, spec_path in zip(trajs, files, spectra):
        ref = ref_of(traj)
        with xr.open_dataset(path) as ds:
            n, start = ds.sizes["lead"], int(ds.attrs["start"])
            row: dict[str, tuple] = {
                v: ("lead", ds[v].values) for v in ("acc", "ke", "max_speed")
            }
            row["nrmse"] = (
                "lead",
                100 * ds["rmse"].values / inflow_of(traj)[start + 1 : start + 1 + n],
            )
            if "block_cov" in ds:
                fluid = fluid_of(traj)
                k = 0.5 * ds["block_cov"].sel(pair=["uu", "vv", "ww"]).values.sum(
                    axis=1
                )
                row["tke_block"] = ("block", k[:, fluid].mean(axis=1, dtype=np.float64))
                row["block_count"] = ("block", ds["block_count"].values.astype(float))
            if "planes" in ds:
                level = list(ds["level"].values).index(int(ref["k_c"]))
                spec = []
                for lo in range(0, n, 64):
                    planes = (
                        ds["planes"]
                        .isel(level=level, lead=slice(lo, lo + 64))
                        .values.astype(np.float64)
                    )
                    kk, e = line_spectrum(planes, float(ref["dy"]))
                    spec.append(e.astype(np.float32))
                row["spec_kc"], row["k_kc"] = (
                    ("lead", "kidx"),
                    np.concatenate(spec),
                ), ("kidx", kk)
        if spec_path is not None and spec_path.exists():
            row |= read_spectra(spec_path)
        one = xr.Dataset(row)
        one = one.assign_coords(
            {d: np.arange(size) for d, size in one.sizes.items()}
            | {"lead": np.arange(1, n + 1)}
        )
        rows.append(one.expand_dims(traj=[traj]))
        print(f"[long] {setup} {source} traj {traj:02d}", flush=True)
    out = xr.concat(rows, "traj", join="outer")
    out.attrs["inputs"] = inputs
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(cache)
    return out


def relative(src: xr.Dataset, truth: xr.Dataset) -> xr.Dataset:
    """A source's curves relative to uDALES on its trajectories: nrmse, acc,
    ke_ratio, max_speed_ratio; small_eddy_db (traj, lead), the table's
    small-eddy energy of every state (compute_rollout_aligned.band_db) from
    the spectra over all levels above the buildings when both have them, else
    from the canopy-top level (attrs small_eddy_levels: "all" / "k_c");
    tke_ratio (traj, lead) from the per-lead TKE when both have it, and
    tke_block_ratio (traj, block) with block_edges (s), the lead times that bound the blocks.
    """
    truth = truth.sel(traj=src.traj)
    out = xr.Dataset(
        {
            "nrmse": src["nrmse"],
            "acc": src["acc"],
            "ke_ratio": src["ke"] / truth["ke"],
            "max_speed_ratio": src["max_speed"] / truth["max_speed"],
        }
    )
    if "spec_kc" in src:
        which = "all" if "spec_all" in src and "spec_all" in truth else "kc"
        db = np.full((src.sizes["traj"], src.sizes["lead"]), np.nan)
        with np.errstate(all="ignore"):
            for i in range(db.shape[0]):
                k = (
                    truth[f"k_{which}"].values[i]
                    if truth[f"k_{which}"].ndim == 2
                    else truth[f"k_{which}"].values
                )
                ok = np.isfinite(k)
                p, t = (
                    src[f"spec_{which}"].values[i][:, ok],
                    truth[f"spec_{which}"].values[i][:, ok],
                )
                db[i] = [
                    band_db(k[ok], a, b) if np.isfinite(a).all() else np.nan
                    for a, b in zip(p, t)
                ]
        out["small_eddy_db"] = (("traj", "lead"), db)
        out.attrs["small_eddy_levels"] = "all" if which == "all" else "k_c"
    if "tke_lead" in src and "tke_lead" in truth:
        out["tke_ratio"] = src["tke_lead"] / truth["tke_lead"]
    if "tke_block" in src:
        out["tke_block_ratio"] = src["tke_block"] / truth["tke_block"]
        count = np.nan_to_num(src["block_count"].values[0])
        out["block_edges"] = (
            "block_edge",
            DT * np.concatenate([[1.0], np.cumsum(count)]),
        )
    return out


def load_long(
    cfg: DictConfig, setup: str, sources: dict[str, list[str]]
) -> dict[str, xr.Dataset]:
    """label -> `relative` curves of its folder(s) under <bulk>/<setup>;
    several folders are draws and are averaged per trajectory (as the table)."""
    truth = reduce_source(cfg, setup, TRUTH_DIR)
    out = {}
    for label, folders in sources.items():
        parts = [relative(reduce_source(cfg, setup, f), truth) for f in folders]
        out[label] = (
            xr.concat(parts, "draw", join="inner").mean("draw", keep_attrs=True)
            if len(parts) > 1
            else parts[0]
        )
        out[label].attrs = parts[0].attrs
    return out


def model_sources(cfg: DictConfig, setup: str) -> dict[str, list[str]]:
    """Display name -> folder of every model with full-length rollouts, in the
    model order. Barcelona: `<model> (zero-shot)` and `<model> (fine-tuned)`;
    its first runs are stored as SCALES (zero-shot), SSRolling and Local-FNO
    (both fine-tuned)."""
    names = {m: m for m in ORDER}
    if setup == "barcelona":
        names = {
            f"{m} ({r})": f"{m} ({r})"
            for m in ORDER
            for r in ("zero-shot", "fine-tuned")
        }
        names |= {
            "SCALES (zero-shot)": "SCALES",
            "SSRolling (fine-tuned)": "SSRolling",
            "Local-FNO (fine-tuned)": "Local-FNO",
        }
    if setup == PARIS:
        return {f"{m} (zero-shot)": [f] for m, f in paris.folders(cfg).items()}
    have = source_folders(cfg, setup)
    return {
        k: [v]
        for k, v in sorted(names.items(), key=lambda kv: order_key(kv[0]))
        if v in have
    }


def source_folders(cfg: DictConfig, setup: str) -> set[str]:
    """The source folders under <bulk>/<setup> or, when the raw rollouts are
    gone, those with a cached reduction (long_reductions/<setup>/<source>.nc)."""
    bulk = pathlib.Path(cfg.rollout_extra.bulk_dir) / setup
    if bulk.is_dir():
        return {p.name for p in bulk.iterdir() if p.is_dir()}
    return {
        p.stem
        for p in (
            REPO / cfg.results_dir / "rollout_figs" / "long_reductions" / setup
        ).glob("*.nc")
    }


def log_smooth(v: np.ndarray, frac: float = 0.1) -> np.ndarray:
    """Running mean of (traj, lead) curves over the leads within +-frac of
    each lead (lead k = column k - 1): none at short leads, where the curves
    change fast, and growing with the lead as a logarithmic time axis does."""
    out = np.empty_like(v, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i in range(v.shape[-1]):
            h = int(frac * (i + 1))
            out[..., i] = np.nanmean(v[..., max(0, i - h) : i + h + 1], axis=-1)
    return out


def log_time(ax: plt.Axes, t_end: float) -> None:
    """Logarithmic lead-time axis from the first step to the rollout's end,
    with a line at the end of the rollout table's window."""
    ax.set_xscale("log")
    ax.set_xlim(DT, t_end)
    ticks = {5: "5 s", 50: "50 s", 300: "5 min", 3000: "50 min"}
    ax.set_xticks([t for t in ticks if t <= t_end])
    ax.set_xticklabels([lab for t, lab in ticks.items() if t <= t_end])
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.axvline(T_TABLE, color="#BBBBBB", lw=0.5, zorder=1)


def ratio_axis(ax: plt.Axes, lo: float, hi: float) -> None:
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    cand = (1e-3, 0.01, 0.1, 1) if hi / lo >= 100 else (0.1, 0.2, 0.5, 1, 2, 5, 10, 20)
    ax.yaxis.set_major_locator(ticker.FixedLocator([t for t in cand if lo <= t <= hi]))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.axhline(1, color=style.SOURCE_COLORS["real"], lw=0.7, zorder=1)


def long_figure(
    kind: str,
    rows: dict[str, tuple[dict[str, xr.Dataset], list[dict]]],
    ylims: dict[str, tuple],
    hs: list[Line2D],
    path: pathlib.Path,
) -> None:
    """One figure type of the full-length rollouts: columns LONG_COLS[kind],
    one row per setup = (load_long curves, series). A series is a dict: label
    (the key in the curves), name (in the note of a curve that leaves the
    axis), line (plot style), band (+-1 std across trajectories) and
    optionally only (the columns it is drawn in). Per-lead curves are
    trajectory means of `log_smooth`ed curves. The TKE is the per-lead curve
    when the rollouts have it, else one step per block over the block's leads."""
    cols = LONG_COLS[kind]
    fig, axes = plt.subplots(
        len(rows), len(cols), figsize=(W, 0.45 + 1.8 * len(rows)), squeeze=False
    )
    notes = {key: "" for key, _ in cols}
    for r, (setup, (curves, series)) in enumerate(rows.items()):
        t_end = max(float(c.lead.values[-1]) for c in curves.values()) * DT
        for j, (key, _) in enumerate(cols):
            ax = axes[r, j]
            lo, hi = ylims[key]
            out = []
            for s in series:
                c = curves[s["label"]]
                if key not in s.get("only", (key,)):
                    continue
                if key == "tke_ratio" and key not in c:
                    v = c["tke_block_ratio"].values
                    m, sd = np.nanmean(v, axis=0), np.nanstd(v, axis=0)
                    t = np.repeat(c["block_edges"].values, 2)[1:-1]
                    ax.plot(t, np.repeat(m, 2), **s["line"])
                    if s["band"]:
                        ax.fill_between(
                            t,
                            np.repeat(m - sd, 2),
                            np.repeat(m + sd, 2),
                            color=s["line"]["color"],
                            alpha=0.12,
                            lw=0,
                            zorder=s["line"].get("zorder", 3) - 0.5,
                        )
                    notes[key] = "per time block; per-step TKE to follow"
                elif key in c:
                    t = c.lead.values * DT
                    v = log_smooth(c[key].values)
                    m, sd = np.nanmean(v, axis=0), np.nanstd(v, axis=0)
                    ax.plot(t, m, **s["line"])
                    if s["band"]:
                        ax.fill_between(
                            t,
                            m - sd,
                            m + sd,
                            color=s["line"]["color"],
                            alpha=0.12,
                            lw=0,
                            zorder=s["line"].get("zorder", 3) - 0.5,
                        )
                    if key == "small_eddy_db" and c.attrs["small_eddy_levels"] == "k_c":
                        notes[key] = "canopy-top level only, provisional"
                else:
                    continue
                if "only" not in s and (np.nanmax(m) > hi or np.nanmin(m) < lo):
                    out.append(s["name"])
            ax.set_ylim(lo, hi)
            if key in LONG_REF:
                ax.axhline(
                    LONG_REF[key][0],
                    color=(
                        style.SOURCE_COLORS["real"] if LONG_REF[key][1] else "#BBBBBB"
                    ),
                    lw=0.7 if LONG_REF[key][1] else 0.5,
                    zorder=1,
                )
            log_time(ax, t_end)
            if out:
                pr.note(ax, f"{', '.join(dict.fromkeys(out))}: beyond the axis")
        row_label(axes[r, 0], ROW_TITLES[setup])
    for ax, (key, lab) in zip(axes[0], cols):
        ax.set_title(
            lab + (f"\n({notes[key]})" if notes[key] else ""),
            fontsize=7.5,
            pad=14 if not notes[key] else 12,
            linespacing=1.1,
        )
    axes[0, 0].text(
        T_TABLE,
        1.0,
        "250 s",
        transform=axes[0, 0].get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=6,
        color="#777777",
    )
    for ax in axes[-1]:
        ax.set_xlabel("Lead time")
    tags(axes)
    fig.tight_layout(h_pad=1.0, w_pad=1.0)
    legend(fig, hs)
    style.save(fig, path)


def model_series(curves: dict[str, xr.Dataset], bands: bool = False) -> list[dict]:
    """The models (band: solid lines other than Local-FNO; all but Local-FNO
    with `bands`, as on Paris) and, on the nRMSE, the references."""
    series = [
        dict(
            label=n,
            name=pr.base_name(n),
            line=sty(n),
            band=not is_lfno(n) and (bands or not n.endswith("(zero-shot)")),
        )
        for n in curves
        if n not in REFS.values()
    ]
    return series + [
        dict(label=r, name=r, line=pr.line(r), band=False, only=("nrmse",))
        for r in REFS.values()
    ]


def fig_long(cfg: DictConfig, kind: str) -> None:
    """A1 `skill` / A2 `energy`: the models from the uDALES start frame."""
    rows = {}
    for setup in ROW_TITLES:
        curves = load_long(
            cfg, setup, model_sources(cfg, setup) | {v: [k] for k, v in REFS.items()}
        )
        rows[setup] = (curves, model_series(curves, bands=setup == PARIS))
    names = [s["label"] for _, series in rows.values() for s in series]
    long_figure(
        kind,
        rows,
        LONG_YLIMS | {"small_eddy_db": (-6, 2)},
        handles(names, list(REFS.values()) if kind == "skill" else []),
        FIGURES / f"{PREFIX}{kind}.pdf",
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(cfg: DictConfig) -> None:
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    style.apply_style()
    opts = cfg.get("stepper_metrics", {}) or {}
    only = set(opts.get("only", []) or [])
    results = REPO / cfg.results_dir
    extra = results / "rollout_figs" / "summary" / "rollout_extra"
    if not (extra / "barcelona" / "curves.nc").exists():
        extra = results / "rollout_extra"
    FIGURES.mkdir(parents=True, exist_ok=True)
    s50 = {
        k: align(pr.read_setup(results / "rollout" / k), results / "rollout" / k)
        for k in TITLES
    }
    read_inflow(cfg)
    figs = {
        "skill": lambda: fig_long(cfg, "skill"),
        "energy": lambda: fig_long(cfg, "energy"),
        "skill_score": lambda: fig_skill_score(s50),
        "components": lambda: fig_components(s50),
        "physical": lambda: fig_physical(s50),
        "height": lambda: heat_figure(s50, "rmse_level", "height", paris_heat(cfg)),
        "wall": lambda: heat_figure(s50, "rmse_wall", "wall", paris_heat(cfg)),
        "seen_unseen": lambda: fig_seen_unseen(s50["realistic"]),
        "per_trajectory": lambda: fig_per_trajectory(s50),
        "barcelona_regimes": lambda: fig_barcelona_regimes(s50["barcelona"]),
        "stability": lambda: fig_stability(extra),
        "starts": lambda: fig_starts(extra),
        "inlet": lambda: fig_inlet(extra),
        "cost": lambda: fig_cost(s50, extra),
        "scorecard": lambda: fig_scorecard(s50),
    }
    for name, fn in figs.items():
        if not only or name in only:
            fn()
            print(f"saved {PREFIX}{name}", flush=True)


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
