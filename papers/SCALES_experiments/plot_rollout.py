"""Figures and tables of the time-stepper rollouts (reads only results/rollout/).

    pixi run -e dev --as-is python papers/SCALES_experiments/plot_rollout.py

Reads the run dirs of compute_rollout.py, one per setup of `rollout.setups`
(per_sample/, skill/, slices/, metrics.nc, config.yaml, models.yaml) and
results/rollout/training.json. Velocity scales: nRMSE is in % of the
trajectory-mean inflow speed U_in (main table and figures); the appendix
metrics of metrics_reference.pdf are per trajectory / u_ref (canopy-top plane
mean of the uDALES time-mean u) or H. ACC and t_ACC are about the
full-trajectory uDALES mean. Means and bands are over the trajectories; +-
is the population std across trajectories. A window `L<n>` is lead n, `win`
the 50 leads.

Writes into `figures_dir` (PDF + PNG preview):
  rollout_main.pdf             main (figure*): |u| at 2 m at `plot.main_lead`
                               for an unseen layout (uDALES and the main
                               models) and nRMSE vs lead time on both datasets
  rollout_curves.pdf           appendix: volume ACC (that of t_ACC) and TKE
                               ratio vs lead, spanwise spectrum and density
                               of u' at the canopy top at `spectra_lead`,
                               both datasets
  rollout_profiles.pdf         appendix (column): window TKE and -<u'w'>
                               profiles, both datasets
  rollout_mean_speed.pdf       appendix: window time-mean pedestrian |u|
  rollout_wall_height.pdf      appendix: nRMSE vs wall distance and height
  rollout_slices_barcelona.pdf appendix: |u| at 2 m and its error at the
                               last of `slice_leads`
and into `tables_dir`: rollout_main.tex, rollout_full_<setup>.tex,
rollout_per_trajectory.tex (both setups), rollout_training.tex.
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
import yaml
from matplotlib.lines import Line2D
from omegaconf import DictConfig, OmegaConf
from plot_ae import trajectory_labels
from plot_ae_fields import colorbar, inflow_arrow, nice_ceil, scale_bar, show
from scipy import stats

PERSISTENCE, TRUTH, TIMEMEAN, FLOOR = "persistence", "truth", "timemean", "floor"
REFERENCES = {
    PERSISTENCE: "Persistence",
    TRUTH: "uDALES",
    TIMEMEAN: "Time mean",
    FLOOR: "uDALES floor",
}
SPEED_LABEL = r"$|\mathbf{u}|$ (m/s)"
DIFF_LABEL = r"$|\hat{\mathbf{u}}| - |\mathbf{u}|$ (m/s)"
SHORT = {"realistic": "UrbanTALES test", "barcelona": "Barcelona"}
# Rollout lines: the model colours of style.MODEL_LINES, solid; a zero-shot
# baseline dashed in the colour of its fine-tuned version; SCALES-S purple
# dotted; the references grey.
EXTRA_COLORS = {"SCALES-S": "#6A3D9A"}
ZERO_SHOT_LS = (0, (3.5, 1.5))
REF_LINES = {
    "Persistence": dict(color="#9AA6AC", ls=(0, (1.2, 1.2)), zorder=2),
    "Time mean": dict(color="#555555", ls=(0, (5, 1.2, 1, 1.2)), zorder=2),
    "uDALES": dict(color=style.SOURCE_COLORS["real"], ls="-", zorder=5),
    "uDALES floor": dict(color="#BBBBBB", ls="-", zorder=1),
}
U_IN = r"$U_\mathrm{in}$"
NRMSE_LABEL = r"nRMSE (% of $U_\mathrm{in}$)"


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def _concat(paths: list[pathlib.Path], drop_kh: bool = False) -> xr.Dataset:
    parts = []
    for path in paths:
        with xr.open_dataset(path) as ds:
            if drop_kh:
                ds = ds.drop_vars(
                    [v for v in ds.data_vars if v.startswith("spectrum_")]
                ).drop_dims("kh")
            ds = ds.load().expand_dims(sample=[int(ds.attrs["sample"])])
            for key, value in ds.attrs.items():
                ds[f"attr_{key}"] = ("sample", [value])
            parts.append(ds)
    out = xr.concat(
        parts, dim="sample", combine_attrs="drop", coords="different", compat="equals"
    )
    if (
        "lead_time" in out.coords and "sample" in out["lead_time"].dims
    ):  # output times jitter
        out = out.assign_coords(
            lead_time=("lead", out["lead_time"].mean("sample").values)
        )
    return out


def read_setup(run_dir: pathlib.Path) -> dict[str, Any]:
    """A run dir of compute_rollout.py."""
    cfg = OmegaConf.load(run_dir / "config.yaml")
    models = yaml.safe_load((run_dir / "models.yaml").read_text())
    names = REFERENCES | {str(k): str(v) for k, v in cfg.display_names.items()}
    per = _concat(sorted((run_dir / "per_sample").glob("sample_*.nc")), drop_kh=True)
    skill = _concat(sorted((run_dir / "skill").glob("sample_*.nc")))
    slices = {
        int(p.stem.split("_")[1]): xr.load_dataset(p)
        for p in sorted((run_dir / "slices").glob("sample_*.nc"))
    }
    return {
        "labels": list(models),
        "names": names,
        "regimes": {str(k): str(v) for k, v in (cfg.get("regimes") or {}).items()},
        "metrics": xr.load_dataset(run_dir / "metrics.nc"),
        "models": models,
        "per": per,
        "skill": skill,
        "slices": slices,
        "T_mean": float(per["attr_ref_T"].mean()),
        "u_in": skill["attr_u_in"].values,
        "u_ref": per["attr_ref_u_ref"].values,
    }


def base_name(name: str) -> str:
    return name.split(" (")[0]


def line(name: str) -> dict[str, Any]:
    """Line style of a display name (see EXTRA_COLORS / REF_LINES)."""
    if name in REF_LINES:
        return dict(lw=1.0, **REF_LINES[name])
    base = base_name(name)
    color = EXTRA_COLORS.get(
        base, style.MODEL_LINES.get(base, {}).get("color", "#444444")
    )
    ls: Any = "-"
    if base == "SCALES-S":
        ls = (0, (1, 1))
    elif name.endswith("(zero-shot)") and not base.startswith("SCALES"):
        ls = ZERO_SHOT_LS
    return dict(lw=1.0, color=color, ls=ls, zorder=4 if base == "SCALES" else 3)


def legend_handles(names: Sequence[str]) -> list[Line2D]:
    """One entry per model (its solid line) and reference, plus a grey dashed
    entry when zero-shot baselines are drawn (dashed in their model colour;
    their solid line is then the fine-tuned model)."""
    bases = list(dict.fromkeys(n if n in REF_LINES else base_name(n) for n in names))
    handles = [Line2D([], [], label=b, **line(b)) for b in bases]
    if any(
        n.endswith("(zero-shot)") and not base_name(n).startswith("SCALES")
        for n in names
    ):
        handles.append(
            Line2D(
                [],
                [],
                label="zero-shot baseline",
                color="#777777",
                ls=ZERO_SHOT_LS,
                lw=1.0,
            )
        )
    return handles


# ---------------------------------------------------------------------------
# Per-trajectory values (pure numpy, tested)
# ---------------------------------------------------------------------------


def window_mask(lead_time: np.ndarray, spec: str, T_mean: float) -> np.ndarray:
    """Leads of a window spec: 'win' (all), 'h<h>' (t <= h T-bar), 'L<n>'."""
    lead = np.arange(1, len(lead_time) + 1)
    if spec == "win":
        return np.ones(len(lead), bool)
    if spec.startswith("h"):
        return lead_time <= float(spec[1:]) * T_mean + 1e-9
    if spec.startswith("L"):
        return lead == int(spec[1:])
    raise ValueError(spec)


def aggregate(curves: np.ndarray, mask: np.ndarray, how: str) -> np.ndarray:
    """(sample,) of (sample, lead) curves over the leads of `mask`: RMS or mean."""
    sel = curves[:, mask]
    return np.sqrt(np.mean(sel**2, axis=1)) if how == "rms" else np.mean(sel, axis=1)


def acc_horizon(
    acc: np.ndarray, lead_time: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """(sample,) first lead time with ACC < threshold (or NaN), else the last
    lead time, and whether that is censored."""
    out = np.empty(len(acc))
    censored = np.zeros(len(acc), bool)
    for i, a in enumerate(acc):
        below = np.flatnonzero(~(a >= threshold))
        if below.size:
            out[i] = lead_time[below[0]]
        else:
            out[i], censored[i] = lead_time[-1], True
    return out, censored


# Curves: key -> (dataset 'per' / 'skill', aggregation over leads).
CURVES = {
    "nrmse": ("skill", "rms"),
    "nrmse_ped": ("skill", "rms"),
    "acc_full": ("skill", "mean"),
}


def values(res: dict[str, Any], key: str, source: str) -> np.ndarray:
    """(sample,) per-trajectory value of a table key for one source (a label,
    'persistence', 'timemean' or 'floor': the first vs the second half of the
    uDALES window; NaN where not defined):
    '<curve>@<window>', 'stat:<name>' (compute_metrics.py window statistic),
    'ped_speed' (RMSE of the window time-mean pedestrian |u|, % of U_in),
    'tke_ped' (RMSE of the pedestrian resolved TKE / u_ref^2),
    't_acc' (s, about the full-trajectory mean), 'lambda_ratio', 'div_ratio'."""
    per, skill = res["per"], res["skill"]
    nan = np.full(per.sizes["sample"], np.nan)
    if "@" in key:
        curve, spec = key.split("@")
        where, how = CURVES[curve]
        ds = skill if where == "skill" else per
        if source not in ds["source"].values:
            return nan
        c = ds[curve].sel(source=source).values
        return aggregate(
            c, window_mask(per["lead_time"].values, spec, res["T_mean"]), how
        )
    if key.startswith("stat:"):
        src = "truth_halves" if source == FLOOR else source
        var = f"attr_stat_{key[5:]}__{src}"
        return per[var].values.astype(float) if var in per else nan
    if key == "ped_speed":
        if source == FLOOR:
            return 100 * skill["attr_floor_ped_speed_ms"].values / res["u_in"]
        if source not in per["source"].values:
            return nan
        return (
            100
            * per["ped_mean_speed_rmse"].sel(source=source).values
            * res["u_ref"]
            / res["u_in"]
        )
    if key == "tke_ped":
        return (
            nan
            if source not in per["source"].values
            else per["ped_tke_rmse"].sel(source=source).values
        )
    if key == "t_acc":
        if source not in skill["source"].values or source == TIMEMEAN:
            return nan
        return acc_horizon(
            skill["acc_full"].sel(source=source).values, per["lead_time"].values, 0.5
        )[0]
    if key in ("lambda_ratio", "div_ratio"):
        if source not in per["source"].values:
            return nan
        curve = "integral_length" if key == "lambda_ratio" else "divergence_rms"
        own = per[curve].sel(source=source).values.mean(axis=1)
        return own / per[curve].sel(source=TRUTH).values.mean(axis=1)
    raise KeyError(key)


def censored(res: dict[str, Any], source: str) -> bool:
    skill = res["skill"]
    if source not in skill["source"].values or source == TIMEMEAN:
        return False
    return bool(
        acc_horizon(
            skill["acc_full"].sel(source=source).values,
            res["per"]["lead_time"].values,
            0.5,
        )[1].any()
    )


def decimals(vals: Sequence[float], sig: int = 3) -> int:
    """Decimals that give `sig` significant digits to the typical |value|."""
    v = np.abs(np.asarray([x for x in vals if np.isfinite(x)], float))
    v = v[v > 0]
    if not v.size:
        return 2
    return int(max(0, sig - 1 - np.floor(np.log10(np.median(v)))))


def number(x: float, d: int) -> str:
    if not np.isfinite(x):
        return "--"
    return f"{round(x, d) + 0.0:.{d}f}".replace("-", "$-$")


def ge(text: str) -> str:
    """Prefix a cell with >= (inside its bold)."""
    if text.startswith(r"\textbf{"):
        return r"\textbf{$\ge$" + text[len(r"\textbf{") :]
    return r"$\ge$" + text


def cell(
    vals: np.ndarray,
    d: int,
    bold: bool = False,
    spread: str = "std",
    d_pm: int | None = None,
) -> str:
    """'mean{\\scriptsize +- std}' (spread 'std') or 'median{\\scriptsize
    [min, max]}' (spread 'range') across trajectories; '--' if undefined."""
    vals = np.asarray(vals, float)
    if not np.isfinite(vals).all():
        return "--"
    dp = d if d_pm is None else d_pm
    if spread == "range":
        text = (
            number(float(np.median(vals)), d)
            + rf"{{\scriptsize\,[{number(vals.min(), dp)}, {number(vals.max(), dp)}]}}"
        )
    else:
        text = (
            number(float(np.mean(vals)), d)
            + rf"{{\scriptsize$\pm${number(float(np.std(vals)), dp)}}}"
        )
    return rf"\textbf{{{text}}}" if bold else text


def significant_best(
    vals: dict[str, np.ndarray],
    best: Any,
    floor: np.ndarray | None = None,
    alpha: float = 0.05,
) -> set[str]:
    """The model with the best mean, if it beats the runner-up in a paired t
    test over the trajectories (p < alpha) and, when a uDALES floor is given,
    by more than the floor's mean; else nobody. `best`: 'min', 'max' or a
    target value (then |value - target| is compared)."""
    score = {}
    for k, v in vals.items():
        v = np.asarray(v, float)
        if not np.isfinite(v).all():
            continue
        score[k] = (
            v if best == "min" else -v if best == "max" else np.abs(v - float(best))
        )
    if len(score) < 2:
        return set()
    order = sorted(score, key=lambda k: float(np.mean(score[k])))
    first, second = order[0], order[1]
    diff = score[second] - score[first]
    if np.allclose(diff, 0):
        return set()
    p = stats.ttest_rel(score[first], score[second]).pvalue
    if not p < alpha:
        return set()
    if (
        floor is not None
        and np.isfinite(floor).all()
        and float(np.mean(diff)) <= float(np.mean(np.abs(floor)))
    ):
        return set()
    return {first}


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

HEADER = "% Produced by papers/SCALES_experiments/plot_rollout.py from results/rollout (compute_rollout.py)."
SIG_NOTE = (
    "% Bold: the best model when it beats the runner-up in a paired t test over the trajectories (p < 0.05)"
    " and, where a uDALES floor exists, by more than the floor; bold among models only (persistence, time mean,"
    " floor never); a censored t_ACC is never bold; otherwise nothing is bold."
)


def describe(res: dict[str, Any], title: str) -> str:
    per = res["per"]
    return (
        f"% {title}: {per.sizes['sample']} test trajectories, {per.sizes['lead']} lead steps of 5 s from frame "
        f"{int(per['attr_start'].values[0])}; T-bar = {res['T_mean']:.1f} s; U_in = {np.mean(res['u_in']):.2f} m/s (mean)."
    )


def main_table(
    setups: dict[str, dict[str, Any]], leads: Sequence[int], exclude: Sequence[str]
) -> str:
    """Main text: per setup the main models, persistence and the time mean;
    Param., nRMSE at `leads`, t_ACC and the pedestrian time-mean speed error
    with the uDALES floor in the block header."""
    a, b = int(leads[0]), int(leads[1])
    cols = [
        (f"nrmse@L{a}", rf"nRMSE$_{{{5 * a}\,\mathrm{{s}}}}$", "min"),
        (f"nrmse@L{b}", rf"nRMSE$_{{{5 * b}\,\mathrm{{s}}}}$", "min"),
        ("t_acc", r"$t_\mathrm{ACC}$ (s)", "max"),
        ("ped_speed", r"$\epsilon_{\overline{|\mathbf{u}|}}$", "min"),
    ]
    lines = [
        "% Rollout accuracy, main text: UrbanTALES test (pre-trained models) and Barcelona (ZS: zero-shot, FT: fine-tuned).",
        HEADER,
        *(describe(res, SHORT[k]) for k, res in setups.items()),
        "% nRMSE: RMSE over u, v, w on fluid cells at the given lead time, in % of the trajectory-mean inflow speed U_in.",
        "% t_ACC: first lead time with ACC < 0.5, ACC about the full-trajectory uDALES mean (>=: some trajectory never drops).",
        "% eps: RMSE of the 250 s time-mean speed at 2 m, % of U_in; floor: uDALES first vs second half of the window.",
        "% Time mean: the full-trajectory uDALES mean as a constant prediction. Mean +- population std across trajectories (every row).",
        SIG_NOTE,
        r"\setlength{\tabcolsep}{1.2pt}",
        r"\begin{tabular}{lr" + "c" * len(cols) + "}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{nRMSE (\%)$\downarrow$} & $t_\mathrm{ACC}$ & $\epsilon_{\overline{|\mathbf{u}|}}$ \\",
        r"\cmidrule(lr){3-4}",
        rf"& Param. & {5 * a}\,s & {5 * b}\,s & (s)$\uparrow$ & (\%)$\downarrow$ \\",
    ]
    ncol = 2 + len(cols)
    for key, res in setups.items():
        labels = [s for s in res["labels"] if base_name(res["names"][s]) not in exclude]
        sources = [*labels, PERSISTENCE, TIMEMEAN]
        floor = values(res, "ped_speed", FLOOR)
        lines += [
            r"\midrule",
            rf"\multicolumn{{{ncol}}}{{l}}{{\emph{{{SHORT[key]}}}}} \\",
        ]
        cells: dict[str, list[str]] = {s: [] for s in sources}
        for k, _, best in cols:
            vals = {s: values(res, k, s) for s in sources}
            fl = floor if k == "ped_speed" else None
            bold = significant_best({s: vals[s] for s in labels}, best, fl)
            if k == "t_acc":
                bold = {s for s in bold if not censored(res, s)}
            d = 1
            for s in sources:
                text = cell(vals[s], 0 if k == "t_acc" else d, s in bold)
                if k == "t_acc" and censored(res, s) and text != "--":
                    text = ge(text)
                cells[s].append(text)
        for s in sources:
            name = (
                res["names"][s]
                .replace(" (zero-shot)", r"\,{\scriptsize ZS}")
                .replace(" (fine-tuned)", r"\,{\scriptsize FT}")
            )
            par = (
                f"{res['models'][s]['n_parameters'] / 1e6:.1f}M"
                if s in res["models"]
                else "--"
            )
            lines.append(" & ".join([name, par, *cells[s]]) + r" \\")
        lines.append(
            " & ".join(["uDALES floor", "--", "--", "--", "--", cell(floor, 1)])
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


# Full appendix tables: (key, label, best, significant digits or decimals for
# dB, scale). nRMSE in % of U_in; the appendix metrics per u_ref / H.
FULL_ROWS = [
    ("nrmse@L5", r"nRMSE, 25\,s (\%)", "min", 3, 1.0),
    ("nrmse@L10", r"nRMSE, 50\,s (\%)", "min", 3, 1.0),
    ("nrmse@win", r"nRMSE, window (\%)", "min", 3, 1.0),
    ("nrmse_ped@win", r"nRMSE$_\mathrm{ped}$, window (\%)", "min", 3, 1.0),
    ("acc_full@win", r"ACC, window", "max", 2, 1.0),
    ("t_acc", r"$t_\mathrm{ACC}$ (s)", "max", 3, 1.0),
    ("stat:mean_u_rmse", r"RMSE$_{\bar u}/u_\mathrm{ref}$", "min", 2, 1.0),
    ("stat:tke_rmse", r"RMSE$_k/u_\mathrm{ref}^2\times10^2$", "min", 2, 100.0),
    ("ped_speed", r"$\epsilon_{\overline{|\mathbf{u}|}}$ (\%)", "min", 2, 1.0),
    ("stat:spectra_db_u_mid", r"$E_{u'}$, 16--32\,m (dB)", 0.0, 1, 1.0),
    ("lambda_ratio", r"$\Lambda_y/\Lambda_y^\mathrm{uDALES}$", 1.0, 3, 1.0),
    ("div_ratio", r"$\rho_{\nabla\cdot}$", 1.0, 2, 1.0),
]
NO_REFERENCE = {"stat:spectra_db_u_mid", "lambda_ratio", "div_ratio"}
RULE_AFTER = ("t_acc", "ped_speed")  # \midrule after these rows


def full_table(res: dict[str, Any], title: str, exclude: Sequence[str] = ()) -> str:
    """Appendix (transposed): one row per metric; the models, persistence,
    the time mean and the uDALES floor as columns; mean +- std across the
    trajectories for every column."""
    labels = [s for s in res["labels"] if base_name(res["names"][s]) not in exclude]
    sources = [*labels, PERSISTENCE, TIMEMEAN, FLOOR]
    heads = [base_name(res["names"][s]) for s in sources]
    heads = [h.replace("uDALES floor", "Floor") for h in heads]
    regimes = [
        res["names"][s][len(base_name(res["names"][s])) :].strip(" ()") for s in sources
    ]
    lines = [
        f"% Rollout metrics, {title} (appendix).",
        HEADER,
        describe(res, title),
        "% nRMSE in % of U_in; the other metrics per trajectory / u_ref, H (metrics_reference.pdf). ACC about the",
        "% full-trajectory uDALES mean. Window statistics over the 50 leads; Floor: uDALES first vs second half of the",
        "% window (window statistics only). Time mean: the full-trajectory uDALES mean as a constant prediction.",
        "% Mean +- population std across trajectories (every column). dB: 10 log10 of band energy",
        "% vs uDALES (0 exact); ratios: 1 exact. Persistence has no spectral-energy entry (its fluctuations are frozen).",
        SIG_NOTE,
        r"\footnotesize",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\begin{tabular}{l" + "c" * len(sources) + "}",
        r"\toprule",
        " & ".join(["", *heads]) + r" \\",
        *([" & ".join(["", *regimes]) + r" \\"] if any(regimes) else []),
        r"\midrule",
    ]
    for k, label, best, sig, scale in FULL_ROWS:
        vals = {s: scale * values(res, k, s) for s in sources}
        if k in NO_REFERENCE:
            vals[PERSISTENCE] = np.full_like(vals[PERSISTENCE], np.nan)
        if not (k.startswith("stat:") or k == "ped_speed"):
            vals[FLOOR] = np.full_like(vals[FLOOR], np.nan)
        if not k.startswith("nrmse"):
            vals[TIMEMEAN] = np.full_like(vals[TIMEMEAN], np.nan)
        is_db = isinstance(best, float) and best == 0.0
        d = (
            sig
            if is_db
            else decimals(
                [np.mean(v) for s, v in vals.items() if np.isfinite(v).all()], sig
            )
        )
        if (
            k.startswith("nrmse") or k == "ped_speed"
        ):  # % of U_in: one decimal throughout
            d = 1
        if k == "t_acc":
            d = 0
        floor = vals[FLOOR] if np.isfinite(vals[FLOOR]).all() else None
        bold = significant_best({s: vals[s] for s in labels}, best, floor)
        if k == "t_acc":
            bold = {s for s in bold if not censored(res, s)}
        if k == "div_ratio":
            d = 2
        d = untie(vals, labels, bold, d)
        row = []
        for s in sources:
            text = cell(vals[s], d, s in bold)
            if k == "t_acc" and censored(res, s) and text != "--":
                text = ge(text)
            row.append(text)
        marker = (
            {"min": r"$\downarrow$", "max": r"$\uparrow$"}[best]
            if isinstance(best, str)
            else rf"$\to{float(best):g}$"
        )
        lines.append(" & ".join([f"{label} {marker}", *row]) + r" \\")
        if k in RULE_AFTER:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def untie(
    vals: dict[str, np.ndarray],
    labels: Sequence[str],
    bold: set[str],
    d: int,
    extra: int = 2,
) -> int:
    """Decimals `d`, raised (by at most `extra`) until the bold model's printed
    mean differs from every other model's (a bold value never ties in print)."""
    for _ in range(extra):
        if not bold:
            return d
        (b,) = bold
        own = number(float(np.mean(vals[b])), d)
        if all(
            number(float(np.mean(vals[s])), d) != own
            for s in labels
            if s != b and np.isfinite(vals[s]).all()
        ):
            return d
        d += 1
    return d


def per_trajectory_table(
    setups: dict[str, dict[str, Any]], excludes: dict[str, Sequence[str]]
) -> str:
    """Appendix: one block per setup, one row per test trajectory with the
    window nRMSE of each model (the values the paired t tests compare) and of
    the time mean. Trajectory names as in ae_per_trajectory.tex."""
    width = 1 + max(
        len(
            [
                s
                for s in r["labels"]
                if base_name(r["names"][s]) not in excludes.get(k, ())
            ]
        )
        + 1
        for k, r in setups.items()
    )
    lines = [
        "% Rollout error per test trajectory (appendix): window nRMSE (% of U_in) of each model and of the uDALES",
        "% time mean (the full-trajectory mean as a constant prediction); no bold.",
        HEADER,
        *(describe(res, SHORT[k]) for k, res in setups.items()),
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{l" + "c" * (width - 1) + "}",
        r"\toprule",
    ]
    for b, (key, res) in enumerate(setups.items()):
        per = res["per"]
        labels = [
            s
            for s in res["labels"]
            if base_name(res["names"][s]) not in excludes.get(key, ())
        ]
        sources = [*labels, TIMEMEAN]
        pad = [""] * (width - 1 - len(sources))
        heads = [base_name(res["names"][s]) for s in sources]
        regimes = [
            {"zero-shot": "ZS", "fine-tuned": "FT"}.get(
                res["names"][s][len(base_name(res["names"][s])) :].strip(" ()"), ""
            )
            for s in sources
        ]
        if b:
            lines.append(r"\midrule")
        lines.append(" & ".join([rf"\emph{{{SHORT[key]}}}", *heads, *pad]) + r" \\")
        if any(regimes):
            lines.append(" & ".join(["", *regimes, *pad]) + r" \\")
        lines.append(rf"\cmidrule(lr){{2-{len(sources) + 1}}}")
        vals = {s: values(res, "nrmse@win", s) for s in sources}
        names = [
            n.replace("°", r"$^\circ$")
            for n in trajectory_labels(
                [str(g) for g in per["attr_geometry"].values], key
            )
        ]
        for j in range(per.sizes["sample"]):
            lines.append(
                " & ".join([names[j], *(number(vals[s][j], 1) for s in sources), *pad])
                + r" \\"
            )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def training_table(
    facts: dict[str, Any],
    names: dict[str, str],
    params: dict[str, int],
    init_names: dict[str, str],
) -> str:
    """Appendix: what each model folder records about its training."""
    lines = [
        "% Training facts read from the model folders (config.yaml, metrics.csv) of every rollout model (appendix).",
        HEADER,
        "% Epochs and hours: the LAST training stage only (as logged in metrics.csv, wall-clock; the GPU count is not",
        "% recorded); Init.: what the stage started from (LoRA r: low-rank adapters of rank r, merged after training).",
        "% K: rollout steps of the loss, gradients through the last n_grad of them. Checkpoint: the epoch with the lowest",
        "% validation loss; training stops after `patience` epochs without improvement or at the epoch limit.",
        "% All stages trained in bfloat16 mixed precision.",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lrlrrccrr}",
        r"\toprule",
        r"Model & Param. & Init. & Epochs & Hours & $K$ & $n_\mathrm{grad}$ & Best ep. & Patience \\",
        r"\midrule",
    ]
    for folder, f in facts.items():
        init = init_names.get(
            f["initialised_from"] or "",
            (
                "scratch"
                if not f["initialised_from"]
                else str(f["initialised_from"]).replace("_", r"\_")
            ),
        )
        lora = f", LoRA {f['lora_rank']}" if f["lora_rank"] else ""
        lines.append(
            " & ".join(
                [
                    names.get(folder, folder),
                    f"{params.get(folder, 0) / 1e6:.1f}M" if folder in params else "--",
                    init + lora,
                    str(f["epochs_logged"]),
                    f"{f['hours_logged']:.1f}",
                    str(f["loss_horizon"]),
                    str(f["grad_unroll_steps"] or f["loss_horizon"]),
                    str(f["best_val_epoch"]),
                    "--" if f.get("patience") is None else str(f["patience"]),
                ]
            )
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Line figures
# ---------------------------------------------------------------------------


def band(
    ax: plt.Axes, t: np.ndarray, curves: np.ndarray, name: str, alpha: float = 0.13
) -> None:
    """Mean over the trajectories with a +- std band."""
    st = line(name)
    m, s = np.nanmean(curves, axis=0), np.nanstd(curves, axis=0)
    ax.plot(t, m, **st)
    ax.fill_between(
        t,
        m - s,
        m + s,
        color=st["color"],
        alpha=alpha,
        lw=0,
        zorder=st.get("zorder", 3) - 0.5,
    )


def main_sources(res: dict[str, Any], exclude: Sequence[str]) -> list[str]:
    return [s for s in res["labels"] if base_name(res["names"][s]) not in exclude]


def panel_label(ax: plt.Axes, label: str) -> None:
    """Bold (a), (b), ... above the top-left corner, clear of the y tick labels."""
    ax.text(
        -0.04,
        1.07,
        f"({label})",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontweight="bold",
    )


def note(ax: plt.Axes, text: str) -> None:
    """A small grey note on an opaque background in the corner of `ax` with
    the fewest drawn line points (call after plotting)."""
    corners = [
        (0.97, 0.03, "right", "bottom"),
        (0.97, 0.97, "right", "top"),
        (0.03, 0.03, "left", "bottom"),
        (0.03, 0.97, "left", "top"),
    ]
    pts = []
    for ln in ax.get_lines():
        xy = np.column_stack(ln.get_data()).astype(float)
        if len(xy):
            pts.append(ax.transAxes.inverted().transform(ax.transData.transform(xy)))
    pts_all = np.concatenate(pts) if pts else np.zeros((0, 2))

    def crowd(c: tuple) -> int:
        x, y, ha, va = c
        x0, x1 = (x - 0.5, x) if ha == "right" else (x, x + 0.5)
        y0, y1 = (y, y + 0.18) if va == "bottom" else (y - 0.18, y)
        inside = (
            (pts_all[:, 0] >= x0)
            & (pts_all[:, 0] <= x1)
            & (pts_all[:, 1] >= y0)
            & (pts_all[:, 1] <= y1)
        )
        return int(inside.sum())

    x, y, ha, va = min(corners, key=crowd)
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=5.5,
        color="#444444",
        bbox=dict(fc="white", ec="none", pad=0.5, alpha=1.0),
        zorder=20,
    )


def clip_axis(
    ax: plt.Axes, top: float, clipped: Sequence[str], direction: str = "above"
) -> None:
    """Upper y limit `top`; a note naming the curves drawn outside the axes
    (`direction`: 'above', 'below' or 'above and below')."""
    ax.set_ylim(top=top)
    if clipped:
        note(ax, f"{', '.join(clipped)} {direction} the axis")


def nrmse_panel(
    ax: plt.Axes, res: dict[str, Any], sources: Sequence[str], key: str = "nrmse"
) -> list[str]:
    """nRMSE (% U_in) vs lead time with bands; the time-mean and persistence
    references; returns the display names drawn."""
    skill, t = res["skill"], res["per"]["lead_time"].values
    drawn = []
    for s in [*sources, PERSISTENCE, TIMEMEAN]:
        name = res["names"][s]
        band(
            ax,
            t,
            skill[key].sel(source=s).values,
            name,
            (
                0.0
                if s in (PERSISTENCE, TIMEMEAN) or base_name(name) == "Local-FNO"
                else 0.13
            ),
        )
        drawn.append(name)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(bottom=0)
    return drawn


def clip_nrmse(
    axes: Sequence[plt.Axes], setups: dict[str, dict[str, Any]], exclude: Sequence[str]
) -> None:
    """Shared nRMSE y limit: 1.3 x the largest trajectory-mean curve of the
    models other than Local-FNO and the references; Local-FNO clipped."""
    tops = []
    for r in setups.values():
        sk = r["skill"]
        for s in [*main_sources(r, exclude), PERSISTENCE, TIMEMEAN]:
            if base_name(r["names"].get(s, s)) == "Local-FNO":
                continue
            tops.append(float(np.nanmax(sk["nrmse"].sel(source=s).values.mean(0))))
    hi = 1.3 * max(tops)
    for ax, r in zip(axes, setups.values()):
        over = [
            s
            for s in main_sources(r, exclude)
            if float(np.nanmax(r["skill"]["nrmse"].sel(source=s).values.mean(0))) > hi
        ]
        ax.set_ylim(0, hi)
        clip_axis(ax, hi, ["Local-FNO"] if over else [])


def legend_order(name: str) -> tuple:
    refs = {"Persistence": 8, "Time mean": 9, "uDALES": 0, "uDALES floor": 10}
    bases = {"SCALES": 1, "SCALES-S": 2, "SSRolling": 3, "Local-FNO": 4}
    return (refs.get(name, bases.get(base_name(name), 5)), "fine" in name)


def plot_curves(
    setups: dict[str, dict[str, Any]], lead: int, path: pathlib.Path
) -> None:
    """Two rows (datasets) x the volume ACC (the one of t_ACC) and the TKE
    ratio vs lead time, the spanwise spectrum of u' and the density of u' at
    the canopy top at `lead`; ranges set by the models other than Local-FNO
    (clipped, annotated)."""
    fig, axes = plt.subplots(
        len(setups),
        4,
        figsize=(style.TEXT_WIDTH, 1.55 * len(setups) + 0.6),
        squeeze=False,
    )
    names: list[str] = []
    for r, (key, res) in enumerate(setups.items()):
        per, skill, m = res["per"], res["skill"], res["metrics"]
        t = per["lead_time"].values
        models = res["labels"]
        others = [s for s in models if base_name(res["names"][s]) != "Local-FNO"]
        lfno = [s for s in models if base_name(res["names"][s]) == "Local-FNO"]
        # (a) ACC about the full-trajectory mean over all fluid cells
        ax = axes[r, 0]
        for s in [*models, PERSISTENCE]:
            band(
                ax,
                t,
                skill["acc_full"].sel(source=s).values,
                res["names"][s],
                0.0 if s == PERSISTENCE or s in lfno else 0.12,
            )
            names.append(res["names"][s])
        ax.axhline(0.5, color="#999999", lw=0.4, ls="--")
        ax.set_ylim(top=1.0)
        ax.set_ylabel("ACC", labelpad=1)
        # (b) TKE per trajectory over uDALES' (1: exact)
        ax = axes[r, 1]
        ref = per["tke"].sel(source=TRUTH).values
        ratios = {s: per["tke"].sel(source=s).values / ref for s in models}
        for s in models:
            band(ax, t, ratios[s], res["names"][s], 0.0 if s in lfno else 0.1)
        ax.axhline(1.0, **{**line("uDALES"), "lw": 0.8})
        means = {s: np.nanmean(ratios[s], axis=0) for s in models}
        lo = min(0.8, 0.95 * min(np.nanmin(means[s]) for s in others))
        top = max(1.2, 1.1 * max(np.nanmax(means[s]) for s in others))
        ax.set_ylim(bottom=lo)
        above = any(np.nanmax(means[s]) > top for s in lfno)
        below = any(np.nanmin(means[s]) < lo for s in lfno)
        way = "above and below" if above and below else "above" if above else "below"
        clip_axis(ax, top, ["Local-FNO"] if above or below else [], way)
        ax.set_ylabel(r"$k/k^\mathrm{uDALES}$", labelpad=1)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4, steps=[1, 2, 5, 10]))
        for ax in axes[r, :2]:
            ax.set_xlim(0, t[-1])
            ax.set_xlabel("lead time (s)", labelpad=1)
        # (c) spanwise spectrum and (d) density of u' at the canopy top at `lead`
        sources = [TRUTH, *models]
        names += [res["names"][s] for s in sources]
        kh = m["kh"].values
        for s in sources:
            e = m["spectrum_u"].sel(source=s, lead=lead).values
            axes[r, 2].loglog(kh, np.where(e > 0, e, np.nan), **line(res["names"][s]))
        axes[r, 2].set_ylabel(r"$E_{u'}/(u_\mathrm{ref}^2 H)$", labelpad=1)
        axes[r, 2].set_xlabel(r"$\kappa_y H$", labelpad=1)
        x = m["pdf_bin_centre"].sel(var="u").values
        for s in sources:
            dens = m["pdf"].sel(source=s, pdf_lead=lead, var="u").values
            if not np.isnan(dens).all():
                axes[r, 3].semilogy(
                    x, np.where(dens > 0, dens, np.nan), **line(res["names"][s])
                )
        axes[r, 3].set_ylabel("PDF", labelpad=1)
        axes[r, 3].set_xlabel(r"$u'/u_\mathrm{ref}$", labelpad=1)
        axes[r, 3].set_xlim(x[0], x[-1])
        for ax in axes[r]:
            ax.tick_params(pad=1.5)
        axes[r, 0].text(
            -0.42,
            0.5,
            SHORT[key],
            transform=axes[r, 0].transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontsize=7.5,
        )
    for i, ax in enumerate(axes.flat):
        panel_label(ax, "abcdefgh"[i])
    order = sorted(dict.fromkeys(names), key=legend_order)
    fig.legend(
        handles=legend_handles(order),
        loc="lower center",
        bbox_to_anchor=(0.5, 1 - 0.38 / fig.get_figheight()),
        ncol=7,
        fontsize=6.5,
        handlelength=2.2,
        columnspacing=1.0,
        borderaxespad=0,
    )
    fig.subplots_adjust(
        wspace=0.42,
        hspace=0.55,
        left=0.09,
        right=0.99,
        bottom=0.1,
        top=1 - 0.62 / fig.get_figheight(),
    )
    style.save(fig, path)


def plot_profiles(setups: dict[str, dict[str, Any]], path: pathlib.Path) -> None:
    """Column figure, rows: datasets; window profiles (trajectory means) of the
    resolved TKE and -<u'w'> against z / H-bar, with the uDALES floor (first
    and second half of the window, grey)."""
    fig, axes = plt.subplots(
        len(setups),
        2,
        figsize=(style.COLUMN_WIDTH, 1.6 * len(setups) + 0.75),
        squeeze=False,
    )
    labels = (
        r"$\langle k\rangle/u_\mathrm{ref}^2$",
        r"$-\langle u_x'w'\rangle/u_\mathrm{ref}^2$",
    )
    names: list[str] = []
    for r, (key, res) in enumerate(setups.items()):
        m, skill = res["metrics"], res["skill"]
        z = m["z_over_H"].values
        sources = [TRUTH, *res["labels"]]
        for ax, k, lab in zip(axes[r], ("tke", "uw"), labels):
            for half in ("first", "second"):
                prof = skill[f"profile_{k}_{half}"].values / res["u_ref"][:, None] ** 2
                ax.plot(prof.mean(0), z, **line("uDALES floor"))
            vals = []
            for s in sources:
                v = m[f"profile_{k}"].sel(source=s).values
                ax.plot(v, z, **line(res["names"][s]))
                if base_name(res["names"][s]) != "Local-FNO":
                    vals.append(v)
            lo, hi = np.nanmin(vals), np.nanmax(vals)
            pad = 0.1 * (hi - lo)
            ax.set_xlim(min(0.0, lo - pad), hi + pad)
            if any(
                np.nanmax(m[f"profile_{k}"].sel(source=s).values) > hi + pad
                for s in res["labels"]
            ):
                ax.text(
                    1.0,
                    1.07,
                    "Local-FNO beyond the axis",
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=5.5,
                    color="#444444",
                )
            ax.xaxis.set_major_locator(plt.MaxNLocator(3))
            ax.axhline(1.0, color="#999999", lw=0.5, ls="--")
            ax.set_xlabel(lab, labelpad=1)
            ax.set_ylim(0, float(z[-1]))
        axes[r, 0].set_ylabel(rf"{SHORT[key]}" + "\n" + r"$z/H$", labelpad=1)
        names += [res["names"][s] for s in sources]
    for i, ax in enumerate(axes.flat):
        ax.tick_params(pad=1.5)
        panel_label(ax, "abcd"[i])
    order = sorted(dict.fromkeys([*names, "uDALES floor"]), key=legend_order)
    handles = legend_handles(order)
    for h in handles:
        if h.get_label() == "uDALES floor":
            h.set_label("uDALES, window halves")
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1 - 0.62 / fig.get_figheight()),
        ncol=3,
        fontsize=6,
        handlelength=2.2,
        columnspacing=0.8,
        borderaxespad=0,
    )
    fig.subplots_adjust(
        wspace=0.3,
        hspace=0.5,
        left=0.17,
        right=0.97,
        bottom=0.08,
        top=1 - 0.8 / fig.get_figheight(),
    )
    style.save(fig, path)


def inside_runs(ok: np.ndarray, shortest: int = 3) -> np.ndarray:
    """`ok` without its runs of fewer than `shortest` consecutive True
    (a curve that leaves the axis leaves no stub at the edge)."""
    out = ok.copy()
    i = 0
    while i < len(ok):
        if ok[i]:
            j = i
            while j < len(ok) and ok[j]:
                j += 1
            if j - i < shortest and j - i < len(ok):
                out[i:j] = False
            i = j
        else:
            i += 1
    return out


def plot_wall_height(
    setups: dict[str, dict[str, Any]], leads: Sequence[int], path: pathlib.Path
) -> None:
    """Rows: datasets; nRMSE (% of U_in) vs wall distance (fluid cells below
    the reference level) and vs z / H at the two `leads` (trajectory means)."""
    fig, axes = plt.subplots(
        len(setups),
        4,
        figsize=(style.TEXT_WIDTH, 1.75 * len(setups) + 0.2),
        squeeze=False,
    )
    for r, (key, res) in enumerate(setups.items()):
        per = res["per"]
        scale = 100 * (res["u_ref"] / res["u_in"])[:, None]
        lo, hi = per["wall_lo"].values, per["wall_hi"].values
        xw = np.where(np.isfinite(hi), 0.5 * (lo + hi), lo + 16)
        zH = per["z"].values[None, :] / per["attr_ref_H"].values[:, None]
        names = []
        for s in [*res["labels"], PERSISTENCE]:
            name = res["names"][s]
            names.append(name)
            for j, lead in enumerate(leads):
                w = per["rmse_wall"].sel(source=s, lead=lead).values * scale
                axes[r, j].plot(
                    xw, np.nanmean(w, axis=0), marker="o", ms=1.6, **line(name)
                )
                h = per["rmse_level"].sel(source=s, lead=lead).values * scale
                axes[r, 2 + j].plot(
                    np.nanmean(h, axis=0),
                    np.nanmean(zH, axis=0),
                    clip_on=True,
                    **line(name),
                )
        for j, lead in enumerate(leads):
            for ax in (axes[r, j], axes[r, 2 + j]):
                if r == 0:
                    ax.set_title(f"$t = {5 * lead}$ s", pad=3, fontsize=7)
            axes[r, j].set_ylim(bottom=0)
            axes[r, 2 + j].set_xlim(left=0)
            axes[r, 2 + j].axhline(1.0, color="#999999", lw=0.5, ls="--")
            ticks = [8.0, 24.0, 48.0]
            axes[r, j].set_xticks(
                [*ticks, xw[-1]], [f"{t:g}" for t in ticks] + [f">{lo[-1]:g}"]
            )
            axes[r, 2 + j].text(
                0.03,
                1.0,
                "$z = H$",
                transform=axes[r, 2 + j].get_yaxis_transform(),
                fontsize=5.5,
                color="#777777",
                va="bottom",
            )
        # y / x ranges from the models other than Local-FNO (clipped, annotated)
        keep = [
            s
            for s in [*res["labels"], PERSISTENCE]
            if base_name(res["names"][s]) != "Local-FNO"
        ]
        wmax = max(
            float(
                np.nanmax(
                    np.nanmean(
                        per["rmse_wall"].sel(source=s, lead=L).values * scale, axis=0
                    )
                )
            )
            for s in keep
            for L in leads
        )
        hmax = max(
            float(
                np.nanmax(
                    np.nanmean(
                        per["rmse_level"].sel(source=s, lead=L).values * scale, axis=0
                    )
                )
            )
            for s in keep
            for L in leads
        )
        lf = [s for s in res["labels"] if base_name(res["names"][s]) == "Local-FNO"]
        for j, L in enumerate(leads):
            over = any(
                float(
                    np.nanmax(
                        np.nanmean(
                            per["rmse_wall"].sel(source=s, lead=L).values * scale,
                            axis=0,
                        )
                    )
                )
                > 1.3 * wmax
                for s in lf
            )
            axes[r, j].set_ylim(0, 1.3 * wmax)
            clip_axis(axes[r, j], 1.3 * wmax, ["Local-FNO"] if over else [])
            axes[r, 2 + j].set_xlim(0, 1.3 * hmax)
            for ln in axes[
                r, 2 + j
            ].get_lines():  # no clipped line stub at the right edge
                x, y = (np.asarray(a, float) for a in ln.get_data())
                if len(x) > 2:
                    ln.set_data(np.where(inside_runs(x <= 1.3 * hmax), x, np.nan), y)
            if any(
                float(
                    np.nanmax(
                        np.nanmean(
                            per["rmse_level"].sel(source=s, lead=L).values * scale,
                            axis=0,
                        )
                    )
                )
                > 1.3 * hmax
                for s in lf
            ):
                note(axes[r, 2 + j], "Local-FNO beyond the axis")
        axes[r, 0].set_ylabel(f"{SHORT[key]}\n" + NRMSE_LABEL, labelpad=1)
        axes[r, 2].set_ylabel(r"$z/H$", labelpad=1)
        axes[r, 3].legend(
            handles=legend_handles(names),
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            fontsize=6,
            handlelength=2.0,
            borderaxespad=0,
        )
    for j in range(2):
        axes[-1, j].set_xlabel("wall distance (m)", labelpad=1)
        axes[-1, 2 + j].set_xlabel(NRMSE_LABEL, labelpad=1)
    for i, ax in enumerate(axes.flat):
        ax.tick_params(pad=1.5)
        panel_label(ax, "abcdefgh"[i])
    fig.subplots_adjust(
        wspace=0.38, hspace=0.35, left=0.08, right=0.8, bottom=0.11, top=0.95
    )
    style.save(fig, path)


# ---------------------------------------------------------------------------
# Field figures
# ---------------------------------------------------------------------------


def extent(sl: xr.Dataset) -> list[float]:
    x, y = sl["x"].values, sl["y"].values
    dx, dy = x[1] - x[0], y[1] - y[0]
    return [x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2]


def pick(
    res: dict[str, Any], sl: xr.Dataset, wanted: Sequence[str]
) -> tuple[list[int], list[str]]:
    """Indices into the slice sources of uDALES and the `wanted` display names."""
    names = [res["names"].get(str(s), str(s)) for s in sl["source"].values]
    idx = [0] + [names.index(w) for w in wanted if w in names]
    return idx, [names[i] for i in idx]


def case_label(key: str, sl: xr.Dataset, res: dict[str, Any]) -> str:
    if key == "barcelona":
        return f"Barcelona {int(sl.attrs['sample']) + 1}"
    geoms = [str(g) for g in res["per"]["attr_geometry"].values]
    name = trajectory_labels(geoms, key)[int(sl.attrs["sample"])]
    return f"{name} ({'seen' if int(sl.attrs['seen_in_training']) else 'unseen'})"


def plot_slices(
    res: dict[str, Any],
    key: str,
    sl: xr.Dataset,
    wanted: Sequence[str],
    leads: Sequence[int],
    path: pathlib.Path,
) -> None:
    """|u| at 2 m at `leads`: per lead a row of uDALES and the models and a
    row of the models' |u| - uDALES' |u| (its first slot: the lead and the
    colour bars); shared colour scales."""
    idx, names = pick(res, sl, wanted)
    li = [list(sl["lead"].values).index(lead) for lead in leads]
    speed = sl["speed"].values[idx][:, li, 0]  # (source, lead, y, x)
    fluid = sl["fluid"].values[0].astype(bool)
    ny, nx = fluid.shape
    ncol = len(names)
    W = style.TEXT_WIDTH
    left, gap = 0.05, 0.04
    pw = (W - left - 0.05 - gap * (ncol - 1)) / ncol
    ph = pw * ny / nx
    top, rgap, bgap = 0.2, 0.05, 0.14
    H = top + len(leads) * (2 * ph + rgap) + (len(leads) - 1) * bgap + 0.04
    fig = plt.figure(figsize=(W, H))
    vmax = nice_ceil(float(np.percentile(speed[0][:, fluid], 99.5)))
    diff = speed[1:] - speed[:1]
    dmax = nice_ceil(
        float(np.median([np.percentile(np.abs(d[:, fluid]), 99.0) for d in diff]))
    )
    ext = extent(sl)
    y = top

    def axes_at(c: int, yy: float) -> plt.Axes:
        return fig.add_axes(
            [(left + c * (pw + gap)) / W, 1 - (yy + ph) / H, pw / W, ph / H]
        )

    for j, lead in enumerate(leads):
        for c, name in enumerate(names):
            ax = axes_at(c, y)
            im = show(ax, speed[c, j], fluid, style.CMAP_SPEED, 0.0, vmax, extent=ext)
            if j == 0:
                ax.set_title(
                    name.replace(" (zero-shot)", " ZS").replace(" (fine-tuned)", " FT"),
                    pad=2,
                    fontsize=6.5,
                )
            if c == 0:
                inflow_arrow(ax, float(sl.attrs["inflow_angle_deg"]))
                scale_bar(ax, 100.0)
        for c in range(1, ncol):
            imd = show(
                axes_at(c, y + ph + rgap),
                diff[c - 1, j],
                fluid,
                style.CMAP_SIGNED,
                -dmax,
                dmax,
                extent=ext,
            )
        # first slot of the error row: lead and colour bars
        yy = y + ph + rgap
        fig.text(
            (left + 0.02) / W,
            1 - (yy + 0.08) / H,
            f"lead {lead}\n$t = {5 * lead}$ s",
            va="top",
            fontsize=7,
        )
        cb_w = 0.8 * pw
        cax = fig.add_axes(
            [(left + 0.1 * pw) / W, 1 - (yy + 0.55 * ph) / H, cb_w / W, 0.05 / H]
        )
        colorbar(fig, im, cax, SPEED_LABEL, orientation="horizontal")
        cax = fig.add_axes(
            [(left + 0.1 * pw) / W, 1 - (yy + 0.9 * ph) / H, cb_w / W, 0.05 / H]
        )
        colorbar(fig, imd, cax, DIFF_LABEL, orientation="horizontal").set_ticks(
            [-dmax, 0, dmax]
        )
        y += 2 * ph + rgap + bgap
    style.save(fig, path)


def plot_mean_speed(
    cases: Sequence[tuple[str, dict[str, Any], xr.Dataset, Sequence[str]]],
    path: pathlib.Path,
) -> None:
    """Window time mean of |u| at 2 m: uDALES, then each model's signed error,
    one row per (dataset, trajectory); in each error panel the RMSE in % of
    U_in of that trajectory."""
    W = style.TEXT_WIDTH
    ncol = max(len(pick(res, sl, wanted)[0]) for _, res, sl, wanted in cases)
    left, right, gap = 0.22, 0.75, 0.04
    pw = (W - left - right - gap * (ncol - 1)) / ncol
    phs = [pw * sl["fluid"].shape[1] / sl["fluid"].shape[2] for _, _, sl, _ in cases]
    top, rgap = 0.3, 0.34
    H = top + sum(phs) + rgap * (len(cases) - 1) + 0.04
    fig = plt.figure(figsize=(W, H))
    y = top
    for (key, res, sl, wanted), ph in zip(cases, phs):
        idx, names = pick(res, sl, wanted)
        ms = sl["mean_speed_ped"].values[idx]
        fluid = sl["fluid"].values[0].astype(bool)
        vmax = nice_ceil(float(np.percentile(ms[0][fluid], 99.5)))
        dmax = nice_ceil(
            float(
                np.median(
                    [
                        np.percentile(np.abs(ms[k] - ms[0])[fluid], 99)
                        for k in range(1, len(ms))
                    ]
                )
            )
        )
        ext = extent(sl)
        u_in = float(
            res["u_in"][
                list(res["per"]["sample"].values).index(int(sl.attrs["sample"]))
            ]
        )
        for c, name in enumerate(names):
            ax = fig.add_axes(
                [(left + c * (pw + gap)) / W, 1 - (y + ph) / H, pw / W, ph / H]
            )
            if c == 0:
                im = show(ax, ms[0], fluid, style.CMAP_SPEED, 0, vmax, extent=ext)
                inflow_arrow(ax, float(sl.attrs["inflow_angle_deg"]))
                scale_bar(ax, 100.0)
                title = "uDALES"
            else:
                d = ms[c] - ms[0]
                imd = show(ax, d, fluid, style.CMAP_SIGNED, -dmax, dmax, extent=ext)
                err = 100 * float(np.sqrt(np.mean(d[fluid] ** 2))) / u_in
                ax.text(
                    0.03,
                    0.03,
                    rf"$\epsilon_{{\overline{{|u|}}}}$ = {err:.1f}%",
                    transform=ax.transAxes,
                    fontsize=5.5,
                    bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85),
                    zorder=8,
                )
                title = (
                    name.replace(" (zero-shot)", " ZS").replace(" (fine-tuned)", " FT")
                    + "\n$-$ uDALES"
                )
            ax.set_title(title, pad=2, fontsize=6)
        fig.text(
            (left - 0.05) / W,
            1 - (y + ph / 2) / H,
            case_label(key, sl, res),
            rotation=90,
            ha="right",
            va="center",
            fontsize=6.5,
        )
        x0 = left + ncol * (pw + gap) + 0.02
        cax = fig.add_axes([x0 / W, 1 - (y + ph) / H, 0.05 / W, ph / H])
        colorbar(fig, im, cax, r"$\overline{|\mathbf{u}|}$ (m/s)")
        cax = fig.add_axes([(x0 + 0.42) / W, 1 - (y + ph) / H, 0.05 / W, ph / H])
        colorbar(fig, imd, cax, r"error (m/s)").set_ticks([-dmax, 0, dmax])
        y += ph + rgap
    style.save(fig, path)


def plot_main(
    setups: dict[str, dict[str, Any]],
    case: Sequence[Any],
    wanted: Sequence[str],
    lead: int,
    exclude: Sequence[str],
    path: pathlib.Path,
) -> None:
    """Main figure (figure*, 2.3 in): left 2 x 2 |u| at 2 m at `lead` for
    `case` (uDALES and three models); right nRMSE vs lead time on both
    datasets with the references."""
    key, sample = case[0], int(case[1])
    res = setups[key]
    sl = res["slices"][sample]
    idx, names = pick(res, sl, wanted)
    li = list(sl["lead"].values).index(lead)
    speed = sl["speed"].values[idx][:, li, 0]
    fluid = sl["fluid"].values[0].astype(bool)
    ny, nx = fluid.shape
    W, H = style.TEXT_WIDTH, 2.3
    fig = plt.figure(figsize=(W, H))
    pw = 1.15
    ph = pw * ny / nx
    left, top, gap, tgap = 0.02, 0.27, 0.03, 0.13
    vmax = nice_ceil(float(np.percentile(speed[0][fluid], 99.5)))
    ext = extent(sl)
    for k, name in enumerate(names):
        r, c = divmod(k, 2)
        x = left + c * (pw + gap)
        yy = top + r * (ph + tgap)
        ax = fig.add_axes([x / W, 1 - (yy + ph) / H, pw / W, ph / H])
        im = show(ax, speed[k], fluid, style.CMAP_SPEED, 0.0, vmax, extent=ext)
        ax.set_title(name, pad=1.5, fontsize=6.5)
        if k == 0:
            inflow_arrow(ax, float(sl.attrs["inflow_angle_deg"]))
            scale_bar(ax, 100.0)
            ax.text(
                0.03,
                0.04,
                f"$t = {5 * lead}$ s",
                transform=ax.transAxes,
                fontsize=6,
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85),
                zorder=8,
            )
    cx = left + 2 * pw + gap + 0.04
    cax = fig.add_axes(
        [cx / W, 1 - (top + 2 * ph + tgap) / H, 0.05 / W, (2 * ph + tgap) / H]
    )
    colorbar(fig, im, cax, SPEED_LABEL)
    fig.text(0.005, 1 - 0.02 / H, "(a)", fontweight="bold", va="top")
    fig.text(
        (left + pw + gap / 2) / W,
        1 - 0.01 / H,
        f"{case_label(key, sl, res)}, $z$ = 2 m",
        ha="center",
        va="top",
        fontsize=7,
    )
    # right: nRMSE panels
    x0 = cx + 0.78
    pw2 = (W - x0 - 0.05 - 0.12) / 2
    names_all: list[str] = []
    axes = []
    for j, (k, r) in enumerate(setups.items()):
        ax = fig.add_axes(
            [(x0 + j * (pw2 + 0.12)) / W, 0.38 / H, pw2 / W, (H - 0.38 - 0.5) / H]
        )
        names_all += nrmse_panel(ax, r, main_sources(r, exclude))
        ax.set_title(SHORT[k], pad=2, fontsize=7)
        ax.set_xlabel("lead time (s)", labelpad=1)
        ax.tick_params(pad=1.5)
        panel_label(ax, "bc"[j])
        axes.append(ax)
    clip_nrmse(axes, setups, exclude)
    axes[0].set_ylabel(NRMSE_LABEL, labelpad=1)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    order = sorted(dict.fromkeys(names_all), key=legend_order)
    fig.legend(
        handles=legend_handles(order),
        loc="upper center",
        bbox_to_anchor=((x0 + (W - x0 - 0.05) / 2) / W, 1.0),
        ncol=3,
        fontsize=6,
        handlelength=2.2,
        columnspacing=0.8,
        borderaxespad=0.1,
    )
    style.save(fig, path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

STALE = [
    "rollout_snapshots",
    "rollout_finetune",
    "rollout_vertical_realistic",
    "rollout_vertical_barcelona",
    "rollout_slices_realistic_0_ped",
    "rollout_slices_realistic_0_roof",
    "rollout_slices_realistic_3_ped",
    "rollout_slices_realistic_3_roof",
    "rollout_slices_barcelona_0_ped",
    "rollout_slices_barcelona_0_roof",
    *(
        f"rollout_{k}_{s}"
        for k in ("curves", "spectra", "profiles", "mean_speed")
        for s in ("realistic", "barcelona")
    ),
]
STALE_TABLES = ["rollout_size", "rollout_seen_unseen"]


def run(cfg: DictConfig) -> None:
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    style.apply_style()
    pc = cfg.rollout.plot
    results = pathlib.Path(cfg.results_dir) / "rollout"
    figures = pathlib.Path(cfg.figures_dir)
    tables = pathlib.Path(cfg.tables_dir)
    tables.mkdir(parents=True, exist_ok=True)
    setups = {
        k: read_setup(results / k)
        for k in cfg.rollout.setups
        if (results / k / "skill").exists()
    }
    exclude = list(pc.main_exclude)
    lead_main = int(pc.main_lead)
    leads_fig = [int(x) for x in pc.slice_leads]

    if "realistic" in setups and pc.main_case[0] in setups:
        plot_main(
            setups,
            list(pc.main_case),
            list(pc.main_models),
            lead_main,
            exclude,
            figures / "rollout_main.pdf",
        )
    # Appendix figures: the models of the full tables (no SCALES-S on Barcelona).
    excludes = {k: list(pc.full_exclude.get(k, [])) for k in setups}
    shown = {
        k: {
            **r,
            "labels": [
                s for s in r["labels"] if base_name(r["names"][s]) not in excludes[k]
            ],
        }
        for k, r in setups.items()
    }
    plot_curves(shown, int(pc.spectra_lead), figures / "rollout_curves.pdf")
    plot_profiles(shown, figures / "rollout_profiles.pdf")
    plot_wall_height(shown, leads_fig, figures / "rollout_wall_height.pdf")
    for key, res in setups.items():
        (tables / f"rollout_full_{key}.tex").write_text(
            full_table(res, SHORT[key], excludes[key])
        )
    (tables / "rollout_per_trajectory.tex").write_text(
        per_trajectory_table(setups, excludes)
    )
    cases = []
    for key, res in setups.items():
        case = pc.slice_cases[key]
        sl = res["slices"].get(int(case.sample))
        if sl is None:
            continue
        if (
            key == "barcelona"
        ):  # the one instantaneous appendix picture: the last lead only
            plot_slices(
                res,
                key,
                sl,
                list(case.models),
                leads_fig[-1:],
                figures / f"rollout_slices_{key}.pdf",
            )
        cases.append((key, res, sl, list(case.models)))
    if cases:
        plot_mean_speed(cases, figures / "rollout_mean_speed.pdf")
    (tables / "rollout_main.tex").write_text(
        main_table(setups, list(pc.main_table_leads), exclude)
    )
    training = results / "training.json"
    if training.exists():
        facts = json.loads(training.read_text())
        names, params = {}, {}
        for res in setups.values():
            for s in res["labels"]:
                folder = pathlib.Path(res["models"][s]["model_dir"]).name
                regime = res["regimes"].get(s, "")
                names[folder] = base_name(res["names"][s]) + (
                    " FT" if regime == "fine-tuned" else ""
                )
                params[folder] = res["models"][s]["n_parameters"]
        init_names = {str(k): str(v) for k, v in pc.init_names.items()}
        (tables / "rollout_training.tex").write_text(
            training_table(facts, names, params, init_names)
        )
    for stem in STALE:
        for ext in (".pdf", ".png"):
            (figures / f"{stem}{ext}").unlink(missing_ok=True)
    for stem in STALE_TABLES:
        (tables / f"{stem}.tex").unlink(missing_ok=True)
    print(f"Saved rollout figures in {figures} and tables in {tables}")


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
