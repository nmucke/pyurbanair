"""Candidate figures: SCALES from three start states (uDALES, generator, cold).

    OMP_NUM_THREADS=4 pixi run -e dev --as-is python papers/SCALES_experiments/plot_stepper_starts.py
    # only some figures / recompute the plane reductions
    ... plot_stepper_starts.py '+stepper_starts.only=[skill,energy]' +stepper_starts.force=true

SCALES only (zero-shot and fine-tuned on Barcelona; no baselines): the rollout
started from uDALES' spun-up start frame, from a spin-up generator sample and
from uDALES' own cold-start field (rest + +-0.01 m/s perturbations).

Config: configs/scales.yaml (`results_dir`, `split`, `rollout_extra`). Reads:
  {rollout_extra.bulk_dir}/<setup>/<source>/traj_XX.nc
      the full-length rollouts from the three starts (<stepper>,
      generated__<stepper>_draw<d>, cold__<stepper>), through
      plot_stepper_metrics.load_long for `skill` and `energy`: the same
      reductions, definitions, axes and styles as the model comparison, and the
      same switch to the per-lead spectra files (see plot_stepper_metrics.py)
  {results_dir}/rollout_figs/summary/rollout_extra/barcelona/start_states.json,
  start_states_stats.nc
      compute_rollout_extra.py's start-state summary (falls back to
      {results_dir}/rollout_extra/): the sources and the late-window statistics
  the `planes` of those traj_XX.nc, the start states
  <setup>/{generated_init,cold_init}/*.npy and the uDALES state files
      for the cache below (read once)

Cache {results_dir}/rollout_figs/starts_planes_<setup>.nc (delete or `force`):
  spec (source, traj, slead, k)     the spanwise spectrum of u, v, w (summed;
      line mean removed; one-sided, as the metrics appendix) at the canopy-top
      level k_c at SPEC_LEADS (0: the start state), m3/s2 per rad
  sources include uDALES
Paris (paris.py; SCALES zero-shot only, the three cases as trajectories): a row
"Paris (zero-shot)" in skill / energy (load_long of setup PARIS) and a row in
spectra / late_stats from the caches {results_dir}/rollout_figs/paris/
starts_planes.nc and starts_stats.nc (compute_paris; read once from the cases'
traj_00.nc, start states and truth_fields.nc lead 0; reads block_mean / block_cov
of 12 files of 4.5 GB, a few GB of memory):
spectra at paris_spec_leads, late window = the last `late_blocks` blocks (the second half)
Cache {results_dir}/rollout_figs/starts_fields_<setup>_XX.nc (the field maps;
  the example trajectories of plot_stepper_fields.py, AU-Bri-V1 and Barcelona
  1 with SCALES fine-tuned, generator draw 0): see cache_fields

Figures (manuscripts/scales_copy/figures/results/stepper/stepper_starts_*.pdf + .png):
  skill            nRMSE, anomaly correlation, small-eddy energy vs lead (log time)
  energy           kinetic energy, TKE and peak speed over uDALES' vs lead
  spectra          spanwise spectra at the canopy top at six lead times
  late_stats       late-window profiles and spectra of the three starts
Field maps in the style, normalisation (U_in) and colour limits (LIM) of
plot_stepper_fields.py; rows = uDALES and SCALES from the three starts:
  maps_ped, maps_canopy (+ _barcelona)   |u|/U_in and its error at 2 m / the
      canopy top at the start state, 5, 50, 250 s and the end; inset nRMSE
  mean, mean_early   time mean of |u|/U_in at 2 m and its error over the whole
      rollout / the first 5 min, both cases; inset mean-velocity error
  small_scales (+ _barcelona)   w/U_in and omega_z Delta/U_in at the canopy top
      at 5, 50 and 250 s
  tke_ped, tke_canopy   resolved TKE within the first and the last 295 s
      window, both cases; inset TKE error
  maps_ped_paris, maps_canopy_paris   as maps_* for SCALES zero-shot on the
      Paris map case, zoom plot_stepper_fields.ZOOM (insets over the cells
      shown), to the last lead; cache {results_dir}/rollout_figs/paris/starts_fields.nc
      (cache_fields_paris: planes and u_state only)
"""

from __future__ import annotations

import json
import logging
import pathlib
from typing import Any

import hydra
import matplotlib.pyplot as plt
import numpy as np
import paris
import plot_rollout as pr
import plot_stepper_fields as sf
import plot_stepper_metrics as sm
import style
import xarray as xr
from matplotlib.lines import Line2D
from omegaconf import DictConfig
from plot_ae_fields import inflow_arrow

REPO = pathlib.Path(__file__).resolve().parents[2]
FIGURES = REPO / "manuscripts/scales_copy/figures/results/stepper"
PREFIX = "stepper_starts_"
W, DT = style.TEXT_WIDTH, 5.0
TRUTH = "uDALES"
# Start kinds: label and colour (uDALES itself is black); the model regime is
# the line style where both are in one panel (zero-shot dashed).
KINDS = {
    "uDALES init": ("uDALES start", style.MODEL_LINES["SCALES"]["color"]),
    "generated init 0": ("generator start", style.SOURCE_COLORS["generated"]),
    "generated init 1": ("generator start, draw 2", "#E8A66C"),
    "cold init": ("cold start", "#1B2A6B"),
}
STEPPERS = {"SCALES": "zero-shot", "SCALES (fine-tuned)": "fine-tuned"}  # Barcelona
SPEC_LEADS = (0, 1, 10, 60, 240, 718)
# Paris (zero-shot only): paris.start_folders kind -> start label; its spectra
# at the first four lead times of SPEC_LEADS, then 600 s and the end of its
# rollouts (paris_spec_leads).
PARIS_KINDS = {
    "uDALES": "uDALES start",
    "generated": "generator start",
    "cold": "cold start",
}


def paris_spec_leads(cfg: DictConfig) -> tuple[int, ...]:
    return (0, 1, 10, 60, 120, paris.n_leads(cfg))


def lead_label(lead: int) -> str:
    t = lead * DT
    return "start" if lead == 0 else f"{t:.0f} s" if t < 300 else f"{t / 60:.0f} min"


def split(name: str) -> tuple[str, str]:
    """'SCALES (fine-tuned) (cold init)' -> ('SCALES (fine-tuned)', 'cold init')."""
    stepper, kind = name.rsplit(" (", 1)
    return stepper, kind[:-1]


def kind_style(kind: str, regime: str | None = None) -> dict:
    return dict(
        color=KINDS[kind][1],
        lw=1.1,
        ls=pr.ZERO_SHOT_LS if regime == "zero-shot" else "-",
        zorder=4 if kind == "uDALES init" else 3,
    )


def kinds_of(names: list[str], stepper: str) -> list[str]:
    have = {
        split(n)[1]
        for n in names
        if n.endswith("init)") or " init " in n
        if split(n)[0] == stepper
    }
    return [k for k in KINDS if k in have]


# ---------------------------------------------------------------------------
# Plane reductions (cache)
# ---------------------------------------------------------------------------


def start_state(
    bulk: pathlib.Path,
    data_dir: pathlib.Path,
    split_name: str,
    kind: str,
    traj: int,
    start: int,
) -> np.ndarray:
    """(3, z, y, x) start state of a start kind (uDALES: its start frame)."""
    if kind.startswith("generated"):
        return np.load(
            bulk / "generated_init" / f"traj_{traj:02d}_draw_{kind.split()[-1]}.npy"
        )
    if kind == "cold init":
        return np.load(bulk / "cold_init" / f"traj_{traj:02d}.npy")
    with xr.open_dataset(
        data_dir / "state" / split_name / f"sample_{traj:04d}.nc"
    ) as ds:
        return np.stack([ds[v].isel(time=start).values for v in "uvw"])


def compute(
    cfg: DictConfig, setup: str, sources: dict[str, str], trajs: list[int], force: bool
) -> xr.Dataset:
    cache = REPO / cfg.results_dir / "rollout_figs" / f"starts_planes_{setup}.nc"
    if cache.exists() and not force:
        return xr.load_dataset(cache)
    ec = cfg.rollout_extra
    bulk = pathlib.Path(ec.bulk_dir) / setup
    data_dir = REPO / ec.setups[setup].data_dir
    start = int(ec.start)
    names = [TRUTH, *sources]
    out: dict[str, Any] = {}
    rows: dict[tuple[int, int], np.ndarray] = {}
    for ti, traj in enumerate(trajs):
        ref = json.loads((bulk / "truth" / f"reference_{traj:02d}.json").read_text())
        kc, dy = int(ref["k_c"]), float(ref["dy"])
        levels = [int(ec.pedestrian_level), kc]
        for si, name in enumerate(names):
            src = TRUTH if name == TRUTH else sources[name].replace("/", "__")
            kind = "uDALES init" if name == TRUTH else split(name)[1]
            with xr.open_dataset(bulk / src / f"traj_{traj:02d}.nc") as ds:
                planes = ds["planes"].values  # (lead, 3, level, y, x)
            first = start_state(bulk, data_dir, cfg.split, kind, traj, start)[
                :, levels
            ][None]
            planes = np.concatenate(
                [first.astype(np.float32), planes]
            )  # lead0 = 0: the start state
            k, e = sm.line_spectrum(
                planes[[ld for ld in SPEC_LEADS if ld < len(planes)], :, 1].astype(
                    np.float64
                ),
                dy,
            )
            rows[si, ti] = e
            out.setdefault("k", {})[ti] = k
            print(f"[starts] {setup} traj {traj:02d} {name}", flush=True)
            del planes
    nk = max(len(v) for v in out["k"].values())
    spec = np.full((len(names), len(trajs), len(SPEC_LEADS), nk), np.nan)
    kk = np.full((len(trajs), nk), np.nan)
    for (si, ti), e in rows.items():
        spec[si, ti, : e.shape[0], : e.shape[1]] = e
        kk[ti, : len(out["k"][ti])] = out["k"][ti]
    ds = xr.Dataset(
        {
            "spec": (("source", "traj", "slead", "kidx"), spec),
            "k": (("traj", "kidx"), kk),
        },
        coords={"source": names, "traj": trajs, "slead": list(SPEC_LEADS)},
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(cache)
    return ds


def compute_paris(cfg: DictConfig, force: bool) -> tuple[xr.Dataset, xr.Dataset] | None:
    """Paris caches in {results_dir}/rollout_figs/paris/ (cases = trajectories):
    starts_planes.nc, `compute`'s spec at paris_spec_leads (lead 0: the start
    state; uDALES' from paris.truth_fields_file), and starts_stats.nc, the
    late-window statistics of compute_rollout_extra.summarize_sources for the
    sources of start_states_stats.nc: profile_mean_u, profile_tke, profile_uw
    (stat_source, traj, z) from block_mean / block_cov of the late block (the
    last `late_blocks`), spectrum_u (stat_source, traj, kbin) of the late
    window's u at k_c (window_spectrum, binned on KH_EDGES, / U_in^2); floor =
    uDALES' first block. None until every case's truth_fields.nc exists."""
    import compute_rollout_extra as cre

    out_p, out_s = (
        paris.cache_dir(cfg) / "starts_planes.nc",
        paris.cache_dir(cfg) / "starts_stats.nc",
    )
    if out_p.exists() and out_s.exists() and not force:
        return xr.load_dataset(out_p), xr.load_dataset(out_s)
    cases = paris.cases(cfg)
    if not all(paris.truth_fields_file(cfg, c).exists() for c in cases):
        print("Paris start-state caches wait for truth_fields.nc", flush=True)
        return None
    pc = cfg.rollout_extra.paris
    kinds = paris.start_folders(cfg)["SCALES"]
    names = {TRUTH: TRUTH} | {
        f"SCALES ({k})": kinds[f]
        for f, k in (
            ("uDALES", "uDALES init"),
            ("generated", "generated init 0"),
            ("cold", "cold init"),
        )
    }
    nb, nl = int(pc.blocks), int(pc.late_blocks)
    spec_leads = paris_spec_leads(cfg)
    late_b, floor_b = list(range(nb - nl, nb)), list(range(nl))  # cre.late_and_floor
    spec, kk, prof, spu = {}, {}, {}, {}
    for ti, case in enumerate(cases):
        ref, fluid = paris.reference(cfg, case), paris.fluid(cfg, case)
        kc, dy, u = int(ref["k_c"]), float(ref["dy"]), float(ref["U_in"])
        bounds = cre.block_bounds(int(ref["n"]), int(pc.blocks))
        tf = paris.Fields(paris.truth_fields_file(cfg, case))
        truth0 = tf.lead(0, levels=[kc])[:, 0]
        tf.close()
        for name, folder in names.items():
            kind = "uDALES init" if name == TRUTH else split(name)[1]
            if kind.startswith("generated"):
                first = np.load(
                    paris.bulk(cfg, case) / "generated_init" / "traj_00_draw_0.npy",
                    mmap_mode="r",
                )[:, kc]
            elif kind == "cold init":
                first = np.load(
                    paris.bulk(cfg, case) / "cold_init" / "traj_00.npy", mmap_mode="r"
                )[:, kc]
            else:
                first = truth0
            with xr.open_dataset(paris.reductions(cfg, case, folder)) as ds:
                level = list(ds["level"].values).index(kc)
                planes = (
                    ds["planes"]
                    .isel(level=level, lead=[ld - 1 for ld in spec_leads if ld > 0])
                    .values
                )
                planes = np.concatenate([np.asarray(first, np.float32)[None], planes])
                kk[ti], spec[name, ti] = sm.line_spectrum(planes.astype(np.float64), dy)
                windows = [(name, late_b, bounds[late_b[0]][0], bounds[late_b[-1]][1])]
                if name == TRUTH:
                    windows.append(
                        (
                            cre.FLOOR,
                            floor_b,
                            bounds[floor_b[0]][0],
                            bounds[floor_b[-1]][1],
                        )
                    )
                for sname, blocks, lo, hi in windows:
                    mean, cov = cre.combine_blocks(
                        ds["block_mean"].isel(block=blocks).values,
                        ds["block_cov"].isel(block=blocks).values,
                        ds["block_count"].values[blocks],
                    )
                    prof[sname, ti] = cre.profile_set(
                        {"mean": mean, "cov": cov}, fluid, u
                    )
                    del mean, cov
                    pu = (
                        ds["planes"]
                        .isel(level=level, component=0, lead=slice(lo, hi))
                        .values
                    )
                    k, e = cre.window_spectrum(pu, fluid[kc], dy)
                    spu[sname, ti] = cre.sm.bin_spectrum(k, e / u**2, cre.KH_EDGES)
            print(f"[starts] paris {case} {name}", flush=True)
    srcs, nk = list(names), max(len(v) for v in kk.values())
    pspec = np.full((len(srcs), len(cases), len(spec_leads), nk), np.nan)
    pk = np.full((len(cases), nk), np.nan)
    for (name, ti), e in spec.items():
        pspec[srcs.index(name), ti, :, : e.shape[-1]] = e
        pk[ti, : len(kk[ti])] = kk[ti]
    P = xr.Dataset(
        {
            "spec": (("source", "traj", "slead", "kidx"), pspec),
            "k": (("traj", "kidx"), pk),
        },
        coords={
            "source": srcs,
            "traj": list(range(len(cases))),
            "slead": list(spec_leads),
        },
        attrs={"cases": cases},
    )
    stat = [*srcs, cre.FLOOR]
    st = xr.Dataset(
        {
            f"profile_{p}": (
                ("stat_source", "traj", "z"),
                np.stack([[prof[s, t][p] for t in range(len(cases))] for s in stat]),
            )
            for p in ("mean_u", "tke", "uw")
        }
        | {
            "spectrum_u": (
                ("stat_source", "traj", "kbin"),
                np.stack([[spu[s, t] for t in range(len(cases))] for s in stat]),
            )
        },
        coords={
            "stat_source": stat,
            "traj": list(range(len(cases))),
            "z": paris.grid(cfg, cases[0])[0],
            "kappa": ("kbin", np.sqrt(cre.KH_EDGES[1:] * cre.KH_EDGES[:-1])),
        },
        attrs={
            "cases": cases,
            "late_leads": [bounds[late_b[0]][0] + 1, bounds[late_b[-1]][1]],
            "floor_leads": [bounds[floor_b[0]][0] + 1, bounds[floor_b[-1]][1]],
        },
    )
    P.to_netcdf(out_p)
    st.to_netcdf(out_s)
    return P, st


def paris_spectra(
    cfg: DictConfig, force: bool
) -> tuple[xr.Dataset | None, np.ndarray | None]:
    """Paris' start-state spectra (compute_paris) and the U_in of its cases."""
    got = compute_paris(cfg, force)
    if got is None:
        return None, None
    return got[0], np.array([paris.reference(cfg, c)["U_in"] for c in paris.cases(cfg)])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def kind_handles(
    kinds: list[str], regimes: bool = False, refs: tuple = (), truth: bool = False
) -> list[Line2D]:
    hs = (
        [Line2D([], [], color=style.SOURCE_COLORS["real"], lw=1.2, label="uDALES")]
        if truth
        else []
    )
    hs += [
        Line2D([], [], color=KINDS[k][1], lw=1.2, label=f"SCALES, {KINDS[k][0]}")
        for k in kinds
    ]
    if regimes:
        hs += [
            Line2D(
                [], [], color="#777777", lw=1, ls=pr.ZERO_SHOT_LS, label="zero-shot"
            ),
            Line2D([], [], color="#777777", lw=1, label="fine-tuned"),
        ]
    hs += [Line2D([], [], label=r, **pr.line(r)) for r in refs]
    return hs


def legend(fig: plt.Figure, hs: list[Line2D], ncol: int = 8) -> None:
    fig.legend(
        handles=hs,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=ncol,
        handlelength=2.2,
        columnspacing=1.0,
        borderaxespad=0.0,
        fontsize=6.5,
    )


def row_label(ax: plt.Axes, text: str, dx: float = -32) -> None:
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


def save(fig: plt.Figure, name: str) -> None:
    style.save(fig, FIGURES / f"{PREFIX}{name}.pdf")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def start_sources(cfg: DictConfig, setup: str) -> dict[str, list[str]]:
    """'<start>' or '<start> (<regime>)' -> the folders of SCALES' full-length
    rollouts from that start state (the generator start: one per draw).
    Paris: SCALES (zero-shot) from the three starts (paris.start_folders)."""
    if setup == sm.PARIS:
        kinds = paris.start_folders(cfg)["SCALES"]
        return {f"{lab} (zero-shot)": [kinds[k]] for k, lab in PARIS_KINDS.items()}
    have = sm.source_folders(cfg, setup)
    out = {}
    for stepper, regime in (
        STEPPERS if setup == "barcelona" else {"SCALES": ""}
    ).items():
        draws = sorted(p for p in have if p.startswith(f"generated__{stepper}_draw"))
        for kind, folders in (
            ("uDALES start", [stepper]),
            ("generator start", draws),
            ("cold start", [f"cold__{stepper}"]),
        ):
            if folders and all(f in have for f in folders):
                out[f"{kind} ({regime})" if regime else kind] = folders
    return out


def fig_start_long(cfg: DictConfig, kind: str) -> None:
    """B1 `skill` / B2 `energy`: SCALES from the three start states, the twin
    of plot_stepper_metrics.fig_long (the same columns, axes and styles);
    colour = start state, zero-shot dashed."""
    colors = dict(KINDS.values())
    rows = {}
    for setup in sm.ROW_TITLES:
        curves = sm.load_long(
            cfg, setup, start_sources(cfg, setup) | {v: [k] for k, v in sm.REFS.items()}
        )
        series = [
            dict(
                label=n,
                name=pr.base_name(n),
                band=setup == sm.PARIS or not n.endswith("(zero-shot)"),
                line=dict(
                    color=colors[pr.base_name(n)],
                    lw=1.1,
                    ls=pr.ZERO_SHOT_LS if n.endswith("(zero-shot)") else "-",
                    zorder=4 if n.startswith("uDALES") else 3,
                ),
            )
            for n in curves
            if n not in sm.REFS.values()
        ]
        series += [
            dict(label=r, name=r, line=pr.line(r), band=False, only=("nrmse",))
            for r in sm.REFS.values()
        ]
        rows[setup] = (curves, series)
    hs = [
        Line2D([], [], color=c, lw=1.2, label=f"SCALES, {k}")
        for k, c in colors.items()
        if any(k in cs for cs, _ in rows.values())
    ]
    hs += [
        Line2D([], [], color="#777777", lw=1, ls=pr.ZERO_SHOT_LS, label="zero-shot"),
        Line2D([], [], color="#777777", lw=1, label="fine-tuned"),
    ]
    hs += (
        [Line2D([], [], label=r, **pr.line(r)) for r in sm.REFS.values()]
        if kind == "skill"
        else []
    )
    sm.long_figure(
        kind,
        rows,
        sm.LONG_YLIMS | {"small_eddy_db": (-15, 2)},
        hs,
        FIGURES / f"{PREFIX}{kind}.pdf",
    )


def fig_spectra(
    P: xr.Dataset,
    u_in: np.ndarray,
    paris_p: xr.Dataset | None = None,
    paris_u: np.ndarray | None = None,
) -> None:
    """Rows: Barcelona SCALES zero-shot and fine-tuned at SPEC_LEADS and, with
    `paris_p` (compute_paris), Paris SCALES (zero-shot) at its slead (its
    own lead labels), all on Barcelona's wavenumber range."""
    names = [str(s) for s in P.source.values if s != TRUTH]
    k = P["k"].values[0]
    ok = k > 0
    rows = [
        (P, u_in, stepper, f"Barcelona\nSCALES ({regime})", SPEC_LEADS)
        for stepper, regime in STEPPERS.items()
    ]
    if paris_p is not None:
        rows.append(
            (
                paris_p,
                paris_u,
                "SCALES",
                "Paris\nSCALES (zero-shot)",
                [int(v) for v in paris_p["slead"].values],
            )
        )
    fig, axes = plt.subplots(
        len(rows),
        len(SPEC_LEADS),
        figsize=(W, 0.4 + 1.5 * len(rows)),
        sharex=True,
        sharey=True,
    )
    for r, (D, u, stepper, label, leads) in enumerate(rows):
        norm = u[:, None] ** 2
        for j, ld in enumerate(leads):
            ax = axes[r, j]
            kd = D["k"].values
            # uDALES at lead 0 is the true start frame (= the uDALES-start state)
            ax.plot(
                kd[0][kd[0] > 0],
                np.nanmean(D["spec"].sel(source=TRUTH, slead=ld).values / norm, 0)[
                    kd[0] > 0
                ],
                color=style.SOURCE_COLORS["real"],
                lw=1.3,
                zorder=5,
            )
            for kind in kinds_of(names, stepper):
                if ld == 0 and kind == "uDALES init":
                    continue
                e = np.nanmean(
                    D["spec"].sel(source=f"{stepper} ({kind})", slead=ld).values / norm,
                    0,
                )
                ax.plot(kd[0][kd[0] > 0], e[kd[0] > 0], **kind_style(kind))
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(1e-6, 3)
            ax.set_xlim(k[ok][0], k[ok][-1])
            for lam in (32.0, 16.0):
                ax.axvline(
                    2 * np.pi / lam, color="#999999", lw=0.5, ls=(0, (1, 1.5)), zorder=1
                )
            if r == 0 or leads is not SPEC_LEADS:
                ax.set_title(lead_label(ld), fontsize=7.5, pad=3)
            if r == len(rows) - 1:
                ax.set_xlabel(r"$\kappa_y$ (rad/m)")
        axes[r, 0].set_ylabel(r"$E/U_\mathrm{in}^2$ (m/rad)")
        row_label(axes[r, 0], label)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    legend(fig, kind_handles(kinds_of(names, "SCALES"), truth=True))
    save(fig, "spectra")


def paris_floor(st: xr.Dataset) -> str:
    """The legend note on Paris' sampling floor (uDALES' first blocks) where it is not
    the first half hour, as Barcelona's."""
    end = DT * int(st.attrs["floor_leads"][1])
    return "" if round(end / 60) == 30 else f" (Paris: first {end:.0f} s)"


def fig_late_stats(st: xr.Dataset, paris_st: xr.Dataset | None = None) -> None:
    """Rows: Barcelona SCALES zero-shot and fine-tuned and, with `paris_st`
    (compute_paris), Paris SCALES (zero-shot); floor = uDALES' first window
    (Barcelona: the first half hour, Paris: the first block)."""
    names = [str(s) for s in st.stat_source.values]
    cols = (
        ("profile_mean_u", r"$\langle\bar u_x\rangle/U_\mathrm{in}$", 1.0),
        ("profile_tke", r"$10^3\langle k\rangle/U_\mathrm{in}^2$", 1e3),
        ("profile_uw", r"$-10^3\langle u_x'w'\rangle/U_\mathrm{in}^2$", 1e3),
        ("spectrum_u", r"$E_u/E_u^\mathrm{uDALES}$", None),
    )
    rows = [
        (st, stepper, f"Barcelona\nSCALES ({regime})")
        for stepper, regime in STEPPERS.items()
    ]
    if paris_st is not None:
        rows.append((paris_st, "SCALES", "Paris\nSCALES (zero-shot)"))
    fig, axes = plt.subplots(len(rows), 4, figsize=(W, 0.4 + 1.75 * len(rows)))
    for r, (D, stepper, label) in enumerate(rows):
        z, kap = D["z"].values, D["kappa"].values
        have = [str(s) for s in D.stat_source.values]
        for j, (key, lab, scale) in enumerate(cols):
            ax = axes[r, j]
            ref = np.nanmean(D[key].sel(stat_source=TRUTH).values, 0)
            for kind in [k for k in KINDS if f"{stepper} ({k})" in have]:
                v = np.nanmean(D[key].sel(stat_source=f"{stepper} ({kind})").values, 0)
                if scale is None:
                    ax.plot(kap, v / ref, **kind_style(kind))
                else:
                    ax.plot(scale * v, z, **kind_style(kind))
            if scale is None:
                ax.set_xscale("log")
                sm.ratio_axis(ax, 0.2, 2)
                ax.set_xlabel(r"$\kappa_y$ (rad/m)")
                ax.set_ylabel(lab)
            else:
                ax.plot(
                    scale * ref, z, color=style.SOURCE_COLORS["real"], lw=1.3, zorder=2
                )
                ax.plot(
                    scale * np.nanmean(D[key].sel(stat_source="floor").values, 0),
                    z,
                    color="#BBBBBB",
                    lw=1.0,
                    zorder=1,
                )
                ax.set_xlabel(lab)
                ax.set_ylim(0, 128)
                if j == 0:
                    ax.set_ylabel("height (m)")
        row_label(axes[r, 0], label, -34)
    tags(axes)
    fig.tight_layout(h_pad=0.8, w_pad=0.8)
    hs = kind_handles([k for k in KINDS if f"SCALES ({k})" in names], truth=True)
    hs.append(
        Line2D(
            [],
            [],
            color="#BBBBBB",
            lw=1,
            label="uDALES, first half hour"
            + (paris_floor(paris_st) if paris_st is not None else ""),
        )
    )
    legend(fig, hs)
    save(fig, "late_stats")


# ---------------------------------------------------------------------------
# Field maps: rows = uDALES and SCALES from the three starts, in the style,
# normalisation and colour limits of plot_stepper_fields.py
# ---------------------------------------------------------------------------

# Rows: step-analysis folder, start kind (start_state), row label. Barcelona:
# SCALES fine-tuned (the standard columns of the baseline field figures).
FIELD_ROWS = {
    setup: [
        (TRUTH, "uDALES init", "uDALES"),
        (stepper, "uDALES init", "SCALES\n(uDALES\nstart)"),
        (
            f"generated__{stepper}_draw0",
            "generated init 0",
            "SCALES\n(generator\nstart)",
        ),
        (f"cold__{stepper}", "cold init", "SCALES\n(cold\nstart)"),
    ]
    for setup, stepper in (
        ("realistic", "SCALES"),
        ("barcelona", "SCALES (fine-tuned)"),
        ("paris", "SCALES (zero-shot)"),
    )
}
FIELD_BLOCK = {
    "realistic": "UrbanTALES, AU-Bri-V1",
    "barcelona": "Barcelona 1 (fine-tuned)",
}
FIELD_LEADS = {
    "realistic": [0, 1, 10, 50, 118],
    "barcelona": [0, 1, 10, 50, 718],
}  # 0: the start state
PARIS_FIELD_LEADS = [0, 1, 10, 50]  # and the last lead of the Paris rollouts
SMALL_LEADS = [1, 10, 50]
EARLY = 60  # leads: the first 5 min
SPANS = ("full", "early")
WINDOWS = ("all", "first", "last")
MEAN_N = rf"$\overline{{|\mathbf{{u}}|}}/{sf.U_IN}$"


def cache_fields(cfg: DictConfig, setup: str, path: pathlib.Path) -> None:
    """starts_fields_<setup>_XX.nc, per row of FIELD_ROWS: planes (source, lead,
    component, level [2 m, k_c], y, x) at FIELD_LEADS (lead 0: the start state);
    mean_speed (source, span, y, x) and mean_vel (source, span, component, y, x)
    at 2 m over the whole rollout and the first EARLY leads; tke (source,
    window, level, y, x): sf.window_tke over all windows, the first and the
    last window; u_state (lead): the inflow speed of the uDALES state."""
    paths = sf.Paths(cfg)
    traj, start = sf.TRAJ[setup], int(cfg.rollout_extra.start)
    ref = paths.ref(setup, traj)
    geo = sf.geometry(paths, setup, traj)
    levels, leads, win = (
        [int(cfg.rollout_extra.pedestrian_level), int(ref["k_c"])],
        FIELD_LEADS[setup],
        sf.TKE_WINDOW,
    )
    out: dict[str, list[np.ndarray]] = {}
    for src, kind, _ in FIELD_ROWS[setup]:
        print(f"  {setup} {traj} {src}", flush=True)
        with xr.open_dataset(paths.step(setup, src, traj)) as ds:
            n = ds.sizes["lead"]
            assert list(ds["lead"].values) == list(range(1, n + 1))
            planes = ds["planes"].values  # (lead, 3, level, y, x), lead k at k - 1
        first = start_state(
            paths.extra / setup, paths.data[setup], paths.split, kind, traj, start
        )[:, levels]
        nw = n // win
        ped = planes[:, :, 0]
        put = out.setdefault
        put("planes", []).append(
            np.stack([first if ld == 0 else planes[ld - 1] for ld in leads])
        )
        put("mean_speed", []).append(
            np.stack([sf.speed(ped[:m], 1).mean(0) for m in (n, EARLY)])
        )
        put("mean_vel", []).append(
            np.stack([ped[:m].mean(0, dtype=np.float64) for m in (n, EARLY)])
        )
        put("tke", []).append(
            np.stack(
                [
                    sf.window_tke(planes, win),
                    sf.window_tke(planes[:win], win),
                    sf.window_tke(planes[(nw - 1) * win : nw * win], win),
                ]
            )
        )
        del planes, ped
    with xr.open_dataset(
        paths.data[setup] / "param" / paths.split / f"sample_{traj:04d}.nc"
    ) as prm:
        u_state = prm["velocity_magnitude"].values[[start + k for k in leads]]
    ds = xr.Dataset(
        {
            "planes": (
                ("source", "lead", "component", "level", "y", "x"),
                np.stack(out["planes"]),
            ),
            "mean_speed": (("source", "span", "y", "x"), np.stack(out["mean_speed"])),
            "mean_vel": (
                ("source", "span", "component", "y", "x"),
                np.stack(out["mean_vel"]),
            ),
            "tke": (("source", "window", "level", "y", "x"), np.stack(out["tke"])),
            "u_state": (("lead",), u_state),
            "fluid": (("z", "y", "x"), geo["fluid"]),
        },
        coords=dict(
            source=[r[0] for r in FIELD_ROWS[setup]],
            lead=leads,
            component=["u", "v", "w"],
            level=levels,
            span=list(SPANS),
            window=list(WINDOWS),
            x=geo["x"],
            y=geo["y"],
            z=geo["z"],
        ),
        attrs=dict(
            ref, traj=traj, n_leads=n, tke_window=win, tke_windows=nw, early=EARLY
        ),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    enc: dict[str, dict] = {
        k: dict(zlib=True, complevel=4, dtype="float32") for k in ds.data_vars
    }
    enc["fluid"] = dict(dtype="int8", zlib=True)
    ds.to_netcdf(path, encoding=enc)


def cache_fields_paris(cfg: DictConfig, path: pathlib.Path) -> None:
    """{results_dir}/rollout_figs/paris/starts_fields.nc: the planes and u_state
    of cache_fields (FIELD_ROWS["paris"], the map case) for the start maps;
    lead 0: the start states (uDALES': paris.truth_fields_file lead 0)."""
    import netCDF4

    case = str(cfg.rollout_extra.paris.map_case)
    ref, bulk = paris.reference(cfg, case), paris.bulk(cfg, case)
    levels, leads = [
        int(cfg.rollout_extra.pedestrian_level),
        int(ref["k_c"]),
    ], [*PARIS_FIELD_LEADS, paris.n_leads(cfg, case)]
    tf = paris.Fields(paris.truth_fields_file(cfg, case))
    first = {"uDALES init": tf.lead(0, levels=levels)}
    tf.close()
    planes = []
    for src, kind, _ in FIELD_ROWS["paris"]:
        print(f"  paris {src}", flush=True)
        if kind not in first:
            first[kind] = np.asarray(
                start_state(bulk, pathlib.Path(), "", kind, 0, 0)[:, levels],
                dtype=np.float32,
            )
        with netCDF4.Dataset(paris.reductions(cfg, case, src)) as ds:
            ds.set_auto_mask(False)
            n = ds.dimensions["lead"].size
            assert list(ds["lead"][:]) == list(range(1, n + 1))
            planes.append(
                np.stack(
                    [
                        (
                            first[kind]
                            if ld == 0
                            else np.asarray(ds["planes"][ld - 1], dtype=np.float32)
                        )
                        for ld in leads
                    ]
                )
            )
    z, y, x = paris.grid(cfg, case)
    ds = xr.Dataset(
        {
            "planes": (
                ("source", "lead", "component", "level", "y", "x"),
                np.stack(planes),
            ),
            "u_state": (
                ("lead",),
                paris.inflow(cfg, case)[[paris.START + k for k in leads]],
            ),
            "fluid": (("z", "y", "x"), paris.fluid(cfg, case)),
        },
        coords=dict(
            source=[r[0] for r in FIELD_ROWS["paris"]],
            lead=leads,
            component=["u", "v", "w"],
            level=levels,
            x=x,
            y=y,
            z=z,
        ),
        attrs=dict(
            ref,
            traj=0,
            case=case,
            n_leads=n,
            inflow_angle_mean=float(np.mean(paris.inflow_angle(cfg, case))),
        ),
    )
    enc: dict[str, dict] = {
        k: dict(zlib=True, complevel=4, dtype="float32") for k in ds.data_vars
    }
    enc["fluid"] = dict(dtype="int8", zlib=True)
    ds.to_netcdf(path, encoding=enc)


def field_sheet(
    aspect: float,
    blocks: list[tuple[str, int, float]],
    ncols: int,
    height: float,
    **kw: Any,
) -> sf.Sheet:
    """An sf.Sheet of `blocks` (key, rows, head) whose panel size is set by the
    whole figure `height` (inches)."""
    hgap, bgap = kw.pop("hgap", 0.04), kw.pop("bgap", 0.14)
    n = sum(r for _, r, _ in blocks)
    fixed = (
        sum(h for _, _, h in blocks)
        + kw.get("bottom", 0.03)
        + (n - len(blocks)) * hgap
        + (len(blocks) - 1) * bgap
    )
    return sf.Sheet(
        [(k, r, aspect, h) for k, r, h in blocks],
        ncols,
        hgap=hgap,
        bgap=bgap,
        pw=(height - fixed) / n / aspect,
        **kw,
    )


def label_rows(s: sf.Sheet, key: str, labels: list[str]) -> None:
    for r, lab in enumerate(labels):
        s.row_label(key, r, lab, rotation=0, fontsize=6.5)


def tlabel0(lead: int) -> str:
    return sf.tlabel(lead) + (" (start)" if lead == 0 else "")


def fig_start_maps(k: sf.Case, level: int, path: pathlib.Path) -> None:
    """|u| / U_in on plane `level` (0: 2 m, 1: k_c): rows = uDALES and the
    three starts, then their errors; columns = FIELD_LEADS; inset: nRMSE of
    the plane in % of that state's inflow speed."""
    rows = FIELD_ROWS[k.setup]
    leads = FIELD_LEADS.get(k.setup) or [int(v) for v in k.c["lead"].values]
    s = field_sheet(
        k.c.sizes["y"] / k.c.sizes["x"],
        [("u", 4, 0.17), ("e", 3, 0.0)],
        len(leads),
        7.6,
        left=0.72,
        right=0.72,
        bottom=0.22,
    )
    (lo, hi), e = sf.LIM["speed"][level], sf.LIM["err"]
    fluid = k.fluid(level)
    im = imd = None
    for j, lead in enumerate(leads):
        s.head("u", j, tlabel0(lead))
        truth = k.plane(TRUTH, lead, level)
        u_n = float(k.c["u_state"].sel(lead=lead))
        for r, (src, _, _) in enumerate(rows):
            p = k.plane(src, lead, level)
            ax = s.ax("u", r, j)
            im = (
                sf.panel(
                    ax,
                    sf.speed(p, 0) / k.u_in,
                    fluid,
                    style.CMAP_SPEED,
                    lo,
                    hi,
                    k.extent,
                )
                or im
            )
            if r == 0:
                if j == 0:
                    inflow_arrow(ax, k.angle)
                continue
            ax = s.ax("e", r - 1, j)
            imd = (
                sf.panel(
                    ax,
                    (sf.speed(p, 0) - sf.speed(truth, 0)) / k.u_in,
                    fluid,
                    style.CMAP_SIGNED,
                    -e,
                    e,
                    k.extent,
                )
                or imd
            )
            sf.inset(ax, f"nRMSE {sf.plane_nrmse(p, truth, fluid, u_n):.1f}%")
    label_rows(s, "u", [lab for _, _, lab in rows])
    label_rows(
        s,
        "e",
        [
            "error,\n" + lab.split("\n", 1)[1].strip("()").replace("(", "")
            for _, _, lab in rows[1:]
        ],
    )
    s.cbar(im, "u", 0, 3, sf.SPEED_N, extend="both" if lo > 0 else "max")
    s.cbar(imd, "e", 0, 2, sf.ERR_N, extend="both")
    s.scale_bar(s.x[0], s.H - 0.05)
    style.save(s.fig, path)


def two_case_sheet(
    cases: list[sf.Case], heads: tuple[str, str], height: float, **kw: Any
) -> sf.Sheet:
    """Rows = FIELD_ROWS, columns = two per case (cases side by side, set
    apart), with the case names above their column pairs."""
    r = cases[0]
    s = field_sheet(
        r.c.sizes["y"] / r.c.sizes["x"],
        [("m", 4, 0.36)],
        2 * len(cases),
        height,
        split=2,
        left=0.72,
        xgap=0.16,
        bottom=0.5,
        **kw,
    )
    for g, k in enumerate(cases):
        s.fig.text(
            (s.x[2 * g] + s.pw + 0.02) / s.W,
            1 - (s.y["m"][0] - 0.2) / s.H,
            FIELD_BLOCK[k.setup],
            ha="center",
            va="bottom",
            fontsize=7,
        )
        s.head("m", 2 * g, heads[0])
        s.head("m", 2 * g + 1, heads[1])
    label_rows(s, "m", [lab for _, _, lab in FIELD_ROWS["realistic"]])
    return s


def fig_start_mean(cases: list[sf.Case], span: str, path: pathlib.Path) -> None:
    """Time mean of |u| / U_in at 2 m (span: the whole rollout or the first
    EARLY leads) and its error, both cases; inset: mean-velocity error."""
    s = two_case_sheet(cases, (MEAN_N, "error"), 7.0)
    hi, e = sf.LIM["mean"], sf.LIM["mean_err"]
    im = imd = None
    for g, k in enumerate(cases):
        fluid, aspect = k.fluid(0), k.c.sizes["y"] / k.c.sizes["x"]
        sp = list(SPANS).index(span)
        truth = k.src("mean_speed", TRUTH)[sp]
        for r, (src, _, _) in enumerate(FIELD_ROWS[k.setup]):
            m = k.src("mean_speed", src)[sp]
            ax = s.ax("m", r, 2 * g, aspect)
            im = (
                sf.panel(ax, m / k.u_in, fluid, style.CMAP_SPEED, 0, hi, k.extent) or im
            )
            if r == 0:
                inflow_arrow(ax, k.angle)
                continue
            ax = s.ax("m", r, 2 * g + 1, aspect)
            imd = (
                sf.panel(
                    ax, (m - truth) / k.u_in, fluid, style.CMAP_SIGNED, -e, e, k.extent
                )
                or imd
            )
            sf.inset(
                ax,
                f"mean-vel. err. {sf.rel_l2(k.src('mean_vel', src)[sp], k.src('mean_vel', TRUTH)[sp], fluid):.1f}%",
            )
        s.scale_bar(s.x[2 * g + 1] + 0.35 * s.pw, s.y["m"][0] + 0.5 * s.ph["m"])
    yb = s.H - 0.32
    for g in range(len(cases)):
        sf.hbar(s, im, s.x[2 * g] + 0.08 * s.pw, yb, 0.84 * s.pw, MEAN_N, extend="max")
        sf.hbar(
            s,
            imd,
            s.x[2 * g + 1] + 0.08 * s.pw,
            yb,
            0.84 * s.pw,
            rf"error$/{sf.U_IN}$",
            extend="both",
        )
    style.save(s.fig, path)


def fig_start_small(k: sf.Case, path: pathlib.Path) -> None:
    """Canopy top: w / U_in and omega_z DX / U_in (sf.vorticity) at
    SMALL_LEADS; rows = FIELD_ROWS, columns = (w, omega_z) x leads."""
    nl = len(SMALL_LEADS)
    s = field_sheet(
        k.c.sizes["y"] / k.c.sizes["x"],
        [("m", 4, 0.36)],
        2 * nl,
        5.6,
        split=nl,
        left=0.72,
        xgap=0.16,
        bottom=0.5,
    )
    fluid = k.fluid(1)
    for g, lab in enumerate((f"$w/{sf.U_IN}$", sf.VORT)):
        s.fig.text(
            (s.x[g * nl] + s.x[g * nl + nl - 1] + s.pw) / 2 / s.W,
            1 - (s.y["m"][0] - 0.2) / s.H,
            lab,
            ha="center",
            va="bottom",
            fontsize=7,
        )
    imw = imo = None
    for j, lead in enumerate(SMALL_LEADS):
        s.head("m", j, sf.tlabel(lead))
        s.head("m", nl + j, sf.tlabel(lead))
        for r, (src, _, _) in enumerate(FIELD_ROWS[k.setup]):
            p = k.plane(src, lead, 1)
            ax = s.ax("m", r, j)
            imw = (
                sf.panel(
                    ax,
                    p[2] / k.u_in,
                    fluid,
                    style.CMAP_SIGNED,
                    -sf.LIM["w"],
                    sf.LIM["w"],
                    k.extent,
                )
                or imw
            )
            if r == 0 and j == 0:
                inflow_arrow(ax, k.angle)
            om = sf.vorticity(p[0], p[1], fluid, sf.DX) * sf.DX / k.u_in
            imo = (
                sf.panel(
                    s.ax("m", r, nl + j),
                    np.nan_to_num(om),
                    fluid,
                    style.CMAP_SIGNED,
                    -sf.LIM["vort"],
                    sf.LIM["vort"],
                    k.extent,
                )
                or imo
            )
    label_rows(s, "m", [lab for _, _, lab in FIELD_ROWS[k.setup]])
    yb = s.H - 0.32
    sf.hbar(s, imw, s.x[0] + 0.5 * s.pw, yb, 2 * s.pw, f"$w/{sf.U_IN}$", extend="both")
    sf.hbar(s, imo, s.x[nl] + 0.5 * s.pw, yb, 2 * s.pw, sf.VORT, extend="both")
    s.scale_bar(s.x[0], yb + 0.05)
    style.save(s.fig, path)


def window_label(k: sf.Case, window: str) -> str:
    w, nw = sf.TKE_WINDOW, int(k.c.attrs["tke_windows"])
    i = 0 if window == "first" else nw - 1
    return (
        f"{sf.DT * (i * w + 1):.0f}–{sf.DT * (i + 1) * w:.0f} s"  # lead k at t = 5k s
    )


def fig_start_tke(cases: list[sf.Case], level: int, path: pathlib.Path) -> None:
    """Resolved TKE k / U_in^2 (sf.window_tke) on plane `level` within the
    first and the last 295 s window, both cases; inset: TKE error."""
    s = two_case_sheet(cases, ("", ""), 7.0)
    hi = sf.LIM["tke"][level]
    im = None
    for g, k in enumerate(cases):
        fluid, aspect = k.fluid(level), k.c.sizes["y"] / k.c.sizes["x"]
        for b, window in enumerate(("first", "last")):
            wi = list(WINDOWS).index(window)
            s.head("m", 2 * g + b, f"$k/{sf.U_IN}^2$, {window_label(k, window)}")
            truth = k.src("tke", TRUTH)[wi, level] / k.u_in**2
            for r, (src, _, _) in enumerate(FIELD_ROWS[k.setup]):
                t = k.src("tke", src)[wi, level] / k.u_in**2
                ax = s.ax("m", r, 2 * g + b, aspect)
                im = sf.panel(ax, t, fluid, "viridis", 0, hi, k.extent) or im
                if r == 0:
                    if b == 0:
                        inflow_arrow(ax, k.angle)
                    continue
                sf.inset(ax, f"TKE err. {sf.rel_l2(t, truth, fluid):.0f}%")
    yb = s.H - 0.32
    for g in range(len(cases)):
        sf.hbar(
            s,
            im,
            s.x[2 * g] + 0.5 * s.pw,
            yb,
            s.pw + s.x[1] - s.x[0],
            f"$k/{sf.U_IN}^2$",
            extend="max",
        )
    s.scale_bar(s.x[0], yb + 0.05)
    style.save(s.fig, path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(cfg: DictConfig) -> None:
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    style.apply_style()
    opts = cfg.get("stepper_starts", {}) or {}
    only, force = set(opts.get("only", []) or []), bool(opts.get("force", False))
    results = REPO / cfg.results_dir
    extra = results / "rollout_figs" / "summary" / "rollout_extra"
    if not (extra / "barcelona" / "start_states.json").exists():
        extra = results / "rollout_extra"
    FIGURES.mkdir(parents=True, exist_ok=True)
    sm.read_inflow(cfg)
    js = json.loads((extra / "barcelona" / "start_states.json").read_text())
    b = dict(
        st=xr.load_dataset(extra / "barcelona" / "start_states_stats.nc"),
        P=compute(
            cfg,
            "barcelona",
            js["sources"],
            [int(t) for t in js["meta"]["trajectories"]],
            force,
        ),
    )
    bulk = pathlib.Path(cfg.rollout_extra.bulk_dir) / "barcelona"
    u_in = np.array(
        [
            (
                json.loads(
                    (bulk / "truth" / f"reference_{int(t):02d}.json").read_text()
                )["U_in"]
                if bulk.is_dir()
                else xr.open_dataset(  # raw rollouts moved away: U_in of the rollout scores (the same mean)
                    results
                    / "rollout"
                    / "barcelona"
                    / "skill"
                    / f"sample_{int(t):04d}.nc"
                ).attrs[
                    "u_in"
                ]
            )
            for t in b["P"].traj.values
        ]
    )
    cache = results / "rollout_figs"
    cases = [
        sf.Case(
            setup,
            sf.cached(
                cache / f"starts_fields_{setup}_{sf.TRAJ[setup]:02d}.nc",
                force,
                lambda p, setup=setup: cache_fields(cfg, setup, p),
            ),
            sf.angle_of(results, setup, sf.TRAJ[setup]),
        )
        for setup in ("realistic", "barcelona")
    ]
    r, bc = cases

    def paris_maps(level: int, name: str) -> None:  # zoom sf.ZOOM of the Paris map case
        c = sf.cached(
            paris.cache_dir(cfg) / "starts_fields.nc",
            force,
            lambda p: cache_fields_paris(cfg, p),
        )
        zooms = {
            str(z): tuple(float(v) for v in box)
            for z, box in cfg.rollout_extra.paris.zooms.items()
        }
        fig_start_maps(
            sf.Case("paris", c, float(c.attrs["inflow_angle_mean"]), zooms).view(),
            level,
            FIGURES / f"{PREFIX}{name}.pdf",
        )

    figs = {
        "skill": lambda: fig_start_long(cfg, "skill"),
        "energy": lambda: fig_start_long(cfg, "energy"),
        "spectra": lambda: fig_spectra(b["P"], u_in, *paris_spectra(cfg, force)),
        "late_stats": lambda: fig_late_stats(
            b["st"], (compute_paris(cfg, force) or (None, None))[1]
        ),
        "maps_ped": lambda: fig_start_maps(r, 0, FIGURES / f"{PREFIX}maps_ped.pdf"),
        "maps_ped_barcelona": lambda: fig_start_maps(
            bc, 0, FIGURES / f"{PREFIX}maps_ped_barcelona.pdf"
        ),
        "maps_canopy": lambda: fig_start_maps(
            r, 1, FIGURES / f"{PREFIX}maps_canopy.pdf"
        ),
        "maps_canopy_barcelona": lambda: fig_start_maps(
            bc, 1, FIGURES / f"{PREFIX}maps_canopy_barcelona.pdf"
        ),
        "maps_ped_paris": lambda: paris_maps(0, "maps_ped_paris"),
        "maps_canopy_paris": lambda: paris_maps(1, "maps_canopy_paris"),
        "mean": lambda: fig_start_mean(cases, "full", FIGURES / f"{PREFIX}mean.pdf"),
        "mean_early": lambda: fig_start_mean(
            cases, "early", FIGURES / f"{PREFIX}mean_early.pdf"
        ),
        "small_scales": lambda: fig_start_small(
            r, FIGURES / f"{PREFIX}small_scales.pdf"
        ),
        "small_scales_barcelona": lambda: fig_start_small(
            bc, FIGURES / f"{PREFIX}small_scales_barcelona.pdf"
        ),
        "tke_ped": lambda: fig_start_tke(cases, 0, FIGURES / f"{PREFIX}tke_ped.pdf"),
        "tke_canopy": lambda: fig_start_tke(
            cases, 1, FIGURES / f"{PREFIX}tke_canopy.pdf"
        ),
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
