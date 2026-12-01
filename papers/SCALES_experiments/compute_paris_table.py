"""Paris rows of the rollout tables (make_rollout_tables_scales_copy.py), with the definitions of the
UrbanTALES / Barcelona rows (manuscripts/scales_copy/appendices/metrics.tex).

    bash .temp/paris_figs/heavy.sh pixi run -e dev --as-is python papers/SCALES_experiments/compute_paris_table.py
    # smoke test: the first 3 leads, written to {temp_dir}/<case>/ instead of the cache
    ... compute_paris_table.py +leads=3 +temp_dir=.temp/paris_figs/tab/smoke '+cases=[paris]'

Per case of `rollout_extra.paris` (paris.py; one trajectory each, every model zero-shot), two
stages, each cached and skipped when its file exists (resumable per case):

fields   one pass over leads 1..50 (paris.FIRST, the window of Table 4) that reads every lead of
         the traj_00_fields.nc of the four models from uDALES' start frame once and of the uDALES
         truth (paris.truth_fields_file, else paris.Truth), with the functions of the other setups'
         pipelines applied lead by lead (THREADS sources at a time):
           nrmse, nrmse_ped  (source, lead) RMSE over u, v, w on the fluid cells (all / the 2 m
                             level) in % of that state's inflow speed U_n (compute_rollout.anomaly_sums)
           acc               (source, lead) anomaly correlation about uDALES' full-trajectory mean
                             (truth/mean_00.npy, all stored frames; compute_rollout.acc_from_sums)
           mean_rel_l2, tke_rel_l2   compute_rollout_aligned.temporal over the 50 leads, streamed
                             (Moments; models and Persistence)
           small_eddy_db     compute_rollout_aligned: compute_ae.line_spectra of u, v, w along y on
                             the levels above the buildings (compute_ae_ablation.above_canopy_levels),
                             summed over components, lines and leads; band_db against uDALES
           integral_length   (source, lead) surrogate_metrics.integral_length of u at k_c about
                             uDALES' window mean (compute_metrics._physics; uDALES too)
           divergence_rms    (source, lead) surrogate_metrics.divergence_rms on the interior cells
                             (uDALES too)
         Sources: the models (display names of `paris.models`), Persistence (uDALES' start frame at
         every lead) and Time mean (mean_00 at every lead: nrmse, nrmse_ped); "<stepper>, generator
         start" and "<stepper>, cold start" (nrmse, nrmse_ped, acc only) from their traj_00.nc
         curves, the same quantities computed from the same fields during the rollout (as the
         start-state summaries of the other setups; `check` below compares them for the others).
starts   from the per-rollout reductions traj_00.nc (all 178 leads) and the start states: the
         curves nrmse, nrmse_ped (in % of U_n), acc, fe_ratio (fe over uDALES' fe) of every
         rollout and of Persistence / Climatology; the late-window (the last `late_blocks` of
         `blocks` lead blocks: leads 90..178) mean_rel_l2 / tke_rel_l2 from block_mean /
         block_cov (compute_rollout_extra.statistic_errors, as its start-state summary); the
         spin-up time of the fluctuation-energy ratio against the same stepper from uDALES' start
         (compute_rollout_extra.spinup_time); the start-state nRMSE of generated_init/
         traj_00_draw_0.npy and cold_init/traj_00.npy against uDALES' start frame, in % of its
         inflow speed; and `check`: the largest difference over leads 1..50 between these curves
         and the fields-based ones.

Writes {results_dir}/rollout_figs/paris/<case>/table_fields.json and table_starts.json.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import hydra
import numpy as np
import xarray as xr
from omegaconf import DictConfig

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts" / "utils"))

import paris  # noqa: E402
import surrogate_metrics as sm  # noqa: E402
from compute_ae import line_spectra  # noqa: E402
from compute_ae_ablation import above_canopy_levels  # noqa: E402
from compute_rollout import acc_from_sums, anomaly_sums  # noqa: E402
from compute_rollout_aligned import BAND_M, band_db  # noqa: E402
from compute_rollout_extra import (  # noqa: E402
    block_bounds,
    combine_blocks,
    spinup_time,
    statistic_errors,
)

THREADS = (
    4  # sources processed at once per lead (OMP_NUM_THREADS <= 4 on the shared machine)
)

SUFFIX = {"uDALES": "", "generated": ", generator start", "cold": ", cold start"}
PERSISTENCE, TIMEMEAN, TRUTH = "Persistence", "Time mean", "uDALES"
INIT = {
    "generated": "generated_init/traj_00_draw_0.npy",
    "cold": "cold_init/traj_00.npy",
}


class Moments:
    """compute_rollout_aligned.temporal streamed: per-cell time mean (3, cells) and resolved TKE
    (cells,) of (3, cells) frames added one at a time (float64 sums)."""

    def __init__(self) -> None:
        self.n, self.s1, self.s2 = 0, 0.0, 0.0

    def add(self, values: np.ndarray) -> None:
        v = values.astype(np.float64)
        self.s1 = self.s1 + v
        self.s2 = self.s2 + (v**2).sum(axis=0)
        self.n += 1

    def result(self) -> tuple[np.ndarray, np.ndarray]:
        mean = self.s1 / self.n
        return mean, 0.5 * (self.s2 / self.n - (mean**2).sum(axis=0))


def anomaly_sums_values(p: np.ndarray, t: np.ndarray, m: np.ndarray) -> np.ndarray:
    """compute_rollout.anomaly_sums of one lead on (3, cells) float64 values already taken on the
    fluid cells (dot products: the masked float64 copies made per call there take ~15 s here).
    """
    pa, ta, d = (p - m).ravel(), (t - m).ravel(), (p - t).ravel()
    return np.array([d @ d, pa @ ta, pa @ pa, ta @ ta])


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    """||a - b|| / ||b|| (compute_rollout_aligned.sample_values)."""
    return float(np.sqrt(((a - b) ** 2).sum() / (b**2).sum()))


def start_sources(cfg: DictConfig) -> dict[str, str]:
    """Display name -> folder of the rollouts from other start states."""
    return {
        f"{m}{SUFFIX[k]}": f
        for m, kinds in paris.start_folders(cfg).items()
        for k, f in kinds.items()
        if k != "uDALES"
    }


def truth_reader(cfg: DictConfig, case: str):
    path = paris.truth_fields_file(cfg, case)
    return paris.Fields(path) if path.exists() else paris.Truth(cfg, case)


def fields_stage(cfg: DictConfig, case: str, leads: int, out: pathlib.Path) -> None:
    fluid = paris.fluid(cfg, case)
    z, y, x = paris.grid(cfg, case)
    spacing = tuple(float(np.diff(c).mean()) for c in (z, y, x))
    assert all(
        np.allclose(np.diff(c), d) for c, d in zip((z, y, x), spacing)
    ), "non-uniform grid"
    dy, ped = spacing[1], int(cfg.rollout_extra.pedestrian_level)
    k_c, levels, interior = (
        sm.canopy_level(fluid),
        above_canopy_levels(fluid),
        sm.interior_cells(fluid),
    )
    cells = np.flatnonzero(fluid)
    u_n = paris.inflow(cfg, case)[paris.START + 1 : paris.START + 1 + leads]
    mean = np.load(paris.bulk(cfg, case) / "truth" / "mean_00.npy")
    models = paris.folders(cfg)
    readers = {
        n: paris.Fields(paris.fields_file(cfg, case, f)) for n, f in models.items()
    }
    truth = truth_reader(cfg, case)
    x0 = truth.lead(0).copy()
    take = lambda a: np.take(a.reshape(3, -1), cells, axis=1).astype(
        np.float64
    )  # (3, fluid cells)
    mv, x0v = take(mean), take(x0)
    names = [*readers, PERSISTENCE, TIMEMEAN]
    sums = {n: np.full((leads, 4), np.nan) for n in names}
    sums_ped = {n: np.full((leads, 4), np.nan) for n in names}
    full = [*models, TRUTH]  # sources with every statistic
    moments = {n: Moments() for n in full}
    spectra: dict[str, float | np.ndarray] = dict.fromkeys(full, 0.0)
    planes = {n: np.zeros((leads, *fluid.shape[1:]), np.float32) for n in full}
    div = {n: np.zeros(leads) for n in full}
    kk = line_spectra(mean, fluid, levels, "y", dy)[0]
    lv = slice(ped, ped + 1)

    def lead_values(
        k: int, name: str, pred: np.ndarray, tr: np.ndarray, tv: np.ndarray
    ) -> None:
        """Every statistic of one source at lead k (one thread per source; numpy releases the GIL)."""
        pv = {PERSISTENCE: x0v, TIMEMEAN: mv, TRUTH: tv}.get(name)
        pv = take(pred) if pv is None else pv
        if name != TRUTH:
            sums[name][k - 1] = anomaly_sums_values(pv, tv, mv)
            sums_ped[name][k - 1] = anomaly_sums(
                pred[None, :, lv], tr[None, :, lv], mean[:, lv], fluid[lv]
            )[0]
        if name in full:
            moments[name].add(pv)
            spectra[name] = spectra[name] + line_spectra(pred, fluid, levels, "y", dy)[
                1
            ].sum(axis=0)
            planes[name][k - 1] = pred[0, k_c]
            div[name][k - 1] = sm.divergence_rms(pred[None], interior, spacing)[0]

    t0 = time.time()
    with ThreadPoolExecutor(THREADS) as pool:
        for k in range(1, leads + 1):
            tr = truth.lead(k)
            frames = {TRUTH: tr, PERSISTENCE: x0, TIMEMEAN: mean} | {
                n: r.lead(k) for n, r in readers.items()
            }
            tv = take(tr)
            list(pool.map(lambda item: lead_values(k, *item, tr, tv), frames.items()))
            print(
                f"[fields] {case} lead {k}/{leads} ({time.time() - t0:.0f} s)",
                flush=True,
            )
    for r in readers.values():
        r.close()
    truth.close()
    # Integral length about uDALES' window mean at k_c (compute_metrics._physics).
    ubar = planes[TRUTH].mean(axis=0, dtype=np.float64).astype(np.float32)
    lam = {
        n: sm.integral_length(sm.spanwise_lines(planes[n] - ubar, fluid[k_c]), dy)
        for n in full
    }
    mean_t, tke_t = moments[TRUTH].result()
    res: dict = {}
    for name in names:
        res[name] = {
            "nrmse": (
                100 * np.sqrt(sums[name][:, 0] / (3 * fluid.sum())) / u_n
            ).tolist(),
            "nrmse_ped": (
                100 * np.sqrt(sums_ped[name][:, 0] / (3 * fluid[ped].sum())) / u_n
            ).tolist(),
            "acc": acc_from_sums(sums[name]).tolist(),
        }
        if name in models:
            mean_p, tke_p = moments[name].result()
            res[name] |= {
                "mean_rel_l2": rel_l2(mean_p, mean_t),
                "tke_rel_l2": rel_l2(tke_p, tke_t),
                "small_eddy_db": band_db(kk, spectra[name], spectra[TRUTH]),
            }
    for name, folder in start_sources(
        cfg
    ).items():  # the rollout's own reduction curves (traj_00.nc)
        with xr.open_dataset(paris.reductions(cfg, case, folder)) as ds:
            res[name] = {
                "nrmse": (100 * ds.rmse.values[:leads] / u_n).tolist(),
                "nrmse_ped": (100 * ds.rmse_ped.values[:leads] / u_n).tolist(),
                "acc": ds.acc.values[:leads].tolist(),
            }
    res[PERSISTENCE] |= {
        "mean_rel_l2": rel_l2(x0v, mean_t),
        "tke_rel_l2": rel_l2(np.zeros_like(tke_t), tke_t),
    }
    for name in full:
        res.setdefault(name, {})
        res[name] |= {
            "integral_length": lam[name].tolist(),
            "divergence_rms": div[name].tolist(),
        }
    meta = {
        "case": case,
        "leads": leads,
        "inflow_speed": u_n.tolist(),
        "k_c": k_c,
        "levels_above": [int(levels[0]), int(levels[-1])],
        "band_m": list(BAND_M),
        "pedestrian_level": ped,
        "truth": str(
            paris.truth_fields_file(cfg, case).name
            if paris.truth_fields_file(cfg, case).exists()
            else "state file"
        ),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "sources": res}, indent=1))
    print(f"[fields] wrote {out}", flush=True)


def starts_stage(
    cfg: DictConfig, case: str, fields_json: pathlib.Path, out: pathlib.Path
) -> None:
    pc = cfg.rollout_extra.paris
    fluid = paris.fluid(cfg, case)
    inflow = paris.inflow(cfg, case)
    bulk = paris.bulk(cfg, case)
    truth = xr.open_dataset(paris.reductions(cfg, case, "uDALES"))
    n = truth.sizes["lead"]
    u_n = inflow[paris.START + 1 : paris.START + 1 + n]
    bounds = block_bounds(n, int(pc.blocks))
    late_blocks = list(range(int(pc.blocks) - int(pc.late_blocks), int(pc.blocks)))
    late = (
        bounds[late_blocks[0]][0] + 1,
        bounds[late_blocks[-1]][1],
    )  # leads, inclusive

    def stats(ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray]:
        return combine_blocks(
            ds.block_mean.isel(block=late_blocks).values,
            ds.block_cov.isel(block=late_blocks).values,
            ds.block_count.values[late_blocks],
        )

    ref_stats, fe_truth = stats(truth), truth.fe.values
    rollouts = {
        f"{m}{SUFFIX[k]}": f
        for m, kinds in paris.start_folders(cfg).items()
        for k, f in kinds.items()
    }
    rollouts |= {m: f for m, f in paris.folders(cfg).items() if m not in rollouts}
    res: dict = {}
    for name, folder in [
        *rollouts.items(),
        (PERSISTENCE, "Persistence"),
        (TIMEMEAN, "Climatology"),
    ]:
        with xr.open_dataset(paris.reductions(cfg, case, folder)) as ds:
            r = {
                "nrmse": (100 * ds.rmse.values / u_n).tolist(),
                "nrmse_ped": (100 * ds.rmse_ped.values / u_n).tolist(),
                "acc": ds.acc.values.tolist(),
                "fe_ratio": (ds.fe.values / fe_truth).tolist(),
            }
            if "block_mean" in ds:
                e = statistic_errors(stats(ds), ref_stats, fluid, 1.0)
                r |= {
                    "mean_rel_l2_late": e["mean_rel_l2"],
                    "tke_rel_l2_late": e["tke_rel_l2"],
                }
        res[name] = r
        print(f"[starts] {case} {name}", flush=True)
    truth.close()
    # Spin-up of the fluctuation energy against the same stepper from uDALES' start frame.
    for m, kinds in paris.start_folders(cfg).items():
        for k in kinds:
            res[f"{m}{SUFFIX[k]}"]["spinup"] = spinup_time(
                np.array(res[f"{m}{SUFFIX[k]}"]["fe_ratio"]),
                np.array(res[m]["fe_ratio"]),
            )
    # The start states against uDALES' start frame (compute_rollout_extra.start_state_scores' nrmse).
    reader = truth_reader(cfg, case)
    true0 = reader.lead(0).astype(np.float64)
    reader.close()
    u0 = float(inflow[paris.START])
    init = {}
    for kind, pattern in INIT.items():
        e2 = ((np.load(bulk / pattern) - true0) ** 2).sum(0)
        init[kind] = 100 * float(np.sqrt(e2[fluid].mean() / 3)) / u0
    # Leads 1..FIRST of the reduction curves against the fields-based values.
    fields = json.loads(fields_json.read_text())["sources"]
    m = len(fields[PERSISTENCE]["nrmse"])
    check = {
        s: {
            c: float(
                np.nanmax(np.abs(np.array(res[s][c][:m]) - np.array(fields[s][c])))
            )
            for c in ("nrmse", "nrmse_ped", "acc")
            if not (s == TIMEMEAN and c == "acc")
        }
        for s in res
        if s in fields
    }
    meta = {
        "case": case,
        "late_leads": list(late),
        "n": n,
        "inflow_speed": u_n.tolist(),
        "start_inflow_speed": u0,
    }
    out.write_text(
        json.dumps(
            {"meta": meta, "sources": res, "init": init, "check": check}, indent=1
        )
    )
    print(
        f"[starts] wrote {out}; max |curves - fields| over leads 1..{m}: "
        + json.dumps(check),
        flush=True,
    )


def run(cfg: DictConfig) -> None:
    leads = int(cfg.get("leads", paris.FIRST))
    for case in [str(c) for c in cfg.get("cases", paris.cases(cfg))]:
        base = (
            pathlib.Path(cfg.temp_dir) / case
            if cfg.get("temp_dir")
            else paris.cache_dir(cfg, case)
        )
        out = base / "table_fields.json"
        if not out.exists():
            fields_stage(cfg, case, leads, out)
        if not (base / "table_starts.json").exists():
            starts_stage(cfg, case, out, base / "table_starts.json")


@hydra.main(version_base=None, config_path="configs", config_name="scales")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
