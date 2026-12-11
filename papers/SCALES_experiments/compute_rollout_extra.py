"""Time-stepper analysis beyond the 50-step comparison, for the SCALES paper.

Config: configs/scales.yaml, block `rollout_extra` (and `device`, `split`,
`seed`, `results_dir`).

    # GPU stages take the campaign's GPU flock themselves, per rollout (do not
    # wrap the command in flock); truth, persistence, climatology and
    # summarize run on the CPU
    OMP_NUM_THREADS=8 pixi run -e cuda python papers/SCALES_experiments/compute_rollout_extra.py
    # one stage, e.g. only the CPU summary
    pixi run -e dev python papers/SCALES_experiments/compute_rollout_extra.py 'rollout_extra.stages=[summarize]'

Every rollout starts from frame `start` (1: the baselines take two frames) and
runs to the trajectory's end with the trajectory's inflow, exactly as
scripts/surrogate_comparison/run_models.py (same model loading, the same
per-architecture settings `model_defaults` of configs/comparison.yaml: SCALES
(TadpoleTimeStepper) y-periodic with replace-mode inlet turbulence, the
baselines y-periodic by construction with the inlet turbulence added; seed
null: the truth run's own realisation), but the frames are reduced on the fly
instead of stored, so the 718-step Barcelona rollouts fit. States in float32
(no autocast), batch 1.

Stages (`rollout_extra.stages`, in this order):

  truth       (CPU) per trajectory of each setup: uDALES' time mean ū over the
              whole stored trajectory (the "time mean" reference predictor and
              the ACC reference), the reference scales (H, k_c of
              surrogate_metrics; U_in the trajectory-mean inflow speed, the
              velocity scale of every normalised number), and the reductions
              below of uDALES itself; persistence (the start frame repeated)
              and time-mean (ū at every lead; "Climatology") curves.
  long        every model of every setup, full trajectories.
  (then cost, inlet, generated, starts, ablation: the GPU stages by priority)
  inlet       the inlet-turbulence fairness matrix: `inlet.models` under every
              `inlet.modes` (off / add / replace) and each model's default
              mode with a fresh realisation (`inlet.fresh_seed`), `max_steps`
              leads (curves only).
  starts      `starts.models` from each of `starts.frames`, `max_steps` leads
              (curves only, plus persistence from the same start).
  ablation    the `ablation.variants` (inference settings) on `ablation.setup`.
  generated   SCALES started from `generated.draws` generator samples
              (`generated.generator`, decoded in `generator.decode_spatial_mode`
              like compute_fm.py, Euler, the true inflow history and
              geometry at the start frame) in place of uDALES' start frame.
  cold        (only when listed) every `cold.steppers` model started cold from
              uDALES' own initial field (cold_init: the state uDALES' spin-up
              starts from, i.e. rest plus its +-randu random perturbation,
              centred, solid cells 0; cached in <setup>/cold_init/traj_XX.npy)
              in place of uDALES' start frame, for `cold.trajectories`;
              sources cold/<stepper>.
  cost        seconds per step (median of `repeats` after `warmup`, CUDA
              synchronised) and peak GPU memory of every model on each setup's
              largest grid and on Barcelona's start state tiled periodically to
              `sizes_xy`; for SCALES the split into encoder (encode_spatial),
              latent stepper (subnetwork), decoder (decode_spatial) and the rest.
  summarize   (CPU) the results files below from the reductions.

Per rollout (bulk_dir/<setup>/<source>/traj_XX.nc, ~1 GB for Barcelona):
  curves per lead: rmse, rmse_ped (m/s, fluid cells; pedestrian level
  `pedestrian_level`), acc (anomaly correlation about ū), ke = 0.5 <|u|^2>,
  fe = <|u - ū|^2> (fluctuation energy about uDALES' mean; uDALES' own is its
  resolved variability), max_speed (max |u| over the fluid cells); block_mean /
  block_cov: per-cell time mean and covariance (uu, vv, ww, uv, uw, vw) of each
  of `blocks` equal lead blocks; planes: u, v, w at the pedestrian level and at
  k_c every lead; seconds_per_step and peak_gib attrs.

Definitions (summarize; late window W = the last `late_blocks` blocks; the
sampling floor scores uDALES' first `late_blocks` blocks of the same run
against uDALES over W; everything per trajectory, then mean / std / min / max
across trajectories, seen / unseen layouts for UrbanTALES):
  stable          finite at every lead and the fluctuation energy within a
                  factor 2 of uDALES' (0.5 <= fe / fe_truth <= 2) averaged over W
  fe_ratio, ke_ratio   mean over W of fe / fe_truth, ke / ke_truth
  mean_rmse       RMSE over fluid cells and components of the time-mean
                  velocity over W, / U_in
  tke_rmse, tke_ratio  RMSE of the resolved TKE field k = 0.5 sum_c var_W(u_c)
                  about each source's own mean, / U_in^2; sum k / sum k_truth
  mean_rel_l2, tke_rel_l2   the same errors relative to uDALES' (L2 norms over
                  the fluid cells; the manuscript's aligned mean-velocity and
                  TKE errors, compute_rollout_aligned.py, over W)
  stress_rmse     RMSE over the six Reynolds-stress components and fluid
                  cells, / U_in^2
  uw_profile_rmse RMSE over levels of the fluid-plane mean -<u'w'>(z), / U_in^2
  ped_mean_rmse, ped_p95_rmse, ped_p95_bias   the pedestrian-level per-cell
                  time-mean speed and 95th percentile of speed over W (gust
                  speed): RMSE over fluid cells and mean bias, / U_in
  spectra_db_<u,w>_<band>  10 log10 of the W-mean spanwise spectrum of u' (w')
                  at k_c, about each source's own W mean, over uDALES', in the
                  bands of evaluation.turbulence.SPECTRAL_BANDS
  w2_<u,w>, w2_ped     Wasserstein-2 distance of u'/U_in, w'/U_in at k_c
                  (own W mean) and of the pedestrian speed / U_in over W
                  (200000 fixed random (lead, cell) draws)
  crossing time   the first lead at which a model's trajectory-mean RMSE
                  exceeds the time mean's (ū as the forecast), censored at
                  the window end
  nRMSE           RMSE / U_in in %; window values are the RMS of the
                  per-lead curve over the leads

Outputs ({results_dir}/rollout_extra/):
  <setup>/long.json, curves.nc, stats.nc   long rollouts
  starts.json, starts.nc, start_frames.json start-frame sensitivity
                                            (start_frames.json: pooled nRMSE
                                            at 25 s and 50 s over trajectory x
                                            start frame, for the main table)
  inlet.json, inlet.nc                      inlet-turbulence matrix
  cost.json (per display name: params_m, s_per_step and peak_gb on the
  largest UrbanTALES test grid and Barcelona), cost_raw.json (every timing)
  ablation.json, ablation_curves.nc, ablation_stats.nc
  generated.json, generated_curves.nc, generated_stats.nc
  <setup>/start_states.json, start_states_curves.nc, start_states_stats.nc
      the start-state comparison (summarize, _summarize_start_states): for
      every stepper of the setup with a true-start rollout and at least one
      other start, the sources "<stepper> (uDALES init)", "<stepper>
      (generated init <d>)" (generated/<stepper>_draw<d>) and "<stepper> (cold
      init)" (cold/<stepper>), over the trajectories that have them all.
      Curves and statistics as for the long rollouts, plus nrmse / nrmse_ped:
      the RMSE of every state in % of that state's inflow speed U_n (the
      aligned definition of the manuscript's metrics appendix; rmse / rmse_ped
      stay in % of the trajectory mean U_in), and inflow_speed (traj, lead).
      start_states.json adds `init` (per start kind, per trajectory: the start
      state against uDALES' start frame: nrmse and nrmse_ped in % of that
      frame's inflow speed, acc about ū, and fe / ke / max_speed over uDALES')
      and `spinup` (per source and for fe and ke: the lead time [s] from which
      the source's curve stays within +-SPINUP_TOLERANCE of the same stepper's
      true-start rollout until the end, per trajectory (spinup_time); 0 for the
      true start, null if it is still outside at the last lead. fe is about
      uDALES' mean ū, so a state at rest has fe >> uDALES' and not 0).
  cost.json
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import pathlib
import sys
import time
from typing import Any, Iterator, Sequence

import hydra
import numpy as np
import xarray as xr
from omegaconf import DictConfig, OmegaConf

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "utils"))

import surrogate_metrics as sm  # noqa: E402
from compute_ae import gpu_lock, seen_in_training, write_json  # noqa: E402

COMPONENTS = ("u", "v", "w")
PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
PAIR_NAMES = ("uu", "vv", "ww", "uv", "uw", "vw")
CURVES = ("rmse", "rmse_ped", "acc", "ke", "fe", "max_speed")
QUANTILE = 0.95
W2_DRAWS = 200_000
TRUTH, PERSISTENCE, CLIMATOLOGY, FLOOR = "uDALES", "Persistence", "Climatology", "floor"
SPINUP_TOLERANCE = (
    0.1  # relative distance to the true-start rollout that counts as spun up
)
READ_CHUNK = 144  # frames per read (the Barcelona files' time chunk)
CHECKPOINT_EVERY = 60  # leads between mid-rollout checkpoints


# ---------------------------------------------------------------------------
# Pure helpers (numpy only; unit-tested on synthetic fields)
# ---------------------------------------------------------------------------


def block_bounds(n: int, blocks: int) -> list[tuple[int, int]]:
    """`blocks` contiguous (lo, hi) lead-index ranges splitting 0..n evenly."""
    edges = np.linspace(0, n, blocks + 1).round().astype(int)
    return list(zip(edges[:-1].tolist(), edges[1:].tolist()))


def combine_blocks(
    means: np.ndarray, covs: np.ndarray, counts: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Window mean (3, ...) and covariance (6, ...) (PAIRS order) of blocks with
    means (B, 3, ...), covariances (B, 6, ...) about their own means and
    `counts` frames each: the pooled (parallel) formula, exact."""
    w = np.asarray(counts, dtype=np.float64)
    w = w / w.sum()
    means = np.asarray(means, dtype=np.float64)
    mean = np.tensordot(w, means, axes=1)
    cov = np.tensordot(w, np.asarray(covs, dtype=np.float64), axes=1)
    for p, (i, j) in enumerate(PAIRS):
        cov[p] += np.tensordot(
            w, (means[:, i] - mean[i]) * (means[:, j] - mean[j]), axes=1
        )
    return mean, cov


def level_profile(field: np.ndarray, fluid: np.ndarray) -> np.ndarray:
    """(nz,) mean of a (nz, ny, nx) field over the fluid cells of each level
    (NaN on a level without fluid)."""
    count = fluid.sum(axis=(1, 2))
    total = np.where(fluid, field, 0.0).sum(axis=(1, 2), dtype=np.float64)
    with np.errstate(all="ignore"):
        return np.where(count > 0, total / count, np.nan)


def statistic_errors(
    src: tuple[np.ndarray, np.ndarray],
    ref: tuple[np.ndarray, np.ndarray],
    fluid: np.ndarray,
    u_ref: float,
) -> dict[str, float]:
    """Errors of a (mean (3, ...), cov (6, ...)) window statistic against the
    reference's on the fluid cells (definitions in the module docstring)."""
    (m, c), (mr, cr) = src, ref
    f = fluid.astype(bool)
    tke = 0.5 * (c[0] + c[1] + c[2])
    tke_r = 0.5 * (cr[0] + cr[1] + cr[2])
    uw = level_profile(-c[4], f)
    uw_r = level_profile(-cr[4], f)
    has = np.isfinite(uw_r)
    return {
        "mean_rmse": float(np.sqrt(np.mean((m[:, f] - mr[:, f]) ** 2))) / u_ref,
        "tke_rmse": float(np.sqrt(np.mean((tke[f] - tke_r[f]) ** 2))) / u_ref**2,
        "tke_ratio": float(tke[f].sum() / tke_r[f].sum()),
        "mean_rel_l2": float(
            np.sqrt(((m[:, f] - mr[:, f]) ** 2).sum() / (mr[:, f] ** 2).sum())
        ),
        "tke_rel_l2": float(
            np.sqrt(((tke[f] - tke_r[f]) ** 2).sum() / (tke_r[f] ** 2).sum())
        ),
        "stress_rmse": float(np.sqrt(np.mean((c[:, f] - cr[:, f]) ** 2))) / u_ref**2,
        "uw_profile_rmse": float(np.sqrt(np.mean((uw[has] - uw_r[has]) ** 2)))
        / u_ref**2,
    }


def pedestrian_maps(
    speed: np.ndarray, q: float = QUANTILE
) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell time mean and q-quantile (linear interpolation) of a (T, ny, nx)
    speed series."""
    return speed.mean(axis=0, dtype=np.float64), np.quantile(speed, q, axis=0)


def map_errors(
    src: tuple[np.ndarray, np.ndarray],
    ref: tuple[np.ndarray, np.ndarray],
    fluid2d: np.ndarray,
    u_ref: float,
) -> dict[str, float]:
    """ped_mean_rmse, ped_p95_rmse, ped_p95_bias of (mean, p95) maps."""
    f = fluid2d.astype(bool)
    (m, p), (mr, pr) = src, ref
    return {
        "ped_mean_rmse": float(np.sqrt(np.mean((m[f] - mr[f]) ** 2))) / u_ref,
        "ped_p95_rmse": float(np.sqrt(np.mean((p[f] - pr[f]) ** 2))) / u_ref,
        "ped_p95_bias": float(np.mean(p[f] - pr[f])) / u_ref,
    }


def window_spectrum(
    plane: np.ndarray, fluid2d: np.ndarray, dy: float
) -> tuple[np.ndarray, np.ndarray]:
    """(κ, E) the window-mean spanwise spectrum of a (T, ny, nx) plane about its
    own per-cell time mean, on the fully fluid y-lines
    (surrogate_metrics.spanwise_spectrum)."""
    prime = plane - plane.mean(axis=0, dtype=np.float64)
    k, e = sm.spanwise_spectrum(sm.spanwise_lines(prime, fluid2d), dy)
    return k, e.mean(axis=0)


def crossing_lead(curve: np.ndarray, reference: np.ndarray) -> tuple[int, bool]:
    """(lead, censored): the first lead (1-based) with curve > reference (or
    NaN), else the last lead and censored = True."""
    above = np.flatnonzero(~(np.asarray(curve) <= np.asarray(reference)))
    if above.size:
        return int(above[0]) + 1, False
    return len(curve), True


def is_stable(
    curves: dict[str, np.ndarray], truth: dict[str, np.ndarray], late: slice
) -> bool:
    """Finite everywhere and 0.5 <= mean_W(fe) / mean_W(fe_truth) <= 2."""
    if not all(np.isfinite(curves[c]).all() for c in ("rmse", "fe", "ke")):
        return False
    ratio = float(np.mean(curves["fe"][late]) / np.mean(truth["fe"][late]))
    return 0.5 <= ratio <= 2.0


def across(values: Sequence[float]) -> dict[str, float]:
    """mean / std / min / max (NaN-aware: n_finite counts the finite ones)."""
    a = np.asarray(values, dtype=np.float64)
    ok = a[np.isfinite(a)]
    if not ok.size:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "n": int(a.size),
            "n_finite": 0,
        }
    return {
        "mean": float(ok.mean()),
        "std": float(ok.std()),
        "min": float(ok.min()),
        "max": float(ok.max()),
        "n": int(a.size),
        "n_finite": int(ok.size),
    }


def wasserstein(a: np.ndarray, b: np.ndarray) -> float:
    from evaluation.scores import wasserstein2

    return float(wasserstein2(a, b)["w2"])


# ---------------------------------------------------------------------------
# Reductions of one rollout (torch, on the rollout's device)
# ---------------------------------------------------------------------------


class Reducer:
    """Per-lead curves, block moments and planes of one source's frames."""

    def __init__(
        self,
        fluid: np.ndarray,
        mean: np.ndarray,
        levels: Sequence[int],
        n: int,
        blocks: int,
        dev: Any,
        light: bool = False,
    ) -> None:
        import torch

        self.torch, self.dev, self.n, self.light = torch, dev, n, light
        self.f = torch.from_numpy(fluid.astype(np.float32)).to(dev)
        self.nf = float(fluid.sum())
        self.fped = self.f[levels[0]]
        self.nped = float(fluid[levels[0]].sum())
        self.fmask = torch.from_numpy(fluid).to(dev)
        self.mean = torch.from_numpy(mean.astype(np.float32)).to(dev)
        self.levels = list(levels)
        self.curves = {c: np.full(n, np.nan) for c in CURVES}
        self.bounds = block_bounds(n, blocks)
        self.block_mean = (
            None if light else np.zeros((blocks, 3, *fluid.shape), np.float32)
        )
        self.block_cov = (
            None if light else np.zeros((blocks, 6, *fluid.shape), np.float32)
        )
        self.planes = (
            None
            if light
            else np.zeros((n, 3, len(levels), *fluid.shape[1:]), np.float32)
        )
        self._reset()

    def _reset(self) -> None:
        if self.light:
            return
        t = self.torch
        shape = (3, *self.f.shape)
        self.s1 = t.zeros(shape, dtype=t.float64, device=self.dev)
        self.s2 = t.zeros((6, *self.f.shape), dtype=t.float64, device=self.dev)
        self.count = 0

    def add(self, k: int, pred: Any, truth: Any) -> None:
        """Lead index k (0-based) with (3, z, y, x) float32 tensors."""
        t, f = self.torch, self.f
        p = pred.float()
        e2 = ((p - truth) ** 2).sum(0)
        self.curves["rmse"][k] = float(
            t.sqrt((e2 * f).sum(dtype=t.float64) / (3 * self.nf))
        )
        lv = self.levels[0]
        self.curves["rmse_ped"][k] = float(
            t.sqrt((e2[lv] * self.fped).sum(dtype=t.float64) / (3 * self.nped))
        )
        pp, tp = p - self.mean, truth - self.mean
        num = (pp * tp * f).sum(dtype=t.float64)
        den = t.sqrt(
            (pp**2 * f).sum(dtype=t.float64) * (tp**2 * f).sum(dtype=t.float64)
        )
        self.curves["acc"][k] = float(num / den)
        sq = (p**2).sum(0)
        self.curves["ke"][k] = float(0.5 * (sq * f).sum(dtype=t.float64) / self.nf)
        self.curves["fe"][k] = float((pp**2 * f).sum(dtype=t.float64) / self.nf)
        self.curves["max_speed"][k] = float(t.sqrt(sq[self.fmask].max()))
        if self.light:
            return
        d = p.double()
        self.s1 += d
        for q, (i, j) in enumerate(PAIRS):
            self.s2[q] += d[i] * d[j]
        self.count += 1
        self.planes[k] = p[:, self.levels].cpu().numpy()
        for b, (lo, hi) in enumerate(self.bounds):
            if k == hi - 1:
                m = self.s1 / self.count
                cov = self.s2 / self.count
                for q, (i, j) in enumerate(PAIRS):
                    cov[q] -= m[i] * m[j]
                self.block_mean[b] = m.float().cpu().numpy()
                self.block_cov[b] = cov.float().cpu().numpy()
                self._reset()

    def state(self) -> dict:
        """Everything needed to resume (CPU copies)."""
        out: dict[str, Any] = {"curves": {c: v.copy() for c, v in self.curves.items()}}
        if not self.light:
            out |= {
                "s1": self.s1.cpu(),
                "s2": self.s2.cpu(),
                "count": self.count,
                "block_mean": self.block_mean,
                "block_cov": self.block_cov,
                "planes": self.planes,
            }
        return out

    def load_state(self, st: dict) -> None:
        self.curves = {c: np.asarray(v) for c, v in st["curves"].items()}
        if not self.light:
            self.s1, self.s2 = st["s1"].to(self.dev), st["s2"].to(self.dev)
            self.count = st["count"]
            self.block_mean, self.block_cov, self.planes = (
                st["block_mean"],
                st["block_cov"],
                st["planes"],
            )

    def dataset(self, attrs: dict) -> xr.Dataset:
        data = {c: ("lead", v) for c, v in self.curves.items()}
        if not self.light:
            data |= {
                "block_mean": (("block", "component", "z", "y", "x"), self.block_mean),
                "block_cov": (("block", "pair", "z", "y", "x"), self.block_cov),
                "block_count": ("block", np.array([hi - lo for lo, hi in self.bounds])),
                "planes": (("lead", "component", "level", "y", "x"), self.planes),
            }
        coords = {"lead": np.arange(1, self.n + 1)}
        if not self.light:
            coords |= {
                "component": list(COMPONENTS),
                "pair": list(PAIR_NAMES),
                "level": self.levels,
            }
        return xr.Dataset(data, coords=coords, attrs=attrs)


class SpectraReducer:
    """Stage `spectra`: per lead (0 = the start state, then 1..n) the spanwise
    spectra above the buildings and the TKE about given block means.

    spectrum[t, c, k_y]: compute_ae.line_spectra along y on the levels k >= k_c,
    summed over the fully fluid y-lines (`n_lines` of them; per line its mean
    removed, E(k) = w_k |FFT_k / ny|^2 / dk, w_k = 2 except at the even-ny
    Nyquist bin, so sum_k E dk = the line variance), k_y = 2 pi m / (ny dy),
    m >= 1. tke[t] = 0.5 * mean over the fluid cells of sum_c (u_c,t - ū_c,b)^2
    with ū_b = block_mean[b] of the block b holding lead t (lead 0: block 0)."""

    def __init__(
        self,
        fluid: np.ndarray,
        k_c: int,
        block_mean: np.ndarray,
        bounds: Sequence[tuple[int, int]],
        dy: float,
        n: int,
        dev: Any,
    ) -> None:
        import torch

        self.torch, self.k_c, self.n, self.dy, self.bounds = (
            torch,
            int(k_c),
            n,
            float(dy),
            list(bounds),
        )
        ok = fluid[self.k_c :].all(axis=1)  # (levels, x): the fully fluid y-lines
        self.ok = torch.from_numpy(ok).to(dev)
        self.n_lines = int(ok.sum())
        self.levels = list(range(self.k_c, fluid.shape[0]))
        ny = fluid.shape[1]
        k = 2 * np.pi * np.fft.rfftfreq(ny, d=dy)
        weight = np.full(k.size, 2.0)
        if ny % 2 == 0:
            weight[-1] = 1.0
        self.k = k[1:]
        self.scale = torch.from_numpy(weight / (ny**2 * k[1])).to(dev)
        self.f = torch.from_numpy(fluid.astype(np.float64)).to(dev)
        self.nf = float(fluid.sum())
        self.block_mean = torch.from_numpy(np.asarray(block_mean, np.float32)).to(dev)
        self.block_of = np.zeros(
            n + 1, int
        )  # lead t (1..n) is index t - 1 of the block bounds
        for b, (lo, hi) in enumerate(self.bounds):
            self.block_of[lo + 1 : hi + 1] = b
        self.spectrum = np.full((n + 1, 3, self.k.size), np.nan)
        self.tke = np.full(n + 1, np.nan)

    def add(self, t: int, field: Any) -> None:
        """Lead t (0..n) with a (3, z, y, x) tensor."""
        p = field.double()
        lines = p[:, self.k_c :].transpose(-1, -2)[:, self.ok]  # (3, lines, ny)
        coef = self.torch.fft.rfft(lines - lines.mean(-1, keepdim=True), dim=-1)
        self.spectrum[t] = ((coef.abs() ** 2).sum(1) * self.scale)[:, 1:].cpu().numpy()
        d = p - self.block_mean[self.block_of[t]].double()
        self.tke[t] = float(0.5 * ((d**2).sum(0) * self.f).sum() / self.nf)

    def state(self) -> dict:
        return {"spectrum": self.spectrum.copy(), "tke": self.tke.copy()}

    def load_state(self, st: dict) -> None:
        self.spectrum, self.tke = np.asarray(st["spectrum"]), np.asarray(st["tke"])

    def dataset(self, attrs: dict) -> xr.Dataset:
        return xr.Dataset(
            {
                "spectrum": (("lead", "component", "k_y"), self.spectrum),
                "tke": ("lead", self.tke),
                "n_lines": ((), self.n_lines),
            },
            coords={
                "lead": np.arange(self.n + 1),
                "component": list(COMPONENTS),
                "k_y": self.k,
            },
            attrs=attrs
            | {
                "k_c": self.k_c,
                "levels": json.dumps(self.levels),
                "dy": self.dy,
                "block_bounds": json.dumps(self.bounds),
                "spectrum_units": "m3 s-2 (summed over the n_lines lines)",
                "tke_units": "m2 s-2",
            },
        )


# ---------------------------------------------------------------------------
# Data, models, rollouts
# ---------------------------------------------------------------------------


def frames(
    path: pathlib.Path, state_vars: Sequence[str], times: Sequence[int]
) -> Iterator[np.ndarray]:
    """(3, z, y, x) frames `times` of a state file, read in chunks of
    READ_CHUNK frames with the next chunk prefetched."""
    from eval_common import read_states

    chunks = [list(times[i : i + READ_CHUNK]) for i in range(0, len(times), READ_CHUNK)]
    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        fut = ex.submit(read_states, path, state_vars, chunks[0])
        for i in range(len(chunks)):
            arr = fut.result()
            if i + 1 < len(chunks):
                fut = ex.submit(read_states, path, state_vars, chunks[i + 1])
            yield from arr


def run_settings(
    ec: DictConfig, model_dir: str, overrides: dict | None = None
) -> DictConfig:
    """inlet_turbulence / periodic_y of a model: the run's, the architecture's
    `model_defaults` (configs/comparison.yaml), then `overrides`. Where the
    repo has no `model_defaults` (eval_common.model_settings is only on
    feat/dft-inference-defaults), every model gets the run's settings; with the
    run-level replace mode and periodic y of scales.yaml that is the same."""
    try:
        from eval_common import model_settings
    except ImportError:
        model_settings = None
    base = OmegaConf.load(REPO / "configs" / "comparison.yaml")
    run_cfg = OmegaConf.create(
        {
            "inlet_turbulence": ec.inlet_turbulence,
            "periodic_y": ec.periodic_y,
            "model_defaults": base.get("model_defaults"),
        }
    )
    if model_settings is None or run_cfg.model_defaults is None:
        settings = OmegaConf.create(
            {
                "inlet_turbulence": run_cfg.inlet_turbulence,
                "periodic_y": run_cfg.periodic_y,
            }
        )
    else:
        train_cfg = OmegaConf.load(REPO / model_dir / "config.yaml")
        settings = model_settings(run_cfg, train_cfg)
    if overrides:
        settings = OmegaConf.merge(settings, overrides)
    assert isinstance(settings, DictConfig)
    return settings


class Setup:
    """One setup's data (truth dataset), trajectories and reference scales."""

    def __init__(self, cfg: DictConfig, name: str) -> None:
        from eval_common import grid_spacing, open_dataset

        self.cfg, self.ec, self.name = cfg, cfg.rollout_extra, name
        self.sc = self.ec.setups[name]
        self.data_dir = str(REPO / self.sc.data_dir)
        first = next(iter(self.sc.models.values()))
        self.data = open_dataset(
            OmegaConf.load(REPO / first / "config.yaml"),
            self.data_dir,
            cfg.split,
            sdf_features="none",
        )
        n = len(self.data._state_files)
        self.trajs = (
            list(range(n))
            if self.sc.trajectories is None
            else [int(t) for t in self.sc.trajectories]
        )
        self.start = int(self.ec.start)
        self.bulk = pathlib.Path(self.ec.bulk_dir) / name
        self.dy = grid_spacing(self.data, 0)[1]

    def n_leads(self, traj: int, start: int | None = None) -> int:
        """Leads to the trajectory's end (at most the setup's `max_steps`)."""
        n = (
            int(self.data._traj_lengths[traj])
            - 1
            - (self.start if start is None else start)
        )
        cap = self.sc.get("max_steps")
        return n if cap is None else min(n, int(cap))

    def fluid(self, traj: int) -> np.ndarray:
        return self.data.geometry_for(traj).numpy().astype(bool)

    def path(self, source: str, traj: int) -> pathlib.Path:
        return self.bulk / source.replace("/", "__") / f"traj_{traj:02d}.nc"

    def reference(self, traj: int) -> dict:
        return json.loads(
            (self.bulk / "truth" / f"reference_{traj:02d}.json").read_text()
        )

    def mean(self, traj: int) -> np.ndarray:
        return np.load(self.bulk / "truth" / f"mean_{traj:02d}.npy")

    def levels(self, traj: int) -> list[int]:
        return [int(self.ec.pedestrian_level), int(self.reference(traj)["k_c"])]

    def geometry_name(self, traj: int) -> str:
        with xr.open_dataset(self.data._state_files[traj]) as ds:
            return str(ds.attrs.get("geometry_stl", f"traj_{traj}")).removesuffix(
                ".stl"
            )


def inflow_speed(data: Any, traj: int, train_cfg: DictConfig) -> float:
    """U_in [m/s]: the trajectory-mean inflow speed (`velocity_magnitude`)."""
    names = list(train_cfg.dataset.param_vars)
    return float(
        data._params[traj][:, names.index("velocity_magnitude")].double().mean()
    )


def truth_mean(s: Setup, traj: int) -> np.ndarray:
    """ū: uDALES' time mean over the whole stored trajectory (every frame).
    Upgrades a mean over the leads 1..N only (an earlier convention) by adding
    the frames up to the start frame."""
    from eval_common import load_states

    n_frames = int(s.data._traj_lengths[traj])
    path = s.bulk / "truth" / f"mean_{traj:02d}.npy"
    ref_path = s.bulk / "truth" / f"reference_{traj:02d}.json"
    if path.exists() and ref_path.exists():
        ref = json.loads(ref_path.read_text())
        if ref.get("mean_frames") == "all":
            return np.load(path)
        if ref["start"] + 1 + ref["n"] == n_frames:  # leads window to the end
            head = load_states(s.data, traj, range(ref["start"] + 1)).sum(
                axis=0, dtype=np.float64
            )
            return (
                (ref["n"] * np.load(path).astype(np.float64) + head) / n_frames
            ).astype(np.float32)
    total = np.zeros((3, *s.fluid(traj).shape))
    for fr in frames(
        s.data._state_files[traj], s.data.state_vars, list(range(n_frames))
    ):
        total += fr
    return (total / n_frames).astype(np.float32)


def stage_truth(s: Setup) -> None:
    """ū (the whole stored trajectory's mean), reference scales and uDALES'
    own reductions; persistence and time-mean (climatology) curves (CPU)."""
    import torch
    from eval_common import grid_spacing, load_states

    torch.set_num_threads(8)
    cpu = torch.device("cpu")
    train_cfg = OmegaConf.load(REPO / next(iter(s.sc.models.values())) / "config.yaml")
    for traj in s.trajs:
        ref_path = s.bulk / "truth" / f"reference_{traj:02d}.json"
        done = (
            ref_path.exists()
            and json.loads(ref_path.read_text()).get("mean_frames") == "all"
        )
        if done and s.path(TRUTH, traj).exists() and s.path(CLIMATOLOGY, traj).exists():
            continue
        n, start = s.n_leads(traj), s.start
        fluid = s.fluid(traj)
        times = list(range(start + 1, start + 1 + n))
        path, sv = s.data._state_files[traj], s.data.state_vars
        mean = truth_mean(s, traj)
        dz, dy, _ = grid_spacing(s.data, traj)
        k_c = sm.canopy_level(fluid)
        ref = {
            "H": sm.mean_building_height(fluid, dz),
            "u_ref": float(mean[0, k_c].mean(dtype=np.float64)),
            "U_in": inflow_speed(s.data, traj, train_cfg),
            "k_c": k_c,
            "z_c": (k_c + 0.5) * dz,
            "dy": dy,
            "n": n,
            "start": start,
            "geometry": s.geometry_name(traj),
            "mean_frames": "all",
        }
        (s.bulk / "truth").mkdir(parents=True, exist_ok=True)
        np.save(s.bulk / "truth" / f"mean_{traj:02d}.npy", mean)
        write_json(ref, ref_path)
        print(
            f"[truth] {s.name} traj {traj}: mean of all frames, U_in={ref['U_in']:.3f}",
            flush=True,
        )
        if s.ec.get("truth_mean_only"):
            continue
        levels = s.levels(traj)
        blocks = int(s.sc.blocks)
        red = Reducer(fluid, mean, levels, n, blocks, cpu)
        pers = Reducer(fluid, mean, levels, n, blocks, cpu, light=True)
        clim = Reducer(fluid, mean, levels, n, blocks, cpu, light=True)
        first = torch.from_numpy(load_states(s.data, traj, [start])[0])
        mt = torch.from_numpy(mean)
        for k, fr in enumerate(frames(path, sv, times)):
            tr = torch.from_numpy(fr)
            red.add(k, tr, tr)
            pers.add(k, first, tr)
            clim.add(k, mt, tr)
        attrs = {"traj": traj, "start": start, "source": TRUTH}
        for src, r in ((TRUTH, red), (PERSISTENCE, pers), (CLIMATOLOGY, clim)):
            p = s.path(src, traj)
            p.parent.mkdir(parents=True, exist_ok=True)
            r.dataset(attrs | {"source": src}).to_netcdf(p)
        print(f"[truth] {s.name} traj {traj}: n={n} reductions", flush=True)


@contextlib.contextmanager
def on_gpu(cfg: DictConfig) -> Iterator[Any]:
    import torch
    from eval_common import device

    lock = (
        None
        if cfg.rollout_extra.gpu_lock is None
        else str(REPO / cfg.rollout_extra.gpu_lock)
    )
    with gpu_lock(lock):
        dev = device(cfg.device)
        try:
            yield dev
        finally:
            torch.cuda.empty_cache()


def open_fields(
    path: pathlib.Path,
    truth_file: str,
    state_vars: Sequence[str],
    frame_ids: Sequence[int],
    fluid: np.ndarray,
    attrs: dict,
    resume: bool,
) -> Any:
    """The full-field file of one rollout (`rollout_extra.save_fields`): u, v, w
    (time, zt, yt, xt) at the truth's frame times, in the uDALES files' encoding
    (float32, zlib 1 + shuffle, least_significant_digit 3 = 1 mm/s); solid cells
    0; `blanking` (1 = solid) once. A resumed rollout reopens it and overwrites
    from its checkpoint lead."""
    import netCDF4

    if resume and path.exists():
        return netCDF4.Dataset(path, "a")
    path.parent.mkdir(parents=True, exist_ok=True)
    nc = netCDF4.Dataset(path, "w")
    with xr.open_dataset(truth_file) as tr:
        for dim in ("zt", "yt", "xt"):
            nc.createDimension(dim, tr.sizes[dim])
            nc.createVariable(dim, "f8", (dim,))[:] = tr[dim].values
        times = tr["time"].values[list(frame_ids)]
    nc.createDimension("time", len(frame_ids))
    t = nc.createVariable("time", "f8", ("time",))
    t[:] = times
    t.units = "s"
    nz, ny, nx = fluid.shape
    chunks = (
        1,
        min(nz, 11),
        min(ny, 256),
        min(nx, 299),
    )  # the uDALES files' z/y/x chunks
    for name in state_vars:
        v = nc.createVariable(
            name,
            "f4",
            ("time", "zt", "yt", "xt"),
            zlib=True,
            complevel=1,
            shuffle=True,
            least_significant_digit=3,
            chunksizes=chunks,
        )
        v.units = "m s-1"
    b = nc.createVariable("blanking", "i1", ("zt", "yt", "xt"), zlib=True, complevel=1)
    b[:] = (~fluid).astype(np.int8)
    nc.setncatts(
        {
            k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
            for k, v in attrs.items()
        }
    )
    return nc


def rollout_unit(
    cfg: DictConfig,
    s: Setup,
    source: str,
    model_dir: str,
    traj: int,
    overrides: dict | None = None,
    start: int | None = None,
    n: int | None = None,
    light: bool = False,
    init: np.ndarray | None = None,
    spectra: bool = False,
    relabs: pathlib.Path | None = None,
) -> None:
    """One model's rollout of `traj`, reduced on the fly into s.path(source).
    With `spectra` (stage `spectra`): the rollout of the stored s.path(source)
    run again, into its traj_XX_spectra.nc (SpectraReducer, the TKE about the
    stored block means); the stored file is only read, and the rerun's curves
    and block means are compared with it (attrs check_*).
    With `relabs` (stage `relabs`): the stored rollout run again into the file
    `relabs`: per lead the float64 sums over the fluid cells and components of
    |û - u| (abs_err) and |u| (abs_ref), rel_abs = 100 abs_err / abs_ref [%],
    and the light curves; the rerun's rmse is compared with the stored one."""
    import torch
    from eval_common import inlet_turbulence, load_model, load_states, open_dataset

    out = s.path(source, traj)
    stored = None
    if spectra:
        stored, out = xr.load_dataset(out), out.with_name(f"{out.stem}_spectra.nc")
    stored_rmse = None
    if relabs is not None:
        with xr.open_dataset(out) as ds:
            stored_rmse, stored_settings = ds["rmse"].values, ds.attrs["settings"]
        out, light = relabs, True
    if out.exists():
        return
    start = s.start if start is None else int(start)
    n = s.n_leads(traj, start) if n is None else int(n)
    settings = run_settings(s.ec, model_dir, overrides)
    train_cfg = OmegaConf.load(REPO / model_dir / "config.yaml")
    data = open_dataset(train_cfg, s.data_dir, cfg.split, sdf_features="none")
    hist = int(train_cfg.dataset.get("num_history_steps") or 1)
    window = load_states(data, traj, range(start - hist + 1, start + 1))
    if init is not None:
        window[-1] = init
    fluid = s.fluid(traj)
    params = data._params[traj]
    inlet = inlet_turbulence(settings.inlet_turbulence, data, traj)
    inlet_input = settings.inlet_turbulence.apply == "input"
    # Checkpoints every CHECKPOINT_EVERY leads (the GPU here has intermittent
    # CUDA faults that kill the process): a restart resumes mid-rollout.
    ckpt = out.with_suffix(".partial.pt")
    resume = torch.load(ckpt, weights_only=False) if ckpt.exists() else None
    k0 = 0 if resume is None else int(resume["k"])
    times = list(range(start + 1 + k0, start + 1 + n))
    reader = frames(data._state_files[traj], data.state_vars, times)
    # Optional `rollout_extra.amp_dtype` (bfloat16 / float16): the network runs
    # under autocast, as forward_model.py's amp_dtype; the carried state, the
    # forcing and the reductions stay float32. Absent / null: float32 throughout.
    amp = s.ec.get("amp_dtype")
    amp_dtype = getattr(torch, str(amp)) if amp else None
    # Optional `rollout_extra.save_fields`: also store every lead's full state
    # (the forced prediction the reductions score) in <source>/traj_XX_fields.nc.
    fields = None
    if s.ec.get("save_fields") and not spectra and relabs is None:
        fields = open_fields(
            out.with_name(f"{out.stem}_fields.nc"),
            data._state_files[traj],
            list(data.state_vars),
            range(start + 1, start + 1 + n),
            fluid,
            {
                "traj": traj,
                "start": start,
                "source": source,
                "model_dir": model_dir,
                "settings": OmegaConf.to_container(settings),
                "generated_init": int(init is not None),
                **({"amp_dtype": str(amp)} if amp else {}),
            },
            resume=resume is not None,
        )
        solid = ~fluid
    # Optional `rollout_extra.fields_writer_thread`: write each lead's fields in a
    # background thread (one write in flight), overlapping the compressed write
    # with the next step; the file's content is the same. Absent: inline writes.
    writer = pending = None
    if fields is not None and s.ec.get("fields_writer_thread"):
        writer = concurrent.futures.ThreadPoolExecutor(1)

    def write_fields(k: int, pred: np.ndarray) -> None:
        for i, name in enumerate(data.state_vars):
            f = pred[i]
            f[solid] = 0.0
            fields[name][k] = f

    with on_gpu(cfg) as dev:
        model, _ = load_model(
            REPO / model_dir, dev, periodic_y=bool(settings.periodic_y)
        )
        red = Reducer(
            fluid, s.mean(traj), s.levels(traj), n, int(s.sc.blocks), dev, light
        )
        sred = None
        if stored is not None:
            sred = SpectraReducer(
                fluid,
                s.reference(traj)["k_c"],
                stored.block_mean.values,
                red.bounds,
                s.dy,
                n,
                dev,
            )
            sred.add(0, torch.from_numpy(window[-1]).to(dev))
        abs_sums = np.full((n, 2), np.nan) if relabs is not None else None
        c = window.shape[1]
        state = torch.from_numpy(window).reshape(1, hist * c, *window.shape[2:]).to(dev)
        seconds: list[float] = []
        if resume is not None:
            state = resume["state"].to(dev)
            red.load_state(resume["reducer"])
            seconds = list(resume["seconds"])
            if sred is not None:
                sred.load_state(resume["spectra"])
            if abs_sums is not None:
                abs_sums = resume["abs_sums"]
        geom = data.geometry_for(traj).unsqueeze(0).to(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        with torch.no_grad():
            for k, fr in enumerate(reader, start=k0):
                torch.cuda.synchronize(dev)
                tic = time.perf_counter()
                with torch.autocast(
                    dev.type, dtype=amp_dtype, enabled=amp_dtype is not None
                ):
                    step = model(state, params[start + k].unsqueeze(0).to(dev), geom)
                if amp_dtype is not None:
                    step = step.float()
                torch.cuda.synchronize(dev)
                seconds.append(time.perf_counter() - tic)
                forced = step if inlet is None else inlet(step, start + k + 1)
                red.add(
                    k,
                    (step if inlet_input else forced)[0],
                    torch.from_numpy(fr).to(dev),
                )
                if sred is not None:
                    sred.add(k + 1, (step if inlet_input else forced)[0])
                if abs_sums is not None:
                    p = (
                        (step if inlet_input else forced)[0]
                        .float()[:, red.fmask]
                        .double()
                    )
                    u = torch.from_numpy(fr).to(dev)[:, red.fmask].double()
                    abs_sums[k] = [float((p - u).abs().sum()), float(u.abs().sum())]
                    del p, u
                if fields is not None:
                    pred = (step if inlet_input else forced)[0].float().cpu().numpy()
                    if writer is None:
                        write_fields(k, pred)
                    else:
                        if pending is not None:
                            pending.result()
                        pending = writer.submit(write_fields, k, pred)
                state = (
                    forced if hist == 1 else torch.cat([state[:, c:], forced], dim=1)
                )
                if (k + 1) % CHECKPOINT_EVERY == 0 and k + 1 < n:
                    if fields is not None:
                        if pending is not None:
                            pending.result()
                        fields.sync()
                    out.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "k": k + 1,
                            "state": state.cpu(),
                            "reducer": red.state(),
                            "seconds": seconds,
                            **({"spectra": sred.state()} if sred is not None else {}),
                            **(
                                {"abs_sums": abs_sums.copy()}
                                if abs_sums is not None
                                else {}
                            ),
                        },
                        ckpt.with_suffix(".tmp"),
                        pickle_protocol=4,
                    )  # the planes pass 4 GiB on long Paris runs
                    ckpt.with_suffix(".tmp").replace(ckpt)
        peak = torch.cuda.max_memory_allocated(dev) / 2**30
        del model, state, red.f, red.fmask, red.mean, red.fped
        if sred is not None:
            del sred.f, sred.ok, sred.block_mean, sred.scale
    attrs = {
        "traj": traj,
        "start": start,
        "source": source,
        "model_dir": model_dir,
        "seconds_per_step": (
            float(np.mean(seconds[1:])) if len(seconds) > 1 else float(seconds[0])
        ),
        "peak_gib": peak,
        "settings": json.dumps(OmegaConf.to_container(settings)),
        "generated_init": int(init is not None),
    }
    if resume is not None:
        attrs["resumed_from_lead"] = k0
    if amp_dtype is not None:
        attrs["amp_dtype"] = str(amp)
    if fields is not None:
        if writer is not None:
            if pending is not None:
                pending.result()
            writer.shutdown()
        fields.setncattr("seconds_per_step", attrs["seconds_per_step"])
        fields.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    if sred is not None:  # the rerun against the stored run: max |difference|
        for c_ in ("rmse", "acc", "fe"):
            attrs[f"check_max_abs_diff_{c_}"] = float(
                np.max(np.abs(red.curves[c_] - stored[c_].values))
            )
        attrs["check_max_abs_diff_block_mean"] = float(
            np.max(np.abs(red.block_mean - stored.block_mean.values))
        )
        attrs["check_max_abs_block_mean"] = float(
            np.max(np.abs(stored.block_mean.values))
        )
        attrs["tke_block_mean"] = "stored"
        attrs["check_settings_equal"] = int(
            json.loads(attrs["settings"]) == json.loads(stored.attrs["settings"])
        )
        sred.dataset(attrs).to_netcdf(out)
    elif abs_sums is not None:  # the rerun against the stored run
        attrs["check_max_abs_diff_rmse"] = float(
            np.max(np.abs(red.curves["rmse"] - stored_rmse))
        )
        attrs["check_max_abs_stored_rmse"] = float(np.max(np.abs(stored_rmse)))
        attrs["check_settings_equal"] = int(
            json.loads(attrs["settings"]) == json.loads(stored_settings)
        )
        ds = red.dataset(attrs)
        ds["abs_err"] = ("lead", abs_sums[:, 0])
        ds["abs_ref"] = ("lead", abs_sums[:, 1])
        ds["rel_abs"] = ("lead", 100 * abs_sums[:, 0] / abs_sums[:, 1])
        ds.to_netcdf(out)
    else:
        red.dataset(attrs).to_netcdf(out)
    ckpt.unlink(missing_ok=True)
    print(
        f"[{source}] {s.name} traj {traj} start {start}: {n} steps, "
        f"{attrs['seconds_per_step']:.3f} s/step, final rmse {red.curves['rmse'][-1]:.3f}",
        flush=True,
    )


def persistence_unit(s: Setup, traj: int, start: int, n: int, source: str) -> None:
    """Persistence curves from `start` (CPU)."""
    import torch
    from eval_common import load_states

    out = s.path(source, traj)
    if out.exists():
        return
    fluid = s.fluid(traj)
    red = Reducer(
        fluid, s.mean(traj), s.levels(traj), n, 1, torch.device("cpu"), light=True
    )
    first = torch.from_numpy(load_states(s.data, traj, [start])[0])
    times = list(range(start + 1, start + 1 + n))
    for k, fr in enumerate(frames(s.data._state_files[traj], s.data.state_vars, times)):
        red.add(k, first, torch.from_numpy(fr))
    out.parent.mkdir(parents=True, exist_ok=True)
    red.dataset({"traj": traj, "start": start, "source": source}).to_netcdf(out)


def stage_long(cfg: DictConfig, s: Setup) -> None:
    for label, model_dir in s.sc.models.items():
        for traj in s.trajs:
            rollout_unit(cfg, s, str(label), str(model_dir), traj)


def stage_starts(cfg: DictConfig) -> None:
    st = cfg.rollout_extra.starts
    s = Setup(cfg, str(st.setup))
    n = int(st.max_steps)
    for start in st.frames:
        for traj in s.trajs:
            persistence_unit(s, traj, int(start), n, f"starts/{PERSISTENCE}_{start}")
            for label in st.models:
                rollout_unit(
                    cfg,
                    s,
                    f"starts/{label}_{start}",
                    str(s.sc.models[label]),
                    traj,
                    start=int(start),
                    n=n,
                    light=True,
                )


def stage_ablation(cfg: DictConfig) -> None:
    ab = cfg.rollout_extra.ablation
    s = Setup(cfg, str(ab.setup))
    for label, v in ab.variants.items():
        own = {
            k: OmegaConf.to_container(v[k]) if isinstance(v[k], DictConfig) else v[k]
            for k in v
            if k != "model"
        }
        for traj in s.trajs:
            rollout_unit(
                cfg,
                s,
                f"ablation/{label}",
                str(s.sc.models[v.model]),
                traj,
                overrides=own,
            )


def inlet_variants(cfg: DictConfig) -> dict[str, tuple[str, dict]]:
    """label -> (model, inlet_turbulence overrides) of the fairness matrix:
    every model under every mode, plus each model's default mode with a fresh
    realisation (`fresh_seed`)."""
    ic = cfg.rollout_extra.inlet
    s_dirs = cfg.rollout_extra.setups[ic.setup].models
    out: dict[str, tuple[str, dict]] = {}
    for m in ic.models:
        for mode, over in ic.modes.items():
            out[f"inlet/{m}/{mode}"] = (str(m), dict(OmegaConf.to_container(over)))
        if ic.get("fresh_seed") is not None:
            default = run_settings(cfg.rollout_extra, str(s_dirs[m])).inlet_turbulence
            out[f"inlet/{m}/{default.mode}-seed{ic.fresh_seed}"] = (
                str(m),
                {
                    "enabled": True,
                    "mode": str(default.mode),
                    "seed": int(ic.fresh_seed),
                },
            )
    return out


def stage_inlet(cfg: DictConfig) -> None:
    ic = cfg.rollout_extra.inlet
    s = Setup(cfg, str(ic.setup))
    for label, (model, over) in inlet_variants(cfg).items():
        for traj in s.trajs:
            rollout_unit(
                cfg,
                s,
                label,
                str(s.sc.models[model]),
                traj,
                overrides={"inlet_turbulence": over},
                n=int(ic.max_steps),
                light=True,
            )


def generated_init(cfg: DictConfig, s: Setup, traj: int, draw: int) -> np.ndarray:
    """A generator sample at the start frame (cached in bulk_dir)."""
    import torch
    from eval_common import generator_samples, load_latent_generator, open_dataset

    g = cfg.rollout_extra.generated
    path = s.bulk / "generated_init" / f"traj_{traj:02d}_draw_{draw}.npy"
    if path.exists():
        return np.load(path)
    from compute_ae import set_decode_mode

    model, train_cfg = load_latent_generator(REPO / g.generator, torch.device("cpu"))
    set_decode_mode(model, cfg.generator.get("decode_spatial_mode"))  # as compute_fm.py
    data = open_dataset(train_cfg, s.data_dir, cfg.split)
    steps = int(g.num_steps or train_cfg.generator.sampling.num_steps)
    hist = data.params_hist_for(traj, s.start)[None]
    seed = int(cfg.seed) * 1000 + 100 * traj + draw
    with on_gpu(cfg) as dev:
        model.to(dev)
        sample = generator_samples(model, hist, data, traj, seed, steps, 1, dev)[0]
        model.to("cpu")
    sample = (sample * s.fluid(traj)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, sample)
    return sample


def stage_generated(cfg: DictConfig) -> None:
    g = cfg.rollout_extra.generated
    for name, draws in g.draws.items():
        s = Setup(cfg, str(name))
        trajs = g.trajectories.get(name)
        trajs = s.trajs if trajs is None else [int(t) for t in trajs]
        model_dir = str(s.sc.models[g.stepper])
        for traj in trajs:
            for d in range(int(draws)):
                if s.path(f"generated/{g.stepper}_draw{d}", traj).exists():
                    continue
                init = generated_init(cfg, s, traj, d)
                rollout_unit(
                    cfg, s, f"generated/{g.stepper}_draw{d}", model_dir, traj, init=init
                )


# uDALES' cold start (u-dales/src/modstartup.f90): without lwarmstart/lstratstart
# (l. 1075) u, v come from prof.inp and w = 0 (l. 1141-1158); with lrandomize
# (default .true., modglobal.f90:237) randomnize() (l. 1199-1210, 2360-2406) adds
# (ran - 0.5) * 2 * randu to um, vm, wm on every level kb..krand (krand default
# huge -> ke) and every rank's local i, j, ran from the LCG
# ir = mod(ir * 8121 + 28411, 134456) seeded with irandom (default 43,
# modstartup.f90:42-44) and carried on across levels and fields; rank r first
# skips r * imax * jmax draws and afterwards the rest, so a level is one global
# sequence over the ranks' x slabs (nprocx = ncpu, nprocy = 1:
# pyudales/utils/ncpu_utils.py). The driver-inlet runs write zero u, v profiles
# to prof.inp (pyudales/utils/inlet_turbulence_utils.py:649,
# _write_initial_condition_files): the interior starts at rest.
UDALES_IRANDOM, UDALES_RANDU = 43, 0.01


def cold_init(s: Setup, traj: int) -> np.ndarray:
    """uDALES' own initial field of `traj` (the state its spin-up starts from),
    centred like the stored states (pyudales grid_utils.interpolate_grid) and
    with solid cells 0 (cached in bulk_dir/<setup>/cold_init/traj_XX.npy)."""
    from pyudales.utils.grid_utils import interpolate_grid

    path = s.bulk / "cold_init" / f"traj_{traj:02d}.npy"
    if path.exists():
        return np.load(path)
    run_cfg = OmegaConf.load(pathlib.Path(s.data_dir) / "config.yaml")
    fm = run_cfg.model.forward_model
    turb = fm.get("inlet_turbulence")
    if not (turb and turb.get("enabled")):
        raise ValueError(
            f"{s.data_dir}: cold start implemented for the driver-inlet runs only"
        )
    # The namoptions template the runs started from: the model's case_dir, or the
    # per-geometry template of the older training-data pipeline (the UrbanTALES
    # corpus: training_data.geometry.udales_case_dir, staged in place of case_dir,
    # scripts/neural_surrogate/generate_random_geometries_training_data.py:1157-1160
    # at 5e8cdfd); examples/udales/<case> moved to geometries/ in db5ed3c.
    template = (
        OmegaConf.select(run_cfg, "training_data.geometry.udales_case_dir")
        or fm.case_dir
    )
    moved = {
        "examples/udales/realistic": "geometries/urbantales/realistic",
        "examples/udales/xie_and_castro": "geometries/xie_and_castro",
    }
    namoptions = sorted(
        (REPO / moved.get(str(template), str(template))).glob("namoptions.*")
    )
    if not namoptions:
        raise ValueError(f"{s.data_dir}: no namoptions template found for {template}")
    for f in namoptions:
        if any(k in f.read_text() for k in ("irandom", "randu", "lrandomize", "krand")):
            raise ValueError(f"{f} overrides uDALES' random initial condition")
    if fm.get("random_initial_condition_args"):
        raise ValueError(f"{s.data_dir}: runs set random_initial_condition_args")
    irandom = UDALES_IRANDOM
    if fm.get("per_member_irandom"):  # as pyudales/forward_model.py:922-928
        from pyudales.forward_model import IRANDOM_MODULUS

        from pyurbanair.utils.digital_filter import derive_seed

        irandom = derive_seed(str(fm.experiment_name)) % IRANDOM_MODULUS
    fluid = s.fluid(traj)
    nz, ny, nx = fluid.shape
    ncpu = int(fm.ncpu)
    if nx % ncpu:  # pyudales/utils/ncpu_utils.py requires itot % nprocx == 0
        raise ValueError(
            f"{s.data_dir} traj {traj}: nx={nx} not divisible by ncpu={ncpu}"
        )
    imax = nx // ncpu
    ir, imm, ia, ic = irandom, 134456, 8121, 28411
    staggered = np.zeros((3, nz, ny, nx), np.float64)  # um, vm, wm on their own faces
    for c in range(3):
        for k in range(nz):
            for r in range(ncpu):
                block = np.empty((ny, imax), np.float32)
                flat = block.reshape(-1)
                for m in range(flat.size):  # j outer, i inner, as randomnize
                    ir = (ir * ia + ic) % imm
                    flat[m] = np.float32(ir) / np.float32(imm)
                staggered[c, k, :, r * imax : (r + 1) * imax] = (
                    block - np.float32(0.5)
                ) * np.float32(2.0 * UDALES_RANDU)
    with xr.open_dataset(s.data._state_files[traj]) as tr:
        zt, yt, xt = (tr[d].values for d in ("zt", "yt", "xt"))
    dz, dy, dx = zt[1] - zt[0], yt[1] - yt[0], xt[1] - xt[0]
    zm, ym, xm = zt - dz / 2, yt - dy / 2, xt - dx / 2
    raw = xr.Dataset(
        {
            "u": (("time", "zt", "yt", "xm"), staggered[None, 0]),
            "v": (("time", "zt", "ym", "xt"), staggered[None, 1]),
            "w": (("time", "zm", "yt", "xt"), staggered[None, 2]),
        },
        coords={
            "time": [0.0],
            "zt": zt,
            "yt": yt,
            "xt": xt,
            "zm": zm,
            "ym": ym,
            "xm": xm,
        },
    )
    centred = interpolate_grid(raw).isel(time=0)
    state = np.stack(
        [centred[v].transpose("zt", "yt", "xt").values for v in s.data.state_vars]
    )
    state = (state * fluid).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, state)
    return state


def stage_cold(cfg: DictConfig) -> None:
    cc = cfg.rollout_extra.cold
    for name, trajs in cc.trajectories.items():
        s = Setup(cfg, str(name))
        trajs = s.trajs if trajs is None else [int(t) for t in trajs]
        for stepper in cc.steppers:
            model_dir = str(s.sc.models[stepper])
            for traj in trajs:
                if s.path(f"cold/{stepper}", traj).exists():
                    continue
                rollout_unit(
                    cfg, s, f"cold/{stepper}", model_dir, traj, init=cold_init(s, traj)
                )


def truth_spectra_unit(cfg: DictConfig, s: Setup, traj: int) -> None:
    """uDALES' SpectraReducer over the start frame and leads 1..n, the TKE about
    its own block means (a first pass over the frames, as Reducer's block_mean)."""
    import torch
    from eval_common import load_states

    out = s.bulk / "truth" / f"traj_{traj:02d}_spectra.nc"
    if out.exists():
        return
    ref = s.reference(traj)
    start, n = int(ref["start"]), int(ref["n"])
    fluid = s.fluid(traj)
    path, sv = s.data._state_files[traj], s.data.state_vars
    times = list(range(start + 1, start + 1 + n))
    bounds = block_bounds(n, int(s.sc.blocks))
    with on_gpu(cfg) as dev:
        block_mean = np.zeros((len(bounds), 3, *fluid.shape), np.float32)
        total = torch.zeros((3, *fluid.shape), dtype=torch.float64, device=dev)
        b = 0
        for k, fr in enumerate(frames(path, sv, times)):
            total += torch.from_numpy(fr).to(dev).double()
            lo, hi = bounds[b]
            if k == hi - 1:
                block_mean[b] = (total / (hi - lo)).float().cpu().numpy()
                total.zero_()
                b += 1
        sred = SpectraReducer(fluid, ref["k_c"], block_mean, bounds, s.dy, n, dev)
        sred.add(0, torch.from_numpy(load_states(s.data, traj, [start])[0]).to(dev))
        for k, fr in enumerate(frames(path, sv, times)):
            sred.add(k + 1, torch.from_numpy(fr).to(dev))
        del sred.f, sred.ok, sred.block_mean, sred.scale, total
    out.parent.mkdir(parents=True, exist_ok=True)
    sred.dataset(
        {
            "traj": traj,
            "start": start,
            "source": TRUTH,
            "tke_block_mean": "own (first pass)",
        }
    ).to_netcdf(out)
    print(
        f"[spectra] {s.name} truth traj {traj}: {n} leads, {sred.n_lines} lines",
        flush=True,
    )


def stage_spectra(cfg: DictConfig) -> None:
    """traj_XX_spectra.nc of every `spectra.sources` source (`truth`: uDALES)
    that has a stored traj_XX.nc: the stored rollout run again (its model_dir,
    settings, start and length; generated / cold starts from the cached
    generated_init / cold_init .npy)."""
    for name, sources in cfg.rollout_extra.spectra.sources.items():
        s = Setup(cfg, str(name))
        for source in sources:
            source = str(source)
            for traj in s.trajs:
                if source == "truth":
                    truth_spectra_unit(cfg, s, traj)
                    continue
                p = s.path(source, traj)
                if not p.exists():
                    print(
                        f"[spectra] {name} {source} traj {traj}: no stored {p.name}, skipped",
                        flush=True,
                    )
                    continue
                if p.with_name(f"{p.stem}_spectra.nc").exists():
                    continue
                with xr.open_dataset(p) as ds:
                    full = "block_mean" in ds
                if not full:
                    raise ValueError(f"{p}: no block_mean")
                rerun_stored(cfg, s, source, traj, spectra=True)


def rerun_stored(
    cfg: DictConfig, s: Setup, source: str, traj: int, **kwargs: Any
) -> None:
    """The stored s.path(source) rollout of `traj` run again (rollout_unit with
    `kwargs`): its model_dir, settings, start and length; generated / cold
    starts from the cached generated_init / cold_init .npy, never regenerated."""
    import re

    p = s.path(source, traj)
    with xr.open_dataset(p) as ds:
        a, n = dict(ds.attrs), ds.sizes["lead"]
    if a.get("amp_dtype") != s.ec.get("amp_dtype"):
        raise ValueError(f"{p}: amp_dtype differs from rollout_extra.amp_dtype")
    init = None
    if source.startswith(("generated/", "cold/")):
        draw = re.search(r"_draw(\d+)$", source)
        cache = (
            s.bulk / "generated_init" / f"traj_{traj:02d}_draw_{draw.group(1)}.npy"
            if source.startswith("generated/") and draw
            else s.bulk / "cold_init" / f"traj_{traj:02d}.npy"
        )
        init = np.load(cache)
    if bool(a.get("generated_init", 0)) != (init is not None):
        raise ValueError(
            f"{p}: generated_init={a.get('generated_init')} but source {source}"
        )
    rollout_unit(
        cfg,
        s,
        source,
        str(a["model_dir"]),
        traj,
        overrides=json.loads(a["settings"]),
        start=int(a["start"]),
        n=int(n),
        init=init,
        **kwargs,
    )


def stage_relabs(cfg: DictConfig) -> None:
    """<relabs.dir>/<setup>/<source>/traj_XX_relabs.nc of every `relabs.sources`
    source with a stored traj_XX.nc: the stored rollout run again (rerun_stored)
    with the per-lead relative absolute error sums (rollout_unit `relabs`)."""
    rc = cfg.rollout_extra.relabs
    for name, sources in rc.sources.items():
        s = Setup(cfg, str(name))
        for source in map(str, sources):
            for traj in s.trajs:
                out = (
                    pathlib.Path(str(rc.dir))
                    / name
                    / source.replace("/", "__")
                    / f"traj_{traj:02d}_relabs.nc"
                )
                rerun_stored(cfg, s, source, traj, relabs=out)


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------


def _time_steps(
    model: Any, state: Any, params: Any, geom: Any, warmup: int, repeats: int
) -> dict:
    import torch

    with torch.no_grad():
        for _ in range(warmup):
            model(state, params, geom)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        times = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            tic = time.perf_counter()
            model(state, params, geom)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - tic)
        peak = torch.cuda.max_memory_allocated()
    return {
        "seconds_per_step": float(np.median(times)),
        "times_s": times,
        "peak_gib": peak / 2**30,
        "peak_above_inputs_gib": (peak - base) / 2**30,
    }


@contextlib.contextmanager
def split_timer(model: Any) -> Iterator[dict]:
    """Patch tadpole_stepper's encode_spatial / decode_spatial and the latent
    subnetwork with CUDA-synchronised timers; yields the accumulated seconds."""
    import torch
    from neural_surrogates.architectures import tadpole_stepper as ts

    acc = {"encoder": 0.0, "stepper": 0.0, "decoder": 0.0}

    def timed(fn: Any, key: str) -> Any:
        def wrapper(*a: Any, **kw: Any) -> Any:
            torch.cuda.synchronize()
            tic = time.perf_counter()
            out = fn(*a, **kw)
            torch.cuda.synchronize()
            acc[key] += time.perf_counter() - tic
            return out

        return wrapper

    enc, dec = ts.encode_spatial, ts.decode_spatial
    sub = model.dft.subnetwork
    fwd = sub.forward
    ts.encode_spatial, ts.decode_spatial = timed(enc, "encoder"), timed(dec, "decoder")
    sub.forward = timed(fwd, "stepper")
    try:
        yield acc
    finally:
        ts.encode_spatial, ts.decode_spatial = enc, dec
        del sub.forward


def other_gpu_processes() -> list[str]:
    """Other CUDA compute processes on the GPU (they may share it during the
    timing), from nvidia-smi; empty if it cannot be queried."""
    import os
    import subprocess

    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return []
    out = []
    for pid in q:
        if pid.strip() and int(pid) != os.getpid():
            try:
                out.append(
                    pathlib.Path(f"/proc/{pid}/cmdline")
                    .read_text()
                    .replace("\0", " ")[:160]
                )
            except OSError:
                out.append(pid)
    return out


def stage_cost(cfg: DictConfig) -> None:
    """Seconds per step and peak memory per model and domain."""
    import gc

    import torch
    from eval_common import load_model, load_states

    cc = cfg.rollout_extra.cost
    out = REPO / cfg.results_dir / "rollout_extra" / "cost_raw.json"
    results = json.loads(out.read_text()) if out.exists() else {}
    bar = Setup(cfg, "barcelona")
    tile_state = load_states(bar.data, 0, [bar.start - 1, bar.start])  # (2, 3, ...)
    tile_fluid = bar.fluid(0)
    params = bar.data._params[0][bar.start].unsqueeze(0)
    jobs = []
    for name in cfg.rollout_extra.setups:
        s = Setup(cfg, str(name))
        sizes = [int(np.prod(s.fluid(t).shape)) for t in s.trajs]
        traj = s.trajs[int(np.argmax(sizes))]
        st = load_states(s.data, traj, [s.start - 1, s.start])
        extra = (cc.get("extra") or {}).get(str(name)) or {}
        for label, model_dir in {**s.sc.models, **extra}.items():
            jobs.append(
                (
                    f"{name}/{label}",
                    str(model_dir),
                    st,
                    s.fluid(traj),
                    s.data._params[traj][s.start].unsqueeze(0),
                    f"{name} largest",
                )
            )
    models = {
        str(lab): str(d) for lab, d in cfg.rollout_extra.setups.realistic.models.items()
    }
    for n_xy in cc.sizes_xy:
        shape = (tile_fluid.shape[0], int(n_xy), int(n_xy))
        reps = [int(np.ceil(a / b)) for a, b in zip(shape, tile_fluid.shape)]
        st = np.tile(tile_state, [1, 1] + reps)[..., : shape[0], : shape[1], : shape[2]]
        fl = np.tile(tile_fluid, reps)[: shape[0], : shape[1], : shape[2]]
        for label, model_dir in models.items():
            jobs.append(
                (f"tiled_{n_xy}/{label}", model_dir, st, fl, params, f"{n_xy}x{n_xy}")
            )
    failed: set[str] = set()
    for key, model_dir, st, fl, prm, domain in jobs:
        label = key.split("/", 1)[1]
        if key in results:
            if results[key].get("status") != "ok" and key.startswith("tiled"):
                failed.add(label)
            continue
        if key.startswith("tiled") and label in failed:
            results[key] = {
                "status": "skipped (a smaller domain ran out of memory)",
                "grid": list(fl.shape),
                "domain": domain,
            }
            continue
        settings = run_settings(cfg.rollout_extra, model_dir)
        train_cfg = OmegaConf.load(REPO / model_dir / "config.yaml")
        hist = int(train_cfg.dataset.get("num_history_steps") or 1)
        entry: dict[str, Any] = {
            "grid": list(fl.shape),
            "cells": int(fl.size),
            "fluid_cells": int(fl.sum()),
            "domain": domain,
            "model_dir": model_dir,
            "history": hist,
        }
        with on_gpu(cfg) as dev:
            model, _ = load_model(
                REPO / model_dir, dev, periodic_y=bool(settings.periodic_y)
            )
            torch.cuda.synchronize()
            entry["weights_gib"] = torch.cuda.memory_allocated() / 2**30
            entry["n_parameters"] = int(sum(p.numel() for p in model.parameters()))
            x = (
                torch.from_numpy(np.ascontiguousarray(st[-hist:]))
                .reshape(1, hist * 3, *fl.shape)
                .to(dev)
            )
            geom = torch.from_numpy(fl.astype(np.float32))[None].to(dev)
            p = prm.to(dev)
            try:
                entry |= _time_steps(model, x, p, geom, int(cc.warmup), int(cc.repeats))
                entry["status"] = "ok"
                if type(model).__name__ == "TadpoleTimeStepper":
                    with split_timer(model) as acc, torch.no_grad():
                        for _ in range(int(cc.repeats)):
                            model(x, p, geom)
                    entry["split_s"] = {k: v / int(cc.repeats) for k, v in acc.items()}
            except torch.OutOfMemoryError:
                entry["status"] = "out of memory"
                failed.add(label)
            entry["device"] = torch.cuda.get_device_name(dev)
            entry["other_gpu_processes"] = other_gpu_processes()
            del model, x, geom
            gc.collect()
        results[key] = entry
        print(
            f"[cost] {key}: {entry.get('status')} {entry.get('seconds_per_step', float('nan')):.3f} s/step "
            f"peak {entry.get('peak_gib', float('nan')):.2f} GiB",
            flush=True,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2))
    out.write_text(json.dumps(results, indent=2))


# ---------------------------------------------------------------------------
# Summary (CPU)
# ---------------------------------------------------------------------------


def load_unit(s: Setup, source: str, traj: int) -> xr.Dataset | None:
    p = s.path(source, traj)
    return xr.load_dataset(p) if p.exists() else None


def late_and_floor(s: Setup) -> tuple[list[int], list[int]]:
    b, late = int(s.sc.blocks), int(s.sc.late_blocks)
    return list(range(b - late, b)), list(range(late))


class TrajSummary:
    """The truth's late-window statistics of one trajectory, to score sources."""

    def __init__(self, s: Setup, traj: int) -> None:
        self.s, self.traj = s, traj
        self.ref = s.reference(traj)
        self.u = float(self.ref["U_in"])  # velocity scale: mean inflow speed
        self.fluid = s.fluid(traj)
        self.late_blocks, self.floor_blocks = late_and_floor(s)
        self.truth = load_unit(s, TRUTH, traj)
        bounds = block_bounds(int(self.ref["n"]), int(s.sc.blocks))
        self.late = slice(
            bounds[self.late_blocks[0]][0], bounds[self.late_blocks[-1]][1]
        )
        self.early = slice(
            bounds[self.floor_blocks[0]][0], bounds[self.floor_blocks[-1]][1]
        )
        self.rng = np.random.default_rng(traj)
        self.ref_stats = self.stats(self.truth, self.late_blocks, self.late)

    def stats(self, ds: xr.Dataset, blocks: list[int], window: slice) -> dict:
        mean, cov = combine_blocks(
            ds.block_mean.values[blocks],
            ds.block_cov.values[blocks],
            ds.block_count.values[blocks],
        )
        planes = ds.planes.values[window]  # (T, 3, level, y, x)
        speed = np.sqrt((planes[:, :, 0] ** 2).sum(1))
        kc = planes[:, :, 1]  # (T, 3, y, x)
        fl2 = self.fluid[self.s.levels(self.traj)[1]]
        k, eu = window_spectrum(kc[:, 0], fl2, self.s.dy)
        _, ew = window_spectrum(kc[:, 2], fl2, self.s.dy)
        prime = kc - kc.mean(axis=0, keepdims=True, dtype=np.float64)
        return {
            "mean": mean,
            "cov": cov,
            "maps": pedestrian_maps(speed),
            "speed": speed,
            "k": k,
            "spec_u": eu,
            "spec_w": ew,
            "prime": prime,
        }

    def draws(
        self, n_t: int, ny: int, nx: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.traj)
        return (
            rng.integers(n_t, size=W2_DRAWS),
            rng.integers(ny, size=W2_DRAWS),
            rng.integers(nx, size=W2_DRAWS),
        )

    def score(self, st: dict) -> dict[str, float]:
        from evaluation.turbulence import band_energy_ratio

        r = self.ref_stats
        out = statistic_errors(
            (st["mean"], st["cov"]), (r["mean"], r["cov"]), self.fluid, self.u
        )
        ped = self.fluid[self.s.levels(self.traj)[0]]
        out |= map_errors(st["maps"], r["maps"], ped, self.u)
        cyc = st["k"] / (2 * np.pi)
        for var in ("u", "w"):
            for band, v in band_energy_ratio(
                cyc, st[f"spec_{var}"], r[f"spec_{var}"], self.s.dy
            ).items():
                out[f"spectra_db_{var}_{band}"] = float(v)
        n_t = min(len(st["prime"]), len(r["prime"]))
        t, y, x = self.draws(n_t, *st["prime"].shape[-2:])
        for c, var in ((0, "u"), (2, "w")):
            out[f"w2_{var}"] = wasserstein(
                r["prime"][t, c, y, x] / self.u, st["prime"][t, c, y, x] / self.u
            )
        pf = np.flatnonzero(ped.ravel())
        cells = pf[
            np.random.default_rng(self.traj + 1).integers(len(pf), size=W2_DRAWS)
        ]
        out["w2_ped"] = wasserstein(
            r["speed"].reshape(len(r["speed"]), -1)[t, cells] / self.u,
            st["speed"].reshape(len(st["speed"]), -1)[t, cells] / self.u,
        )
        return out

    def curves(self, ds: xr.Dataset) -> dict[str, np.ndarray]:
        tr = self.truth
        return {
            "rmse": 100 * ds.rmse.values / self.u,  # nRMSE (% of U_in)
            "rmse_ped": 100 * ds.rmse_ped.values / self.u,
            "acc": ds.acc.values,
            "ke_ratio": ds.ke.values / tr.ke.values,
            "fe_ratio": ds.fe.values / tr.fe.values,
            "max_speed_ratio": ds.max_speed.values / tr.max_speed.values,
        }


def profile_set(st: dict, fluid: np.ndarray, u: float) -> dict[str, np.ndarray]:
    m, c = st["mean"], st["cov"]
    return {
        "mean_u": level_profile(m[0], fluid) / u,
        "tke": level_profile(0.5 * (c[0] + c[1] + c[2]), fluid) / u**2,
        "uw": level_profile(-c[4], fluid) / u**2,
    }


KH_EDGES = np.geomspace(2 * np.pi / 1024.0, np.pi / 4.0 * 1.0001, 25)  # κ (rad/m) bins
SPEED_EDGES = np.linspace(0.0, 1.5, 61)  # |u| / U_in
PRIME_EDGES = np.linspace(-1.0, 1.0, 61)  # u' / U_in


def summarize_sources(
    s: Setup, sources: dict[str, str], extra_sources: Sequence[str] = ()
) -> tuple[dict, xr.Dataset, xr.Dataset]:
    """Scalars, curves and statistics (profiles, spectra, PDFs, maps) of the
    full-reduction `sources` (display name -> bulk source), plus the curve-only
    `extra_sources` (persistence, climatology), over s.trajs."""
    seen = seen_in_training(s.data_dir) if s.name == "realistic" else set()
    names = [TRUTH, *sources]
    per: dict[str, dict[str, list]] = {n: {} for n in [*sources, FLOOR]}
    curve_names = ("rmse", "rmse_ped", "acc", "ke_ratio", "fe_ratio", "max_speed_ratio")
    n_max = max(s.n_leads(t) for t in s.trajs)
    all_curves = {
        c: np.full((len(names) + len(extra_sources), len(s.trajs), n_max), np.nan)
        for c in curve_names
    }
    nz = max(s.fluid(t).shape[0] for t in s.trajs)
    prof = {
        p: np.full((len(names) + 1, len(s.trajs), nz), np.nan)
        for p in ("mean_u", "tke", "uw")
    }
    spec = {
        v: np.full((len(names) + 1, len(s.trajs), len(KH_EDGES) - 1), np.nan)
        for v in ("u", "w")
    }
    pdf_speed = np.zeros((len(names) + 1, len(SPEED_EDGES) - 1))
    pdf_u = np.zeros((len(names) + 1, len(PRIME_EDGES) - 1))
    pdf_w = np.zeros_like(pdf_u)
    maps_out: dict[str, Any] = {}
    geometries, stable = [], {n: [] for n in sources}
    map_traj = int(s.sc.get("map_trajectory", s.trajs[0]))
    for ti, traj in enumerate(s.trajs):
        ts = TrajSummary(s, traj)
        geometries.append(ts.ref["geometry"])
        fluid = ts.fluid
        ped = fluid[s.levels(traj)[0]]
        floor = ts.stats(ts.truth, ts.floor_blocks, ts.early)
        stats_by = {TRUTH: ts.ref_stats, FLOOR: floor}
        for c, v in ts.curves(ts.truth).items():
            all_curves[c][0, ti, : len(v)] = v
        for j, src in enumerate(extra_sources):
            ds = load_unit(s, src, traj)
            if ds is not None:
                for c, v in ts.curves(ds).items():
                    all_curves[c][len(names) + j, ti, : len(v)] = v
        for i, (name, src) in enumerate(sources.items(), start=1):
            ds = load_unit(s, src, traj)
            if ds is None:
                continue
            cur = ts.curves(ds)
            for c, v in cur.items():
                all_curves[c][i, ti, : len(v)] = v
            ok = is_stable(
                {"rmse": ds.rmse.values, "fe": ds.fe.values, "ke": ds.ke.values},
                {"fe": ts.truth.fe.values},
                ts.late,
            )
            stable[name].append(ok)
            sc = {
                "stable": float(ok),
                "finite": float(np.isfinite(ds.rmse.values).all()),
                "fe_ratio": float(np.mean(cur["fe_ratio"][ts.late])),
                "ke_ratio": float(np.mean(cur["ke_ratio"][ts.late])),
                "rmse_late": float(np.sqrt(np.mean(cur["rmse"][ts.late] ** 2))),
                "seconds_per_step": float(ds.attrs.get("seconds_per_step", np.nan)),
            }
            if np.isfinite(ds.block_mean.values).all():
                st = ts.stats(ds, ts.late_blocks, ts.late)
                stats_by[name] = st
                sc |= ts.score(st)
            for k, v in sc.items():
                per[name].setdefault(k, []).append(v)
        for k, v in ts.score(floor).items():
            per[FLOOR].setdefault(k, []).append(v)
        for i, name in enumerate([*names, FLOOR]):
            st = stats_by.get(name)
            if st is None:
                continue
            for p, v in profile_set(st, fluid, ts.u).items():
                prof[p][i, ti, : len(v)] = v
            for var in ("u", "w"):
                spec[var][i, ti] = sm.bin_spectrum(
                    st["k"], st[f"spec_{var}"] / ts.u**2, KH_EDGES
                )
            sp = st["speed"][:, ped] / ts.u
            pdf_speed[i] += np.histogram(sp, SPEED_EDGES)[0] / sp.size / len(s.trajs)
            fl2 = fluid[s.levels(traj)[1]]
            for arr, c in ((pdf_u, 0), (pdf_w, 2)):
                vals = st["prime"][:, c][:, fl2] / ts.u
                arr[i] += np.histogram(vals, PRIME_EDGES)[0] / vals.size / len(s.trajs)
        if traj == map_traj:
            shown = [n for n in [*names, FLOOR] if n in stats_by]
            maps_out = {
                "map_mean": (
                    ("map_source", "y", "x"),
                    np.stack([stats_by[n]["maps"][0] for n in shown]),
                ),
                "map_p95": (
                    ("map_source", "y", "x"),
                    np.stack([stats_by[n]["maps"][1] for n in shown]),
                ),
                "map_fluid": (("y", "x"), ped),
                "map_source": shown,
            }
            map_u = ts.u
    scalars: dict[str, Any] = {}
    for name, d in per.items():
        scalars[name] = {k: {"per_traj": v, **across(v)} for k, v in d.items()}
        if seen:
            is_seen = [g in seen for g in geometries]
            for group, flag in (("seen", True), ("unseen", False)):
                scalars[name][f"_{group}"] = {
                    k: across([x for x, g in zip(v, is_seen) if g == flag])
                    for k, v in d.items()
                }
    curves = xr.Dataset(
        {c: (("source", "traj", "lead"), v) for c, v in all_curves.items()},
        coords={
            "source": [*names, *extra_sources],
            "traj": s.trajs,
            "lead": np.arange(1, n_max + 1),
            "lead_time_s": ("lead", 5.0 * np.arange(1, n_max + 1)),
        },
    )
    stats = xr.Dataset(
        {f"profile_{p}": (("stat_source", "traj", "z"), v) for p, v in prof.items()}
        | {
            f"spectrum_{v}": (("stat_source", "traj", "kbin"), a)
            for v, a in spec.items()
        }
        | {
            "pdf_speed": (
                ("stat_source", "speed_bin"),
                pdf_speed / np.diff(SPEED_EDGES),
            ),
            "pdf_u": (("stat_source", "prime_bin"), pdf_u / np.diff(PRIME_EDGES)),
            "pdf_w": (("stat_source", "prime_bin"), pdf_w / np.diff(PRIME_EDGES)),
        },
        coords={
            "stat_source": [*names, FLOOR],
            "traj": s.trajs,
            "z": 4.0 * np.arange(nz) + 2.0,
            "kappa": ("kbin", np.sqrt(KH_EDGES[1:] * KH_EDGES[:-1])),
            "speed_centre": ("speed_bin", 0.5 * (SPEED_EDGES[1:] + SPEED_EDGES[:-1])),
            "prime_centre": ("prime_bin", 0.5 * (PRIME_EDGES[1:] + PRIME_EDGES[:-1])),
        },
    )
    if maps_out:
        stats = stats.assign(**{k: v for k, v in maps_out.items() if k != "map_source"})
        stats = stats.assign_coords(map_source=maps_out["map_source"])
        stats.attrs |= {"map_trajectory": map_traj, "map_U_in": map_u}
    meta = {
        "geometries": geometries,
        "seen": sorted(seen & set(geometries)),
        "trajectories": s.trajs,
        "late_leads": [ts.late.start + 1, ts.late.stop],
        "floor_leads": [ts.early.start + 1, ts.early.stop],
    }
    return {"scalars": scalars, "meta": meta}, curves, stats


def ae_ceiling(cfg: DictConfig, s: Setup, dataset: str) -> xr.DataArray | None:
    """(traj, lead) nRMSE (% of U_in) of the SCALES autoencoder's reconstruction of
    uDALES' frames (compute_ae.py's per-snapshot sums; NaN where a frame was
    not reconstructed)."""
    root = REPO / cfg.results_dir / str(cfg.rollout_extra.ablation.ae_results) / dataset
    if not root.exists():
        return None
    n_max = max(s.n_leads(t) for t in s.trajs)
    out = np.full((len(s.trajs), n_max), np.nan)
    for i, traj in enumerate(s.trajs):
        p = root / f"traj_{traj:02d}.nc"
        if not p.exists():
            continue
        with xr.open_dataset(p) as ds:
            idx = np.asarray(ds.attrs["time_indices"]).astype(int)
            sse = ds.snap_sse.sel(variable=list(COMPONENTS)).values.sum(1)
            cnt = ds.snap_count.sel(variable=list(COMPONENTS)).values.sum(1)
        rmse = 100 * np.sqrt(sse / cnt) / s.reference(traj)["U_in"]
        for t, r in zip(idx, rmse):
            lead = t - s.start
            if 1 <= lead <= n_max:
                out[i, lead - 1] = r
    return xr.DataArray(
        out,
        dims=("traj", "lead"),
        coords={"traj": s.trajs, "lead": np.arange(1, n_max + 1)},
    )


def stage_summarize(cfg: DictConfig) -> None:
    out = REPO / cfg.results_dir / "rollout_extra"
    ec = cfg.rollout_extra
    datasets = {"realistic": "urbantales", "barcelona": "barcelona"}
    for name in ec.setups:
        s = Setup(cfg, str(name))
        if not all(s.path(TRUTH, t).exists() for t in s.trajs):
            continue
        res, curves, stats = summarize_sources(
            s, {str(k): str(k) for k in s.sc.models}, (PERSISTENCE, CLIMATOLOGY)
        )
        ae = ae_ceiling(cfg, s, datasets[str(name)])
        if ae is not None:
            curves["ae_rmse"] = ae
        crossings = {}
        clim = curves.rmse.sel(source=CLIMATOLOGY).mean("traj").values
        for src in curves.source.values:
            if src in (TRUTH, CLIMATOLOGY):
                continue
            lead, cens = crossing_lead(
                curves.rmse.sel(source=src).mean("traj").values, clim
            )
            crossings[str(src)] = {"lead": lead, "time_s": 5.0 * lead, "censored": cens}
        res["crossing_climatology"] = crossings
        res["zero_shot"] = list(s.sc.get("zero_shot", []) or [])
        (out / str(name)).mkdir(parents=True, exist_ok=True)
        write_json(res, out / str(name) / "long.json")
        curves.to_netcdf(out / str(name) / "curves.nc")
        stats.to_netcdf(out / str(name) / "stats.nc")
        print(f"[summarize] {name}: long", flush=True)
    _summarize_cost(cfg, out)
    _summarize_inlet(cfg, out)
    _summarize_starts(cfg, out)
    _summarize_ablation(cfg, out)
    _summarize_generated(cfg, out)
    _summarize_start_states(cfg, out)


def _summarize_starts(cfg: DictConfig, out: pathlib.Path) -> None:
    st = cfg.rollout_extra.starts
    s = Setup(cfg, str(st.setup))
    n = int(st.max_steps)
    if not s.path(f"starts/{st.models[0]}_{st.frames[0]}", s.trajs[0]).exists():
        return
    sources = [*st.models, PERSISTENCE, CLIMATOLOGY]
    rmse = np.full((len(sources), len(st.frames), len(s.trajs), n), np.nan)
    acc = np.full_like(rmse, np.nan)
    for si, start in enumerate(st.frames):
        for ti, traj in enumerate(s.trajs):
            u = s.reference(traj)["U_in"]
            for mi, src in enumerate(sources):
                if src == CLIMATOLOGY:
                    ds = load_unit(s, CLIMATOLOGY, traj)
                    if ds is None:
                        continue
                    lo = int(start) - s.start
                    part = slice(lo, min(lo + n, ds.sizes["lead"]))
                    m = part.stop - part.start
                    rmse[mi, si, ti, :m] = 100 * ds.rmse.values[part] / u
                    acc[mi, si, ti, :m] = ds.acc.values[part]
                    continue
                ds = load_unit(s, f"starts/{src}_{start}", traj)
                if ds is not None:
                    rmse[mi, si, ti] = 100 * ds.rmse.values / u
                    acc[mi, si, ti] = ds.acc.values
    if np.isnan(rmse[: len(st.models)]).all():
        return
    ds = xr.Dataset(
        {
            "rmse": (("source", "start", "traj", "lead"), rmse),
            "acc": (("source", "start", "traj", "lead"), acc),
        },
        coords={
            "source": sources,
            "start": list(st.frames),
            "traj": s.trajs,
            "lead": np.arange(1, n + 1),
        },
    )
    res: dict[str, Any] = {}
    clim = ds.rmse.sel(source=CLIMATOLOGY)
    for src in st.models:
        r = ds.rmse.sel(source=src)
        # spread of the window-RMS error across start frames (per trajectory)
        # and across trajectories (per start frame)
        wr = np.sqrt((r**2).mean("lead"))
        cross = [
            [
                crossing_lead(r.values[a, b], clim.values[a, b])
                for b in range(len(s.trajs))
            ]
            for a in range(len(st.frames))
        ]
        lead_c = np.array([[c[0] for c in row] for row in cross], dtype=float)
        cens = np.array([[c[1] for c in row] for row in cross])
        res[str(src)] = {
            "window_rmse": across(wr.values.ravel()),
            "std_across_starts": float(wr.std("start").mean()),
            "std_across_trajs": float(wr.std("traj").mean()),
            "crossing_lead": across(lead_c.ravel()),
            "crossing_censored_fraction": float(cens.mean()),
            "crossing_lead_pooled": crossing_lead(
                r.mean(("start", "traj")).values, clim.mean(("start", "traj")).values
            )[0],
        }
    pooled = {}
    for src in sources:
        r = ds.rmse.sel(source=src)
        pooled[str(src)] = {
            f"nrmse_{5 * k}s": across(r.sel(lead=k).values.ravel()) for k in (5, 10)
        }
    pooled["_notes"] = (
        f"nRMSE (% of U_in) at 25 s and 50 s lead, pooled over {ds.sizes['traj']} trajectories x "
        f"start frames {list(st.frames)}; std = population std over the pooled pairs"
    )
    write_json(pooled, out / "start_frames.json")
    write_json(res, out / "starts.json")
    ds.to_netcdf(out / "starts.nc")
    print("[summarize] starts", flush=True)


def paired_p(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided paired t-test p-value of per-trajectory values (NaN pairs dropped)."""
    from scipy.stats import ttest_rel

    x, y = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.allclose(x[ok], y[ok]):
        return float("nan")
    return float(ttest_rel(x[ok], y[ok]).pvalue)


def ranking(values: dict[str, Sequence[float]]) -> list[dict]:
    """Models sorted by their mean (lower first), each with the paired p-value
    against the next one."""
    order = sorted(values, key=lambda m: np.nanmean(values[m]))
    return [
        {
            "model": m,
            "mean": float(np.nanmean(values[m])),
            "p_vs_next": (
                paired_p(values[m], values[order[i + 1]])
                if i + 1 < len(order)
                else None
            ),
        }
        for i, m in enumerate(order)
    ]


def _summarize_inlet(cfg: DictConfig, out: pathlib.Path) -> None:
    ic = cfg.rollout_extra.inlet
    s = Setup(cfg, str(ic.setup))
    variants = inlet_variants(cfg)
    if not all(s.path(v, t).exists() for v in variants for t in s.trajs):
        return
    n = int(ic.max_steps)
    labels = list(variants)
    rmse = np.full((len(labels), len(s.trajs), n), np.nan)
    acc, fe = np.full_like(rmse, np.nan), np.full_like(rmse, np.nan)
    for ti, traj in enumerate(s.trajs):
        u = s.reference(traj)["U_in"]
        truth_fe = load_unit(s, TRUTH, traj).fe.values[:n]
        for vi, v in enumerate(labels):
            ds = load_unit(s, v, traj)
            rmse[vi, ti] = 100 * ds.rmse.values / u
            acc[vi, ti] = ds.acc.values
            fe[vi, ti] = ds.fe.values / truth_fe
    ds = xr.Dataset(
        {
            "nrmse": (("variant", "traj", "lead"), rmse),
            "acc": (("variant", "traj", "lead"), acc),
            "fe_ratio": (("variant", "traj", "lead"), fe),
        },
        coords={
            "variant": labels,
            "model": ("variant", [variants[v][0] for v in labels]),
            "mode": ("variant", [v.rsplit("/", 1)[1] for v in labels]),
            "traj": s.trajs,
            "lead": np.arange(1, n + 1),
        },
    )
    win = np.sqrt(np.nanmean(rmse**2, axis=2))  # (variant, traj)
    res: dict[str, Any] = {"variants": {}, "rankings": {}}
    for vi, v in enumerate(labels):
        res["variants"][v] = {
            "model": variants[v][0],
            "mode": v.rsplit("/", 1)[1],
            "nrmse_window": {"per_traj": win[vi].tolist(), **across(win[vi])},
            "nrmse_25s": across(rmse[vi, :, 4]),
            "nrmse_50s": across(rmse[vi, :, 9]),
            "nrmse_last": across(rmse[vi, :, -1]),
            "acc_window": across(np.nanmean(acc[vi], axis=1)),
            "fe_ratio_window": across(np.nanmean(fe[vi], axis=1)),
        }
    modes = sorted({v.rsplit("/", 1)[1] for v in labels})
    for mode in modes:
        vals = {
            variants[v][0]: win[i]
            for i, v in enumerate(labels)
            if v.endswith("/" + mode)
        }
        if len(vals) > 1:
            res["rankings"][mode] = ranking(vals)
    # The core comparison's setting (each model's default mode) and every
    # model in its own best mode.
    defaults = {
        m: run_settings(cfg.rollout_extra, str(s.sc.models[m])).inlet_turbulence
        for m in ic.models
    }
    res["rankings"]["default"] = ranking(
        {
            m: win[labels.index(f"inlet/{m}/{'off' if not d.enabled else d.mode}")]
            for m, d in defaults.items()
        }
    )
    best = {}
    for m in ic.models:
        own = [
            i for i, v in enumerate(labels) if variants[v][0] == m and "seed" not in v
        ]
        i = min(own, key=lambda j: np.nanmean(win[j]))
        best[m] = (labels[i], win[i])
    res["rankings"]["best_mode"] = [
        r | {"variant": best[r["model"]][0]}
        for r in ranking({m: b[1] for m, b in best.items()})
    ]
    res["window"] = (
        f"leads 1-{n} ({5 * n} s) from frame {s.start}; nRMSE in % of U_in, RMS over the leads"
    )
    # The two reference predictors over the same leads (from the start frame
    # `s.start` of the long reductions): persistence and the uDALES time mean.
    res["references"] = {}
    for src, name in ((CLIMATOLOGY, "Time mean"), (PERSISTENCE, "Persistence")):
        r = np.array(
            [
                100 * load_unit(s, src, t_).rmse.values[:n] / s.reference(t_)["U_in"]
                for t_ in s.trajs
            ]
        )
        a = np.array([load_unit(s, src, t_).acc.values[:n] for t_ in s.trajs])
        w = np.sqrt(np.nanmean(r**2, axis=1))
        res["references"][name] = {
            "nrmse_window": {"per_traj": w.tolist(), **across(w)},
            "nrmse_50s": across(r[:, 9]),
            "acc_window": (
                across(np.nanmean(a, axis=1)) if np.isfinite(a).any() else None
            ),
        }
    write_json(res, out / "inlet.json")
    ds.to_netcdf(out / "inlet.nc")
    print("[summarize] inlet", flush=True)


def _summarize_cost(cfg: DictConfig, out: pathlib.Path) -> None:
    raw_path = out / "cost_raw.json"
    if not raw_path.exists():
        return
    raw = json.loads(raw_path.read_text())
    res: dict[str, Any] = {}
    names = {"realistic": "urbantales", "barcelona": "barcelona"}
    for key, v in raw.items():
        setup, _, model = key.partition("/")
        if setup not in names or v.get("status") != "ok":
            continue
        d = res.setdefault(
            model,
            {
                "params_m": v["n_parameters"] / 1e6,
                "s_per_step": {},
                "peak_gb": {},
                "grid": {},
            },
        )
        d["s_per_step"][names[setup]] = v["seconds_per_step"]
        d["peak_gb"][names[setup]] = v["peak_gib"] * 2**30 / 1e9
        d["grid"][names[setup]] = v["grid"]
    res["_notes"] = {
        "device": next(
            (v.get("device") for v in raw.values() if v.get("device")), None
        ),
        "timing": "median wall time of 10 CUDA-synchronised steps after 2 warm-up, float32 states, batch 1; "
        "urbantales = the largest UrbanTALES test grid; peak_gb = peak allocated GPU memory incl. weights (1e9 B)",
        "params": "all weights of the model; SCALES / SCALES-S include the autoencoder encoder and decoder "
        "(LoRA merged) and the geometry branch, i.e. the full deployed time-stepper",
    }
    write_json(res, out / "cost.json")
    print("[summarize] cost", flush=True)


def _summarize_ablation(cfg: DictConfig, out: pathlib.Path) -> None:
    ab = cfg.rollout_extra.ablation
    s = Setup(cfg, str(ab.setup))
    if not all(
        s.path(f"ablation/{lab}", t).exists() for lab in ab.variants for t in s.trajs
    ):
        return
    sources = {}
    for lab in ab.variants:
        model = str(ab.variants[lab].model)
        sources.setdefault(model, model)
    sources |= {str(lab): f"ablation/{lab}" for lab in ab.variants}
    res, curves, stats = summarize_sources(s, sources, (PERSISTENCE, CLIMATOLOGY))
    ae = ae_ceiling(cfg, s, "urbantales" if s.name == "realistic" else "barcelona")
    if ae is not None:
        curves["ae_rmse"] = ae
    write_json(res, out / "ablation.json")
    curves.to_netcdf(out / "ablation_curves.nc")
    stats.to_netcdf(out / "ablation_stats.nc")
    print("[summarize] ablation", flush=True)


def _summarize_generated(cfg: DictConfig, out: pathlib.Path) -> None:
    g = cfg.rollout_extra.generated
    for name, draws in g.draws.items():
        s = Setup(cfg, str(name))
        trajs = g.trajectories.get(name)
        s.trajs = s.trajs if trajs is None else [int(t) for t in trajs]
        srcs = {f"{g.stepper} (uDALES init)": str(g.stepper)}
        srcs |= {
            f"{g.stepper} (generated init {d})": f"generated/{g.stepper}_draw{d}"
            for d in range(int(draws))
        }
        if not all(s.path(v, t).exists() for v in srcs.values() for t in s.trajs):
            continue
        res, curves, stats = summarize_sources(s, srcs)
        # The generated start state against uDALES' start frame: its
        # fluctuation energy about ū and its kinetic energy.
        init = {}
        for traj in s.trajs:
            from eval_common import load_states

            fluid = s.fluid(traj)
            mean = s.mean(traj)
            true0 = load_states(s.data, traj, [s.start])[0]
            fe_true = float((((true0 - mean) ** 2).sum(0))[fluid].mean())
            for d in range(int(draws)):
                p = s.bulk / "generated_init" / f"traj_{traj:02d}_draw_{d}.npy"
                g0 = np.load(p)
                init.setdefault("fe_ratio", []).append(
                    float((((g0 - mean) ** 2).sum(0))[fluid].mean()) / fe_true
                )
                init.setdefault("rmse", []).append(
                    100
                    * float(np.sqrt(((g0 - true0) ** 2).sum(0)[fluid].mean() / 3))
                    / s.reference(traj)["U_in"]
                )
        res["init"] = {k: {"per_draw": v, **across(v)} for k, v in init.items()}
        (out / str(name)).mkdir(parents=True, exist_ok=True)
        write_json(res, out / str(name) / "generated.json")
        curves.to_netcdf(out / str(name) / "generated_curves.nc")
        stats.to_netcdf(out / str(name) / "generated_stats.nc")
        print(f"[summarize] generated {name}", flush=True)


def spinup_time(
    curve: np.ndarray, reference: np.ndarray, tol: float = SPINUP_TOLERANCE
) -> float | None:
    """Lead time [s] (5 s per lead) from which `curve` stays within a relative
    `tol` of `reference` to the end; 0 if from the first lead on, None if the
    last lead is still outside."""
    ok = np.isfinite(curve) & np.isfinite(reference)
    outside = np.flatnonzero(np.abs(curve[ok] / reference[ok] - 1) > tol)
    if len(outside) == 0:
        return 0.0
    return None if outside[-1] == ok.sum() - 1 else 5.0 * (int(outside[-1]) + 2)


def state_inflow(s: Setup, traj: int) -> np.ndarray:
    """(frames,) inflow speed U_n [m/s] of every stored frame of a trajectory."""
    train_cfg = OmegaConf.load(REPO / next(iter(s.sc.models.values())) / "config.yaml")
    names = list(train_cfg.dataset.param_vars)
    return s.data._params[traj][:, names.index("velocity_magnitude")].double().numpy()


def start_state_scores(
    s: Setup, traj: int, state: np.ndarray, true0: np.ndarray, u0: float
) -> dict[str, float]:
    """A start state (3, z, y, x) against uDALES' start frame `true0` (inflow
    speed `u0`): the Reducer's curve quantities at lead 0."""
    fluid, mean = s.fluid(traj), s.mean(traj).astype(np.float64)
    ped = fluid[int(s.ec.pedestrian_level)]
    e2 = ((state - true0).astype(np.float64) ** 2).sum(0)
    pa, ta = (state - mean)[:, fluid], (true0 - mean)[:, fluid]
    sq, sq_t = (state.astype(np.float64) ** 2).sum(0)[fluid], (
        true0.astype(np.float64) ** 2
    ).sum(0)[fluid]
    return {
        "nrmse": 100 * float(np.sqrt(e2[fluid].mean() / 3)) / u0,
        "nrmse_ped": 100
        * float(np.sqrt(e2[int(s.ec.pedestrian_level)][ped].mean() / 3))
        / u0,
        "acc": float((pa * ta).sum() / np.sqrt((pa**2).sum() * (ta**2).sum())),
        "fe_ratio": float((pa**2).sum() / (ta**2).sum()),
        "ke_ratio": float(sq.sum() / sq_t.sum()),
        "max_speed_ratio": float(np.sqrt(sq.max() / sq_t.max())),
    }


def _summarize_start_states(cfg: DictConfig, out: pathlib.Path) -> None:
    """The start-state comparison: every stepper from uDALES' start frame, from
    generator samples and from uDALES' cold start (module docstring)."""
    from eval_common import load_states

    ec = cfg.rollout_extra
    for name in ec.setups:
        s = Setup(cfg, str(name))
        draws = int(ec.generated.draws.get(name, 0))
        srcs: dict[str, str] = {}
        for stepper in map(str, s.sc.models):
            variants = {
                f"{stepper} (generated init {d})": f"generated/{stepper}_draw{d}"
                for d in range(draws)
            }
            variants[f"{stepper} (cold init)"] = f"cold/{stepper}"
            variants = {
                k: v
                for k, v in variants.items()
                if any(s.path(v, t).exists() for t in s.trajs)
            }
            if variants and any(s.path(stepper, t).exists() for t in s.trajs):
                srcs |= {f"{stepper} (uDALES init)": stepper} | variants
        s.trajs = [
            t
            for t in s.trajs
            if srcs and all(s.path(v, t).exists() for v in srcs.values())
        ]
        if not s.trajs:
            continue
        res, curves, stats = summarize_sources(s, srcs, (PERSISTENCE, CLIMATOLOGY))
        # nRMSE per state over that state's inflow speed (the aligned definition).
        n_max = curves.sizes["lead"]
        inflow = np.full((len(s.trajs), n_max), np.nan)
        for i, traj in enumerate(s.trajs):
            u = state_inflow(s, traj)[s.start + 1 : s.start + 1 + n_max]
            inflow[i, : len(u)] = u
        scale = np.array([s.reference(t)["U_in"] for t in s.trajs])[:, None] / inflow
        curves["nrmse"] = curves["rmse"] * xr.DataArray(scale, dims=("traj", "lead"))
        curves["nrmse_ped"] = curves["rmse_ped"] * xr.DataArray(
            scale, dims=("traj", "lead")
        )
        curves["inflow_speed"] = (("traj", "lead"), inflow)
        # The start states against uDALES' start frame.
        files = {
            f"generated init {d}": "generated_init/traj_{t:02d}_draw_" + f"{d}.npy"
            for d in range(draws)
        }
        files["cold init"] = "cold_init/traj_{t:02d}.npy"
        init: dict[str, dict[str, list]] = {}
        for traj in s.trajs:
            true0 = load_states(s.data, traj, [s.start])[0]
            u0 = float(state_inflow(s, traj)[s.start])
            for kind, pattern in files.items():
                path = s.bulk / pattern.format(t=traj)
                if not path.exists():
                    continue
                for k, v in start_state_scores(
                    s, traj, np.load(path), true0, u0
                ).items():
                    init.setdefault(kind, {}).setdefault(k, []).append(v)
        res["init"] = {
            kind: {k: {"per_traj": v, **across(v)} for k, v in d.items()}
            for kind, d in init.items()
        }
        # Spin-up time: from when a start stays within SPINUP_TOLERANCE of the true start.
        spin = {}
        for src in srcs:
            base = src.rsplit(" (", 1)[0] + " (uDALES init)"
            spin[src] = {"tolerance": SPINUP_TOLERANCE} | {
                key: [
                    spinup_time(a, b)
                    for a, b in zip(
                        curves[f"{key}_ratio"].sel(source=src).values,
                        curves[f"{key}_ratio"].sel(source=base).values,
                    )
                ]
                for key in ("fe", "ke")
            }
        res["spinup"] = spin
        res["sources"] = srcs
        (out / str(name)).mkdir(parents=True, exist_ok=True)
        write_json(res, out / str(name) / "start_states.json")
        curves.to_netcdf(out / str(name) / "start_states_curves.nc")
        stats.to_netcdf(out / str(name) / "start_states_stats.nc")
        print(
            f"[summarize] start states {name}: {len(srcs)} sources, {len(s.trajs)} trajectories",
            flush=True,
        )


def run(cfg: DictConfig) -> None:
    ec = cfg.rollout_extra
    stages = list(ec.stages)
    setups = {str(n): Setup(cfg, str(n)) for n in ec.setups}
    if "truth" in stages:
        for s in setups.values():
            stage_truth(s)
    if "long" in stages:
        for s in setups.values():
            stage_long(cfg, s)
    # GPU stages by priority: long rollouts, cost, the inlet-turbulence
    # matrix, the generator-initialised pipeline, start frames, ablations.
    for stage, fn in (
        ("cost", stage_cost),
        ("inlet", stage_inlet),
        ("generated", stage_generated),
        ("cold", stage_cold),
        ("starts", stage_starts),
        ("ablation", stage_ablation),
        ("spectra", stage_spectra),
        ("relabs", stage_relabs),
    ):
        if stage in stages:
            fn(cfg)
    if "summarize" in stages:
        stage_summarize(cfg)


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
