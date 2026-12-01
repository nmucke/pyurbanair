"""Rollout statistics with the definitions of the autoencoder tables (one definition per metric).

For every trajectory of a rollout setup (results/rollout/<setup>, compute_rollout.py),
every model and persistence, from the full rollouts and the uDALES truth (CPU):

  small_eddy_db  the one-sided spanwise (y) spectra of u, v and w on the fully fluid
                 y-lines of the levels above the buildings (compute_ae.line_spectra, line
                 mean removed), summed over the components, the lines and the lead steps;
                 the energy at wavelengths 16 <= lambda < 32 m relative to uDALES', in dB
  mean_rel_l2    ||mean_t pred - mean_t truth|| / ||mean_t truth|| over u, v, w and the
                 fluid cells, mean_t over the lead steps (compute_ae's mean_rel_l2)
  tke_rel_l2     ||k_pred - k_truth|| / ||k_truth|| of the per-cell resolved TKE
                 k = 0.5 sum_c var_t(u_c) over the lead steps (compute_ae's tke_rel_rmse)
  inflow_speed   (sample, lead) the inflow speed U_n of every lead step, for the nRMSE
                 normalised per snapshot (compute_ae's nrmse)

Writes results/rollout/<setup>/aligned.nc; the older statistics (stat:spectra_db_u_mid,
stat:mean_u_rmse, stat:tke_rmse, the nRMSE in % of the trajectory-mean inflow speed) stay
in per_sample/ and skill/. Read by make_rollout_tables_scales_copy.py.

    python papers/SCALES_experiments/compute_rollout_aligned.py <setup> [workers]
"""

import multiprocessing as mp
import os
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (HERE, REPO / "scripts" / "utils", REPO / "scripts" / "surrogate_comparison"):
    sys.path.insert(0, str(p))

BAND_M = (16.0, 32.0)  # wavelengths lo <= lambda < hi
RESULTS = pathlib.Path("papers/SCALES_experiments/results/rollout")


def band_db(k: np.ndarray, pred: np.ndarray, truth: np.ndarray) -> float:
    """10 log10 of the band-energy ratio of two (nk,) spectra on wavenumbers k (rad/m)."""
    sel = (k > 2 * np.pi / BAND_M[1]) & (k <= 2 * np.pi / BAND_M[0] * (1 + 1e-9))
    return float(10 * np.log10(pred[sel].sum() / truth[sel].sum()))


def temporal(fields: np.ndarray, fluid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell time mean (3, cells) and resolved TKE (cells,) on the fluid cells of (T, 3, z, y, x)."""
    v = fields[:, :, fluid].astype(np.float64)
    return v.mean(axis=0), 0.5 * v.var(axis=0).sum(axis=0)


def sample_values(args: tuple[str, int]) -> tuple[int, dict]:
    setup, sample = args
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import compute_metrics as cm
    import yaml
    from compute_ae import line_spectra
    from compute_ae_ablation import above_canopy_levels
    from eval_common import comparison_config, grid_spacing, load_states, open_dataset
    from omegaconf import OmegaConf

    run_dir = RESULTS / setup
    cfg = comparison_config(run_dir)
    models = yaml.safe_load((run_dir / "models.yaml").read_text())
    labels = list(models)
    train_cfg = OmegaConf.load(
        pathlib.Path(models[labels[0]]["model_dir"]) / "config.yaml"
    )
    data = open_dataset(train_cfg, cfg.data_dir, cfg.split, sdf_features="none")
    n = cm._check_rollouts(run_dir, labels, data, sample, cfg)
    import xarray

    with xarray.open_dataset(cm._rollout_file(run_dir, labels[0], sample)) as ds:
        start = int(ds.attrs["start"])
    velocity = [list(data.state_vars).index(v) for v in cm.VELOCITY]
    window = load_states(data, sample, range(start, start + n + 1))[:, velocity]
    truth = window[1:]
    state_file = pathlib.Path(data._state_files[sample])
    with xarray.open_dataset(
        pathlib.Path(cfg.data_dir) / "param" / cfg.split / state_file.name
    ) as prm:
        inflow = (
            prm["velocity_magnitude"].values[start + 1 : start + n + 1].astype(float)
        )
    fluid = data.geometry_for(sample).numpy().astype(bool)
    dy = float(grid_spacing(data, sample)[1])
    levels = above_canopy_levels(fluid)

    def spectrum(fields: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        total = 0.0
        for frame in fields:
            k, e, _ = line_spectra(frame, fluid, levels, "y", dy)
            total = total + e.sum(axis=0)
        return k, total

    k, e_truth = spectrum(truth)
    mean_t, tke_t = temporal(truth, fluid)
    out: dict = {"inflow_speed": inflow}
    for label in [*labels, "persistence"]:
        if label == "persistence":
            pred = np.broadcast_to(window[:1], truth.shape)
        else:
            pred = cm._read_rollout(cm._rollout_file(run_dir, label, sample), n)
        if not np.isfinite(pred).all():
            out[label] = (float("nan"),) * 3
            continue
        mean_p, tke_p = temporal(pred, fluid)
        out[label] = (
            (
                band_db(k, spectrum(pred)[1], e_truth)
                if label != "persistence"
                else float("nan")
            ),
            float(np.sqrt(((mean_p - mean_t) ** 2).sum() / (mean_t**2).sum())),
            float(np.sqrt(((tke_p - tke_t) ** 2).sum() / (tke_t**2).sum())),
        )
        del pred
    print(
        f"  {setup} sample {sample}: "
        + ", ".join(
            f"{a} {b[0]:+.2f}/{100 * b[1]:.1f}/{100 * b[2]:.1f}"
            for a, b in out.items()
            if a != "inflow_speed"
        ),
        flush=True,
    )
    return sample, out


if __name__ == "__main__":
    import xarray
    import yaml

    setup = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    only = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
    run_dir = RESULTS / setup
    samples = only or sorted(
        int(p.stem.split("_")[1]) for p in (run_dir / "per_sample").glob("sample_*.nc")
    )
    labels = list(yaml.safe_load((run_dir / "models.yaml").read_text()))
    with mp.get_context("forkserver").Pool(min(workers, len(samples))) as pool:
        res = dict(pool.imap_unordered(sample_values, [(setup, s) for s in samples]))
    if only is None:
        sources = [*labels, "persistence"]
        names = ("small_eddy_db", "mean_rel_l2", "tke_rel_l2")
        values = np.array([[res[s][m] for m in sources] for s in samples])
        inflow = np.array([res[s]["inflow_speed"] for s in samples])
        xarray.Dataset(
            {
                **{
                    v: (("sample", "source"), values[..., i])
                    for i, v in enumerate(names)
                },
                "inflow_speed": (("sample", "lead"), inflow),
            },
            coords={
                "sample": samples,
                "source": sources,
                "lead": np.arange(1, inflow.shape[1] + 1),
            },
            attrs={"band_m": list(BAND_M)},
        ).to_netcdf(run_dir / "aligned.nc")
        print(f"wrote {run_dir / 'aligned.nc'}")
