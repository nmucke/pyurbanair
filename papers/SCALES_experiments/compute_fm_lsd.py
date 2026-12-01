"""Spectral LSD and small-eddy energy of the seed-ensemble sources, with the definitions of the
autoencoder and rollout tables (one definition per metric).

    pixi run -e dev python papers/SCALES_experiments/compute_fm_lsd.py

Config: configs/scales.yaml (`generator_ensemble`, as compute_fm_ensemble.py). Per test
geometry, for the sources real (uDALES members), generated and ae_recon (the cached .npy
stacks): the one-sided spanwise (y) spectrum E_u + E_v + E_w of every single state on the
fully fluid y-lines of the levels above the buildings (compute_ae.line_spectra: line mean
removed, no ensemble mean removed), summed over the lines. For a set of members S against a
reference set R, with the spectra averaged over the members:

  spec_lsd       log-spectral distance (dB) on 10 log-spaced wavenumber bins per decade
                 (compute_ae.log_spectral_distance_logk)
  small_eddy_db  10 log10 of the energy at wavelengths 16 <= lambda < 32 m of S over R's

on the split halves of compute_fm_ensemble.evaluate_states (the same generators and draws:
real A vs B = the sampling floor, a random half of generated vs B, ae_recon of A vs B; mean
over the splits) and for all members (generated, ae_recon vs real). Writes
{results_dir}/fm_ensemble/lsd_single.json (per geometry, and mean / population std over the
unseen and the seen geometries), read by make_fm_table_scales_copy.py. CPU only.
"""

from __future__ import annotations

import json
import pathlib
import sys

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (HERE, REPO / "scripts" / "utils", REPO / "scripts" / "surrogate"):
    sys.path.insert(0, str(p))

BAND_M = (16.0, 32.0)


def member_spectra(stack: np.ndarray, fluid: np.ndarray, levels: np.ndarray, dy: float):
    from compute_ae import line_spectra

    out = []
    for member in stack:
        k, e, _ = line_spectra(member[:3], fluid, levels, "y", dy)
        out.append(e.sum(axis=0))
    return k, np.asarray(out)


def scores(k: np.ndarray, e_s: np.ndarray, e_r: np.ndarray) -> dict[str, float]:
    from compute_ae import log_spectral_distance_logk

    s, r = e_s.mean(axis=0), e_r.mean(axis=0)
    band = (k > 2 * np.pi / BAND_M[1]) & (k <= 2 * np.pi / BAND_M[0] * (1 + 1e-9))
    return {
        "spec_lsd": float(log_spectral_distance_logk(k, s, r)[0]),
        "small_eddy_db": float(10 * np.log10(s[band].sum() / r[band].sum())),
    }


def run(cfg: DictConfig) -> None:
    import compute_fm_ensemble as fe
    import torch
    from compute_ae_ablation import above_canopy_levels
    from eval_common import (
        grid_spacing,
        load_latent_generator,
        open_dataset,
        read_states,
    )
    from evaluate_latent_generator_ensemble import _members

    ec = cfg.generator_ensemble
    out = REPO / cfg.results_dir / "fm_ensemble"
    ensemble_dir = REPO / ec.ensemble_dir
    made = OmegaConf.load(ensemble_dir / "config.yaml").data.seed_ensemble
    seed = int(cfg.seed)
    _, train_cfg = load_latent_generator(REPO / ec.model_dir, torch.device("cpu"))
    data = open_dataset(train_cfg, str(REPO / cfg.data_dir), str(made.split))
    traj_of = {int(p.stem.split("_")[-1]): i for i, p in enumerate(data._state_files)}
    samples = sorted(
        int(p.name.split("_")[-1]) for p in ensemble_dir.glob("state/sample_*")
    )
    seen = fe.seen_in_training(REPO / cfg.data_dir)
    result = {}
    for sample in samples:
        traj = traj_of[sample]
        p = fe._paths(cfg, sample)
        fluid = data.geometry_for(traj).numpy().astype(bool)
        member_paths, name = _members(ensemble_dir, sample, data, traj)
        levels = above_canopy_levels(fluid)
        dy = float(grid_spacing(data, traj)[1])
        spec = {}
        for src in fe.SOURCES:
            if src == "real":
                stack = np.concatenate(
                    [read_states(m, data.state_vars) for m in member_paths]
                )
            else:
                stack = np.load(
                    p["generated" if src == "generated" else "ae_recon"], mmap_mode="r"
                )
            k, spec[src] = member_spectra(stack, fluid, levels, dy)
            del stack
        n = len(spec["real"])
        full = {s: scores(k, spec[s], spec["real"]) for s in ("generated", "ae_recon")}
        # The splits of compute_fm_ensemble.evaluate_states (same generators, same draws).
        rng = np.random.default_rng(fe.seed_for(seed, sample))
        pick = np.random.default_rng([fe.seed_for(seed, sample), 1])
        half = n // 2
        halves: dict[str, list] = {a: [] for a in fe.ARMS}
        for _ in range(int(ec.num_splits)):
            perm = rng.permutation(n)
            a, b = np.sort(perm[:half]), np.sort(perm[half : 2 * half])
            g = pick.permutation(len(spec["generated"]))
            pick.permutation(a)
            halves["real"].append(scores(k, spec["real"][a], spec["real"][b]))
            halves["generated"].append(
                scores(k, spec["generated"][np.sort(g[:half])], spec["real"][b])
            )
            halves["ae_recon"].append(scores(k, spec["ae_recon"][a], spec["real"][b]))
        split = {
            a: {
                key: float(np.mean([h[key] for h in halves[a]])) for key in halves[a][0]
            }
            for a in fe.ARMS
        }
        result[sample] = {
            "geometry": name,
            "seen_in_training": name in seen,
            "members": n,
            "levels": [int(levels[0]), int(levels[-1])],
            "full": full,
            "split_half": split,
        }
        print(
            f"sample {sample} ({name}): "
            + "; ".join(
                f"{a} LSD {split[a]['spec_lsd']:.2f} dB, small-eddy {split[a]['small_eddy_db']:+.2f} dB"
                for a in fe.ARMS
            ),
            flush=True,
        )
    summary = {}
    for group, flag in (("unseen", False), ("seen", True)):
        rows = [r for r in result.values() if r["seen_in_training"] == flag]
        summary[group] = {
            a: {
                key: [float(np.mean(v)), float(np.std(v))]
                for key in ("spec_lsd", "small_eddy_db")
                for v in [[r["split_half"][a][key] for r in rows]]
            }
            for a in fe.ARMS
        }
    (out / "lsd_single.json").write_text(
        json.dumps(
            {
                "definitions": " ".join(__doc__.split()),
                "summary": summary,
                "geometries": {str(s): r for s, r in result.items()},
            },
            indent=1,
        )
    )
    print(f"wrote {out / 'lsd_single.json'}")


@hydra.main(version_base=None, config_path="configs", config_name="scales")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
