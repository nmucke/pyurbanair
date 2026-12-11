"""Tables of the autoencoder ablations (reads only results/ae_ablation/).

    pixi run -e dev python papers/SCALES_experiments/plot_ae_ablation.py

Writes into `tables_dir` the tabulars `ae_modes.tex` (spatial modes, size B,
single column) and `ae_baselines.tex` (size B against the 8x baselines; marks
the main table's baseline row), for the appendix. Prints the local-mode error
of the zero-padded last tiles relative to the core tiles (appendix text).
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import hydra
import numpy as np
from omegaconf import DictConfig

DATASET_LABELS = {"urbantales": "UrbanTALES test", "barcelona": "Barcelona (zero-shot)"}
DATASET_SHORT = {"urbantales": "UrbanTALES", "barcelona": "Barcelona"}
# Spatial-mode rows: the frozen local-mode weights in each mode, then the
# autoencoder inside the time-stepper (LoRA-adapted, its own mode).
MODE_LABELS = {
    "local": "local",
    "local_blend": "blended",
    "global": "global",
    "deployed": "stepper, skips off",
    "deployed_skips": "stepper, skips on",
}
# The autoencoder of the main text and of the single-size tables.
MAIN_SIZE = "B"
BASELINE_LABELS = {
    "pod_tile": "POD per tile",
    "dct_domain": "DCT per domain",
    "dct_tile": "DCT per tile",
    "pool_cubic": "pool + tricubic",
}


def read(out: pathlib.Path) -> dict[str, Any]:
    return json.loads((out / "summary.json").read_text())


def variants(summary: dict, name: str) -> dict:
    return summary["datasets"][name]["variants"]


def stat(summary: dict, name: str, variant: str, key: str) -> dict[str, float]:
    """mean / std / min / max across trajectories of one per-trajectory key."""
    return variants(summary, name)[variant]["traj"][key]


def done_sizes(summary: dict) -> list[str]:
    """Model sizes whose local-mode results exist on every dataset."""
    return [
        z
        for z in summary["models"]
        if all(f"{z}_local" in variants(summary, n) for n in summary["datasets"])
    ]


def mode_rows(summary: dict) -> list[str]:
    """Mode rows present for every size and dataset (frozen modes, deployed)."""
    rows = list(summary["settings"]["modes"]) + ["deployed", "deployed_skips"]
    return [
        m
        for m in rows
        if all(
            f"{z}_{m}" in variants(summary, n)
            for z in done_sizes(summary)
            for n in summary["datasets"]
        )
    ]


def pm(s: dict[str, float], scale: float = 1.0, digits: int = 3) -> str:
    """'mean $\\pm$ std' (plot_ae.pm style)."""
    return f"{scale * s['mean']:.{digits}f}{{\\scriptsize$\\pm${scale * s['std']:.{digits}f}}}"


def bold(text: str, flag: bool) -> str:
    return f"\\textbf{{{text}}}" if flag else text


def best_baselines(summary: dict, name: str, ratio: int) -> dict[str, str]:
    """Per baseline method, the variant (pooling / truncation factors) with the
    lowest mean nRMSE across trajectories at `ratio` on dataset `name`."""
    out: dict[str, str] = {}
    var = variants(summary, name)
    for v in var:
        for method in BASELINE_LABELS:
            if v.startswith(method + f"_r{ratio}_"):
                key = lambda x: var[x]["traj"]["nrmse_uvw"]["mean"]  # noqa: E731
                if method not in out or key(v) < key(out[method]):
                    out[method] = v
    return out


# ---------------------------------------------------------------------------
# Spatial modes
# ---------------------------------------------------------------------------


def modes_table(s: dict) -> str:
    """Size MAIN_SIZE per spatial mode: nRMSE and the tile-face jump ratio
    per dataset (single column)."""
    names, modes = list(s["datasets"]), mode_rows(s)
    size = MAIN_SIZE
    n_snap = {n: sum(s["datasets"][n]["snapshots"]) for n in names}
    dep = s.get("deployed", {})
    lines = [
        "% Spatial modes of the autoencoder (compute_ae_ablation.py stages modes and deployed; plot_ae_ablation.py), size "
        + size
        + ".",
        "% local / blended / global: the weights trained in local mode (16x32x32 tiles), frozen, run in each mode",
        "% (no further training). blended (spatial_mode local_blend): the local reconstruction, then the tiles shifted by",
        "% half a tile along z, y, x (every combination) are cut from it, encoded and decoded with the same weights and",
        "% blended in with partition-of-unity weights (sin^2 across each inner tile face), which smooths the seams; cells",
        "% near a seam are reconstructed twice. global: weights trained in local mode do not transfer without adaptation.",
        f"% stepper: the encoder and decoder inside the time-stepper checkpoint {dep.get(size, {}).get('model_dir', '?')},",
        "% LoRA-adapted (merged weights), in the stepper's global mode, y-periodic as in the rollouts, the latent",
        "% passed through unchanged (stepper network bypassed): pure encode-decode; skips on: the stepper's gated",
        "% encoder-to-decoder skips and skip mixing active, skips off: zeroed.",
        f"% Posterior-mean latent; fluid cells; snapshots: {', '.join(f'{DATASET_SHORT[n]} {n_snap[n]}' for n in names)}",
        "% (12 evenly spaced per trajectory, the same for every row). a +- b: mean +- population std across trajectories",
        "% of the per-trajectory values. nRMSE: RMSE over u, v, w in % of the snapshot's inflow speed, as compute_ae.py.",
        "% J_xy: jump ratio across inner tile faces (mean of y and x; 1 = no seam), pooled over the split. Single column.",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}l" + "cc" * len(names) + "@{}}",
        r"\toprule",
        " & "
        + " & ".join(rf"\multicolumn{{2}}{{c}}{{{DATASET_SHORT[n]}}}" for n in names)
        + r" \\",
        "".join(
            rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(names))
        ),
        r"Mode & " + " & ".join([r"nRMSE (\%) & $J_{xy}$"] * len(names)) + r" \\",
        r"\midrule",
    ]
    for m in modes:
        cells = []
        for n in names:
            v = f"{size}_{m}"
            pooled = variants(s, n)[v]["pooled"]["jump_ratio"]
            cells += [
                pm(
                    stat(s, n, v, "nrmse_uvw"), 100.0, 2 if m.startswith("local") else 1
                ),
                f"{0.5 * (pooled['y'] + pooled['x']):.2f}",
            ]
        lines.append(f"{MODE_LABELS[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


# Spatial modes with the metrics of the main-text table (tables/ae_seen_unseen.tex):
# (key, header, scale, decimals, best); None: not stored in the ablation results.
MODE_ACCURACY_COLUMNS = [
    ("l2rel", r"$L_2^{\mathrm{rel}}$ (\%) $\downarrow$", 100.0, 2, "min"),
    ("nrmse_uvw", r"nRMSE (\%) $\downarrow$", 100.0, 2, "min"),
    ("r2", r"$R^2$ $\uparrow$", 1.0, 3, "max"),
    ("lsd_y", r"LSD (dB) $\downarrow$", 1.0, 2, "min"),
    ("rho_E", r"$\rho_E$ $\to 1$", 1.0, 2, "1"),
    (None, r"$\rho_{\nabla\cdot}$ $\to 1$", 1.0, 2, ""),
    (None, r"$\epsilon_{\bar{\mathbf{u}}}$ (\%) $\downarrow$", 100.0, 2, ""),
]
FROZEN_MODES = ("local", "local_blend", "global")


def cache_metrics(path: pathlib.Path) -> dict[str, float]:
    """L2rel and R2 of one trajectory pooled over u, v, w from its ablation
    cache: L2rel = mean over snapshots of sqrt(sum_c SSE_c / sum_c sum u_c^2),
    R2 = 1 - sum_c SSE_c / sum_c (sum u_c^2 - (sum u_c)^2 / n_c)."""
    z = np.load(path)
    l2 = np.sqrt(z["snap_sse"][:, :3].sum(1) / z["snap_sum2"][:, :3].sum(1))
    ss_tot = (z["sum2"][:3] - z["sum"][:3] ** 2 / z["count"][:3]).sum()
    return {"l2rel": float(l2.mean()), "r2": float(1 - z["sse"][:3].sum() / ss_tot)}


def modes_accuracy(s: dict, out: pathlib.Path, size: str = MAIN_SIZE) -> dict:
    """{dataset: {mode: {key: [per-trajectory values]}}} of the frozen modes:
    L2rel and R2 from the caches, the other keys from summary.json."""
    res: dict = {}
    for n in s["datasets"]:
        res[n] = {}
        for m in FROZEN_MODES:
            v = f"{size}_{m}"
            per = variants(s, n)[v]["per_trajectory"]
            files = sorted((out / "cache" / n / v).glob("traj_*.npz"))
            if len(files) != len(per):
                raise ValueError(
                    f"{len(files)} caches for {len(per)} trajectories of {n}/{v}"
                )
            cached = [cache_metrics(f) for f in files]
            vals = {k: [t[k] for t in cached] for k in ("l2rel", "r2")}
            vals |= {k: [t[k] for t in per] for k in ("nrmse_uvw", "lsd_y", "rho_E")}
            res[n][m] = vals
    return res


def modes_accuracy_table(s: dict, out: pathlib.Path, size: str = MAIN_SIZE) -> str:
    """Size `size` in the frozen spatial modes with the metrics of the main
    table, a row block per dataset (full width). Bold: best per column and
    block; the physical-consistency columns are not in the ablation results."""
    res = modes_accuracy(s, out, size)
    names = list(res)
    ncol = 1 + len(MODE_ACCURACY_COLUMNS)
    n_snap = {n: sum(s["datasets"][n]["snapshots"]) for n in names}
    lines = [
        "% Spatial modes of the autoencoder, size "
        + size
        + ", with the metrics of tables/ae_seen_unseen.tex",
        "% (plot_ae_ablation.py from results/ae_ablation: compute_ae_ablation.py stage modes). The weights trained",
        "% in local mode (16x32x32 tiles), frozen, run in each mode; posterior-mean latent; fluid cells; snapshots: "
        + ", ".join(f"{DATASET_SHORT[n]} {n_snap[n]}" for n in names)
        + ",",
        "% 12 evenly spaced per trajectory, the same for every row. L2rel (u, v, w pooled) and R2 from the caches",
        "% cache/<dataset>/<variant>/traj_XX.npz; nRMSE, LSD (lsd_y) and rho_E from summary.json per_trajectory.",
        "% rho_div and eps_mean are not computed by the ablation: --. a +- b: mean +- population std across",
        "% trajectories. Bold: best per column and dataset (rho_E: closest to 1).",
        r"\begin{tabular}{@{}l" + "c" * len(MODE_ACCURACY_COLUMNS) + "@{}}",
        r"\toprule",
        "Mode & " + " & ".join(c[1] for c in MODE_ACCURACY_COLUMNS) + r" \\",
    ]
    for n in names:
        lines += [
            r"\midrule",
            rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\emph{{{DATASET_LABELS[n]}}}}} \\",
        ]
        stats = {
            m: {k: (float(np.mean(v)), float(np.std(v))) for k, v in res[n][m].items()}
            for m in FROZEN_MODES
        }
        flags = {
            key: best_flags([stats[m][key][0] for m in FROZEN_MODES], best)
            for key, _, _, _, best in MODE_ACCURACY_COLUMNS
            if key is not None
        }
        for i, m in enumerate(FROZEN_MODES):
            cells = [MODE_LABELS[m]]
            for key, _, scale, dig, _ in MODE_ACCURACY_COLUMNS:
                if key is None:
                    cells.append("--")
                    continue
                mean, std = stats[m][key]
                text = f"${scale * mean:.{dig}f} \\pm {scale * std:.{dig}f}$"
                cells.append(f"$\\mathbf{{{text[1:-1]}}}$" if flags[key][i] else text)
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def padding_penalty(s: dict, size: str = MAIN_SIZE) -> dict:
    """Local-mode RMSE of the last tile column along x and y over that of the
    core tiles of the same trajectories (UrbanTALES test), for zero-padded
    (n mod 32 = 16) and full last tiles, with the number of trajectories."""
    e = variants(s, "urbantales")[f"{size}_local"]["edges"]
    return {
        k: {
            "ratio": d[f"{k[0]}_last"]["ratio_to_core"],
            "trajectories": d["trajectories"],
        }
        for k, d in e.items()
    }


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


BASELINE_COLUMNS = [
    # (per-trajectory key, header, scale, digits, best, with std)
    ("nrmse_uvw", r"nRMSE (\%)", 100.0, 2, "min", True),
    ("rel_l2_w", r"$L_2^{\mathrm{rel}}(w)$ (\%)", 100.0, 1, "min", True),
    ("r2_w", r"$R^2_w$", 1.0, 3, "max", False),
    ("lsd_y", r"LSD$_y$ (dB)", 1.0, 2, "min", False),
    ("rho_E", r"$\rho_E$", 1.0, 2, "1", False),
]


def best_flags(values: list[float], best: str) -> list[bool]:
    if best == "min":
        b = np.nanmin(values)
    elif best == "max":
        b = np.nanmax(values)
    else:
        b = values[int(np.nanargmin([abs(v - float(best)) for v in values]))]
    return [v == b for v in values]


def baselines_table(s: dict, main_baseline: dict) -> str:
    """Size MAIN_SIZE against the best variant of every baseline method at its
    compression ratio, per dataset; the main table's baseline row is marked."""
    names = list(s["datasets"])
    size = MAIN_SIZE
    ratio = int(round(s["models"][size]["compression_ratio"]))
    ncol = len(BASELINE_COLUMNS)
    lines = [
        "% Autoencoder vs equal-compression baselines (compute_ae_ablation.py stages modes, baselines, pod; plot_ae_ablation.py).",
        f"% Size {size} against baselines with the same number of stored values per component (ratio {ratio}). Same",
        "% snapshots (12 per trajectory) and fluid cells. Baselines act on the AE input (standardised state, building",
        "% cells zero). Pooling factors = inverse kept DCT fraction per axis: 2x2x2.",
        "% POD: 2048 modes per 16x32x32 tile shared by u, v, w, fitted leave-one-trajectory-out on test snapshots",
        "% outside the evaluated ones (no training split locally); $^\\dagger$: on Barcelona the fit uses the other",
        "% trajectories of the same geometry, which favours POD.",
        "% a +- b: mean +- population std across trajectories. nRMSE: RMSE over u, v, w in % of U_in; L2rel(w) in %;",
        "% LSD_y: RMS over k of 10 log10(E_rec/E_true) and rho_E: energy ratio at wavelengths < 32 m (8 cells), both of",
        "% u + v + w on spanwise lines above the canopy (compute_ae.py). Bold: best per column (rho_E: closest to 1).",
        "% *: the baseline row of tables/ae_accuracy.tex (results/ae_ablation/main_baseline.json: the best baseline by",
        "% nRMSE, POD excluded on Barcelona). Full width.",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}l" + "c" * ncol * len(names) + "@{}}",
        r"\toprule",
        " & "
        + " & ".join(
            rf"\multicolumn{{{ncol}}}{{c}}{{{DATASET_LABELS[n]}}}" for n in names
        )
        + r" \\",
        "".join(
            rf"\cmidrule(lr){{{2 + ncol * i}-{1 + ncol * (i + 1)}}}"
            for i in range(len(names))
        ),
        r"Method & "
        + " & ".join([" & ".join(c[1] for c in BASELINE_COLUMNS)] * len(names))
        + r" \\",
        r"\midrule",
    ]
    rows = {
        n: [("ae", f"{size}_local")] + list(best_baselines(s, n, ratio).items())
        for n in names
    }
    methods = [m for m, _ in rows[names[0]]]
    cells: dict[str, list[str]] = {m: [] for m in methods}
    for n in names:
        vmap = dict(rows[n])
        main_variant = main_baseline.get(n, {}).get("variant")
        for j, (key, _, scale, dig, best, with_std) in enumerate(BASELINE_COLUMNS):
            means = [stat(s, n, vmap[m], key)["mean"] for m in methods]
            flags = best_flags(means, best)
            for m, f in zip(methods, flags):
                st = stat(s, n, vmap[m], key)
                if with_std:
                    std = scale * st["std"]
                    text = f"{scale * st['mean']:.{dig}f}{{\\scriptsize$\\pm${std:.{dig}f}}}"
                else:
                    text = f"{scale * st['mean']:.{dig}f}"
                text = bold(text, f)
                if j == 0 and m == "pod_tile" and n == "barcelona":
                    text += r"$^\dagger$"
                if j == 0 and vmap[m] == main_variant:
                    text += r"$^\ast$"
                cells[m].append(text)
    for m in methods:
        label = f"Autoencoder {size}" if m == "ae" else BASELINE_LABELS[m]
        lines.append(f"{label} & " + " & ".join(cells[m]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(cfg: DictConfig) -> None:
    out = pathlib.Path(cfg.results_dir) / "ae_ablation"
    tables = pathlib.Path(cfg.tables_dir)
    tables.mkdir(parents=True, exist_ok=True)
    s = read(out)
    path = out / "main_baseline.json"
    main_baseline = json.loads(path.read_text()) if path.exists() else {}
    (tables / "ae_modes.tex").write_text(modes_table(s))
    (tables / "ae_baselines.tex").write_text(baselines_table(s, main_baseline))
    pen = padding_penalty(s)
    print(
        f"{MAIN_SIZE} local, UrbanTALES test: last-tile RMSE / core-tile RMSE "
        + ", ".join(
            f"{k} {v['ratio']:.2f} (n = {v['trajectories']})" for k, v in pen.items()
        )
    )
    print(f"Saved autoencoder ablation tables in {tables}")


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
