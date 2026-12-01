"""Autoencoder table for manuscripts/scales_copy: POD and the S / B autoencoders in
local mode, unseen / seen UrbanTALES layouts. Bold / underline: best / second best.
Source: results/ae_ablation (cache/urbantales/<variant>/traj_XX.npz, summary.json),
12 evenly spaced snapshots per trajectory; seen flags from results/ae/<model>/urbantales.
Divergence ratio and mean-velocity error: results_local_blend / results_local12 (compute_ae.py on the
same 12 snapshots, decoded fields); -- where those were not computed (POD, global mode).
--compact [--out PATH]: write only the single-column version (nRMSE and small-eddy energy, unseen | seen;
same cells as the full table) to PATH and nothing else."""

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from compute_ae import log_spectral_distance_logk

ap = argparse.ArgumentParser()
ap.add_argument(
    "--compact", action="store_true", help="write only the compact single-column table"
)
ap.add_argument(
    "--out",
    default="manuscripts/scales_copy_reduced/tables/ae_compact.tex",
    help="compact output path",
)
args = ap.parse_args()

R = pathlib.Path("papers/SCALES_experiments/results")
OUT = pathlib.Path("manuscripts/scales_copy/tables/ae_seen_unseen.tex")
SEEN = [
    t["seen_in_training"]
    for t in json.loads(
        (R / "ae/tadpole_ae_b_realistic/urbantales/summary.json").read_text()
    )["trajectories"]
]
ROWS = [
    ("pod_tile_r8_2048", r"POD (8$\times$)"),
    ("S_local", r"AE S (16$\times$)"),
    ("B_local", r"AE B (8$\times$)"),
]
# compute_ae.py runs on the decoded fields, per (dataset, variant): div_ratio, mean_rel_l2.
FIELDS = {
    "S_local_blend": "results_local_blend/ae/tadpole_ae_s_realistic",
    "B_local_blend": "results_local_blend/ae/tadpole_ae_b_realistic",
    "B_local": "results_local12/ae/tadpole_ae_b_realistic",
    "S_local": "results_local12/ae/tadpole_ae_s_realistic",
}
# (key, header, unit, best, decimals)
COLS = [
    ("l2rel", r"$L_2^{\mathrm{rel}}$", r"(\%) $\downarrow$", "min", 2),
    ("nrmse", r"nRMSE", r"(\%) $\downarrow$", "min", 2),
    ("r2", r"$R^2$", r"$\uparrow$", "max", 3),
    ("lsd", r"LSD", r"(dB) $\downarrow$", "min", 2),
    ("small_db", r"Small-eddy", r"energy (dB) $\to 0$", 0.0, 2),
    ("div_ratio", r"Divergence", r"ratio $\to 1$", 1.0, 2),
    ("mean_err", r"Mean-vel.", r"error (\%) $\downarrow$", "min", 2),
]

SMALL_EDDY_BAND_M = (16.0, 32.0)  # wavelengths lo <= lambda < hi along y


def small_eddy_db(z):
    """Small-eddy energy (dB): energy of u + v + w at spanwise wavelengths of 16-32 m on the levels
    above the buildings (the cache's fully fluid y-line spectra, summed over lines and snapshots)
    relative to uDALES'. The same definition as compute_rollout_small_eddy.py."""
    k, et, er = z["k_y"], z["spec_y_true"].sum(0), z["spec_y_recon"].sum(0)
    lo, hi = SMALL_EDDY_BAND_M
    sel = (k > 2 * np.pi / hi) & (k <= 2 * np.pi / lo * (1 + 1e-9))
    return 10 * np.log10(er[sel].sum() / et[sel].sum())


def per_traj(variant, ds="urbantales"):
    files = sorted((R / "ae_ablation/cache" / ds / variant).glob("traj_*.npz"))
    per = json.loads((R / "ae_ablation/summary.json").read_text())["datasets"][ds][
        "variants"
    ][variant]["per_trajectory"]
    assert len(files) == len(per), (ds, variant)
    fields = [None] * len(per)
    if variant in FIELDS:
        fields = [
            t["metrics"]
            for t in json.loads(
                (R.parent / FIELDS[variant] / ds / "summary.json").read_text()
            )["trajectories"]
        ]
        assert len(fields) == len(per) and all(
            np.isclose(f["nrmse_uvw"], p["nrmse_uvw"], rtol=1e-3)
            for f, p in zip(fields, per)
        ), variant
    out = []
    for f, p, fd in zip(files, per, fields):
        z = np.load(f)
        # LSD on log-spaced k bins, from the spanwise spectra summed over u, v, w (as lsd_y in compute_ae_ablation.py).
        n = float(z["spec_y_lines"])
        lsd = log_spectral_distance_logk(
            z["k_y"],
            z["spec_y_recon"].sum(0, keepdims=True) / n,
            z["spec_y_true"].sum(0, keepdims=True) / n,
        )[0]
        l2 = np.sqrt(z["snap_sse"][:, :3].sum(1) / z["snap_sum2"][:, :3].sum(1)).mean()
        ss_tot = (z["sum2"][:3] - z["sum"][:3] ** 2 / z["count"][:3]).sum()
        out.append(
            {
                "l2rel": 100 * l2,
                "r2": 1 - z["sse"][:3].sum() / ss_tot,
                "nrmse": 100 * p["nrmse_uvw"],
                "lsd": lsd,
                "small_db": small_eddy_db(z),
                "div_ratio": fd["div_ratio"] if fd else np.nan,
                "mean_err": 100 * fd["mean_rel_l2"] if fd else np.nan,
            }
        )
    return out


def cells_for(rows, vals, idx=None):
    """Formatted cells {(variant, key): tex}; ranks only the rows that have the value."""
    cells = {}
    for key, _, _, best, d in COLS:
        txt, score = {}, {}
        for v, _ in rows:
            x = np.array(
                [t[key] for i, t in enumerate(vals[v]) if idx is None or i in idx]
            )
            if not np.isfinite(x).all():
                continue
            m = round(float(x.mean()), d) + 0.0  # no -0.0
            txt[v] = (f"{m:.{d}f}", f"{x.std():.{d}f}")
            score[v] = (
                m if best == "min" else (-m if best == "max" else abs(m - float(best)))
            )
        ranks = sorted(set(score.values()))
        for v, _ in rows:
            if v not in txt:
                cells[v, key] = "--"
                continue
            m, sd = txt[v]
            if score[v] == ranks[0] and len(score) > 1:
                cells[v, key] = rf"$\boldsymbol{{{m}}} \boldsymbol{{{{}}\pm {sd}}}$"
            elif len(score) > 2 and score[v] == ranks[1]:
                cells[v, key] = rf"\underline{{${m} \pm {sd}$}}"
            else:
                cells[v, key] = f"${m} \\pm {sd}$"
    return cells


data = {v: per_traj(v) for v, _ in ROWS}
if args.compact:
    # Compact version of ae_seen_unseen.tex: the same cells (ranked among all rows per group), nRMSE unseen / seen and small-eddy energy unseen.
    groups = {
        g: cells_for(ROWS, data, [i for i, s in enumerate(SEEN) if s == (g == "seen")])
        for g in ("unseen", "seen")
    }
    # (key, group): four mean +- std columns are too wide for one column, so small-eddy energy on unseen only.
    CC = [("nrmse", "unseen"), ("nrmse", "seen"), ("small_db", "unseen")]
    C = [
        "% Compact version of ae_seen_unseen.tex (papers/SCALES_experiments/make_ae_table_scales_copy.py --compact);",
        "% source: results/ae_ablation, UrbanTALES test, 12 evenly spaced snapshots per trajectory, decoded in local mode.",
        "% Small-eddy energy: 10 log10 of the energy of u+v+w at wavelengths of 16-32 m along y above the buildings over uDALES'.",
        f"% Mean +- population std across trajectories ({SEEN.count(False)} unseen, {SEEN.count(True)} seen layouts); bold / underline: best / second best per group.",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lccc@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{nRMSE (\%) $\downarrow$} & Small-eddy (dB) $\to 0$ \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-4}",
        r"Model & Unseen & Seen & Unseen \\",
        r"\midrule",
    ]
    for v, label in ROWS:
        C.append(label + " & " + " & ".join(groups[g][v, k] for k, g in CC) + r" \\")
    C += [r"\bottomrule", r"\end{tabular}", ""]
    out = pathlib.Path(args.out)
    out.write_text("\n".join(C))
    print(out.read_text())
    sys.exit()
L = [
    "% UrbanTALES test, 12 evenly spaced snapshots per trajectory; autoencoders frozen (trained in local mode),",
    "% decoded in local mode, posterior mean. Source: results/ae_ablation (POD: pod_tile_r8_2048, fitted per",
    "% trajectory on the other 9 test trajectories). Small-eddy energy: 10 log10 of the energy of u+v+w at wavelengths of",
    "% 16-32 m along y above the buildings over uDALES', per trajectory. LSD on 10 log-spaced k bins per decade (spanwise spectra). Divergence ratio and mean-velocity error from",
    "% results_local12 (compute_ae.py, same snapshots); not computed for POD: --.",
    "% Mean +- population std across trajectories; bold / underline: best / second best per group.",
    r"\setlength{\tabcolsep}{3pt}",
    r"\begin{tabular}{@{}ll" + "c" * len(COLS) + "@{}}",
    r"\toprule",
    " & Model & " + " & ".join(c[1] for c in COLS) + r" \\",
    " & & " + " & ".join(c[2] for c in COLS) + r" \\",
]
for group in ("unseen", "seen"):
    idx = [i for i, s in enumerate(SEEN) if s == (group == "seen")]
    L += [
        r"\midrule",
        rf"\multirow{{{len(ROWS)}}}{{*}}{{\rotatebox{{90}}{{{group.capitalize()}}}}}",
    ]
    cells = cells_for(ROWS, data, idx)
    for v, label in ROWS:
        L.append(
            " & " + label + " & " + " & ".join(cells[v, c[0]] for c in COLS) + r" \\"
        )
L += [r"\bottomrule", r"\end{tabular}", ""]
OUT.write_text("\n".join(L))
print(OUT.read_text())


# ---------------------------------------------------------------------------
# Appendix: spatial modes of AE B (local / blended / global), UrbanTALES and Barcelona.
MODES = [("B_local", "local"), ("B_local_blend", "blended"), ("B_global", "global")]
DATASETS = [("urbantales", "UrbanTALES test"), ("barcelona", "Barcelona (zero-shot)")]


M = [
    "% Spatial modes of autoencoder B (trained in local mode, 16x32x32 tiles, frozen), posterior mean;",
    "% 12 evenly spaced snapshots per trajectory. Source: results/ae_ablation (cache/<dataset>/B_<mode>, summary.json).",
    "% Small-eddy energy: 10 log10 of the energy of u+v+w at wavelengths of 16-32 m along y above the buildings over uDALES', per trajectory. LSD on 10 log-spaced k bins per decade (spanwise spectra). Divergence ratio and mean-velocity error from results_local12 /",
    "% results_local_blend (compute_ae.py, same snapshots); not computed for the global mode: --.",
    "% Mean +- population std across trajectories; bold / underline: best / second best per dataset.",
    r"\setlength{\tabcolsep}{3pt}",
    r"\begin{tabular}{@{}l" + "c" * len(COLS) + "@{}}",
    r"\toprule",
    "Mode & " + " & ".join(c[1] for c in COLS) + r" \\",
    " & " + " & ".join(c[2] for c in COLS) + r" \\",
]
for ds, title in DATASETS:
    M += [
        r"\midrule",
        rf"\multicolumn{{{len(COLS) + 1}}}{{@{{}}l}}{{\emph{{{title}}}}} \\",
    ]
    vals = {v: per_traj(v, ds) for v, _ in MODES}
    cells = cells_for(MODES, vals)
    for v, label in MODES:
        M.append(label + " & " + " & ".join(cells[v, c[0]] for c in COLS) + r" \\")
M += [r"\bottomrule", r"\end{tabular}", ""]
(OUT.parent / "ae_modes_accuracy.tex").write_text("\n".join(M))
print("\n".join(M))
