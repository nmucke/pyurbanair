"""Generator table for manuscripts/scales_copy (unseen / seen UrbanTALES layouts).
--compact [--out PATH]: write only the single-column version of fm_seed_ensemble.tex (unseen layouts,
four of its columns, same cells) to PATH and nothing else."""

import argparse
import json
import pathlib

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument(
    "--compact",
    action="store_true",
    help="write only the compact single-column seed-ensemble table",
)
ap.add_argument(
    "--out",
    default="manuscripts/scales_copy_reduced/tables/fm_compact.tex",
    help="compact output path",
)
args = ap.parse_args()

S = json.loads(
    pathlib.Path("papers/SCALES_experiments/results/fm/summary.json").read_text()
)
OUT = pathlib.Path("manuscripts/scales_copy/tables/fm_seen_unseen.tex")
# (key, header, best, decimals, scale)
COLS = [
    ("profile_rmse", r"Mean prof.", r"(m\,s$^{-1}$) $\downarrow$", "min", 3, 1.0),
    ("rms_profile_rmse", r"RMS prof.", r"(m\,s$^{-1}$) $\downarrow$", "min", 3, 1.0),
    ("w1", r"$W_1$", r"(m\,s$^{-1}$) $\downarrow$", "min", 3, 1.0),
    ("lsd", r"LSD", r"(dB) $\downarrow$", "min", 2, 1.0),
    ("eratio_small_y_above_uvw", r"Small-eddy", r"energy (dB) $\to 0$", 0.0, 1, "db"),
    ("div_ratio", r"Divergence", r"ratio $\to 1$", 1.0, 2, 1.0),
    ("mean_rel_l2", r"Mean-vel.", r"error (\%) $\downarrow$", "min", 1, 100.0),
    ("short_var_ratio", r"Spread", r"ratio $\to 1$", 1.0, 2, 1.0),
]
# References (uDALES 30 s later, the autoencoder) and the generator; nothing is ranked.
ROWS = [
    ("real_shift6", r"\udales{}, $+30$\,s", False),
    ("ae_recon", "Autoencoder", False),
    ("generated", "Generator", False),
]


def vals(group, src, key, scale):
    v = [
        t["scalars"][src].get(key)
        for t in S["trajectories"]
        if src in t["scalars"] and (t["seen_in_training"] == (group == "seen"))
    ]
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return None
    return 10 * np.log10(np.array(v)) if scale == "db" else scale * np.array(v)


L = [
    "% Spin-up generator (lg_b_realistic, 50 Euler steps, decoded in local_blend; Small-eddy energy = 10 log10 rho_E per trajectory) on the UrbanTALES test set:",
    "% 12 snapshots x 4 draws per trajectory; source: papers/SCALES_experiments/results/fm/summary.json.",
    "% Mean +- population std across trajectories (per-trajectory values: seeds averaged).",
    r"\setlength{\tabcolsep}{1.5pt}",
    r"\begin{tabular}{@{}ll" + "c" * len(COLS) + "@{}}",
    r"\toprule",
    " & Source & " + " & ".join(c[1] for c in COLS) + r" \\",
    " & & " + " & ".join(c[2] for c in COLS) + r" \\",
]
for group in ("unseen", "seen"):
    n = S["num_trajectories"][group]
    L += [
        r"\midrule",
        rf"\multirow{{{len(ROWS)}}}{{*}}{{\rotatebox{{90}}{{{group.capitalize()}}}}}",
    ]
    cells = {}
    for key, _, _, best, d, scale in COLS:
        score = {}
        for src, _, ranked in ROWS:
            v = vals(group, src, key, scale)
            if v is None:
                cells[src, key] = "--"
                continue
            m = round(float(v.mean()), d) + 0.0  # no -0.0
            cells[src, key] = (f"{m:.{d}f}", f"{v.std():.{d}f}")
            if ranked:
                score[src] = m if best == "min" else abs(m - float(best))
        ranks = sorted(set(score.values()))
        for src, _, ranked in ROWS:
            c = cells[src, key]
            if c == "--":
                continue
            m, sd = c
            if src in score and score[src] == ranks[0]:
                cells[src, key] = rf"$\boldsymbol{{{m}}} \boldsymbol{{{{}}\pm {sd}}}$"
            elif src in score and len(ranks) > 1 and score[src] == ranks[1]:
                cells[src, key] = rf"\underline{{${m} \pm {sd}$}}"
            else:
                cells[src, key] = f"${m} \\pm {sd}$"
    for i, (src, label, _) in enumerate(ROWS):
        L.append(
            " & " + label + " & " + " & ".join(cells[src, k[0]] for k in COLS) + r" \\"
        )
        if i == 1:
            L.append(r"\cmidrule(l){2-" + str(len(COLS) + 2) + "}")
L += [r"\bottomrule", r"\end{tabular}", ""]
if not args.compact:
    OUT.write_text("\n".join(L))
    print(OUT.read_text())


# ---------------------------------------------------------------------------
# Appendix: generator vs the uDALES seed ensemble, unseen / seen layouts.
E = json.loads(
    pathlib.Path(
        "papers/SCALES_experiments/results/fm_ensemble/summary.json"
    ).read_text()
)
# Two groups of four columns side by side: (key, header, unit, decimals[, scale]).
PANELS = [
    (
        "Ensemble statistics",
        [
            ("rmse_mu_half", r"RMSE$_\mu$", r"(m\,s$^{-1}$) $\downarrow$", 3),
            ("ssr", r"Spread-skill", r"SSR $\to 1$", 2),
            ("ri_speed", r"Rank reliab.", r"RI $\downarrow$", 2),
            ("ed", r"Energy dist.", r"$\mathrm{ED}_{\mathrm{rel}}$ $\downarrow$", 3),
        ],
    ),
    (
        "Single-state distributions and spectra",
        [
            (
                "pdf_w1_vel",
                r"Velocity PDF",
                r"$W_1$ ($10^{-2}$) $\downarrow$",
                2,
                100.0,
            ),
            ("pdf_w1_vort", r"Vorticity PDF", r"$W_1$ $\downarrow$", 3),
            ("spec_lsd", r"Spectral", r"LSD (dB) $\downarrow$", 2),
            ("vortex_volume_ratio", r"Vortex vol.", r"ratio $\to 1$", 2),
        ],
    ),
]
COLS = [c for _, cols in PANELS for c in cols]
# Spectral LSD with the definition of the autoencoder tables (single-state spanwise spectra of u+v+w on the
# levels above the buildings, log-binned; compute_fm_lsd.py), in place of summary.json's spec_lsd
# (fluctuations about the ensemble mean at 2 m and k_c), which stays in summary.json.
LSD = json.loads(
    pathlib.Path(
        "papers/SCALES_experiments/results/fm_ensemble/lsd_single.json"
    ).read_text()
)["summary"]
LSD_SRC = {"udales": "real", "autoencoder": "ae_recon", "generator": "generated"}
EROWS = [
    ("udales", r"\udales{} (floor)"),
    ("autoencoder", "Autoencoder"),
    ("generator", "Generator"),
]
UNDEFINED = {("udales", "ri_speed")}


def ecell(group, src, key, d, *sc):
    v = (
        LSD[group][LSD_SRC[src]]["spec_lsd"]
        if key == "spec_lsd"
        else E[group][src].get(key)
    )
    f = sc[0] if sc else 1.0
    return (
        "--"
        if v is None or (src, key) in UNDEFINED
        else f"${f * v[0] + 0.0:.{d}f} \\pm {f * v[1]:.{d}f}$"
    )


M = [
    "% Generator vs uDALES seed ensemble; source: papers/SCALES_experiments/results/fm_ensemble/summary.json",
    "% (compute_fm_ensemble.py, decoded in local_blend). 63/64 uDALES members, 64 draws (50 Euler steps) per geometry,",
    "% conditioned on the members' constant inflow. RMSE_mu, ED and every single-state column: matched halves",
    "% (8 splits; uDALES = half vs half, the sampling floor); SSR, RI: all members (uDALES SSR: half vs half).",
    "% Spectral LSD: lsd_single.json (compute_fm_lsd.py; single-state spectra above the buildings, as the autoencoder tables).",
    "% --: zero or undefined by construction. Mean +- population std across geometries.",
    r"\setlength{\tabcolsep}{2pt}",
    r"\begin{tabular}{@{}ll" + "c" * len(COLS) + "@{}}",
    r"\toprule",
]
heads, rules, c0 = [], [], 3
for title, cols in PANELS:
    heads.append(rf"\multicolumn{{{len(cols)}}}{{c}}{{{title}}}")
    rules.append(rf"\cmidrule(lr){{{c0}-{c0 + len(cols) - 1}}}")
    c0 += len(cols)
M += [
    " & & " + " & ".join(heads) + r" \\",
    "".join(rules),
    " & Source & " + " & ".join(c[1] for c in COLS) + r" \\",
    " & & " + " & ".join(c[2] for c in COLS) + r" \\",
]
for group in ("unseen", "seen"):
    M += [
        r"\midrule",
        rf"\multirow{{{len(EROWS)}}}{{*}}{{\rotatebox{{90}}{{{group.capitalize()}}}}}",
    ]
    for src, label in EROWS:
        cells = [ecell(group, src, key, d, *sc) for key, _, _, d, *sc in COLS]
        M.append(" & " + label + " & " + " & ".join(cells) + r" \\")
M += [r"\bottomrule", r"\end{tabular}", ""]
if not args.compact:
    (OUT.parent / "fm_seed_ensemble.tex").write_text("\n".join(M))
    print("\n".join(M))
else:
    # Compact version: unseen layouts only, four of the columns above (same cells); a fifth (vortex volume) does not fit.
    CK = ["rmse_mu_half", "ssr", "pdf_w1_vel", "spec_lsd"]
    CC = [c for k in CK for c in COLS if c[0] == k]
    C = [
        "% Compact version of fm_seed_ensemble.tex (papers/SCALES_experiments/make_fm_table_scales_copy.py --compact):",
        "% unseen UrbanTALES layouts only. Source: papers/SCALES_experiments/results/fm_ensemble/summary.json",
        "% (compute_fm_ensemble.py, decoded in local_blend) and lsd_single.json (spectral LSD, compute_fm_lsd.py).",
        "% RMSE_mu and the single-state columns: matched halves (uDALES = half vs half, the sampling floor); SSR: all members.",
        "% Mean +- population std across geometries. Tighter column and +- spacing than the full table to fit one column.",
        r"\setlength{\tabcolsep}{1.5pt}\medmuskip=1mu",
        r"\begin{tabular}{@{}l" + "c" * len(CC) + "@{}}",
        r"\toprule",
        "Source & " + " & ".join(c[1] for c in CC) + r" \\",
        " & " + " & ".join(c[2] for c in CC) + r" \\",
        r"\midrule",
    ]
    C += [
        label
        + " & "
        + " & ".join(ecell("unseen", src, key, d, *sc) for key, _, _, d, *sc in CC)
        + r" \\"
        for src, label in EROWS
    ]
    C += [r"\bottomrule", r"\end{tabular}", ""]
    out = pathlib.Path(args.out)
    out.write_text("\n".join(C))
    print(out.read_text())
