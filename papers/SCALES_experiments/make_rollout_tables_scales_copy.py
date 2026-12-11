"""Rollout tables for manuscripts/scales_copy: best bold, second underlined (models only).

    python papers/SCALES_experiments/make_rollout_tables_scales_copy.py           # tables/rollout.tex (Table 4), rollout_full.tex
    python papers/SCALES_experiments/make_rollout_tables_scales_copy.py starts    # tables/rollout_starts.tex

Default: Table 4 (UrbanTALES, unseen and seen together; Barcelona zero-shot and fine-tuned; Paris zero-shot; models
only) and the appendix table rollout_full.tex (unseen and seen separate, with the references Persistence and Time
mean). Paris: three uDALES seeds of one domain, one trajectory each, computed by compute_paris_table.py with the
same definitions (<PARIS_CACHE>/<case>/table_fields.json, table_starts.json), see paris_res.
`starts`: SCALES from three start states (uDALES' spun-up start frame, a generator sample, uDALES' cold
start), from compute_rollout_extra.py's start-state summary (<EXTRA>/<setup>/start_states.json and
start_states_curves.nc: reductions of the long rollouts, every row computed the same way) on UrbanTALES and
Barcelona, and from compute_paris_table.py on Paris (SCALES and SCALES-S; first 50 steps from the full fields,
second half from the long-rollout reductions).
"""

import json
import pathlib
import sys

import numpy as np
from omegaconf import OmegaConf

sys.path.insert(0, "papers/SCALES_experiments")
import plot_rollout as p

# (key, label, best, _, scale): the manuscript's row names; ped_speed is not shown.
ROWS = [
    ("nrmse@L5", r"nRMSE, 25\,s (\%)", "min", 3, 1.0),
    ("nrmse@L10", r"nRMSE, 50\,s (\%)", "min", 3, 1.0),
    ("nrmse@win", r"nRMSE (\%)", "min", 3, 1.0),
    ("nrmse_ped@win", r"nRMSE$_{2\,\mathrm{m}}$ (\%)", "min", 3, 1.0),
    ("acc_full@win", r"Anomaly correlation", "max", 2, 1.0),
    ("t_acc", r"Decorrelation time (s)", "max", 3, 1.0),
    # aligned:<name>: compute_rollout_aligned.py, the definitions of the autoencoder tables. They replace
    # stat:mean_u_rmse and stat:tke_rmse (u only, in units of the canopy-top velocity) and
    # stat:spectra_db_u_mid (u at the canopy top), which stay in per_sample/.
    ("aligned:mean_rel_l2", r"Mean-vel.\ error (\%)", "min", 2, 100.0),
    ("aligned:tke_rel_l2", r"TKE error (\%)", "min", 2, 100.0),
    ("aligned:small_eddy_db", r"Small-eddy energy (dB)", 0.0, 1, 1.0),
    ("lambda_ratio", r"Eddy-size ratio", 1.0, 3, 1.0),
    ("div_ratio", r"Divergence ratio", 1.0, 2, 1.0),
]
R = pathlib.Path("papers/SCALES_experiments/results/rollout")
OUT = pathlib.Path("manuscripts/scales_copy/tables")
NOTE = [
    "% Mean +- population std across trajectories; bold/underline: best/second-best model (references excluded),",
    "% ranked on the printed mean (distance to the target for ->0 / ->1 rows); ties share the mark.",
]


def dec(k, m):
    if k in ("t_acc", "spinup"):
        return 0
    if k.startswith("nrmse") or k.startswith("aligned:"):
        return 1
    return 2 if abs(m) >= 0.1 else 3


def marker(best):
    return (
        {"min": r"$\downarrow$", "max": r"$\uparrow$"}[best]
        if isinstance(best, str)
        else rf"$\to{float(best):g}$"
    )


def fmt(m, sd, first, second):
    """One cell: mean, std in script size."""
    body = rf"\boldsymbol{{{m}}}" if first else m
    sdb = rf"\boldsymbol{{{{}}\pm {sd}}}" if first else rf"\pm {sd}"
    t = rf"${body}\,{{\scriptstyle {sdb}}}$"
    return rf"\underline{{{t}}}" if second else t


def aligned(res, key, source):
    """(sample,) statistic of compute_rollout_aligned.py (aligned.nc); NaN where a source has none."""
    ds = res["aligned"]
    if source not in ds["source"].values:
        return np.full(ds.sizes["sample"], np.nan)
    return ds[key].sel(source=source).values


def align(res, run_dir):
    """One definition per metric, as in the autoencoder tables: the nRMSE of every lead in units of that
    snapshot's inflow speed U_n (skill/ stores it in units of the trajectory-mean inflow speed u_in), and the
    divergence ratio from the RMS divergence pooled over the leads (plot_rollout: ratio of the lead means).
    """
    import xarray as xr

    ds = res["aligned"] = xr.load_dataset(run_dir / "aligned.nc")
    assert list(ds["sample"].values) == list(res["per"]["sample"].values)
    scale = res["u_in"][:, None] / ds["inflow_speed"].values  # (sample, lead)
    skill = res["skill"]
    for v in ("nrmse", "nrmse_ped"):
        skill[v] = skill[v] * xr.DataArray(scale, dims=("sample", "lead"))
    res["skill"] = skill
    return res


def div_ratio(res, source):
    per = res["per"]
    if source not in per["source"].values:
        return np.full(per.sizes["sample"], np.nan)
    rms = lambda s: np.sqrt(
        (per["divergence_rms"].sel(source=s).values ** 2).mean(axis=1)
    )
    return rms(source) / rms(p.TRUTH)


def table_values(res, k, s):
    if "table" in res:
        return res["table"][k][s]  # precomputed (sample,) values (start-state table)
    if k.startswith("aligned:"):
        return aligned(res, k[8:], s)
    if k == "div_ratio":
        return div_ratio(res, s)
    return p.values(res, k, s)


def cells(res, row, cols):
    """Cells of one metric row for cols = [(source, trajectory idx, group)]; models are ranked within each group."""
    k, _, best, _, scale = row
    txt, score = [], {}
    for j, (s, idx, g) in enumerate(cols):
        v = scale * table_values(res, k, s)[idx]
        bad = (
            (k in p.NO_REFERENCE and s == p.PERSISTENCE)
            or (s == p.FLOOR and not (k.startswith("stat:") or k == "ped_speed"))
            or (s == p.TIMEMEAN and not k.startswith("nrmse"))
        )
        if bad or not np.isfinite(v).all():
            txt.append(None)
            continue
        m = float(np.mean(v))
        d = dec(k, m)
        mr = round(m, d)
        if (k, s) in res.get("censored", {}):  # lower bounds (start-state table)
            ge = bool(res["censored"][(k, s)][idx].any())
        else:
            ge = (
                k == "t_acc"
                and s != p.TIMEMEAN
                and bool(
                    p.acc_horizon(
                        res["skill"]["acc_full"].sel(source=s).values,
                        res["per"]["lead_time"].values,
                        0.5,
                    )[1][idx].any()
                )
            )
        txt.append(((r"\geq " if ge else "") + f"{mr:.{d}f}", f"{np.std(v):.{d}f}"))
        if s in res["labels"] and k not in res.get("unranked", ()):
            score[j] = (
                g,
                (
                    mr
                    if best == "min"
                    else (-mr if best == "max" else abs(mr - float(best)))
                ),
            )
    out = []
    for j, t in enumerate(txt):
        if t is None:
            out.append("--")
            continue
        ranks = sorted({sc for g, sc in score.values() if g == cols[j][2]})
        first = j in score and score[j][1] == ranks[0]
        second = j in score and len(ranks) > 1 and score[j][1] == ranks[1] and not first
        out.append(fmt(*t, first, second))
    return out


# Column heads (metrics as columns).
HEADS = {
    "nrmse@L5": r"nRMSE\\25\,s (\%)",
    "nrmse@L10": r"nRMSE\\50\,s (\%)",
    "nrmse@win": r"nRMSE\\(\%)",
    "nrmse_ped@win": r"nRMSE$_{2\,\mathrm{m}}$\\(\%)",
    "acc_full@win": r"Anomaly\\corr.",
    "t_acc": r"Decorr.\\time (s)",
    "aligned:mean_rel_l2": r"Mean-vel.\\err. (\%)",
    "aligned:tke_rel_l2": r"TKE\\err. (\%)",
    "aligned:small_eddy_db": r"Small-eddy\\energy (dB)",
    "lambda_ratio": r"Eddy-size\\ratio",
    "div_ratio": r"Div.\\ratio",
    # start-state table
    "nrmse@start": r"nRMSE\\(\%)",
    "spinup": r"Spin-up\\time (s)",
    "nrmse@first": r"nRMSE\\(\%)",
    "nrmse_ped@first": r"nRMSE$_{2\,\mathrm{m}}$\\(\%)",
    "acc@first": r"Anomaly\\corr.",
    "nrmse@late": r"nRMSE\\(\%)",
    "aligned:mean_rel_l2@late": r"Mean-vel.\\err. (\%)",
    "aligned:tke_rel_l2@late": r"TKE\\err. (\%)",
    "acc@late": r"Anomaly\\corr.",
    "fe_ratio@late": r"Fluct.\\energy",
}


def transposed(blocks, source_note, sep="2pt", rows=ROWS, groups=None, extra=None):
    """Sources as rows, metrics as columns. blocks = [(label, res, entries, n_models)] are row blocks with a rotated
    label; entries = [(name, source, trajectory idx, rank group)] or None (a small vertical gap), the first n_models
    are models, the rest references below a light rule. Models of one res are ranked within their rank group.
    groups = [(title, n_columns)]: an optional header row spanning consecutive metric columns.
    extra = (head, cells): an optional last column of given cells, one per entry (unranked).
    """
    L = [
        f"% {source_note}",
        *NOTE,
        rf"\setlength{{\tabcolsep}}{{{sep}}}",
        r"\begin{tabular}{@{}ll" + "c" * (len(rows) + bool(extra)) + "@{}}",
        r"\toprule",
    ]
    if groups:
        edges = np.cumsum([3] + [n for _, n in groups])
        L += [
            " & & "
            + " & ".join(rf"\multicolumn{{{n}}}{{c}}{{{t}}}" for t, n in groups)
            + r" \\",
            " ".join(
                rf"\cmidrule(lr){{{a}-{b - 1}}}" for a, b in zip(edges[:-1], edges[1:])
            ),
        ]
    L += [
        " & & "
        + " & ".join(rf"\shortstack{{{HEADS[r[0]]}\\{marker(r[2])}}}" for r in rows)
        + (f" & {extra[0]}" if extra else "")
        + r" \\",
        r"\midrule",
    ]
    flat = [(res, e) for _, res, entries, _ in blocks for e in entries if e]
    out = [None] * len(flat)
    for r in {id(res): res for res, _ in flat}.values():
        js = [j for j, (res, _) in enumerate(flat) if res is r]
        M = [cells(r, row, [flat[j][1][1:] for j in js]) for row in rows]
        for c, j in enumerate(js):
            out[j] = [m[c] for m in M]
    j = 0
    for bi, (label, _, entries, n_models) in enumerate(blocks):
        n, si = sum(e is not None for e in entries), 0
        for e in entries:
            if e is None:
                L.append(r"\addlinespace[2pt]")
                continue
            lab = (
                rf"\multirow{{{n}}}{{*}}{{\rotatebox[origin=c]{{90}}{{{label}}}}}"
                if si == 0
                else ""
            )
            L.append(
                " & ".join([lab, e[0], *out[j], *([extra[1][j]] if extra else [])])
                + r" \\"
            )
            j += 1
            si += 1
            if si == n_models < n:
                L.append(rf"\cmidrule(l){{2-{len(rows) + 2 + bool(extra)}}}")
        L.append(r"\midrule" if bi < len(blocks) - 1 else r"\bottomrule")
    L += [r"\end{tabular}", ""]
    return "\n".join(L)


# Start-state table: (key, _, best, _, scale) as ROWS; values precomputed by start_state_res / paris_res (already in %).
ROWS_STARTS = [
    (k, "", b, 0, 1.0)
    for k, b in (
        ("nrmse@start", "min"),
        ("spinup", "min"),
        ("nrmse@L5", "min"),
        ("nrmse@L10", "min"),
        ("nrmse@first", "min"),
        ("nrmse_ped@first", "min"),
        ("acc@first", "max"),
        ("nrmse@late", "min"),
        ("acc@late", "max"),
        ("fe_ratio@late", 1.0),
        ("aligned:mean_rel_l2@late", "min"),
        ("aligned:tke_rel_l2@late", "min"),
    )
]
GROUPS_STARTS = [
    ("Start state", 2),
    (r"First 50 steps (250\,s)", 5),
    ("Second half of the rollout", 5),
]
STARTS = ("uDALES", "generated", "cold")  # start kinds, as named in start_states.json
FIRST = 50  # leads of the early window (as Table 4)
EXTRA = pathlib.Path(
    "papers/SCALES_experiments/results/rollout_figs/summary/rollout_extra"
)
SPINUP_TOLERANCE = 0.1  # as compute_rollout_extra.py


def spinup_time(curve, reference, tol=SPINUP_TOLERANCE):
    """compute_rollout_extra.spinup_time: lead time [s] from which `curve` stays within a relative `tol` of
    `reference` to the end; 0 if from the first lead on, None if the last lead is still outside.
    """
    ok = np.isfinite(curve) & np.isfinite(reference)
    outside = np.flatnonzero(np.abs(curve[ok] / reference[ok] - 1) > tol)
    if len(outside) == 0:
        return 0.0
    return None if outside[-1] == ok.sum() - 1 else 5.0 * (int(outside[-1]) + 2)


def start_state_res(setup_dir, steppers):
    """res for transposed() from a start-state summary: (traj,) values of the ROWS_STARTS keys for the sources
    "<stepper>|<start kind>". Generator starts: the mean over the draws of each trajectory. Spin-up time: of the
    fluctuation energy (start_states.json `spinup`), censored at the last lead when never reached.
    """
    import xarray as xr

    js = json.loads((setup_dir / "start_states.json").read_text())
    c = xr.load_dataset(setup_dir / "start_states_curves.nc")
    lo, hi = js["meta"]["late_leads"]
    first, late = c.lead <= FIRST, (c.lead >= lo) & (c.lead <= hi)
    rms = lambda v, m: np.sqrt((v.isel(lead=m.values) ** 2).mean("lead")).values
    table, censored = {k: {} for k, *_ in ROWS_STARTS}, {}
    for stepper in steppers:
        for kind in STARTS:
            pre = {
                "uDALES": "uDALES init",
                "generated": "generated init",
                "cold": "cold init",
            }[kind]
            srcs = [
                s
                for s in js["sources"]
                if s.rsplit(" (", 1)[0] == stepper
                and s.rsplit(" (", 1)[1].startswith(pre)
            ]
            inits = [k for k in js["init"] if k.startswith(pre)]
            assert srcs and (kind == "uDALES" or len(inits) == len(srcs)), (
                stepper,
                kind,
                srcs,
                inits,
            )
            per = {}
            for s in srcs:
                cs = c.sel(source=s)
                spin = np.array(
                    [np.nan if t is None else t for t in js["spinup"][s]["fe"]], float
                )
                per.setdefault("censored", []).append(np.isnan(spin))
                vals = {
                    "spinup": np.where(np.isnan(spin), float(c.lead_time_s[-1]), spin),
                    "nrmse@L5": cs.nrmse.sel(lead=5).values,
                    "nrmse@L10": cs.nrmse.sel(lead=10).values,
                    "nrmse@first": rms(cs.nrmse, first),
                    "nrmse_ped@first": rms(cs.nrmse_ped, first),
                    "acc@first": cs.acc.isel(lead=first.values).mean("lead").values,
                    "nrmse@late": rms(cs.nrmse, late),
                    "acc@late": cs.acc.isel(lead=late.values).mean("lead").values,
                    "fe_ratio@late": cs.fe_ratio.isel(lead=late.values)
                    .mean("lead")
                    .values,
                    "aligned:mean_rel_l2@late": 100
                    * np.array(js["scalars"][s]["mean_rel_l2"]["per_traj"]),
                    "aligned:tke_rel_l2@late": 100
                    * np.array(js["scalars"][s]["tke_rel_l2"]["per_traj"]),
                }
                for k, v in vals.items():
                    per.setdefault(k, []).append(np.asarray(v, float))
            per["nrmse@start"] = (
                [np.zeros(c.sizes["traj"])]
                if kind == "uDALES"
                else [
                    np.array(js["init"][k]["nrmse"]["per_traj"], float) for k in inits
                ]
            )
            key = f"{stepper}|{kind}"
            for k in table:
                table[k][key] = np.mean(per[k], axis=0)
            censored[("spinup", key)] = np.any(per["censored"], axis=0)
    return {
        "labels": list(table["spinup"]),
        "table": table,
        "censored": censored,
        "unranked": ("nrmse@start", "spinup"),
        "traj": [int(t) for t in c.traj.values],
        "late_s": (
            float(c.lead_time_s.sel(lead=lo)),
            float(c.lead_time_s.sel(lead=hi)),
        ),
    }


# Paris: compute_paris_table.py's per-case results (one trajectory per case, every model zero-shot), computed with
# the definitions of the other blocks: table_fields.json (leads 1..FIRST of the full fields: per-lead nRMSE in % of
# U_n, ACC, integral length, RMS divergence; mean-velocity, TKE and small-eddy errors) and table_starts.json (the
# per-rollout reduction curves of all leads, the late-window block statistics, the spin-up and start-state nRMSE).
PARIS = tuple(  # the cases of configs/scales.yaml `rollout_extra.paris.cases`
    OmegaConf.load(
        "papers/SCALES_experiments/configs/scales.yaml"
    ).rollout_extra.paris.cases
)
PARIS_CACHE = pathlib.Path("papers/SCALES_experiments/results/rollout_figs/paris")
PARIS_KINDS = {
    ", generator start": "generated",
    ", cold start": "cold",
}  # display-name suffix -> start kind


def paris_res(cache=PARIS_CACHE):
    """res for transposed(): (case,) values of the ROWS and ROWS_STARTS keys per source (display names, e.g.
    "SCALES", "SCALES, generator start"; Persistence as p.PERSISTENCE, the time mean as p.TIMEMEAN), NaN where not
    defined. First-window columns aggregated over the leads as p.values (nRMSE: RMS, ACC: mean, decorrelation time:
    p.acc_horizon, censored at the window end; eddy-size ratio: ratio of the lead means; divergence ratio: as
    div_ratio); late columns over the start-state summary's late leads as start_state_res; spin-up time against the
    same stepper from the uDALES start frame, censored at the last lead."""
    rename = {"Persistence": p.PERSISTENCE, "Time mean": p.TIMEMEAN}
    keys = [k for k, *_ in ROWS + ROWS_STARTS]
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
    per, censored = {}, {}
    for case in PARIS:
        f = json.loads((cache / case / "table_fields.json").read_text())["sources"]
        st = json.loads((cache / case / "table_starts.json").read_text())
        lo, hi = st["meta"]["late_leads"]
        last = 5.0 * st["meta"]["n"]
        truth = {
            k: np.array(f["uDALES"][k]) for k in ("integral_length", "divergence_rms")
        }
        for s, c in f.items():
            if s == "uDALES":
                continue
            src, cur = rename.get(s, s), {
                k: np.array(v, float) for k, v in c.items() if isinstance(v, list)
            }
            lead_time = 5.0 * np.arange(1, len(cur["nrmse"]) + 1)
            agg = lambda k, spec, how: float(
                p.aggregate(cur[k][None], p.window_mask(lead_time, spec, 0.0), how)[0]
            )
            t_acc, cens_acc = p.acc_horizon(cur["acc"][None], lead_time, 0.5)
            vals = {
                "nrmse@L5": agg("nrmse", "L5", "rms"),
                "nrmse@L10": agg("nrmse", "L10", "rms"),
                "nrmse@win": agg("nrmse", "win", "rms"),
                "nrmse_ped@win": agg("nrmse_ped", "win", "rms"),
                "acc_full@win": agg("acc", "win", "mean"),
                "t_acc": t_acc[0],
            }
            vals |= {
                f"aligned:{k}": c[k]
                for k in ("mean_rel_l2", "tke_rel_l2", "small_eddy_db")
                if k in c
            }
            if "integral_length" in cur:
                vals["lambda_ratio"] = (
                    cur["integral_length"].mean() / truth["integral_length"].mean()
                )
                vals["div_ratio"] = rms(cur["divergence_rms"]) / rms(
                    truth["divergence_rms"]
                )
            vals |= {
                "nrmse@first": vals["nrmse@win"],
                "nrmse_ped@first": vals["nrmse_ped@win"],
                "acc@first": vals["acc_full@win"],
            }
            spin = None
            if s in st["sources"]:
                lc = {
                    k: np.array(v, float)[lo - 1 : hi]
                    for k, v in st["sources"][s].items()
                    if isinstance(v, list)
                }
                vals |= {
                    "nrmse@late": rms(lc["nrmse"]),
                    "acc@late": float(lc["acc"].mean()),
                }
                if src not in (p.PERSISTENCE, p.TIMEMEAN):
                    vals["fe_ratio@late"] = float(lc["fe_ratio"].mean())
                    vals |= {
                        f"aligned:{k}@late": 100 * st["sources"][s][f"{k}_late"]
                        for k in ("mean_rel_l2", "tke_rel_l2")
                    }
                if "spinup" in st["sources"][s]:
                    spin = st["sources"][s]["spinup"]
                    vals["spinup"] = last if spin is None else spin
                    kind = next(
                        (v for suffix, v in PARIS_KINDS.items() if s.endswith(suffix)),
                        None,
                    )
                    vals["nrmse@start"] = st["init"][kind] if kind else 0.0
            for k in keys:
                per.setdefault(k, {}).setdefault(src, []).append(
                    float(vals.get(k, np.nan))
                )
            censored.setdefault(("t_acc", src), []).append(
                bool(cens_acc[0]) and src != p.TIMEMEAN
            )
            censored.setdefault(("spinup", src), []).append(
                "spinup" in vals and spin is None
            )
    table = {k: {s: np.array(v) for s, v in d.items()} for k, d in per.items()}
    labels = [s for s in table["t_acc"] if s not in (p.PERSISTENCE, p.TIMEMEAN)]
    return {
        "labels": labels,
        "table": table,
        "censored": {k: np.array(v) for k, v in censored.items()},
        "unranked": ("nrmse@start", "spinup"),
        "late_s": (5.0 * lo, 5.0 * hi),
    }


def starts_table(extra=EXTRA):
    """tables/rollout_starts.tex: SCALES (on Barcelona also fine-tuned SCALES, on Paris also SCALES-S) from the
    uDALES start frame, a generator sample and the cold start; UrbanTALES (unseen and seen layouts together),
    Barcelona and Paris blocks, starts ranked per model."""
    names = {"uDALES": "uDALES", "generated": "Generator", "cold": "Cold"}
    real = start_state_res(extra / "realistic", ["SCALES"])
    blocks = [
        (
            URBANTALES,
            real,
            [
                (names[k], f"SCALES|{k}", np.arange(len(real["traj"])), 0)
                for k in STARTS
            ],
            3,
        )
    ]
    bar = start_state_res(extra / "barcelona", ["SCALES", "SCALES (fine-tuned)"])
    all_ = np.arange(len(bar["traj"]))
    entries = (
        [(names[k], f"SCALES|{k}", all_, 0) for k in STARTS]
        + [None]
        + [(names[k] + r" + FT", f"SCALES (fine-tuned)|{k}", all_, 1) for k in STARTS]
    )
    blocks.append(("Barcelona", bar, entries, 6))
    par, all_ = paris_res(), np.arange(len(PARIS))
    suffix = {"uDALES": "", "generated": ", generator start", "cold": ", cold start"}
    entries = [
        (names[k] + tag, m + suffix[k], all_, g)
        for g, (m, tag) in enumerate((("SCALES", ""), ("SCALES-S", " (S)")))
        for k in STARTS
        if m + suffix[k] in par["labels"]
    ]
    entries.insert(
        sum(e[1].startswith("SCALES,") or e[1] == "SCALES" for e in entries), None
    )
    blocks.append(("Paris", par, entries, len(entries) - 1))
    note = (
        f"SCALES from the uDALES start frame, a generator sample (mean over the draws per trajectory) and the cold "
        f"start; UrbanTALES test, all 10 trajectories (second half: {real['late_s'][0]:g}-{real['late_s'][1]:g} s), "
        f"Barcelona test, 5 trajectories (+ FT: fine-tuned SCALES; second half: {bar['late_s'][0]:g}-{bar['late_s'][1]:g} s), "
        f"Paris, uDALES cases {list(PARIS)} (SCALES and, (S), SCALES-S, one draw; second half: {par['late_s'][0]:g}-{par['late_s'][1]:g} s); "
        f"start states ranked per model; start-state columns unranked; source: {extra}/<setup>/start_states.json, "
        f"start_states_curves.nc, {PARIS_CACHE}/<case>/table_fields.json, table_starts.json."
    )
    (OUT / "rollout_starts.tex").write_text(
        transposed(blocks, note, sep="0.5pt", rows=ROWS_STARTS, groups=GROUPS_STARTS)
    )


# Author-provided timings (not computed here): speed-up over uDALES (16 CPU cores on UrbanTALES and Barcelona,
# 128 on Paris), (excluding, including) the uDALES spin-up; a model's zero-shot and fine-tuned rows share it.
SPEEDUP = {
    "UrbanTALES": {
        "SCALES": (90, 200),
        "SCALES-S": (219, 485),
        "Local-FNO": (165, 368),
        "SSRolling": (54, 121),
    },
    "Barcelona": {
        "SCALES": (59, 82),
        "SCALES-S": (147, 205),
        "Local-FNO": (97, 136),
        "SSRolling": (35, 48),
    },
    "Paris": {
        "SCALES": (40, 107),
        "SCALES-S": (95, 252),
        "Local-FNO": (66, 175),
        "SSRolling": (89, 237),
    },
}
SPEEDUP_HEAD = r"\shortstack{Speed-up ($\times$)\\excl.\,/\,incl.\\spin-up}"
URBANTALES = r"\shortstack{Urban\\TALES}"  # block label, two lines: the rotated name is taller than 3-4 rows
short = {
    "SCALES": r"\acronym{}",
    "SCALES-S": r"\acronym{}-S",
    "Local-FNO": "Local-FNO",
    "SSRolling": "SSRolling",
}
SPLITS = {"unseen": [0, 3, 5, 8], "seen": [1, 2, 4, 6, 7, 9]}


def rollout_tables():
    """tables/rollout.tex (Table 4: models only; UrbanTALES with unseen and seen together, Barcelona, Paris) and
    tables/rollout_full.tex (unseen and seen separate, every block with Persistence and Time mean). Models are
    ranked within each block, so on Barcelona jointly over zero-shot and fine-tuned.
    Row order: SCALES-S, SCALES, SSRolling, Local-FNO (Local-FNO last, SCALES next to SSRolling).
    """
    real = align(p.read_setup(R / "realistic"), R / "realistic")
    samples = list(real["per"]["sample"].values)
    idx = {
        name: np.array([samples.index(i) for i in ids]) for name, ids in SPLITS.items()
    }
    models = ["dft_s", "dft_b", "ssrolling", "local_fno"]
    labels = [f"{k}_realistic" for k in models]
    assert sorted(labels) == sorted(real["labels"])
    base = [p.base_name(real["names"][s]) for s in labels]
    refs = [("Persistence", p.PERSISTENCE), ("Time mean", p.TIMEMEAN)]
    real_rows = lambda ids, g: [(short[b], s, ids, g) for b, s in zip(base, labels)]
    bar = align(p.read_setup(R / "barcelona"), R / "barcelona")
    assert sorted(
        f"{k}_{t}" for k in models for t in ("realistic", "barcelona")
    ) == sorted(bar["labels"])
    all_bar = np.arange(bar["per"].sizes["sample"])
    bar_rows = []
    for k in models:  # <model>_realistic: zero-shot, <model>_barcelona: fine-tuned
        bar_rows += [None] * bool(bar_rows) + [
            (
                short[p.base_name(bar["names"][f"{k}_realistic"])],
                f"{k}_realistic",
                all_bar,
                0,
            ),
            (r"\quad + FT", f"{k}_barcelona", all_bar, 0),
        ]
    par, all_par = paris_res(), np.arange(len(PARIS))
    assert sorted(base) == sorted(s for s in par["labels"] if ", " not in s)
    par_rows = [(short[b], b, all_par, 0) for b in base]
    ref_rows = lambda res_ids: [(n, s, res_ids, 0) for n, s in refs]
    source = (
        f"source: papers/SCALES_experiments/results/rollout/{{realistic,barcelona}}, {PARIS_CACHE}/<case>/table_fields.json; "
        f"Paris: zero-shot, uDALES cases {list(PARIS)}, one trajectory each, leads 1-50 of the long rollouts."
    )
    n = len(models)
    blocks = [
        (URBANTALES, real, real_rows(np.arange(len(samples)), 0), n),
        ("Barcelona", bar, bar_rows, 2 * n),
        ("Paris", par, par_rows, n),
    ]
    speed = [
        rf"${a}\,/\,{b}$"
        for setup, ms in SPEEDUP.items()
        for m in base
        for a, b in [ms[m]] * (2 if setup == "Barcelona" else 1)
    ]  # the row order of `blocks`
    (OUT / "rollout.tex").write_text(
        transposed(
            blocks,
            "UrbanTALES test, all 10 trajectories (unseen and seen layouts), Barcelona test, 5 trajectories "
            "(+ FT: fine-tuned on Barcelona), Paris; models only; speed-up: author-provided timings (SPEEDUP), unranked; "
            + source,
            sep="0.5pt",
            extra=(SPEEDUP_HEAD, speed),
        )
    )
    blocks = [
        (name.capitalize(), real, real_rows(idx[name], g) + ref_rows(idx[name]), n)
        for g, name in enumerate(SPLITS)
    ]
    blocks += [
        ("Barcelona", bar, bar_rows + ref_rows(all_bar), 2 * n),
        ("Paris", par, par_rows + ref_rows(all_par), n),
    ]
    (OUT / "rollout_full.tex").write_text(
        transposed(
            blocks,
            f"UrbanTALES test, unseen layouts (trajectories {SPLITS['unseen']}) and seen layouts (trajectories {SPLITS['seen']}), "
            "Barcelona test, 5 trajectories (+ FT: fine-tuned on Barcelona), Paris; with the references; "
            + source,
        )
    )


if __name__ == "__main__" and sys.argv[1:] == ["starts"]:
    starts_table()
elif __name__ == "__main__":
    assert not sys.argv[1:], sys.argv
    rollout_tables()
