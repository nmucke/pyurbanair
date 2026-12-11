"""Energy spectra of the spin-up generator vs the uDALES seed ensemble.

    OMP_NUM_THREADS=4 pixi run -e dev python papers/SCALES_experiments/plot_fm_spectra.py

Config: configs/scales.yaml (`results_dir`, `generator_ensemble`: `ensemble_dir`,
`cache_dir`). Per test geometry (the samples of `ensemble_dir`), the sources
(compute_fm_ensemble.py) are

  real       the uDALES members `{ensemble_dir}/state/sample_XXXX/member_*.nc`
  ae_recon   each member through the autoencoder (`{cache_dir}/sample_XXXX_ae_recon.npy`)
  generated  the generator draws (`{cache_dir}/sample_XXXX_generated.npy`)

(the .npy stacks are memory-mapped and read CHUNK states at a time). The
geometry is unseen / seen in training as in `{results_dir}/fm_ensemble/
sample_XXXX.json`, which also gives the inflow speed U_in.

Computed once and cached in `{results_dir}/fm_ensemble/spectra.nc` (delete it
to recompute), on the wavenumbers of the smallest domain (compute_ae.
to_common_k), per geometry and source:

  spec_x, spec_y  one-sided spectra of single states (compute_ae.line_spectra:
                  fully fluid lines, line mean removed) along x and y on the
                  building levels (below k_c) and above the buildings (k_c
                  and up), as fig:ae-spectra; mean over lines and members
  premult         k_y E(k_y) / U_in^2 of the fluctuations about the source's
                  own per-cell ensemble mean, per component, on the fully
                  fluid y-lines of the levels z = 2 m, the canopy top k_c
                  (surrogate_metrics.canopy_level) and the level nearest 2H
                  (H = surrogate_metrics.mean_building_height); mean over
                  lines and members

Pooled over the unseen and over the seen geometries with weights = lines.
Writes into FIGURES (PDF + PNG preview):

  fm_spectra.pdf                 columns as plot_ae.plot_spectra (u+v+w along
                                 x and y on the building levels and above,
                                 v along y above), spectrum and ratio to
                                 uDALES; rows unseen / seen
  fm_spectra_premultiplied.pdf   k_y E_c(k_y) / U_in^2 per component (rows,
                                 each with its ratio to uDALES below) at the
                                 three levels, unseen (left) and seen (right)
"""

from __future__ import annotations

import json
import logging
import pathlib
import sys

import hydra
import matplotlib.pyplot as plt
import numpy as np
import style
import xarray as xr
from compute_ae import line_spectra, to_common_k
from matplotlib.lines import Line2D
from omegaconf import DictConfig
from plot_ae import (
    BAND_NAMES,
    SPECTRA_PANELS,
    ratio_axis,
    row_label,
    spectrum_marks,
    tag,
)
from plot_fm_distributions import LINE

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "utils"))
sys.path.insert(0, str(REPO / "scripts" / "surrogate"))

import surrogate_metrics as sm  # noqa: E402

FIGURES = REPO / "manuscripts/scales_copy/figures/results"
SOURCES = ("real", "ae_recon", "generated")
COMPONENTS = ("u", "v", "w")
BANDS = ("canopy", "above")
LEVELS = ("pedestrian", "canopy_top", "two_h")
LEVEL_LABEL = {
    "pedestrian": r"$z = 2$ m",
    "canopy_top": r"canopy top $k_c$",
    "two_h": r"$z \approx 2H$",
}
GROUPS = ("unseen", "seen")
GROUP_LABEL = {"unseen": "unseen layouts", "seen": "seen layouts"}
PEDESTRIAN_M = 2.0
LATENT_CELL_M = 64.0  # the autoencoder's latent cell (results/ae model_info)
CHUNK = 8


# ---------------------------------------------------------------------------
# Compute
# ---------------------------------------------------------------------------


def states(cfg: DictConfig, sample: int, source: str):
    """Yield (n, 3, z, y, x) float32 chunks of one source of one geometry."""
    key = f"sample_{sample:04d}"
    if source == "real":
        paths = sorted(
            (REPO / cfg.generator_ensemble.ensemble_dir / "state" / key).glob(
                "member_*.nc"
            )
        )
        for i in range(0, len(paths), CHUNK):
            out = []
            for p in paths[i : i + CHUNK]:
                with xr.open_dataset(p) as ds:
                    out.append(np.stack([ds[c].values[0] for c in COMPONENTS]))
            yield np.stack(out).astype(np.float32)
    else:
        arr = np.load(
            pathlib.Path(cfg.generator_ensemble.cache_dir) / f"{key}_{source}.npy",
            mmap_mode="r",
        )
        for i in range(0, len(arr), CHUNK):
            yield np.asarray(arr[i : i + CHUNK], dtype=np.float32)


def geometry_spectra(cfg: DictConfig, sample: int) -> dict:
    """Mean-per-line spectra of one geometry on its own wavenumbers."""
    key = f"sample_{sample:04d}"
    res = json.loads(
        (REPO / cfg.results_dir / "fm_ensemble" / f"{key}.json").read_text()
    )
    c = res["conditioning"]
    u_ref = float(c["history_rows"][-1][c["params"].index("velocity_magnitude")])
    m0 = sorted(
        (REPO / cfg.generator_ensemble.ensemble_dir / "state" / key).glob("member_*.nc")
    )[0]
    with xr.open_dataset(m0) as ds:
        fluid = ds["blanking"].values == 0
        dz, dy, dx = (
            float(ds[d].values[1] - ds[d].values[0]) for d in ("zt", "yt", "xt")
        )
    nz = fluid.shape[0]
    z_m = (np.arange(nz) + 0.5) * dz
    k_c = sm.canopy_level(fluid)
    h = sm.mean_building_height(fluid, dz)
    levels = [
        int(np.argmin(np.abs(z_m - PEDESTRIAN_M))),
        k_c,
        int(np.argmin(np.abs(z_m - 2 * h))),
    ]
    band_levels = {"canopy": np.arange(0, k_c), "above": np.arange(k_c, nz)}
    out = {
        "sample": sample,
        "geometry": res["geometry"],
        "seen": res["seen_in_training"],
        "u_ref": u_ref,
        "H": h,
        "z_levels": [float(z_m[k]) for k in levels],
        "spec": {},
        "premult": {},
    }
    for s in SOURCES:
        sums: dict = {}
        planes, n = [], 0
        for chunk in states(cfg, sample, s):
            m = len(chunk)
            n += m
            flat = chunk.reshape(m * 3, *chunk.shape[2:])
            for b, lev in band_levels.items():
                for axis, d in (("x", dx), ("y", dy)):
                    k, e, nl = line_spectra(flat, fluid, lev, axis, d)
                    acc = sums.setdefault((axis, b), [k, 0.0, nl])
                    acc[1] = acc[1] + e.reshape(m, 3, -1).sum(axis=0)
            planes.append(chunk[:, :, levels].copy())
        for (axis, b), (k, e, nl) in sums.items():
            out["spec"][(s, axis, b)] = (k, e / max(nl * n, 1), nl)
        pl = np.concatenate(planes).astype(np.float64)  # (N, 3, L, y, x)
        pl -= pl.mean(axis=0, keepdims=True)
        for li, name in enumerate(LEVELS):
            k, e, nl = line_spectra(
                pl[:, :, li].reshape(n * 3, 1, *pl.shape[-2:]),
                fluid[[levels[li]]],
                np.array([0]),
                "y",
                dy,
            )
            e = e.reshape(n, 3, -1).sum(axis=0) / max(nl * n, 1)
            out["premult"][(s, name)] = (k, k * e / u_ref**2, nl)
    print(
        f"sample {sample} ({res['geometry']}, {'seen' if out['seen'] else 'unseen'}): "
        f"levels {out['z_levels']} m, lines y "
        f"{[out['premult'][('real', n_)][2] for n_ in LEVELS]}",
        flush=True,
    )
    return out


def compute(cfg: DictConfig, path: pathlib.Path) -> xr.Dataset:
    ens = REPO / cfg.generator_ensemble.ensemble_dir / "state"
    samples = sorted(int(p.name.split("_")[-1]) for p in ens.glob("sample_*"))
    geo = [geometry_spectra(cfg, s) for s in samples]
    k_common = {}
    for axis in ("x", "y"):
        ks = [g["spec"][("real", axis, "canopy")][0] for g in geo]
        kc = min(ks, key=len)
        k_common[axis] = kc[kc <= min(k[-1] for k in ks)]

    def common(k: np.ndarray, e: np.ndarray, axis: str) -> np.ndarray:
        return to_common_k(k, e, k_common[axis]) if len(k) else e

    data = {}
    for axis in ("x", "y"):
        data[f"spec_{axis}"] = (
            ("sample", "source", "band", "comp", f"k_{axis}"),
            np.array(
                [
                    [
                        [common(*g["spec"][(s, axis, b)][:2], axis) for b in BANDS]
                        for s in SOURCES
                    ]
                    for g in geo
                ]
            ),
        )
        data[f"lines_{axis}"] = (
            ("sample", "band"),
            np.array([[g["spec"][("real", axis, b)][2] for b in BANDS] for g in geo]),
        )
    data["premult"] = (
        ("sample", "source", "level", "comp", "k_y"),
        np.array(
            [
                [
                    [common(*g["premult"][(s, lv)][:2], "y") for lv in LEVELS]
                    for s in SOURCES
                ]
                for g in geo
            ]
        ),
    )
    data["lines_premult"] = (
        ("sample", "level"),
        np.array([[g["premult"][("real", lv)][2] for lv in LEVELS] for g in geo]),
    )
    data["z_level"] = (("sample", "level"), np.array([g["z_levels"] for g in geo]))
    data["seen"] = ("sample", np.array([g["seen"] for g in geo]))
    data["u_ref"] = ("sample", np.array([g["u_ref"] for g in geo]))
    data["H"] = ("sample", np.array([g["H"] for g in geo]))
    ds = xr.Dataset(
        data,
        coords={
            "sample": samples,
            "geometry": ("sample", [g["geometry"] for g in geo]),
            "source": list(SOURCES),
            "band": list(BANDS),
            "comp": list(COMPONENTS),
            "level": list(LEVELS),
            "k_x": k_common["x"],
            "k_y": k_common["y"],
        },
        attrs={"dx_m": 4.0, "latent_cell_m": LATENT_CELL_M},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)
    return ds


def pooled(
    e: xr.DataArray, lines: xr.DataArray, seen: xr.DataArray, group: str
) -> xr.DataArray:
    """Line-weighted mean over the geometries of `group`."""
    sel = seen.values == (group == "seen")
    w = lines.isel(sample=sel)
    return (e.isel(sample=sel).fillna(0.0) * w).sum("sample") / w.sum("sample")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_spectra(ds: xr.Dataset, path: pathlib.Path) -> None:
    """fig:ae-spectra layout with uDALES / autoencoder / generator."""
    n = len(GROUPS)
    height = 1.85 * n + 0.45
    fig = plt.figure(figsize=(style.TEXT_WIDTH, height))
    gs = fig.add_gridspec(
        3 * n - 1,
        len(SPECTRA_PANELS),
        height_ratios=([2.2, 1.1, 0.5] * n)[:-1],
        left=0.085,
        right=0.99,
        bottom=0.36 / height,
        top=1 - 0.5 / height,
        wspace=0.42,
        hspace=0.14,
    )

    def spectrum(group: str, direction: str, b: str, comp: str | None) -> xr.DataArray:
        e = pooled(
            ds[f"spec_{direction}"].sel(band=b),
            ds[f"lines_{direction}"].sel(band=b),
            ds["seen"],
            group,
        )
        return e.sum("comp") if comp is None else e.sel(comp=comp)

    v_max = max(
        float(
            np.nanmax(
                spectrum(g, "y", "above", "v").sel(source=s)
                / spectrum(g, "y", "above", "v").sel(source="real")
            )
        )
        for g in GROUPS
        for s in ("ae_recon", "generated")
    )
    v_top = max(10.0, 10.0 ** np.ceil(np.log10(v_max * 1.05)))
    for r, g in enumerate(GROUPS):
        for c, (direction, b, comp) in enumerate(SPECTRA_PANELS):
            ax = fig.add_subplot(gs[3 * r, c])
            axr = fig.add_subplot(gs[3 * r + 1, c], sharex=ax)
            k = ds[f"k_{direction}"].values
            e = spectrum(g, direction, b, comp)
            et = e.sel(source="real").values
            for s in SOURCES:
                ax.loglog(k, e.sel(source=s).values, **LINE[s])
                if s != "real":
                    axr.loglog(k, e.sel(source=s).values / et, **LINE[s])
            axr.axhline(1.0, color=LINE["real"]["color"], lw=0.5)
            for a in (ax, axr):
                spectrum_marks(
                    a,
                    LATENT_CELL_M,
                    float(ds.attrs["dx_m"]),
                    text=a is axr and c == 0 and r == 0,
                    y=0.97,
                )
                a.tick_params(pad=1.5, labelsize=6.5)
                a.set_xlim(k[0], k[-1])
                a.minorticks_off()
            ax.tick_params(labelbottom=False)
            ratio_axis(axr, v_top if comp == "v" else 10.0)
            ax.yaxis.set_major_locator(plt.LogLocator(numticks=4))
            ax.minorticks_off()
            if r == 0:
                what = "$u+v+w$" if comp is None else f"${comp}$"
                ax.set_title(
                    f"{what}, ${direction}$,\n{BAND_NAMES[b]}",
                    pad=3,
                    fontsize=7,
                    linespacing=1.0,
                )
            if c == 0:
                ax.set_ylabel(r"$E(k)$ (m$^3$/s$^2$)", labelpad=1, fontsize=7)
                axr.set_ylabel("ratio", labelpad=1, fontsize=7)
                ng = int((ds["seen"].values == (g == "seen")).sum())
                row_label(ax, f"{GROUP_LABEL[g].capitalize()} ({ng})")
            if r == n - 1:
                axr.set_xlabel(f"$k_{direction}$ (rad/m)", labelpad=1)
            else:
                axr.tick_params(labelbottom=False)
            tag(ax, "abcdefghij"[r * len(SPECTRA_PANELS) + c])
    handles = [Line2D([], [], label=style.SOURCE_LABELS[s], **LINE[s]) for s in SOURCES]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.0),
        borderaxespad=0.0,
    )
    style.save(fig, path)


def plot_premultiplied(ds: xr.Dataset, path: pathlib.Path) -> None:
    """10^3 k_y E_c / U_in^2 (rows: u, v, w with the ratio below), columns: the
    three levels of the unseen layouts, then of the seen layouts."""
    n_c = len(GROUPS) * len(LEVELS)
    height = 5.0
    fig = plt.figure(figsize=(style.TEXT_WIDTH, height))
    gs = fig.add_gridspec(
        3 * len(COMPONENTS) - 1,
        n_c + 1,
        height_ratios=([2.0, 1.0, 0.42] * len(COMPONENTS))[:-1],
        width_ratios=[1, 1, 1, 0.18, 1, 1, 1][: n_c + 1],
        left=0.08,
        right=0.995,
        bottom=0.36 / height,
        top=1 - 0.62 / height,
        wspace=0.24,
        hspace=0.12,
    )
    k = ds["k_y"].values
    curves = {
        (g, lv): pooled(
            ds["premult"].sel(level=lv),
            ds["lines_premult"].sel(level=lv),
            ds["seen"],
            g,
        )
        for g in GROUPS
        for lv in LEVELS
    }
    col_of = {
        (g, lv): gi * (len(LEVELS) + 1) + li
        for gi, g in enumerate(GROUPS)
        for li, lv in enumerate(LEVELS)
    }
    letter = iter("abcdefghijklmnopqrstuvwxyz")
    for ci, comp in enumerate(COMPONENTS):
        top = 1e3 * max(
            float(np.nanmax(curves[key].sel(comp=comp).values)) for key in curves
        )
        first = None
        for (g, lv), col in col_of.items():
            ax = fig.add_subplot(gs[3 * ci, col], sharey=first)
            axr = fig.add_subplot(gs[3 * ci + 1, col], sharex=ax)
            first = first or ax
            e = 1e3 * curves[(g, lv)].sel(comp=comp)
            et = e.sel(source="real").values
            for s in SOURCES:
                ax.semilogx(k, e.sel(source=s).values, **LINE[s])
                if s != "real":
                    axr.loglog(k, e.sel(source=s).values / et, **LINE[s])
            axr.axhline(1.0, color=LINE["real"]["color"], lw=0.5)
            for a in (ax, axr):
                spectrum_marks(
                    a,
                    LATENT_CELL_M,
                    float(ds.attrs["dx_m"]),
                    text=a is axr and ci == 0 and col == 0,
                    y=0.97,
                )
                a.tick_params(pad=1.5, labelsize=6.5)
                a.set_xlim(k[0], k[-1])
            ax.minorticks_off()
            ax.set_ylim(0, top * 1.08)
            ax.yaxis.set_major_locator(plt.MaxNLocator(3, prune="lower"))
            ax.tick_params(labelbottom=False)
            ratio_axis(axr, 10.0)
            if col == 0:
                ax.set_ylabel(
                    rf"$10^3\,k_y E_{comp}/U_{{\mathrm{{in}}}}^2$",
                    labelpad=2,
                    fontsize=7,
                )
                axr.set_ylabel("ratio", labelpad=1, fontsize=7)
            else:
                ax.tick_params(labelleft=False)
                axr.tick_params(labelleft=False)
            if ci == 0:
                ax.set_title(LEVEL_LABEL[lv], pad=3, fontsize=7)
            if ci == len(COMPONENTS) - 1:
                axr.set_xlabel(r"$k_y$ (rad/m)", labelpad=1)
            else:
                axr.tick_params(labelbottom=False)
            tag(ax, next(letter))
            if ci == 0 and lv == "canopy_top":
                ng = int((ds["seen"].values == (g == "seen")).sum())
                ax.annotate(
                    f"{GROUP_LABEL[g].capitalize()} ({ng})",
                    xy=(0.5, 1),
                    xycoords="axes fraction",
                    xytext=(0, 16),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
    handles = [Line2D([], [], label=style.SOURCE_LABELS[s], **LINE[s]) for s in SOURCES]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.0),
        borderaxespad=0.0,
    )
    style.save(fig, path)


def run(cfg: DictConfig) -> None:
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    style.apply_style()
    cache = REPO / cfg.results_dir / "fm_ensemble" / "spectra.nc"
    ds = xr.load_dataset(cache) if cache.exists() else compute(cfg, cache)
    for g in GROUPS:
        sel = ds["seen"].values == (g == "seen")
        print(
            f"{g}: {list(ds['geometry'].values[sel])}; z levels (m):\n"
            f"{ds['z_level'].values[sel]}"
        )
    plot_spectra(ds, FIGURES / "fm_spectra.pdf")
    plot_premultiplied(ds, FIGURES / "fm_spectra_premultiplied.pdf")
    print(f"Saved fm_spectra.pdf and fm_spectra_premultiplied.pdf in {FIGURES}")


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
