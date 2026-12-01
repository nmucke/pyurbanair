"""Single-state PDFs of the spin-up generator vs the uDALES seed ensemble, for
the SCALES paper (extends plot_fm_distributions.py; one figure per topic).

    OMP_NUM_THREADS=4 pixi run -e dev python papers/SCALES_experiments/plot_fm_pdfs.py

Config: configs/scales.yaml (`results_dir`, `generator_ensemble`: `ensemble_dir`,
`cache_dir`). Reads, per geometry of the seed ensemble, the uDALES members
`{ensemble_dir}/state/sample_XXXX/member_*.nc`, the cached draws and
autoencoder reconstructions `{cache_dir}/sample_XXXX_{generated,ae_recon}.npy`
(memory-mapped, one member at a time) and the inflow speed U_in and the
seen/unseen flag from `{results_dir}/fm_ensemble/sample_XXXX.json`
(compute_fm_ensemble.py, stage metrics).

Matched sizes: n = min(members, draws) per geometry (63-64), the first n of
each source; ae_recon = the same n members through the autoencoder. Values are
normalised per geometry (U_in = inflow speed, H = mean building height,
surrogate_metrics.mean_building_height) and histogrammed on shared bins, so
geometries pool by summing counts; skewness from pooled raw moments.

Levels (nearest cell centre, per geometry): z = 2 m (k = 0), ~H/2, the canopy
top k_c (surrogate_metrics.canopy_level) and ~2H. Velocity gradients
A_ij = du_i/dx_j are central differences (np.gradient) on the cells of a level
whose four horizontal and vertical neighbours are fluid; at k = 0 (no cell
below, the wall) the z-derivative is the one-sided forward difference.

The k_c level is the lowest fully fluid level, i.e. the top of the tallest
building (18-54 m here), so it can lie above ~2H (26-46 m).

Cache: `{results_dir}/fm_ensemble/pdfs.nc` (dims sample, source, level, bin;
the vorticity components omega_x, omega_y, omega_z under comp u, v, w);
geometries already in it are not recomputed (delete it to recompute). Figures
in FIGURES (PDF + PNG preview):

  fm_pdf_heights    PDFs of u'/U_in, v'/U_in, w'/U_in (about each source's
                    own per-cell ensemble mean; fluid cells) at the four
                    levels; rows components, columns levels
  fm_pdf_speed      (single column) PDFs of |u|/U_in at 2 m and k_c, unseen
                    and seen layouts apart
  fm_pdf_vorticity  PDFs of omega_x, omega_y, omega_z and |omega| (H/U_in)
                    at 2 m (top row) and k_c (bottom row)
  fm_pdf_gradients  PDFs of Q H^2/U_in^2 (Q = -A_ij A_ji / 2), the strain
                    magnitude |S| H/U_in (|S| = sqrt(2 S_ij S_ij)) and the
                    longitudinal derivative du_s/ds H/U_in (s = the mean
                    horizontal flow direction of the uDALES members on that
                    level) at 2 m and k_c, skewness of du_s/ds in the legend
  fm_pdf_spread     PDFs over the fluid cells of the per-cell ensemble std
                    (ddof 1) of |u|/U_in at 2 m, k_c and ~2H, unseen and
                    seen layouts apart; the generator-to-uDALES ratio of the
                    10th, 50th and 90th percentiles in the panel
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any, Iterator

import hydra
import matplotlib.pyplot as plt
import numpy as np
import style
import xarray as xr
from matplotlib.lines import Line2D
from omegaconf import DictConfig
from plot_fm_distributions import LINE, SOURCES, density

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "utils"))

import surrogate_metrics as sm  # noqa: E402

FIGURES = REPO / "manuscripts/scales_copy/figures/results"
LEVELS = ("pedestrian", "mid_canopy", "canopy_top", "above")
LEVEL_LABEL = {
    "pedestrian": r"$z = 2$ m",
    "mid_canopy": r"$z \approx H/2$",
    "canopy_top": r"canopy top $k_c$",
    "above": r"$z \approx 2H$",
}
PEDESTRIAN_M = 2.0
COMPONENTS = ("u", "v", "w")
# Shared bins of every histogrammed quantity (normalised units).
EDGES = {
    "fluct": np.linspace(-1.5, 1.5, 601),  # u_c' / U_in
    "speed": np.linspace(0.0, 2.5, 501),  # |u| / U_in
    "vort": np.linspace(-15.0, 15.0, 1201),  # omega_c H / U_in
    "vort_mag": np.linspace(0.0, 20.0, 801),  # |omega| H / U_in
    "q": np.linspace(-100.0, 100.0, 4001),  # Q H^2 / U_in^2
    "strain": np.linspace(0.0, 30.0, 1201),  # |S| H / U_in
    "dudx": np.linspace(-15.0, 15.0, 1201),  # du_s/ds H / U_in
    "spread": np.linspace(0.0, 0.6, 301),  # std(|u|) / U_in
}


# ---------------------------------------------------------------------------
# Per-geometry histograms
# ---------------------------------------------------------------------------


def level_indices(fluid: np.ndarray, dz: float) -> tuple[list[int], float]:
    """Levels (pedestrian, ~H/2, k_c, ~2H) of `fluid` and H [m]."""
    nz = fluid.shape[0]
    z_m = (np.arange(nz) + 0.5) * dz
    h = sm.mean_building_height(fluid, dz)
    near = [int(np.argmin(np.abs(z_m - z))) for z in (PEDESTRIAN_M, h / 2, 2 * h)]
    return [near[0], near[1], sm.canopy_level(fluid), min(near[2], nz - 2)], h


def gradient_mask(fluid: np.ndarray, k: int) -> np.ndarray:
    """(ny, nx) cells of level k whose four horizontal neighbours and the cells
    above and below (only above at k = 0) are fluid, domain edges excluded."""
    m = fluid[k].copy()
    m[[0, -1], :] = False
    m[:, [0, -1]] = False
    m[1:-1, 1:-1] &= (
        fluid[k, :-2, 1:-1]
        & fluid[k, 2:, 1:-1]
        & fluid[k, 1:-1, :-2]
        & fluid[k, 1:-1, 2:]
    )
    m &= fluid[k + 1]
    if k > 0:
        m &= fluid[k - 1]
    return m


def gradients(
    field: np.ndarray, spacing: tuple[float, float, float], levels: list[int]
) -> np.ndarray:
    """(L, 3, 3, ny, nx) A_ij = du_i/dx_j (j: x, y, z) of one (3, z, y, x)
    field on `levels` (central differences, one-sided at k = 0)."""
    dz, dy, dx = spacing
    f = field.astype(np.float64)
    out = np.empty((len(levels), 3, 3, *f.shape[2:]))
    for li, k in enumerate(levels):
        lo, hi = max(k - 1, 0), k + 2
        slab = f[:, lo:hi]
        kk = k - lo
        for i in range(3):
            out[li, i, 0] = np.gradient(slab[i, kk], dx, axis=-1)
            out[li, i, 1] = np.gradient(slab[i, kk], dy, axis=-2)
            out[li, i, 2] = np.gradient(slab[i], dz, axis=0)[kk]
    return out


class Accumulator:
    """Histogram counts and raw moments (n, sum x, x^2, x^3) of named
    quantities on EDGES, per level (and component)."""

    def __init__(self, shape: dict[str, tuple[int, ...]]) -> None:
        self.hist = {
            q: np.zeros((*s, len(EDGES[q.split(":")[0]]) - 1)) for q, s in shape.items()
        }
        self.mom = {q: np.zeros((*s, 4)) for q, s in shape.items()}

    def add(self, name: str, index: tuple[int, ...], x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64).ravel()
        self.hist[name][index] += np.histogram(x, EDGES[name.split(":")[0]])[0]
        self.mom[name][index] += [x.size, x.sum(), (x**2).sum(), (x**3).sum()]


def members(cfg: DictConfig, sample: int, source: str, n: int) -> Iterator[np.ndarray]:
    """The first n (3, z, y, x) float32 fields of one source of one geometry."""
    ec = cfg.generator_ensemble
    key = f"sample_{sample:04d}"
    if source == "real":
        paths = sorted((REPO / ec.ensemble_dir / "state" / key).glob("member_*.nc"))[:n]
        for p in paths:
            with xr.open_dataset(p) as ds:
                yield np.stack([ds[c].values[0] for c in COMPONENTS]).astype(np.float32)
    else:
        arr = np.load(pathlib.Path(ec.cache_dir) / f"{key}_{source}.npy", mmap_mode="r")
        for i in range(n):
            yield np.asarray(arr[i], dtype=np.float32)


def geometry_histograms(cfg: DictConfig, sample: int) -> xr.Dataset:
    """All histograms of one geometry (dims source, level, ...)."""
    ec = cfg.generator_ensemble
    key = f"sample_{sample:04d}"
    res = json.loads(
        (REPO / cfg.results_dir / "fm_ensemble" / f"{key}.json").read_text()
    )
    c = res["conditioning"]
    u_ref = float(c["history_rows"][-1][c["params"].index("velocity_magnitude")])
    paths = sorted((REPO / ec.ensemble_dir / "state" / key).glob("member_*.nc"))
    with xr.open_dataset(paths[0]) as ds:
        fluid = ds["blanking"].values == 0
        spacing = tuple(
            float(np.median(np.diff(ds[d].values))) for d in ("zt", "yt", "xt")
        )
    n_gen = np.load(
        pathlib.Path(ec.cache_dir) / f"{key}_generated.npy", mmap_mode="r"
    ).shape[0]
    n = min(len(paths), n_gen)
    levels, h = level_indices(fluid, spacing[0])
    gmask = [gradient_mask(fluid, k) for k in levels]
    fluid_l = fluid[levels]
    L, S = len(levels), len(SOURCES)
    acc = Accumulator(
        {
            "fluct": (S, L, 3),
            "speed": (S, L),
            "vort": (S, L, 3),
            "vort_mag": (S, L),
            "q": (S, L),
            "strain": (S, L),
            "dudx": (S, L),
            "spread": (S, L),
        }
    )
    t_scale = h / u_ref
    direction = None  # mean horizontal flow direction of the uDALES members per level
    for si, s in enumerate(SOURCES):
        planes = np.empty((n, 3, L, *fluid.shape[1:]), dtype=np.float32)
        grads = []
        for m, f in enumerate(members(cfg, sample, s, n)):
            planes[m] = f[:, levels]
            grads.append(
                [a[:, :, gm] for a, gm in zip(gradients(f, spacing, levels), gmask)]
            )
        if direction is None:  # SOURCES[0] == "real"
            mean = planes[:, :2].mean(axis=0, dtype=np.float64)
            direction = [
                np.arctan2(
                    mean[1, li][fluid_l[li]].mean(), mean[0, li][fluid_l[li]].mean()
                )
                for li in range(L)
            ]
        for li in range(L):
            x = (
                planes[:, :, li][:, :, fluid_l[li]].astype(np.float64) / u_ref
            )  # (n, 3, P)
            fl = x - x.mean(axis=0, keepdims=True)
            for ci in range(3):
                acc.add("fluct", (si, li, ci), fl[:, ci])
            spd = np.sqrt((x**2).sum(axis=1))
            acc.add("speed", (si, li), spd)
            acc.add("spread", (si, li), spd.std(axis=0, ddof=1))
            e = np.array([np.cos(direction[li]), np.sin(direction[li]), 0.0])
            for a in (g[li] for g in grads):  # (3, 3, P) per member
                vort = np.stack(
                    [a[2, 1] - a[1, 2], a[0, 2] - a[2, 0], a[1, 0] - a[0, 1]]
                )
                for ci in range(3):
                    acc.add("vort", (si, li, ci), vort[ci] * t_scale)
                acc.add("vort_mag", (si, li), np.sqrt((vort**2).sum(axis=0)) * t_scale)
                acc.add(
                    "q", (si, li), -0.5 * np.einsum("ijp,jip->p", a, a) * t_scale**2
                )
                sij = 0.5 * (a + a.transpose(1, 0, 2))
                acc.add(
                    "strain",
                    (si, li),
                    np.sqrt(2.0 * (sij**2).sum(axis=(0, 1))) * t_scale,
                )
                acc.add("dudx", (si, li), np.einsum("i,ijp,j->p", e, a, e) * t_scale)
        del planes, grads
    dz = spacing[0]
    data: dict[str, Any] = {}
    for q in acc.hist:
        dims = ("source", "level", "comp")[: acc.hist[q].ndim - 1]
        data[f"hist_{q}"] = ((*dims, f"{q}_bin"), acc.hist[q][None])
        data[f"mom_{q}"] = ((*dims, "moment"), acc.mom[q][None])
    data = {k: (("sample", *d), v) for k, (d, v) in data.items()}
    return xr.Dataset(
        data,
        coords={
            "sample": [sample],
            "source": list(SOURCES),
            "level": list(LEVELS),
            "comp": list(COMPONENTS),
            "z_level": (("sample", "level"), [[(k + 0.5) * dz for k in levels]]),
            "seen": (("sample",), [bool(res["seen_in_training"])]),
            "geometry": (("sample",), [res["geometry"]]),
            "u_ref": (("sample",), [u_ref]),
            "H": (("sample",), [h]),
            "n_members": (("sample",), [n]),
        },
    )


def load_cache(cfg: DictConfig) -> xr.Dataset:
    """pdfs.nc with every geometry of the seed ensemble (computing the missing)."""
    path = REPO / cfg.results_dir / "fm_ensemble" / "pdfs.nc"
    samples = sorted(
        int(p.name.split("_")[-1])
        for p in (REPO / cfg.generator_ensemble.ensemble_dir / "state").glob("sample_*")
    )
    cached = xr.load_dataset(path) if path.exists() else None
    have = [] if cached is None else [int(s) for s in cached["sample"].values]
    parts = [] if cached is None else [cached]
    for s in samples:
        if s in have:
            continue
        print(f"sample {s}: histograms", flush=True)
        parts.append(geometry_histograms(cfg, s))
        ds = xr.concat(parts, dim="sample").sortby("sample")
        comp = {"zlib": True, "complevel": 4}
        tmp = path.with_suffix(".tmp.nc")
        ds.to_netcdf(tmp, encoding={v: comp for v in ds.data_vars})
        tmp.replace(path)
        parts = [ds]
    ds = xr.concat(parts, dim="sample") if len(parts) > 1 else parts[0]
    for q in EDGES:
        ds[f"edges_{q}"] = ((f"{q}_edge",), EDGES[q])
    return ds


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def pooled(
    ds: xr.Dataset, var: str, group: str | None = None, **sel: Any
) -> np.ndarray:
    """Counts (or moments) of `var` summed over the geometries of `group`
    (None: all, 'unseen', 'seen')."""
    d = ds[var]
    if group is not None:
        d = d.isel(sample=np.flatnonzero(ds["seen"].values == (group == "seen")))
    return d.sel(**sel).sum("sample").values


def skewness(mom: np.ndarray) -> float:
    """Skewness from raw moments (n, sum x, sum x^2, sum x^3)."""
    n, s1, s2, s3 = mom
    m = s1 / n
    var = s2 / n - m**2
    return float((s3 / n - 3 * m * s2 / n + 2 * m**3) / var**1.5)


def xlim_from(
    counts: list[np.ndarray], edges: np.ndarray, floor: float, symmetric: bool
) -> tuple[float, float]:
    """x range holding every bin whose PDF exceeds `floor` in any curve."""
    x = 0.5 * (edges[1:] + edges[:-1])
    hit = np.any([c / (c.sum() * np.diff(edges)) > floor for c in counts], axis=0)
    lo, hi = x[hit].min(), x[hit].max()
    if symmetric:
        r = max(abs(lo), abs(hi)) * 1.03
        return -r, r
    pad = 0.03 * (hi - lo)
    return max(edges[0], lo - pad), hi + pad


def legend(fig: plt.Figure, extra: list[Line2D] | None = None, y: float = 1.04) -> None:
    handles = [Line2D([], [], **LINE[s], label=style.SOURCE_LABELS[s]) for s in SOURCES]
    fig.legend(
        handles=handles + (extra or []),
        loc="upper center",
        ncol=len(handles) + len(extra or []),
        bbox_to_anchor=(0.5, y),
    )


def pdf_panel(
    ax: plt.Axes, ds: xr.Dataset, q: str, group: str | None = None, **sel: Any
) -> list[np.ndarray]:
    """PDF of quantity `q` per source (log y); returns the pooled counts."""
    edges = ds[f"edges_{q}"].values
    counts = [pooled(ds, f"hist_{q}", group, source=s, **sel) for s in SOURCES]
    for s, c in zip(SOURCES, counts):
        ax.plot(*density(c, edges), **LINE[s])
    ax.set_yscale("log")
    return counts


def plot_heights(ds: xr.Dataset, path: pathlib.Path) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(style.TEXT_WIDTH, 4.4), sharey=True)
    edges = ds["edges_fluct"].values
    for ci, c in enumerate(COMPONENTS):
        for li, lev in enumerate(LEVELS):
            ax = axes[ci, li]
            counts = pdf_panel(ax, ds, "fluct", level=lev, comp=c)
            ax.set_xlim(*xlim_from(counts, edges, 1e-4, True))
            ax.set_ylim(1e-4, 50)
            ax.set_xlabel(rf"${c}'/U_{{\mathrm{{in}}}}$", labelpad=1)
            if ci == 0:
                ax.set_title(LEVEL_LABEL[lev], pad=2)
        axes[ci, 0].set_ylabel("PDF", labelpad=1)
    legend(fig, y=1.03)
    for i, a in enumerate(axes.ravel()):
        style.panel_label(a, "abcdefghijkl"[i])
    fig.tight_layout(w_pad=0.5, h_pad=0.6)
    style.save(fig, path)


def plot_speed(ds: xr.Dataset, path: pathlib.Path) -> None:
    """Single-column 2 x 2: PDFs of |u|/U_in at 2 m and k_c (columns) for the
    unseen and seen layouts (rows)."""
    fig, axes = plt.subplots(2, 2, figsize=(style.COLUMN_WIDTH, 2.7), sharex=True)
    for row, g in enumerate(("unseen", "seen")):
        for col, lev in enumerate(("pedestrian", "canopy_top")):
            ax = axes[row, col]
            pdf_panel(ax, ds, "speed", group=g, level=lev)
            ax.set_yscale("linear")
            ax.set_ylim(0, None)
            if row == 0:
                ax.set_title(LEVEL_LABEL[lev], pad=2)
        axes[row, 0].set_ylabel(f"PDF, {g}", labelpad=1)
    axes[0, 0].set_xlim(0, 1.6)
    for col in range(2):
        axes[1, col].set_xlabel(r"$|\mathbf{u}|/U_\mathrm{in}$", labelpad=1)
    legend(fig, y=1.07)
    for i, a in enumerate(axes.ravel()):
        style.panel_label(a, "abcd"[i])
    fig.tight_layout(w_pad=0.4, h_pad=0.6)
    style.save(fig, path)


def plot_vorticity(ds: xr.Dataset, path: pathlib.Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(style.TEXT_WIDTH, 3.1))
    for row, lev in enumerate(("pedestrian", "canopy_top")):
        for ci, c in enumerate(("x", "y", "z")):
            ax = axes[row, ci]
            counts = pdf_panel(ax, ds, "vort", level=lev, comp=COMPONENTS[ci])
            ax.set_xlim(*xlim_from(counts, ds["edges_vort"].values, 1e-5, True))
            ax.set_ylim(1e-5, 5)
            ax.set_xlabel(rf"$\omega_{c} H / U_{{\mathrm{{in}}}}$", labelpad=1)
        ax = axes[row, 3]
        counts = pdf_panel(ax, ds, "vort_mag", level=lev)
        ax.set_xlim(0, xlim_from(counts, ds["edges_vort_mag"].values, 1e-5, False)[1])
        ax.set_ylim(1e-5, 5)
        ax.set_xlabel(r"$|\boldsymbol{\omega}| H / U_\mathrm{in}$", labelpad=1)
        axes[row, 0].set_ylabel(f"PDF, {LEVEL_LABEL[lev]}", labelpad=1)
    legend(fig, y=1.05)
    for i, a in enumerate(axes.ravel()):
        style.panel_label(a, "abcdefgh"[i])
    fig.tight_layout(w_pad=0.6, h_pad=0.8)
    style.save(fig, path)


def plot_gradients(ds: xr.Dataset, path: pathlib.Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(style.TEXT_WIDTH, 3.4))
    labels = {
        "q": r"$Q H^2 / U_\mathrm{in}^2$",
        "strain": r"$\|\mathbf{S}\| H / U_\mathrm{in}$",
        "dudx": r"$(\partial u_s / \partial s)\, H / U_\mathrm{in}$",
    }
    for row, lev in enumerate(("pedestrian", "canopy_top")):
        for col, q in enumerate(("q", "strain", "dudx")):
            ax = axes[row, col]
            counts = pdf_panel(ax, ds, q, level=lev)
            lim = xlim_from(counts, ds[f"edges_{q}"].values, 1e-5, q != "strain")
            ax.set_xlim(0 if q == "strain" else lim[0], lim[1])
            ax.set_ylim(1e-5, 5)
            ax.set_xlabel(labels[q], labelpad=1)
            if q == "dudx":  # skewness of the longitudinal derivative
                sk = [
                    skewness(pooled(ds, "mom_dudx", source=s, level=lev))
                    for s in SOURCES
                ]
                ax.legend(
                    handles=[
                        Line2D([], [], **LINE[s], label=rf"$S_k = {v:.2f}$")
                        for s, v in zip(SOURCES, sk)
                    ],
                    title="skewness",
                    title_fontsize=7,
                    loc="upper right",
                    handlelength=1.4,
                    borderaxespad=0.1,
                    labelspacing=0.2,
                )
        axes[row, 0].set_ylabel(f"PDF, {LEVEL_LABEL[lev]}", labelpad=1)
    legend(fig, y=1.05)
    for i, a in enumerate(axes.ravel()):
        style.panel_label(a, "abcdef"[i])
    fig.tight_layout(w_pad=0.6, h_pad=0.8)
    style.save(fig, path)


def plot_spread(ds: xr.Dataset, path: pathlib.Path) -> None:
    levels = ("pedestrian", "canopy_top", "above")
    fig, axes = plt.subplots(2, 3, figsize=(style.TEXT_WIDTH, 3.2), sharex=True)
    edges = ds["edges_spread"].values
    x = 0.5 * (edges[1:] + edges[:-1])
    for row, g in enumerate(("unseen", "seen")):
        for col, lev in enumerate(levels):
            ax = axes[row, col]
            pdf_panel(ax, ds, "spread", group=g, level=lev)
            ax.set_yscale("linear")
            ax.set_ylim(0, None)
            ax.set_xlim(0, 0.35)
            pct = {}
            for s in ("real", "generated"):
                c = pooled(ds, "hist_spread", g, source=s, level=lev)
                pct[s] = np.interp([0.1, 0.5, 0.9], np.cumsum(c) / c.sum(), x)
            ratio = pct["generated"] / pct["real"]
            ax.text(
                0.98,
                0.97,
                "Gen. / uDALES\n"
                + r"$P_{10}$, $P_{50}$, $P_{90}$"
                + "\n"
                + ", ".join(f"{r:.2f}" for r in ratio),
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=6.5,
            )
            if row == 0:
                ax.set_title(LEVEL_LABEL[lev], pad=2)
            if row == 1:
                ax.set_xlabel(r"$\sigma_{|\mathbf{u}|} / U_\mathrm{in}$", labelpad=1)
        axes[row, 0].set_ylabel(f"PDF, {g}", labelpad=1)
    legend(fig, y=1.05)
    for i, a in enumerate(axes.ravel()):
        style.panel_label(a, "abcdef"[i])
    fig.tight_layout(w_pad=0.6, h_pad=0.8)
    style.save(fig, path)


def run(cfg: DictConfig) -> None:
    style.apply_style()
    ds = load_cache(cfg)
    print(
        ds[["geometry", "seen", "n_members", "H", "u_ref", "z_level"]]
        .to_dataframe()
        .to_string()
    )
    plot_heights(ds, FIGURES / "fm_pdf_heights.pdf")
    plot_speed(ds, FIGURES / "fm_pdf_speed.pdf")
    plot_vorticity(ds, FIGURES / "fm_pdf_vorticity.pdf")
    plot_gradients(ds, FIGURES / "fm_pdf_gradients.pdf")
    plot_spread(ds, FIGURES / "fm_pdf_spread.pdf")
    print(f"{ds.sizes['sample']} geometries; fm_pdf_*.pdf in {FIGURES}")


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
