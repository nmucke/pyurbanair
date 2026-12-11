"""Single-state distributions of the generator vs the uDALES seed ensemble.

    pixi run -e dev python papers/SCALES_experiments/plot_fm_distributions.py

Reads `{results_dir}/fm_ensemble/state_XXXX.nc` (compute_fm_ensemble.py,
stage state_metrics; all members of each source, pooled over the geometries)
and writes `{figures_dir}/fm_distributions.pdf` (+ PNG preview):

  (a-d)  PDFs of u'/U_in and w'/U_in at z = 2 m and at the canopy top k_c
         (u' about each source's own per-cell ensemble mean; counts summed
         over the geometries on the shared bins)
  (e, f) PDFs of omega_x H/U_in and omega_z H/U_in at k_c (interior cells)
  (g)    spanwise spectrum ratio E_S / E_uDALES (E = E_u + E_v + E_w, mean
         over the geometries of the per-geometry ratio) at both levels, with
         the [0.8, 1.2] band of the spectral-coverage metric
  (h)    CCDF of Q (H/U_in)^2 over the interior cells; the vortex threshold
         Q* (92nd percentile of uDALES' Q, median over the geometries) marked
"""

from __future__ import annotations

import pathlib

import hydra
import matplotlib.pyplot as plt
import numpy as np
import style
import xarray as xr
from compute_ae import to_common_k
from matplotlib.lines import Line2D
from omegaconf import DictConfig

C = style.SOURCE_COLORS
LINE = {
    "real": dict(color=C["real"], ls="-", lw=1.0, zorder=5),
    "generated": dict(color=C["generated"], ls="-", lw=1.0, zorder=4),
    "ae_recon": dict(color=C["ae_recon"], ls=(0, (3, 1.2)), lw=0.9, zorder=3),
}
SOURCES = ("real", "ae_recon", "generated")
LEVEL_LABEL = {"pedestrian": r"$z = 2$ m", "canopy_top": r"canopy top $k_c$"}


def density(counts: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bin centres and the PDF of histogram `counts` on `edges` (nan for 0)."""
    pdf = counts / (counts.sum() * np.diff(edges))
    return 0.5 * (edges[1:] + edges[:-1]), np.where(pdf > 0, pdf, np.nan)


def span(counts: list[np.ndarray], edges: np.ndarray) -> float:
    """Half-width of the symmetric x range holding every nonzero bin."""
    x = 0.5 * (edges[1:] + edges[:-1])
    hit = np.any([c > 0 for c in counts], axis=0)
    return float(np.abs(x[hit]).max() * 1.05)


def plot(dss: list[xr.Dataset], path: pathlib.Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(style.TEXT_WIDTH, 3.3))
    vel_edges = dss[0]["vel_edges"].values
    vort_edges = dss[0]["vort_edges"].values
    # (a-d) velocity fluctuations
    panels = [
        ("pedestrian", "u"),
        ("pedestrian", "w"),
        ("canopy_top", "u"),
        ("canopy_top", "w"),
    ]
    for ax, (lev, comp) in zip(axes[0], panels):
        counts = {
            s: sum(
                d["hist_vel"].sel(source=s, level=lev, comp=comp).values for d in dss
            )
            for s in SOURCES
        }
        for s in SOURCES:
            ax.plot(*density(counts[s], vel_edges), **LINE[s])
        ax.set_yscale("log")
        lim = span(list(counts.values()), vel_edges)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(1e-4, 30)
        ax.set_xlabel(rf"${comp}'/U_{{\mathrm{{in}}}}$")
        ax.set_title(LEVEL_LABEL[lev], pad=2)
    axes[0, 0].set_ylabel("PDF", labelpad=1)
    # (e, f) vorticity at k_c
    for ax, comp in zip(axes[1, :2], ("x", "z")):
        counts = {
            s: sum(d["hist_vort"].sel(source=s, vort_comp=comp).values for d in dss)
            for s in SOURCES
        }
        for s in SOURCES:
            ax.plot(*density(counts[s], vort_edges), **LINE[s])
        ax.set_yscale("log")
        lim = span(list(counts.values()), vort_edges)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(1e-5, 5)
        ax.set_xlabel(rf"$\omega_{comp} H / U_{{\mathrm{{in}}}}$")
        ax.set_title(LEVEL_LABEL["canopy_top"], pad=2)
    axes[1, 0].set_ylabel("PDF", labelpad=1)
    # (g) spectrum ratio on a common wavenumber grid
    ax = axes[1, 2]
    k_common = min((d["k"].values for d in dss), key=len)
    ax.axhspan(0.8, 1.2, color="#E8E8E8", lw=0, zorder=0)
    ax.axhline(1.0, color=C["real"], lw=0.7, zorder=1)
    for lev, ls in (("pedestrian", (0, (1.2, 1.0))), ("canopy_top", "-")):
        for s in ("ae_recon", "generated"):
            ratios = []
            for d in dss:
                e = d["spectrum"].sel(level=lev).values
                if not (np.isfinite(e).all() and (e > 0).all()):
                    continue  # no fully fluid spanwise line on this level
                ek = to_common_k(d["k"].values, e, k_common)
                ratios.append(
                    ek[list(d["source"].values).index(s)]
                    / ek[list(d["source"].values).index("real")]
                )
            ax.plot(
                k_common,
                np.exp(np.nanmean(np.log(ratios), axis=0)),
                color=C[s],
                ls=ls,
                lw=0.9,
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.1, 3)
    ax.set_yticks([0.1, 0.3, 1, 3])
    ax.set_yticklabels(["0.1", "0.3", "1", "3"])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel(r"$k_y$ (rad/m)")
    ax.set_ylabel(r"$E_S / E_{\mathrm{uDALES}}$", labelpad=1)
    ax.legend(
        handles=[
            Line2D(
                [],
                [],
                color="#555555",
                lw=0.9,
                ls=(0, (1.2, 1.0)),
                label=LEVEL_LABEL["pedestrian"],
            ),
            Line2D([], [], color="#555555", lw=0.9, label=r"$k_c$"),
        ],
        loc="lower left",
        handlelength=1.6,
        borderaxespad=0.1,
    )
    # (h) Q CCDF
    ax = axes[1, 3]
    q = dss[0]["q"].values
    for s in SOURCES:
        num = sum(
            d["q_ccdf"].sel(source=s).values * d.attrs["interior_cells"] for d in dss
        )
        den = sum(d.attrs["interior_cells"] for d in dss)
        ax.plot(q, np.where(num > 0, num / den, np.nan), **LINE[s])
    thr = float(np.median([d.attrs["q_threshold_norm"] for d in dss]))
    ax.axvline(thr, color="#888888", lw=0.6, ls=(0, (2, 1.2)), zorder=0)
    ax.text(
        thr * 0.8,
        0.04,
        r"$Q^{\ast}$",
        transform=ax.get_xaxis_transform(),
        fontsize=7,
        color="#555555",
        ha="right",
        va="bottom",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(q[0], 10.0)
    ax.set_ylim(1e-6, 1)
    ax.set_xlabel(r"$Q\,H^2/U_\mathrm{in}^2$")
    ax.set_ylabel(r"$P(Q > q)$", labelpad=1)
    fig.legend(
        handles=[
            Line2D([], [], **LINE[s], label=style.SOURCE_LABELS[s]) for s in SOURCES
        ],
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.04),
    )
    for i, a in enumerate(axes.ravel()):
        style.panel_label(a, "abcdefgh"[i])
    fig.tight_layout(w_pad=0.6, h_pad=0.8)
    style.save(fig, path)


def run(cfg: DictConfig) -> None:
    style.apply_style()
    root = pathlib.Path(cfg.results_dir) / "fm_ensemble"
    dss = [xr.load_dataset(p) for p in sorted(root.glob("state_*.nc"))]
    if not dss:
        raise FileNotFoundError(
            f"no state_*.nc in {root}; run the state_metrics stage first"
        )
    plot(dss, pathlib.Path(cfg.figures_dir) / "fm_distributions.pdf")
    print(f"{len(dss)} geometries; fm_distributions.pdf in {cfg.figures_dir}")


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
