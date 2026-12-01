"""ICML figure style for the SCALES paper: sizes, fonts, colors, colormaps.

Every plotting script in this folder imports from here so all figures share one
look. Sizes follow the ICML 2026 template: a 3.25 in column, a 6.75 in text
width, Times body text. Text in figures is 7-8 pt, so a figure is drawn at its
final printed size and included with ``width=\\linewidth`` (never rescaled).
"""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

# Printed widths (inches) of the ICML 2026 two-column layout.
COLUMN_WIDTH = 3.25
TEXT_WIDTH = 6.75

# One color per data source, used in every line plot and table highlight.
# Reference data is black; the autoencoder and the generator are the two
# model colors of the UrbanAIR palette (libs/evaluation/src/evaluation/style.py).
SOURCE_COLORS = {
    "real": "#1A1A1A",  # uDALES reference
    "ae_recon": "#009BC2",  # autoencoder reconstruction (teal)
    "generated": "#D0661C",  # flow-matching samples (orange)
    "ablation": "#9AA6AC",  # conditioning ablations (grey)
}
SOURCE_LABELS = {
    "real": "uDALES",
    "ae_recon": "Autoencoder",
    "generated": "Generator",
}
# Rollout comparison (plot_rollout.py): one line style per model display name
# (configs/scales.yaml `rollout.setups.*.models`) and the references.
MODEL_LINES = {
    "SCALES": dict(color="#009BC2", ls="-", zorder=4),
    "Local-FNO": dict(color="#CC79A7", ls=(0, (4, 1.5)), zorder=3),
    "SSRolling": dict(color="#117733", ls=(0, (4, 1.2, 1, 1.2)), zorder=3),
    "Persistence": dict(color="#9AA6AC", ls=(0, (1.2, 1.2)), zorder=2),
    "uDALES": dict(color=SOURCE_COLORS["real"], ls="-", zorder=5),
}
VARIABLE_LABELS = {"u": "$u$", "v": "$v$", "w": "$w$", "speed": r"$|\mathbf{u}|$"}

# Field maps: speed in a perceptually uniform map, signed fields and errors
# centred at zero, buildings as a flat neutral fill drawn over the field.
CMAP_SPEED = "cividis"
CMAP_SIGNED = "RdBu_r"
CMAP_ERROR = "magma"
BUILDING_COLOR = "#BFBFBF"
BUILDING_CMAP = ListedColormap([BUILDING_COLOR])


def apply_style() -> None:
    """Set rcParams for print-size ICML figures (Times-like text, thin lines)."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "text.usetex": False,
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "legend.frameon": False,
            "axes.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "lines.linewidth": 1.0,
            "lines.markersize": 3,
            "grid.linewidth": 0.4,
            "grid.color": "#E0E0E0",
            "figure.dpi": 150,
            "savefig.dpi": 400,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.01,
            "pdf.fonttype": 42,  # embed TrueType, keep text editable
            "ps.fonttype": 42,
            "image.interpolation": "nearest",
        }
    )


def field_axes(ax: Axes) -> None:
    """Strip ticks and spines from an image panel."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal")


def panel_label(ax: Axes, label: str) -> None:
    """Bold (a), (b), ... in the top-left corner, outside the axes."""
    ax.text(
        -0.02,
        1.02,
        f"({label})",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontweight="bold",
    )


def save(fig: Figure, path: str | pathlib.Path) -> None:
    """Save as vector PDF (for LaTeX) plus a PNG preview next to it."""
    path = pathlib.Path(path).with_suffix(".pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)


# Autoencoder sizes (plot_ae.py), by the display name of configs/scales.yaml
# `autoencoder.labels`: the SCALES autoencoder (B) in the autoencoder teal,
# the small variant (S) purple; both solid (dashed marks zero-shot models).
AE_MODEL_LINES = {
    "B": dict(color=SOURCE_COLORS["ae_recon"], ls="-", zorder=4),
    "S": dict(color="#6A3D9A", ls="-", zorder=3),
}

# Building outline of the field maps (plot_ae_fields.py, plot_fm.py): a thin
# dark edge around the flat BUILDING_COLOR fill, so buildings stand out from
# the grey mid-tones of cividis.
BUILDING_EDGE_COLOR = "#1A1A1A"
BUILDING_EDGE_WIDTH = 0.3  # pt

# Spin-up generator (plot_fm.py): the conditioning ablations (Paul Tol's
# muted palette, distinct from the model and autoencoder colours), the Heun
# sampler of the step sweep, and the three velocity components where they
# are told apart by colour.
FM_ABLATION_COLORS = {
    "const_history": "#882255",
    "shuffled_history": "#999933",
    "mean_inflow": "#44AA99",
}
FM_HEUN_COLOR = "#117733"
COMPONENT_COLORS = {"u": "#332288", "v": "#CC6677", "w": "#DDAA33"}

# 3D renders (plot_vis3d.py): buildings lighter than BUILDING_COLOR so that
# the shaded walls stay distinct from the grey mid-tones of cividis on the
# isosurfaces, on a near-white ground.
BUILDING_COLOR_3D = "#E4E4E4"
GROUND_COLOR_3D = "#F5F5F5"
FRAME_COLOR_3D = "#A0A0A0"  # edges of the domain box
