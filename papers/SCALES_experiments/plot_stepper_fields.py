"""2D field figures of the time-stepper rollouts (SCALES paper).

    pixi run -e dev --as-is python papers/SCALES_experiments/plot_stepper_fields.py
    # recompute the caches (otherwise read from results/rollout_figs/fields_*.nc)
    ... plot_stepper_fields.py +fields.force=true
    # only some figures (names below, without the prefix)
    ... plot_stepper_fields.py '+fields.only=[main_instant,tke_barcelona]'

One UrbanTALES case (AU-Bri-V1, test trajectory 3, unseen layout) and one
Barcelona case (test trajectory 0), always with the same sources: uDALES,
SCALES-S, SCALES, SSRolling, Local-FNO. On Barcelona these are the fine-tuned
models and SCALES zero-shot is a separate, marked last column (main_*) or
row (the other figures: rows = sources); the only zero-shot model with a 1 h
rollout. Every field is divided by U_in, the
trajectory-mean inflow speed, and the colour limits (LIM) are fixed, so the
two cases are drawn on identical scales. A panel with more than half of its
fluid cells beyond the limits is replaced by an "off the colour scale" note.

Paris (paris.py; the map case `rollout_extra.paris.map_case`, every model
zero-shot, the full-length rollouts, leads PARIS_LEADS and the last lead
read from the reductions): the panels show the 896 m box ZOOM of
`rollout_extra.paris.zooms` (the scale of the other cases; insets over the
cells shown, in main_* the whole plane's value first) and, where a column is
free, the whole plane (buildings without outlines, the box marked; insets over
the whole plane): main_* get a third
block whose sixth column is uDALES and the SCALES error on the whole plane;
evolution_*_paris a last column with every source on the whole plane at the
last lead; small_scales_paris the zooms A and B; tke_paris zoom ZOOM.

Reads (lazily) the step-analysis reductions of compute_rollout_extra.py
(`rollout_extra.bulk_dir`/<setup>/<source>/traj_XX.nc: `planes`, u, v, w at
2 m and at the canopy top k_c at every lead of the full-length rollouts), the
50-step full states of compute_rollout.py (`rollout.bulk_dir`/<setup>/
rollouts/<label>/, for the x-z planes), the per_sample files and the uDALES
state and param files (fluid mask = `blanking` == 0; inflow speed of a state =
`velocity_magnitude`). Lead k is truth frame 1 + k.

Caches ({results_dir}/rollout_figs/, small; delete or force to recompute):
  fields_realistic_03.nc, fields_barcelona_00.nc   per source:
      planes (source, lead, component, level [2 m, k_c], y, x) at LEADS;
      mean_speed, mean_vel: time mean of |u| and of (u, v, w) at 2 m over the
      whole rollout; tke (source, level, y, x): resolved TKE within
      consecutive windows of TKE_WINDOW leads about each window's own mean,
      averaged over the windows (a slow change of the inflow does not count as
      turbulence); u_state (lead): inflow speed of the uDALES state
  fields_xz_realistic_03.nc, fields_xz_barcelona_00.nc   u, v, w in the x-z
      plane through the tallest building at XZ_LEADS (50-step full states)
  paris/fields_paris.nc   as fields_<setup>_XX.nc for Paris (whole 768 x 896
      planes; streamed from <bulk_dir>/paris/<folder>/traj_00.nc)
  paris/fields_xz_paris.nc   as fields_xz_*: the plane through the tallest
      building inside zoom ZOOM, from traj_00_fields.nc (the full-length
      rollouts) and paris.truth_fields_file

Insets use the table's definitions: nRMSE of a state (RMSE over u, v, w on the
fluid cells of the plane, in % of that state's inflow speed), the
mean-velocity error ||mean pred - mean uDALES|| / ||mean uDALES|| and the TKE
error ||k pred - k uDALES|| / ||k uDALES|| (L2 norms over the fluid cells of
the plane).

Writes manuscripts/scales_copy/figures/results/stepper/stepper_fields_<name>.pdf
(+ .png), <name> in FIGURES: main_instant, main_mean (main text, three
cases); per case evolution_ped, evolution_canopy, tke (+ _barcelona, _paris);
small_scales (UrbanTALES and Barcelona), small_scales_paris; xz_components
(three cases).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import pathlib
from typing import Any, Sequence

import hydra
import matplotlib.pyplot as plt
import numpy as np
import paris
import style
import xarray as xr
from compute_rollout import plane_row
from matplotlib.patches import Rectangle
from omegaconf import DictConfig
from plot_ae import trajectory_labels
from plot_ae_fields import cax_at, colorbar, inflow_arrow, nice_ceil, scale_bar, show

REPO = pathlib.Path(__file__).resolve().parents[2]
FIG_DIR = pathlib.Path("manuscripts/scales_copy/figures/results/stepper")
PREFIX = "stepper_fields"
TRUTH = "uDALES"
MODELS = ["SCALES-S", "SCALES", "SSRolling", "Local-FNO"]
ZERO_SHOT = "SCALES\n(zero-shot)"
TRAJ = {"realistic": 3, "barcelona": 0}
# Columns (step-analysis folder, header) of each case. Barcelona: the
# fine-tuned models, then SCALES zero-shot.
COLUMNS = {
    "realistic": [(TRUTH, TRUTH), *[(m, m) for m in MODELS]],
    "barcelona": [
        (TRUTH, TRUTH),
        ("SCALES-S (fine-tuned)", "SCALES-S"),
        ("SCALES (fine-tuned)", "SCALES"),
        ("SSRolling", "SSRolling"),
        ("Local-FNO", "Local-FNO"),
        ("SCALES", ZERO_SHOT),
    ],
}
# 50-step rollout labels (full states) in the same column order.
FULL = {
    "realistic": [
        "dft_s_realistic",
        "dft_b_realistic",
        "ssrolling_realistic",
        "local_fno_realistic",
    ],
    "barcelona": [
        "dft_s_barcelona",
        "dft_b_barcelona",
        "ssrolling_barcelona",
        "local_fno_barcelona",
        "dft_b_realistic",
    ],
}
COLUMNS["paris"] = COLUMNS[
    "realistic"
]  # every model zero-shot (the block title says so)
BLOCK = {
    "realistic": "UrbanTALES (AU-Bri-V1)",
    "barcelona": "Barcelona (fine-tuned)",
    "paris": "Paris (zero-shot)",
}
LEADS = {
    "realistic": [1, 5, 10, 25, 50, 118],
    "barcelona": [1, 10, 50, 100, 300, 718],
}
EVOLUTION = {
    "realistic": [1, 10, 50, 118],
    "barcelona": [1, 10, 50, 718],
}
PARIS_LEADS = [
    1,
    10,
    50,
]  # Paris (LEADS and EVOLUTION): these and the last lead of its rollouts
XZ_LEADS = [10, 50]
TKE_WINDOW = 59  # leads (295 s): half an UrbanTALES rollout
DT = 5.0  # s per lead
DX = 4.0  # m
U_IN = r"U_\mathrm{in}"
SPEED = r"$|\mathbf{u}|$ (m/s)"
SPEED_N = rf"$|\mathbf{{u}}|/{U_IN}$"
VORT = rf"$\omega_z\Delta/{U_IN}$"
ERR_N = rf"$(|\hat{{\mathbf{{u}}}}|-|\mathbf{{u}}|)/{U_IN}$"
# Fixed colour limits, the same for both cases (fields / U_in; vorticity
# * DX / U_in; TKE / U_in^2; [2 m, canopy top]).
LIM = dict(
    speed=[(0.0, 1.2), (0.4, 1.4)],
    err=0.4,
    mean=1.0,
    mean_err=0.25,
    w=0.3,
    vort=0.2,
    tke=[0.06, 0.1],
    dtke=0.03,
    u_xz=1.5,
    w_xz=0.3,
)
OFF_SCALE = 0.5  # fraction of the fluid cells beyond the limits
ZOOM = "A"  # the Paris subdomain drawn at the common scale (rollout_extra.paris.zooms)
FULL_MODEL = "SCALES"  # the model whose error is drawn on the whole Paris plane
FIGURES = [
    "main_instant",
    "main_mean",
    "small_scales",
    "small_scales_paris",
    "xz_components",
] + [
    f + s
    for s in ("", "_barcelona", "_paris")
    for f in ("evolution_ped", "evolution_canopy", "tke")
]


# ---------------------------------------------------------------------------
# Helpers (numpy)
# ---------------------------------------------------------------------------


def speed(f: np.ndarray, axis: int) -> np.ndarray:
    return np.sqrt((np.asarray(f, dtype=np.float32) ** 2).sum(axis=axis))


def window_tke(v: np.ndarray, window: int) -> np.ndarray:
    """Resolved TKE (...) of v (lead, 3, ...): 0.5 sum_c var(v_c) within
    consecutive `window`-lead windows (about each window's own mean), averaged
    over the windows; leads beyond the last full window are dropped."""
    n = v.shape[0] // window
    w = v[: n * window].reshape(n, window, *v.shape[1:])
    return 0.5 * w.var(axis=1, dtype=np.float64).sum(axis=1).mean(axis=0)


def plane_nrmse(
    pred: np.ndarray, truth: np.ndarray, fluid: np.ndarray, u: float
) -> float:
    """RMSE over u, v, w (3, y, x) on the fluid cells, in % of u."""
    return (
        100
        * float(np.sqrt(np.mean(((pred - truth) ** 2)[:, fluid], dtype=np.float64)))
        / u
    )


def rel_l2(pred: np.ndarray, truth: np.ndarray, fluid: np.ndarray) -> float:
    """||pred - truth|| / ||truth|| over the fluid cells (and components), %."""
    return 100 * float(
        np.sqrt(
            ((pred - truth) ** 2)[..., fluid].sum(dtype=np.float64)
            / (truth**2)[..., fluid].sum(dtype=np.float64)
        )
    )


def vorticity(u: np.ndarray, v: np.ndarray, fluid: np.ndarray, d: float) -> np.ndarray:
    """omega_z = dv/dx - du/dy (central differences, 1/s) on (y, x) planes;
    NaN next to buildings and at the domain edges."""
    om = np.full(u.shape, np.nan, dtype=np.float32)
    om[..., 1:-1, 1:-1] = (
        v[..., 1:-1, 2:] - v[..., 1:-1, :-2] - u[..., 2:, 1:-1] + u[..., :-2, 1:-1]
    ) / (2 * d)
    ok = fluid.copy()
    ok[1:-1, 1:-1] &= (
        fluid[1:-1, 2:] & fluid[1:-1, :-2] & fluid[2:, 1:-1] & fluid[:-2, 1:-1]
    )
    ok[[0, -1]] = False
    ok[:, [0, -1]] = False
    return np.where(ok, om, np.nan)


def tlabel(lead: int) -> str:
    return f"$t$ = {DT * lead:.0f} s"


# ---------------------------------------------------------------------------
# Caches
# ---------------------------------------------------------------------------


class Paths:
    def __init__(self, cfg: DictConfig) -> None:
        self.extra = pathlib.Path(cfg.rollout_extra.bulk_dir)
        self.full = pathlib.Path(cfg.rollout.bulk_dir)
        self.results = REPO / cfg.results_dir
        self.cache = self.results / "rollout_figs"
        self.split = str(cfg.split)
        self.data = {k: REPO / str(v.data_dir) for k, v in cfg.rollout.setups.items()}

    def truth_state(self, setup: str, traj: int) -> pathlib.Path:
        return self.data[setup] / "state" / self.split / f"sample_{traj:04d}.nc"

    def ref(self, setup: str, traj: int) -> dict[str, Any]:
        return json.loads(
            (self.extra / setup / "truth" / f"reference_{traj:02d}.json").read_text()
        )

    def step(self, setup: str, source: str, traj: int) -> pathlib.Path:
        return self.extra / setup / source / f"traj_{traj:02d}.nc"


def geometry(paths: Paths, setup: str, traj: int) -> dict[str, Any]:
    """Fluid mask (z, y, x), coordinates, the (y, x) index of the tallest
    building (y: compute_rollout.plane_row)."""
    with xr.open_dataset(paths.truth_state(setup, traj)) as st:
        fluid = st["blanking"].values == 0
        x, y, z = st["xt"].values, st["yt"].values, st["zt"].values
    iy = plane_row(fluid)  # the x-z plane of results/rollout slices
    solid = ~fluid[:, iy]
    roof = np.where(solid.any(0), solid.shape[0] - np.argmax(solid[::-1], axis=0), 0)
    return dict(fluid=fluid, x=x, y=y, z=z, iy=int(iy), ix=int(np.argmax(roof)))


def cache_case(
    paths: Paths, setup: str, traj: int, sources: Sequence[str], path: pathlib.Path
) -> None:
    """fields_<setup>_XX.nc (see the module docstring)."""
    ref = paths.ref(setup, traj)
    geo = geometry(paths, setup, traj)
    kc, leads = int(ref["k_c"]), LEADS[setup]
    out: dict[str, list[np.ndarray]] = {}
    for src in sources:
        print(f"  {setup} {traj} {src}", flush=True)
        with xr.open_dataset(paths.step(setup, src, traj)) as ds:
            all_leads = list(ds["lead"].values)
            planes = ds["planes"].values  # (lead, 3, level, y, x)
        put = out.setdefault
        put("planes", []).append(planes[[all_leads.index(k) for k in leads]])
        put("mean_speed", []).append(speed(planes[:, :, 0], 1).mean(0))
        put("mean_vel", []).append(planes[:, :, 0].mean(0, dtype=np.float64))
        put("tke", []).append(window_tke(planes, TKE_WINDOW))
        del planes
    with xr.open_dataset(
        paths.data[setup] / "param" / paths.split / f"sample_{traj:04d}.nc"
    ) as prm:
        u_state = prm["velocity_magnitude"].values[[1 + k for k in leads]]
    ds = xr.Dataset(
        {
            "planes": (
                ("source", "lead", "component", "level", "y", "x"),
                np.stack(out["planes"]),
            ),
            "mean_speed": (("source", "y", "x"), np.stack(out["mean_speed"])),
            "mean_vel": (("source", "component", "y", "x"), np.stack(out["mean_vel"])),
            "tke": (("source", "level", "y", "x"), np.stack(out["tke"])),
            "u_state": (("lead",), u_state),
            "fluid": (("z", "y", "x"), geo["fluid"]),
        },
        coords=dict(
            source=list(sources),
            lead=leads,
            component=["u", "v", "w"],
            level=[0, kc],
            x=geo["x"],
            y=geo["y"],
            z=geo["z"],
        ),
        attrs=dict(
            ref,
            traj=traj,
            n_leads=len(all_leads),
            tke_window=TKE_WINDOW,
            tke_windows=len(all_leads) // TKE_WINDOW,
        ),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    enc: dict[str, dict] = {
        k: dict(zlib=True, complevel=4, dtype="float32") for k in ds.data_vars
    }
    enc["fluid"] = dict(dtype="int8", zlib=True)
    ds.to_netcdf(path, encoding=enc)


def cache_xz(paths: Paths, setup: str, traj: int, path: pathlib.Path) -> None:
    """u, v, w in the x-z plane through the tallest building at XZ_LEADS from
    the 50-step full states (uDALES: truth frame 1 + lead)."""
    geo = geometry(paths, setup, traj)
    iy = geo["iy"]
    rows = []
    with xr.open_dataset(paths.truth_state(setup, traj)) as st:
        rows.append(
            np.stack(
                [
                    [st[c].isel(time=1 + k, yt=iy).values for c in "uvw"]
                    for k in XZ_LEADS
                ]
            )
        )
    for label in FULL[setup]:
        with xr.open_dataset(
            paths.full / setup / "rollouts" / label / f"sample_{traj:04d}.nc"
        ) as ds:
            li = [list(ds["lead"].values).index(k) for k in XZ_LEADS]
            rows.append(
                np.stack([[ds[c].isel(time=i, y=iy).values for c in "uvw"] for i in li])
            )
    ds = xr.Dataset(
        {
            "uvw": (("source", "lead", "component", "z", "x"), np.stack(rows)),
            "fluid_xz": (("z", "x"), geo["fluid"][:, iy]),
        },
        coords=dict(
            source=[h for _, h in COLUMNS[setup]],
            lead=XZ_LEADS,
            component=["u", "v", "w"],
            x=geo["x"],
            z=geo["z"],
        ),
        attrs=dict(
            traj=traj,
            iy=iy,
            ix=geo["ix"],
            y_m=float(geo["y"][iy]),
            U_in=float(paths.ref(setup, traj)["U_in"]),
        ),
    )
    ds.to_netcdf(
        path,
        encoding={"uvw": dict(zlib=True, complevel=4), "fluid_xz": dict(dtype="int8")},
    )


def paris_planes(
    path: pathlib.Path, leads: Sequence[int], window: int
) -> dict[str, np.ndarray]:
    """The reductions of cache_case from one Paris traj_00.nc, streamed in
    `window`-lead chunks (the planes are 17 MB per lead): planes at
    `leads`, mean_speed, mean_vel and window_tke (the same definitions)."""
    import netCDF4

    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        var, n = ds["planes"], ds.dimensions["lead"].size
        assert list(ds["lead"][:]) == list(range(1, n + 1))
        put: dict[str, Any] = dict(planes={}, speed=0.0, vel=0.0, tke=[])
        for lo in range(0, n, window):
            p = np.asarray(
                var[lo : lo + window], dtype=np.float32
            )  # (lead, 3, level, y, x)
            put["planes"] |= {k: p[k - 1 - lo] for k in leads if lo < k <= lo + len(p)}
            put["speed"] = put["speed"] + speed(p[:, :, 0], 1).sum(0, dtype=np.float64)
            put["vel"] = put["vel"] + p[:, :, 0].sum(0, dtype=np.float64)
            if len(p) == window:
                put["tke"].append(window_tke(p, window))
            del p
    return dict(
        planes=np.stack([put["planes"][k] for k in leads]),
        mean_speed=put["speed"] / n,
        mean_vel=put["vel"] / n,
        tke=np.mean(put["tke"], axis=0),
        n_leads=n,
        tke_windows=len(put["tke"]),
    )


def cache_paris(cfg: DictConfig, path: pathlib.Path) -> None:
    """fields_paris.nc of the map case (`rollout_extra.paris.map_case`) in the
    layout of fields_<setup>_XX.nc: the full 768 x 896 planes (zooms are cut
    when plotting)."""
    case = str(cfg.rollout_extra.paris.map_case)
    ref = paris.reference(cfg, case)
    leads, out = [*PARIS_LEADS, paris.n_leads(cfg, case)], {}
    for src, _ in COLUMNS["paris"]:
        print(f"  paris {src}", flush=True)
        folder = TRUTH if src == TRUTH else paris.folders(cfg)[src]
        out[src] = paris_planes(paris.reductions(cfg, case, folder), leads, TKE_WINDOW)
    z, y, x = paris.grid(cfg, case)
    ds = xr.Dataset(
        {
            **{
                k: (dims, np.stack([o[k] for o in out.values()]))
                for k, dims in (
                    ("planes", ("source", "lead", "component", "level", "y", "x")),
                    ("mean_speed", ("source", "y", "x")),
                    ("mean_vel", ("source", "component", "y", "x")),
                    ("tke", ("source", "level", "y", "x")),
                )
            },
            "u_state": (
                ("lead",),
                paris.inflow(cfg, case)[[paris.START + k for k in leads]],
            ),
            "fluid": (("z", "y", "x"), paris.fluid(cfg, case)),
        },
        coords=dict(
            source=list(out),
            lead=leads,
            component=["u", "v", "w"],
            level=[0, int(ref["k_c"])],
            x=x,
            y=y,
            z=z,
        ),
        attrs=dict(
            ref,
            traj=0,
            case=case,
            n_leads=out[TRUTH]["n_leads"],
            tke_window=TKE_WINDOW,
            tke_windows=out[TRUTH]["tke_windows"],
            inflow_angle_mean=float(np.mean(paris.inflow_angle(cfg, case))),
        ),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    enc: dict[str, dict] = {
        k: dict(zlib=True, complevel=4, dtype="float32") for k in ds.data_vars
    }
    enc["fluid"] = dict(dtype="int8", zlib=True)
    ds.to_netcdf(path, encoding=enc)


def cache_xz_paris(cfg: DictConfig, path: pathlib.Path) -> None:
    """fields_xz_paris.nc in the layout of fields_xz_<setup>_XX.nc: the x-z
    plane through the tallest building inside zoom ZOOM (compute_rollout.
    plane_row on that box) at XZ_LEADS of the full-length rollouts (uDALES:
    paris.truth_fields_file)."""
    case = str(cfg.rollout_extra.paris.map_case)
    z, y, x = paris.grid(cfg, case)
    fluid = paris.fluid(cfg, case)
    y0, x0, side = cfg.rollout_extra.paris.zooms[ZOOM]
    iy0, ix0, n = (
        int(np.searchsorted(y, y0)),
        int(np.searchsorted(x, x0)),
        int(round(side / DX)),
    )
    box = fluid[:, iy0 : iy0 + n, ix0 : ix0 + n]
    iy = iy0 + plane_row(box)
    solid = ~fluid[:, iy, ix0 : ix0 + n]
    roof = np.where(solid.any(0), solid.shape[0] - np.argmax(solid[::-1], axis=0), 0)
    rows = []
    for src, _ in COLUMNS["paris"]:
        print(f"  paris x-z {src}", flush=True)
        f = paris.Fields(
            paris.truth_fields_file(cfg, case)
            if src == TRUTH
            else paris.fields_file(cfg, case, paris.folders(cfg)[src])
        )
        rows.append(np.stack([f.lead(k)[:, :, iy] for k in XZ_LEADS]))
        f.close()
    ds = xr.Dataset(
        {
            "uvw": (("source", "lead", "component", "z", "x"), np.stack(rows)),
            "fluid_xz": (("z", "x"), fluid[:, iy]),
        },
        coords=dict(
            source=[h for _, h in COLUMNS["paris"]],
            lead=XZ_LEADS,
            component=["u", "v", "w"],
            x=x,
            z=z,
        ),
        attrs=dict(
            traj=0,
            case=case,
            iy=iy,
            ix=ix0 + int(np.argmax(roof)),
            y_m=float(y[iy]),
            U_in=float(paris.reference(cfg, case)["U_in"]),
        ),
    )
    ds.to_netcdf(
        path,
        encoding={"uvw": dict(zlib=True, complevel=4), "fluid_xz": dict(dtype="int8")},
    )


def cached(path: pathlib.Path, force: bool, make: Any) -> xr.Dataset:
    if force or not path.exists():
        print(f"caching {path.name}", flush=True)
        make(path)
    ds = xr.load_dataset(path)
    for k in ("fluid", "fluid_xz"):
        if k in ds:
            ds[k] = ds[k].astype(bool)
    return ds


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Case:
    setup: str
    c: xr.Dataset
    angle: float
    zooms: dict[str, Sequence[float]] | None = (
        None  # Paris: name -> (y0, x0, side) in m
    )

    def zoom(self, name: str) -> Case:
        """The case cut to the zoom box `name` (attr `zoom`)."""
        y0, x0, side = self.zooms[name]  # type: ignore[index]
        iy, ix = (
            int(np.searchsorted(self.c[d].values, v)) for d, v in (("y", y0), ("x", x0))
        )
        n = int(round(side / DX))
        return Case(
            self.setup,
            self.c.isel(y=slice(iy, iy + n), x=slice(ix, ix + n)).assign_attrs(
                zoom=name
            ),
            self.angle,
        )

    def view(self) -> Case:
        """The panels of the figures at the common scale: zoom ZOOM of a case
        with zooms, else the case itself."""
        return self.zoom(ZOOM) if self.zooms else self

    @property
    def columns(self) -> list[tuple[str, str]]:
        return COLUMNS[self.setup]

    @property
    def u_in(self) -> float:
        return float(self.c.attrs["U_in"])

    @property
    def kc(self) -> int:
        return int(self.c.attrs["k_c"])

    @property
    def extent(self) -> list[float]:
        return extent(self.c["x"].values, self.c["y"].values)

    def fluid(self, level: int) -> np.ndarray:
        return self.c["fluid"].values[self.kc if level else 0]

    def src(self, var: str, source: str) -> np.ndarray:
        return self.c[var].values[list(self.c["source"].values).index(source)]

    def plane(self, source: str, lead: int, level: int) -> np.ndarray:
        """(3, y, x) u, v, w at `lead` on plane `level` (0: 2 m, 1: k_c)."""
        return self.src("planes", source)[
            list(self.c["lead"].values).index(lead), :, level
        ]

    def last(self) -> int:
        return int(self.c.attrs["n_leads"])


class Sheet:
    """Stacked blocks of equal-width panels at absolute positions (inches).
    `blocks`: (key, rows, aspect, head) with `head` the space above the block
    for its column headers. `split`: the columns from this one on stand apart
    (e.g. the marked zero-shot column). `pw`: a fixed panel width, the grid
    then centred on the page. Row labels and the block label go on the left."""

    def __init__(
        self,
        blocks: Sequence[tuple[str, int, float, float]],
        ncols: int,
        split: int | None = None,
        left: float = 0.56,
        right: float = 0.03,
        gap: float = 0.04,
        xgap: float = 0.12,
        bgap: float = 0.1,
        bottom: float = 0.03,
        hgap: float | None = None,
        pw: float | None = None,
    ) -> None:
        W = style.TEXT_WIDTH
        hgap = gap if hgap is None else hgap
        shift = xgap - gap if split is not None else 0.0
        free = W - left - right - gap * (ncols - 1) - shift
        self.pw = free / ncols if pw is None else pw
        self.x0 = (free - ncols * self.pw) / 2  # left offset of a centred grid
        left += self.x0
        self.x = [
            left
            + j * (self.pw + gap)
            + (shift if split is not None and j >= split else 0)
            for j in range(ncols)
        ]
        self.y: dict[str, list[float]] = {}
        self.ph: dict[str, float] = {}
        y = 0.0
        for i, (key, rows, aspect, head) in enumerate(blocks):
            y += head + (bgap if i else 0)
            self.ph[key] = self.pw * aspect
            self.y[key] = [y + r * (self.ph[key] + hgap) for r in range(rows)]
            y = self.y[key][-1] + self.ph[key]
        self.W, self.H, self.left = W, y + bottom, left
        self.fig = plt.figure(figsize=(W, self.H))

    def ax(self, key: str, r: int, j: int, aspect: float | None = None) -> plt.Axes:
        """The panel of row r, column j; `aspect`: a shorter panel (height /
        width), centred in the row."""
        h = self.ph[key] if aspect is None else self.pw * aspect
        y = self.y[key][r] + (self.ph[key] - h) / 2
        return self.fig.add_axes(
            [self.x[j] / self.W, 1 - (y + h) / self.H, self.pw / self.W, h / self.H]
        )

    def head(self, key: str, j: int, text: str) -> None:
        self.fig.text(
            (self.x[j] + self.pw / 2) / self.W,
            1 - (self.y[key][0] - 0.025) / self.H,
            text,
            ha="center",
            va="bottom",
            fontsize=7,
            linespacing=0.95,
        )

    def row_label(
        self, key: str, r: int, text: str, rotation: float = 90, fontsize: float = 7
    ) -> None:
        self.fig.text(
            (self.left - 0.05) / self.W,
            1 - (self.y[key][r] + self.ph[key] / 2) / self.H,
            text,
            rotation=rotation,
            ha="right",
            va="center",
            fontsize=fontsize,
            multialignment="center",
        )

    def block_label(self, key: str, text: str) -> None:
        y = (self.y[key][0] + self.y[key][-1] + self.ph[key]) / 2
        self.fig.text(
            (self.x0 + 0.01) / self.W,
            1 - y / self.H,
            text,
            rotation=90,
            ha="left",
            va="center",
            fontsize=7.5,
            fontweight="bold",
        )

    def cbar(
        self,
        im: Any,
        key: str,
        r0: int,
        r1: int,
        label: str,
        x: float | None = None,
        **kw: Any,
    ) -> Any:
        """A colour bar next to rows r0..r1 of a block, at x (default: right
        of the last column)."""
        y0 = self.y[key][r0]
        h = self.y[key][r1] + self.ph[key] - y0
        x = self.x[-1] + self.pw + 0.07 if x is None else x
        return sym_ticks(
            colorbar(
                self.fig,
                im,
                cax_at(self.fig, x, y0 + 0.05 * h, 0.06, 0.9 * h),
                label,
                **kw,
            )
        )

    def scale_bar(self, x: float, y: float, length_m: float = 100.0) -> None:
        """A scale bar starting at (x, y) inches from the top left."""
        length = length_m * self.pw / self.span_m
        ax = self.fig.add_axes(
            [x / self.W, 1 - (y + 0.02) / self.H, length / self.W, 0.04 / self.H]
        )
        ax.plot([0, 1], [0, 0], color="#111111", lw=1.3, solid_capstyle="butt")
        ax.set(xlim=(0, 1), ylim=(-1, 1))
        ax.set_axis_off()
        self.fig.text(
            (x + length / 2) / self.W,
            1 - (y - 0.03) / self.H,
            f"{length_m:g} m",
            ha="center",
            va="bottom",
            fontsize=5.5,
        )

    span_m = 224 * DX  # panel width in metres (both cases: 224 cells)


def sym_ticks(cb: Any) -> Any:
    """Ticks at -hi, -hi/2, 0, hi/2, hi on a symmetric colour bar."""
    lo, hi = cb.mappable.get_clim()
    if lo == -hi:
        t = np.array([-hi, -hi / 2, 0, hi / 2, hi])
        cb.set_ticks(t)
        cb.set_ticklabels([f"{v:g}".replace("-", "−") for v in t])
    return cb


def extent(x: np.ndarray, y: np.ndarray) -> list[float]:
    dx, dy = x[1] - x[0], y[1] - y[0]
    return [x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2]


def angle_of(results: pathlib.Path, setup: str, traj: int) -> float:
    with xr.open_dataset(
        results / "rollout" / setup / "per_sample" / f"sample_{traj:04d}.nc"
    ) as ds:
        return float(ds.attrs["inflow_angle_mean"])


def case_name(results: pathlib.Path, setup: str, traj: int) -> str:
    if setup == "barcelona":
        return f"Barcelona {traj + 1}"
    geoms, seen = [], {}
    for p in sorted((results / "rollout" / setup / "per_sample").glob("sample_*.nc")):
        with xr.open_dataset(p) as ds:
            geoms.append(str(ds.attrs["geometry"]))
            seen[int(ds.attrs["sample"])] = int(ds.attrs["seen_in_training"])
    name = trajectory_labels(geoms, setup)[traj]
    return f"{name} ({'seen' if seen[traj] else 'unseen'} layout)"


def panel(
    ax: plt.Axes,
    field: np.ndarray,
    fluid: np.ndarray,
    cmap: str,
    lo: float,
    hi: float,
    ext: Sequence[float],
    window: Sequence[float] | None = None,
    outline: bool = True,
) -> Any:
    """`show`, or a note in place of a field that only fills the colour
    scale (more than OFF_SCALE of the fluid cells beyond the limits; returns
    None then). `outline`: False draws the buildings without outlines."""
    f = field[fluid]
    solid = None if outline else np.zeros_like(fluid)
    if np.mean((f < lo) | (f > hi)) <= OFF_SCALE:
        return show(
            ax, field, fluid, cmap, lo, hi, extent=ext, window=window, solid=solid
        )
    show(
        ax,
        np.zeros_like(field),
        fluid,
        "Greys",
        0,
        1,
        extent=ext,
        window=window,
        solid=solid,
    )
    ax.text(
        0.5,
        0.5,
        "off the\ncolour scale",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=6,
        bbox=dict(fc="white", ec="0.4", lw=0.4, pad=1.5),
        zorder=8,
    )
    return None


def inset(ax: plt.Axes, text: str) -> None:
    ax.text(
        0.03,
        0.03,
        text,
        transform=ax.transAxes,
        fontsize=5.5,
        bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85),
        zorder=8,
    )


def full_panel(
    ax: plt.Axes,
    k: Case,
    field: np.ndarray,
    level: int,
    cmap: str,
    lo: float,
    hi: float,
    name: str | None = None,
    bar: bool = False,
) -> Any:
    """`field` on the whole Paris plane: buildings grey without outlines (too
    fine at this size), the ZOOM box marked; `name` in the upper right corner,
    a 1 km scale bar if `bar` (None: off the colour scale, as `panel`)."""
    im = panel(ax, field, k.fluid(level), cmap, lo, hi, k.extent, outline=False)
    y0, x0, side = k.zooms[ZOOM]  # type: ignore[index]
    for ec, lw in (("#111111", 1.4), ("white", 0.7)):
        ax.add_patch(
            Rectangle((x0, y0), side, side, fill=False, ec=ec, lw=lw, zorder=9)
        )
    ax.text(
        x0 + 40,
        y0 + side - 40,
        ZOOM,
        ha="left",
        va="top",
        fontsize=6,
        fontweight="bold",
        zorder=10,
        bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.85),
    )
    if name:
        ax.text(
            0.97,
            0.97,
            name,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=6,
            zorder=10,
            bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85),
        )
    if bar:
        scale_bar(ax, 1000.0)
    return im


def two_blocks(cases: Sequence[Case], rows: int, **kw: Any) -> Sheet:
    """The sheet of the figures with both cases: six columns (uDALES, the
    four models, the zero-shot column), column headers, block labels. A case
    with zooms (Paris): its five columns show zoom ZOOM, the sixth the whole
    plane."""
    blocks = [
        (
            k.setup,
            rows,
            k.view().c.sizes["y"] / k.view().c.sizes["x"],
            0.26 if len(k.columns) == 6 or k.zooms else 0.15,
        )
        for k in cases
    ]
    s = Sheet(blocks, 6, split=5, **kw)
    for k in cases:
        for j, (_, name) in enumerate(k.columns):
            s.head(k.setup, j, f"{name}\nzoom {ZOOM}" if k.zooms else name)
        if k.zooms:
            s.head(k.setup, 5, "full domain")
        s.block_label(k.setup, BLOCK[k.setup])
    return s


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def fig_main_instant(cases: Sequence[Case], path: pathlib.Path) -> None:
    """|u| / U_in at 2 m at the last lead of the full-length rollouts and its
    error; inset: nRMSE of the 2 m plane in % of that state's inflow speed."""
    s = two_blocks(cases, 2)
    (lo, hi), e = LIM["speed"][0], LIM["err"]
    ims: dict[str, Any] = {}
    for case in cases:
        k = case.view()
        key, lead, fluid = k.setup, case.last(), k.fluid(0)
        truth = k.plane(TRUTH, lead, 0)
        u_n = float(k.c["u_state"].sel(lead=lead))
        for j, (src, _) in enumerate(k.columns):
            p = k.plane(src, lead, 0)
            ax = s.ax(key, 0, j)
            ims["speed"] = panel(
                ax, speed(p, 0) / k.u_in, fluid, style.CMAP_SPEED, lo, hi, k.extent
            ) or ims.get("speed")
            if j == 0:
                inflow_arrow(ax, k.angle)
                continue
            ax = s.ax(key, 1, j)
            ims["err"] = panel(
                ax,
                (speed(p, 0) - speed(truth, 0)) / k.u_in,
                fluid,
                style.CMAP_SIGNED,
                -e,
                e,
                k.extent,
            ) or ims.get("err")
            nrmse = f"nRMSE {plane_nrmse(p, truth, fluid, u_n):.1f}%"
            if case.zooms:  # Paris: the whole plane first, then the zoom
                nrmse = f"nRMSE {plane_nrmse(case.plane(src, lead, 0), case.plane(TRUTH, lead, 0), case.fluid(0), u_n):.1f}% (full)\n{nrmse[6:]} (zoom {ZOOM})"
            inset(ax, nrmse)
        if case.zooms:  # the whole plane: uDALES, the SCALES error
            truth, p, aspect = (
                case.plane(TRUTH, lead, 0),
                case.plane(FULL_MODEL, lead, 0),
                case.c.sizes["y"] / case.c.sizes["x"],
            )
            ax = s.ax(key, 0, 5, aspect)
            full_panel(
                ax,
                case,
                speed(truth, 0) / case.u_in,
                0,
                style.CMAP_SPEED,
                lo,
                hi,
                TRUTH,
                bar=True,
            )
            inflow_arrow(ax, case.angle)
            ax = s.ax(key, 1, 5, aspect)
            full_panel(
                ax,
                case,
                (speed(p, 0) - speed(truth, 0)) / case.u_in,
                0,
                style.CMAP_SIGNED,
                -e,
                e,
                FULL_MODEL,
            )
            inset(ax, f"nRMSE {plane_nrmse(p, truth, case.fluid(0), u_n):.1f}%")
        s.row_label(key, 0, f"{SPEED_N}\n{tlabel(lead)}")
        s.row_label(key, 1, f"error\n{tlabel(lead)}")
        s.scale_bar(s.x[0] + 0.35 * s.pw, s.y[key][1] + 0.5 * s.ph[key])
    first = cases[0].setup  # its free sixth column holds the colour bars
    s.cbar(ims["speed"], first, 0, 0, SPEED_N, x=s.x[5], extend="max")
    s.cbar(ims["err"], first, 1, 1, ERR_N, x=s.x[5], extend="both")
    style.save(s.fig, path)


def fig_main_mean(cases: Sequence[Case], path: pathlib.Path) -> None:
    """Time mean of |u| / U_in at 2 m over the whole rollout and its error;
    inset: mean-velocity error of the plane (the table's definition)."""
    s = two_blocks(cases, 2)
    hi, e = LIM["mean"], LIM["mean_err"]
    ims: dict[str, Any] = {}
    for case in cases:
        k = case.view()
        key, fluid = k.setup, k.fluid(0)
        truth = k.src("mean_speed", TRUTH)
        for j, (src, _) in enumerate(k.columns):
            m = k.src("mean_speed", src)
            ax = s.ax(key, 0, j)
            ims["mean"] = panel(
                ax, m / k.u_in, fluid, style.CMAP_SPEED, 0, hi, k.extent
            ) or ims.get("mean")
            if j == 0:
                inflow_arrow(ax, k.angle)
                continue
            ax = s.ax(key, 1, j)
            ims["err"] = panel(
                ax, (m - truth) / k.u_in, fluid, style.CMAP_SIGNED, -e, e, k.extent
            ) or ims.get("err")
            err = f"{rel_l2(k.src('mean_vel', src), k.src('mean_vel', TRUTH), fluid):.1f}%"
            if case.zooms:  # Paris: the whole plane first, then the zoom
                err = f"{rel_l2(case.src('mean_vel', src), case.src('mean_vel', TRUTH), case.fluid(0)):.1f}% (full)\n{err} (zoom {ZOOM})"
            inset(ax, f"mean-vel. err. {err}")
        if case.zooms:  # the whole plane: uDALES, the SCALES error
            truth, m, aspect = (
                case.src("mean_speed", TRUTH),
                case.src("mean_speed", FULL_MODEL),
                case.c.sizes["y"] / case.c.sizes["x"],
            )
            ax = s.ax(key, 0, 5, aspect)
            full_panel(
                ax, case, truth / case.u_in, 0, style.CMAP_SPEED, 0, hi, TRUTH, bar=True
            )
            inflow_arrow(ax, case.angle)
            ax = s.ax(key, 1, 5, aspect)
            full_panel(
                ax,
                case,
                (m - truth) / case.u_in,
                0,
                style.CMAP_SIGNED,
                -e,
                e,
                FULL_MODEL,
            )
            inset(
                ax,
                f"mean-vel. err. {rel_l2(case.src('mean_vel', FULL_MODEL), case.src('mean_vel', TRUTH), case.fluid(0)):.1f}%",
            )
        minutes = DT * case.last() / 60
        s.row_label(
            key,
            0,
            rf"$\overline{{|\mathbf{{u}}|}}/{U_IN}$" + f"\n{minutes:.0f} min mean",
        )
        s.row_label(key, 1, "error")
        s.scale_bar(s.x[0] + 0.35 * s.pw, s.y[key][1] + 0.5 * s.ph[key])
    first = cases[0].setup
    s.cbar(
        ims["mean"],
        first,
        0,
        0,
        rf"$\overline{{|\mathbf{{u}}|}}/{U_IN}$",
        x=s.x[5],
        extend="max",
    )
    s.cbar(ims["err"], first, 1, 1, rf"error$/{U_IN}$", x=s.x[5], extend="both")
    style.save(s.fig, path)


def source_sheet(
    k: Case,
    ncols: int,
    height: float,
    head: float,
    aspect: float | None = None,
    **kw: Any,
) -> tuple[Sheet, list[tuple[str, int, str]]]:
    """The sheet of the figures with rows = sources: uDALES and the models
    (block "m"), on Barcelona SCALES zero-shot as a separate last row (block
    "zs", below a dashed line). The panel size is set by `height` (inches,
    the whole figure); returns the sheet and the rows (block, row, header)."""
    aspect = k.c.sizes["y"] / k.c.sizes["x"] if aspect is None else aspect
    n, zs = 5, len(k.columns) > 5
    hgap, bgap = kw.pop("hgap", 0.04), 0.14
    fixed = head + kw.get("bottom", 0.03) + (n - 1) * hgap + (bgap if zs else 0)
    blocks = [("m", n, aspect, head)] + ([("zs", 1, aspect, 0.0)] if zs else [])
    s = Sheet(
        blocks,
        ncols,
        hgap=hgap,
        bgap=bgap,
        pw=(height - fixed) / (n + zs) / aspect,
        **kw,
    )
    rows = [("m", r, name) for r, (_, name) in enumerate(k.columns[:n])] + [
        ("zs", 0, h) for _, h in k.columns[n:]
    ]
    for key, r, name in rows:
        s.row_label(key, r, name, rotation=0, fontsize=6.5)
    if zs:
        y = 1 - (s.y["zs"][0] - bgap / 2) / s.H
        s.fig.add_artist(
            plt.Line2D(
                [(s.x0 + 0.03) / s.W, (s.x[-1] + s.pw) / s.W],
                [y, y],
                color="0.45",
                lw=0.5,
                ls="--",
            )
        )
    return s, rows


def hbar(s: Sheet, im: Any, x: float, y: float, w: float, label: str, **kw: Any) -> Any:
    """A horizontal colour bar at (x, y) inches from the top left, w wide;
    a symmetric one ticked at -hi, 0, hi only."""
    cb = colorbar(
        s.fig, im, cax_at(s.fig, x, y, w, 0.06), label, orientation="horizontal", **kw
    )
    lo, hi = im.get_clim()
    if lo == -hi:
        cb.set_ticks([lo, 0, hi])
        cb.set_ticklabels([f"{v:g}".replace("-", "−") for v in (lo, 0, hi)])
    return cb


def fig_small_scales(cases: Sequence[Case], lead: int, path: pathlib.Path) -> None:
    """Canopy top at `lead`: w / U_in and the vertical vorticity
    omega_z DX / U_in (DX: the grid spacing, the same in both cases); rows =
    sources, columns = (w, omega_z) per case. The UrbanTALES cells of the
    zero-shot row hold the colour bars and the scale bar."""
    r, b = cases
    zs = len(b.columns) > 5  # else (Paris, two zooms): colour bars below
    s, rows = source_sheet(
        b,
        4,
        7.25 if zs else 6.5,
        0.36,
        aspect=r.c.sizes["y"] / r.c.sizes["x"],
        split=2,
        left=0.62,
        xgap=0.16,
        **({} if zs else dict(bottom=0.5)),
    )
    ims: dict[str, Any] = {}
    for g, k in enumerate(cases):
        fluid, aspect = k.fluid(1), k.c.sizes["y"] / k.c.sizes["x"]
        z = 2 + DX * k.kc
        name = {
            "realistic": "UrbanTALES, AU-Bri-V1",
            "barcelona": "Barcelona 1 (fine-tuned)",
        }.get(k.setup) or f"Paris (zero-shot), zoom {k.c.attrs.get('zoom')}"
        s.fig.text(
            (s.x[2 * g] + s.pw + 0.02) / s.W,
            1 - (s.y["m"][0] - 0.2) / s.H,
            f"{name}, $z$ = {z:.0f} m",
            ha="center",
            va="bottom",
            fontsize=7,
        )
        s.head("m", 2 * g, f"$w/{U_IN}$")
        s.head("m", 2 * g + 1, VORT)
        for (key, i, _), (src, _) in zip(rows, k.columns):
            p = k.plane(src, lead, 1)
            om = vorticity(p[0], p[1], fluid, DX) * DX / k.u_in
            ax = s.ax(key, i, 2 * g, aspect)
            ims["w"] = panel(
                ax,
                p[2] / k.u_in,
                fluid,
                style.CMAP_SIGNED,
                -LIM["w"],
                LIM["w"],
                k.extent,
            ) or ims.get("w")
            if src == TRUTH:
                inflow_arrow(ax, k.angle)
            ims["om"] = panel(
                s.ax(key, i, 2 * g + 1, aspect),
                np.nan_to_num(om),
                fluid,
                style.CMAP_SIGNED,
                -LIM["vort"],
                LIM["vort"],
                k.extent,
            ) or ims.get("om")
    y = s.y["zs"][0] + 0.25 * s.ph["zs"] if zs else s.H - 0.32
    hbar(
        s, ims["w"], s.x[0] + 0.08 * s.pw, y, 0.84 * s.pw, f"$w/{U_IN}$", extend="both"
    )
    hbar(s, ims["om"], s.x[1] + 0.08 * s.pw, y, 0.84 * s.pw, VORT, extend="both")
    if zs:
        s.scale_bar(s.x[0] + 0.08 * s.pw, s.y["zs"][0] + 0.75 * s.ph["zs"])
    else:
        s.scale_bar(s.x[2] + 0.08 * s.pw, y + 0.05)
    style.save(s.fig, path)


def fig_evolution(case: Case, level: int, path: pathlib.Path) -> None:
    """|u| / U_in on plane `level` (0: 2 m, 1: canopy top): rows = sources,
    columns = lead times; a case with zooms (Paris): zoom ZOOM, and a last
    column with the whole plane at the last lead."""
    k, full = case.view(), bool(case.zooms)
    leads = EVOLUTION[k.setup] if k.setup in EVOLUTION else [*PARIS_LEADS, k.last()]
    kw = dict(split=len(leads), xgap=0.14) if full else {}
    s, rows = source_sheet(
        k,
        len(leads) + full,
        5.85 if full else 7.4,
        0.27 if full else 0.17,
        left=0.62,
        right=0.62,
        bottom=0.22,
        **kw,
    )
    lo, hi = LIM["speed"][level]
    fluid = k.fluid(level)
    im = None
    for j, lead in enumerate(leads):
        s.head("m", j, f"{tlabel(lead)}\nzoom {ZOOM}" if full else tlabel(lead))
        for (key, r, _), (src, _) in zip(rows, k.columns):
            ax = s.ax(key, r, j)
            im = (
                panel(
                    ax,
                    speed(k.plane(src, lead, level), 0) / k.u_in,
                    fluid,
                    style.CMAP_SPEED,
                    lo,
                    hi,
                    k.extent,
                )
                or im
            )
            if src == TRUTH and j == 0:
                inflow_arrow(ax, k.angle)
    if full:
        s.head("m", len(leads), f"{tlabel(leads[-1])}\nfull domain")
        for (key, r, _), (src, _) in zip(rows, k.columns):
            ax = s.ax(key, r, len(leads), case.c.sizes["y"] / case.c.sizes["x"])
            full_panel(
                ax,
                case,
                speed(case.plane(src, leads[-1], level), 0) / case.u_in,
                level,
                style.CMAP_SPEED,
                lo,
                hi,
                bar=src == TRUTH,
            )
    s.cbar(im, "m", 0, 4, SPEED_N, extend="both" if lo > 0 else "max")
    s.scale_bar(s.x[0], s.H - 0.05)
    style.save(s.fig, path)


def fig_tke(case: Case, path: pathlib.Path) -> None:
    """Resolved TKE k / U_in^2 (window_tke) at 2 m and at the canopy top:
    rows = sources, per level a column of k and a column of model - uDALES
    (the uDALES cells: the scale bar); inset: TKE error of the plane (the
    table's definition). Colour bars below the columns. Paris: zoom ZOOM."""
    k = case.view()
    s, rows = source_sheet(k, 4, 7.0, 0.36, split=2, left=0.62, xgap=0.16, bottom=0.5)
    yb = s.H - 0.32
    for b, level in enumerate((0, 1)):
        fluid = k.fluid(level)
        hi, d = LIM["tke"][level], LIM["dtke"]
        truth = k.src("tke", TRUTH)[level] / k.u_in**2
        z = 2 + DX * (k.kc if level else 0)
        s.fig.text(
            (s.x[2 * b] + s.pw + 0.02) / s.W,
            1 - (s.y["m"][0] - 0.2) / s.H,
            ("canopy top, " if level else "") + f"$z$ = {z:.0f} m",
            ha="center",
            va="bottom",
            fontsize=7,
        )
        s.head("m", 2 * b, f"$k/{U_IN}^2$")
        s.head("m", 2 * b + 1, "model $-$ uDALES")
        im = imd = None
        for (key, r, _), (src, _) in zip(rows, k.columns):
            t = k.src("tke", src)[level] / k.u_in**2
            ax = s.ax(key, r, 2 * b)
            im = panel(ax, t, fluid, "viridis", 0, hi, k.extent) or im
            if src == TRUTH:
                if b == 0:
                    inflow_arrow(ax, k.angle)
                continue
            ax = s.ax(key, r, 2 * b + 1)
            imd = panel(ax, t - truth, fluid, style.CMAP_SIGNED, -d, d, k.extent) or imd
            inset(ax, f"TKE err. {rel_l2(t, truth, fluid):.0f}%")
        hbar(
            s,
            im,
            s.x[2 * b] + 0.08 * s.pw,
            yb,
            0.84 * s.pw,
            f"$k/{U_IN}^2$",
            extend="max",
        )
        hbar(
            s,
            imd,
            s.x[2 * b + 1] + 0.08 * s.pw,
            yb,
            0.84 * s.pw,
            f"$\\Delta k/{U_IN}^2$",
            extend="both",
        )
    s.scale_bar(s.x[1] + 0.35 * s.pw, s.y["m"][0] + 0.5 * s.ph["m"])
    style.save(s.fig, path)


def xz_window(c: xr.Dataset, zmax: float) -> list[float]:
    """x from 120 m upstream to 280 m downstream of the tallest building; z to zmax."""
    x = c["x"].values
    xb = x[int(c.attrs["ix"])]
    x0 = max(xb - 120, x[0] - 2)
    return [x0, min(x0 + 400, x[-1] + 2), 0.0, zmax]


def fig_xz(
    cases: Sequence[tuple[str, xr.Dataset]], path: pathlib.Path, zmax: float
) -> None:
    """u / U_in and w / U_in in the x-z plane through the tallest building
    (50-step full states): rows = sources, columns = (u, w) x XZ_LEADS."""
    nl = len(XZ_LEADS)
    blocks = [(setup, xz.sizes["source"], zmax / 400.0, 0.15) for setup, xz in cases]
    s = Sheet(
        blocks,
        2 * nl,
        left=0.95,
        right=0.03,
        gap=0.05,
        hgap=0.03,
        bgap=0.08,
        bottom=0.42,
    )
    for setup, xz in cases:
        fluid = xz["fluid_xz"].values
        ext = extent(xz["x"].values, xz["z"].values)
        win = xz_window(xz, zmax)
        U = xz["uvw"].values / float(xz.attrs["U_in"])
        for r, src in enumerate(xz["source"].values):
            for j in range(nl):
                imu = show(
                    s.ax(setup, r, j),
                    U[r, j, 0],
                    fluid,
                    style.CMAP_SIGNED,
                    -LIM["u_xz"],
                    LIM["u_xz"],
                    extent=ext,
                    window=win,
                )
                imw = show(
                    s.ax(setup, r, nl + j),
                    U[r, j, 2],
                    fluid,
                    style.CMAP_SIGNED,
                    -LIM["w_xz"],
                    LIM["w_xz"],
                    extent=ext,
                    window=win,
                )
            s.row_label(setup, r, str(src).replace("\n", " "), rotation=0, fontsize=6.5)
        for j, lead in enumerate(XZ_LEADS):
            s.head(setup, j, f"$u/{U_IN}$, {tlabel(lead)}")
            s.head(setup, nl + j, f"$w/{U_IN}$, {tlabel(lead)}")
        s.block_label(
            setup, BLOCK[setup] if setup == "paris" else BLOCK[setup].split(" (")[0]
        )
    yb = s.H - 0.3
    for im, j, lab in ((imu, 0, f"$u/{U_IN}$"), (imw, nl, f"$w/{U_IN}$")):
        cax = cax_at(s.fig, s.x[j] + 0.3 * s.pw, yb, 1.4 * s.pw, 0.05)
        sym_ticks(
            colorbar(s.fig, im, cax, lab, orientation="horizontal", extend="both")
        )
    s.span_m = 400.0
    s.scale_bar(0.25, yb + 0.05, 50.0)
    style.save(s.fig, path)


def paris_case(cfg: DictConfig, force: bool) -> Case:
    """The Paris map case (fields_paris.nc) with its zoom boxes."""
    c = cached(
        paris.cache_dir(cfg) / "fields_paris.nc", force, lambda p: cache_paris(cfg, p)
    )
    zooms = {
        str(k): tuple(float(v) for v in box)
        for k, box in cfg.rollout_extra.paris.zooms.items()
    }
    return Case("paris", c, float(c.attrs["inflow_angle_mean"]), zooms)


def run(cfg: DictConfig) -> None:
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    style.apply_style()
    opts = cfg.get("fields") or {}
    force = bool(opts.get("force", False))
    only = set(opts.get("only") or FIGURES)
    paths = Paths(cfg)
    out = REPO / FIG_DIR
    zmax = float(cfg.autoencoder.plot.vertical_z_max_m)

    def want(*names: str) -> bool:
        return bool(only & set(names))

    def fig(name: str) -> pathlib.Path:
        return out / f"{PREFIX}_{name}.pdf"

    def load(setup: str) -> Case:
        t = TRAJ[setup]
        sources = [s for s, _ in COLUMNS[setup]]
        c = cached(
            paths.cache / f"fields_{setup}_{t:02d}.nc",
            force,
            lambda p: cache_case(paths, setup, t, sources, p),
        )
        return Case(setup, c, angle_of(paths.results, setup, t))

    cases = [load(s) for s in ("realistic", "barcelona")]
    pc = paris_case(cfg, force)
    for k in [*cases, pc]:
        print(
            f"{k.setup}: U_in = {k.u_in:.2f} m/s, k_c = {k.kc}, {k.last()} leads, TKE over {int(k.c.attrs['tke_windows'])} windows of {TKE_WINDOW} leads"
        )
    if want("main_instant"):
        fig_main_instant([*cases, pc], fig("main_instant"))
    if want("main_mean"):
        fig_main_mean([*cases, pc], fig("main_mean"))
    if want("small_scales"):
        fig_small_scales(cases, 50, fig("small_scales"))
    if want("small_scales_paris"):
        fig_small_scales([pc.zoom(z) for z in pc.zooms], 50, fig("small_scales_paris"))  # type: ignore[union-attr]
    for k, suffix in zip([*cases, pc], ("", "_barcelona", "_paris")):
        if want("evolution_ped" + suffix):
            fig_evolution(k, 0, fig("evolution_ped" + suffix))
        if want("evolution_canopy" + suffix):
            fig_evolution(k, 1, fig("evolution_canopy" + suffix))
        if want("tke" + suffix):
            fig_tke(k, fig("tke" + suffix))
    if want("xz_components"):
        xzs = [
            (
                s,
                cached(
                    paths.cache / f"fields_xz_{s}_{TRAJ[s]:02d}.nc",
                    force,
                    lambda p, s=s: cache_xz(paths, s, TRAJ[s], p),
                ),
            )
            for s in ("realistic", "barcelona")
        ]
        xzs.append(
            (
                "paris",
                cached(
                    paris.cache_dir(cfg) / "fields_xz_paris.nc",
                    force,
                    lambda p: cache_xz_paris(cfg, p),
                ),
            )
        )
        fig_xz(xzs, fig("xz_components"), zmax)
    print(f"Saved field figures in {out}")


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
