"""Paris test case of the SCALES paper: shared access to its data (read only).

Three uDALES runs of one Paris domain (768 x 896 x 32 cells of 4 m) that differ
only in their random seeds (`rollout_extra.paris.cases` of configs/scales.yaml),
one trajectory each; every model is zero-shot. Per case:

  {data_dir}/state/{split}/sample_0000.nc   uDALES u, v, w (time, zt, yt, xt), `blanking`
                                            (1 = solid; solid cells of u, v, w are NOT zero)
  {data_dir}/param/{split}/sample_0000.nc   velocity_magnitude, inflow_angle (time)
  {bulk_dir}/<case>/<folder>/traj_00.nc     reductions of the full-length rollout (n_leads;
                                            compute_rollout_extra.py: curves, block_mean,
                                            block_cov, planes at 2 m and k_c at every lead)
  {bulk_dir}/<case>/<folder>/traj_00_fields.nc   u, v, w (time, zt, yt, xt) of every lead
                                            (solid cells 0), `blanking`; one chunk set per lead
  {bulk_dir}/<case>/truth/reference_00.json, mean_00.npy; uDALES/, Persistence/, Climatology/
  {bulk_dir}/<case>/{generated_init,cold_init}/   the start states (3, z, y, x)

Lead k (1..n_leads, read from the files: all frames after the start frame) is uDALES frame
`start + k` (start = 1), 5 s per lead. The uDALES file is chunked over several frames, so
single frames are read through `Truth` (one chunk-aligned block in memory) or, for leads
0..50, from the per-lead copy written by

    python papers/SCALES_experiments/paris.py truth_fields      # {results_dir}/rollout_figs/paris/<case>/truth_fields.nc
"""

import json
import pathlib
import sys

import numpy as np
import xarray as xr

REPO = pathlib.Path(__file__).resolve().parents[2]
COMPONENTS = ("u", "v", "w")
START, DT, DX = 1, 5.0, 4.0
FIRST = 50  # leads of the rollout table's window


def cases(cfg) -> list[str]:
    return [str(c) for c in cfg.rollout_extra.paris.cases]


def data_dir(cfg, case: str) -> pathlib.Path:
    return REPO / str(cfg.rollout_extra.paris.cases[case])


def state_file(cfg, case: str) -> pathlib.Path:
    return (
        data_dir(cfg, case)
        / "state"
        / str(cfg.rollout_extra.paris.split)
        / "sample_0000.nc"
    )


def bulk(cfg, case: str) -> pathlib.Path:
    return pathlib.Path(cfg.rollout_extra.bulk_dir) / case


def cache_dir(cfg, case: str | None = None) -> pathlib.Path:
    """{results_dir}/rollout_figs/paris[/<case>]: the Paris caches (scratch1)."""
    out = REPO / cfg.results_dir / "rollout_figs" / "paris"
    out = out / case if case else out
    out.mkdir(parents=True, exist_ok=True)
    return out


def folders(cfg) -> dict[str, str]:
    """Display name -> folder of the models from the uDALES start frame, in the model order."""
    return {str(k): str(v) for k, v in cfg.rollout_extra.paris.models.items()}


def start_folders(cfg) -> dict[str, dict[str, str]]:
    """Stepper -> {start kind (uDALES, generated, cold) -> folder}."""
    models = folders(cfg)
    return {
        str(m): {"uDALES": models[str(m)]} | {str(k): str(v) for k, v in kinds.items()}
        for m, kinds in cfg.rollout_extra.paris.starts.items()
    }


def n_leads(cfg, case: str | None = None) -> int:
    """Leads of the full-length rollouts: those of uDALES' reductions of `case` (default: the
    map case; every case must have the same)."""
    import netCDF4

    with netCDF4.Dataset(
        reductions(cfg, case or str(cfg.rollout_extra.paris.map_case), "uDALES")
    ) as ds:
        return ds.dimensions["lead"].size


def late_leads(cfg, case: str | None = None) -> tuple[int, int]:
    """First and last lead (inclusive) of the late window, the last `late_blocks` lead blocks
    of uDALES' reductions of `case` (default: the map case)."""
    import netCDF4

    with netCDF4.Dataset(
        reductions(cfg, case or str(cfg.rollout_extra.paris.map_case), "uDALES")
    ) as ds:
        count = np.asarray(ds["block_count"][:])
    return int(count[: -int(cfg.rollout_extra.paris.late_blocks)].sum()) + 1, int(
        count.sum()
    )


def reference(cfg, case: str) -> dict:
    """truth/reference_00.json: H, u_ref, U_in (trajectory-mean inflow speed), k_c, z_c, dy, n, start."""
    return json.loads((bulk(cfg, case) / "truth" / "reference_00.json").read_text())


def inflow(cfg, case: str) -> np.ndarray:
    """(frame,) inflow speed of every uDALES frame; lead k is frame START + k."""
    with xr.open_dataset(
        data_dir(cfg, case)
        / "param"
        / str(cfg.rollout_extra.paris.split)
        / "sample_0000.nc"
    ) as ds:
        return ds["velocity_magnitude"].values.astype(float)


def inflow_angle(cfg, case: str) -> np.ndarray:
    with xr.open_dataset(
        data_dir(cfg, case)
        / "param"
        / str(cfg.rollout_extra.paris.split)
        / "sample_0000.nc"
    ) as ds:
        return ds["inflow_angle"].values.astype(float)


def grid(cfg, case: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cell centres z, y, x (m)."""
    with xr.open_dataset(state_file(cfg, case)) as ds:
        return tuple(ds[c].values.astype(float) for c in ("zt", "yt", "xt"))


def fluid(cfg, case: str) -> np.ndarray:
    """(z, y, x) bool, True in the fluid (`blanking` == 0)."""
    with xr.open_dataset(state_file(cfg, case)) as ds:
        return ds["blanking"].values == 0


def reductions(cfg, case: str, folder: str) -> pathlib.Path:
    return bulk(cfg, case) / folder / "traj_00.nc"


def fields_file(cfg, case: str, folder: str) -> pathlib.Path:
    return bulk(cfg, case) / folder / "traj_00_fields.nc"


class Fields:
    """The full states of one rollout, read per lead: Fields(path).lead(k) -> (3, z, y, x) float32."""

    def __init__(self, path: pathlib.Path):
        import netCDF4

        self.ds = netCDF4.Dataset(path)
        self.n = self.ds.dimensions["time"].size
        self.first = (
            round(float(self.ds["time"][0]) / DT) - 1 - START
        )  # lead of the first stored state

    def lead(self, k: int, levels: slice | list[int] | None = None) -> np.ndarray:
        i = k - self.first
        assert 0 <= i < self.n, (k, self.first, self.n)
        z = slice(None) if levels is None else levels
        return np.stack(
            [np.asarray(self.ds[c][i, z], dtype=np.float32) for c in COMPONENTS]
        )

    def close(self) -> None:
        self.ds.close()


class Truth:
    """uDALES states read per lead through one chunk-aligned block of frames (the file's
    chunk length in time): Truth(cfg, case).lead(k) -> (3, z, y, x) float32 with
    the solid cells set to 0 (lead 0: the start state). Cheap when the leads are visited in
    order; `components` restricts what a block holds."""

    def __init__(self, cfg, case: str, components: tuple[str, ...] = COMPONENTS):
        import netCDF4

        self.ds = netCDF4.Dataset(state_file(cfg, case))
        self.ds.set_auto_mask(False)
        self.components = components
        self.solid = np.asarray(self.ds["blanking"][:]) != 0
        self.frames = self.ds[components[0]].chunking()[0]  # frames per chunk
        self.block, self.data = None, None

    def lead(self, k: int) -> np.ndarray:
        frame = START + k
        block = frame // self.frames
        if block != self.block:
            self.data = None
            lo = block * self.frames
            self.data = np.stack(
                [
                    np.asarray(self.ds[c][lo : lo + self.frames], dtype=np.float32)
                    for c in self.components
                ],
                axis=1,
            )
            self.data[:, :, self.solid] = 0.0
            self.block = block
        return self.data[frame - block * self.frames]

    def close(self) -> None:
        self.ds.close()


def truth_fields_file(cfg, case: str) -> pathlib.Path:
    """uDALES leads 0..FIRST in the layout of traj_00_fields.nc (per-lead chunks, solid cells 0):
    Fields(truth_fields_file(cfg, case)).lead(k)."""
    return cache_dir(cfg, case) / "truth_fields.nc"


def write_truth_fields(cfg, case: str) -> None:
    import netCDF4

    path = truth_fields_file(cfg, case)
    if path.exists():
        return
    truth = Truth(cfg, case)
    z, y, x = grid(cfg, case)
    tmp = path.with_suffix(".tmp")
    with netCDF4.Dataset(tmp, "w") as out:
        for name, c in (("zt", z), ("yt", y), ("xt", x)):
            out.createDimension(name, len(c))
            out.createVariable(name, "f8", (name,))[:] = c
        out.createDimension("time", FIRST + 1)
        out.createVariable("time", "f8", ("time",))[:] = DT * (
            START + 1 + np.arange(FIRST + 1)
        )
        out.createVariable(
            "blanking", "i1", ("zt", "yt", "xt"), zlib=True, complevel=1
        )[:] = truth.solid.astype("i1")
        var = {
            c: out.createVariable(
                c,
                "f4",
                ("time", "zt", "yt", "xt"),
                zlib=True,
                complevel=1,
                shuffle=True,
                chunksizes=(1, 11, 256, 299),
                least_significant_digit=3,
            )
            for c in COMPONENTS
        }
        for k in range(FIRST + 1):
            frame = truth.lead(k)
            for i, c in enumerate(COMPONENTS):
                var[c][k] = frame[i]
            print(f"[truth_fields] {case} lead {k}", flush=True)
    tmp.rename(path)


if __name__ == "__main__" and sys.argv[1:2] == ["truth_fields"]:
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(
        version_base=None, config_dir=str(REPO / "papers/SCALES_experiments/configs")
    ):
        cfg = compose("scales")
    for case in sys.argv[2:] or cases(cfg):
        write_truth_fields(cfg, case)
