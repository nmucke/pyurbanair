"""Tests for the generative spin-up (plan 07 phase 4, §5.4–5.5).

Covers :class:`scales.generative_spinup.GenerativeSpinup` and its
integration into the surrogate forward model, the surrogate ensemble, the
and the ESMDA smoother lifecycle.

Almost everything runs against an **instrumented stub generator** -- a tiny
``nn.Module`` with the real ``sample(...)`` signature that records every call
(conditioning + noise) and returns a deterministic function of the first
history knot and the noise -- injected through the ``GenerativeSpinup._load_model``
seam. The real :class:`SpinupGenerator` (which needs diffusers/timm) is
only exercised by one strict-reload sampling smoke test.
"""

from __future__ import annotations

import pathlib
import warnings
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pytest
import xarray as xr

torch = pytest.importorskip("torch")

from omegaconf import OmegaConf
from scales import (
    GenerativeSpinup,
    ScalesEnsembleForwardModel,
    ScalesForwardModel,
    SpinupGenerator,
)
from scales import ensemble_forward_model as ens_mod
from scales import forward_model as fm_mod
from scales.generative_spinup import (
    MASK_CONVENTION,
    _member_seed,
    constant_history,
    geometry_fingerprint,
)

from pyurbanair.base_forward_model import BaseForwardModel

NZ, NY, NX = 4, 8, 8
GRID = (NZ, NY, NX)
BOUNDS = [[0.0, NX], [0.0, NY], [0.0, NZ]]
STATE_VARS = ("u", "v", "w")
PARAM_VARS = ("inflow_angle", "velocity_magnitude")
HP = 3
LATENT_DIM = 4
LATENT_STRIDE = 4


# ---------------------------------------------------------------------------
# Instrumented stub generator + fake artifact + template
# ---------------------------------------------------------------------------


class _StubGenerator(torch.nn.Module):
    """Records every ``sample`` call; output = first knot + upsampled noise.

    Exposes exactly the attributes :class:`GenerativeSpinup` reads off a real
    :class:`SpinupGenerator`. ``ae`` advertises no SDF features so no
    ``geom_features`` are built.
    """

    spatial_mode = "local"
    halo_size = 16
    # The real generator's decode-mode check (reads spatial_mode / halo_size).
    resolve_decode_mode = SpinupGenerator.resolve_decode_mode

    def __init__(
        self,
        n_state_channels: int = len(STATE_VARS),
        n_params: int = len(PARAM_VARS),
        param_history_steps: int = HP,
        num_sampling_steps: int = 50,
    ) -> None:
        super().__init__()
        self.n_state_channels = int(n_state_channels)
        self.n_params = int(n_params)
        self.param_history_steps = int(param_history_steps)
        self.num_sampling_steps = int(num_sampling_steps)
        self.state_latent_dim = LATENT_DIM
        self.ae = SimpleNamespace(n_geom_feature_channels=0, sdf_features_enabled=False)
        # A parameter so weights.pt / strict load are non-trivial.
        self.scale = torch.nn.Parameter(torch.ones(()))
        self.calls: list[dict[str, Any]] = []
        self.param_names: Optional[tuple[str, ...]] = None
        self.history_dt_seconds: Optional[float] = None

    def latent_grid_for(self, grid):
        return tuple(-(-int(s) // LATENT_STRIDE) for s in grid)

    def set_conditioning_schema(self, param_names, history_dt_seconds) -> None:
        """The real generator's schema hook (plain attributes, no buffers)."""
        assert len(tuple(param_names)) == self.n_params
        self.param_names = tuple(str(n) for n in param_names)
        self.history_dt_seconds = (
            None if history_dt_seconds is None else float(history_dt_seconds)
        )

    def sample(
        self,
        params_hist,
        geometry,
        geom_features=None,
        *,
        initial_noise=None,
        generator=None,
        num_steps=None,
        param_names=None,
        history_dt_seconds=None,
        decode_spatial_mode="unset",  # "unset": not passed
    ):
        assert initial_noise is not None, "GenerativeSpinup must pass per-member noise"
        assert generator is None
        # GenerativeSpinup always restates the conditioning schema; a stub that
        # had one installed checks it exactly like the real model would.
        if self.param_names is not None and param_names is not None:
            assert tuple(param_names) == self.param_names
            assert history_dt_seconds == self.history_dt_seconds
        b = params_hist.shape[0]
        assert params_hist.shape == (b, self.param_history_steps, self.n_params)
        assert torch.isfinite(params_hist).all()
        grid = tuple(geometry.shape[1:])
        assert tuple(initial_noise.shape) == (
            b,
            LATENT_DIM,
            *self.latent_grid_for(grid),
        )
        self.calls.append(
            {
                "params_hist": params_hist.detach().cpu().clone(),
                "noise": initial_noise.detach().cpu().clone(),
                "geometry": geometry.detach().cpu().clone(),
                "geom_features": geom_features,
                "num_steps": num_steps,
                "param_names": param_names,
                "history_dt_seconds": history_dt_seconds,
                "decode_spatial_mode": decode_spatial_mode,
                "batch": b,
            }
        )
        c = self.n_state_channels
        first = params_hist[:, 0, :]  # (B, P)
        cond = torch.stack([first[:, i % self.n_params] for i in range(c)], dim=1)
        noise = torch.nn.functional.interpolate(
            initial_noise[:, :c].to(torch.float32), size=grid, mode="nearest"
        )
        out = (cond[:, :, None, None, None] + noise) * self.scale
        return out * geometry.unsqueeze(1).to(out.dtype)


def _never_instantiate(*args, **kwargs):
    raise AssertionError("the CFD spin-up backend must not be instantiated")


class _NoopBackend(BaseForwardModel):
    """A built (never run) CFD backend stand-in for the non-generative modes."""

    def __init__(self) -> None:
        super().__init__(results_dir=None)
        self.dirs = None

    def _apply_inflow_settings(self, params) -> None:
        pass

    def save_results(self, state, sim_name="state") -> None:
        pass

    def _clean_output(self) -> None:
        pass

    def run_single(self, state=None, params=None, sim_name="state"):
        raise AssertionError("the CFD backend must not run")


def _dummy_backend_node():
    """A config node that explodes if the surrogate ever instantiates it."""
    return OmegaConf.create(
        {"_target_": "tests.scales.test_generative_spinup._never_instantiate"}
    )


def _blanking(grid=GRID) -> np.ndarray:
    """Ground layer + a small block are obstacles."""
    nz, ny, nx = grid
    b = np.zeros(grid, dtype=np.float64)
    b[0] = 1.0
    b[: max(1, nz // 2), ny // 2 : ny // 2 + 2, nx // 2 : nx // 2 + 2] = 1.0
    return b


def _write_template(
    path: pathlib.Path,
    grid=GRID,
    bounds=BOUNDS,
    with_blanking: bool = True,
    with_time: bool = False,
    seed: int = 123,
) -> pathlib.Path:
    nz, ny, nx = grid
    dx = (bounds[0][1] - bounds[0][0]) / nx
    dy = (bounds[1][1] - bounds[1][0]) / ny
    dz = (bounds[2][1] - bounds[2][0]) / nz
    coords = {
        "z": bounds[2][0] + (np.arange(nz) + 0.5) * dz,
        "y": bounds[1][0] + (np.arange(ny) + 0.5) * dy,
        "x": bounds[0][0] + (np.arange(nx) + 0.5) * dx,
    }
    rng = np.random.default_rng(seed)
    dims = ("z", "y", "x")
    data: dict[str, Any] = {
        v: (dims, 100.0 + rng.standard_normal(grid)) for v in STATE_VARS
    }
    if with_blanking:
        data["blanking"] = (dims, _blanking(grid))
    ds = xr.Dataset(data, coords=coords)
    if with_time:
        ds = xr.concat([ds, ds], dim="time").assign_coords(time=[0.0, 1.0])
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)
    return path


def _write_artifact(
    model_dir: pathlib.Path,
    *,
    grid=GRID,
    bounds=BOUNDS,
    fluid_cells: Optional[int] = None,
    hp: int = HP,
    param_vars=PARAM_VARS,
    state_vars=STATE_VARS,
    saved_num_steps: int = 7,
    spacing_override: Optional[dict] = None,
    stub: Optional[_StubGenerator] = None,
    units: Optional[dict] = None,
    convention: str = MASK_CONVENTION,
    mask_sha256: Optional[str] = None,
) -> pathlib.Path:
    """A ``train_latent_generator.py``-shaped artifact around the stub."""
    nz, ny, nx = grid
    fluid = 1.0 - _blanking(grid)
    if fluid_cells is None:
        fluid_cells = int(fluid.sum())
    if mask_sha256 is None:
        mask_sha256 = geometry_fingerprint(fluid)
    if units is None:
        units = {v: "m/s" for v in state_vars}
        units.update({p: ("deg" if p == "inflow_angle" else "m/s") for p in param_vars})
    grid_block = {
        "nz": nz,
        "ny": ny,
        "nx": nx,
        "dz": (bounds[2][1] - bounds[2][0]) / nz,
        "dy": (bounds[1][1] - bounds[1][0]) / ny,
        "dx": (bounds[0][1] - bounds[0][0]) / nx,
        "bounds": [list(b) for b in bounds],
    }
    if spacing_override:
        grid_block.update(spacing_override)
    cfg = {
        "architecture": {
            "_target_": "tests.scales.test_generative_spinup._StubGenerator",
            "param_history_steps": hp,
            "num_sampling_steps": saved_num_steps,
        },
        "dataset": {"root_dir": "/nonexistent", "state_vars": list(state_vars)},
        "generator": {
            "physical_schema": {
                "state_vars": list(state_vars),
                "param_vars": list(param_vars),
                "param_history_steps": hp,
                "history_dt_seconds": 5.0,
                "units": dict(units),
                "geometry_mask_convention": convention,
                "coordinate_order": ["z", "y", "x"],
                "grid": grid_block,
                "supported_geometries": [
                    {
                        "shape": [nz, ny, nx],
                        "fluid_cells": fluid_cells,
                        "mask_sha256": mask_sha256,
                    }
                ],
            },
            "ae_fingerprint": "deadbeef",
            "sampling": {"num_steps": saved_num_steps},
        },
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(cfg), model_dir / "config.yaml")
    stub = stub or _StubGenerator(
        param_history_steps=hp, num_sampling_steps=saved_num_steps
    )
    torch.save(stub.state_dict(), model_dir / "weights.pt")
    return model_dir


@pytest.fixture
def stub() -> _StubGenerator:
    return _StubGenerator()


@pytest.fixture
def inject_stub(monkeypatch, stub):
    """Route every GenerativeSpinup at the shared instrumented stub."""
    monkeypatch.setattr(GenerativeSpinup, "_load_model", lambda self, cfg, schema: stub)
    return stub


@pytest.fixture
def artifact(tmp_path) -> tuple[pathlib.Path, pathlib.Path]:
    return (
        _write_artifact(tmp_path / "model_dir"),
        _write_template(tmp_path / "template.nc"),
    )


def _params(velocity: float = 3.0, angle0: float = 10.0) -> xr.Dataset:
    """Time-varying member params; the first knot is (angle0, velocity)."""
    t = np.linspace(0.0, 3.0, 4)
    return xr.Dataset(
        {
            "inflow_angle": ("time", angle0 + np.linspace(0.0, 10.0, t.size)),
            "velocity_magnitude": ("time", np.full(t.size, velocity)),
        },
        coords={"time": t},
    )


def _first_knots(params: xr.Dataset) -> np.ndarray:
    """(N_e, P) first-knot values in PARAM_VARS order."""
    cols = []
    for name in PARAM_VARS:
        da = params[name]
        if "time" in da.dims:
            da = da.isel(time=0)
        cols.append(np.asarray(da.values, dtype=float))
    return np.stack(cols, axis=-1)


def _gs(artifact, **kw) -> GenerativeSpinup:
    model_dir, template = artifact
    return GenerativeSpinup(model_dir, template, **kw)


def _warnings_about_member_index(call) -> list:
    """Run ``call`` and return the member-index warnings it emitted."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [w for w in caught if "member_index" in str(w.message)]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def test_constant_history_repeats_current_values() -> None:
    hist = constant_history(np.array([1.0, 2.0]), 4)
    assert hist.shape == (4, 2)
    assert np.all(hist == [1.0, 2.0])
    with pytest.raises(ValueError):
        constant_history(np.array([1.0]), 0)


def test_member_seed_is_injective_and_stable() -> None:
    seeds = {_member_seed(s, m) for s in range(3) for m in range(100)}
    assert len(seeds) == 300
    assert _member_seed(2, 5) == 2 * 1_000_003 + 5
    with pytest.raises(ValueError):
        _member_seed(0, -1)


# ---------------------------------------------------------------------------
# §5.4 sampling / noise policy
# ---------------------------------------------------------------------------


def test_noise_identical_across_batch_sizes_and_calls(artifact, inject_stub) -> None:
    """Per-member noise depends on (seed, member) only -- not on batching."""
    params = [_params(3.0), _params(4.0), _params(5.0)]
    one = _gs(artifact, sample_batch_size=1).generate(params, [0, 1, 2])
    n_calls_one = len(inject_stub.calls)
    assert n_calls_one == 3  # batched in chunks of 1
    three = _gs(artifact, sample_batch_size=3).generate(params, [0, 1, 2])
    assert len(inject_stub.calls) == n_calls_one + 1  # one batched call
    for a, b in zip(one, three):
        for v in STATE_VARS:
            np.testing.assert_allclose(a[v].values, b[v].values, rtol=1e-6, atol=1e-6)

    # The noise handed to the stub is the same tensor per member either way.
    per_member_single = [c["noise"][0] for c in inject_stub.calls[:3]]
    batched = inject_stub.calls[3]["noise"]
    for i in range(3):
        assert torch.equal(per_member_single[i], batched[i])

    # A second call regenerates (new stub call) with identical noise + output.
    again = _gs(artifact, sample_batch_size=3).generate(params, [0, 1, 2])
    assert len(inject_stub.calls) == n_calls_one + 2
    assert torch.equal(inject_stub.calls[-1]["noise"], batched)
    for a, b in zip(three, again):
        np.testing.assert_array_equal(a["u"].values, b["u"].values)


def test_distinct_members_get_distinct_noise(artifact, inject_stub) -> None:
    gs = _gs(artifact)
    gs.generate([_params(3.0)] * 3, [0, 1, 2])
    noise = inject_stub.calls[-1]["noise"]
    assert not torch.equal(noise[0], noise[1])
    assert not torch.equal(noise[1], noise[2])
    # Noise follows the member index, not the position in the batch.
    gs.generate([_params(3.0)], [2])
    assert torch.equal(inject_stub.calls[-1]["noise"][0], noise[2])
    # A different seed gives different noise for the same member.
    _gs(artifact, seed=1).generate([_params(3.0)], [0])
    assert not torch.equal(inject_stub.calls[-1]["noise"][0], noise[0])


def test_changed_params_rerun_generator_only_changing_that_member(
    artifact, inject_stub
) -> None:
    gs = _gs(artifact)
    before = gs.generate([_params(3.0), _params(4.0)], [0, 1])
    after = gs.generate([_params(3.0), _params(9.0)], [0, 1])
    assert len(inject_stub.calls) == 2  # regenerated, no result caching
    for v in STATE_VARS:
        np.testing.assert_array_equal(before[0][v].values, after[0][v].values)
    # velocity_magnitude is the stub's second conditioning channel -> ``v``.
    np.testing.assert_array_equal(before[1]["u"].values, after[1]["u"].values)
    assert not np.array_equal(before[1]["v"].values, after[1]["v"].values)
    # Same noise for member 1 across the two calls: only the conditioning moved.
    assert torch.equal(
        inject_stub.calls[0]["noise"][1], inject_stub.calls[1]["noise"][1]
    )
    np.testing.assert_allclose(
        inject_stub.calls[1]["params_hist"][1].numpy(),
        np.repeat([[10.0, 9.0]], HP, axis=0),
    )


def test_static_default_and_missing_params(artifact, inject_stub) -> None:
    # Static (no time dim) params are used as-is.
    static = xr.Dataset({"inflow_angle": 12.0, "velocity_magnitude": 2.5})
    _gs(artifact).generate([static], [0])
    np.testing.assert_allclose(
        inject_stub.calls[-1]["params_hist"][0].numpy(),
        np.repeat([[12.0, 2.5]], HP, axis=0),
    )
    # A missing trained parameter falls back to default_params.
    partial = xr.Dataset(
        {"inflow_angle": ("time", [1.0, 2.0])}, coords={"time": [0.0, 1.0]}
    )
    _gs(artifact, default_params={"velocity_magnitude": 7.0}).generate([partial], [0])
    np.testing.assert_allclose(
        inject_stub.calls[-1]["params_hist"][0].numpy(),
        np.repeat([[1.0, 7.0]], HP, axis=0),
    )
    # ... and raises, naming the member and the variable, without a default.
    with pytest.raises(ValueError, match="member 4.*velocity_magnitude"):
        _gs(artifact).generate([partial], [4])
    # Non-finite values are rejected.
    bad = xr.Dataset({"inflow_angle": np.nan, "velocity_magnitude": 1.0})
    with pytest.raises(ValueError, match="not finite"):
        _gs(artifact).generate([bad], [0])


def test_time_varying_params_condition_on_first_knot(artifact, inject_stub) -> None:
    params = _params(velocity=4.5, angle0=-20.0)
    _gs(artifact).generate([params], [0])
    hist = inject_stub.calls[-1]["params_hist"][0].numpy()
    assert hist.shape == (HP, len(PARAM_VARS))
    np.testing.assert_allclose(hist, np.repeat([[-20.0, 4.5]], HP, axis=0))
    # The later knots (angle ramps to -10) never enter the conditioning.
    assert not np.any(np.isclose(hist[:, 0], -10.0))


def test_output_on_canonical_coords_with_mask_and_zero_obstacles(
    artifact, inject_stub
) -> None:
    model_dir, template_path = artifact
    with xr.open_dataset(template_path) as ds:
        template = ds.load()
    out = _gs(artifact).generate([_params(3.0)], [0])[0]
    assert set(out.data_vars) == {*STATE_VARS, "blanking"}
    for v in STATE_VARS:
        assert out[v].dims == ("z", "y", "x")
        assert out[v].shape == GRID
        # The template's own velocity values are never used.
        assert not np.allclose(out[v].values, template[v].values)
    for axis in ("z", "y", "x"):
        np.testing.assert_array_equal(out[axis].values, template[axis].values)
    np.testing.assert_array_equal(out["blanking"].values, template["blanking"].values)
    obstacle = out["blanking"].values == 1.0
    for v in STATE_VARS:
        assert np.all(out[v].values[obstacle] == 0.0)
        assert np.all(np.isfinite(out[v].values))
    assert "time" not in out.dims and "time" not in out.coords


def test_template_with_time_axis_is_reduced_to_one_frame(tmp_path, inject_stub) -> None:
    model_dir = _write_artifact(tmp_path / "m")
    template = _write_template(tmp_path / "t.nc", with_time=True)
    out = GenerativeSpinup(model_dir, template).generate([_params()], [0])[0]
    assert "time" not in out.dims
    assert out["u"].dims == ("z", "y", "x")


def test_template_without_blanking_raises(tmp_path, inject_stub) -> None:
    model_dir = _write_artifact(tmp_path / "m")
    template = _write_template(tmp_path / "t.nc", with_blanking=False)
    with pytest.raises(ValueError, match="no 'blanking'"):
        GenerativeSpinup(model_dir, template).generate([_params()], [0])


def test_grid_shape_mismatch_raises(tmp_path, inject_stub) -> None:
    model_dir = _write_artifact(tmp_path / "m")
    wide = (NZ, NY, NX + 4)
    template = _write_template(
        tmp_path / "t.nc", grid=wide, bounds=[[0.0, NX + 4], [0.0, NY], [0.0, NZ]]
    )
    with pytest.raises(ValueError, match="does not match the generator's trained grid"):
        GenerativeSpinup(model_dir, template).generate([_params()], [0])


def test_grid_spacing_mismatch_raises(tmp_path, inject_stub) -> None:
    model_dir = _write_artifact(tmp_path / "m", spacing_override={"dx": 2.0})
    template = _write_template(tmp_path / "t.nc")
    with pytest.raises(ValueError, match="spacing"):
        GenerativeSpinup(model_dir, template).generate([_params()], [0])


def test_bounds_mismatch_raises(tmp_path, inject_stub) -> None:
    model_dir = _write_artifact(tmp_path / "m")
    shifted = [[10.0, 10.0 + NX], [0.0, NY], [0.0, NZ]]
    template = _write_template(tmp_path / "t.nc", bounds=shifted)
    with pytest.raises(ValueError, match="trained bounds"):
        GenerativeSpinup(model_dir, template).generate([_params()], [0])


def test_supported_non_first_physical_grid_is_selected(
    tmp_path: pathlib.Path, inject_stub: Any
) -> None:
    """A mask may be trained on more than one physical grid; deployment must
    match the grid stored beside that mask rather than the legacy first grid."""
    model_dir = _write_artifact(tmp_path / "m")
    cfg = OmegaConf.load(model_dir / "config.yaml")
    second_bounds = [[10.0, 10.0 + 2 * NX], [0.0, NY], [0.0, NZ]]
    second_grid = dict(cfg.generator.physical_schema.grid)
    second_grid.update({"dx": 2.0, "bounds": second_bounds})
    first = cfg.generator.physical_schema.supported_geometries[0]
    first.grid = cfg.generator.physical_schema.grid
    cfg.generator.physical_schema.supported_geometries.append(
        {
            "shape": list(first.shape),
            "fluid_cells": int(first.fluid_cells),
            "mask_sha256": str(first.mask_sha256),
            "grid": second_grid,
        }
    )
    OmegaConf.save(cfg, model_dir / "config.yaml")

    template = _write_template(tmp_path / "second.nc", bounds=second_bounds)
    out = GenerativeSpinup(model_dir, template).generate([_params()], [0])[0]
    assert out["u"].shape == GRID


def test_supported_mask_on_untrained_physical_grid_raises(
    tmp_path: pathlib.Path, inject_stub: Any
) -> None:
    model_dir = _write_artifact(tmp_path / "m")
    cfg = OmegaConf.load(model_dir / "config.yaml")
    cfg.generator.physical_schema.supported_geometries[0].grid = (
        cfg.generator.physical_schema.grid
    )
    OmegaConf.save(cfg, model_dir / "config.yaml")
    untrained = [[0.0, 2 * NX], [0.0, NY], [0.0, NZ]]
    template = _write_template(tmp_path / "untrained.nc", bounds=untrained)
    with pytest.raises(ValueError, match="physical grid does not match"):
        GenerativeSpinup(model_dir, template).generate([_params()], [0])


def test_unsupported_geometry_raises(tmp_path, inject_stub) -> None:
    model_dir = _write_artifact(tmp_path / "m", fluid_cells=1)
    template = _write_template(tmp_path / "t.nc")
    with pytest.raises(ValueError, match="supported_geometries"):
        GenerativeSpinup(model_dir, template).generate([_params()], [0])


def test_allow_unseen_geometry_accepts_new_masks_and_grids(
    tmp_path, inject_stub
) -> None:
    """Opt-in only: an unseen mask on an untrained grid (any shape and bounds)
    is sampled with a warning, but never at another cell spacing."""
    model_dir = _write_artifact(tmp_path / "m", fluid_cells=1)  # nothing matches
    template = _write_template(tmp_path / "t.nc")
    with pytest.raises(ValueError, match="allow_unseen_geometry"):
        GenerativeSpinup(model_dir, template).generate([_params()], [0])

    with pytest.warns(RuntimeWarning, match="allow_unseen_geometry"):
        out = GenerativeSpinup(
            model_dir, template, allow_unseen_geometry=True
        ).generate([_params()], [0])[0]
    assert out["u"].shape == GRID

    # A larger, shifted grid at the trained spacing (1 m) is accepted ...
    wide = (NZ, NY + 4, NX + 8)
    moved = [[-3.0, NX + 5.0], [10.0, 14.0 + NY], [0.0, NZ]]
    big = _write_template(tmp_path / "big.nc", grid=wide, bounds=moved)
    with pytest.warns(RuntimeWarning):
        out = GenerativeSpinup(model_dir, big, allow_unseen_geometry=True).generate(
            [_params()], [0]
        )[0]
    assert out["u"].shape == wide
    np.testing.assert_allclose(out["x"].values[0], -2.5)
    # ... another spacing is not.
    coarse = _write_template(
        tmp_path / "coarse.nc", bounds=[[0.0, 2 * NX], [0.0, NY], [0.0, NZ]]
    )
    with pytest.raises(ValueError, match="cell spacing"):
        GenerativeSpinup(model_dir, coarse, allow_unseen_geometry=True).generate(
            [_params()], [0]
        )


def test_allow_unseen_geometry_keeps_a_supported_geometry_strict(
    tmp_path, inject_stub
) -> None:
    """A supported mask still takes the full grid check and warns nothing."""
    model_dir = _write_artifact(tmp_path / "m")
    template = _write_template(tmp_path / "t.nc")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        GenerativeSpinup(model_dir, template, allow_unseen_geometry=True).generate(
            [_params()], [0]
        )


def test_in_memory_template_replaces_the_file(artifact, inject_stub) -> None:
    model_dir, template_path = artifact
    with xr.open_dataset(template_path) as ds:
        template = ds.load()
    from_file = GenerativeSpinup(model_dir, template_path).generate([_params()], [0])
    in_memory = GenerativeSpinup(model_dir, template=template).generate(
        [_params()], [0]
    )
    xr.testing.assert_identical(from_file[0], in_memory[0])


def test_relocated_obstacles_with_same_fluid_count_raise(tmp_path, inject_stub) -> None:
    """Shape + fluid-cell count are not an identity: a DIFFERENT obstacle layout
    with the same counts is a geometry the generator never saw."""
    model_dir = _write_artifact(tmp_path / "m")
    template = _write_template(tmp_path / "t.nc")
    with xr.open_dataset(template) as ds:
        moved = ds.load()
    original = moved["blanking"].values
    flat = np.zeros(original.size, dtype=original.dtype)
    flat[: int(original.sum())] = 1.0  # same obstacle cells, packed elsewhere
    relocated = flat.reshape(original.shape)
    assert relocated.sum() == original.sum()
    assert not np.array_equal(relocated, original)
    moved["blanking"] = (moved["blanking"].dims, relocated)
    moved.to_netcdf(template.with_name("moved.nc"))

    gs = GenerativeSpinup(model_dir, template.with_name("moved.nc"))
    with pytest.raises(ValueError, match="mask_sha256"):
        gs.generate([_params()], [0])
    # The unchanged template still passes, so the check is not vacuous.
    GenerativeSpinup(model_dir, template).generate([_params()], [0])


def test_supported_geometry_without_fingerprint_is_refused(
    tmp_path, inject_stub
) -> None:
    """A pre-fingerprint artifact cannot be identified and is not trusted."""
    model_dir = _write_artifact(tmp_path / "m")
    cfg = OmegaConf.load(model_dir / "config.yaml")
    cfg.generator.physical_schema.supported_geometries = [
        {"shape": [NZ, NY, NX], "fluid_cells": int((1.0 - _blanking()).sum())}
    ]
    OmegaConf.save(cfg, model_dir / "config.yaml")
    template = _write_template(tmp_path / "t.nc")
    with pytest.raises(ValueError, match="re-export"):
        GenerativeSpinup(model_dir, template).generate([_params()], [0])


def test_geometry_fingerprint_is_layout_sensitive() -> None:
    fluid = 1.0 - _blanking()
    assert geometry_fingerprint(fluid) == geometry_fingerprint(fluid.astype("f4"))
    rolled = np.roll(fluid, 1, axis=2)
    assert geometry_fingerprint(rolled) != geometry_fingerprint(fluid)
    with pytest.raises(ValueError, match="binary"):
        geometry_fingerprint(fluid * 0.5)
    with pytest.raises(ValueError, match="3D"):
        geometry_fingerprint(fluid[0])


# ---------------------------------------------------------------------------
# Mask convention + units
# ---------------------------------------------------------------------------


def test_inverted_mask_convention_is_rejected(tmp_path, inject_stub) -> None:
    model_dir = _write_artifact(
        tmp_path / "m",
        convention="blanking: 0 = obstacle; model fluid mask = blanking",
    )
    template = _write_template(tmp_path / "t.nc")
    with pytest.raises(ValueError, match="canonical"):
        GenerativeSpinup(model_dir, template).generate([_params()], [0])


def test_incomplete_units_are_rejected(tmp_path, inject_stub) -> None:
    model_dir = _write_artifact(
        tmp_path / "m", units={"u": "m/s", "inflow_angle": "deg"}
    )
    template = _write_template(tmp_path / "t.nc")
    with pytest.raises(ValueError, match=r"units .*lacks an entry for.*'v'"):
        GenerativeSpinup(model_dir, template).generate([_params()], [0])


def test_expected_units_must_match_the_artifact(tmp_path, inject_stub) -> None:
    model_dir = _write_artifact(tmp_path / "m")
    template = _write_template(tmp_path / "t.nc")
    with pytest.raises(ValueError, match="expected_units"):
        GenerativeSpinup(
            model_dir, template, expected_units={"inflow_angle": "rad"}
        ).generate([_params()], [0])
    # A variable the artifact does not know about is a mismatch too.
    with pytest.raises(ValueError, match="expected_units"):
        GenerativeSpinup(
            model_dir, template, expected_units={"nonexistent": "m/s"}
        ).generate([_params()], [0])
    # The matching map passes and leaves the artifact's units in the schema.
    gs = GenerativeSpinup(
        model_dir, template, expected_units={"inflow_angle": "deg", "u": "m/s"}
    )
    gs.generate([_params()], [0])
    assert gs._ensure_schema()["units"]["velocity_magnitude"] == "m/s"


def test_state_var_dims_mismatch_raises(tmp_path, inject_stub) -> None:
    model_dir = _write_artifact(tmp_path / "m")
    template = _write_template(tmp_path / "t.nc")
    with xr.open_dataset(template) as ds:
        broken = ds.load()
    broken["v"] = broken["v"].transpose("x", "y", "z")
    broken.to_netcdf(template.with_name("broken.nc"))
    with pytest.raises(ValueError, match="coordinate order"):
        GenerativeSpinup(model_dir, template.with_name("broken.nc")).generate(
            [_params()], [0]
        )


def test_constructor_validation() -> None:
    with pytest.raises(ValueError, match="model_dir"):
        GenerativeSpinup(None, "t.nc")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exactly one"):
        GenerativeSpinup("m")
    with pytest.raises(ValueError, match="exactly one"):
        GenerativeSpinup("m", "t.nc", template=xr.Dataset())
    with pytest.raises(ValueError, match="sample_batch_size"):
        GenerativeSpinup("m", "t.nc", sample_batch_size=0)
    with pytest.raises(ValueError, match="num_sampling_steps"):
        GenerativeSpinup("m", "t.nc", num_sampling_steps=0)
    with pytest.raises(FileNotFoundError):
        GenerativeSpinup("/nonexistent/model", "t.nc").hp


def test_real_loader_strict_load_and_sampling_steps(artifact) -> None:
    """The un-patched loader rebuilds ``architecture`` and loads strictly."""
    gs = _gs(artifact)
    assert gs.hp == HP and gs.param_vars == PARAM_VARS
    assert gs.history_dt_seconds == 5.0
    assert gs.num_sampling_steps == 7  # the artifact's validated default
    assert "Hp=3" in gs.describe() and "seed=0" in gs.describe()
    out = gs.generate([_params()], [0])
    assert isinstance(gs._model, _StubGenerator)
    assert gs._model.calls[-1]["num_steps"] == 7
    assert out[0]["u"].shape == GRID
    # An explicit override wins over the saved default.
    gs2 = _gs(artifact, num_sampling_steps=3)
    gs2.generate([_params()], [0])
    assert gs2._model.calls[-1]["num_steps"] == 3


def test_decode_spatial_mode_reaches_the_sampler_only_when_set(artifact) -> None:
    gs = _gs(artifact)
    gs.generate([_params()], [0])
    assert gs.decode_spatial_mode is None
    assert gs._model.calls[-1]["decode_spatial_mode"] == "unset"  # not passed
    blended = _gs(artifact, decode_spatial_mode="local_blend")
    blended.generate([_params()], [0])
    assert blended._model.calls[-1]["decode_spatial_mode"] == "local_blend"
    # The forward model hands the config key through.
    model_dir, template = artifact
    model = _make_model(
        artifact,
        generative_spinup={
            "model_dir": str(model_dir),
            "template_path": str(template),
            "decode_spatial_mode": "local_blend",
        },
    )
    assert model._generative_spinup.decode_spatial_mode == "local_blend"
    assert _make_model(artifact)._generative_spinup.decode_spatial_mode is None


def test_decode_spatial_mode_is_checked_when_the_model_loads(
    artifact, monkeypatch
) -> None:
    """An unknown mode raises at construction; the generator's own check runs
    at load, before any sampling: local_blend on an AE not trained local
    raises."""
    with pytest.raises(ValueError, match="spatial_mode must be"):
        _gs(artifact, decode_spatial_mode="blend")
    monkeypatch.setattr(_StubGenerator, "spatial_mode", "global")
    _gs(artifact).generate([_params()], [0])  # unset: any AE
    _gs(artifact, decode_spatial_mode="halo")._ensure_model()
    with pytest.raises(ValueError, match="local_blend.*'global'"):
        _gs(artifact, decode_spatial_mode="local_blend")._ensure_model()


def test_loader_installs_conditioning_schema_and_restates_it(artifact) -> None:
    """The artifact's ordered param_vars + cadence are installed on the model
    and handed back to every ``sample`` call for re-validation."""
    gs = _gs(artifact)
    gs.generate([_params()], [0])
    model = gs._model
    assert model.param_names == PARAM_VARS
    assert model.history_dt_seconds == 5.0
    call = model.calls[-1]
    assert tuple(call["param_names"]) == PARAM_VARS
    assert call["history_dt_seconds"] == 5.0


def test_strict_load_rejects_mismatched_weights(tmp_path) -> None:
    model_dir = _write_artifact(tmp_path / "m")
    torch.save({"unexpected": torch.zeros(1)}, model_dir / "weights.pt")
    template = _write_template(tmp_path / "t.nc")
    with pytest.raises(RuntimeError):
        GenerativeSpinup(model_dir, template).generate([_params()], [0])


def test_generator_failure_names_member_and_conditioning(
    artifact, inject_stub, monkeypatch
) -> None:
    def boom(*args, **kwargs):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(inject_stub, "sample", boom)
    with pytest.raises(RuntimeError, match=r"members \[5\].*inflow_angle.*kaboom"):
        _gs(artifact).generate([_params()], [5])


def test_diagnostics_dir_records_every_call(artifact, inject_stub, tmp_path) -> None:
    gs = _gs(artifact)
    gs.diagnostics_dir = tmp_path / "diag"
    gs.generate([_params(), _params()], [0, 1])
    gs.generate([_params()], [3])
    assert (tmp_path / "diag" / "call_0" / "member_0.nc").exists()
    assert (tmp_path / "diag" / "call_0" / "member_1.nc").exists()
    assert (tmp_path / "diag" / "call_1" / "member_3.nc").exists()
    # Re-pointing the directory restarts the call counter.
    gs.diagnostics_dir = tmp_path / "diag2"
    gs.generate([_params()], [0])
    assert (tmp_path / "diag2" / "call_0" / "member_0.nc").exists()
    gs.diagnostics_dir = None
    gs.generate([_params()], [0])
    assert not (tmp_path / "diag2" / "call_1").exists()


# ---------------------------------------------------------------------------
# Forward-model integration
# ---------------------------------------------------------------------------


class _StubArch(torch.nn.Module):
    """Tiny Conv3d next-step stub keeping ``tests/scales`` free of baselines."""

    def __init__(self, n_state_channels: int, n_params: int) -> None:
        super().__init__()
        self.n_state_channels = n_state_channels
        self.n_params = n_params
        self.conv = torch.nn.Conv3d(
            n_state_channels + 1 + n_params,
            n_state_channels,
            kernel_size=3,
            padding=1,
        )

    def forward(
        self,
        state: torch.Tensor,
        params: torch.Tensor,
        geometry: torch.Tensor,
    ) -> torch.Tensor:
        if geometry.ndim == 4:
            geometry = geometry.unsqueeze(1)
        p = params.view(params.shape[0], params.shape[1], 1, 1, 1).expand(
            -1, -1, *state.shape[-3:]
        )
        return self.conv(torch.cat([state, geometry, p], dim=1))


def _architecture() -> _StubArch:
    return _StubArch(
        n_state_channels=len(STATE_VARS),
        n_params=len(PARAM_VARS),
    )


def _make_model(artifact, **overrides) -> ScalesForwardModel:
    model_dir, template = artifact
    kwargs: dict[str, Any] = dict(
        architecture=_architecture(),
        spinup_forward_model=_dummy_backend_node(),
        nx=NX,
        ny=NY,
        nz=NZ,
        bounds=BOUNDS,
        simulation_time=3.0,
        output_frequency=1.0,
        trained_output_frequency=1.0,
        trained_domain={"nx": NX, "ny": NY, "nz": NZ, "bounds": BOUNDS},
        state_vars=STATE_VARS,
        param_vars=PARAM_VARS,
        spinup_time=0.0,
        allow_uninitialized_weights=True,
        spinup_source="generative",
        generative_spinup={
            "model_dir": str(model_dir),
            "template_path": str(template),
            "seed": 0,
            "sample_batch_size": 8,
            "num_sampling_steps": None,
            "save_diagnostics": False,
        },
    )
    kwargs.update(overrides)
    return ScalesForwardModel(**kwargs)


def test_forward_model_generative_requires_block(artifact) -> None:
    with pytest.raises(ValueError, match="generative_spinup"):
        _make_model(artifact, generative_spinup=None)
    with pytest.raises(ValueError, match="template_path"):
        _make_model(
            artifact, generative_spinup={"model_dir": "m", "template_path": None}
        )
    # The block is ignored (and the backend still built) in the other modes.
    model = _make_model(
        artifact,
        spinup_source="training_data",
        spinup_forward_model=_NoopBackend(),
    )
    assert model._generative_spinup is None


def test_forward_model_cold_start_samples_once_and_never_builds_backend(
    artifact, inject_stub
) -> None:
    model = _make_model(artifact)
    assert model.spinup_forward_model is None  # the config node was not built
    assert not hasattr(model, "dirs")
    model.disable_spinup()  # no backend to propagate to; must not raise
    assert model._generative_spinup.default_params == {}

    params = _params(velocity=6.0, angle0=15.0)
    out = model.run_single(state=None, params=params)
    assert len(inject_stub.calls) == 1
    assert inject_stub.calls[0]["batch"] == 1
    np.testing.assert_allclose(
        inject_stub.calls[0]["params_hist"][0].numpy(),
        np.repeat([[15.0, 6.0]], HP, axis=0),
    )
    assert out.sizes["time"] == 3
    for v in STATE_VARS:
        assert out[v].dims == ("time", "z", "y", "x")
    # The trajectory carries the template's mask (geometry source 0).
    assert "blanking" in out.data_vars

    # member_index seeds the noise: a second member gets different noise.
    model.run_single(state=None, params=params, member_index=1)
    assert not torch.equal(
        inject_stub.calls[0]["noise"][0], inject_stub.calls[1]["noise"][0]
    )


def test_forward_model_warm_start_skips_generator(artifact, inject_stub) -> None:
    model = _make_model(artifact)
    snap = model._generative_spinup.generate([_params()], [0])[0]
    n = len(inject_stub.calls)
    out = model.run_single(state=snap, params=_params())
    assert len(inject_stub.calls) == n
    assert out.sizes["time"] == 3


def test_forward_model_default_params_reach_generator(artifact, inject_stub) -> None:
    model = _make_model(artifact, default_params={"velocity_magnitude": 2.0})
    partial = xr.Dataset(
        {"inflow_angle": ("time", [5.0, 6.0])}, coords={"time": [0.0, 1.0]}
    )
    model.run_single(state=None, params=partial)
    np.testing.assert_allclose(
        inject_stub.calls[-1]["params_hist"][0].numpy(),
        np.repeat([[5.0, 2.0]], HP, axis=0),
    )


def test_forward_model_geometry_requires_mask_in_generative_mode(
    artifact, inject_stub
) -> None:
    model = _make_model(artifact)
    snap = model._generative_spinup.generate([_params()], [0])[0]
    geom = model._build_geometry(snap).cpu().numpy()
    np.testing.assert_array_equal(geom, 1.0 - snap["blanking"].values)
    with pytest.raises(RuntimeError, match="never inferred"):
        model._build_geometry(snap.drop_vars("blanking"))


def test_generative_mode_falls_back_to_the_explicit_stl(
    artifact, inject_stub, tmp_path
) -> None:
    """Without a mask on the state, an explicit ``stl_path`` is still a faithful
    geometry source (only the CFD-backend / non-zero-state guesses are banned)."""
    trimesh = pytest.importorskip("trimesh")
    from scales.geometry import stl_to_fluid_mask

    box = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    box.apply_translation((NX / 2, NY / 2, NZ / 2))
    stl_path = tmp_path / "box.stl"
    box.export(stl_path)

    model = _make_model(artifact, stl_path=stl_path)
    snap = model._generative_spinup.generate([_params()], [0])[0].drop_vars("blanking")
    geom = model._build_geometry(snap).cpu().numpy()
    np.testing.assert_array_equal(geom, stl_to_fluid_mask(stl_path, snap["u"]))
    assert geom.min() == 0.0 and geom.max() == 1.0  # the box really carved cells
    # ... and the warm-start rollout runs through that geometry.
    out = model.run_single(state=snap, params=_params())
    assert out.sizes["time"] == 3
    # Without an stl_path the same maskless state is still refused.
    with pytest.raises(RuntimeError, match="never inferred"):
        _make_model(artifact)._build_geometry(snap)


def _box_stl(tmp_path: pathlib.Path) -> pathlib.Path:
    """A 2 m box in the middle of the GRID domain, as an STL."""
    trimesh = pytest.importorskip("trimesh")
    box = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    box.apply_translation((NX / 2, NY / 2, NZ / 2))
    path = tmp_path / "box.stl"
    box.export(path)
    return path


def test_forward_model_builds_the_template_from_its_grid_and_stl(
    artifact, inject_stub, tmp_path
) -> None:
    """No template_path: coords come from the requested grid and the mask
    from the STL, so a new geometry needs no NetCDF (and, being unseen, the
    generator's opt-in)."""
    model_dir, _ = artifact
    box = _box_stl(tmp_path)
    block = {"model_dir": str(model_dir), "template_path": None}
    with pytest.raises(ValueError, match="template_path or an stl_path"):
        _make_model(artifact, generative_spinup=block)
    model = _make_model(artifact, generative_spinup=block, stl_path=box)
    with pytest.raises(ValueError, match="supported_geometries"):
        model.run_single(state=None, params=_params(), member_index=0)

    model = _make_model(
        artifact,
        generative_spinup={**block, "allow_unseen_geometry": True},
        stl_path=box,
    )
    with pytest.warns(RuntimeWarning, match="allow_unseen_geometry"):
        snap = model._generative_spinup.generate([_params()], [0])[0]
    assert snap["u"].dims == ("z", "y", "x")
    np.testing.assert_allclose(snap["x"].values, np.arange(NX) + 0.5)
    np.testing.assert_allclose(snap["z"].values, np.arange(NZ) + 0.5)
    from scales.geometry import stl_to_fluid_mask

    fluid = stl_to_fluid_mask(box, snap["u"])
    assert fluid.min() == 0.0  # the box carved cells
    np.testing.assert_array_equal(snap["blanking"].values, 1.0 - fluid)
    np.testing.assert_array_equal(inject_stub.calls[-1]["geometry"][0], fluid)
    out = model.run_single(state=None, params=_params(), member_index=0)
    assert out.sizes["time"] == 3


def test_generative_cold_start_without_member_index_warns_once(
    artifact, inject_stub, monkeypatch
) -> None:
    monkeypatch.setattr(fm_mod, "_MEMBER_INDEX_WARNED", False)
    model = _make_model(artifact)
    with pytest.warns(RuntimeWarning, match="stable per-member index"):
        model.run_single(state=None, params=_params())
    # It fell back to member 0 rather than refusing the single-model run.
    assert torch.equal(
        inject_stub.calls[-1]["noise"][0], model._generative_spinup._member_noise(0)
    )
    # Once per process, and never for an explicitly indexed call.
    assert not _warnings_about_member_index(
        lambda: model.run_single(state=None, params=_params())
    )
    monkeypatch.setattr(fm_mod, "_MEMBER_INDEX_WARNED", False)
    assert not _warnings_about_member_index(
        lambda: model.run_single(state=None, params=_params(), member_index=2)
    )


def test_forward_model_rejects_generated_snapshot_off_its_domain(
    artifact, inject_stub, monkeypatch
) -> None:
    model = _make_model(artifact)
    good = model._generative_spinup.generate([_params()], [0])[0]
    bad = good.isel(x=slice(0, NX - 1))
    monkeypatch.setattr(model._generative_spinup, "generate", lambda p, i: [bad])
    with pytest.raises(ValueError, match="cells along 'x'"):
        model.run_single(state=None, params=_params())


def test_clone_for_member_shares_generator_and_no_backend(
    artifact, inject_stub, tmp_path
) -> None:
    model = _make_model(artifact)
    clone = model.clone_for_member(tmp_path / "exp", "000")
    assert clone._generative_spinup is model._generative_spinup
    assert clone.spinup_forward_model is None
    assert clone.model is model.model


def test_prepare_neural_surrogate_skips_generative(artifact, inject_stub) -> None:
    from pyurbanair.config.hydra_helpers import clean_outputs, prepare_neural_surrogate

    model = _make_model(artifact)
    prepare_neural_surrogate(model, spinup_backend="pyudales")  # no backend touched
    clean_outputs("neural_surrogate", model)


# ---------------------------------------------------------------------------
# Ensemble integration
# ---------------------------------------------------------------------------


def _ensemble(artifact, tmp_path, monkeypatch, n=3) -> ScalesEnsembleForwardModel:
    # Building the CFD spin-up ensemble imports "{backend}.ensemble_forward_model";
    # the generative path must never get there.
    monkeypatch.setattr(ens_mod, "import_module", _never_instantiate)
    template = _make_model(artifact)
    return ScalesEnsembleForwardModel(template, ensemble_size=n, temp_dir=tmp_path)


def _ensemble_params(velocities=(3.0, 4.0, 5.0)) -> xr.Dataset:
    return xr.concat([_params(v) for v in velocities], dim="ensemble", join="override")


def test_ensemble_cold_start_generates_all_members_without_spinup_ensemble(
    artifact, inject_stub, tmp_path, monkeypatch
) -> None:
    ensemble = _ensemble(artifact, tmp_path, monkeypatch)
    params = _ensemble_params()
    out = ensemble.run_ensemble(state=None, params=params)
    assert ensemble._spinup_ensemble is None
    assert ensemble._last_failure_substitutions == {}
    assert out.sizes["ensemble"] == 3 and out.sizes["time"] == 3
    assert len(inject_stub.calls) == 1  # one bounded batch of all members
    call = inject_stub.calls[0]
    assert call["batch"] == 3
    np.testing.assert_allclose(
        call["params_hist"][:, 0, :].numpy(), _first_knots(params)
    )
    # Member indices 0..N-1 seed the noise: matches the single-member draws.
    gs = ensemble.forward_model._generative_spinup
    for i in range(3):
        assert torch.equal(call["noise"][i], gs._member_noise(i))
    # Every member's backend is the shared "no backend".
    for member in ensemble.ensemble_forward_models:
        assert member.spinup_forward_model is None
        assert member._generative_spinup is gs


def test_ensemble_path_passes_member_indices_and_never_warns(
    artifact, inject_stub, tmp_path, monkeypatch
) -> None:
    """``_generative_templates`` seeds every member explicitly, so the
    single-model fallback warning must not fire on the ensemble path."""
    monkeypatch.setattr(fm_mod, "_MEMBER_INDEX_WARNED", False)
    ensemble = _ensemble(artifact, tmp_path, monkeypatch)
    assert not _warnings_about_member_index(
        lambda: ensemble.run_ensemble(state=None, params=_ensemble_params())
    )
    assert fm_mod._MEMBER_INDEX_WARNED is False
    gs = ensemble.forward_model._generative_spinup
    noise = inject_stub.calls[-1]["noise"]
    for i in range(ensemble.ensemble_size):
        assert torch.equal(noise[i], gs._member_noise(i))


def test_ensemble_batches_by_sample_batch_size(
    artifact, inject_stub, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(ens_mod, "import_module", _never_instantiate)
    template = _make_model(artifact)
    template._generative_spinup.sample_batch_size = 2
    ensemble = ScalesEnsembleForwardModel(template, ensemble_size=3, temp_dir=tmp_path)
    ensemble.run_ensemble(state=None, params=_ensemble_params())
    assert [c["batch"] for c in inject_stub.calls] == [2, 1]


def test_ensemble_warm_start_never_calls_generator(
    artifact, inject_stub, tmp_path, monkeypatch
) -> None:
    ensemble = _ensemble(artifact, tmp_path, monkeypatch)
    params = _ensemble_params()
    gs = ensemble.forward_model._generative_spinup
    warm = xr.concat(
        gs.generate([_params()] * 3, [0, 1, 2]), dim="ensemble", join="override"
    )
    n = len(inject_stub.calls)
    out = ensemble.run_ensemble(state=warm, params=params)
    assert len(inject_stub.calls) == n
    assert out.sizes["ensemble"] == 3

    # A per-member state directory (the ESMDA disk path) is warm too.
    state_dir = tmp_path / "states"
    state_dir.mkdir()
    for i in range(3):
        warm.isel(ensemble=i).to_netcdf(state_dir / f"state_{i}.nc")
    ensemble.run_ensemble(state=state_dir, params=params, sim_name="state")
    assert len(inject_stub.calls) == n


# ---------------------------------------------------------------------------
# ESMDA lifecycle on a REAL parameter smoother
# ---------------------------------------------------------------------------


def _obs_op():
    from data_assimilation.observation_operator import ObservationOperator

    return ObservationOperator(
        obs_ids_x=[2, 6],
        obs_ids_y=[2, 6],
        obs_ids_z=[3, 3],
        obs_states=["u"],
        solver_name="pylbm",
    )


@pytest.mark.parametrize("smoother", ["static", "dynamic"])
def test_esmda_regenerates_on_every_cold_forecast(
    artifact, inject_stub, tmp_path, monkeypatch, smoother
) -> None:
    """One generator call per cold forecast (num_steps + final), each conditioned
    on that iteration's CURRENT first-knot parameters; none on a warm window."""
    import jax
    import jax.numpy as jnp
    from data_assimilation.smoothing.esmda import (
        ParameterESMDA,
        TimeVaryingParameterESMDA,
    )

    ensemble = _ensemble(artifact, tmp_path, monkeypatch)
    n_e = ensemble.ensemble_size
    if smoother == "static":
        prior = xr.Dataset(
            {
                "inflow_angle": ("ensemble", np.array([10.0, 20.0, 30.0])),
                "velocity_magnitude": ("ensemble", np.array([3.0, 4.0, 5.0])),
            }
        )
        esmda = ParameterESMDA(
            observation_operator=_obs_op(),
            forward_model=ensemble,
            C_D=jnp.eye(2) * 0.05,
            num_steps=2,
            rng_key=jax.random.PRNGKey(0),
        )
    else:
        prior = _ensemble_params()
        esmda = TimeVaryingParameterESMDA(
            observation_operator=_obs_op(),
            forward_model=ensemble,
            C_D=jnp.eye(2) * 0.05,
            num_time_points=int(prior.sizes["time"]),
            num_steps=2,
            rng_key=jax.random.PRNGKey(0),
        )
        assert esmda.pin_initial_time_point is False

    obs = jnp.array([12.0, 13.0])
    params_history, state = esmda(
        state=None, params=prior, observations=obs, return_params_history=True
    )
    assert params_history.sizes["esmda_step"] == 3  # prior + 2 updates
    assert len(inject_stub.calls) == 3  # 2 iterations + the final forecast
    for k, call in enumerate(inject_stub.calls):
        assert call["batch"] == n_e
        expected = _first_knots(params_history.isel(esmda_step=k))
        np.testing.assert_allclose(
            call["params_hist"][:, 0, :].numpy(), expected, rtol=1e-6
        )
        # Constant history: every knot of the conditioning is the current value.
        for h in range(1, HP):
            np.testing.assert_array_equal(
                call["params_hist"][:, h, :], call["params_hist"][:, 0, :]
            )
        # Common random numbers across iterations.
        assert torch.equal(call["noise"], inject_stub.calls[0]["noise"])
    # The update actually moved the parameters, so the re-conditioning is real.
    assert not np.allclose(
        _first_knots(params_history.isel(esmda_step=0)),
        _first_knots(params_history.isel(esmda_step=-1)),
    )
    if smoother == "dynamic":
        assert esmda.pin_initial_time_point is False  # the t=0 knot stayed free

    # A later (warm) window carries the posterior state forward: no generation.
    posterior = params_history.isel(esmda_step=-1)
    esmda(state=state.isel(time=-1), params=posterior, observations=obs)
    assert len(inject_stub.calls) == 3
    assert ensemble._spinup_ensemble is None


# ---------------------------------------------------------------------------
# The real generator through the real loader (strict reload + sampling)
# ---------------------------------------------------------------------------


def test_real_tadpole_generator_artifact_samples(tmp_path) -> None:
    pytest.importorskip("diffusers")
    pytest.importorskip("timm")
    pytest.importorskip("einops")
    from scales import Autoencoder, SpinupGenerator

    grid = (16, 16, 32)
    bounds = [[0.0, 32.0], [0.0, 16.0], [0.0, 16.0]]
    ae_kwargs: dict[str, Any] = {
        "size": "S",
        "encoder_crop_size": 16,
        "latent_type": "mode",
        "normalize": True,
        "sdf_clamp_cells": 8.0,
        "spatial_mode": "global",
        "halo_size": 16,
        "encode_geometry": False,
        "sdf_features": "sdf",
        "geometry_branch": {"width": 8},
    }
    ae_dir = tmp_path / "ae"
    ae_dir.mkdir()
    ae = Autoencoder(n_state_channels=len(STATE_VARS), **ae_kwargs)
    ae.set_normalization([0.1, -0.2, 0.3], [1.0, 1.5, 0.7])
    # The AE decoder head and the velocity-net output projection are zero-init;
    # randomise them so the samples actually depend on the latents/noise.
    with torch.no_grad():
        torch.nn.init.normal_(
            ae.ae.decoder.transformer_decoder.final_layer.out_proj.weight, std=0.05
        )
    torch.save(ae.state_dict(), ae_dir / "weights.pt")
    OmegaConf.save(
        OmegaConf.create(
            {
                "architecture": {
                    "_target_": "scales.Autoencoder",
                    **ae_kwargs,
                },
                "dataset": {"root_dir": str(tmp_path), "state_vars": list(STATE_VARS)},
            }
        ),
        ae_dir / "config.yaml",
    )
    net = dict(n_layers=1, num_heads=2, film_hidden=8, time_embed_dim=8)
    m = SpinupGenerator(
        n_state_channels=len(STATE_VARS),
        n_params=len(PARAM_VARS),
        param_history_steps=HP,
        pretrained_ae_dir=str(ae_dir),
        num_sampling_steps=2,
        **net,
    ).eval()
    with torch.no_grad():
        torch.nn.init.normal_(m.velocity_net.seqmodel.out_proj.weight, std=0.05)
    g = torch.Generator().manual_seed(11)
    m.set_latent_normalization(
        torch.randn(m.working_latent_dim, generator=g),
        0.5 + torch.rand(m.working_latent_dim, generator=g),
    )
    m.set_normalization(None, None, [10.0, 3.0], [3.0, 1.0])

    template = _write_template(tmp_path / "t.nc", grid=grid, bounds=bounds)
    fluid_cells = int((1.0 - _blanking(grid)).sum())
    gen_dir = _write_artifact(
        tmp_path / "gen",
        grid=grid,
        bounds=bounds,
        fluid_cells=fluid_cells,
        saved_num_steps=2,
    )
    cfg = OmegaConf.load(gen_dir / "config.yaml")
    cfg.architecture = {
        "_target_": "scales.SpinupGenerator",
        "param_history_steps": HP,
        "skip_pretrained_load": True,
        "pretrained_ae_dir": None,
        "ae_kwargs": m.ae_kwargs,
        "num_sampling_steps": 2,
        **net,
    }
    OmegaConf.save(cfg, gen_dir / "config.yaml")
    torch.save(m.state_dict(), gen_dir / "weights.pt")

    gs = GenerativeSpinup(gen_dir, template, sample_batch_size=2)
    out = gs.generate([_params(3.0), _params(4.0)], [0, 1])
    assert isinstance(gs._model, SpinupGenerator)
    assert gs._geom_features is not None  # the AE's SDF features were cached
    assert len(out) == 2
    for snap in out:
        assert snap["u"].shape == grid
        assert np.all(np.isfinite(snap["u"].values))
        assert np.all(snap["u"].values[snap["blanking"].values == 1.0] == 0.0)
    assert not np.allclose(out[0]["u"].values, out[1]["u"].values)
    # Batch-size independence holds for the real sampler too.
    single = GenerativeSpinup(gen_dir, template, sample_batch_size=1).generate(
        [_params(4.0)], [1]
    )[0]
    np.testing.assert_allclose(
        single["u"].values, out[1]["u"].values, rtol=1e-4, atol=1e-4
    )
