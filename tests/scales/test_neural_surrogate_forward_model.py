"""Unit tests for :class:`ScalesForwardModel`.

These cover the four behaviours the surrogate must get right without
needing a trained checkpoint or a real CFD solver:

* the requested domain must match the trained domain,
* the requested output cadence must be a multiple of the trained step size,
* a geometry channel can be voxelised from an ``.stl`` file, and
* the autoregressive rollout produces a well-formed state trajectory for
  both cold (spin-up) and warm starts.

A lightweight stub stands in for the spin-up CFD backend so the rollout
loop and bookkeeping are exercised in milliseconds.
"""

from __future__ import annotations

import copy
import pathlib
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pytest
import xarray as xr

torch = pytest.importorskip("torch")
trimesh = pytest.importorskip("trimesh")

from scales import ScalesEnsembleForwardModel, ScalesForwardModel
from scales import ensemble_forward_model as ens_mod
from scales import forward_model as fm_mod
from scales.datasets.transition import TransitionDataset
from scales.geometry import stl_to_fluid_mask

from pyurbanair.base_ensemble_forward_model import BaseEnsembleForwardModel
from pyurbanair.base_forward_model import BaseForwardModel

NZ, NY, NX = 4, 8, 8
STATE_VARS = ("u", "v", "w")
PARAM_VARS = ("inflow_angle", "velocity_magnitude")


class _StubSpinup(BaseForwardModel):
    """Synthetic spin-up backend returning a developed pylbm-style field."""

    def __init__(self, results_dir: Optional[pathlib.Path] = None) -> None:
        super().__init__(results_dir=results_dir)
        self.spinup_time = 0.0
        self.dirs = None
        self.calls = 0
        self._rng = np.random.default_rng(0)

    def _apply_inflow_settings(self, params: xr.Dataset) -> None:
        pass

    def save_results(self, state: xr.Dataset, sim_name: str = "state") -> None:
        self._save_results(state, sim_name)

    def _clean_output(self) -> None:
        pass

    def disable_spinup(self) -> None:
        self.spinup_time = 0.0

    def run_single(
        self,
        state: xr.Dataset | None = None,
        params: xr.Dataset | None = None,
        sim_name: str = "state",
    ) -> xr.Dataset:
        self.calls += 1
        coords = {
            "z": np.arange(NZ) + 0.5,
            "y": np.arange(NY) + 0.5,
            "x": np.arange(NX) + 0.5,
            "time": [0],
        }
        data = {
            v: (("time", "z", "y", "x"), self._rng.standard_normal((1, NZ, NY, NX)))
            for v in STATE_VARS
        }
        return xr.Dataset(data, coords=coords)


class _StubArch(torch.nn.Module):
    """Tiny Conv3d next-step stub keeping ``tests/scales`` free of baselines."""

    def __init__(
        self,
        n_state_channels: int = len(STATE_VARS),
        n_params: int = len(PARAM_VARS),
        num_history_steps: int = 1,
        domain_flexible: bool = False,
    ) -> None:
        super().__init__()
        self.n_state_channels = n_state_channels
        self.n_params = n_params
        self.num_history_steps = num_history_steps
        self.n_input_state_channels = num_history_steps * n_state_channels
        self.domain_flexible = domain_flexible
        self.conv = torch.nn.Conv3d(
            self.n_input_state_channels + 1 + n_params,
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


def _trained_domain() -> dict:
    return {
        "nx": NX,
        "ny": NY,
        "nz": NZ,
        "bounds": [[0.0, NX], [0.0, NY], [0.0, NZ]],
    }


def _make_model(**overrides) -> ScalesForwardModel:
    kwargs = dict(
        architecture=_architecture(),
        spinup_forward_model=_StubSpinup(),
        nx=NX,
        ny=NY,
        nz=NZ,
        bounds=[[0.0, NX], [0.0, NY], [0.0, NZ]],
        simulation_time=3.0,
        output_frequency=1.0,
        trained_output_frequency=1.0,
        trained_domain=_trained_domain(),
        state_vars=STATE_VARS,
        param_vars=PARAM_VARS,
        spinup_time=0.0,
        allow_uninitialized_weights=True,
    )
    kwargs.update(overrides)
    return ScalesForwardModel(**kwargs)


def _params() -> xr.Dataset:
    t = np.linspace(0.0, 3.0, 4)
    return xr.Dataset(
        {
            "inflow_angle": ("time", np.linspace(10.0, 20.0, t.size)),
            "velocity_magnitude": ("time", np.linspace(3.0, 4.0, t.size)),
        },
        coords={"time": t},
    )


def _model_dir(
    tmp_path: pathlib.Path,
    *,
    nx: int = NX,
    output_frequency: float = 1.0,
    num_history_steps: int = 1,
) -> pathlib.Path:
    """A minimal trained-surrogate folder, as the stepper trainer writes it.

    ``config.yaml`` (architecture + dataset vars) and ``weights.pt``, plus the
    training-data ``config.yaml`` under ``root_dir`` with the trained domain
    and cadence.
    """
    from omegaconf import OmegaConf

    architecture = dict(
        num_history_steps=num_history_steps,
    )
    root_dir = tmp_path / "training_data"
    root_dir.mkdir()
    domain = {"nx": nx, "ny": NY, "nz": NZ, "bounds": [[0.0, nx], [0.0, NY], [0.0, NZ]]}
    OmegaConf.save(
        {"domain": domain, "time": {"output_frequency": output_frequency}},
        root_dir / "config.yaml",
    )
    model_dir = tmp_path / "model_dir"
    model_dir.mkdir()
    dataset = {
        "root_dir": str(root_dir),
        "state_vars": list(STATE_VARS),
        "param_vars": list(PARAM_VARS),
        "num_history_steps": num_history_steps,
    }
    OmegaConf.save(
        {
            "architecture": {
                "_target_": "tests.scales.test_neural_surrogate_forward_model._StubArch",
                **architecture,
            },
            "dataset": dataset,
        },
        model_dir / "config.yaml",
    )
    net = _StubArch(
        n_state_channels=len(STATE_VARS), n_params=len(PARAM_VARS), **architecture
    )
    torch.save(net.state_dict(), model_dir / "weights.pt")
    return model_dir


def test_resolves_everything_from_model_dir(tmp_path) -> None:
    """Architecture, vars, trained grid + cadence all come from the folder."""
    model_dir = _model_dir(tmp_path, output_frequency=2.0)

    model = ScalesForwardModel(
        spinup_forward_model=_StubSpinup(),
        nx=NX,
        ny=NY,
        nz=NZ,
        bounds=[[0.0, NX], [0.0, NY], [0.0, NZ]],
        simulation_time=4.0,
        output_frequency=2.0,  # equals trained cadence -> substeps == 1
        model_dir=model_dir,
    )

    assert model.state_vars == STATE_VARS
    assert model.param_vars == PARAM_VARS
    assert model.trained_output_frequency == 2.0
    assert model.substeps == 1
    assert isinstance(model.model, _StubArch)

    out = model(params=_params())
    assert out.sizes["time"] == 2  # 4.0 / 2.0 predicted frames (no t=0 frame)


def test_model_dir_domain_mismatch_raises(tmp_path) -> None:
    """The trained domain read from the folder is enforced."""
    model_dir = _model_dir(tmp_path, nx=NX + 4)  # trained on a wider grid
    with pytest.raises(ValueError, match="does not match the domain"):
        ScalesForwardModel(
            spinup_forward_model=_StubSpinup(),
            nx=NX,
            ny=NY,
            nz=NZ,
            bounds=[[0.0, NX], [0.0, NY], [0.0, NZ]],
            simulation_time=4.0,
            output_frequency=1.0,
            model_dir=model_dir,
        )


def test_amp_dtype_runs_the_steps_in_bfloat16() -> None:
    """Autocast changes the arithmetic, not the contract: same shapes, a float32
    output close to the full-precision one."""
    torch.manual_seed(0)
    full = _make_model()(params=_params())
    torch.manual_seed(0)
    amp = _make_model(amp_dtype="bfloat16")(params=_params())

    for v in STATE_VARS:
        assert amp[v].dtype == full[v].dtype == np.float32
        assert not np.array_equal(amp[v].values, full[v].values)
        np.testing.assert_allclose(amp[v].values, full[v].values, rtol=0.05, atol=0.05)


def test_amp_dtype_must_be_a_half_precision() -> None:
    with pytest.raises(ValueError, match="amp_dtype"):
        _make_model(amp_dtype="float64")


def test_trained_output_frequency_contradicting_model_dir_raises(tmp_path) -> None:
    """An explicit step may stand in for an unreadable one, never contradict it."""
    model_dir = _model_dir(tmp_path, output_frequency=2.0)
    with pytest.raises(ValueError, match="contradicts"):
        ScalesForwardModel(
            spinup_forward_model=_StubSpinup(),
            nx=NX,
            ny=NY,
            nz=NZ,
            bounds=[[0.0, NX], [0.0, NY], [0.0, NZ]],
            simulation_time=4.0,
            output_frequency=2.0,
            model_dir=model_dir,
            trained_output_frequency=5.0,
        )


def test_default_params_fill_missing_trained_param(tmp_path) -> None:
    """A trained param the caller omits is filled from default_params."""
    model = _make_model(
        param_vars=(
            "inflow_angle",
            "velocity_magnitude",
            "pressure_gradient_magnitude",
        ),
        architecture=_StubArch(
            n_state_channels=len(STATE_VARS),
            n_params=3,
        ),
        default_params={"pressure_gradient_magnitude": 0.004},
    )
    # _params() has no pressure_gradient_magnitude; the default fills it in.
    out = model(params=_params())
    assert out.sizes["time"] == 3  # 3 predicted frames (no t=0 frame)


def test_missing_resolution_raises() -> None:
    """Without model_dir or explicit metadata, construction fails loudly."""
    with pytest.raises(ValueError, match="could not resolve"):
        ScalesForwardModel(
            spinup_forward_model=_StubSpinup(),
            nx=NX,
            ny=NY,
            nz=NZ,
            bounds=[[0.0, NX], [0.0, NY], [0.0, NZ]],
            simulation_time=4.0,
            output_frequency=1.0,
        )


def test_domain_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="does not match the domain"):
        _make_model(nx=NX + 1)


def test_bounds_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="bounds"):
        _make_model(bounds=[[0.0, NX + 5], [0.0, NY], [0.0, NZ]])


def test_output_frequency_finer_than_trained_raises() -> None:
    # The surrogate cannot emit between trained network steps.
    with pytest.raises(ValueError, match="finer than the trained step"):
        _make_model(output_frequency=0.3, trained_output_frequency=0.5)


def test_substeps_resolution() -> None:
    model = _make_model(output_frequency=1.0, trained_output_frequency=0.5)
    assert model.substeps == 2


def test_mismatched_step_size_emits_only_at_requested_frequency() -> None:
    # Requested cadence is not an integer multiple of the trained step; the
    # network still steps at its trained cadence but emits at the requested one.
    model = _make_model(
        simulation_time=2.1,
        output_frequency=0.7,
        trained_output_frequency=0.5,
    )
    # 4 internal steps (round(2.1/0.5)); 3 emitted frames (round(2.1/0.7)).
    n_internal, emit_steps = model._output_schedule()
    assert n_internal == 4
    assert len(emit_steps) == 3
    out = model(params=_params())
    assert out.sizes["time"] == 3  # 3 emitted frames (no t=0 frame)


def test_cold_start_rollout_shape_and_spinup() -> None:
    model = _make_model()
    out = model(params=_params())
    assert out is not None
    # simulation_time / output_frequency predicted frames (no t=0 frame).
    assert out.sizes["time"] == 3
    for v in STATE_VARS:
        assert out[v].dims == ("time", "z", "y", "x")
    # Cold start must consult the spin-up backend exactly once.
    assert model.spinup_forward_model.calls == 1


def test_substeps_emit_correct_number_of_frames() -> None:
    model = _make_model(output_frequency=1.0, trained_output_frequency=0.5)
    out = model(params=_params())
    # 3 predicted frames (no t=0 frame) even though the network takes 6
    # internal steps.
    assert out.sizes["time"] == 3


def _staggered_udales_state() -> xr.Dataset:
    """Synthetic pyudales-style staggered C-grid snapshot."""
    rng = np.random.default_rng(1)
    coords = {
        "time": [0],
        "xt": np.arange(NX) + 0.5,
        "yt": np.arange(NY) + 0.5,
        "zt": np.arange(NZ) + 0.5,
        "xm": np.arange(NX).astype(float),
        "ym": np.arange(NY).astype(float),
        "zm": np.arange(NZ).astype(float),
    }
    return xr.Dataset(
        {
            "u": (("time", "zt", "yt", "xm"), rng.standard_normal((1, NZ, NY, NX))),
            "v": (("time", "zt", "ym", "xt"), rng.standard_normal((1, NZ, NY, NX))),
            "w": (("time", "zm", "yt", "xt"), rng.standard_normal((1, NZ, NY, NX))),
        },
        coords=coords,
    )


def test_staggered_spinup_state_is_collocated_before_network() -> None:
    """A staggered spin-up field is interpolated to the regular (z,y,x) grid."""
    regular = ScalesForwardModel._to_regular_grid(_staggered_udales_state())
    for v in STATE_VARS:
        assert regular[v].dims == ("time", "z", "y", "x")
    assert {"xm", "ym", "zm"}.isdisjoint(regular.dims)
    assert {"x", "y", "z"}.issubset(regular.coords)


def _staggered_palm_state() -> xr.Dataset:
    """Synthetic PALM-style snapshot: u on xu, v on yv (same length as x/y)."""
    rng = np.random.default_rng(2)
    coords = {
        "time": [0],
        "x": np.arange(NX) + 0.5,
        "y": np.arange(NY) + 0.5,
        "z": np.arange(NZ) + 0.5,
        "xu": np.arange(NX).astype(float),
        "yv": np.arange(NY).astype(float),
    }
    return xr.Dataset(
        {
            "u": (("time", "z", "y", "xu"), rng.standard_normal((1, NZ, NY, NX))),
            "v": (("time", "z", "yv", "x"), rng.standard_normal((1, NZ, NY, NX))),
            "w": (("time", "z", "y", "x"), rng.standard_normal((1, NZ, NY, NX))),
        },
        coords=coords,
    )


def test_palm_staggered_state_is_relabeled_to_regular_grid() -> None:
    """PALM xu/yv are relabeled onto x/y positionally (no interpolation).

    The training pipeline stacks the staggered arrays as if collocated, so the
    relabel must preserve values exactly and leave every channel on (z, y, x).
    """
    staggered = _staggered_palm_state()
    regular = ScalesForwardModel._to_regular_grid(staggered)

    for v in STATE_VARS:
        assert regular[v].dims == ("time", "z", "y", "x")
    assert {"xu", "yv"}.isdisjoint(regular.dims)
    assert {"x", "y", "z"}.issubset(regular.coords)
    # Pure relabel: the underlying arrays are untouched (no half-cell shift).
    for v in STATE_VARS:
        np.testing.assert_array_equal(regular[v].values, staggered[v].values)
    # u/v/w now share one cell-centered x/y axis (the w/scalar grid).
    np.testing.assert_array_equal(regular["x"].values, staggered["x"].values)
    np.testing.assert_array_equal(regular["y"].values, staggered["y"].values)


def test_palm_destagger_is_idempotent() -> None:
    """A field already on (z, y, x) passes through unchanged."""
    regular = ScalesForwardModel._to_regular_grid(_staggered_palm_state())
    again = ScalesForwardModel._to_regular_grid(regular)
    for v in STATE_VARS:
        assert again[v].dims == ("time", "z", "y", "x")
        np.testing.assert_array_equal(again[v].values, regular[v].values)


class _StaggeredStubSpinup(_StubSpinup):
    """Spin-up stub that returns a staggered C-grid field, like pyudales."""

    def run_single(
        self,
        state: xr.Dataset | None = None,
        params: xr.Dataset | None = None,
        sim_name: str = "state",
    ) -> xr.Dataset:
        self.calls += 1
        return _staggered_udales_state()


def test_cold_start_collocates_spinup_output() -> None:
    model = _make_model(spinup_forward_model=_StaggeredStubSpinup())
    out = model(params=_params())
    # Output lands on the regular grid even though spin-up was staggered.
    for v in STATE_VARS:
        assert out[v].dims == ("time", "z", "y", "x")


def test_warm_start_skips_spinup() -> None:
    model = _make_model()
    cold = model(params=_params())
    model.spinup_forward_model.calls = 0
    warm = model(state=cold, params=_params())
    assert warm.sizes["time"] == 3  # 3 predicted frames (no t=0 frame)
    assert model.spinup_forward_model.calls == 0


def test_stl_geometry_voxelisation(tmp_path: pathlib.Path) -> None:
    # A unit cube centred in the domain; its interior cells become obstacles.
    box = trimesh.creation.box(extents=(4.0, 4.0, 4.0))
    box.apply_translation((NX / 2, NY / 2, NZ / 2))
    stl_path = tmp_path / "box.stl"
    box.export(stl_path)

    template_var = xr.DataArray(
        np.zeros((NZ, NY, NX)),
        dims=("z", "y", "x"),
        coords={
            "z": np.arange(NZ) + 0.5,
            "y": np.arange(NY) + 0.5,
            "x": np.arange(NX) + 0.5,
        },
    )
    mask = stl_to_fluid_mask(stl_path, template_var)
    assert mask.shape == (NZ, NY, NX)
    # Domain corner is fluid; the central cell sits inside the box.
    assert mask[0, 0, 0] == 1.0
    assert mask[NZ // 2, NY // 2, NX // 2] == 0.0


def test_non_watertight_stl_is_voxelised_by_vertical_rays(
    tmp_path: pathlib.Path,
) -> None:
    """A city-style mesh (open-bottomed buildings on a ground plane) is not
    watertight, so it is voxelised by its roof heights, matching the closed
    version of the same buildings and any template dim order."""
    # Two buildings on cell boundaries: 2x4 m footprint 3 m high, 2x2 m 1 m high.
    closed = [
        trimesh.creation.box(bounds=[[1.0, 2.0, 0.0], [3.0, 6.0, 3.0]]),
        trimesh.creation.box(bounds=[[5.0, 5.0, 0.0], [7.0, 7.0, 1.0]]),
    ]
    open_bottomed = []
    for box in closed:
        box = box.copy()
        box.update_faces(box.face_normals[:, 2] > -0.5)  # drop the floor
        open_bottomed.append(box)
    ground = trimesh.Trimesh(
        vertices=[[0, 0, 0], [NX, 0, 0], [NX, NY, 0], [0, NY, 0]],
        faces=[[0, 1, 2], [0, 2, 3]],
    )
    city = trimesh.util.concatenate([*open_bottomed, ground])
    assert not city.is_watertight
    city_path, closed_path = tmp_path / "city.stl", tmp_path / "closed.stl"
    city.export(city_path)
    trimesh.util.concatenate(closed).export(closed_path)

    coords = {
        "z": np.arange(NZ) + 0.5,
        "y": np.arange(NY) + 0.5,
        "x": np.arange(NX) + 0.5,
    }
    template_var = xr.DataArray(
        np.zeros((NZ, NY, NX)), dims=("z", "y", "x"), coords=coords
    )
    mask = stl_to_fluid_mask(city_path, template_var)
    expected = np.ones((NZ, NY, NX), dtype=np.float32)
    expected[:3, 2:6, 1:3] = 0.0
    expected[:1, 5:7, 5:7] = 0.0
    np.testing.assert_array_equal(mask, expected)
    # The watertight (closed) version through mesh.contains agrees.
    np.testing.assert_array_equal(stl_to_fluid_mask(closed_path, template_var), mask)
    # A template in (x, y, z) order gets the same mask in its own order.
    np.testing.assert_array_equal(
        stl_to_fluid_mask(city_path, template_var.transpose("x", "y", "z")),
        mask.transpose(2, 1, 0),
    )


def test_stl_geometry_used_in_rollout(tmp_path: pathlib.Path) -> None:
    box = trimesh.creation.box(extents=(4.0, 4.0, 4.0))
    box.apply_translation((NX / 2, NY / 2, NZ / 2))
    stl_path = tmp_path / "box.stl"
    box.export(stl_path)

    model = _make_model(stl_path=stl_path)
    out = model(params=_params())
    assert out.sizes["time"] == 3  # 3 predicted frames (no t=0 frame)


# -- batched rollout + ensemble (parallel spin-up) --------------------------


def _regular_snapshot(seed: int) -> xr.Dataset:
    """A single-snapshot regular-grid field, like a collocated spin-up state."""
    rng = np.random.default_rng(seed)
    coords = {
        "z": np.arange(NZ) + 0.5,
        "y": np.arange(NY) + 0.5,
        "x": np.arange(NX) + 0.5,
    }
    return xr.Dataset(
        {v: (("z", "y", "x"), rng.standard_normal((NZ, NY, NX))) for v in STATE_VARS},
        coords=coords,
    )


def _member_params(velocity: float) -> xr.Dataset:
    t = np.linspace(0.0, 3.0, 4)
    return xr.Dataset(
        {
            "inflow_angle": ("time", np.linspace(10.0, 20.0, t.size)),
            "velocity_magnitude": ("time", np.full(t.size, velocity)),
        },
        coords={"time": t},
    )


def test_rollout_batched_matches_per_member() -> None:
    """A batched rollout equals rolling each member out on its own.

    Guards against cross-member leakage in the batched forward pass: with the
    network shared and the maths batched over dim 0, member b's trajectory
    must depend only on member b's initial field and parameters.
    """
    model = _make_model()
    templates = [_regular_snapshot(i) for i in range(3)]
    params = [_member_params(v) for v in (2.0, 3.0, 4.0)]

    batched = model.rollout_batched(templates, params)
    assert len(batched) == 3
    for i in range(3):
        single = model.rollout_batched([templates[i]], [params[i]])[0]
        for v in STATE_VARS:
            np.testing.assert_allclose(
                batched[i][v].values, single[v].values, rtol=1e-5, atol=1e-5
            )


def test_rollout_batch_size_chunks_match_single_batch() -> None:
    """Chunked rollout (rollout_batch_size) equals rolling the full batch at once.

    Splitting the ensemble to cap peak GPU memory must not change the result:
    the per-chunk outputs, concatenated in order, must match the unchunked
    rollout member-for-member.
    """
    templates = [_regular_snapshot(i) for i in range(5)]
    params = [_member_params(v) for v in (2.0, 3.0, 4.0, 5.0, 6.0)]

    # One model instance so both rollouts share the (randomly initialised)
    # weights; only the batching differs.
    model = _make_model()
    full = model.rollout_batched(templates, params)
    # A chunk size that does not evenly divide the ensemble exercises the ragged
    # final chunk too (5 members -> 2 + 2 + 1).
    model.rollout_batch_size = 2
    chunked = model.rollout_batched(templates, params)

    assert len(chunked) == len(full) == 5
    for i in range(5):
        for v in STATE_VARS:
            np.testing.assert_allclose(
                chunked[i][v].values, full[i][v].values, rtol=1e-5, atol=1e-5
            )


def test_rollout_batch_size_rejects_nonpositive() -> None:
    with pytest.raises(ValueError, match="rollout_batch_size"):
        _make_model(rollout_batch_size=0)


def _ensemble_stub_factory(tmp_path: pathlib.Path):
    """Spin-up stub carrying a ``dirs.temp_dir`` so the ensemble can build."""

    def make_stub() -> _StubSpinup:
        stub = _StubSpinup()
        stub.dirs = SimpleNamespace(temp_dir=tmp_path)
        return stub

    return make_stub


class _FakeBackendEnsemble(BaseEnsembleForwardModel):
    """Stand-in for pyudales/pylbm ``EnsembleForwardModel`` (no CFD, no MATLAB)."""

    def _create_new_forward_model(
        self, forward_model, experiment_base_dir, experiment_name
    ):
        return copy.copy(forward_model)

    def _pre_run_ensemble(self, *args, **kwargs) -> None:
        pass

    def _post_run_ensemble(self, *args, **kwargs) -> None:
        pass


def _patch_backend(monkeypatch, make_stub) -> None:
    """Detach the surrogate ensemble from the real backend packages."""
    # clone_for_member would import the backend's create_new_forward_model.
    monkeypatch.setattr(
        fm_mod, "_clone_backend_forward_model", lambda fm, base, name: make_stub()
    )
    # _get_spinup_ensemble imports "{backend}.ensemble_forward_model".
    fake_module = SimpleNamespace(EnsembleForwardModel=_FakeBackendEnsemble)
    monkeypatch.setattr(ens_mod, "import_module", lambda name: fake_module)


def test_ensemble_parallel_spinup_and_batched_rollout(tmp_path, monkeypatch) -> None:
    """Cold start: every member is spun up (in parallel) then rolled out batched."""
    make_stub = _ensemble_stub_factory(tmp_path)
    _patch_backend(monkeypatch, make_stub)

    template = _make_model(spinup_forward_model=make_stub())
    ensemble = ScalesEnsembleForwardModel(template, ensemble_size=3)

    out = ensemble.run_ensemble(params=_params())
    assert out.sizes["ensemble"] == 3
    assert out.sizes["time"] == 3  # 3 predicted frames (no t=0 frame)
    for v in STATE_VARS:
        assert out[v].dims == ("ensemble", "time", "z", "y", "x")

    # Each member's spin-up backend ran exactly once.
    for member in ensemble.ensemble_forward_models:
        assert member.spinup_forward_model.calls == 1


def test_ensemble_warm_start_skips_spinup(tmp_path, monkeypatch) -> None:
    """Warm start: provided per-member states roll forward, no spin-up."""
    make_stub = _ensemble_stub_factory(tmp_path)
    _patch_backend(monkeypatch, make_stub)

    template = _make_model(spinup_forward_model=make_stub())
    ensemble = ScalesEnsembleForwardModel(template, ensemble_size=3)

    warm = xr.concat(
        [_regular_snapshot(i) for i in range(3)], dim="ensemble", join="override"
    )
    out = ensemble.run_ensemble(state=warm, params=_params())
    assert out.sizes["ensemble"] == 3
    assert out.sizes["time"] == 3  # 3 predicted frames (no t=0 frame)
    for member in ensemble.ensemble_forward_models:
        assert member.spinup_forward_model.calls == 0


# -- training_data cold-start source ----------------------------------------


def _write_training_data(
    root: pathlib.Path, n_samples: int, t_len: int = 5
) -> pathlib.Path:
    """Write a minimal ``training_data/`` split mirroring the real layout.

    Each ``sample_<s>`` carries a distinct first-time-step inflow so tests can
    tell which sample seeded a member: ``inflow_angle[0] = 100 + s`` and
    ``velocity_magnitude[0] = 5 + s``. ``blanking`` is the per-cell obstacle
    indicator (ground layer = obstacle), stored once without a time dim like a
    pyudales dataset.
    """
    state_dir = root / "state" / "train"
    param_dir = root / "param" / "train"
    state_dir.mkdir(parents=True)
    param_dir.mkdir(parents=True)

    blanking = np.zeros((NZ, NY, NX))
    blanking[0] = 1.0  # ground layer is an obstacle

    for s in range(n_samples):
        time = np.arange(t_len, dtype=float)
        state = xr.Dataset(
            {
                **{
                    v: (
                        ("time", "zt", "yt", "xt"),
                        np.full((t_len, NZ, NY, NX), float(s) + 0.1 * i),
                    )
                    for i, v in enumerate(STATE_VARS)
                },
                "blanking": (("zt", "yt", "xt"), blanking),
            },
            coords={
                "time": time,
                "zt": np.arange(NZ) + 0.5,
                "yt": np.arange(NY) + 0.5,
                "xt": np.arange(NX) + 0.5,
            },
        )
        state.to_netcdf(state_dir / f"sample_{s:04d}.nc")

        param = xr.Dataset(
            {
                "inflow_angle": ("time", 100.0 + s + np.linspace(0.0, 1.0, t_len)),
                "velocity_magnitude": ("time", 5.0 + s + np.linspace(0.0, 0.5, t_len)),
            },
            coords={"time": time},
        )
        param.to_netcdf(param_dir / f"sample_{s:04d}.nc")

    return root


def test_training_data_cold_start_raises(tmp_path) -> None:
    """A cold start is rejected in training_data mode.

    Loading the training snapshots (and anchoring the prior to them) now lives in
    run_esmda; the surrogate only rolls a
    provided warm-start state forward, so ``state is None`` is an error.
    """
    model = _make_model(spinup_source="training_data")
    with pytest.raises(RuntimeError, match="no cold start"):
        model(params=_params())


def test_geometry_built_from_blanking(tmp_path) -> None:
    """The geometry channel is built from a warm-start state's ``blanking``."""
    root = _write_training_data(tmp_path / "td", n_samples=1)
    model = _make_model(spinup_source="training_data")
    with xr.open_dataset(root / "state" / "train" / "sample_0000.nc") as ds:
        snap = ds.isel(time=-1).load()
    template = model._to_regular_grid(snap)
    geom = model._build_geometry(template).cpu().numpy()
    # Fluid mask is 1 - blanking: ground layer (z=0) is obstacle, rest fluid.
    assert geom[0].sum() == 0.0
    assert np.all(geom[1:] == 1.0)


def test_training_data_ensemble_cold_start_raises(tmp_path, monkeypatch) -> None:
    """The ensemble likewise rejects a cold start in training_data mode."""
    make_stub = _ensemble_stub_factory(tmp_path)
    _patch_backend(monkeypatch, make_stub)
    template = _make_model(
        spinup_source="training_data", spinup_forward_model=make_stub()
    )
    ensemble = ScalesEnsembleForwardModel(template, ensemble_size=2)
    with pytest.raises(RuntimeError, match="no cold start"):
        ensemble.run_ensemble(params=_params())


def test_training_data_clone_shares_spinup_backend(tmp_path) -> None:
    """training_data members share the template's spin-up backend, not clones.

    The spin-up backend is never invoked in this mode, so cloning one CFD
    ForwardModel per member is pure waste; clone_for_member must hand back the
    same shared backend instead.
    """
    template = _make_model(spinup_source="training_data")

    clone = template.clone_for_member(tmp_path / "exp", "000")
    assert clone.spinup_forward_model is template.spinup_forward_model


def test_training_and_inference_params_agree(tmp_path) -> None:
    """A step is driven by the parameters at its start, in training and inference.

    The corpus is stamped like ``generate_data.py`` writes it after #163: frames
    on ``tf … T`` and the parameters interpolated from the knots onto those
    times. Rolling the surrogate from frame ``t`` must see the same ``K``
    parameter rows as the training sample anchored at ``t``.
    """
    tf, t_len, K, t = 2.0, 6, 3, 1
    knots = xr.Dataset(
        {
            "inflow_angle": ("time", [10.0, 40.0, 0.0]),
            "velocity_magnitude": ("time", [3.0, 5.0, 4.0]),
        },
        coords={"time": [0.0, 5.0, t_len * tf]},
    )
    times = tf * np.arange(1, t_len + 1)
    state_dir, param_dir = tmp_path / "state" / "train", tmp_path / "param" / "train"
    state_dir.mkdir(parents=True)
    param_dir.mkdir(parents=True)
    xr.Dataset(
        {
            v: (("time", "z", "y", "x"), np.ones((t_len, NZ, NY, NX)))
            for v in STATE_VARS
        },
        coords={"time": times},
    ).to_netcdf(state_dir / "sample_0000.nc")
    knots.interp(time=times).to_netcdf(param_dir / "sample_0000.nc")

    item = TransitionDataset(
        tmp_path, "train", param_vars=PARAM_VARS, geometry_var=None, pushforward_steps=K
    )[t]

    model = _make_model(output_frequency=tf, trained_output_frequency=tf)
    window = knots.assign_coords(time=knots.time - times[t])  # frame t at time 0
    schedule = model._param_schedule(window, K)
    np.testing.assert_allclose(schedule.cpu().numpy(), item["params_n"].numpy())


def _inlet(**overrides) -> dict:
    return {
        "enabled": True,
        "mode": "replace",
        "apply": "output",
        "ramp_width": 1,
        "seed": 0,
        "length_scale_x": 2.0,
        "length_scale_y": 1.0,
        "length_scale_z": 1.0,
        **overrides,
    }


def _rollout(model: ScalesForwardModel, n_members: int = 1) -> list:
    torch.manual_seed(0)
    return model.rollout_batched(
        [_regular_snapshot(0)] * n_members, [_member_params(3.0)] * n_members
    )


def _same_net(**overrides) -> ScalesForwardModel:
    torch.manual_seed(0)
    return _make_model(**overrides)


def test_inlet_turbulence_off_is_a_no_op() -> None:
    base = _rollout(_same_net())[0]
    off = _rollout(_same_net(inlet_turbulence={"enabled": False}))[0]
    for v in STATE_VARS:
        np.testing.assert_array_equal(off[v].values, base[v].values)


def test_inlet_turbulence_forces_only_the_inlet_strip() -> None:
    """The first predicted frame changes in the columns its new inflow reached
    (3 m/s over a 1 s step: the first 3 of the 1 m columns) and nowhere else."""
    base = _rollout(_same_net())[0]
    forced = _rollout(_same_net(inlet_turbulence=_inlet()))[0]
    for v in STATE_VARS:
        first, ref = forced[v].values[0], base[v].values[0]
        assert not np.allclose(first[..., :3], ref[..., :3])
        np.testing.assert_array_equal(first[..., 3:], ref[..., 3:])


def test_inlet_turbulence_apply_input_stores_the_unforced_step() -> None:
    """apply: input feeds the forced step back but stores the model's own."""
    base = _rollout(_same_net())[0]
    fed = _rollout(_same_net(inlet_turbulence=_inlet(apply="input")))[0]
    for v in STATE_VARS:
        np.testing.assert_array_equal(fed[v].values[0], base[v].values[0])
        assert not np.allclose(fed[v].values[1], base[v].values[1])


def test_inlet_turbulence_differs_per_member() -> None:
    """Each member draws its own stream (seeded by seed and member index), so
    identical members diverge at the inlet only."""
    a, b = _rollout(_same_net(inlet_turbulence=_inlet()), n_members=2)
    assert not np.allclose(a["u"].values[0, ..., :3], b["u"].values[0, ..., :3])
    np.testing.assert_array_equal(a["u"].values[0, ..., 3:], b["u"].values[0, ..., 3:])


def test_inlet_turbulence_rejects_unknown_apply() -> None:
    with pytest.raises(ValueError, match="apply"):
        _make_model(inlet_turbulence=_inlet(apply="both"))


def test_periodic_y_patches_the_network() -> None:
    """periodic_y makes the network y-shift-equivariant (make_periodic_y), for
    shifts aligned with its downsampling."""
    model = _same_net(periodic_y=True)
    assert model.model.periodic_y is True
    snap = _regular_snapshot(0)
    rolled = snap.roll(y=4, roll_coords=False)
    params = [_member_params(3.0)]
    out = model.rollout_batched([snap], params)[0]
    out_rolled = model.rollout_batched([rolled], params)[0]
    np.testing.assert_allclose(
        out_rolled["u"].values, np.roll(out["u"].values, 4, axis=2), atol=1e-5
    )


class _IncrementNet(torch.nn.Module):
    """Adds +speed * geom to channel 0 of the newest frame on every step."""

    def __init__(self, num_history_steps: int = 1) -> None:
        super().__init__()
        self.num_history_steps = num_history_steps

    def forward(
        self, x: torch.Tensor, p: torch.Tensor, geom: torch.Tensor
    ) -> torch.Tensor:
        c = x.shape[1] // self.num_history_steps
        newest = x[:, -c:].clone()
        newest[:, 0] = newest[:, 0] + p[:, 1].view(-1, 1, 1, 1) * geom
        return newest


def _export_box_stl(tmp_path) -> pathlib.Path:
    stl = tmp_path / "box.stl"
    trimesh.creation.box(extents=(2.0, 2.0, 2.0)).export(stl)
    return stl


def test_cold_start_spinup_validation(tmp_path) -> None:
    """spinup_source='cold_start' requires stl_path and finite non-negative spinup_time."""
    with pytest.raises(ValueError, match="stl_path"):
        _make_model(spinup_forward_model=None, spinup_source="cold_start")

    stl = _export_box_stl(tmp_path)
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="spinup_time"):
            _make_model(
                spinup_forward_model=None,
                spinup_source="cold_start",
                stl_path=stl,
                spinup_time=bad,
            )


def test_cold_start_spinup_advances_from_zero_and_trims(tmp_path) -> None:
    """Cold start rolls the surrogate from rest for spinup_time before emitting."""
    stl = _export_box_stl(tmp_path)
    model = _make_model(
        spinup_forward_model=None,
        spinup_source="cold_start",
        stl_path=stl,
        architecture=_IncrementNet(),
        spinup_time=4.0,  # 2 internal steps at dt=2.0
        simulation_time=6.0,  # 3 emitted frames at t=2, 4, 6
        output_frequency=2.0,
        trained_output_frequency=2.0,
    )
    assert model.spinup_forward_model is None
    fluid = model._grid_template()["blanking"].values < 0.5
    assert fluid.any() and not fluid.all()

    params = xr.Dataset({"inflow_angle": 0.0, "velocity_magnitude": 1.0})
    out = model(params=params)
    assert out is not None
    np.testing.assert_allclose(out.time.values, [2.0, 4.0, 6.0])
    # After 2 spin-up steps from 0, fluid cells reach 3.0 at frame 0 and 5.0 at frame 2;
    # solid cells (geom=0) remain 0.0.
    np.testing.assert_allclose(out["u"].values[0][fluid], 3.0)
    np.testing.assert_allclose(out["u"].values[-1][fluid], 5.0)
    np.testing.assert_allclose(out["u"].values[0][~fluid], 0.0)

    # Warm start skips spin-up: starts directly from the supplied final frame (5.0).
    warm = model(state=out.isel(time=-1), params=params)
    assert warm is not None
    np.testing.assert_allclose(warm["u"].values[0][fluid], 6.0)

    # disable_spinup() zeroes spinup_time so the next cold start takes 0 spin-up steps.
    model.disable_spinup()
    no_spin = model(params=params)
    assert no_spin is not None
    np.testing.assert_allclose(no_spin["u"].values[0][fluid], 1.0)


def test_cold_start_small_positive_spinup_time_takes_one_step(tmp_path) -> None:
    """A positive spinup_time < 0.5*dt never silently rounds down to 0 spin-up steps."""
    stl = _export_box_stl(tmp_path)
    model = _make_model(
        spinup_forward_model=None,
        spinup_source="cold_start",
        stl_path=stl,
        architecture=_IncrementNet(),
        spinup_time=0.5,  # < 0.5 * 2.0 -> clamps to 1 step
        simulation_time=2.0,
        output_frequency=2.0,
        trained_output_frequency=2.0,
    )
    fluid = model._grid_template()["blanking"].values < 0.5
    out = model(params=xr.Dataset({"inflow_angle": 0.0, "velocity_magnitude": 1.0}))
    assert out is not None
    # 1 spin-up step (=1.0) + 1 forecast step (=2.0).
    np.testing.assert_allclose(out["u"].values[0][fluid], 2.0)


def test_cold_start_time_varying_params_and_batched_ensemble(tmp_path) -> None:
    """Spin-up holds t=0 params constant while forecast follows the schedule; chunking matches."""
    stl = _export_box_stl(tmp_path)
    model = _make_model(
        spinup_forward_model=None,
        spinup_source="cold_start",
        stl_path=stl,
        architecture=_IncrementNet(),
        spinup_time=4.0,  # 2 spin-up steps at t=0 speed
        simulation_time=4.0,  # 2 forecast steps at t=0 and t=2
        output_frequency=2.0,
        trained_output_frequency=2.0,
        rollout_batch_size=2,  # exercises ragged chunking with ensemble_size=3
    )
    fluid = model._grid_template()["blanking"].values < 0.5
    tv_params = xr.Dataset(
        {
            "inflow_angle": ("time", [0.0, 0.0]),
            "velocity_magnitude": ("time", [1.0, 5.0]),
        },
        coords={"time": [0.0, 4.0]},
    )
    out = model(params=tv_params)
    assert out is not None
    # Spin-up: 2 steps * 1.0 = 2.0; forecast step 0 (t=0): +1.0 = 3.0; step 1 (t=2): +3.0 = 6.0.
    np.testing.assert_allclose(out["u"].values[0][fluid], 3.0)
    np.testing.assert_allclose(out["u"].values[1][fluid], 6.0)

    ens = ScalesEnsembleForwardModel(model, ensemble_size=3)
    ens_params = xr.Dataset(
        {
            "inflow_angle": ("ensemble", [0.0, 0.0, 0.0]),
            "velocity_magnitude": ("ensemble", [1.0, 2.0, 3.0]),
        }
    )
    ens_out = ens.run_ensemble(params=ens_params)
    assert ens_out is not None
    for idx, speed in enumerate((1.0, 2.0, 3.0)):
        np.testing.assert_allclose(
            ens_out["u"].isel(ensemble=idx, time=0).values[fluid], 3.0 * speed
        )


def test_cold_start_history_buffer_preserved_when_n_spinup_lt_H(tmp_path) -> None:
    """When H > 1 and 0 < n_spinup < H, the pre-spin-up slots in current stay intact."""
    stl = _export_box_stl(tmp_path)
    seen_histories: list[np.ndarray] = []

    class _HistoryProbeNet(torch.nn.Module):
        num_history_steps = 3

        def forward(
            self, x: torch.Tensor, p: torch.Tensor, geom: torch.Tensor
        ) -> torch.Tensor:
            # Record channel 0 of each of the H=3 history slots at fluid cell (0,0,0) -> last fluid cell.
            seen_histories.append(x[0, ::3, -1, -1, -1].detach().cpu().numpy().copy())
            newest = x[:, -3:].clone()
            newest[:, 0] = newest[:, 0] + p[:, 1].view(-1, 1, 1, 1) * geom
            return newest

    model = _make_model(
        spinup_forward_model=None,
        spinup_source="cold_start",
        stl_path=stl,
        architecture=_HistoryProbeNet(),
        spinup_time=2.0,  # n_spinup = 1 < H = 3
        simulation_time=2.0,  # 1 forecast step
        output_frequency=2.0,
        trained_output_frequency=2.0,
    )
    out = model(params=xr.Dataset({"inflow_angle": 0.0, "velocity_magnitude": 1.0}))
    assert out is not None
    # Step 0 (spin-up): [0, 0, 0] -> pred=1.0
    # Step 1 (first forecast step): history buffer must be [0, 0, 1], NOT [1, 1, 1].
    assert len(seen_histories) == 2
    np.testing.assert_allclose(seen_histories[0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(seen_histories[1], [0.0, 0.0, 1.0])


def test_generative_ignores_cfd_spinup_time_unless_explicitly_configured(
    tmp_path, monkeypatch
) -> None:
    """Existing generative configs with model.spinup_time > 0 remain byte-identical;
    optional generative_spinup.spinup_time > 0 rolls forward after sampling."""
    stl = _export_box_stl(tmp_path)

    class _StubGenerator:
        def __init__(self, *, template: xr.Dataset, **kwargs) -> None:
            assert "spinup_time" not in kwargs
            self.template = template

        def generate(self, params_list, member_indices):
            base = self.template.copy(deep=True)
            base["u"] = base["u"] + 10.0
            return [base.copy(deep=True) for _ in params_list]

    monkeypatch.setattr(
        "scales.forward_model.GenerativeSpinup",
        _StubGenerator,
    )

    # Default (no generative_spinup.spinup_time): model.spinup_time=10.0 does NOT add steps.
    model_default = _make_model(
        spinup_forward_model=None,
        spinup_source="generative",
        generative_spinup={"model_dir": str(tmp_path)},
        stl_path=stl,
        architecture=_IncrementNet(),
        spinup_time=10.0,
        simulation_time=4.0,
        output_frequency=2.0,
        trained_output_frequency=2.0,
    )
    fluid = model_default._grid_template()["blanking"].values < 0.5
    out_default = model_default(
        params=xr.Dataset({"inflow_angle": 0.0, "velocity_magnitude": 1.0})
    )
    assert out_default is not None
    # Generated 10.0 + 0 spin-up steps -> frame 0 is 11.0, frame 1 is 12.0.
    np.testing.assert_allclose(out_default["u"].values[0][fluid], 11.0)
    np.testing.assert_allclose(out_default["u"].values[1][fluid], 12.0)

    # Explicit generative_spinup.spinup_time=4.0 adds 2 spin-up steps after sampling.
    model_relax = _make_model(
        spinup_forward_model=None,
        spinup_source="generative",
        generative_spinup={"model_dir": str(tmp_path), "spinup_time": 4.0},
        stl_path=stl,
        architecture=_IncrementNet(),
        spinup_time=10.0,
        simulation_time=4.0,
        output_frequency=2.0,
        trained_output_frequency=2.0,
    )
    out_relax = model_relax(
        params=xr.Dataset({"inflow_angle": 0.0, "velocity_magnitude": 1.0})
    )
    assert out_relax is not None
    np.testing.assert_allclose(out_relax["u"].values[0][fluid], 13.0)
    np.testing.assert_allclose(out_relax["u"].values[1][fluid], 14.0)


def test_prepare_neural_surrogate_skips_cold_start(tmp_path) -> None:
    """prepare_neural_surrogate is a no-op for spinup_source='cold_start'."""
    from pyurbanair.config.hydra_helpers import prepare_neural_surrogate

    stl = _export_box_stl(tmp_path)
    model = _make_model(
        spinup_forward_model=None,
        spinup_source="cold_start",
        stl_path=stl,
    )
    prepare_neural_surrogate(model, spinup_backend="pyudales")


def test_backend_prefixed_forward_model_aliases() -> None:
    """Each CFD backend exposes its prefixed ForwardModel and EnsembleForwardModel alias."""
    from pylbm.ensemble_forward_model import EnsembleForwardModel as LbmEnsBase
    from pylbm.ensemble_forward_model import LbmEnsembleForwardModel
    from pylbm.forward_model import ForwardModel as LbmBase
    from pylbm.forward_model import LbmForwardModel
    from pypalm.ensemble_forward_model import EnsembleForwardModel as PalmEnsBase
    from pypalm.ensemble_forward_model import PalmEnsembleForwardModel
    from pypalm.forward_model import ForwardModel as PalmBase
    from pypalm.forward_model import PalmForwardModel
    from pyudales.ensemble_forward_model import EnsembleForwardModel as UdalesEnsBase
    from pyudales.ensemble_forward_model import UdalesEnsembleForwardModel
    from pyudales.forward_model import ForwardModel as UdalesBase
    from pyudales.forward_model import UdalesForwardModel

    assert UdalesForwardModel is UdalesBase
    assert UdalesEnsembleForwardModel is UdalesEnsBase
    assert LbmForwardModel is LbmBase
    assert LbmEnsembleForwardModel is LbmEnsBase
    assert PalmForwardModel is PalmBase
    assert PalmEnsembleForwardModel is PalmEnsBase


# -- domain_flexible spacing checks ------------------------------------------


class _GridStubSpinup(_StubSpinup):
    """Spin-up backend returning a developed field of any grid shape."""

    def __init__(self, nz: int, ny: int, nx: int) -> None:
        super().__init__()
        self.nz, self.ny, self.nx = nz, ny, nx

    def run_single(
        self,
        state: xr.Dataset | None = None,
        params: xr.Dataset | None = None,
        sim_name: str = "state",
    ) -> xr.Dataset:
        self.calls += 1
        coords = {
            "z": np.arange(self.nz) + 0.5,
            "y": np.arange(self.ny) + 0.5,
            "x": np.arange(self.nx) + 0.5,
            "time": [0],
        }
        data = {
            v: (
                ("time", "z", "y", "x"),
                self._rng.standard_normal((1, self.nz, self.ny, self.nx)),
            )
            for v in STATE_VARS
        }
        return xr.Dataset(data, coords=coords)


def test_flexible_larger_grid_same_spacing_runs() -> None:
    """A larger global grid at the trained spacing is allowed and rolls out."""
    g_nz, g_ny, g_nx = 2 * NZ, 2 * NY, 2 * NX
    model = _make_model(
        architecture=_StubArch(domain_flexible=True),
        spinup_forward_model=_GridStubSpinup(g_nz, g_ny, g_nx),
        nx=g_nx,
        ny=g_ny,
        nz=g_nz,
        bounds=[[0.0, g_nx], [0.0, g_ny], [0.0, g_nz]],
    )
    out = model.run_single(params=_params())
    assert out.sizes["time"] == 3
    for v in STATE_VARS:
        assert out[v].dims == ("time", "z", "y", "x")
        assert out[v].shape == (3, g_nz, g_ny, g_nx)


def test_flexible_different_spacing_raises() -> None:
    """A grid with a different cell spacing raises a spacing-related error."""
    with pytest.raises(ValueError, match="spacing"):
        _make_model(
            architecture=_StubArch(domain_flexible=True),
            spinup_forward_model=_GridStubSpinup(NZ, NY, 2 * NX),
            nx=2 * NX,
            ny=NY,
            nz=NZ,
            bounds=[[0.0, NX], [0.0, NY], [0.0, NZ]],
        )


def test_non_flexible_grid_mismatch_still_raises() -> None:
    """A non-flexible architecture on a mismatched grid keeps the strict check."""
    with pytest.raises(ValueError, match="does not match the domain"):
        _make_model(
            architecture=_StubArch(domain_flexible=False),
            spinup_forward_model=_GridStubSpinup(NZ, NY, NX + 1),
            nx=NX + 1,
            ny=NY,
            nz=NZ,
            bounds=[[0.0, NX + 1], [0.0, NY], [0.0, NZ]],
        )


@pytest.mark.parametrize("mode", ["local", "global"])
def test_time_stepper_runs_any_grid_at_the_trained_spacing(mode: str) -> None:
    """TimeStepper pads to its tile multiple and crops back, so the forward
    model checks spacing only: one instance rolls out on two grids that are not
    tile multiples, and another spacing is still refused."""
    pytest.importorskip("diffusers")
    pytest.importorskip("timm")
    pytest.importorskip("einops")
    from scales import TimeStepper

    stepper = TimeStepper(
        n_state_channels=len(STATE_VARS),
        n_params=len(PARAM_VARS),
        encoder_crop_size=16,
        spatial_mode=mode,
        subnetwork_cfg={"n_layers": 1, "hidden_size": 32, "num_heads": 2},
    ).eval()
    assert stepper.domain_flexible
    for nz, ny, nx in ((5, 9, 11), (NZ, 2 * NY + 3, 3 * NX + 1)):
        model = _make_model(
            architecture=stepper,
            spinup_forward_model=_GridStubSpinup(nz, ny, nx),
            nx=nx,
            ny=ny,
            nz=nz,
            bounds=[[0.0, nx], [-4.0, ny - 4.0], [0.0, nz]],
            simulation_time=2.0,
        )
        out = model.run_single(params=_params())
        assert out["u"].shape == (2, nz, ny, nx)
        assert np.all(np.isfinite(out["u"].values))
    with pytest.raises(ValueError, match="spacing"):
        _make_model(
            architecture=stepper,
            spinup_forward_model=_GridStubSpinup(NZ, NY, NX),
            nx=NX,
            ny=NY,
            nz=NZ,
            bounds=[[0.0, 2.0 * NX], [0, NY], [0, NZ]],
        )
