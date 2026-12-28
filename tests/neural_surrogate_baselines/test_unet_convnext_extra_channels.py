"""Back-compat + extra-channel tests for :class:`UNetConvNeXt`.

The ``extra_in_channels`` / ``extra`` widening must be a strict superset: with
the default ``extra_in_channels=0`` the state-dict keys and forward output are
byte-identical to a model built before the option existed; with
``extra_in_channels>0`` the ``extra`` tensor runs and a wrong channel count
raises.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from tests.conftest import load_script

torch = pytest.importorskip("torch")

from neural_surrogate_baselines import UNetConvNeXt

ARCH = dict(base_channels=8, channel_mults=[1, 2], depths=[1, 1])
GRID = (8, 8, 8)


def _inputs(b=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    state = torch.randn(b, 3, *GRID, generator=g)
    params = torch.randn(b, 2, generator=g)
    geometry = torch.ones(b, 1, *GRID)
    return state, params, geometry


def test_state_dict_keys_identical_at_zero_extra():
    torch.manual_seed(0)
    baseline = UNetConvNeXt(3, 2, **ARCH)
    torch.manual_seed(0)
    widened = UNetConvNeXt(3, 2, extra_in_channels=0, **ARCH)
    assert set(baseline.state_dict().keys()) == set(widened.state_dict().keys())
    # stem in-channels unchanged
    assert baseline.stem.weight.shape == widened.stem.weight.shape


def test_forward_identical_at_zero_extra():
    torch.manual_seed(0)
    baseline = UNetConvNeXt(3, 2, **ARCH).eval()
    torch.manual_seed(0)
    widened = UNetConvNeXt(3, 2, extra_in_channels=0, **ARCH).eval()
    state, params, geometry = _inputs()
    with torch.no_grad():
        a = baseline(state, params, geometry)
        b = widened(state, params, geometry, extra=None)
    assert torch.allclose(a, b, atol=0.0)


def test_extra_channels_run():
    extra_c = 4
    model = UNetConvNeXt(3, 2, extra_in_channels=extra_c, **ARCH).eval()
    state, params, geometry = _inputs()
    extra = torch.randn(1, extra_c, *GRID)
    out = model(state, params, geometry, extra=extra)
    assert out.shape == state.shape
    # stem widened by exactly extra_c
    assert model.stem.weight.shape[1] == 3 + 1 + extra_c


def test_wrong_extra_channel_count_raises():
    model = UNetConvNeXt(3, 2, extra_in_channels=4, **ARCH).eval()
    state, params, geometry = _inputs()
    with pytest.raises(ValueError):
        model(state, params, geometry, extra=torch.randn(1, 3, *GRID))


def test_extra_required_when_widened():
    model = UNetConvNeXt(3, 2, extra_in_channels=4, **ARCH).eval()
    state, params, geometry = _inputs()
    with pytest.raises(ValueError):
        model(state, params, geometry, extra=None)


def test_extra_forbidden_when_not_widened():
    model = UNetConvNeXt(3, 2, extra_in_channels=0, **ARCH).eval()
    state, params, geometry = _inputs()
    with pytest.raises(ValueError):
        model(state, params, geometry, extra=torch.randn(1, 1, *GRID))


def test_legacy_target_checkpoint_round_trip(tmp_path: Path) -> None:
    eval_common = load_script("scripts/utils/eval_common.py")
    torch.manual_seed(0)
    model = UNetConvNeXt(3, 2, **ARCH).eval()
    state, params, geometry = _inputs()
    with torch.no_grad():
        expected = model(state, params, geometry)

    model_dir = tmp_path / "unet_legacy"
    model_dir.mkdir()
    torch.save(model.state_dict(), model_dir / "weights.pt")
    OmegaConf.save(
        {
            "architecture": {
                "_target_": "neural_surrogates.UNetConvNeXt",
                **ARCH,
            },
            "dataset": {
                "state_vars": ["u", "v", "w"],
                "param_vars": ["inflow_angle", "velocity_magnitude"],
            },
        },
        model_dir / "config.yaml",
    )

    loaded, _ = eval_common.load_model(model_dir, torch.device("cpu"))
    assert isinstance(loaded, UNetConvNeXt)
    with torch.no_grad():
        actual = loaded(state, params, geometry)
    assert torch.allclose(actual, expected, atol=1e-6)
