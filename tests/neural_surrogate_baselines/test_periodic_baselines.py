"""Periodicity checks (``make_periodic_y``) for baseline architectures."""

# The isolated pre-commit mypy environment does not include pytest typings.
# mypy: disallow-untyped-decorators=false

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    import torch

torch = pytest.importorskip("torch")

from neural_surrogate_baselines import P3D, UNetConvNeXt
from scales import make_periodic_y, sdf_features
from torch import nn


def _rel_roll_error(f: Any, x: torch.Tensor, shift: int, dim: int = -2) -> float:
    """Relative error of f(roll(x)) against roll(f(x))."""
    with torch.no_grad():
        a = f(x).roll(shift, dim)
        b = f(x.roll(shift, dim))
    return float((a - b).norm() / a.norm())


def _mask(nz: int = 8, ny: int = 32, nx: int = 16) -> torch.Tensor:
    """Fluid mask with solid ground and a building at the y = 0 edge."""
    m = torch.ones(nz, ny, nx)
    m[0] = 0
    m[:4, :3, 5:9] = 0
    m[:6, 12:18, 2:6] = 0
    return m


class _TinyConv(nn.Module):
    """Minimal Conv3d baseline stub for periodicity checks."""

    def __init__(self, n_state_channels: int = 2) -> None:
        super().__init__()
        self.conv = nn.Conv3d(n_state_channels + 1, n_state_channels, 3, padding=1)

    def forward(
        self, state: torch.Tensor, params: torch.Tensor, geometry: torch.Tensor
    ) -> torch.Tensor:
        del params
        return self.conv(torch.cat([state, geometry.unsqueeze(1)], dim=1))


def test_unet_equivariant() -> None:
    torch.manual_seed(0)
    unet = UNetConvNeXt(
        2, 2, base_channels=4, channel_mults=[1, 2], depths=[1, 1]
    ).eval()
    state, params = torch.randn(1, 2, 8, 32, 16), torch.randn(1, 2)
    mask = torch.ones(1, 8, 32, 16)

    def f(x: torch.Tensor) -> torch.Tensor:
        return unet(x, params, mask)

    assert _rel_roll_error(f, state, 8) > 1e-2
    make_periodic_y(unet)
    assert _rel_roll_error(f, state, 8) < 1e-5


def test_tiny_conv_and_p3d_equivariant() -> None:
    pytest.importorskip("p3d_surrogate")
    torch.manual_seed(0)
    nz, ny, nx = 16, 32, 16
    mask = _mask(nz, ny, nx)
    params = torch.randn(1, 2)
    state = torch.randn(1, 2, nz, ny, nx)
    p3d = P3D(
        n_state_channels=2,
        n_params=2,
        size="S",
        window_size=2,
        partition_size=1,
        sdf_features="both",
    ).eval()
    for model in (_TinyConv(n_state_channels=2).eval(), p3d):

        def f(x: torch.Tensor, model: nn.Module = model) -> torch.Tensor:
            s = x[:, :2]
            return model(s, params, x[:, 2])  # geometry rides in channel 2

        x = torch.cat([state, mask[None, None]], dim=1)
        assert _rel_roll_error(f, x, 8) > 1e-2
        with torch.no_grad():
            model(state, params, mask[None])  # fills P3D's SDF cache
        make_periodic_y(model)
        assert _rel_roll_error(f, x, 8) < 1e-5
    # P3D now computes the periodic features.
    torch.testing.assert_close(
        p3d._sdf_features_for(mask[None])[0],
        sdf_features(mask, clamp_cells=p3d.sdf_clamp_cells, periodic_y=True),
    )


def test_upt_periodic_y_rejected() -> None:
    pytest.importorskip("kappamodules")
    from neural_surrogate_baselines import UPT

    upt = UPT(
        n_state_channels=2,
        n_params=2,
        dim=32,
        num_latent_tokens=8,
        num_supernodes=8,
        gnn_dim=16,
        enc_depth=1,
        approx_depth=1,
        dec_depth=1,
        num_heads=2,
        radius=2.5,
        max_degree=8,
    )
    assert hasattr(upt, "_periodic_y_unsupported_reason")
    with pytest.raises(ValueError, match="point clouds"):
        make_periodic_y(upt)
