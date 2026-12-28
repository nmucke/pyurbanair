"""Re-implemented published and non-SCALES urban-flow surrogates, trained and
evaluated with the scales infrastructure for comparison with our steppers.

See docs/neural_surrogate_baselines.md.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from neural_surrogate_baselines.local_fno import LocalFNOStepper, LocalFNOTrainer
from neural_surrogate_baselines.p3d import P3D
from neural_surrogate_baselines.ssrolling import RolloutTrainer, SSRollingUrbanNet
from neural_surrogate_baselines.unet_convnext import UNetConvNeXt
from scales.datasets.transition import RolloutTransitionDataset

if TYPE_CHECKING:
    from neural_surrogate_baselines.upt import UPT

__all__ = [
    "LocalFNOStepper",
    "LocalFNOTrainer",
    "P3D",
    "RolloutTrainer",
    "RolloutTransitionDataset",
    "SSRollingUrbanNet",
    "UNetConvNeXt",
    "UPT",
]


def __getattr__(name: str) -> Any:
    if name == "UPT":
        from neural_surrogate_baselines.upt import UPT

        return UPT
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
