"""SCALES model architectures."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from scales.architectures.autoencoder import Autoencoder
from scales.architectures.geometry_branch import GeometryBranch
from scales.architectures.skip_mixing import SkipMixing
from scales.architectures.spinup_generator import LatentEncoding, SpinupGenerator
from scales.architectures.time_stepper import LatentTransformer, TimeStepper

if TYPE_CHECKING:
    from scales.architectures.velocity_net import (
        AdaLNBottleneckVelocityNet,
        AdaLNVelocityNet,
    )

__all__ = [
    "Autoencoder",
    "TimeStepper",
    "LatentTransformer",
    "SpinupGenerator",
    "LatentEncoding",
    "GeometryBranch",
    "SkipMixing",
    "AdaLNVelocityNet",
    "AdaLNBottleneckVelocityNet",
]


def __getattr__(name: str) -> Any:
    if name in ("AdaLNVelocityNet", "AdaLNBottleneckVelocityNet"):
        from scales.architectures import velocity_net

        return getattr(velocity_net, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
