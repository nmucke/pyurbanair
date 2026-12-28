"""SCALES: urban-flow autoencoder, latent time-stepper, and generative spin-up."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from scales import architectures
from scales.architectures import (
    Autoencoder,
    GeometryBranch,
    LatentEncoding,
    LatentTransformer,
    SkipMixing,
    SpinupGenerator,
    TimeStepper,
)
from scales.checkpoint import load_checkpoint_config, migrate_checkpoint_config
from scales.datasets import (
    LatentCacheDataset,
    RolloutTransitionDataset,
    SnapshotDataset,
    SnapshotHistoryDataset,
    TrajectoryBatchSampler,
    TransitionDataset,
    load_latent_stats,
    prepare_latent_cache,
    snapshot_collate,
    snapshot_history_collate,
)
from scales.ensemble_forward_model import ScalesEnsembleForwardModel
from scales.forward_model import ScalesForwardModel
from scales.generative_spinup import GenerativeSpinup
from scales.inlet_turbulence import InletTurbulence
from scales.periodic import make_periodic_y
from scales.sdf import n_sdf_feature_channels, normalize_sdf_mode, sdf_features
from scales.training import (
    AutoencoderTrainer,
    BaseTraining,
    LatentFlowMatchingTrainer,
    Trainer,
)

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
    "architectures",
    "TransitionDataset",
    "RolloutTransitionDataset",
    "TrajectoryBatchSampler",
    "SnapshotDataset",
    "snapshot_collate",
    "SnapshotHistoryDataset",
    "snapshot_history_collate",
    "LatentCacheDataset",
    "prepare_latent_cache",
    "load_latent_stats",
    "BaseTraining",
    "Trainer",
    "AutoencoderTrainer",
    "LatentFlowMatchingTrainer",
    "ScalesForwardModel",
    "ScalesEnsembleForwardModel",
    "GenerativeSpinup",
    "InletTurbulence",
    "make_periodic_y",
    "sdf_features",
    "n_sdf_feature_channels",
    "normalize_sdf_mode",
    "migrate_checkpoint_config",
    "load_checkpoint_config",
]


def __getattr__(name: str) -> Any:
    if name in ("AdaLNVelocityNet", "AdaLNBottleneckVelocityNet"):
        from scales.architectures import velocity_net

        return getattr(velocity_net, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
