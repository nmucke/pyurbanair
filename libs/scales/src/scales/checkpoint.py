"""Checkpoint configuration migration helpers for legacy ``neural_surrogates`` runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import DictConfig, ListConfig, OmegaConf

# Explicit target rewrites for renamed/moved classes and functions.
# Unlisted ``neural_surrogates.*`` targets fall back to replacing the package
# prefix with ``scales.``.
LEGACY_TARGET_MAP: dict[str, str] = {
    "neural_surrogates.TadpoleAE": "scales.Autoencoder",
    "neural_surrogates.architectures.tadpole_ae.TadpoleAE": "scales.Autoencoder",
    "neural_surrogates.TadpoleTimeStepper": "scales.TimeStepper",
    "neural_surrogates.architectures.tadpole_stepper.TadpoleTimeStepper": "scales.TimeStepper",
    "neural_surrogates.TadpoleLatentGenerator": "scales.SpinupGenerator",
    "neural_surrogates.architectures.tadpole_latent_flow.TadpoleLatentGenerator": "scales.SpinupGenerator",
    "neural_surrogates.architectures.tadpole_latent_flow.LatentEncoding": "scales.architectures.spinup_generator.LatentEncoding",
    "neural_surrogates.architectures.latent_velocity_adaln.AdaLNVelocityNet": "scales.architectures.velocity_net.AdaLNVelocityNet",
    "neural_surrogates.architectures.latent_velocity_adaln.AdaLNBottleneckVelocityNet": "scales.architectures.velocity_net.AdaLNBottleneckVelocityNet",
    "neural_surrogates.architectures.tadpole_geometry_branch.GeometryBranch": "scales.architectures.geometry_branch.GeometryBranch",
    "neural_surrogates.architectures.tadpole_skip_mixing.SkipMixing": "scales.architectures.skip_mixing.SkipMixing",
    "neural_surrogates.architectures.tadpole_stepper.LatentTransformer": "scales.architectures.time_stepper.LatentTransformer",
    "neural_surrogates.NeuralSurrogateForwardModel": "scales.ScalesForwardModel",
    "neural_surrogates.forward_model.NeuralSurrogateForwardModel": "scales.ScalesForwardModel",
    "neural_surrogates.NeuralSurrogateEnsembleForwardModel": "scales.ScalesEnsembleForwardModel",
    "neural_surrogates.ensemble_forward_model.NeuralSurrogateEnsembleForwardModel": "scales.ScalesEnsembleForwardModel",
    "neural_surrogates.P3D": "neural_surrogate_baselines.P3D",
    "neural_surrogates.architectures.p3d.P3D": "neural_surrogate_baselines.P3D",
    "neural_surrogates.UNetConvNeXt": "neural_surrogate_baselines.UNetConvNeXt",
    "neural_surrogates.architectures.unet_convnext.UNetConvNeXt": "neural_surrogate_baselines.UNetConvNeXt",
    "neural_surrogates.UPT": "neural_surrogate_baselines.UPT",
    "neural_surrogates.architectures.upt.UPT": "neural_surrogate_baselines.UPT",
    "neural_surrogates.TransitionDataset": "scales.TransitionDataset",
    "neural_surrogates.RolloutTransitionDataset": "scales.RolloutTransitionDataset",
    "neural_surrogates.SnapshotDataset": "scales.SnapshotDataset",
    "neural_surrogates.SnapshotHistoryDataset": "scales.SnapshotHistoryDataset",
    "neural_surrogates.LatentCacheDataset": "scales.LatentCacheDataset",
    "neural_surrogates.TrajectoryBatchSampler": "scales.TrajectoryBatchSampler",
    "neural_surrogates.Trainer": "scales.Trainer",
    "neural_surrogates.training.standard.Trainer": "scales.training.stepper.Trainer",
    "neural_surrogates.AutoencoderTrainer": "scales.AutoencoderTrainer",
    "neural_surrogates.LatentFlowMatchingTrainer": "scales.LatentFlowMatchingTrainer",
    "neural_surrogates.datasets.transition.transition_collate": "scales.datasets.transition.transition_collate",
    "neural_surrogates.snapshot_collate": "scales.snapshot_collate",
    "neural_surrogates.snapshot_history_collate": "scales.snapshot_history_collate",
}


def _rewrite_target(target: str) -> str:
    if target in LEGACY_TARGET_MAP:
        return LEGACY_TARGET_MAP[target]
    if target.startswith("neural_surrogates."):
        return "scales." + target.removeprefix("neural_surrogates.")
    return target


def _rewrite_targets(obj: Any) -> Any:
    if isinstance(obj, (DictConfig, ListConfig)):
        raw = OmegaConf.to_container(obj, resolve=False)
        return OmegaConf.create(_rewrite_targets(raw))
    if isinstance(obj, dict):
        return {
            k: (
                _rewrite_target(v)
                if k == "_target_" and isinstance(v, str)
                else _rewrite_targets(v)
            )
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_rewrite_targets(v) for v in obj]
    return obj


def migrate_checkpoint_config(
    cfg: DictConfig | dict[Any, Any],
) -> DictConfig | dict[Any, Any]:
    """Rewrite legacy ``neural_surrogates`` ``_target_`` strings in a config.

    Preserves OmegaConf interpolations (e.g. ``${dataset.sdf_features}``) by
    converting with ``resolve=False`` before rewriting. Leaves LoRA
    ``target_preset`` names untouched because ``scales.finetuning.targets``
    accepts legacy aliases directly. Returns the same container type as input.
    """
    if isinstance(cfg, DictConfig):
        raw = OmegaConf.to_container(cfg, resolve=False)
        migrated = OmegaConf.create(_rewrite_targets(raw))
        assert isinstance(migrated, DictConfig)
        return migrated
    result: dict[Any, Any] = _rewrite_targets(cfg)
    return result


def load_checkpoint_config(model_dir: str | Path) -> DictConfig:
    """Load ``<model_dir>/config.yaml`` and migrate any legacy ``_target_`` paths."""
    cfg_path = Path(model_dir) / "config.yaml"
    cfg = OmegaConf.load(cfg_path)
    if not isinstance(cfg, DictConfig):
        raise ValueError(f"{cfg_path} must hold a mapping, got {type(cfg).__name__}.")
    migrated = migrate_checkpoint_config(cfg)
    assert isinstance(migrated, DictConfig)
    return migrated
