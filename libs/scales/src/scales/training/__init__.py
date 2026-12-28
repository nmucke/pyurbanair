"""SCALES trainers.

All trainers share :class:`BaseTraining`, which holds the architecture-agnostic
machinery (LR scheduling, mixed precision, ``torch.compile``, pushforward
curriculum, gradient clipping, checkpoint/resume and metrics logging). The
concrete trainers differ only in how a batch becomes a loss:

* :class:`Trainer` -- generic full-grid masked element-wise loss.
* :class:`AutoencoderTrainer` -- snapshot (V)AE reconstruction + KL loss (no
  rollout / pushforward), for SCALES autoencoder pre-training.
* :class:`LatentFlowMatchingTrainer` -- conditional flow-matching MSE in a
  frozen AE's latent space (generative spin-up); deterministic,
  separately-seeded validation.
"""

from scales.training.autoencoder import AutoencoderTrainer
from scales.training.base import BaseTraining
from scales.training.flow_matching import LatentFlowMatchingTrainer
from scales.training.stepper import Trainer

__all__ = [
    "BaseTraining",
    "Trainer",
    "AutoencoderTrainer",
    "LatentFlowMatchingTrainer",
]
