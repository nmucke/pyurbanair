"""Autoencoder (VAE) pre-training loop for ``Autoencoder``.

:class:`AutoencoderTrainer` reuses :class:`BaseTraining`'s architecture-agnostic
machinery -- device/AMP/GradScaler, the warmup+cosine LR schedule, gradient
clipping, early stopping, checkpoint/resume, ``metrics.csv`` and best-weights
saving -- but replaces the rollout-shaped parts. There is no pushforward
curriculum (a snapshot AE has no time dimension) and no ``_final_loss`` rollout
hook; ``_forward`` is overridden to compute a single reconstruction + VAE loss on
a :class:`~scales.datasets.snapshot.SnapshotDataset` batch:

    loss = masked_mse(state_recon, state)
         + geometry_recon_weight * mse(geometry_recon, geometry_block)
         + kl_weight * kl_elem.mean()

* the state reconstruction MSE is restricted to fluid cells (``mask_loss``), the
  same convention as :class:`~scales.training.Trainer` -- obstacle
  cells carry no signal;
* the geometry/SDF channels (present only when the model encodes geometry) get
  their own small weight so the total loss stays dominated by state
  reconstruction. In **geometry-branch** mode (``Autoencoder(geometry_branch=...)``)
  there are no geometry channels at all -- geometry conditions the
  encoder/decoder instead of being reconstructed -- so that term is identically
  zero and the objective degenerates to masked state recon + KL, no config
  change needed;
* ``kl_weight`` (beta) defaults tiny (latent-diffusion convention); ``kl_weight=0``
  with ``latent_type="mode"`` degrades gracefully to a plain deterministic
  autoencoder.

The per-term breakdown is exposed via ``_aux_terms`` so it lands in
``metrics.csv``.
"""

from __future__ import annotations

from typing import Any

import torch
from scales.training.base import BaseTraining


class AutoencoderTrainer(BaseTraining):
    def __init__(
        self,
        *args: Any,
        kl_weight: float = 1.0e-6,
        geometry_recon_weight: float = 0.1,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.kl_weight = float(kl_weight)
        self.geometry_recon_weight = float(geometry_recon_weight)
        self._n_state_channels = int(self._eager_model.n_state_channels)
        self._encode_geometry = bool(
            getattr(self._eager_model, "encode_geometry", False)
        )

    def _prepare_ae_batch(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """``(state, geometry, features)`` for one snapshot batch -- delegates to
        the shared :meth:`BaseTraining._prepare_snapshot_batch` (device upload,
        cached shared-geometry broadcast, per-sample crop branch). Kept under
        its historical name for the tests and subclasses that call it."""
        return self._prepare_snapshot_batch(batch)

    def _validate(self) -> float:
        """Score validation with a *deterministic* latent.

        Under ``latent_type="sample"`` the (V)AE draws a fresh latent each
        forward, so the validation loss -- and thus best-weights selection and
        early stopping (``patience``) -- would ride on sampling noise. Switch the
        wrapped autoencoder to ``"mode"`` (the latent mean) for the duration of
        validation and restore the training setting afterwards. ``try/finally``
        guarantees the restore even if a validation batch raises."""
        ae = getattr(self._eager_model, "ae", None)
        if ae is None or not hasattr(ae, "latent_type"):
            return float(super()._validate())
        saved = ae.latent_type
        ae.latent_type = "mode"
        try:
            return float(super()._validate())
        finally:
            ae.latent_type = saved

    def _forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        state, geometry, features = self._prepare_ae_batch(batch)
        with self._autocast():
            recon, target, kl_elem = self.model(
                state,
                geometry,
                features,
                return_kl_element=True,
                working_space=True,
            )
            return self._loss(recon, target, geometry, kl_elem)

    def _loss(
        self,
        recon: torch.Tensor,
        target: torch.Tensor,
        geometry: torch.Tensor,
        kl_elem: torch.Tensor,
    ) -> torch.Tensor:
        """Masked state recon + weighted geometry recon + KL (working space)."""
        c = self._n_state_channels
        state_recon = recon[:, :c]
        state_target = target[:, :c]
        # (B, 1, *grid) fluid mask, broadcast over channels. Multiplicative
        # masking (not boolean indexing) handles a per-sample mask uniformly.
        mask = geometry.unsqueeze(1).to(dtype=recon.dtype)
        if self.mask_loss:
            sq = (state_recon - state_target) ** 2
            denom = mask.sum().clamp_min(1.0) * c
            state_loss = (sq * mask).sum() / denom
        else:
            state_loss = self.loss_fn(state_recon, state_target)

        geom_loss = torch.zeros((), device=recon.device, dtype=recon.dtype)
        if self._encode_geometry and recon.shape[1] > c:
            geom_loss = self.loss_fn(recon[:, c:], target[:, c:])

        kl_loss = kl_elem.mean()
        total = (
            state_loss
            + self.geometry_recon_weight * geom_loss
            + self.kl_weight * kl_loss
        )
        # Detached per-term breakdown for metrics.csv (synced once at epoch end).
        self._aux_terms = {
            "recon": state_loss.detach(),
            "geom": geom_loss.detach(),
            "kl": kl_loss.detach(),
        }
        return total
