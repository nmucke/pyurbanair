"""History conditioning guard on ``TimeStepper``.

``TimeStepper`` accepts ``num_history_steps`` (so Hydra instantiation never
fails) with ``H = 1`` and rejects ``H > 1``. Baseline architecture history
tests live in ``tests/neural_surrogate_baselines/test_architecture_history.py``.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

N_STATE = 3
N_PARAMS = 2


def test_time_stepper_accepts_h1_and_rejects_more() -> None:
    pytest.importorskip("diffusers")
    pytest.importorskip("timm")
    pytest.importorskip("einops")
    from scales import TimeStepper

    def _build(history: int) -> TimeStepper:
        return TimeStepper(
            n_state_channels=N_STATE,
            n_params=N_PARAMS,
            size="S",
            pretrained_ae_dir=None,
            skip_pretrained_load=True,
            encoder_crop_size=16,
            sdf_clamp_cells=8,
            num_history_steps=history,
        )

    # H > 1 must fail BEFORE the (slow) DFT build.
    with pytest.raises(NotImplementedError, match="num_history_steps"):
        _build(2)
    model = _build(1)
    assert model.num_history_steps == 1
    assert model.n_input_state_channels == N_STATE
