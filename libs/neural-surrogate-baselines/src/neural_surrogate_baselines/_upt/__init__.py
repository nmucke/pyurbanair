"""Vendored UPT building blocks (pure-torch).

These modules are derived from upt-tutorial and KappaModules (MIT, Benedikt
Alkin); see ``LICENSE`` in this directory. They are private helpers for the
public :class:`neural_surrogate_baselines.upt.UPT` wrapper.
"""

from neural_surrogate_baselines._upt.approximator import Approximator
from neural_surrogate_baselines._upt.decoder import DecoderPerceiver
from neural_surrogate_baselines._upt.encoder import EncoderSupernodes
from neural_surrogate_baselines._upt.supernode_pooling import SupernodePooling

__all__ = [
    "Approximator",
    "DecoderPerceiver",
    "EncoderSupernodes",
    "SupernodePooling",
]
