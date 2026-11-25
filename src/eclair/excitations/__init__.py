"""Spin-conserving UCCSD excitation generation and ordering."""

from .excitation import (
    Excitation,
    ExcitationKind,
    PairClassification,
    SpinClassification,
)
from .generation import generate_uccsd_excitations
from .ordering import (
    SUPPORTED_EXCITATION_ORDERINGS,
    ExcitationOrdering,
    order_excitations,
)

__all__ = [
    "SUPPORTED_EXCITATION_ORDERINGS",
    "Excitation",
    "ExcitationKind",
    "ExcitationOrdering",
    "PairClassification",
    "SpinClassification",
    "generate_uccsd_excitations",
    "order_excitations",
]
