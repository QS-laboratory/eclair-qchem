"""Deterministic ordering policies for a fixed excitation set."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from .excitation import Excitation


ExcitationOrdering = Literal["spin_blocks", "pair_partitioned"]
SUPPORTED_EXCITATION_ORDERINGS: tuple[ExcitationOrdering, ...] = (
    "spin_blocks",
    "pair_partitioned",
)


def _spin_block_key(excitation: Excitation) -> tuple[object, ...]:
    # αβ doubles → αα doubles → ββ doubles → α singles → β singles
    block_by_kind_and_spin = {
        ("single", "alpha"): 3,
        ("single", "beta"): 4,
        ("double", "alpha_alpha"): 1,
        ("double", "alpha_beta"): 0,
        ("double", "beta_beta"): 2,
    }
    block = block_by_kind_and_spin[
        (excitation.kind, excitation.spin_classification)
    ]
    return block, excitation.occupied, excitation.virtual


def _pair_partitioned_key(excitation: Excitation) -> tuple[object, ...]:
    if excitation.kind == "double":
        block = 0 if excitation.pair_classification == "non_pair" else 1
        a, b = excitation.virtual
        i, j = excitation.occupied
        return block, a, i, b, j

    a = excitation.virtual[0]
    i = excitation.occupied[0]
    return 2, a, i


def order_excitations(
    excitations: Iterable[Excitation],
    *,
    ordering: ExcitationOrdering = "spin_blocks",
) -> tuple[Excitation, ...]:
    """Order excitations without adding, dropping, or merging parameters.

    ``pair_partitioned`` follows Mizukami et al., Phys. Rev. Research 2,
    033421 (2020): non-pair doubles, spatial-pair doubles, then singles. The
    paper's lexicographic ``p s q r`` ordering maps to ``(a, i, b, j)`` under
    ECLAIR's ``A_ij^ab`` convention. Full spin-orbital indices are retained as
    tie-breakers, so no spin components or parameters are shared.
    """

    if ordering not in SUPPORTED_EXCITATION_ORDERINGS:
        raise ValueError(
            f"Unsupported excitation ordering {ordering!r}; expected one of "
            f"{SUPPORTED_EXCITATION_ORDERINGS}."
        )
    try:
        items = tuple(excitations)
    except TypeError as error:
        raise TypeError(
            "excitations must be an iterable of Excitation objects."
        ) from error
    if not all(isinstance(excitation, Excitation) for excitation in items):
        raise TypeError("Every item must be an Excitation instance.")
    if len(set(items)) != len(items):
        raise ValueError("The excitation collection must not contain duplicates.")

    key = _spin_block_key if ordering == "spin_blocks" else _pair_partitioned_key
    return tuple(sorted(items, key=key))
