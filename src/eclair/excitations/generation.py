"""Generation of all spin-conserving UCCSD excitations."""

from __future__ import annotations

from itertools import combinations
from numbers import Integral

from .excitation import Excitation


def _validated_system_size(
    num_spatial_orbitals: int,
    num_electrons: tuple[int, int],
) -> tuple[int, tuple[int, int]]:
    if isinstance(num_spatial_orbitals, bool) or not isinstance(
        num_spatial_orbitals, Integral
    ):
        raise TypeError("num_spatial_orbitals must be a positive integer.")
    num_spatial_orbitals = int(num_spatial_orbitals)
    if num_spatial_orbitals <= 0:
        raise ValueError("num_spatial_orbitals must be positive.")

    if not isinstance(num_electrons, tuple) or len(num_electrons) != 2:
        raise TypeError("num_electrons must be a tuple (n_alpha, n_beta).")
    validated: list[int] = []
    for name, count in zip(("n_alpha", "n_beta"), num_electrons, strict=True):
        if isinstance(count, bool) or not isinstance(count, Integral):
            raise TypeError(f"{name} must be an integer.")
        count = int(count)
        if not 0 <= count <= num_spatial_orbitals:
            raise ValueError(
                f"{name} must be between 0 and {num_spatial_orbitals}; got {count}."
            )
        validated.append(count)
    return num_spatial_orbitals, (validated[0], validated[1])


def generate_uccsd_excitations(
    num_spatial_orbitals: int,
    num_electrons: tuple[int, int],
) -> tuple[Excitation, ...]:
    """Generate the complete spin-conserving UCCSD excitation set.

    The returned base order is ``alpha single``, ``beta single``,
    ``alpha-alpha double``, ``alpha-beta double``, ``beta-beta double``.
    Use :func:`eclair.excitations.order_excitations` to apply another supported
    ordering without changing the excitation set.
    """

    size, (num_alpha, num_beta) = _validated_system_size(
        num_spatial_orbitals,
        num_electrons,
    )
    occupied_alpha = tuple(range(num_alpha))
    virtual_alpha = tuple(range(num_alpha, size))
    occupied_beta = tuple(size + index for index in range(num_beta))
    virtual_beta = tuple(size + index for index in range(num_beta, size))

    alpha_singles = tuple(
        Excitation((occupied,), (virtual,), size)
        for occupied in occupied_alpha
        for virtual in virtual_alpha
    )
    beta_singles = tuple(
        Excitation((occupied,), (virtual,), size)
        for occupied in occupied_beta
        for virtual in virtual_beta
    )
    alpha_alpha_doubles = tuple(
        Excitation(occupied, virtual, size)
        for occupied in combinations(occupied_alpha, 2)
        for virtual in combinations(virtual_alpha, 2)
    )
    alpha_beta_doubles = tuple(
        Excitation(
            (occupied_alpha_index, occupied_beta_index),
            (virtual_alpha_index, virtual_beta_index),
            size,
        )
        for occupied_alpha_index in occupied_alpha
        for occupied_beta_index in occupied_beta
        for virtual_alpha_index in virtual_alpha
        for virtual_beta_index in virtual_beta
    )
    beta_beta_doubles = tuple(
        Excitation(occupied, virtual, size)
        for occupied in combinations(occupied_beta, 2)
        for virtual in combinations(virtual_beta, 2)
    )

    return (
        alpha_singles
        + beta_singles
        + alpha_alpha_doubles
        + alpha_beta_doubles
        + beta_beta_doubles
    )
