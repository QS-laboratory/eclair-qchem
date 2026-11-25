"""Immutable representation of one spin-conserving fermionic excitation."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Literal


ExcitationKind = Literal["single", "double"]
SpinClassification = Literal[
    "alpha",
    "beta",
    "alpha_alpha",
    "alpha_beta",
    "beta_beta",
]
PairClassification = Literal["spatial_pair", "non_pair"]


def _validated_indices(values: tuple[int, ...], *, name: str) -> tuple[int, ...]:
    try:
        indices = tuple(values)
    except TypeError as error:
        raise TypeError(
            f"{name} must be an iterable of spin-orbital indices."
        ) from error

    result: list[int] = []
    for index in indices:
        if isinstance(index, bool) or not isinstance(index, Integral):
            raise TypeError(
                f"Every {name} index must be an integer; "
                f"got {type(index).__name__}."
            )
        result.append(int(index))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class Excitation:
    r"""A canonical single or double spin-orbital excitation.

    ``occupied=(i, j)`` and ``virtual=(a, b)`` represent

    .. math:: A_{ij}^{ab}=a_a^\dagger a_b^\dagger a_j a_i.

    Spin-orbital indices use the ECLAIR ordering: all alpha spatial orbitals,
    followed by all beta spatial orbitals. Same-spin tuples are ascending.
    Opposite-spin doubles always place the alpha index before the beta index.
    These canonical rules prevent duplicate representations with hidden sign
    changes.
    """

    occupied: tuple[int, ...]
    virtual: tuple[int, ...]
    num_spatial_orbitals: int

    def __post_init__(self) -> None:
        if isinstance(self.num_spatial_orbitals, bool) or not isinstance(
            self.num_spatial_orbitals, Integral
        ):
            raise TypeError("num_spatial_orbitals must be a positive integer.")
        num_spatial_orbitals = int(self.num_spatial_orbitals)
        if num_spatial_orbitals <= 0:
            raise ValueError("num_spatial_orbitals must be positive.")

        occupied = _validated_indices(self.occupied, name="occupied")
        virtual = _validated_indices(self.virtual, name="virtual")
        if len(occupied) != len(virtual) or len(occupied) not in (1, 2):
            raise ValueError(
                "occupied and virtual must have the same rank of one or two."
            )
        if len(set(occupied)) != len(occupied):
            raise ValueError("occupied indices must be unique.")
        if len(set(virtual)) != len(virtual):
            raise ValueError("virtual indices must be unique.")
        if set(occupied) & set(virtual):
            raise ValueError("occupied and virtual indices must be disjoint.")

        num_spin_orbitals = 2 * num_spatial_orbitals
        for index in (*occupied, *virtual):
            if not 0 <= index < num_spin_orbitals:
                raise ValueError(
                    "Every excitation index must be in the spin-orbital range "
                    f"[0, {num_spin_orbitals}); got {index}."
                )

        occupied_spins = tuple(
            "alpha" if index < num_spatial_orbitals else "beta"
            for index in occupied
        )
        virtual_spins = tuple(
            "alpha" if index < num_spatial_orbitals else "beta"
            for index in virtual
        )
        if occupied_spins != virtual_spins:
            raise ValueError(
                "Excitations must conserve spin for each canonical index pair."
            )

        if len(occupied) == 2:
            if occupied_spins == ("beta", "alpha"):
                raise ValueError(
                    "Opposite-spin doubles must place alpha before beta."
                )
            if occupied_spins[0] == occupied_spins[1]:
                if occupied != tuple(sorted(occupied)):
                    raise ValueError(
                        "Same-spin occupied indices must be in ascending order."
                    )
                if virtual != tuple(sorted(virtual)):
                    raise ValueError(
                        "Same-spin virtual indices must be in ascending order."
                    )

        object.__setattr__(self, "occupied", occupied)
        object.__setattr__(self, "virtual", virtual)
        object.__setattr__(self, "num_spatial_orbitals", num_spatial_orbitals)

    @property
    def rank(self) -> int:
        """Excitation rank, either one or two."""

        return len(self.occupied)

    @property
    def kind(self) -> ExcitationKind:
        """Human-readable excitation rank."""

        return "single" if self.rank == 1 else "double"

    @property
    def spin_classification(self) -> SpinClassification:
        """Spin block containing this excitation."""

        spins = tuple(
            "alpha" if index < self.num_spatial_orbitals else "beta"
            for index in self.occupied
        )
        if spins == ("alpha",):
            return "alpha"
        if spins == ("beta",):
            return "beta"
        if spins == ("alpha", "alpha"):
            return "alpha_alpha"
        if spins == ("alpha", "beta"):
            return "alpha_beta"
        return "beta_beta"

    @property
    def spatial_pairs(self) -> tuple[tuple[int, int], ...]:
        """Return ``(virtual spatial, occupied spatial)`` pairs."""

        size = self.num_spatial_orbitals
        return tuple(
            (virtual % size, occupied % size)
            for occupied, virtual in zip(self.occupied, self.virtual, strict=True)
        )

    @property
    def pair_classification(self) -> PairClassification | None:
        """Classify a double as a spatial-pair or non-pair excitation."""

        if self.rank == 1:
            return None
        first, second = self.spatial_pairs
        return "spatial_pair" if first == second else "non_pair"

    @property
    def creation_indices(self) -> tuple[int, ...]:
        """Creation-operator indices in the canonical operator product."""

        return self.virtual

    @property
    def annihilation_indices(self) -> tuple[int, ...]:
        """Annihilation indices in left-to-right operator order."""

        return tuple(reversed(self.occupied))

    @property
    def fermionic_label(self) -> str:
        """Qiskit Nature label for the excitation operator ``A``."""

        creation = " ".join(f"+_{index}" for index in self.creation_indices)
        annihilation = " ".join(
            f"-_{index}" for index in self.annihilation_indices
        )
        return f"{creation} {annihilation}"

    @property
    def excitation_id(self) -> str:
        """Stable identifier independent of the selected list ordering."""

        occupied = "_".join(str(index) for index in self.occupied)
        virtual = "_".join(str(index) for index in self.virtual)
        return (
            f"{self.kind}_{self.spin_classification}"
            f"__occ_{occupied}__vir_{virtual}"
        )
