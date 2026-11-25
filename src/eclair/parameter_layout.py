"""Explicit mapping between excitations, Qiskit parameters, and vectors."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from qiskit.circuit import Parameter

from .excitations import Excitation


ParameterImplementation = Literal["polar", "trotter"]
ParameterSemantic = Literal[
    "phase",
    "magnitude",
    "imaginary_part",
    "real_part",
]

SUPPORTED_PARAMETER_IMPLEMENTATIONS: tuple[ParameterImplementation, ...] = (
    "polar",
    "trotter",
)

_SEMANTICS: Mapping[
    ParameterImplementation,
    tuple[ParameterSemantic, ParameterSemantic],
] = {
    "polar": ("phase", "magnitude"),
    "trotter": ("imaginary_part", "real_part"),
}


@dataclass(frozen=True, slots=True)
class ParameterMetadata:
    """Human-readable description of one vector element."""

    vector_index: int
    name: str
    semantic: ParameterSemantic
    excitation_index: int
    excitation_id: str
    occupied: tuple[int, ...]
    virtual: tuple[int, ...]


def _real_parameter_vector(
    values: ArrayLike,
    *,
    expected_size: int,
) -> NDArray[np.float64]:
    raw = np.asarray(values)
    if not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw):
        raise TypeError("parameters must be a vector of real numeric values.")
    if raw.ndim != 1:
        raise ValueError(
            f"parameters must be one-dimensional; got shape={raw.shape}."
        )
    if raw.size != expected_size:
        raise ValueError(
            f"Expected {expected_size} parameters; got {raw.size}."
        )
    parameters = np.array(raw, dtype=float, copy=True)
    if not np.all(np.isfinite(parameters)):
        raise ValueError("parameters must contain only finite values.")
    parameters.setflags(write=False)
    return parameters


def _non_negative_tolerance(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("zero_tolerance must be a non-negative real number.")
    tolerance = float(value)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("zero_tolerance must be finite and non-negative.")
    return tolerance


class ParameterLayout:
    """Own the only authoritative parameter order for an ansatz.

    Every excitation receives two consecutive vector elements. For ``polar``
    they are ``(phase, magnitude)``. For ``trotter`` they are
    ``(imaginary_part, real_part)``. The explicit :attr:`parameters` sequence,
    rather than ``circuit.parameters``, must be used when binding a vector.
    """

    __slots__ = (
        "_excitation_slices",
        "_excitations",
        "_implementation",
        "_metadata",
        "_parameters",
    )

    def __init__(
        self,
        excitations: Iterable[Excitation],
        *,
        implementation: ParameterImplementation = "polar",
    ) -> None:
        if implementation not in SUPPORTED_PARAMETER_IMPLEMENTATIONS:
            raise ValueError(
                f"Unsupported implementation {implementation!r}; expected one of "
                f"{SUPPORTED_PARAMETER_IMPLEMENTATIONS}."
            )
        try:
            excitation_sequence = tuple(excitations)
        except TypeError as error:
            raise TypeError(
                "excitations must be an iterable of Excitation objects."
            ) from error
        if not all(
            isinstance(excitation, Excitation)
            for excitation in excitation_sequence
        ):
            raise TypeError("Every item must be an Excitation instance.")
        if len(set(excitation_sequence)) != len(excitation_sequence):
            raise ValueError("excitations must not contain duplicates.")
        if excitation_sequence:
            system_sizes = {
                excitation.num_spatial_orbitals
                for excitation in excitation_sequence
            }
            if len(system_sizes) != 1:
                raise ValueError(
                    "All excitations must use the same number of spatial orbitals."
                )

        semantics = _SEMANTICS[implementation]
        parameters: list[Parameter] = []
        metadata: list[ParameterMetadata] = []
        excitation_slices: dict[str, slice] = {}
        for excitation_index, excitation in enumerate(excitation_sequence):
            start = len(parameters)
            if excitation.excitation_id in excitation_slices:
                raise ValueError(
                    f"Duplicate excitation ID: {excitation.excitation_id!r}."
                )
            excitation_slices[excitation.excitation_id] = slice(start, start + 2)
            for semantic in semantics:
                name = f"ucc_{excitation_index:04d}_{semantic}"
                parameter = Parameter(name)
                parameters.append(parameter)
                metadata.append(
                    ParameterMetadata(
                        vector_index=len(parameters) - 1,
                        name=name,
                        semantic=semantic,
                        excitation_index=excitation_index,
                        excitation_id=excitation.excitation_id,
                        occupied=excitation.occupied,
                        virtual=excitation.virtual,
                    )
                )

        self._implementation = implementation
        self._excitations = excitation_sequence
        self._parameters = tuple(parameters)
        self._metadata = tuple(metadata)
        self._excitation_slices = MappingProxyType(excitation_slices)

    @property
    def implementation(self) -> ParameterImplementation:
        """Complex-excitation implementation described by this layout."""

        return self._implementation

    @property
    def excitations(self) -> tuple[Excitation, ...]:
        """Excitations in circuit append order."""

        return self._excitations

    @property
    def parameters(self) -> tuple[Parameter, ...]:
        """Qiskit parameters in numerical vector order."""

        return self._parameters

    @property
    def metadata(self) -> tuple[ParameterMetadata, ...]:
        """Metadata entries in numerical vector order."""

        return self._metadata

    @property
    def excitation_slices(self) -> Mapping[str, slice]:
        """Read-only mapping from stable excitation ID to its two parameters."""

        return self._excitation_slices

    @property
    def num_excitations(self) -> int:
        """Number of independently parameterized excitations."""

        return len(self._excitations)

    @property
    def num_parameters(self) -> int:
        """Length of every numerical vector accepted by this layout."""

        return len(self._parameters)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Parameter names in explicit numerical vector order."""

        return tuple(parameter.name for parameter in self._parameters)

    def parameter_slice(self, excitation: Excitation | str) -> slice:
        """Return the two-element vector slice for an excitation or its ID."""

        excitation_id = (
            excitation.excitation_id
            if isinstance(excitation, Excitation)
            else excitation
        )
        if not isinstance(excitation_id, str):
            raise TypeError("excitation must be an Excitation or excitation ID.")
        try:
            return self._excitation_slices[excitation_id]
        except KeyError as error:
            raise KeyError(f"Unknown excitation ID: {excitation_id!r}.") from error

    def parameters_for_excitation(
        self,
        excitation: Excitation | str,
    ) -> tuple[Parameter, Parameter]:
        """Return the two Qiskit parameters in implementation-defined order."""

        parameter_slice = self.parameter_slice(excitation)
        first, second = self._parameters[parameter_slice]
        return first, second

    def validate_vector(self, values: ArrayLike) -> NDArray[np.float64]:
        """Return an owned, finite, read-only real parameter vector."""

        return _real_parameter_vector(values, expected_size=self.num_parameters)

    def parameter_bindings(self, values: ArrayLike) -> Mapping[Parameter, float]:
        """Map the explicit Qiskit parameter sequence to numerical values."""

        vector = self.validate_vector(values)
        return MappingProxyType(
            {
                parameter: float(value)
                for parameter, value in zip(self._parameters, vector, strict=True)
            }
        )

    def canonicalize(
        self,
        values: ArrayLike,
        *,
        zero_tolerance: float = 1.0e-12,
    ) -> NDArray[np.float64]:
        """Canonicalize a result vector without changing its physical state.

        Trotter vectors are returned unchanged. Polar phases are wrapped into
        ``[0, 2*pi)``. A negative signed magnitude is made positive while adding
        ``pi`` to its phase. When a magnitude is numerically zero, its physically
        undefined phase is set to zero for reproducible result objects.
        """

        tolerance = _non_negative_tolerance(zero_tolerance)
        canonical = np.array(self.validate_vector(values), copy=True)
        if self._implementation == "polar":
            for parameter_slice in self._excitation_slices.values():
                phase_index = parameter_slice.start
                magnitude_index = phase_index + 1
                phase = canonical[phase_index]
                magnitude = canonical[magnitude_index]
                if abs(magnitude) <= tolerance:
                    canonical[phase_index] = 0.0
                    canonical[magnitude_index] = 0.0
                    continue
                if magnitude < 0.0:
                    magnitude = -magnitude
                    phase += np.pi
                canonical[phase_index] = phase % (2.0 * np.pi)
                canonical[magnitude_index] = magnitude

        canonical.setflags(write=False)
        return canonical

    def complex_amplitudes(self, values: ArrayLike) -> NDArray[np.complex128]:
        """Convert each two-value slice to its complex amplitude ``tau``."""

        vector = self.validate_vector(values)
        amplitudes = np.empty(self.num_excitations, dtype=complex)
        for excitation_index, parameter_slice in enumerate(
            self._excitation_slices.values()
        ):
            first, second = vector[parameter_slice]
            if self._implementation == "polar":
                amplitudes[excitation_index] = second * np.exp(1.0j * first)
            else:
                amplitudes[excitation_index] = second + 1.0j * first
        amplitudes.setflags(write=False)
        return amplitudes
