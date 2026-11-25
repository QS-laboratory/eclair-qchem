"""Public result data models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _readonly_parameter_vector(values: ArrayLike) -> NDArray[np.float64]:
    raw = np.asarray(values)
    if not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw):
        raise TypeError("parameters must contain real numeric values.")
    if raw.ndim != 1:
        raise ValueError(
            f"parameters must be a one-dimensional vector; got shape={raw.shape}."
        )
    parameters = np.array(raw, dtype=float, copy=True)
    if not np.all(np.isfinite(parameters)):
        raise ValueError("parameters must contain only finite values.")
    parameters = np.array(parameters, dtype=float, copy=True)
    parameters.setflags(write=False)
    return parameters


def _validated_frozen_core_orbitals(
    values: Sequence[int],
) -> tuple[int, ...]:
    try:
        orbitals = tuple(values)
    except TypeError as error:
        raise TypeError(
            "frozen_core_orbitals must be a sequence of MO indices."
        ) from error

    validated: list[int] = []
    for orbital in orbitals:
        if isinstance(orbital, (bool, np.bool_)) or not isinstance(
            orbital, (int, np.integer)
        ):
            raise TypeError(
                "Every frozen-core orbital index must be an integer."
            )
        orbital = int(orbital)
        if orbital < 0:
            raise ValueError(
                "Every frozen-core orbital index must be non-negative."
            )
        validated.append(orbital)
    if len(set(validated)) != len(validated):
        raise ValueError(
            "frozen_core_orbitals must not contain duplicate indices."
        )
    return tuple(sorted(validated))


@dataclass(frozen=True, slots=True)
class HamiltonianResult:
    """Hamiltonian and active-space metadata produced by a problem."""

    qubit_hamiltonian: Any
    energy_offset: float
    num_spatial_orbitals: int
    num_electrons: tuple[int, int]
    active_orbitals: tuple[int, ...]
    fermionic_hamiltonian: Any | None = None


@dataclass(frozen=True, slots=True)
class ObservableResult:
    """One transformed observable and its frozen-core contribution."""

    name: str
    qubit_operator: Any
    core_offset: float


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    """Optimizer-independent result returned to the VQE solver."""

    objective_value: float
    parameters: ArrayLike
    success: bool
    message: str
    num_function_evaluations: int | None = None
    num_iterations: int | None = None
    history: Sequence[float] = ()

    def __post_init__(self) -> None:
        if isinstance(self.objective_value, (bool, np.bool_)) or not isinstance(
            self.objective_value, Real
        ):
            raise TypeError("objective_value must be a real number.")
        objective_value = float(self.objective_value)
        if not np.isfinite(objective_value):
            raise ValueError("objective_value must be finite.")
        if not isinstance(self.success, (bool, np.bool_)):
            raise TypeError("success must be boolean.")
        if not isinstance(self.message, str):
            raise TypeError("message must be a string.")
        for name in ("num_function_evaluations", "num_iterations"):
            count = getattr(self, name)
            if count is not None and (
                isinstance(count, (bool, np.bool_))
                or not isinstance(count, Integral)
                or count < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer or None.")
        history = tuple(float(value) for value in self.history)
        if not np.all(np.isfinite(history)):
            raise ValueError("history must contain only finite values.")
        object.__setattr__(self, "objective_value", objective_value)
        object.__setattr__(self, "success", bool(self.success))
        object.__setattr__(
            self,
            "parameters",
            _readonly_parameter_vector(self.parameters),
        )
        object.__setattr__(self, "history", history)


@dataclass(frozen=True, slots=True)
class VQEResult:
    """High-level VQE result exposed to users."""

    energy: float
    parameters: ArrayLike
    parameter_metadata: Sequence[Any] = ()
    observables: Mapping[str, float] = field(default_factory=dict)
    qubit_energy: float | None = None
    energy_offset: float = 0.0
    implementation: str = ""
    excitation_ordering: str = ""
    optimizer: str = ""
    success: bool = True
    message: str = ""
    num_function_evaluations: int | None = None
    num_iterations: int | None = None
    optimization_history: Sequence[float] = ()
    frozen_core_orbitals: Sequence[int] = ()

    def __post_init__(self) -> None:
        for name in ("energy", "energy_offset"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real number.")
            value = float(value)
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite.")
            object.__setattr__(self, name, value)
        if self.qubit_energy is not None:
            if isinstance(self.qubit_energy, (bool, np.bool_)) or not isinstance(
                self.qubit_energy, Real
            ):
                raise TypeError("qubit_energy must be a real number or None.")
            qubit_energy = float(self.qubit_energy)
            if not np.isfinite(qubit_energy):
                raise ValueError("qubit_energy must be finite.")
            object.__setattr__(self, "qubit_energy", qubit_energy)
        if not isinstance(self.success, (bool, np.bool_)):
            raise TypeError("success must be boolean.")
        if not isinstance(self.message, str):
            raise TypeError("message must be a string.")
        for name in ("implementation", "excitation_ordering", "optimizer"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"{name} must be a string.")
        for name in ("num_function_evaluations", "num_iterations"):
            count = getattr(self, name)
            if count is not None and (
                isinstance(count, (bool, np.bool_))
                or not isinstance(count, Integral)
                or count < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer or None.")

        parameters = _readonly_parameter_vector(self.parameters)
        metadata = tuple(self.parameter_metadata)
        if metadata and len(metadata) != parameters.size:
            raise ValueError(
                "parameter_metadata must contain one entry per parameter."
            )
        if not isinstance(self.observables, Mapping):
            raise TypeError("observables must be a mapping.")
        observables: dict[str, float] = {}
        for name, value in self.observables.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Observable names must be non-empty strings.")
            numeric_value = float(value)
            if not np.isfinite(numeric_value):
                raise ValueError("Observable values must be finite.")
            observables[name] = numeric_value
        history = tuple(float(value) for value in self.optimization_history)
        if not np.all(np.isfinite(history)):
            raise ValueError("optimization_history must contain finite values.")

        object.__setattr__(
            self,
            "parameters",
            parameters,
        )
        object.__setattr__(self, "parameter_metadata", metadata)
        object.__setattr__(
            self,
            "observables",
            MappingProxyType(observables),
        )
        object.__setattr__(self, "success", bool(self.success))
        object.__setattr__(self, "optimization_history", history)
        object.__setattr__(
            self,
            "frozen_core_orbitals",
            _validated_frozen_core_orbitals(self.frozen_core_orbitals),
        )


@dataclass(frozen=True, slots=True)
class SavedVQEResult:
    """Minimal, persistent representation of one VQE calculation."""

    energy: float
    parameters: ArrayLike
    observables: Mapping[str, float] = field(default_factory=dict)
    optimization_history: Sequence[float] = ()
    frozen_core_orbitals: Sequence[int] = ()
    implementation: str = ""
    excitation_ordering: str = ""
    success: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.energy, (bool, np.bool_)) or not isinstance(
            self.energy, Real
        ):
            raise TypeError("energy must be a real number.")
        energy = float(self.energy)
        if not np.isfinite(energy):
            raise ValueError("energy must be finite.")
        if not isinstance(self.observables, Mapping):
            raise TypeError("observables must be a mapping.")
        observables: dict[str, float] = {}
        for name, value in self.observables.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Observable names must be non-empty strings.")
            numeric_value = float(value)
            if not np.isfinite(numeric_value):
                raise ValueError("Observable values must be finite.")
            observables[name] = numeric_value
        history = tuple(float(value) for value in self.optimization_history)
        if not np.all(np.isfinite(history)):
            raise ValueError("optimization_history must contain finite values.")
        for name in ("implementation", "excitation_ordering"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"{name} must be a string.")
        if not isinstance(self.success, (bool, np.bool_)):
            raise TypeError("success must be boolean.")

        object.__setattr__(self, "energy", energy)
        object.__setattr__(
            self,
            "parameters",
            _readonly_parameter_vector(self.parameters),
        )
        object.__setattr__(
            self,
            "observables",
            MappingProxyType(observables),
        )
        object.__setattr__(self, "optimization_history", history)
        object.__setattr__(
            self,
            "frozen_core_orbitals",
            _validated_frozen_core_orbitals(self.frozen_core_orbitals),
        )
        object.__setattr__(self, "success", bool(self.success))
