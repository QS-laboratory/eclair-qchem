"""Safe NPZ persistence for minimal VQE results."""

from __future__ import annotations

import os
from os import PathLike
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from numpy.typing import NDArray

from .results import SavedVQEResult, VQEResult


_FORMAT_VERSION = 1
_REQUIRED_KEYS = frozenset(
    {
        "format_version",
        "energy",
        "observable_names",
        "observable_values",
        "parameters",
        "optimization_history",
        "frozen_core_orbitals",
        "implementation",
        "excitation_ordering",
        "success",
    }
)


def _npz_path(path: str | PathLike[str]) -> Path:
    try:
        result = Path(path)
    except TypeError as error:
        raise TypeError("path must be a string or path-like object.") from error
    if result.suffix != ".npz":
        raise ValueError("VQE result files must use the .npz extension.")
    return result


def _snapshot(result: VQEResult) -> SavedVQEResult:
    if not isinstance(result, VQEResult):
        raise TypeError("result must be a VQEResult instance.")
    return SavedVQEResult(
        energy=result.energy,
        parameters=result.parameters,
        observables=result.observables,
        optimization_history=result.optimization_history,
        frozen_core_orbitals=result.frozen_core_orbitals,
        implementation=result.implementation,
        excitation_ordering=result.excitation_ordering,
        success=result.success,
    )


def save_vqe_result(
    result: VQEResult,
    path: str | PathLike[str],
    *,
    overwrite: bool = False,
) -> Path:
    """Save the minimal reusable fields of one VQE result as compressed NPZ."""

    if not isinstance(overwrite, (bool, np.bool_)):
        raise TypeError("overwrite must be boolean.")
    output_path = _npz_path(path)
    saved = _snapshot(result)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Result file already exists: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    observable_names = tuple(saved.observables)
    observable_values = tuple(saved.observables.values())
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            dir=output_path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            np.savez_compressed(
                temporary_file,
                format_version=np.asarray(_FORMAT_VERSION, dtype=np.int64),
                energy=np.asarray(saved.energy, dtype=np.float64),
                observable_names=np.asarray(observable_names, dtype=np.str_),
                observable_values=np.asarray(
                    observable_values,
                    dtype=np.float64,
                ),
                parameters=np.asarray(saved.parameters, dtype=np.float64),
                optimization_history=np.asarray(
                    saved.optimization_history,
                    dtype=np.float64,
                ),
                frozen_core_orbitals=np.asarray(
                    saved.frozen_core_orbitals,
                    dtype=np.int64,
                ),
                implementation=np.asarray(saved.implementation, dtype=np.str_),
                excitation_ordering=np.asarray(
                    saved.excitation_ordering,
                    dtype=np.str_,
                ),
                success=np.asarray(saved.success, dtype=np.bool_),
            )
        if output_path.exists() and not overwrite:
            raise FileExistsError(f"Result file already exists: {output_path}")
        os.replace(temporary_path, output_path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return output_path


def _scalar_integer(array: NDArray[np.generic], *, name: str) -> int:
    if array.shape != () or array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an integer scalar.")
    return int(array.item())


def _scalar_real(array: NDArray[np.generic], *, name: str) -> float:
    if array.shape != () or array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a real scalar.")
    return float(array.item())


def _scalar_string(array: NDArray[np.generic], *, name: str) -> str:
    if array.shape != () or array.dtype.kind != "U":
        raise ValueError(f"{name} must be a Unicode scalar.")
    return str(array.item())


def _real_vector(
    array: NDArray[np.generic],
    *,
    name: str,
) -> NDArray[np.float64]:
    if array.ndim != 1 or array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a one-dimensional real array.")
    return np.asarray(array, dtype=np.float64)


def load_vqe_result(path: str | PathLike[str]) -> SavedVQEResult:
    """Load one minimal VQE result from an ECLAIR NPZ archive."""

    input_path = _npz_path(path)
    with np.load(input_path, allow_pickle=False) as archive:
        keys = frozenset(archive.files)
        missing = _REQUIRED_KEYS - keys
        unexpected = keys - _REQUIRED_KEYS
        if missing:
            raise ValueError(
                "VQE result archive is missing required keys: "
                f"{sorted(missing)}."
            )
        if unexpected:
            raise ValueError(
                "VQE result archive contains unexpected keys: "
                f"{sorted(unexpected)}."
            )

        format_version = _scalar_integer(
            archive["format_version"],
            name="format_version",
        )
        if format_version != _FORMAT_VERSION:
            raise ValueError(
                f"Unsupported VQE result format version {format_version}; "
                f"expected {_FORMAT_VERSION}."
            )

        observable_names_array = archive["observable_names"]
        if (
            observable_names_array.ndim != 1
            or observable_names_array.dtype.kind != "U"
        ):
            raise ValueError(
                "observable_names must be a one-dimensional Unicode array."
            )
        observable_names = tuple(
            str(name) for name in observable_names_array.tolist()
        )
        if len(set(observable_names)) != len(observable_names):
            raise ValueError("observable_names must not contain duplicates.")
        observable_values = _real_vector(
            archive["observable_values"],
            name="observable_values",
        )
        if len(observable_names) != observable_values.size:
            raise ValueError(
                "observable_names and observable_values must have equal length."
            )

        frozen_core_array = archive["frozen_core_orbitals"]
        if frozen_core_array.ndim != 1 or frozen_core_array.dtype.kind not in "iu":
            raise ValueError(
                "frozen_core_orbitals must be a one-dimensional integer array."
            )
        success_array = archive["success"]
        if success_array.shape != () or success_array.dtype.kind != "b":
            raise ValueError("success must be a boolean scalar.")

        return SavedVQEResult(
            energy=_scalar_real(archive["energy"], name="energy"),
            parameters=_real_vector(
                archive["parameters"],
                name="parameters",
            ),
            observables=dict(
                zip(observable_names, observable_values.tolist(), strict=True)
            ),
            optimization_history=_real_vector(
                archive["optimization_history"],
                name="optimization_history",
            ),
            frozen_core_orbitals=tuple(
                int(index) for index in frozen_core_array.tolist()
            ),
            implementation=_scalar_string(
                archive["implementation"],
                name="implementation",
            ),
            excitation_ordering=_scalar_string(
                archive["excitation_ordering"],
                name="excitation_ordering",
            ),
            success=bool(success_array.item()),
        )
