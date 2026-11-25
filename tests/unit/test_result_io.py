"""Tests for minimal, single-result NPZ persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from eclair import SavedVQEResult, VQEResult, load_vqe_result, save_vqe_result


EXPECTED_KEYS = {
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


def _result(*, energy: float = -24.5) -> VQEResult:
    return VQEResult(
        energy=energy,
        parameters=[0.1, 0.2, 0.3, 0.4],
        observables={
            "kinetic_orbital_angular_momentum_y": -0.125,
            "number": 4.0,
        },
        qubit_energy=-20.0,
        energy_offset=-4.5,
        implementation="polar",
        excitation_ordering="pair_partitioned",
        optimizer="sequential",
        success=True,
        message="converged",
        num_function_evaluations=12,
        num_iterations=3,
        optimization_history=[-24.0, -24.4, -24.5],
        frozen_core_orbitals=[2, 0],
    )


def test_result_round_trip_saves_only_minimal_fields(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "point_000.npz"

    returned_path = save_vqe_result(_result(), path)
    loaded = load_vqe_result(path)

    assert returned_path == path
    assert isinstance(loaded, SavedVQEResult)
    assert loaded.energy == pytest.approx(-24.5)
    assert loaded.observables == {
        "kinetic_orbital_angular_momentum_y": pytest.approx(-0.125),
        "number": pytest.approx(4.0),
    }
    np.testing.assert_array_equal(loaded.parameters, [0.1, 0.2, 0.3, 0.4])
    assert loaded.optimization_history == (-24.0, -24.4, -24.5)
    assert loaded.frozen_core_orbitals == (0, 2)
    assert loaded.implementation == "polar"
    assert loaded.excitation_ordering == "pair_partitioned"
    assert loaded.success
    assert not loaded.parameters.flags.writeable

    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == EXPECTED_KEYS
        assert all(archive[name].dtype.kind != "O" for name in archive.files)


def test_save_refuses_implicit_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "point_000.npz"
    save_vqe_result(_result(), path)

    with pytest.raises(FileExistsError, match="already exists"):
        save_vqe_result(_result(energy=-23.0), path)

    save_vqe_result(_result(energy=-23.0), path, overwrite=True)
    assert load_vqe_result(path).energy == pytest.approx(-23.0)


def test_save_validates_result_path_and_overwrite(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="VQEResult"):
        save_vqe_result(object(), tmp_path / "result.npz")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"\.npz"):
        save_vqe_result(_result(), tmp_path / "result.h5")
    with pytest.raises(TypeError, match="overwrite"):
        save_vqe_result(  # type: ignore[arg-type]
            _result(),
            tmp_path / "result.npz",
            overwrite=1,
        )


def test_load_rejects_unsupported_version(tmp_path: Path) -> None:
    path = save_vqe_result(_result(), tmp_path / "result.npz")
    with np.load(path, allow_pickle=False) as archive:
        contents = {name: np.array(archive[name], copy=True) for name in archive.files}
    contents["format_version"] = np.asarray(99, dtype=np.int64)
    np.savez_compressed(path, **contents)

    with pytest.raises(ValueError, match="Unsupported.*version 99"):
        load_vqe_result(path)


def test_load_rejects_missing_required_key(tmp_path: Path) -> None:
    path = tmp_path / "incomplete.npz"
    np.savez_compressed(path, format_version=np.asarray(1, dtype=np.int64))

    with pytest.raises(ValueError, match="missing required keys"):
        load_vqe_result(path)
