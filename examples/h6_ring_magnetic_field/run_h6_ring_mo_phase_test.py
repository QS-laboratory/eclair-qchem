from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from eclair import (
    ComplexUCCSDVQE,
    ElectronicStructureInput,
    ElectronicStructureProblem,
    SavedVQEResult,
    VQEResult,
    load_vqe_result,
)
from eclair.parameter_layout import ParameterLayout

if TYPE_CHECKING:
    from eclair.ffsim import FfsimComplexUCCSDVQE

if __package__:
    from . import run_h6_ring_magnetic_field_vqe as original
else:
    import run_h6_ring_magnetic_field_vqe as original


##### Run settings; command-line arguments override these defaults. #####
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIRECTORY = PROJECT_ROOT / "examples" / "output" / "h6_ring_magnetic_field"
DEFAULT_PHASE_FILE = RESULTS_DIRECTORY / "random_phases.npz"
DEFAULT_ORIGINAL_DIRECTORY = RESULTS_DIRECTORY / "original_vqe" 
DEFAULT_OUTPUT_DIRECTORY = RESULTS_DIRECTORY / "random_phase_test"

SOLVER = "ffsim"  # "ffsim" or "qiskit"
OPTIMIZER = "bfgs"  # "bfgs" or "sequential"
IMPLEMENTATION = "trotter"  # "trotter", "polar" or "both"
MAX_ITERATIONS = 1500
GRADIENT_TOLERANCE = 1.0e-7
ENERGY_TOLERANCE = 1.0e-7  # Used only by sequential optimization.
NUM_RANDOM_PHASES = 1024
PHASE_SEED = 20260904
EXCITATION_ORDERING = "spin_blocks"
ORIGINAL_VALIDATION_TOLERANCE = 1.0e-8  # Absolute energy/observable differences.
#########################################################################


@dataclass(frozen=True)
class PhaseSamples:
    phases: NDArray[np.float64]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class OriginalSource:
    result: SavedVQEResult
    solver: ComplexUCCSDVQE | FfsimComplexUCCSDVQE
    path: Path
    validation_differences: dict[str, float]


def _read_json(path: Path) -> dict[str, Any]:
    return _json_object(path.read_text(encoding="utf-8"))


def _json_object(value: str) -> dict[str, Any]:
    value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object.")
    return value


def _json_array(value: dict[str, Any]) -> NDArray:
    return np.asarray(json.dumps(value, sort_keys=True, allow_nan=False))


def _atomic_savez(path: Path, arrays: dict[str, Any], *, overwrite: bool) -> None:
    """Publish a complete archive; never expose a partially written NPZ."""

    if any(np.asarray(value).dtype.hasobject for value in arrays.values()):
        raise TypeError("Archives must not contain object arrays.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temporary_path = Path(stream.name)
            np.savez_compressed(stream, **arrays)
        if overwrite:
            os.replace(temporary_path, path)
        else:
            # A hard link publishes without replacing a concurrently created file.
            os.link(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_reference_data(directory: Path) -> original.H6ReferenceData:
    """Validate H6 MO inputs on any nonempty, ascending, unique theta grid."""

    metadata_path = directory / "metadata.json"
    input_path = directory / "input_data.npz"
    metadata = _read_json(metadata_path)
    if metadata.get("num_electrons") != [3, 3] or metadata.get("frozen_core_orbitals") != []:
        raise ValueError("Expected H6 num_electrons=[3,3] and frozen_core_orbitals=[].")
    names = metadata.get("observable_names")
    if not isinstance(names, list) or sorted(names) != sorted(original.OBSERVABLE_NAMES):
        raise ValueError("metadata must list the x, y, z and theta observables.")
    with np.load(input_path, allow_pickle=False) as archive:
        theta = np.array(archive["theta_degrees"], copy=True)
        if (
            theta.ndim != 1 or not theta.size or theta.dtype != np.dtype(np.float64)
            or not np.all(np.isfinite(theta)) or np.any(np.diff(theta) <= 1.0e-10)
        ):
            raise ValueError("theta_degrees must be finite float64, nonempty, ascending and unique.")
        count = theta.size
        real_shapes = {
            "theta_degrees": (count,), "magnetic_field_vectors": (count, 3),
            "e_theta": (count, 3), "nuclear_repulsion_energy": (count,),
            "rhf_total_energy": (count,),
        }
        complex_shapes = {
            "one_body_integrals": (count, 6, 6),
            "two_body_integrals": (count, 6, 6, 6, 6),
            **{name: (count, 6, 6) for name in original.OBSERVABLE_NAMES},
        }
        shapes = {**real_shapes, **complex_shapes}
        missing = set(shapes) - set(archive.files)
        if missing:
            raise ValueError(f"Input archive is missing keys: {sorted(missing)}.")
        arrays = {name: np.array(archive[name], copy=True) for name in shapes}
    for name, expected in (
        ("num_field_points", count), ("num_angle_points", count), ("num_spatial_orbitals", 6),
    ):
        if name in metadata and metadata[name] != expected:
            raise ValueError(f"metadata {name} disagrees with the input arrays.")
    for name, shape in shapes.items():
        value = arrays[name]
        dtype = np.dtype(np.float64 if name in real_shapes else np.complex128)
        if value.shape != shape or value.dtype != dtype or not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must be finite with shape {shape} and dtype {dtype}.")
        value.setflags(write=False)
    theta = np.deg2rad(theta)
    azimuth = np.deg2rad(15.0)
    fields = np.sqrt(0.17) * np.column_stack((
        np.sin(theta) * np.cos(azimuth), np.sin(theta) * np.sin(azimuth), np.cos(theta),
    ))
    directions = np.column_stack((
        np.cos(theta) * np.cos(azimuth), np.cos(theta) * np.sin(azimuth), -np.sin(theta),
    ))
    for name, expected in (("magnetic_field_vectors", fields), ("e_theta", directions)):
        if not np.allclose(arrays[name], expected, rtol=0.0, atol=1.0e-10):
            raise ValueError(f"{name} does not match the H6 field-angle convention.")
    projected = sum(
        arrays["e_theta"][:, axis, None, None] * arrays[name]
        for axis, name in enumerate(original.OBSERVABLE_NAMES[:3])
    )
    if not np.allclose(arrays[original.OBSERVABLE_NAMES[3]], projected, rtol=1e-10, atol=1e-10):
        raise ValueError("Lambda_theta is inconsistent with e_theta and Lambda_xyz.")
    return original.H6ReferenceData(arrays)


def prepare_phase_samples(path: Path, num_samples: int, seed: int) -> PhaseSamples:
    """Create h6_ring's ensemble once, or reuse an existing compatible archive."""

    if num_samples < 1 or seed < 0:
        raise ValueError("num_samples must be positive and seed non-negative.")
    if not path.exists():
        rng = np.random.default_rng(seed)
        phases = np.empty((num_samples, 6), dtype=np.float64)
        for index in range(num_samples):
            raw = rng.uniform(-np.pi, np.pi, size=6)
            phases[index] = np.angle(np.exp(1j * (raw - raw[0])))
            phases[index, 0] = 0.0
        metadata = {
            "units": "radian", "mo_indices": list(range(6)), "reference_mo": 0,
            "num_samples": num_samples, "num_spatial_orbitals": 6, "seed": seed,
            "rng": "numpy.random.default_rng", "numpy_version": np.__version__,
            "original_included": False,
        }
        try:
            _atomic_savez(path, {"phases": phases, "metadata_json": _json_array(metadata)}, overwrite=False)
        except FileExistsError:
            # Another preparation process finished first; validate its file below.
            pass
    return load_phase_samples(path, num_samples, seed)


def load_phase_samples(
    npz_path: Path,
    num_samples: int,
    seed: int,
) -> PhaseSamples:
    """Read and validate stored phases without regenerating or normalizing them."""

    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing {npz_path}; run --prepare-phases before submitting angle jobs.")
    with np.load(npz_path, allow_pickle=False) as archive:
        if not {"phases", "metadata_json"}.issubset(archive.files):
            raise ValueError("Phase NPZ must contain phases and metadata_json; prepare a new phase file.")
        phases = np.array(archive["phases"], copy=True)
        metadata = _json_object(str(archive["metadata_json"]))
    expected = {
        "units": "radian",
        "mo_indices": list(range(6)),
        "reference_mo": 0,
        "num_samples": num_samples,
        "num_spatial_orbitals": 6,
        "seed": seed,
        "original_included": False,
    }
    for name, value in expected.items():
        if metadata.get(name) != value:
            raise ValueError(f"Phase metadata {name!r} must be {value!r}.")
    if (
        phases.shape != (num_samples, 6)
        or phases.dtype != np.dtype(np.float64)
    ):
        raise ValueError(f"phases must be float64 with shape ({num_samples}, 6).")
    if not np.all(np.isfinite(phases)) or np.any(phases[:, 0] != 0.0):
        raise ValueError("Phases must be finite and the first MO phase must be zero.")
    phases.setflags(write=False)
    return PhaseSamples(phases, metadata)


def _phase_vector(phases: ArrayLike, num_spatial_orbitals: int) -> NDArray:
    vector = np.asarray(phases)
    if (
        vector.shape != (num_spatial_orbitals,)
        or vector.dtype.kind not in "iuf"
        or not np.all(np.isfinite(vector))
    ):
        raise ValueError("Expected one finite real phase per spatial MO.")
    return vector


def rephase_input(
    data: ElectronicStructureInput,
    phases: ArrayLike,
) -> ElectronicStructureInput:
    """Apply C_p -> C_p exp(+i phi_p) to h, physicist g and all observables."""

    phi = _phase_vector(phases, data.num_spatial_orbitals)
    z = np.exp(1j * phi)
    one_body_phase = z.conj()[:, None] * z[None, :]
    two_body_phase = (
        z.conj()[:, None, None, None]
        * z.conj()[None, :, None, None]
        * z[None, None, :, None]
        * z[None, None, None, :]
    )
    return ElectronicStructureInput(
        one_body_integrals=data.one_body_integrals * one_body_phase,
        two_body_integrals=data.two_body_integrals * two_body_phase,
        num_electrons=data.num_electrons,
        nuclear_repulsion_energy=data.nuclear_repulsion_energy,
        observables={
            name: operator * one_body_phase
            for name, operator in data.observables.items()
        },
    )


def rephase_parameters(
    layout: ParameterLayout,
    parameters: ArrayLike,
    phases: ArrayLike,
    num_spatial_orbitals: int,
) -> NDArray[np.float64]:
    """Map original amplitudes to one phase frame, preserving layout order."""

    phi = _phase_vector(phases, num_spatial_orbitals)
    amplitudes = layout.complex_amplitudes(parameters)
    mapped = np.empty(layout.num_parameters, dtype=float)
    for excitation, amplitude in zip(layout.excitations, amplitudes, strict=True):
        if excitation.num_spatial_orbitals != num_spatial_orbitals:
            raise ValueError("The parameter layout and phase vector use different MO spaces.")
        # Keep multiplicities: alpha/beta on the same spatial MO both contribute.
        delta = sum(phi[a % num_spatial_orbitals] for a in excitation.virtual)
        delta -= sum(phi[i % num_spatial_orbitals] for i in excitation.occupied)
        amplitude = amplitude * np.exp(-1j * delta)
        if layout.implementation == "polar":
            magnitude = float(abs(amplitude))
            phase = 0.0 if magnitude == 0.0 else float(np.angle(amplitude) % (2 * np.pi))
            pair = (phase, magnitude)
        else:
            pair = (amplitude.imag, amplitude.real)
        mapped[layout.parameter_slice(excitation)] = pair
    return layout.validate_vector(mapped)


def _validate_result(
    result: SavedVQEResult | VQEResult,
    solver: ComplexUCCSDVQE | FfsimComplexUCCSDVQE,
    path: Path,
) -> None:
    if (
        result.implementation != solver.implementation
        or result.excitation_ordering != solver.ordering
        or tuple(result.frozen_core_orbitals) != ()
        or set(result.observables) != set(solver.problem.observables)
    ):
        raise ValueError(f"Incompatible VQE result: {path}.")
    solver.ansatz.parameter_layout.validate_vector(result.parameters)


def load_original_source(
    problem: ElectronicStructureProblem,
    theta_index: int,
    implementation: str,
    arguments: argparse.Namespace,
) -> OriginalSource:
    """Load an NPZ-only source and check its energy/observables in this input."""

    path = arguments.original_directory / implementation / "points" / f"point_{theta_index:03d}.npz"
    result = load_vqe_result(path)
    if not result.success:
        raise ValueError(f"Original result did not converge: {path}.")
    options = {"maxiter": arguments.maxiter}
    if arguments.optimizer == "bfgs":
        options["gtol"] = arguments.gradient_tolerance
    else:
        options["energy_tolerance"] = arguments.energy_tolerance
    if arguments.solver == "ffsim":
        from eclair.ffsim import FfsimComplexUCCSDVQE, FfsimEvaluator

        solver_type = FfsimComplexUCCSDVQE
    else:
        from eclair.evaluation import StatevectorEvaluator

        solver_type = ComplexUCCSDVQE
    solver = solver_type(
        problem, implementation=implementation, ordering=EXCITATION_ORDERING,
        optimizer=arguments.optimizer, optimizer_options=options,
    )
    _validate_result(result, solver, path)
    evaluator = (
        FfsimEvaluator(solver.ffsim_ansatz)
        if arguments.solver == "ffsim" else StatevectorEvaluator(solver.ansatz)
    )
    operators = {"energy": problem.hamiltonian.qubit_hamiltonian}
    operators.update({name: item.qubit_operator for name, item in problem.observables.items()})
    values = evaluator.evaluate(result.parameters, operators).expectation_values
    differences = {"energy": float(values["energy"] + problem.hamiltonian.energy_offset - result.energy)}
    differences.update({
        name: float(values[name] + problem.observables[name].core_offset - result.observables[name])
        for name in original.OBSERVABLE_NAMES
    })
    if any(abs(value) > ORIGINAL_VALIDATION_TOLERANCE for value in differences.values()):
        raise ValueError(
            f"Original reevaluation mismatch for {path}: {differences}. "
            "Check the input MO frame, theta index and excitation/parameter ordering."
        )
    return OriginalSource(result, solver, path, differences)


def _run_sample(
    source: OriginalSource,
    phi: NDArray[np.float64],
    sample_index: int,
    parameter_candidates: Sequence[NDArray[np.float64]],
) -> VQEResult:
    """Reoptimize every candidate in one phase frame and select the best result."""

    print(f"  sample={sample_index} optimizing {len(parameter_candidates)} starts", flush=True)
    data = source.solver.problem.data
    # Always transform the original objects, never the preceding sample.
    phase_data = rephase_input(data, phi)
    problem = ElectronicStructureProblem(phase_data, frozen_core_orbitals=())
    solver = type(source.solver)(
        problem,
        implementation=source.solver.implementation,
        ordering=source.solver.ordering,
        optimizer=source.solver.optimizer,
        optimizer_options=source.solver.optimizer_options,
    )
    results = []
    for parameters in parameter_candidates:
        initial_parameters = rephase_parameters(
            source.solver.ansatz.parameter_layout,
            parameters,
            phi,
            data.num_spatial_orbitals,
        )
        result = solver.run(initial_parameters=initial_parameters)
        _validate_result(result, solver, source.path)
        results.append(result)
    converged = [result for result in results if result.success]
    result = min(converged or results, key=lambda item: item.energy)
    print(
        f"  sample={sample_index} success={result.success} E={result.energy:.12f} Ha "
        f"Lambda_theta={result.observables[original.OBSERVABLE_NAMES[3]]:.12f} hbar",
        flush=True,
    )
    return result


def _statistics(values: NDArray[np.float64]) -> dict[str, float]:
    return {
        "median": float(np.median(values)),
        "p16": float(np.quantile(values, 0.16)),
        "p84": float(np.quantile(values, 0.84)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
    }


def _ensemble_statistics(arrays: dict[str, Any]) -> dict[str, Any]:
    failures = np.flatnonzero(~arrays["success"]).tolist()
    return {
        "complete": not failures,
        "status": "complete" if not failures else "nonconverged_samples",
        "num_successful_samples": int(np.count_nonzero(arrays["success"])),
        "failed_sample_indices": failures,
        "units": {"energy": "hartree", "observables": "hbar"},
        "statistics": None if failures else {
            "energy": _statistics(arrays["energies"]),
            "observables": {
                name: _statistics(arrays["observable_values"][:, column])
                for column, name in enumerate(original.OBSERVABLE_NAMES)
            },
        },
    }


def _completed_ensemble(
    path: Path,
    metadata: dict[str, Any],
    samples: PhaseSamples,
    num_parameters: int,
) -> bool:
    """Skip only an intact, compatible, fully converged point archive."""

    count = samples.phases.shape[0]
    shapes = {
        "sample_indices": (count,), "phases": samples.phases.shape,
        "energies": (count,), "parameters": (count, num_parameters),
        "observable_names": (4,), "observable_values": (count, 4),
        "success": (count,), "num_iterations": (count,),
        "num_function_evaluations": (count,), "messages": (count,),
        "original_energy": (), "original_parameters": (num_parameters,),
        "original_observable_values": (4,), "theta_index": (), "theta_degrees": (),
    }
    with np.load(path, allow_pickle=False) as archive:
        required = set(shapes) | {"metadata_json", "statistics_json"}
        if not required.issubset(archive.files):
            raise ValueError(f"Incomplete ensemble archive {path}; use --overwrite.")
        saved_metadata = _json_object(str(archive["metadata_json"]))
        if (
            saved_metadata.get("configuration") != metadata["configuration"]
            or saved_metadata.get("parameter_metadata") != metadata["parameter_metadata"]
            or saved_metadata.get("reference_bitstring") != metadata["reference_bitstring"]
        ):
            raise ValueError(f"Configuration mismatch in {path}; use --overwrite.")
        arrays = {key: np.array(archive[key], copy=True) for key in shapes}
        summary = _json_object(str(archive["statistics_json"]))
    for key, shape in shapes.items():
        if arrays[key].shape != shape:
            raise ValueError(f"Invalid {key} shape in {path}; use --overwrite.")
        if arrays[key].dtype.kind in "biufc" and not np.all(np.isfinite(arrays[key])):
            raise ValueError(f"Non-finite {key} in {path}; use --overwrite.")
    if (
        arrays["success"].dtype != np.dtype(bool)
        or not np.array_equal(arrays["sample_indices"], np.arange(count))
        or not np.array_equal(arrays["phases"], samples.phases)
        or tuple(arrays["observable_names"]) != original.OBSERVABLE_NAMES
        or int(arrays["theta_index"]) != metadata["configuration"]["theta_index"]
        or float(arrays["theta_degrees"]) != metadata["configuration"]["theta_degrees"]
    ):
        raise ValueError(f"Invalid ensemble layout in {path}; use --overwrite.")
    if summary != _ensemble_statistics(arrays):
        raise ValueError(f"Statistics mismatch in {path}; use --overwrite.")
    return bool(np.all(arrays["success"]))


def run_theta_point(
    reference: original.H6ReferenceData,
    source: OriginalSource,
    samples: PhaseSamples,
    theta_index: int,
    arguments: argparse.Namespace,
) -> bool:
    """Hold one angle's results in memory and publish only after all samples."""

    theta = float(reference.arrays["theta_degrees"][theta_index])
    implementation = source.solver.implementation
    path = (
        arguments.output_directory / implementation / "points" / f"point_{theta_index:03d}.npz"
    )
    if path.resolve() == source.path.resolve():
        raise ValueError("Output would replace the original source; select another output directory.")
    count = samples.phases.shape[0]
    layout = source.solver.ansatz.parameter_layout
    configuration = {
        "theta_index": theta_index,
        "theta_degrees": theta,
        "num_theta_points": int(reference.arrays["theta_degrees"].size),
        "phase_seed": samples.metadata["seed"],
        "num_samples": count,
        "num_spatial_orbitals": source.solver.problem.data.num_spatial_orbitals,
        "num_electrons": list(source.solver.problem.data.num_electrons),
        "frozen_core_orbitals": [],
        "implementation": implementation,
        "trotter_steps": 1 if implementation == "trotter" else None,
        "factor_append_order": ["imaginary", "real"] if implementation == "trotter" else None,
        "excitation_ordering": source.solver.ordering,
        "solver": arguments.solver,
        "optimizer": source.solver.optimizer,
        "optimizer_options": dict(source.solver.optimizer_options),
        "acceptance": "result.success",
        "initialization": "one phase-mapped original start; no sample continuation",
        "original_validation_tolerance": ORIGINAL_VALIDATION_TOLERANCE,
    }
    metadata = {
        "configuration": configuration,
        # Source paths are relative to the repository root for portability.
        "sources": {
            "reference_directory": (
                arguments.reference_directory.resolve().relative_to(PROJECT_ROOT).as_posix()
            ),
            "original_file": source.path.resolve().relative_to(PROJECT_ROOT).as_posix(),
            "phase_file": arguments.phase_file.resolve().relative_to(PROJECT_ROOT).as_posix(),
        },
        "phase_metadata": samples.metadata,
        "parameter_metadata": [asdict(item) for item in layout.metadata],
        "reference_bitstring": source.solver.ansatz.reference_state.bitstring,
        "original_validation_differences": source.validation_differences,
        "original_settings_source": "not stored in source NPZ; phase-run settings supplied by user",
        "units": {"energy": "hartree", "observables": "hbar", "phases": "radian"},
        "numpy_version": np.__version__,
    }
    # Normalize tuples in parameter metadata to their JSON representation.
    metadata = _json_object(str(_json_array(metadata)))
    existed = path.exists()
    if existed and not arguments.overwrite:
        if _completed_ensemble(path, metadata, samples, layout.num_parameters):
            print(f"[{theta_index:02d}] theta={theta:.2f} {implementation}: loaded {path}", flush=True)
            return True
        print(f"Recomputing all samples of nonconverged point: {path}", flush=True)
    theta_grid = reference.arrays["theta_degrees"]
    neighbor_indices = [theta_index - 1, theta_index + 1]
    angle_tolerance = 1e-10
    if 62.0 - angle_tolerance <= theta <= 63.0 + angle_tolerance:
        # Keep immediate neighbors and add starts at least 0.1 and 0.2 degrees away.
        for direction in (-1, 1):
            distances = direction * (theta_grid - theta)
            for separation in (0.1, 0.2):
                eligible_indices = np.flatnonzero(distances >= separation - angle_tolerance)
                if eligible_indices.size:
                    neighbor_indices.append(
                        int(eligible_indices[np.argmin(distances[eligible_indices])])
                    )
    else:
        neighbor_indices.extend((theta_index - 2, theta_index + 2))
    parameter_candidates = [source.result.parameters]
    # Deduplicate overlapping choices while preserving the initial-start order.
    for neighbor_index in dict.fromkeys(neighbor_indices):
        if not 0 <= neighbor_index < theta_grid.size:
            continue
        neighbor_path = (
            arguments.original_directory / implementation / "points"
            / f"point_{neighbor_index:03d}.npz"
        )
        neighbor_result = load_vqe_result(neighbor_path)
        if not neighbor_result.success:
            raise ValueError(f"Original result did not converge: {neighbor_path}.")
        _validate_result(neighbor_result, source.solver, neighbor_path)
        # Reuse the numbers as trial parameters in the target point's MO basis.
        parameter_candidates.append(neighbor_result.parameters)
    print(
        f"[{theta_index:02d}] theta={theta:.2f} {implementation}: "
        f"{count} stored phases, {arguments.solver}, {source.solver.optimizer}",
        flush=True,
    )
    arrays = {
        "theta_index": np.asarray(theta_index, dtype=np.int64),
        "theta_degrees": np.asarray(theta, dtype=np.float64),
        "sample_indices": np.arange(count, dtype=np.int64),
        "phases": samples.phases,
        "energies": np.empty(count, dtype=np.float64),
        "observable_names": np.asarray(original.OBSERVABLE_NAMES),
        "observable_values": np.empty((count, 4), dtype=np.float64),
        "parameters": np.empty((count, layout.num_parameters), dtype=np.float64),
        "success": np.empty(count, dtype=bool),
        "num_iterations": np.full(count, -1, dtype=np.int64),
        "num_function_evaluations": np.full(count, -1, dtype=np.int64),
        "original_energy": np.asarray(source.result.energy, dtype=np.float64),
        "original_observable_values": np.asarray([
            source.result.observables[name] for name in original.OBSERVABLE_NAMES
        ], dtype=np.float64),
        "original_parameters": source.result.parameters,
        "metadata_json": _json_array(metadata),
    }
    messages = []
    for sample_index, phi in enumerate(samples.phases):
        result = _run_sample(source, phi, sample_index, parameter_candidates)
        arrays["energies"][sample_index] = result.energy
        arrays["parameters"][sample_index] = result.parameters
        arrays["observable_values"][sample_index] = [
            result.observables[name] for name in original.OBSERVABLE_NAMES
        ]
        arrays["success"][sample_index] = result.success
        for name in ("num_iterations", "num_function_evaluations"):
            value = getattr(result, name)
            if value is not None:
                arrays[name][sample_index] = value
        messages.append(result.message)
    arrays["messages"] = np.asarray(messages, dtype=np.str_)
    summary = _ensemble_statistics(arrays)
    arrays["statistics_json"] = _json_array(summary)
    _atomic_savez(path, arrays, overwrite=arguments.overwrite or existed)
    print(f"  complete={summary['complete']}; saved {path}", flush=True)
    return summary["complete"]


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--reference-directory", type=Path, default=original.DEFAULT_REFERENCE_DIRECTORY,
        help="Directory containing original input_data.npz and metadata.json.",
    )
    parser.add_argument(
        "--original-directory", type=Path, default=DEFAULT_ORIGINAL_DIRECTORY,
        help="Root containing {implementation}/points/point_XXX.npz; no sidecar JSON required.",
    )
    parser.add_argument("--phase-file", type=Path, default=DEFAULT_PHASE_FILE)
    parser.add_argument(
        "--prepare-phases", action="store_true",
        help="Create/reuse the shared phase NPZ and exit without running VQE.",
    )
    parser.add_argument("--num-samples", type=int, default=NUM_RANDOM_PHASES)
    parser.add_argument("--phase-seed", type=int, default=PHASE_SEED)
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--theta-index", type=int, action="append",
        help="Zero-based theta index; repeat to select multiple points.",
    )
    selection.add_argument(
        "--theta-degrees", type=float, action="append",
        help="Angle on the input grid; repeat to select multiple points.",
    )
    parser.add_argument(
        "--implementation", choices=("polar", "trotter", "both"), default=IMPLEMENTATION
    )
    parser.add_argument("--solver", choices=("qiskit", "ffsim"), default=SOLVER)
    parser.add_argument("--optimizer", choices=("sequential", "bfgs"), default=OPTIMIZER)
    parser.add_argument("--maxiter", type=int, default=MAX_ITERATIONS)
    parser.add_argument("--gradient-tolerance", type=float, default=GRADIENT_TOLERANCE)
    parser.add_argument("--energy-tolerance", type=float, default=ENERGY_TOLERANCE)
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Replace selected point ensembles after recomputing all samples; never overwrite phases.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _argument_parser()
    arguments = parser.parse_args(argv)
    if arguments.num_samples < 1 or arguments.phase_seed < 0 or arguments.maxiter < 1:
        parser.error("num-samples and maxiter must be positive; phase-seed must be non-negative.")
    for name in ("gradient_tolerance", "energy_tolerance"):
        value = getattr(arguments, name)
        if not np.isfinite(value) or value <= 0.0:
            parser.error(f"{name.replace('_', '-')} must be finite and positive.")
    if arguments.phase_file.suffix != ".npz":
        parser.error("phase-file must have an .npz suffix.")
    if arguments.prepare_phases:
        samples = prepare_phase_samples(arguments.phase_file, arguments.num_samples, arguments.phase_seed)
        print(
            f"Shared phases ready: {arguments.phase_file}\n"
            f"shape={samples.phases.shape}, seed={arguments.phase_seed}",
            flush=True,
        )
        return 0
    reference = load_reference_data(arguments.reference_directory)
    samples = load_phase_samples(
        arguments.phase_file, arguments.num_samples, arguments.phase_seed,
    )
    theta_grid = reference.arrays["theta_degrees"]
    indices = arguments.theta_index
    if arguments.theta_degrees is not None:
        indices = []
        for theta in arguments.theta_degrees:
            matches = np.flatnonzero(np.isclose(theta_grid, theta, rtol=0.0, atol=1e-10))
            if matches.size != 1:
                parser.error(f"theta={theta} is not on the input grid.")
            indices.append(int(matches[0]))
    if indices is None:
        indices = list(range(theta_grid.size))
    if len(set(indices)) != len(indices) or any(
        not 0 <= index < theta_grid.size for index in indices
    ):
        parser.error(f"theta indices must be unique and in 0..{theta_grid.size - 1}.")
    implementations = (
        ("polar", "trotter")
        if arguments.implementation == "both"
        else (arguments.implementation,)
    )
    print(
        f"H6: {theta_grid.size} input angles, {len(indices)} selected, "
        f"solver={arguments.solver}, optimizer={arguments.optimizer}\n"
        f"Original: {arguments.original_directory}\n"
        f"Phase input: {arguments.phase_file}\nOutput: {arguments.output_directory}",
        flush=True,
    )
    statuses = []
    for theta_index in sorted(indices):
        problem = original.build_problem(reference, theta_index)
        for implementation in implementations:
            source = load_original_source(
                problem, theta_index, implementation, arguments,
            )
            statuses.append(run_theta_point(
                reference, source, samples, theta_index,
                arguments,
            ))
    if not all(statuses):
        print("Some samples did not converge; incomplete ensembles have no statistics.", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
