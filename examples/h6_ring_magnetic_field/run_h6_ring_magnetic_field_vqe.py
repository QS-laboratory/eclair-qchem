from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from eclair import (
    ComplexUCCSDVQE,
    ElectronicStructureInput,
    ElectronicStructureProblem,
    load_vqe_result,
    save_vqe_result,
)

##### Run settings; command-line arguments override these defaults. #####
DEFAULT_SOLVER = "qiskit"  # "qiskit" or "ffsim"
DEFAULT_OPTIMIZER = "sequential"  # "sequential" or "bfgs"
DEFAULT_MAXITER = 1500
DEFAULT_ENERGY_TOLERANCE = 1e-7  # sequential
DEFAULT_GRADIENT_TOLERANCE = 1e-7  # BFGS gtol (default infinity norm)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE_DIRECTORY = (
    PROJECT_ROOT / "reference_data" / "h6_ring_magnetic_field" 
)
DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "examples" / "output" / "h6_ring_magnetic_field"
)
OBSERVABLE_NAMES = tuple(
    f"kinetic_orbital_angular_momentum_{component}"
    for component in ("x", "y", "z", "theta")
)
EXCITATION_ORDERING = "spin_blocks"
AMPLITUDE_SCALE = 0.05
#########################################################################


@dataclass(frozen=True)
class H6ReferenceData:
    """The reference arrays used by this example."""

    arrays: dict[str, NDArray]


def load_reference_data(directory: Path) -> H6ReferenceData:
    """Read the documented cluster export; never modify its MO frames."""

    metadata_path = directory / "metadata.json"
    input_path = directory / "input_data.npz"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("metadata.json must contain a JSON object.")
    if metadata.get("num_electrons") != [3, 3]:
        raise ValueError("The H6 example requires num_electrons=[3,3].")
    if metadata.get("frozen_core_orbitals") != []:
        raise ValueError("The H6 example requires frozen_core_orbitals=[].")
    observable_names = metadata.get("observable_names")
    if (
        not isinstance(observable_names, list)
        or not all(isinstance(name, str) for name in observable_names)
        or len(observable_names) != len(OBSERVABLE_NAMES)
        or set(observable_names) != set(OBSERVABLE_NAMES)
    ):
        raise ValueError("metadata must list the x, y, z and theta observables.")

    with np.load(input_path, allow_pickle=False) as archive:
        if "theta_degrees" not in archive.files:
            raise ValueError("Input archive is missing key: theta_degrees.")
        theta_degrees = np.array(archive["theta_degrees"], copy=True)
        if (
            theta_degrees.ndim != 1
            or not theta_degrees.size
            or theta_degrees.dtype != np.dtype(np.float64)
            or not np.all(np.isfinite(theta_degrees))
            or np.any(np.diff(theta_degrees) <= 1e-10)
        ):
            raise ValueError(
                "theta_degrees must be a nonempty, finite float64 vector "
                "with strictly increasing, unique angles (separation > 1e-10 degrees)."
            )
        num_theta_points = theta_degrees.size
        real_shapes = {
            "theta_degrees": (num_theta_points,),
            "magnetic_field_vectors": (num_theta_points, 3),
            "e_theta": (num_theta_points, 3),
            "nuclear_repulsion_energy": (num_theta_points,),
            "rhf_total_energy": (num_theta_points,),
        }
        complex_shapes = {
            "one_body_integrals": (num_theta_points, 6, 6),
            "two_body_integrals": (num_theta_points, 6, 6, 6, 6),
            **{name: (num_theta_points, 6, 6) for name in OBSERVABLE_NAMES},
        }
        shapes = {**real_shapes, **complex_shapes}
        missing = set(shapes) - set(archive.files)
        if missing:
            raise ValueError(f"Input archive is missing keys: {sorted(missing)}.")
        arrays = {
            name: theta_degrees if name == "theta_degrees" else np.array(archive[name], copy=True)
            for name in shapes
        }
    for name in ("num_field_points", "num_angle_points"):
        if name in metadata and metadata[name] != num_theta_points:
            raise ValueError(f"metadata {name} disagrees with the input arrays.")
    for name, shape in shapes.items():
        array = arrays[name]
        dtype = np.dtype(np.float64 if name in real_shapes else np.complex128)
        if array.shape != shape or array.dtype != dtype:
            raise ValueError(f"{name} must have shape {shape} and dtype {dtype}.")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} contains non-finite values.")
        array.setflags(write=False)

    theta = np.deg2rad(arrays["theta_degrees"])
    phi = np.deg2rad(15.0)
    expected_fields = np.sqrt(0.17) * np.column_stack(
        (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))
    )
    expected_directions = np.column_stack(
        (np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta))
    )
    for name, expected in (
        ("magnetic_field_vectors", expected_fields),
        ("e_theta", expected_directions),
    ):
        if not np.allclose(arrays[name], expected, rtol=0.0, atol=1e-10):
            raise ValueError(f"{name} does not match the H6 field-angle convention.")
    projected = sum(
        arrays["e_theta"][:, component, None, None] * arrays[name]
        for component, name in enumerate(OBSERVABLE_NAMES[:3])
    )
    if not np.allclose(arrays[OBSERVABLE_NAMES[3]], projected, rtol=1e-10, atol=1e-10):
        raise ValueError("Lambda_theta is inconsistent with e_theta and Lambda_xyz.")

    return H6ReferenceData(arrays)


def build_problem(
    reference: H6ReferenceData,
    theta_index: int,
) -> ElectronicStructureProblem:
    """Pass bare MO integrals and one-body observables to the existing API."""

    arrays = reference.arrays
    data = ElectronicStructureInput(
        one_body_integrals=arrays["one_body_integrals"][theta_index],
        two_body_integrals=arrays["two_body_integrals"][theta_index],
        num_electrons=(3, 3),
        nuclear_repulsion_energy=float(arrays["nuclear_repulsion_energy"][theta_index]),
        observables={name: arrays[name][theta_index] for name in OBSERVABLE_NAMES},
    )
    return ElectronicStructureProblem(data, frozen_core_orbitals=())


def run_theta_point(
    reference: H6ReferenceData,
    theta_index: int,
    implementation: str,
    arguments: argparse.Namespace,
) -> bool:
    """Optimize one original MO frame, saving the best successful start."""

    arrays = reference.arrays
    theta = float(arrays["theta_degrees"][theta_index])
    path = (
        arguments.output_directory / implementation / "points"
        / f"point_{theta_index:03d}.npz"
    )
    options: dict[str, Any] = {"maxiter": arguments.maxiter}
    if arguments.optimizer == "sequential":
        options["energy_tolerance"] = arguments.energy_tolerance
    else:
        options["gtol"] = arguments.gradient_tolerance
    if path.exists() and not arguments.overwrite:
        saved = load_vqe_result(path)
        if (
            saved.implementation != implementation
            or saved.excitation_ordering != EXCITATION_ORDERING
            or saved.frozen_core_orbitals != ()
            or saved.parameters.size != 234
            or set(saved.observables) != set(OBSERVABLE_NAMES)
        ):
            raise ValueError(f"Incompatible result {path}; use --overwrite.")
        if saved.success:
            print(
                f"[{theta_index:02d}] theta={theta:.2f} {implementation}: loaded {path}",
                flush=True,
            )
            return True

    print(f"[{theta_index:02d}] theta={theta:.2f} deg, {implementation}", flush=True)
    problem = build_problem(reference, theta_index)

    def report_progress(iteration: int, _parameters: NDArray, energy: float) -> None:
        label = "sweep" if arguments.optimizer == "sequential" else "iteration"
        print(f"  {label}={iteration:04d} E={energy:.12f} Ha", flush=True)

    runtime_options = dict(options)
    runtime_options["callback"] = report_progress
    solver_type = ComplexUCCSDVQE
    if arguments.solver == "ffsim":
        from eclair.ffsim import FfsimComplexUCCSDVQE

        solver_type = FfsimComplexUCCSDVQE
    solver = solver_type(
        problem,
        implementation=implementation,
        ordering=EXCITATION_ORDERING,
        optimizer=arguments.optimizer,
        optimizer_options=runtime_options,
    )
    layout = solver.ansatz.parameter_layout
    if layout.num_excitations != 117 or layout.num_parameters != 234:
        raise ValueError("Expected 117 complex H6 UCCSD amplitudes (234 real parameters).")
    rng = np.random.default_rng(np.random.SeedSequence([arguments.seed, theta_index]))
    best = None
    selected_start = 0
    for start_index in range(arguments.random_starts + 1):
        initial = np.zeros(layout.num_parameters)
        if start_index:
            amplitudes = AMPLITUDE_SCALE * (
                rng.normal(size=layout.num_excitations)
                + 1j * rng.normal(size=layout.num_excitations)
            )
            for excitation, amplitude in zip(
                layout.excitations, amplitudes, strict=True
            ):
                initial[layout.parameter_slice(excitation)] = (
                    (np.angle(amplitude), abs(amplitude))
                    if implementation == "polar"
                    else (amplitude.imag, amplitude.real)
                )
        print(f"  start={start_index} ({'zero' if start_index == 0 else 'random'})", flush=True)
        result = solver.run(initial_parameters=initial)
        print(
            f"  success={result.success} E={result.energy:.12f} Ha: {result.message}",
            flush=True,
        )
        if best is None or (result.success and not best.success) or (
            result.success == best.success and result.energy < best.energy
        ):
            best = result
            selected_start = start_index

    assert best is not None
    # Unsuccessful candidates are saved for diagnosis, never accepted as sources.
    save_vqe_result(best, path, overwrite=path.exists())
    print(
        f"  saved {path}\n  selected_start={selected_start}, success={best.success}, "
        f"E={best.energy:.12f} Ha, Lambda_theta={best.observables[OBSERVABLE_NAMES[3]]:.12f} hbar",
        flush=True,
    )
    return best.success


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--reference-directory", type=Path, default=DEFAULT_REFERENCE_DIRECTORY
    )
    parser.add_argument(
        "--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--theta-index", type=int, action="append",
        help="Zero-based input row index; repeat to select points.",
    )
    selection.add_argument(
        "--theta-degrees", type=float, action="append",
        help="Angle on the input grid; repeat to select points.",
    )
    parser.add_argument(
        "--implementation", choices=("polar", "trotter", "both"), default="both"
    )
    parser.add_argument(
        "--solver", choices=("qiskit", "ffsim"), default=DEFAULT_SOLVER
    )
    parser.add_argument(
        "--optimizer", choices=("sequential", "bfgs"), default=DEFAULT_OPTIMIZER
    )
    parser.add_argument(
        "--maxiter", type=int, default=DEFAULT_MAXITER,
        help="Maximum iterations per start (sweeps for sequential).",
    )
    parser.add_argument(
        "--energy-tolerance", type=float, default=DEFAULT_ENERGY_TOLERANCE,
        help="Sequential sweep energy tolerance in Ha.",
    )
    parser.add_argument(
        "--gradient-tolerance", type=float, default=DEFAULT_GRADIENT_TOLERANCE,
        help="BFGS gtol; acceptance remains result.success.",
    )
    parser.add_argument(
        "--random-starts", type=int, default=1,
        help="Additional complex random starts besides the zero start.",
    )
    parser.add_argument(
        "--seed", type=int, default=20261001,
        help="UCC amplitude seed, not an orbital-phase seed.",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Recompute and replace selected point NPZ results.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _argument_parser()
    arguments = parser.parse_args(argv)
    if arguments.maxiter < 1 or arguments.random_starts < 0 or arguments.seed < 0:
        parser.error("maxiter must be positive; random-starts and seed must be non-negative.")
    for name in ("energy_tolerance", "gradient_tolerance"):
        value = getattr(arguments, name)
        if not np.isfinite(value) or value <= 0.0:
            parser.error(f"{name.replace('_', '-')} must be finite and positive.")
    reference = load_reference_data(arguments.reference_directory)
    theta_grid = reference.arrays["theta_degrees"]
    num_theta_points = theta_grid.size
    indices = arguments.theta_index
    if arguments.theta_degrees is not None:
        indices = []
        for theta in arguments.theta_degrees:
            matches = np.flatnonzero(
                np.isclose(
                    theta_grid, theta, rtol=0.0, atol=1e-10
                )
            )
            if matches.size != 1:
                parser.error(f"theta={theta} is not on the input grid.")
            indices.append(int(matches[0]))
    if indices is None:
        indices = list(range(num_theta_points))
    if len(set(indices)) != len(indices) or any(
        not 0 <= index < num_theta_points for index in indices
    ):
        parser.error(f"theta indices must be unique and in 0..{num_theta_points - 1}.")
    implementations = (
        ("polar", "trotter")
        if arguments.implementation == "both"
        else (arguments.implementation,)
    )
    print(
        f"H6 ring: {len(indices)} theta points, {implementations}, "
        f"solver={arguments.solver}, optimizer={arguments.optimizer}",
        flush=True,
    )
    print(
        f"Input: {arguments.reference_directory}\nOutput: {arguments.output_directory}",
        flush=True,
    )
    statuses = [
        run_theta_point(reference, index, implementation, arguments)
        for index in sorted(indices)
        for implementation in implementations
    ]
    if not all(statuses):
        print(
            "One or more points did not converge; "
            "saved failures must not seed random-phase runs.",
            flush=True,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
