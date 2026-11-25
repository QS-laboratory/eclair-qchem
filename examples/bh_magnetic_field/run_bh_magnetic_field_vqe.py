"""Run the public BH magnetic-field VQE calculation.

The external MO-basis inputs are read from
``reference_data/bh_magnetic_field``. Each completed field point is saved as
one independent ECLAIR result archive under
``examples/output/bh_magnetic_field/<implementation>/raw/points``, where the
default implementation is ``trotter``. File names such as ``point_By_0p005.npz``
encode By in atomic units to three decimal places.

Run all field points:

    python examples/bh_magnetic_field/run_bh_magnetic_field_vqe.py

Run one field point, for example from a cluster job array:

    python examples/bh_magnetic_field/run_bh_magnetic_field_vqe.py \
        --field-index 0
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from eclair import (
    ComplexUCCSDVQE,
    ElectronicStructureInput,
    ElectronicStructureProblem,
    load_vqe_result,
    save_vqe_result,
)

########### Settings ###########

IMPLEMENTATION = "trotter"
EXCITATION_ORDERING = "spin_blocks"
OPTIMIZER = "sequential"
MAX_ITERATIONS = 300
ENERGY_TOLERANCE = 1.0e-7

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE_DIRECTORY = (
    PROJECT_ROOT / "reference_data" / "bh_magnetic_field"
)
DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "examples" / "output" / "bh_magnetic_field" / IMPLEMENTATION / "raw"
)

################################


@dataclass(frozen=True, slots=True)
class BHReferenceData:
    """Batched input data used only by this example."""

    magnetic_field_vectors: NDArray[np.float64]
    one_body_integrals: NDArray[np.complex128]
    two_body_integrals: NDArray[np.complex128]
    kinetic_orbital_angular_momentum_y: NDArray[np.complex128]
    nuclear_repulsion_energy: NDArray[np.float64]
    num_electrons: tuple[int, int]
    frozen_core_orbitals: tuple[int, ...]
    observable_name: str

    @property
    def num_field_points(self) -> int:
        return int(self.magnetic_field_vectors.shape[0])


def load_reference_data(directory: Path) -> BHReferenceData:
    """Load the BH input batch following the reference-data conventions."""

    metadata = json.loads(
        (directory / "metadata.json").read_text(encoding="utf-8")
    )
    with np.load(directory / "input_data.npz", allow_pickle=False) as archive:
        return BHReferenceData(
            magnetic_field_vectors=archive["magnetic_field_vectors"],
            one_body_integrals=archive["one_body_integrals"],
            two_body_integrals=archive["two_body_integrals"],
            kinetic_orbital_angular_momentum_y=(
                archive["kinetic_orbital_angular_momentum_y"]
            ),
            nuclear_repulsion_energy=archive["nuclear_repulsion_energy"],
            num_electrons=tuple(metadata["num_electrons"]),
            frozen_core_orbitals=tuple(metadata["frozen_core_orbitals"]),
            observable_name=metadata["observable_name"],
        )


def build_problem(
    reference_data: BHReferenceData,
    field_index: int,
) -> ElectronicStructureProblem:
    """Build one ECLAIR problem from one field-indexed input slice."""

    data = ElectronicStructureInput(
        one_body_integrals=reference_data.one_body_integrals[field_index],
        two_body_integrals=reference_data.two_body_integrals[field_index],
        num_electrons=reference_data.num_electrons,
        nuclear_repulsion_energy=(
            reference_data.nuclear_repulsion_energy[field_index]
        ),
        observables={
            reference_data.observable_name: (
                reference_data.kinetic_orbital_angular_momentum_y[field_index]
            )
        },
    )
    return ElectronicStructureProblem(
        data,
        frozen_core_orbitals=reference_data.frozen_core_orbitals,
    )


def _point_result_filename(magnetic_field_y: float) -> str:
    """Name a result using By in atomic units to three decimal places."""

    field_label = f"{magnetic_field_y:.3f}".replace(".", "p")
    return f"point_By_{field_label}.npz"


def _warm_start_parameters(
    field_index: int,
    *,
    reference_data: BHReferenceData,
    points_directory: Path,
    expected_size: int,
    initial_result: Path | None = None,
) -> NDArray[np.float64] | None:
    """Return an explicit seed or converged preceding field-point parameters."""

    if initial_result is not None:
        previous_path = initial_result
    else:
        if field_index == 0:
            print("  initial parameters: zeros (first field point)", flush=True)
            return None

        previous_index = field_index - 1
        magnetic_field_y = reference_data.magnetic_field_vectors[previous_index, 1]
        previous_path = points_directory / _point_result_filename(magnetic_field_y)
        legacy_path = points_directory / f"point_{previous_index:03d}.npz"
        if not previous_path.exists() and legacy_path.exists():
            previous_path = legacy_path
        if not previous_path.exists():
            print(
                "  initial parameters: zeros "
                f"({previous_path.name} is not available)",
                flush=True,
            )
            return None

    previous = load_vqe_result(previous_path)
    if initial_result is None and not previous.success:
        print(
            "  initial parameters: zeros "
            f"({previous_path.name} did not converge)",
            flush=True,
        )
        return None
    if previous.parameters.size != expected_size:
        raise ValueError(
            f"{previous_path.name} contains {previous.parameters.size} parameters; "
            f"the current ansatz requires {expected_size}."
        )
    print(
        f"  initial parameters: warm start from {previous_path}",
        flush=True,
    )
    return previous.parameters


def run_field_point(
    reference_data: BHReferenceData,
    field_index: int,
    *,
    points_directory: Path,
    overwrite: bool,
    initial_result: Path | None = None,
) -> bool:
    """Run or resume one field point and return its convergence status."""

    magnetic_field_y = reference_data.magnetic_field_vectors[field_index, 1]
    output_path = points_directory / _point_result_filename(magnetic_field_y)
    saved_path = output_path
    legacy_path = points_directory / f"point_{field_index:03d}.npz"
    if not saved_path.exists() and legacy_path.exists():
        saved_path = legacy_path
    if saved_path.exists() and not overwrite:
        saved = load_vqe_result(saved_path)
        if saved.success:
            print(
                f"[{field_index + 1:02d}/{reference_data.num_field_points:02d}] "
                f"loaded {saved_path.name}",
                flush=True,
            )
            return True
        print(
            f"[{field_index + 1:02d}/{reference_data.num_field_points:02d}] "
            f"recomputing non-converged {saved_path.name}",
            flush=True,
        )

    print(
        f"[{field_index + 1:02d}/{reference_data.num_field_points:02d}] "
        f"By={magnetic_field_y:.8f} a.u.",
        flush=True,
    )
    problem = build_problem(reference_data, field_index)

    def report_sweep(
        sweep_index: int,
        _parameters: NDArray[np.float64],
        energy: float,
    ) -> None:
        print(
            f"  sweep={sweep_index:03d} total_energy={energy:.12f} Hartree",
            flush=True,
        )

    solver = ComplexUCCSDVQE(
        problem,
        implementation=IMPLEMENTATION,
        ordering=EXCITATION_ORDERING,
        optimizer=OPTIMIZER,
        optimizer_options={
            "maxiter": MAX_ITERATIONS,
            "energy_tolerance": ENERGY_TOLERANCE,
            "callback": report_sweep,
        },
    )
    initial_parameters = _warm_start_parameters(
        field_index,
        reference_data=reference_data,
        points_directory=points_directory,
        expected_size=solver.ansatz.parameter_layout.num_parameters,
        initial_result=initial_result,
    )
    result = solver.run(initial_parameters=initial_parameters)
    save_vqe_result(
        result,
        output_path,
        overwrite=output_path.exists(),
    )

    observable_value = result.observables[reference_data.observable_name]
    print(
        f"  success={result.success} "
        f"total_energy={result.energy:.12f} Hartree "
        f"kinetic_Ly={observable_value:.12f} hbar",
        flush=True,
    )
    print(f"  saved {output_path}", flush=True)
    return result.success


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run statevector complex-UCCSD VQE for the public BH "
            "magnetic-field reference inputs."
        )
    )
    parser.add_argument(
        "--reference-directory",
        type=Path,
        default=DEFAULT_REFERENCE_DIRECTORY,
        help="Directory containing input_data.npz and metadata.json.",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
        help=(
            "Directory below which files such as "
            "points/point_By_0p005.npz are written."
        ),
    )
    parser.add_argument(
        "--field-index",
        type=int,
        action="append",
        dest="field_indices",
        help=(
            "Zero-based field index to run. Repeat the option to select "
            "multiple points; omit it to run all points."
        ),
    )
    parser.add_argument(
        "--initial-result",
        type=Path,
        help=(
            "Result archive supplying initial parameters for the first selected "
            "field point only, even if unconverged. Later points use the usual "
            "warm start."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute and replace existing point result files.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""

    arguments = _argument_parser().parse_args(argv)
    reference_data = load_reference_data(arguments.reference_directory)
    point_filenames = [
        _point_result_filename(magnetic_field_y)
        for magnetic_field_y in reference_data.magnetic_field_vectors[:, 1]
    ]
    if len(point_filenames) != len(set(point_filenames)):
        raise ValueError(
            "Magnetic fields produce duplicate filenames when By is rounded "
            "to three decimal places."
        )

    print("BH magnetic-field VQE", flush=True)
    print(f"  reference: {arguments.reference_directory}", flush=True)
    print(f"  output:    {arguments.output_directory / 'points'}", flush=True)
    print(
        f"  method:    {IMPLEMENTATION} / {EXCITATION_ORDERING} / {OPTIMIZER}",
        flush=True,
    )
    print(
        f"  optimizer: maxiter={MAX_ITERATIONS}, "
        f"energy_tolerance={ENERGY_TOLERANCE:.1e}",
        flush=True,
    )

    statuses = [
        run_field_point(
            reference_data,
            field_index,
            points_directory=arguments.output_directory / "points",
            overwrite=arguments.overwrite,
            initial_result=arguments.initial_result if step == 0 else None,
        )
        for step, field_index in enumerate(
            arguments.field_indices
            if arguments.field_indices is not None
            else range(reference_data.num_field_points)
        )
    ]
    if not all(statuses):
        print("One or more selected field points did not converge.", flush=True)
        return 1
    print("All selected field points completed successfully.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
