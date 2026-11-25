"""Lowest-singlet FCI references from the saved complex H6 MO integrals.

Run with the eclair-qchem virtual environment (NumPy, SciPy and PySCF):

    .venv/bin/python -B examples/h6_ring_magnetic_field/fci_calculation/run_pyscf_fci.py

The number and spacing of angles come from input_data.npz. No SCF, integral
generation, frozen core, orbital alignment, or ECLAIR solver is used.
All outputs must be NEW files inside the configured output directory.
See README.md for conventions and the dense singlet diagonalization method.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np
import pyscf
from pyscf.fci import cistring, direct_nosym, direct_spin1, spin_op
from scipy.linalg import eigh


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]

# Run settings: edit these values before running the script.
REFERENCE_DIRECTORY = PROJECT_ROOT / "reference_data/h6_ring_magnetic_field"
OUTPUT_DIRECTORY = PROJECT_ROOT / "examples/output/h6_ring_magnetic_field"
OUTPUT_FILENAME = "fci_reference.csv"
THETA_INDICES = None  # None: all angles; or NPZ indices such as [0, 37, 75].

OBSERVABLES = {
    component: f"kinetic_orbital_angular_momentum_{component}"
    for component in ("x", "y", "z", "theta")
}


def load_reference(directory: Path):
    """Read the exported metadata and MO arrays as supplied."""
    directory = directory.expanduser().resolve()
    if not (directory / "input_data.npz").is_file():
        directory = directory / "data"
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    names = (
        "theta_degrees", "magnetic_field_vectors",
        "one_body_integrals", "two_body_integrals",
        "nuclear_repulsion_energy", "rhf_total_energy",
        *OBSERVABLES.values(),
    )
    with np.load(directory / "input_data.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in names}
    return directory, metadata, arrays


def complex_rdm1(ci, norb, nelec, link_index):
    """D[p,q]=<a_q^dagger a_p>, spin summed, including imaginary cross terms.

    PySCF's real transition-RDM routines are applied only to contiguous real
    arrays. For c=a+i*b, D=D(a,a)+D(b,b)+i*(D(a,b)-D(b,a)).
    """
    a = np.ascontiguousarray(ci.real, dtype=np.float64)
    b = np.ascontiguousarray(ci.imag, dtype=np.float64)

    def transition(bra, ket):
        return direct_spin1.trans_rdm1(bra, ket, norb, nelec, link_index)

    return transition(a, a) + transition(b, b) + 1j * (
        transition(a, b) - transition(b, a)
    )


@dataclass
class SingletResult:
    electronic_energy: float
    gap: float
    ci: np.ndarray
    rdm1: np.ndarray


class SingletFCI:
    """PySCF sigma-vector construction in the complete S=0 subspace.

    This dense method is intended for small systems: H6 has 400 determinants
    at M_S=0 and 175 singlet basis vectors. The spin basis is built just once.
    Merely setting nelec=(3,3) or symmetrizing alpha/beta CI indices would not
    remove all higher-spin states.
    """

    def __init__(self, norb=6, nelec=(3, 3)):
        self.norb = norb
        self.nelec = tuple(nelec)
        self.shape = tuple(comb(norb, n) for n in nelec)
        self.dimension = self.shape[0] * self.shape[1]
        self.links = tuple(cistring.gen_linkstr_index(range(norb), n) for n in nelec)
        identity = np.eye(self.dimension)
        # contract_ss has real work arrays: use real determinant basis vectors.
        s2 = np.column_stack([
            spin_op.contract_ss(vector.reshape(self.shape), norb, nelec).ravel()
            for vector in identity
        ])
        spin_values, spin_vectors = eigh(s2)
        self.basis = spin_vectors[:, np.abs(spin_values) < 1e-9]
        self.solver = direct_nosym.FCISolver()
        self.solver.verbose = 0

    def solve(self, h1, g_phys):
        """Return the lowest singlet, without iterative root-selection guesses."""
        h1 = np.asarray(h1, dtype=np.complex128)
        # g_phys[p,q,r,s]=(pr|qs) -> eri_chem[p,r,q,s].
        # Keep the full complex rank-four tensor; do not use real-ERI packing.
        eri = np.asarray(g_phys, dtype=np.complex128).transpose(0, 2, 1, 3)
        h2eff = self.solver.absorb_h1e(h1, eri, self.norb, self.nelec, fac=0.5)

        def apply_h(ci):
            return self.solver.contract_2e(
                h2eff, ci, self.norb, self.nelec, self.links
            ).reshape(-1)

        h_basis = np.column_stack([
            apply_h(vector.reshape(self.shape)) for vector in self.basis.T
        ])
        h_singlet = self.basis.T @ h_basis
        # PySCF's dense eig path calls scipy.linalg.eigh, with no Davidson,
        # pspace construction, spin penalty, or real-integral assumptions.
        energies, vectors = self.solver.eig(h_singlet)
        ci = (self.basis @ vectors[:, 0]).reshape(self.shape)
        energy = float(energies[0])
        rdm1 = complex_rdm1(ci, self.norb, self.nelec, self.links)
        gap = float(energies[1] - energy) if len(energies) > 1 else float("inf")
        return SingletResult(energy, gap, ci, rdm1)


def calculate_point(engine, arrays, index):
    result = engine.solve(
        arrays["one_body_integrals"][index], arrays["two_body_integrals"][index]
    )
    enuc = float(arrays["nuclear_repulsion_energy"][index])
    total = result.electronic_energy + enuc
    rhf = float(arrays["rhf_total_energy"][index])
    angular = {
        component: float(
            np.einsum("pq,qp->", arrays[name][index], result.rdm1).real
        )
        for component, name in OBSERVABLES.items()
    }
    return {
        "theta_index": int(index),
        "theta_degrees": float(arrays["theta_degrees"][index]),
        **{
            f"magnetic_field_{component}_au": float(arrays["magnetic_field_vectors"][index, k])
            for k, component in enumerate(("x", "y", "z"))
        },
        "fci_energy_hartree": total,
        "fci_electronic_energy_hartree": result.electronic_energy,
        "nuclear_repulsion_energy_hartree": enuc,
        "rhf_total_energy_hartree": rhf,
        **{
            f"fci_kinetic_orbital_angular_momentum_{component}_hbar": value
            for component, value in angular.items()
        },
        "fci_singlet_gap_hartree": result.gap,
        "pyscf_version": pyscf.__version__,
    }


def output_path(value, directory=OUTPUT_DIRECTORY):
    """Resolve a new CSV inside the configured output directory."""
    directory = Path(directory).expanduser()
    if not directory.is_absolute():
        directory = PROJECT_ROOT / directory
    directory = directory.resolve()
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = directory / path
    if path.is_symlink():
        raise ValueError("The output must not be a symlink.")
    path = path.resolve()
    if not path.is_relative_to(directory) or path.suffix.lower() != ".csv":
        raise ValueError(f"OUTPUT_FILENAME must be a .csv file inside {directory}.")
    if path.exists():
        raise FileExistsError(f"Output already exists; change OUTPUT_FILENAME: {path}")
    return path


def main():
    output = output_path(OUTPUT_FILENAME, OUTPUT_DIRECTORY)
    directory, metadata, arrays = load_reference(REFERENCE_DIRECTORY)
    engine = SingletFCI(
        metadata["num_spatial_orbitals"], tuple(metadata["num_electrons"])
    )
    indices = (
        np.arange(len(arrays["theta_degrees"]))
        if THETA_INDICES is None else np.asarray(THETA_INDICES, dtype=int)
    )
    indices = indices[np.argsort(arrays["theta_degrees"][indices])]
    print(f"PySCF {pyscf.__version__}; reference: {directory}", flush=True)
    print(
        f"{len(indices)} angles; {engine.dimension} determinants; "
        f"{engine.basis.shape[1]} singlets; lowest S=0 state at each angle.",
        flush=True,
    )
    started = perf_counter()
    rows = []
    for position, index in enumerate(indices, 1):
        row = calculate_point(engine, arrays, int(index))
        rows.append(row)
        print(
            f"[{position:3d}/{len(indices)}] theta={row['theta_degrees']:.10g} deg  "
            f"E={row['fci_energy_hartree']:.14f} Ha  "
            f"kin_ang_mo={row['fci_kinetic_orbital_angular_momentum_theta_hbar']:.12g}",
            flush=True,
        )
    # Exclusive creation prevents overwriting an existing CSV.
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {output} ({perf_counter() - started:.2f} s).")


if __name__ == "__main__":
    main()
