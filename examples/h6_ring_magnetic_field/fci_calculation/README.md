# H6 singlet FCI reference

`run_pyscf_fci.py` computes the lowest singlet FCI energy and kinetic orbital
angular momentum at each polar angle from exported complex MO integrals.
Requires NumPy, SciPy, and PySCF.

## Usage

Default settings (edit at the top of the script):

```python
REFERENCE_DIRECTORY = PROJECT_ROOT / "reference_data/h6_ring_magnetic_field"
OUTPUT_DIRECTORY = PROJECT_ROOT / "examples/output/h6_ring_magnetic_field"
OUTPUT_FILENAME = "fci_reference.csv"
THETA_INDICES = None  # All angles, or zero-based NPZ indices such as [0, 37, 75].
```

Run from the `eclair-qchem` project root:

```bash
python examples/h6_ring_magnetic_field/fci_calculation/run_pyscf_fci.py
```

Settings are read directly from the script. Relative output directories are
resolved from the project root; the CSV filename is resolved within that directory.
Existing output files are never overwritten.
Change `OUTPUT_FILENAME` to save a new calculation alongside the bundled CSV.

The bundled reference CSV is [examples/output/h6_ring_magnetic_field/fci_reference.csv](../../output/h6_ring_magnetic_field/fci_reference.csv).

## Input

`REFERENCE_DIRECTORY` contains `metadata.json` and `input_data.npz`, directly
or in a `data` subdirectory. Metadata supplies `num_spatial_orbitals` and
`num_electrons` (6 and `[3, 3]` for H6).

Required NPZ arrays, with `N` angles and `n` spatial orbitals:

| Key | Shape |
| --- | --- |
| `theta_degrees` | `(N,)` |
| `magnetic_field_vectors` | `(N, 3)` |
| `one_body_integrals` | `(N, n, n)` |
| `two_body_integrals` | `(N, n, n, n, n)` |
| `nuclear_repulsion_energy`, `rhf_total_energy` | `(N,)` each |
| `kinetic_orbital_angular_momentum_{x,y,z,theta}` | `(N, n, n)` each |

All operators must share the same orthonormal spatial MO basis. Two-electron
integrals use physicist notation, `g[p,q,r,s] = (pr|qs)`, without antisymmetrization
or a factor of 1/2. Inputs are used as supplied; the angle grid may have any length.

## Method and output

PySCF `direct_nosym` supplies Hamiltonian contractions after conversion to
chemist notation. The Hamiltonian is projected onto the S=0 subspace and fully
diagonalized: 175 singlets within 400 determinants for H6. This dense approach
is intended for small systems. Angular momenta are evaluated using the complex,
spin-summed one-particle density matrix and the supplied observable matrices.
The theta component uses the supplied polar-direction projection.

The CSV contains one row per selected angle, sorted by `theta_degrees`:

| Column | Quantity |
| --- | --- |
| `fci_energy_hartree` | Lowest singlet total energy, including nuclear repulsion |
| `fci_kinetic_orbital_angular_momentum_{x,y,z,theta}_hbar` | Angular momentum expectation values |
| `fci_singlet_gap_hartree` | Energy gap to the first excited singlet |

Rows also record the input index, angle, magnetic field, electronic energy,
nuclear repulsion, supplied RHF total energy, and PySCF version.
