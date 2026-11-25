# BH magnetic-field reference data

MO-basis inputs for BH in a uniform magnetic field, before frozen-core reduction.

## Files and array format

- `input_data.npz`: the arrays listed below.
- `metadata.json`: electron counts, frozen-core indices, observable name, units, and integral conventions.

All arrays share a leading field axis of length `M = magnetic_field_vectors.shape[0]`.
The fields are $\mathbf{B}=(0,B_y,0)$, ordered by increasing $B_y$; read the values from `magnetic_field_vectors[:, 1]`.
The same row index identifies the same field and MO basis in every array.

| NPZ key | Shape | dtype | Unit |
| --- | --- | --- | --- |
| `magnetic_field_vectors` | `(M, 3)` | `float64` | Atomic units |
| `one_body_integrals` | `(M, 6, 6)` | `complex128` | Hartree |
| `two_body_integrals` | `(M, 6, 6, 6, 6)` | `complex128` | Hartree |
| `kinetic_orbital_angular_momentum_y` | `(M, 6, 6)` | `complex128` | $\hbar$ |
| `nuclear_repulsion_energy` | `(M,)` | `float64` | Hartree |

## Conventions

- **Electrons:** `metadata.json` records the full electron counts, `num_electrons=[3,3]`, before frozen-core reduction.
- **Frozen core:** Pass `frozen_core_orbitals=[0]` to `ElectronicStructureProblem`. ECLAIR freezes the doubly occupied spatial MO 0, leaving five active spatial MOs and $(N_\alpha,N_\beta)=(2,2)$ active electrons.
- **MO basis:** All six orthonormal spatial RHF MOs from BAGEL are retained. Their original phases and ordering are preserved at each field point, without alignment between points.
- **One-electron integrals:** Bare core Hamiltonian including magnetic terms; no Fock or frozen-core corrections.
- **Two-electron integrals:** Computed without density fitting, in physicist notation. Indices are zero-based; no antisymmetrization or factor of $1/2$ is included:

  $$
  g_{pqrs}=\langle pq|rs\rangle=(pr|qs)
  =\int \phi_p^*(1)\phi_q^*(2)\,r_{12}^{-1}\,\phi_r(1)\phi_s(2)\,d1\,d2.
  $$

- **Angular momentum:** The kinetic orbital angular momentum along $y$, stored as a one-electron operator matrix in the same MO basis.
- **Nuclear energy:** Nuclear repulsion only, excluding electronic and frozen-core energy contributions.

## Load one point

Run from the repository root:

```python
import json
from pathlib import Path
import numpy as np

root = Path("reference_data/bh_magnetic_field")
metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
with np.load(root / "input_data.npz", allow_pickle=False) as data:
    i = 0  # Zero-based field index.
    magnetic_field_y = float(data["magnetic_field_vectors"][i, 1])
    electronic_structure_kwargs = {
        "one_body_integrals": data["one_body_integrals"][i],
        "two_body_integrals": data["two_body_integrals"][i],
        "num_electrons": tuple(metadata["num_electrons"]),
        "nuclear_repulsion_energy": float(data["nuclear_repulsion_energy"][i]),
        "observables": {
            metadata["observable_name"]: data["kinetic_orbital_angular_momentum_y"][i],
        },
    }
# Pass to ElectronicStructureInput(**electronic_structure_kwargs).
```

See the [BH example](../../examples/bh_magnetic_field/README.md) for execution and result formats.
