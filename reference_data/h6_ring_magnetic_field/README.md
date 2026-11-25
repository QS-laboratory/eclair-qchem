# H6 ring magnetic-field reference data

MO-basis inputs exported from BAGEL for an H6 ring in a magnetic field.

## Files and array format

- `input_data.npz`: the arrays listed below, stored losslessly without rounding.
- `metadata.json`: dataset identifiers, field-point count, electron and orbital counts, observable names, integral conventions, and units.

All arrays share a leading axis of length `M = theta_degrees.shape[0]`, sorted by `theta_degrees`.
The same row index identifies the same field and MO basis in every array.
Read the actual angles from `theta_degrees`; $\theta=54.7356103172^\circ$ is excluded from this dataset.

| NPZ key | Shape | dtype | Unit |
| --- | --- | --- | --- |
| `theta_degrees` | `(M,)` | `float64` | Degrees |
| `magnetic_field_vectors` | `(M, 3)` | `float64` | Atomic units |
| `e_theta` | `(M, 3)` | `float64` | Dimensionless |
| `one_body_integrals` | `(M, 6, 6)` | `complex128` | Hartree |
| `two_body_integrals` | `(M, 6, 6, 6, 6)` | `complex128` | Hartree |
| `kinetic_orbital_angular_momentum_x` | `(M, 6, 6)` | `complex128` | $\hbar$ |
| `kinetic_orbital_angular_momentum_y` | `(M, 6, 6)` | `complex128` | $\hbar$ |
| `kinetic_orbital_angular_momentum_z` | `(M, 6, 6)` | `complex128` | $\hbar$ |
| `kinetic_orbital_angular_momentum_theta` | `(M, 6, 6)` | `complex128` | $\hbar$ |
| `nuclear_repulsion_energy` | `(M,)` | `float64` | Hartree |
| `rhf_total_energy` | `(M,)` | `float64` | Hartree |
| `mo_coefficients` | `(M, 6, 6)` | `complex128` | Dimensionless |

## Conventions

- **Electrons:** Six electrons, `num_electrons=[3,3]`; no frozen orbitals (`frozen_core_orbitals=[]`).
- **MO basis:** All six spatial RHF MOs retain BAGEL's ordering (occupied 0–2, virtual 3–5) and phases, without alignment between angles. Orthonormality follows BAGEL's RHF definition.
- **RHF selection:** Each point uses the lowest-energy stable RHF solution found through multiple initial guesses and continuation between angles; a global minimum is not guaranteed.
- **One-electron integrals:** Spin-free bare core Hamiltonian including magnetic terms.
- **Two-electron integrals:** Computed without density fitting, in physicist notation. Indices are zero-based; no antisymmetrization or factor of $1/2$ is included:

  $$
  g_{pqrs}=\langle pq|rs\rangle=(pr|qs)
  =\iint\phi_p^*(1)\phi_q^*(2)\,r_{12}^{-1}\,\phi_r(1)\phi_s(2)\,d1\,d2.
  $$

- **Angular momentum:** The $x,y,z,\theta$ arrays are one-electron operator matrices in the same MO basis, not expectation values. The $\theta$ matrix is the projection of the $x,y,z$ matrices along `e_theta`, the polar-angle unit vector perpendicular to the field.
- **Nuclear energy:** `nuclear_repulsion_energy` contains only nuclear repulsion.
- **Auxiliary arrays:** `rhf_total_energy` is the total RHF energy including nuclear repulsion, for comparison. `mo_coefficients` records coefficients in BAGEL's internal AO order × RHF MO order. Neither is a Hamiltonian input or an additional energy offset.

## Load one point

Run from the repository root:

```python
import json
from pathlib import Path
import numpy as np

root = Path("reference_data/h6_ring_magnetic_field")
metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
with np.load(root / "input_data.npz", allow_pickle=False) as data:
    i = 0  # Zero-based angle index.
    theta = float(data["theta_degrees"][i])
    electronic_structure_kwargs = {
        "one_body_integrals": data["one_body_integrals"][i],
        "two_body_integrals": data["two_body_integrals"][i],
        "num_electrons": tuple(metadata["num_electrons"]),
        "nuclear_repulsion_energy": float(data["nuclear_repulsion_energy"][i]),
        "observables": {name: data[name][i] for name in metadata["observable_names"]},
    }
# Pass to ElectronicStructureInput(**electronic_structure_kwargs).
```

See the [H6 example](../../examples/h6_ring_magnetic_field/README.md) for the physical model, execution, and result formats.
