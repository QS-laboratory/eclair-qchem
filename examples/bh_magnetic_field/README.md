# Boron monohydride (BH) in a magnetic field

Complex UCCSD/VQE calculations of total energy and kinetic orbital angular momentum.

## Model

<img src="BH_molecule.png" alt="BH molecular orbitals and frozen-core partition" align="right" width="330" />

A neutral BH molecule aligned with the $z$ axis in a perpendicular magnetic field along the $y$ axis.
The calculation scans the field strength at fixed geometry.
The lowest spatial MO is kept doubly occupied, and complex UCCSD/VQE optimizes the remaining four electrons.

<br clear="all" />

**Hamiltonian** (atomic units)

For $\mathbf{B}=(0,B_y,0)$, the spin-free Hamiltonian in the symmetric gauge is

$$
\begin{aligned}
\hat{H}(B_y)
&= \hat{H}_0
+ \frac{B_y}{2}\hat{L}_y
+ \frac{B_y^2}{8}\sum_{i=1}^{6}(x_i^2+z_i^2), \\
\hat{L}_y
&= \sum_{i=1}^{6}\left[\mathbf{r}_i\times(-i\nabla_i)\right]_y.
\end{aligned}
$$

Here $\hat{H}_0$ is the field-free Coulomb Hamiltonian, including nuclear repulsion.
Coordinates are measured from the gauge origin; the expression describes all six electrons before frozen-core reduction.

**Observables**

$$
E=\langle\Psi|\hat{H}(\mathbf{B})|\Psi\rangle,
\qquad
\langle\hat{\Lambda}_y\rangle
=\langle\Psi|\hat{\Lambda}_y|\Psi\rangle.
$$

Here $E$ includes nuclear repulsion, and $\hat{\Lambda}_y$ is the kinetic orbital angular momentum along the magnetic field.

**Calculation settings**

- **Geometry:** B at $(0,0,0)$ and H at $(0,0,1.2352)$ Å; bond length $1.2352$ Å.
- **Angular-momentum origin:** The B nucleus, $(0,0,0)$.
- **Basis:** London/GIAO STO-3G.
- **Magnetic field:** $\mathbf{B}=(0,B_y,0)$; 23 input points spanning $0\le B_y\le0.45$ a.u.
- **Electrons:** 6 spatial RHF MOs and $(N_\alpha,N_\beta)=(3,3)$ before freezing MO 0; 5 active spatial MOs and $(2,2)$ active electrons.
- **Ansatz:** Complex UCCSD with `spin_blocks` excitation ordering; Trotter implementation by default.
<br>

## Run

#### Input

The inputs contain RHF MO-basis integrals and kinetic angular momentum matrices.
See the [reference-data README](../../reference_data/bh_magnetic_field/README.md) for the data format.

Run the commands below from the repository root:

```bash
REF=reference_data/bh_magnetic_field
OUT=examples/output/bh_magnetic_field/trotter/raw
```
<br>

### Run VQE

**Script:** [run_bh_magnetic_field_vqe.py](run_bh_magnetic_field_vqe.py)

```bash
python examples/bh_magnetic_field/run_bh_magnetic_field_vqe.py \
  --reference-directory "$REF" --output-directory "$OUT"
```

The script uses Qiskit statevector simulation. Calculation settings are constants near the top of the script:

**Setup**
| Setting | Default | Purpose |
| --- | --- | --- |
| `IMPLEMENTATION` | `trotter` | Excitation implementation; also determines the default output directory |
| `EXCITATION_ORDERING` | `spin_blocks` | Excitation ordering |
| `OPTIMIZER` | `sequential` | Gradient-free sweeps; convergence uses the energy change between completed sweeps |
| `MAX_ITERATIONS` | `300` | Maximum optimization sweeps |
| `ENERGY_TOLERANCE` | `1e-7` Ha | Energy-change tolerance |

For Polar, set `IMPLEMENTATION = "polar"` in the script and `OUT=examples/output/bh_magnetic_field/polar/raw` before running the command above.
<br>

**Options**
| Option | Values | Default | Purpose |
| --- | --- | --- | --- |
| `--reference-directory` | Directory | `REF` | Read `input_data.npz` and `metadata.json` |
| `--output-directory` | Directory | `OUT` | Save results under `points/` |
| `--field-index` | Integer, repeatable | All input points | Select zero-based input rows, processed in the supplied order |
| `--initial-result` | `.npz` path | None | Use saved parameters for the first selected point, even from an unconverged result |
| `--overwrite` | Flag | Off | Recompute selected points and replace existing results |
<br>

**Initial parameters**
- By default, run all input points in ascending $B_y$ order.
- Use the converged result for the immediately preceding input row as the initial parameters, if available in the output directory; otherwise start from zero amplitudes.
<br>


### Output

One NPZ file per calculated field point, including unconverged results:

```text
$OUT/points/point_By_<field>.npz
```

The filename encodes $B_y$ in atomic units to three decimal places, with `.` replaced by `p`; for example, `point_By_0p005.npz` for $B_y=0.005$.
<br>

**npz Format**
| Contents | Description |
| --- | --- |
| Total energy | Includes nuclear repulsion; Hartree |
| Observables | `kinetic_orbital_angular_momentum_y`, in $\hbar$ |
| Parameters and history | Final VQE parameters and optimization history |
| Calculation metadata | Frozen-core indices, implementation, excitation ordering, and convergence status |

Read results with `eclair.load_vqe_result`.
<br>

### Rerun

- Rerunning skips results with `success=True` and recomputes missing or unconverged points.
- Add `--field-index 0` to select a single input point; repeat the option to select several.
- After changing calculation settings, use a new output directory or add `--overwrite`; existing successful results are not checked against the new settings.
- Existing `point_XXX.npz` files, where `XXX` is the zero-based input row, are also recognized when the corresponding field-named file is absent.
