# H6 ring in a magnetic field

Complex UCCSD/VQE calculations of total energy and kinetic orbital angular momentum, with an optional random-MO-phase test.


## Model

<img src="H6_ring_model.png" alt="H6 ring geometry and magnetic-field direction" align="right" width="330" />

A neutral $\mathrm{H}_6$ molecule arranged as a regular hexagon in the $xy$ plane, centered at the origin.
A uniform magnetic field is rotated by varying its polar angle $\theta$ at fixed strength and azimuth $\phi$.

Complex UCCSD/VQE gives the total energy and the kinetic orbital angular momentum along the polar-angle direction.

<br clear="all" />

**Hamiltonian** (atomic units)

$$
\begin{aligned}
\hat{H}(\mathbf{B})
&= \hat{H}_0
+ \frac{1}{2}\mathbf{B}\cdot\hat{\mathbf{L}}
+ \frac{1}{8}\sum_{i=1}^{6}\left|\mathbf{B}\times\mathbf{r}_i\right|^2, \\
\hat{\mathbf{L}}
&= \sum_{i=1}^{6}\mathbf{r}_i\times(-i\nabla_i).
\end{aligned}
$$

Here $\hat{H}_0$ is the field-free Coulomb Hamiltonian, including nuclear repulsion.
The magnetic terms are orbital Zeeman and diamagnetic contributions; spin Zeeman is omitted.

**Observables**
The ground state energy and the kinetic angular momentum:
$$
E = \langle\Psi|\hat{H}(\mathbf{B})|\Psi\rangle, 
\langle\hat{\Lambda}_\theta\rangle= \langle\Psi|\mathbf{e}_\theta\cdot\hat{\boldsymbol{\Lambda}}|\Psi\rangle,
$$
where 
$$
\hat{\boldsymbol{\Lambda}}= \sum_{i=1}^{6}\mathbf{r}_i\times
\left(-i\nabla_i+\frac{1}{2}\mathbf{B}\times\mathbf{r}_i\right), \mathbf{e}_\theta= (\cos\theta\cos\phi,\cos\theta\sin\phi,-\sin\theta).
$$

**Calculation settings**

- **Geometry:** Hexagon side length $2.4\,a_0$; fixed nuclear positions.
- **Origins:** Gauge and angular-momentum origins at the center of the ring.
- **Basis:** London/GIAO STO-3G.
- **Electrons:** 6 spatial MOs; $(N_\alpha,N_\beta)=(3,3)$; no frozen orbitals.
- **Magnetic field:** $\mathbf{B}(\theta)=B_0(\sin\theta\cos\phi,\sin\theta\sin\phi,\cos\theta)$, with $B_0=\sqrt{0.17}$ a.u. and $\phi=15^\circ$.
- **Ansatz:** Complex UCCSD; 117 complex amplitudes / 234 real parameters; `spin_blocks` ordering.
- **Implementations:** **Polar** uses exact excitation rotations; **Trotter** uses first-order splitting, applying imaginary then real factors.


## Run

#### Input and setup

The reference data contain RHF molecular orbitals, one- and two-electron integrals, and kinetic angular momentum matrices generated with [BAGEL](https://github.com/qsimulate-open/bagel) and a custom export API.
See the [reference-data README](../../reference_data/h6_ring_magnetic_field/README.md) for the data format.

The examples below use ffSim and BFGS; ffSim requires Python 3.11+.
All commands are assumed to run from the repository root. 
`REF` and `OUT` in the tables denote the repository-relative paths below.

```bash
REF=reference_data/h6_ring_magnetic_field
OUT=examples/output/h6_ring_magnetic_field
```

#### Optimization

Select the method with `--optimizer`.

| Value | Method and convergence | Main options |
| --- | --- | --- |
| `sequential` | Gradient-free sweeps; convergence uses the energy change between completed sweeps. | `--energy-tolerance`; `--maxiter` counts sweeps |
| `bfgs` | SciPy BFGS with analytic gradients from adjoint differentiation; accepts SciPy convergence or a final gradient norm ≤ `10 × gtol`. | `--gradient-tolerance` sets `gtol`; `--maxiter` counts iterations |
<br>

### 1. Run the original VQE

**Script:** [run_h6_ring_magnetic_field_vqe.py](run_h6_ring_magnetic_field_vqe.py) <br>
Run original VQE without any additional phases.
It saves the lowest-energy converged result, or the lowest-energy failed result if none converges.

```bash
python examples/h6_ring_magnetic_field/run_h6_ring_magnetic_field_vqe.py \
  --reference-directory "$REF" --output-directory "$OUT/original_vqe" \
  --implementation both --solver ffsim --optimizer bfgs
```
<br>

| Option | Values | Default | Purpose |
| --- | --- | --- | --- |
| `--reference-directory` | Directory | `REF` | Read `input_data.npz` and `metadata.json` |
| `--output-directory` | Directory | `OUT` | Set the result root; the command above uses `OUT/original_vqe` |
| `--implementation` | `polar`, `trotter`, `both` | `both` | Choose excitation implementation(s) |
| `--solver` | `qiskit`, `ffsim` | `qiskit` | Choose the simulation backend |
| `--optimizer` | `sequential`, `bfgs` | `sequential` | Sequential optimization or BFGS with analytic gradients |
| `--random-starts` | `0`, `1` (examples) | `1` | `0`: zero amplitudes only; `1`: zero amplitudes plus one small random start, $\tau=0.05(x+iy)$, where $x,y$ are independent standard normal variables. |
| `--seed` | Integer | `20261001` | Seed for generating random initial VQE amplitudes when `--random-starts > 0`. |
| `--theta-index` / `--theta-degrees` | Integer index / angle | All angles | Select reference points; repeat either option, without duplicates; do not mix them |
| `--maxiter` | Integer | `1500` | Iterations per optimization; sweeps for sequential |
| `--energy-tolerance` | Float (Ha) | `1e-7` | Sequential energy-change tolerance |
| `--gradient-tolerance` | Float | `1e-7` | BFGS `gtol` |
<br>

**Output:** `$OUT/original_vqe/<implementation>/points/point_XXX.npz`, where `XXX` is the zero-based reference row index.

- Contains total energy, observables, final parameters, optimization history, frozen-core indices, implementation, ordering, and convergence status. 
- Read with `eclair.load_vqe_result`.
<br>


### 2. Prepare random MO phases

**Script:** [run_h6_ring_mo_phase_test.py](run_h6_ring_mo_phase_test.py) <br>
First, run this scripts with `--prepare-phases` creates or validates the shared phase file, then exits without running VQE. This flag is off by default.

```bash
python examples/h6_ring_magnetic_field/run_h6_ring_mo_phase_test.py \
  --prepare-phases --phase-file "$OUT/random_phases.npz" \
  --num-samples 1024 --phase-seed 20260904
```
<br>

| Option | Values | Default | Purpose |
| --- | --- | --- | --- |
| `--phase-file` | `.npz` path | `OUT/random_phases.npz` | Save or reuse the shared phases |
| `--num-samples` | Integer | `1024` | Number of phase samples per angle |
| `--phase-seed` | Integer | `20260904` | Phase-generation seed |
<br>

**Output:** `$OUT/random_phases.npz`, a single NPZ file containing:

- `phases`: a float64 array of shape `(M,6)` in radians, where `M` is `--num-samples`.
- `metadata_json`: a JSON string stored inside the NPZ, recording sample count, seed, RNG, units, MO indices/reference MO, and NumPy version.

The first MO phase is zero; the same `M` samples are shared across angles and implementations. 
<br>


### 3. Run the random phase test

**Script:** [run_h6_ring_mo_phase_test.py](run_h6_ring_mo_phase_test.py) <br>
Then, run this script again without `--prepare-phases`. 
It maps each converged original solution to the sampled MO phases and reoptimizes independently, without additional random starts.
The mapping preserves the physical state for Polar; Trotter generally needs reoptimization.
<br>

```bash
python examples/h6_ring_magnetic_field/run_h6_ring_mo_phase_test.py \
  --reference-directory "$REF" --original-directory "$OUT/original_vqe" \
  --phase-file "$OUT/random_phases.npz" --output-directory "$OUT/random_phase_test" \
  --implementation trotter --solver ffsim --optimizer bfgs
```
<br>

| Option | Values | Default | Purpose |
| --- | --- | --- | --- |
| `--reference-directory` | Directory | `REF` | Use the same input as the original results |
| `--original-directory` | Directory | `OUT/original_vqe` | Read converged `<implementation>/points/point_XXX.npz` files |
| `--output-directory` | Directory | `OUT/random_phase_test` | Set the phase-result root |
| `--implementation` | `polar`, `trotter`, `both` | `trotter` | Select implementations with matching original results |
| `--solver` | `qiskit`, `ffsim` | `ffsim` | Choose the simulation backend |
| `--optimizer` | `sequential`, `bfgs` | `bfgs` | Choose the optimization algorithm |

- Use the same `--phase-file`, `--num-samples`, and `--phase-seed` as step 2; their defaults are unchanged.
- Angle selectors, `--maxiter`, and both tolerance options work as in step 1, with the same defaults. Phase-run settings are independent of the original run.
- For a single angle, pass `--theta-index 0` to steps 1 and 3. Array jobs must use distinct angles/implementations.
<br>

**Output:** `$OUT/random_phase_test/<implementation>/points/point_XXX.npz`, containing all samples for one angle.
- Energies include nuclear repulsion (Ha); angular momenta are in ℏ. 
- Saved statistics exclude the original result and are null if any sample fails.
<br>

<details>
<summary>Result NPZ schema</summary>

`M` is the sample count; JSON fields are scalar strings.

| Key | Shape / meaning |
| --- | --- |
| `theta_index`, `theta_degrees` | Scalars identifying the reference angle |
| `sample_indices`, `phases` | `(M,)`, `(M,6)`; shared phase-file row indices and phases in radians |
| `energies` | `(M,)`; total energies in Ha |
| `observable_names`, `observable_values` | `(4,)`, `(M,4)`; kinetic angular momentum in x/y/z/θ order, in ℏ |
| `parameters` | `(M,234)`; per excitation: Polar `(arg τ mod 2π, abs τ)`, Trotter `(Im τ, Re τ)` |
| `success`, `messages` | `(M,)` each; convergence flags and optimizer messages |
| `num_iterations`, `num_function_evaluations` | `(M,)` each; unavailable counts are `-1` |
| `original_energy`, `original_observable_values`, `original_parameters` | Scalar, `(4,)`, `(234,)`; original values before rephasing |
| `metadata_json` | Configuration, source paths, phase/parameter metadata, reference bitstring, validation differences, units, and NumPy version |
| `statistics_json` | Completion status, successful-sample count, failed indices, units, and energy/observable statistics; `statistics` is null if any sample fails |
<br>

Read with NumPy:

```python
import json
import numpy as np

with np.load("point_000.npz", allow_pickle=False) as result:
    energies = result["energies"]
    success = result["success"]
    statistics = json.loads(str(result["statistics_json"]))
```
</details>
<br>

### 4. Export statistics (optional)

**Script:** [analyze_random_phase_test.py](analyze_random_phase_test.py) <br>
To summarize the run above, it exports one CSV row per angle, sorted by `theta_degrees`. It uses file-level settings, not CLI options.

```bash
python examples/h6_ring_magnetic_field/analyze_random_phase_test.py
```
<br>

| Setting | Default path |
| --- | --- |
| `INPUT_DIRECTORY` | `examples/output/h6_ring_magnetic_field/random_phase_test/trotter/points` |
| `OUTPUT_FILE` | `examples/output/h6_ring_magnetic_field/h6_ring_random_phase_test_trotter_statistics.csv` |
<br>

**Output:**
| CSV columns | Meaning |
| --- | --- |
| `theta_degrees`, `num_samples` | Angle and sample count |
| `energy_ha_{median,p16,p84,minimum,maximum}` | Five total-energy statistics (Ha) |
| `kin_ang_mo_hbar_{median,p16,p84,minimum,maximum}` | Five `Λ_θ` statistics (ℏ) |

- `p16`/`p84` are sample quantiles. All random samples, including index 0, are included; separate `original_*` values are excluded.
- **The analyzer does not check `success`: it recomputes statistics from all samples.** Check convergence before interpreting the CSV.
<br>


### Rerun

- Compatible successful points are skipped; compatible failed points are recomputed. Nonconvergence returns exit code 1.
- Original VQE reuse checks NPZ compatibility and convergence only; phase-test reuse also checks its saved configuration.
- `--overwrite` (default: off) recomputes selected results; use it or a new output directory for mismatched/incomplete files. It never replaces shared phases.
- A new phase seed or sample count requires a new phase filename and matching options in steps 2 and 3.
- Phase results are saved after all samples finish; interrupted angles restart in full.
- Both calculation scripts support `--help`. Output paths do not change automatically with other options.
