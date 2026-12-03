# ECLAIR

*Exact circuit implementation of complex-parameterized fermionic excitations.*
<br>
<br>

## Overview

ECLAIR is a Python library for constructing UCCSD ansätze and performing VQE calculations using externally generated molecular-orbital (MO) integrals. It implements the fermionic single- and double-excitation unitaries

$$
\begin{aligned}
\mathcal{U}^{(sf)}_{ki}(\tau)
&= \exp[\tau \hat a_k^\dagger \hat a_i - \tau^* \hat a_i^\dagger \hat a_k],\\
\mathcal{U}^{(df)}_{klij}(\tau)
&= \exp[\tau \hat a_k^\dagger \hat a_l^\dagger \hat a_i \hat a_j - \tau^* \hat a_i^\dagger \hat a_j^\dagger \hat a_k \hat a_l],
\end{aligned}
$$

where $\tau$ is a complex-valued excitation amplitude.

Two circuit implementations are supported:

- **Polar factorization (`polar`):** The exact implementation proposed in the accompanying paper.
- **Trotterization (`trotter`):** The conventional first-order Trotterized implementation.

ECLAIR also supports the following functionalities:

- **Simulation:** Qiskit statevector simulation or ffsim evolution within a fixed electron-number sector.
- **Optimization:** Sequential optimization or BFGS via SciPy with analytic gradients.
- **Additional features:** Frozen-core reduction, evaluation of total energies and one-body observables, and NPZ save/load support.

ECLAIR requires externally generated electronic-structure data. All integrals and observables must share an orthonormal spatial-MO basis, orbital ordering, and phase convention. Two-electron integrals use physicist notation, and occupied MOs must precede virtual MOs within each spin block. Molecular orbital generation and integral evaluation are outside the scope of this library.
<br>
<br>

## Installation

Python **3.11+** or later is required.<br>
Download or clone this repository, then run from its root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -c "import eclair"
```
<br>

## Examples

Two examples corresponding to the numerical applications presented in the accompanying paper are provided in examples/, along with the corresponding input data in reference_data/. <br>
See the linked README files for execution instructions and data descriptions.

| Example | Description | Instructions | Reference Data |
| --- | --- | --- | --- |
| $\mathrm{BH}$ in a magnetic field | VQE calculations for $\mathrm{BH}$ at different magnetic-field strengths | [README](examples/bh_magnetic_field/README.md) | [README](reference_data/bh_magnetic_field/README.md) |
| $\mathrm{H}_6$ ring in a magnetic field | VQE calculations for $\mathrm{H}_6$ ring at varying magnetic-field angles and tests of orbital-phase invariance under random phase shifts | [README](examples/h6_ring_magnetic_field/README.md) | [README](reference_data/h6_ring_magnetic_field/README.md) |

<br>
<br>

## Citation

If you use ECLAIR, please cite the following paper:

Moeko Harada et al., "Exact and Efficient Quantum Circuits for Complex-Parameterized Fermionic Excitations",
[https://arxiv.org/abs/2612.03554](https://doi.org/10.48550/arXiv.2612.03554)
<br>
<br>

## License

This project is licensed under the MIT License.
See [LICENSE](LICENSE) for details.
