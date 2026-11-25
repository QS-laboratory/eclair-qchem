# Qiskit ffsim option

## Usage

Use `FfsimComplexUCCSDVQE` like `ComplexUCCSDVQE`, with the same
`ElectronicStructureProblem`, optimizer options, and `VQEResult` format.
The `evaluation` argument is not supported.

Given an existing `problem`:

```python
from eclair.ffsim import FfsimComplexUCCSDVQE

solver = FfsimComplexUCCSDVQE(
    problem,
    implementation="polar",  # or "trotter"
    optimizer="bfgs",
    optimizer_options={"maxiter": 1500, "gtol": 1e-7},
)
result = solver.run(initial_parameters=None)
```

## Polar with BFGS

With `implementation="polar"` and `optimizer="bfgs"`, optimization uses
`(imaginary part, real part)` pairs internally. Initial parameters, callback
parameters, and final result parameters retain the public `(phase, magnitude)`
format.

## Qiskit circuit support

The ffsim backend builds operations from ECLAIR's excitation order and parameter
metadata. Arbitrary edits to `ansatz.circuit`, such as adding gates, are neither
converted nor detected; use the standard ECLAIR Polar or Trotter ansatz.
