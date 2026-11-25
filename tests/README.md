# Tests

From the repository root, with the project environment activated:

```bash
python -m pip install -e '.[test,ffsim]'
python -m pytest tests
```

- **Optional backend:** ffsim requires Python 3.11+. If it is not installed,
  ffsim-dependent cases are skipped.
- **Test data:** deterministic artificial systems; no BH/H6 data or saved
  calculation results are required.
- **References:** circuit and Hamiltonian matrices are built independently.
  Gradients are compared with central differences of independent matrix
  energies; VQE uses an independently solved noninteracting system.
