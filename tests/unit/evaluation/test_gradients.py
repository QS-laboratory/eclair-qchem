"""Analytic gradients versus finite differences of independent dense energies."""

from types import SimpleNamespace

import numpy as np
import pytest

from eclair import ComplexUCCSDVQE
from eclair.circuits import build_uccsd_ansatz
from eclair.optimization import BFGSOptimizer
from tests.reference import central_difference, fermionic_matrix, ordered_state_function


def _reference_energy(problem, ansatz, *, coordinates="public"):
    data = problem.data
    matrix = fermionic_matrix(data.one_body_integrals, data.two_body_integrals)
    statevector = ordered_state_function(
        data.num_spatial_orbitals,
        data.num_electrons,
        [(e.occupied, e.virtual) for e in ansatz.excitations],
        ansatz.implementation,
        coordinates=coordinates,
    )

    def energy(parameters):
        state = statevector(parameters)
        return float(np.vdot(state, matrix @ state).real + data.nuclear_repulsion_energy)

    return energy


@pytest.mark.parametrize("implementation", ["polar", "trotter"])
def test_public_gradient_matches_independent_central_difference(
    interacting_problem, evaluator_type, implementation
):
    ansatz = build_uccsd_ansatz(
        2, (1, 1), implementation=implementation, excitation_ordering="pair_partitioned"
    )
    # Include a negative signed magnitude in the Polar case; do not canonicalize.
    values = np.array([0.27, 0.19, -0.41, -0.23, 0.52, 0.17])
    evaluator = evaluator_type(ansatz)
    actual = evaluator.gradient(values, interacting_problem.hamiltonian.qubit_hamiltonian)
    expected = central_difference(_reference_energy(interacting_problem, ansatz), values)

    assert np.all(np.isfinite(actual))
    assert np.max(np.abs(expected)) > 1e-4
    np.testing.assert_allclose(actual, expected, atol=3e-8, rtol=2e-6)


@pytest.mark.parametrize("phase_shift", [0.0, 0.7])
@pytest.mark.parametrize(
    "zero_excitations", [(2,), (0, 1, 2)], ids=["zero-double", "all-zero"]
)
def test_zero_polar_magnitudes_have_zero_phase_gradient_and_fixed_phase_radial_gradient(
    interacting_problem, evaluator_type, phase_shift, zero_excitations
):
    ansatz = build_uccsd_ansatz(2, (1, 1), implementation="polar")
    phase_indices = 2 * np.asarray(zero_excitations)
    radial_indices = phase_indices + 1
    values = np.array([0.31, 0.17, -0.47, -0.23, 1.13, 0.19])
    values[radial_indices] = 0.0
    values[phase_indices] += phase_shift
    energy = _reference_energy(interacting_problem, ansatz)
    actual = evaluator_type(ansatz).gradient(
        values, interacting_problem.hamiltonian.qubit_hamiltonian
    )
    expected = central_difference(energy, values)

    # A phase change at zero radius does not change the physical state.
    np.testing.assert_allclose(actual[phase_indices], 0.0, atol=2e-11, rtol=0)
    np.testing.assert_allclose(expected[phase_indices], 0.0, atol=2e-11, rtol=0)
    # The central difference crosses r=0 with the phase held fixed, using
    # signed radii. Do not clip negative radii or discard their signs.
    assert np.max(np.abs(expected[radial_indices])) > 1e-4
    np.testing.assert_allclose(
        actual[radial_indices], expected[radial_indices], atol=3e-8, rtol=2e-6
    )


def test_ffsim_cartesian_gradient_at_zero_is_independent_of_input_phases(
    interacting_problem,
):
    pytest.importorskip("ffsim")
    from eclair.ffsim import FfsimEvaluator

    ansatz = build_uccsd_ansatz(2, (1, 1), implementation="polar")
    evaluator = FfsimEvaluator(ansatz)
    origin = np.zeros(ansatz.num_parameters)
    expected = central_difference(
        _reference_energy(interacting_problem, ansatz, coordinates="cartesian"), origin
    )
    assert np.max(np.abs(expected[::2])) > 1e-4
    assert np.max(np.abs(expected[1::2])) > 1e-4
    for phases in ([0.0, 0.0, 0.0], [0.31, -0.47, 1.13]):
        public_parameters = origin.copy()
        public_parameters[::2] = phases
        actual = evaluator.gradient_cartesian(
            public_parameters, interacting_problem.hamiltonian.qubit_hamiltonian
        )
        np.testing.assert_allclose(actual, expected, atol=3e-8, rtol=2e-6)


@pytest.mark.parametrize("implementation", ["polar", "trotter"])
@pytest.mark.parametrize("zero_amplitudes", [False, True], ids=["complex", "zero"])
def test_solver_passes_analytic_gradient_in_the_bfgs_optimization_coordinates(
    interacting_problem, solver_type, implementation, zero_amplitudes, monkeypatch
):
    solver = solver_type(
        interacting_problem,
        implementation=implementation,
        ordering="pair_partitioned",
        optimizer="bfgs",
        optimizer_options={"maxiter": 1, "gtol": 1e-7},
    )
    initial = np.array([0.27, 0.19, -0.41, -0.23, 0.52, 0.17])
    if zero_amplitudes:
        initial[1::2] = 0.0
        if implementation == "trotter":
            initial[::2] = 0.0

    cartesian_polar = solver_type is not ComplexUCCSDVQE and implementation == "polar"
    expected_working = initial.copy()
    if cartesian_polar:
        expected_working[::2] = initial[1::2] * np.sin(initial[::2])
        expected_working[1::2] = initial[1::2] * np.cos(initial[::2])
    reference_energy = _reference_energy(
        interacting_problem, solver.ansatz,
        coordinates="cartesian" if cartesian_polar else "public",
    )
    calls = []

    def inspect_minimize(self, objective, parameters, *, jac=None):
        # Inspect the actual callable wired to BFGS without running an optimizer.
        assert callable(jac), "The VQE solver must provide its analytic gradient."
        np.testing.assert_allclose(parameters, expected_working, atol=2e-15, rtol=0)
        actual = jac(parameters)
        expected = central_difference(reference_energy, parameters)
        np.testing.assert_allclose(actual, expected, atol=3e-8, rtol=2e-6)
        value = objective(parameters)
        assert value == pytest.approx(reference_energy(parameters), abs=2e-11, rel=0)
        calls.append(True)
        return SimpleNamespace(
            parameters=np.array(parameters, copy=True), success=True,
            message="Gradient inspected; optimization not performed.",
            num_function_evaluations=1, num_iterations=0, history=(value,),
        )

    monkeypatch.setattr(BFGSOptimizer, "minimize", inspect_minimize)
    result = solver.run(initial_parameters=initial)
    assert calls == [True]
    assert result.energy == pytest.approx(reference_energy(expected_working), abs=2e-11, rel=0)
    if implementation == "polar":
        # Inputs and outputs stay in phase/magnitude form, including ffSim BFGS.
        initial_amplitudes = initial[1::2] * np.exp(1j * initial[::2])
        final_amplitudes = result.parameters[1::2] * np.exp(1j * result.parameters[::2])
        np.testing.assert_allclose(final_amplitudes, initial_amplitudes, atol=2e-14, rtol=0)
        assert np.all(result.parameters[1::2] >= 0.0)
    else:
        np.testing.assert_allclose(result.parameters, initial, atol=2e-14, rtol=0)
