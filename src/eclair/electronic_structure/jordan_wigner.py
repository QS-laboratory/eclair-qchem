"""Jordan-Wigner mapping with explicit register-length preservation."""

from __future__ import annotations

from numbers import Real

import numpy as np
from qiskit.quantum_info import SparsePauliOp
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.second_q.operators import FermionicOp


def jordan_wigner_map(
    operator: FermionicOp,
    *,
    coefficient_threshold: float = 1.0e-12,
) -> SparsePauliOp:
    """Map spin-orbital index ``p`` directly to Qiskit qubit index ``p``.

    Qiskit displays qubit 0 at the right-hand side of Pauli labels and
    bitstrings, while statevector array indices use it as the least significant
    bit. This function does not reverse or otherwise reorder the register.
    """

    if not isinstance(operator, FermionicOp):
        raise TypeError("operator must be a FermionicOp instance.")
    if isinstance(coefficient_threshold, (bool, np.bool_)) or not isinstance(
        coefficient_threshold, Real
    ):
        raise TypeError("coefficient_threshold must be a non-negative real number.")
    threshold = float(coefficient_threshold)
    if not np.isfinite(threshold) or threshold < 0.0:
        raise ValueError("coefficient_threshold must be finite and non-negative.")

    register_length = operator.register_length
    mapped = JordanWignerMapper().map(
        operator,
        register_length=register_length,
    ).simplify(atol=threshold)
    if mapped.num_qubits != register_length:
        raise RuntimeError(
            "Jordan-Wigner mapping changed the register length: "
            f"expected {register_length}, got {mapped.num_qubits}."
        )
    return mapped
