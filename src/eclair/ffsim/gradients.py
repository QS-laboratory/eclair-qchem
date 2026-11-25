"""Analytic expectation gradients in the fixed electron-number sector."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from .ansatz import _ExcitationStep


def _radial_coefficients(radius: float) -> tuple[float, float]:
    """Return sin(r)/r and (r*cos(r)-sin(r))/r**3, including r=0.

    The series avoids both division by zero and cancellation near the origin.
    No radius clipping is used; the derivatives retain their small-r terms.
    """
    if radius < 1e-3:
        square = radius * radius
        return (
            1.0 + square * (-1.0 / 6.0 + square * (1.0 / 120.0 - square / 5040.0)),
            -1.0 / 3.0 + square * (1.0 / 30.0 + square * (-1.0 / 840.0 + square / 45360.0)),
        )
    sine = np.sin(radius)
    return sine / radius, (radius * np.cos(radius) - sine) / radius**3


def reverse_gradient(
    state: NDArray[np.complex128],
    operator: csr_matrix,
    steps: Sequence[_ExcitationStep],
    *,
    num_parameters: int,
    cartesian: bool = False,
) -> NDArray[np.float64]:
    r"""Differentiate a validated Hermitian expectation in layout order.

    ``state`` is the normalized final state after ``steps``. With
    psi_k = U_k psi_{k-1} and lambda_m = H psi_m, each component is
    2 Re <lambda_k | dU_k/dtheta | psi_{k-1}>. Applying U_k† to both
    vectors walks backward without storing a state for every step.
    Inputs are not modified; all state-sized work stays in the sector.

    For G = tau A - tau* A†, P = A†A + AA† and r = |tau|, the derivative
    in direction delta_tau is s delta_G - s t P + c t G, where
    t = Re(tau* delta_tau), s = sin(r)/r and c = (r cos(r)-sin(r))/r**3.
    At tau=0 this reduces to delta_G, giving both Cartesian directions.

    By default derivatives follow each step's original layout coordinates.
    With ``cartesian=True``, Polar entries instead differentiate imaginary
    and real amplitudes (in that order), at the same physical state. Trotter
    already uses these coordinates. The excitation product is unchanged.
    """
    gradient = np.zeros(num_parameters, dtype=float)
    if not steps:
        return gradient
    ket = np.array(state, dtype=complex, copy=True)
    adjoint = operator @ ket
    for step in reversed(steps):
        rotation = step.rotation
        amplitude = step.amplitude
        rotation.apply_in_place(ket, -amplitude)
        forward = rotation.operator @ ket
        backward = rotation.operator.rmatvec(ket)
        generator_state = amplitude * forward - amplitude.conjugate() * backward
        sinc, curvature = _radial_coefficients(abs(amplitude))

        if step.phase_index is None:
            directions = ((step.magnitude_index, step.phase),)
        elif cartesian:
            directions = ((step.phase_index, 1j), (step.magnitude_index, 1.0))
        else:
            directions = (
                (step.phase_index, 1j * amplitude),
                (step.magnitude_index, step.phase),
            )
        for index, direction in directions:
            radial_dot = (amplitude.conjugate() * direction).real
            derivative = sinc * (direction * forward - np.conj(direction) * backward)
            derivative[rotation.active] -= sinc * radial_dot * ket[rotation.active]
            derivative += curvature * radial_dot * generator_state
            gradient[index] += 2.0 * np.vdot(adjoint, derivative).real
        rotation.apply_in_place(adjoint, -amplitude)
    return gradient
