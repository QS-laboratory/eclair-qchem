"""Shared excitation labels for Polar and Trotter circuit tests."""

import pytest

from eclair.excitations import Excitation


EXCITATIONS = (
    pytest.param(Excitation((0,), (2,), 3), id="single"),
    pytest.param(Excitation((0, 2), (1, 3), 2), id="opposite-spin-double"),
    pytest.param(Excitation((0, 1), (2, 3), 4), id="same-spin-double"),
)
