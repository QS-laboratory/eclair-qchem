"""Optional fixed-particle-number simulation of ECLAIR's ordered ansatz.

Install ``eclair-qchem[ffsim]`` on Python >= 3.11 to use this entry point.
The ordinary ``eclair`` API does not import this package.
"""

from .ansatz import FfsimUCCSDAnsatz
from .evaluator import FfsimEvaluation, FfsimEvaluator
from .solver import FfsimComplexUCCSDVQE

__all__ = [
    "FfsimComplexUCCSDVQE",
    "FfsimEvaluation",
    "FfsimEvaluator",
    "FfsimUCCSDAnsatz",
]
