"""
Exact stability, continuity and residual-to-output constants.
"""

from __future__ import annotations

__all__ = [
    'ExactStability',
    'ExactContinuity',
    'ExactOutput',
]

import numpy as np

from ulmRBM.core import Mu

from ._interface import ConstantEstimator, StabilityEstimator, ContinuityEstimator, EfficientConstantEstimator, OutputConstantEstimator


class _ExactEstimator(EfficientConstantEstimator[Mu]):
    r"""
    Common base class for estimators that return the exact constant.
    """
    
    def upper_bound(self, mu: Mu) -> float:
        return self.__call__(mu)
    
    def lower_bound(self, mu: Mu) -> float:
        return self.__call__(mu)
    
    def error_bound(self, mu: Mu, rel: bool = True, abs: bool = False, lb: float = None, ub: float = None) -> float | tuple[float, float]:
        if rel+abs == 0: return []
        if rel+abs == 1: return 0.0
        return 0.0, 0.0
    
class ExactStability(_ExactEstimator[Mu], StabilityEstimator[Mu]):
    r"""
    Uses the exact stability constant.
    
    The stability constat estimator :math:`\hat\sigma(\mu)` is given by the exact stability constant of the full-order model.
    
    The estimator is online-efficient if the exact stability constant of the `ParametricOperator` can be evaluated fast via custom functions (e.g. if the constants are known analytically).
    """
    
    def __call__(self, mu: Mu) -> float:
        return self.B.stability(mu)
    
class ExactContinuity(_ExactEstimator[Mu], ContinuityEstimator[Mu]):
    r"""
    Uses the exact continuity constant.
    
    The continuity constat estimator :math:`\hat\sigma(\mu)` is given by the exact continuity constant of the full-order model.
    
    The estimator is online-efficient if the exact continuity constant of the `ParametricOperator` can be evaluated fast via custom functions (e.g. if the constants are known analytically).
    """
    
    def __call__(self, mu: Mu) -> float:
        return self.B.continuity(mu)


class ExactOutput(_ExactEstimator[Mu], OutputConstantEstimator[Mu]):
    r"""
    Uses the exact residual-to-output constant.

    The constant :math:`c_l(\mu) = \|z(\mu)\|_V` is evaluated by solving the transposed system
    :math:`B(\mu)^T z(\mu) = l(\mu)^T` with the solver of the full-order model.

    This estimator is not online-efficient, as it requires a full-order solve for every evaluation.

    It holds no offline data, so `ROM.update_estimators` does not update it (``_update_targets`` is empty).
    """

    def _update_targets(self) -> list[ConstantEstimator]:
        return []

    def __call__(self, mu: Mu) -> float | np.ndarray:
        fom = self.B
        l = fom.l(mu)
        z = fom.solver(fom.B(mu), l, transpose=True)
        return self._per_output(fom.V.norm(mu, z), l)
