"""
Exact stability and continuity constants.
"""

from __future__ import annotations

__all__ = [
    'ExactStability',
    'ExactContinuity',
]


from ulmRBM.core import Mu
from ulmRBM.fom import ParametricOperator

from ..._utils import OnlineEfficiencyWarning
from ._interface import StabilityEstimator, ContinuityEstimator, TwoSidedConstantEstimator


class _ExactEstimator(TwoSidedConstantEstimator[Mu]):
    r"""
    Common base class for estimators that return the exact constant.
    """
    
    _constant: str
    r"""The constant of the operator, ``'stability'`` or ``'continuity'``."""
    
    def __init__(self, B: ParametricOperator[Mu]):
        r"""

        Parameters
        ----------
        B
            Operator for which to estimate the constant.
        """
        super().__init__(B)
        method = getattr(B, f'_{self._constant}_method')
        if isinstance(method, str):
            OnlineEfficiencyWarning.issue(self.__class__.__name__, f"the {self._constant} constant of the operator is computed by an eigenvalue problem ('{method}') in each evaluation")
    
    def upper_bound(self, mu: Mu) -> float:
        return self.__call__(mu)
    
    def lower_bound(self, mu: Mu) -> float:
        return self.__call__(mu)
    
    def gap(self, mu: Mu, rel: bool = True, abs: bool = False) -> float | tuple[float, float]:
        if rel+abs == 0: return []
        if rel+abs == 1: return 0.0
        return 0.0, 0.0
    
class ExactStability(_ExactEstimator[Mu], StabilityEstimator[Mu]):
    r"""
    Uses the exact stability constant.
    
    The stability constant estimator :math:`\hat\sigma(\mu)` is given by the exact stability constant of the full-order model.
    
    .. note::
        The estimator is online-efficient if the exact stability constant of the `ParametricOperator` can be evaluated fast via custom functions (e.g. if the constants are known analytically).
    """
    
    _constant = 'stability'
    
    def __call__(self, mu: Mu) -> float:
        return self.B.stability(mu)
    
class ExactContinuity(_ExactEstimator[Mu], ContinuityEstimator[Mu]):
    r"""
    Uses the exact continuity constant.
    
    The continuity constant estimator :math:`\hat\sigma(\mu)` is given by the exact continuity constant of the full-order model.
    
    .. note::
        The estimator is online-efficient if the exact continuity constant of the `ParametricOperator` can be evaluated fast via custom functions (e.g. if the constants are known analytically).
    """
    
    _constant = 'continuity'
    
    def __call__(self, mu: Mu) -> float:
        return self.B.continuity(mu)
