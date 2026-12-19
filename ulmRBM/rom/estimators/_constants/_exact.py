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
from .._mixins import _Exact
from ._interface import StabilityEstimator, ContinuityEstimator


def _warn_if_eigenvalue_problem(estimator: _Exact, B: ParametricOperator, constant: str):
    r"""
    Warn if the constant of ``B`` is computed by an eigenvalue problem in each evaluation.

    Parameters
    ----------
    estimator
        The exact estimator.
    B
        The operator.
    constant
        ``'stability'`` or ``'continuity'``.
    """
    method = getattr(B, f'_{constant}_method')
    if isinstance(method, str):
        OnlineEfficiencyWarning.issue(estimator.__class__.__name__, f"the {constant} constant of the operator is computed by an eigenvalue problem ('{method}') in each evaluation")


class ExactStability(_Exact, StabilityEstimator[Mu]):
    r"""
    The exact stability constant ``B.stability(mu)``.

    .. note::
        Online-efficient only if ``B.stability`` is fast, e.g. known analytically.
    """

    def __init__(self, B: ParametricOperator[Mu]):
        r"""

        Parameters
        ----------
        B
            The operator.
        """
        super().__init__(B)
        _warn_if_eigenvalue_problem(self, B, 'stability')

    def _exact(self, mu: Mu) -> float:
        return self.B.stability(mu)


class ExactContinuity(_Exact, ContinuityEstimator[Mu]):
    r"""
    The exact continuity constant ``B.continuity(mu)``.

    .. note::
        Online-efficient only if ``B.continuity`` is fast, e.g. known analytically.
    """

    def __init__(self, B: ParametricOperator[Mu]):
        r"""

        Parameters
        ----------
        B
            The operator.
        """
        super().__init__(B)
        _warn_if_eigenvalue_problem(self, B, 'continuity')

    def _exact(self, mu: Mu) -> float:
        return self.B.continuity(mu)
