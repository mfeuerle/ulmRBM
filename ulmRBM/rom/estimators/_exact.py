"""
Exact stability and continuity constants and the exact dual error.
"""

from __future__ import annotations

__all__ = [
    'ExactStability',
    'ExactContinuity',
    'ExactDualError',
]

from typing import TYPE_CHECKING

import numpy as np

from ulmRBM.core import Mu, Vector
from ulmRBM.affine import AffineLinear
from ulmRBM.fom import ParametricOperator

from .._utils import OnlineEfficiencyWarning
from .._norms import _NormEvaluator, _FullNormEvaluator
from ._base import _Exact, StabilityEstimator, ContinuityEstimator
from ._dual_errors import DualErrorEstimator

if TYPE_CHECKING:
    from ulmRBM.fom import FOM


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


class ExactDualError(_Exact, DualErrorEstimator[Mu]):
    r"""
    The exact value of :math:`\|B(\mu)^{-*} l(\mu) - W v\|_V`, computed in each evaluation with a solve with :math:`B(\mu)^*` by the full-order model (see `ParametricOperator.solve`). Not online-efficient, mainly a reference.
    """

    def __init__(self, fom: FOM[Mu]):
        r"""

        Parameters
        ----------
        fom
            Full-order model, needs an output functional ``fom.l``.
        """
        super().__init__(fom)
        OnlineEfficiencyWarning.issue("ExactDualError", "it solves a full-order system in each evaluation")
        self._norm: _NormEvaluator[Mu] = _FullNormEvaluator(fom._natural_norm().dual, fom.l, fom.B.T)
        r"""Evaluator of :math:`\|B(\mu)^{-*} l(\mu) - W v\|_V`."""

    def _reset_basis(self):
        self._norm.reset_basis()

    def _add_basis(self, basis: Vector | AffineLinear[Mu, Vector]):
        self._norm.add_basis(basis)

    def _rotate_basis(self, rotation: np.ndarray):
        self._norm.rotate_basis(rotation)

    def _exact(self, mu: Mu, v: Vector | int | str = 0) -> float | np.ndarray:
        return self._norm(mu, self._coefficients(v))
