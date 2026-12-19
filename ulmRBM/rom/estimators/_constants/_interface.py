"""
Interfaces of the estimators of stability and continuity constants.
"""

from __future__ import annotations

__all__ = [
    'StabilityEstimator',
    'ContinuityEstimator',
]

from ulmRBM.core import Mu

from .._mixins import _LowerBound, _UpperBound, _OperatorBased


class StabilityEstimator(_LowerBound[Mu], _OperatorBased[Mu]):
    r"""
    Lower bound :math:`\sigma_{\text{LB}}(\mu) \leq \sigma(\mu)` of the stability constant of a `ParametricOperator`, evaluated by ``estimator(mu)``,

    .. math::
        \sigma(\mu) = \inf_{u \in U \setminus \{0\}} \sup_{v \in V \setminus \{0\}}
        \frac{|\langle B(\mu)u, v \rangle_{V'\times V}|}{\|u\|_U\,\|v\|_V}.

    For Galerkin operators flagged ``coercive``, it is the coercivity constant instead, see `ParametricGalerkinOperator`.
    """


class ContinuityEstimator(_UpperBound[Mu], _OperatorBased[Mu]):
    r"""
    Upper bound :math:`\gamma_{\text{UB}}(\mu) \geq \gamma(\mu)` of the continuity constant of a `ParametricOperator`, evaluated by ``estimator(mu)``,

    .. math::
        \gamma(\mu) = \|B(\mu)\|_{\mathcal L(U,V')} =
        \sup_{u \in U \setminus \{0\}}\sup_{v \in V \setminus \{0\}}
        \frac{|\langle B(\mu)u, v \rangle_{V'\times V}|}{\|u\|_U\,\|v\|_V}.
    """
