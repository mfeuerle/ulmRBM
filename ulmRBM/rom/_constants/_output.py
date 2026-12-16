"""
Upper bound of the residual-to-output constant via a stability estimator.
"""

from __future__ import annotations

__all__ = [
    'StabilityOutput',
]

from typing import TYPE_CHECKING
from warnings import warn

import numpy as np

from ulmRBM.core import NO_MU, Mu

from ._interface import ConstantEstimator, StabilityEstimator, OutputConstantEstimator

if TYPE_CHECKING:
    from ulmRBM.fom import FOM


class StabilityOutput(OutputConstantEstimator[Mu]):
    r"""
    Upper bound of the residual-to-output constant via a stability estimator.

    Uses :math:`c_l(\mu) \leq \|l(\mu)\|_{U'} / \sigma(\mu) \leq \|l(\mu)\|_{U'} / \sigma_{\text{LB}}(\mu)`
    with a lower bound :math:`\sigma_{\text{LB}}(\mu)` of the stability constant, see `StabilityEstimator`.

    If the trial space inner product ``fom.U`` is parameter independent, :math:`\|l(\mu)\|_{U'}` is
    evaluated online-efficiently using the affine decomposition of :math:`l(\mu)`. Otherwise, it is
    evaluated by the full-order model (not online-efficient), and a warning is issued on construction.

    The estimator itself stores no offline data; to enrich it, enrich its stability estimator, e.g.
    via `ROM.update_estimators` (which enriches the stability estimator only once, even if it is shared
    with the `ROM`).
    """

    stability: StabilityEstimator[Mu] | None
    r"""Stability estimator :math:`\sigma_{\text{LB}}(\mu)`. If ``None``, the `ROM` provides its own on construction."""

    online_efficient: bool
    r"""Whether :math:`\|l(\mu)\|_{U'}` is evaluated online-efficiently."""

    def __init__(self, fom: FOM[Mu], stability: StabilityEstimator[Mu] | None = None):
        r"""
        Args:
            fom:
                Full-order model with output functional ``fom.l``.
            stability:
                Estimator for the stability constant of ``fom``. If ``None``, the stability estimator of the
                `ROM` this estimator is passed to is used.
        """
        super().__init__(fom)
        if stability is not None and stability.B is not fom:
            raise ValueError("The fom of the stability estimator does not match the fom of the output estimator.")
        self.stability = stability

        self.online_efficient = not fom.U.is_parametric
        if self.online_efficient:
            n = fom.U.shape[0]
            L = np.stack([np.asarray(l_q).reshape(n, -1) for l_q in fom.l.data], axis=1)  # (n, Q_l, p)
            Z = fom.U.dual.riesz(NO_MU, L.reshape(n, -1)).reshape(L.shape)
            self._G = np.einsum('nqi,nri->iqr', L, Z)  # Gram matrices (l_q, l_r)_{U'} for each output
        else:
            warn("The dual norm of the output functional is not affine as the FOM has a parameter-dependent trial space inner product. Thus, StabilityOutput is not online-efficient.", UserWarning)

    def _bind_stability(self, stability: StabilityEstimator[Mu] | None):
        if self.stability is not None:
            return
        if stability is None:
            raise ValueError("StabilityOutput requires a stability estimator: pass one to StabilityOutput or to the ROM.")
        self.stability = stability

    def _update_targets(self) -> list[ConstantEstimator]:
        return [] if self.stability is None else self.stability._update_targets()

    def dual_norm_output(self, mu: Mu) -> float | np.ndarray:
        r"""
        Dual norm :math:`\|l(\mu)\|_{U'}` of the output functional (per output).

        Args:
            mu:
                Parameter value :math:`\mu`.
        """
        l = self.B.l
        if self.online_efficient:
            theta = np.array([theta_q(mu) for theta_q in l.theta]).reshape(-1)
            value = np.sqrt(np.abs(np.einsum('q,iqr,r->i', theta, self._G, theta)))
            return float(value[0]) if np.ndim(l.data[0]) == 1 else value
        l_mu = l(mu)
        return self._per_output(self.B.U.dual.norm(mu, l_mu), l_mu)

    def upper_bound(self, mu: Mu) -> float | np.ndarray:
        if self.stability is None:
            raise ValueError("StabilityOutput has no stability estimator: pass one to StabilityOutput or to the ROM.")
        beta = self.stability.lower_bound(mu)
        value = self.dual_norm_output(mu)
        if beta <= 0:  # no positive lower bound of the stability constant, no bound
            return value * np.inf if isinstance(value, np.ndarray) else np.inf
        return value / beta
