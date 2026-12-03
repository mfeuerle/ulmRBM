"""
Estimators for the residual-to-output constant of the output of interest.
"""

from __future__ import annotations

__all__ = [
    'OutputConstantEstimator',
    'ExactOutput',
    'StabilityOutput',
]

from abc import abstractmethod
from typing import TYPE_CHECKING
from warnings import warn

import numpy as np

from ulmRBM.core import NO_MU, Mu

from ._interface import ConstantEstimator, StabilityEstimator
from ._exact import _ExactEstimator

if TYPE_CHECKING:
    from ulmRBM.fom import FOM


class OutputConstantEstimator(ConstantEstimator[Mu]):
    r"""
    Base class for upper-bound estimators of the residual-to-output constant.

    For a `FOM` with system matrix :math:`B(\mu)` and output functional :math:`l(\mu)`, the
    residual-to-output constant is defined by

    .. math::
        c_l(\mu) = \sup_{u \in U \setminus \{0\}} \frac{|l(\mu) u|}{\|B(\mu) u\|_{V'}}
                 = \|B(\mu)^{-T} l(\mu)^T\|_V.

    It does not depend on the trial space norm and yields the output error bound

    .. math::
        |s(\mu) - s_N(\mu)| \leq c_l(\mu) \|r(\mu)\|_{V'},

    see `ROM.output_error_bound`. For several outputs, i.e. :math:`l(\mu) \in \mathbb{R}^{p \times n}`,
    the constant is computed for each output separately.

    In contrast to the other estimators, :attr:`B` is the full-order model (and not only its operator),
    as the output functional is required. Subclasses only need to implement :meth:`upper_bound`; the
    default :meth:`__call__` returns that upper bound.
    """

    B: FOM[Mu]
    """The full-order model whose residual-to-output constant is estimated."""

    def __init__(self, fom: FOM[Mu]):
        r"""
        Args:
            fom:
                Full-order model with output functional ``fom.l``.
        """
        if fom.l is None:
            raise ValueError("The full-order model has no output functional.")
        super().__init__(fom)

    @abstractmethod
    def upper_bound(self, mu: Mu) -> float | np.ndarray:
        r"""
        Upper bound for the residual-to-output constant :math:`c_l(\mu)`.

        Args:
            mu:
                Parameter value :math:`\mu`.

        Returns:
            Upper bound :math:`c_{l,\text{UB}}(\mu)`, a float for a single output (``fom.l(mu)`` is a vector)
            and an array of shape ``(p,)`` for ``p`` outputs.
        """
        ...

    def __call__(self, mu: Mu) -> float | np.ndarray:
        rf"""{OutputConstantEstimator.upper_bound.__doc__}"""
        return self.upper_bound(mu)

    def _bind_stability(self, stability: StabilityEstimator[Mu] | None):
        r"""
        Called by the `ROM` on construction with its stability estimator. Does nothing by default.
        """
        pass

    @staticmethod
    def _per_output(value: np.ndarray, l: np.ndarray) -> float | np.ndarray:
        r"""Return a float for a single output functional (``l.ndim == 1``), otherwise the array."""
        return float(np.reshape(value, -1)[0]) if l.ndim == 1 else np.reshape(value, -1)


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


class StabilityOutput(OutputConstantEstimator[Mu]):
    r"""
    Upper bound of the residual-to-output constant via a stability estimator.

    Uses :math:`c_l(\mu) \leq \|l(\mu)\|_{U'} / \sigma(\mu) \leq \|l(\mu)\|_{U'} / \sigma_{\text{LB}}(\mu)`
    with a lower bound :math:`\sigma_{\text{LB}}(\mu)` of the stability constant, see `StabilityEstimator`.

    If the trial space inner product ``fom.U`` is parameter independent, :math:`\|l(\mu)\|_{U'}` is
    evaluated online-efficiently using the affine decomposition of :math:`l(\mu)`. Otherwise, it is
    evaluated by the full-order model (not online-efficient), and a warning is issued on construction.

    The estimator itself stores no offline data; to enrich it, update its stability estimator, e.g.
    via `ROM.update_estimators` (which updates the stability estimator only once, even if it is shared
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
