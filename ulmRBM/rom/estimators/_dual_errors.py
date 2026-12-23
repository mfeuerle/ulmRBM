r"""
Estimators of the error of the dual solution, used by output error estimators: the interface and the bound by a stability estimator.
"""

from __future__ import annotations

__all__ = [
    'DualErrorEstimator',
    'StabilityDualError',
]

from typing import TYPE_CHECKING

import numpy as np

from ulmRBM.core import Mu, Vector
from ulmRBM.affine import AffineLinear

from .._utils import _BasisFollower, _quotient, OnlineEfficiencyWarning
from .._norms import _NormEvaluator, _FullNormEvaluator, _AffineNormEvaluator
from ._base import _Enrichable, _UpperBound, _Assessable, _OperatorBased

if TYPE_CHECKING:
    from ulmRBM.fom import FOM
    from ulmRBM.rom.estimators import StabilityEstimator


class DualErrorEstimator(_UpperBound[Mu], _OperatorBased[Mu], _BasisFollower[Mu]):
    r"""
    Upper bound of

    .. math::
        \|B(\mu)^{-*} l(\mu) - W v\|_V

    with the operator :math:`B(\mu)` and output functional :math:`l(\mu)` of a full-order model ``B``, a basis :math:`W` and coefficients :math:`v`, evaluated by ``estimator(mu, v)``:

    - ``v``: coefficients of shape ``(N,)``, or ``(N, p)`` for :math:`l(\mu)` of shape ``(n, p)``, i.e. :math:`p` outputs, each bounded separately,
    - ``0`` (default): the bound of :math:`\|B(\mu)^{-*} l(\mu)\|_V`,
    - ``'min'``: the bound of :math:`\min_v \|B(\mu)^{-*} l(\mu) - W v\|_V`.

    The basis :math:`W` starts empty and is controlled by :meth:`add_basis`, :meth:`rotate_basis` and :meth:`reset_basis`, usually following a basis of a reduced-order model.

    **Online efficiency.** It holds :math:`B(\mu)^{-*} l(\mu) - W v = B(\mu)^{-*} (l(\mu) - B(\mu)^* W v)`. Subclasses bound this with norms of :math:`l(\mu) - B(\mu)^* W v`, which is affine in :math:`\mu`; for parameter-independent inner products, its norms are evaluated from the inner products of the affine terms, precomputed for the current basis.

    Subclasses implement ``_upper_bound(mu, v=0)``, with ``v`` processed by ``_coefficients``, and the basis :math:`W` in ``_reset_basis``, ``_add_basis`` and ``_rotate_basis``.
    """

    def __init__(self, fom: FOM[Mu]):
        r"""

        Parameters
        ----------
        fom
            Full-order model, needs an output functional ``fom.l``.
        """
        if getattr(fom, 'l', None) is None:
            raise ValueError("The full-order model has no output functional.")
        _OperatorBased.__init__(self, fom)
        _BasisFollower.__init__(self)

    def _coefficients(self, v: Vector | int | str) -> Vector | str | None:
        r"""
        Check the argument ``v`` of ``estimator(mu, v)`` and assemble the basis.

        Parameters
        ----------
        v
            Coefficients, ``0`` or ``'min'``.

        Returns
        -------
        The coefficients as array, ``None`` for ``0`` and ``'min'`` for ``'min'``.
        """
        if isinstance(v, str):
            if v != 'min':
                raise ValueError(f"Invalid value v={v!r}, expected 0, 'min' or an array of coefficients.")
            x = v
        elif np.isscalar(v) and v == 0:
            x = None
        else:
            x = np.asarray(v)
            if x.shape[0] != self._basis_size:
                raise ValueError(f"v has {x.shape[0]} coefficients, but the basis W has {self._basis_size} columns.")
        self.assemble()
        return x


class StabilityDualError(DualErrorEstimator[Mu], _Assessable, _Enrichable[Mu]):
    r"""
    Upper bound

    .. math::
        \|B(\mu)^{-*} l(\mu) - W v\|_V \leq \frac{\|l(\mu) - B(\mu)^* W v\|_{U'}}{\sigma_{\text{LB}}(\mu)},

    with a lower bound :math:`\sigma_{\text{LB}}(\mu)` of the stability constant, see `StabilityEstimator`. If :math:`\sigma_{\text{LB}}(\mu) = 0`, the bound is infinite.

    The dual norm in :math:`U'` is evaluated online-efficiently if the inner product of the trial space :math:`U` is parameter-independent, otherwise in the full dimension.

    The indicator and :meth:`enrich` are the ones of the stability estimator.
    """

    def __init__(self, stability: StabilityEstimator[Mu]):
        r"""

        Parameters
        ----------
        stability
            Estimator of the stability constant of a full-order model with output functional.
        """
        super().__init__(stability.B)
        fom = stability.B
        if fom.U.is_parametric:
            OnlineEfficiencyWarning.issue("StabilityDualError", "the trial space inner product is parameter-dependent, so the dual norm is evaluated in the full dimension")
        evaluator = _FullNormEvaluator if fom.U.is_parametric else _AffineNormEvaluator
        self._norm: _NormEvaluator[Mu] = evaluator(fom.U.dual, fom.l, fom.B.T)
        r"""Evaluator of :math:`\|l(\mu) - B(\mu)^* W v\|_{U'}`."""
        self._stability: StabilityEstimator[Mu] = stability
        r"""Estimator of the stability constant."""

    def _reset_basis(self):
        self._norm.reset_basis()

    def _add_basis(self, basis: Vector | AffineLinear[Mu, Vector]):
        self._norm.add_basis(basis)

    def _rotate_basis(self, rotation: np.ndarray):
        self._norm.rotate_basis(rotation)

    def assemble(self):
        r"""Perform the computations for all recorded changes of the basis."""
        super().assemble()
        self._norm.assemble()

    def _upper_bound(self, mu: Mu, v: Vector | int | str = 0) -> float | np.ndarray:
        return _quotient(self._norm(mu, self._coefficients(v)), self._stability(mu), np.inf)

    def indicator(self, mu: Mu) -> float:
        return self._stability.indicator(mu)

    def _enrich(self, mu: Mu):
        self._stability.enrich(mu)
