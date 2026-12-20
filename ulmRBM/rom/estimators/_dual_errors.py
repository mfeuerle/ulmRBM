r"""
Estimators of the error of the dual solution, used by output error estimators.
"""

from __future__ import annotations

__all__ = [
    'DualErrorEstimator',
    'StabilityDualError',
    'ExactDualError',
    'NaturalNormDualError',
]

from typing import TYPE_CHECKING
from warnings import warn

import numpy as np

from ulmRBM.core import Mu, Vector
from ulmRBM.affine import AffineLinear
from ulmRBM.products import MatrixInnerProduct

from .._following import _BasisFollower, _FollowableBasisProvider, BasisKey
from .._utils import _quotient, OnlineEfficiencyWarning
from ._enrichable import _Enrichable
from ._mixins import _UpperBound, _Assessable, _TwoSided, _Exact, _OperatorBased
from ._norms import _NormEvaluator, _FullNormEvaluator, _AffineNormEvaluator
from ._constants._natural_norm_scm import NaturalNormSCMCore, _NaturalNormSCMEstimator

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

    def _upper_bound(self, mu: Mu, v: Vector | int | str = 0) -> float | np.ndarray:
        return _quotient(self._norm(mu, self._coefficients(v)), self._stability(mu), np.inf)

    def indicator(self, mu: Mu) -> float:
        return self._stability.indicator(mu)

    def _enrich(self, mu: Mu):
        self._stability.enrich(mu)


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


class NaturalNormDualError(_NaturalNormSCMEstimator[Mu], DualErrorEstimator[Mu], _TwoSided):
    r"""
    Output natural-norm SCM (ONN-SCM) bound

    .. math::
        \|B(\mu)^{-*} g(\mu)\|_V \leq \min_k \frac{\|B(\bar\mu_k)^{-*} g(\mu)\|_V}{\tau_k^{\text{LB}}(\mu)}, \qquad g(\mu) = l(\mu) - B(\mu)^* W v,

    with the anchors :math:`\bar\mu_k` (with :math:`\tau_k^{\text{LB}}(\mu) > 0`) of a `NaturalNormSCMCore`, by :math:`\|B(\mu) u\|_{V'} \geq \tau_k(\mu) \|B(\bar\mu_k) u\|_{V'}`. The bound is infinite if no anchor has :math:`\tau_k^{\text{LB}}(\mu) > 0`.

    The norms :math:`\|B(\bar\mu_k)^{-*} g(\mu)\|_V` are evaluated online-efficiently, with ``'min'`` minimized for each anchor.
    
    The lower bound uses the vectors :math:`w` of the pool of the core as test vectors: with :math:`z = B(\mu)^{-*} g(\mu)`, it holds :math:`\langle g(\mu), w \rangle = \langle B(\mu) w, z \rangle \leq \|B(\mu) w\|_{V'} \|z\|_V`, so
    
    .. math::
        \|B(\mu)^{-*} g(\mu)\|_V \geq \max_w \frac{|\langle g(\mu), w \rangle|}{\|B(\mu) w\|_{V'}},
    
    with :math:`\|B(\mu) w\|_{V'}^2` from the Gram matrices of the core. It is :math:`0` without vectors; it requires a constant basis :math:`W` and is not available for ``'min'``.
    """

    def __init__(self, core: NaturalNormSCMCore[Mu]):
        r"""

        Parameters
        ----------
        core
            The core, its operator a full-order model with output functional.
        """
        self._evaluators: list[_AffineNormEvaluator[Mu]] = []
        r"""Evaluators of :math:`\|B(\bar\mu_k)^{-*} g(\mu)\|_V`, one per anchor of the core, following the same basis as the estimator."""
        self._BW: np.ndarray = np.zeros((core.B.shape[0], len(core.B.B.theta), 0))
        r""":math:`B_q w` of the vectors :math:`w` of the pool, of shape ``(m, Q, k)``."""
        self._lw: np.ndarray = np.zeros((0, len(core.B.l.theta)) + np.shape(core.B.l.data[0])[1:])
        r""":math:`l_q^T w` of the vectors :math:`w` of the pool, of shape ``(k, Q_l)`` or ``(k, Q_l, p)``."""
        DualErrorEstimator.__init__(self, core.B)
        _NaturalNormSCMEstimator.__init__(self, core)
        self._add_evaluators()

    def _add_evaluators(self):
        r"""Create the evaluators of the anchors added to the core since the last call and let them follow the basis the estimator follows."""
        fom = self.B
        for anchor in self.core.anchors[len(self._evaluators):]:
            ip = MatrixInnerProduct(fom._natural_norm().dual(anchor.anchor))
            evaluator = _AffineNormEvaluator(ip, fom.l, fom.B.T)
            if self._follows is not None:
                self._follows[0]._add_follower(evaluator, self._follows[1])
            self._evaluators.append(evaluator)

    def _subscribe(self, provider: _FollowableBasisProvider[Mu], key: BasisKey):
        super()._subscribe(provider, key)
        for evaluator in self._evaluators:
            provider._add_follower(evaluator, key)

    def _reset_basis(self):
        self._W: np.ndarray | None = np.zeros((self.B.shape[0], 0))
        r"""The basis :math:`W`, ``None`` if it is affine (then without lower bound)."""
        self._C: np.ndarray = np.zeros((0, self._BW.shape[1], self._BW.shape[2]))
        r""":math:`W^T B_q w` of the vectors :math:`w` of the pool, of shape ``(N, Q, k)``."""

    def _add_basis(self, basis: Vector | AffineLinear[Mu, Vector]):
        if isinstance(basis, AffineLinear) or self._W is None:
            self._W = None
            return
        basis = np.asarray(basis).reshape(basis.shape[0], -1)
        self._W = np.column_stack([self._W, basis])
        self._C = np.concatenate([self._C, np.einsum('mj,mqk->jqk', basis, self._BW)])

    def _rotate_basis(self, rotation: np.ndarray):
        if self._W is None:
            return
        self._W = self._W @ rotation
        self._C = np.einsum('jl,jqk->lqk', rotation, self._C)

    def _add_vectors(self, W: np.ndarray):
        BW = np.stack([np.asarray(B_q @ W) for B_q in self.B.B.data], axis=1)  # (m, Q, k)
        self._BW = np.concatenate([self._BW, BW], axis=2)
        lw = np.stack([np.tensordot(W.T, np.asarray(l_q), axes=1) for l_q in self.B.l.data], axis=1)  # (k, Q_l[, p])
        self._lw = np.concatenate([self._lw, lw])
        if self._W is not None:
            self._C = np.concatenate([self._C, np.einsum('mj,mqk->jqk', self._W, BW)], axis=2)

    def assemble(self):
        r"""Perform the computations for all recorded changes of the basis, the anchors and the vectors of the core."""
        DualErrorEstimator.assemble(self)
        _NaturalNormSCMEstimator.assemble(self)
        self._add_evaluators()
        for evaluator in self._evaluators:
            evaluator.assemble()

    def _upper_bound(self, mu: Mu, v: Vector | int | str = 0) -> float | np.ndarray:
        self.assemble()
        x = self._coefficients(v)
        bounds = [self._evaluators[k](mu, x) / tau for k, tau in self._positive_anchors(mu)]
        if not bounds:
            warn("No anchor with a positive lower bound of tau_k(mu) among the nearest anchors; the bound of the dual norm is infinite.", RuntimeWarning)
            return np.full(np.shape(self.B.l.data[0])[1:], np.inf)[()]
        return np.min(bounds, axis=0)  # per output
    
    def _lower_bound(self, mu: Mu, v: Vector | int | str = 0) -> float | np.ndarray:
        self.assemble()
        x = self._coefficients(v)
        if isinstance(x, str):
            raise NotImplementedError("The lower bound is not available for v='min'.")
        if x is not None and self._W is None:
            raise NotImplementedError("The lower bound is not available for v!=0 with an basis W.")
        k = self._lw.shape[0]
        if k == 0:
            return np.zeros(np.shape(self.B.l.data[0])[1:])[()]
        theta = np.array([theta(mu) for theta in self.B.B.theta], dtype=float)
        theta_l = np.array([theta(mu) for theta in self.B.l.theta], dtype=float)
        pairings = np.einsum('kq...,q->k...', self._lw, theta_l)  # <l(mu), w>
        if x is not None:
            pairings = pairings - np.einsum('j...,jqk,q->k...', x, self._C, theta)  # - v^T W^T B(mu) w
        norms = np.sqrt(np.maximum((self.core.grams[:k] @ theta) @ theta, 0.0))  # ||B(mu) w||_{V'}
        norms = norms.reshape((k,) + (1,) * (pairings.ndim - 1))
        return np.max(_quotient(np.abs(pairings), norms, 0.0), axis=0)[()]
