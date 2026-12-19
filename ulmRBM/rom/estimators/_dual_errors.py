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

from abc import abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from warnings import warn

from ulmRBM.core import Mu, Vector
from ulmRBM.affine import AffineLinear

from ulmRBM.products import MatrixInnerProduct

from .._following import _BasisFollower, _FollowableBasisProvider, BasisKey
from ._enrichable import _Enrichable
from ._norms import _NormEvaluator, _FullNormEvaluator, _AffineNormEvaluator
from .._utils import _quotient, OnlineEfficiencyWarning
from ._constants._natural_norm_scm import NaturalNormSCMCore, _NaturalNormSCMEstimator

if TYPE_CHECKING:
    from ulmRBM.fom import FOM
    from ulmRBM.rom.estimators import StabilityEstimator


class DualErrorEstimator(_BasisFollower[Mu], _Enrichable[Mu]):
    r"""
    Base class for upper bounds of
    
    .. math::
        \|B(\mu)^{-*} l(\mu) - W v\|_V
    
    with the operator :math:`B(\mu)` and output functional :math:`l(\mu)` of a full-order model, a basis :math:`W` and coefficients :math:`v`.
    
    **Usage.** The basis :math:`W` starts empty and is controlled by :meth:`add_basis`, :meth:`rotate_basis` and :meth:`reset_basis`, usually following a basis of a reduced-order model. For a bound ``dual_error``, ``dual_error(mu, v)`` evaluates the bound for the coefficients :math:`v`, ``dual_error(mu, 0)`` the bound of :math:`\|B(\mu)^{-*} l(\mu)\|_V` and ``dual_error(mu, 'min')`` the bound of :math:`\min_v \|B(\mu)^{-*} l(\mu) - W v\|_V`. For several outputs, i.e. :math:`l(\mu) \in \mathbb{R}^{n \times p}`, it is evaluated for each output.
    
    **Online efficiency.** It holds :math:`B(\mu)^{-*} l(\mu) - W v = B(\mu)^{-*} (l(\mu) - B(\mu)^* W v)`. Subclasses bound this with norms of :math:`l(\mu) - B(\mu)^* W v`, e.g. :math:`\|l(\mu) - B(\mu)^* W v\|_{U'} / \sigma_{\text{LB}}(\mu)`. As this expression is affine in :math:`\mu`, its norms can be evaluated online-efficiently for parameter-independent inner products, from the inner products of the affine terms, precomputed for the current basis.
    
    Subclasses implement ``_bound`` and process the basis :math:`W` in ``_reset_basis``, ``_add_basis`` and ``_rotate_basis``.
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
        self._fom: FOM[Mu] = fom
        super().__init__()
    
    @property
    def fom(self) -> FOM[Mu]:
        r"""The full-order model."""
        return self._fom
    
    def __call__(self, mu: Mu, v: Vector | int | str) -> float | np.ndarray:
        r"""
        Upper bounds of :math:`\|B(\mu)^{-*} l_i(\mu) - W v_i\|_V`, :math:`i = 1, \ldots, p`, with :math:`l(\mu)` of shape ``(n,)`` or ``(n, p)`` and the basis :math:`W` of shape ``(m, N)``.
        
        Parameters
        ----------
        mu
            Parameter value at which to evaluate the bounds.
        v
            Coefficients of shape ``(N,)`` if :math:`l(\mu)` is of shape ``(n,)``, or ``(N, p)`` if it is of shape ``(n, p)``. ``0`` for :math:`v = 0` and ``'min'`` for the minimum over :math:`v_i`.
        
        Returns
        -------
        The bound, scalar if :math:`l(\mu)` is of shape ``(n,)``, otherwise an array of shape ``(p,)``.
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
        return self._bound(mu, x)
    
    @abstractmethod
    def _bound(self, mu: Mu, x: Vector | str | None) -> float | np.ndarray:
        r"""
        Upper bounds of `__call__`.
        
        Parameters
        ----------
        mu
            Parameter value at which to evaluate the bounds.
        x
            ``v`` of `__call__`, with ``None`` for :math:`v = 0`.
        
        Returns
        -------
        The bounds as in `__call__`.
        """
        ...


class StabilityDualError(DualErrorEstimator[Mu]):
    r"""
    Upper bound
    
    .. math::
        \|B(\mu)^{-*} l(\mu) - W v\|_V \leq \frac{\|l(\mu) - B(\mu)^* W v\|_{U'}}{\sigma_{\text{LB}}(\mu)},
    
    with a lower bound :math:`\sigma_{\text{LB}}(\mu)` of the stability constant, see `StabilityEstimator`. If :math:`\sigma_{\text{LB}}(\mu) = 0`, the bound is infinite.
    
    The dual norm in :math:`U'` is evaluated online-efficiently if the inner product of the trial space :math:`U` is parameter-independent, otherwise in the full dimension.
    """
    
    def __init__(self, stability: StabilityEstimator[Mu]):
        r"""

        Parameters
        ----------
        stability
            Estimator for the stability constant of a full-order model with output functional.
        """
        super().__init__(stability.B)
        fom = stability.B
        if fom.U.is_parametric:
            OnlineEfficiencyWarning.issue("StabilityDualError", "the trial space inner product is parameter-dependent, so the dual norm is evaluated in the full dimension")
        evaluator = _FullNormEvaluator if fom.U.is_parametric else _AffineNormEvaluator
        self._norm: _NormEvaluator[Mu] = evaluator(fom.U.dual, fom.l, fom.B.T)
        r"""Evaluator of :math:`\|l(\mu) - B(\mu)^* W v\|_{U'}`."""
        self._stability: StabilityEstimator[Mu] = stability
        r"""Estimator for the stability constant."""
    
    def _reset_basis(self):
        self._norm.reset_basis()
    
    def _add_basis(self, basis: Vector | AffineLinear[Mu, Vector]):
        self._norm.add_basis(basis)
    
    def _rotate_basis(self, rotation: np.ndarray):
        self._norm.rotate_basis(rotation)
    
    def _enrich(self, mu: Mu):
        self._stability.enrich(mu)
    
    def _bound(self, mu: Mu, x: Vector | str | None) -> float | np.ndarray:
        return _quotient(self._norm(mu, x), self._stability.lower_bound(mu), np.inf)


class ExactDualError(DualErrorEstimator[Mu]):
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
        ip = fom._natural_norm().dual
        self._norm: _NormEvaluator[Mu] = _FullNormEvaluator(ip, fom.l, fom.B.T)
        r"""Evaluator of :math:`\|B(\mu)^{-*} l(\mu) - W v\|_V`."""
    
    def _reset_basis(self):
        self._norm.reset_basis()
    
    def _add_basis(self, basis: Vector | AffineLinear[Mu, Vector]):
        self._norm.add_basis(basis)
    
    def _rotate_basis(self, rotation: np.ndarray):
        self._norm.rotate_basis(rotation)
    
    def _bound(self, mu: Mu, x: Vector | str | None) -> float | np.ndarray:
        return self._norm(mu, x)


class NaturalNormDualError(_NaturalNormSCMEstimator[Mu], DualErrorEstimator[Mu]):
    r"""
    Output natural-norm SCM (ONN-SCM) bound
    
    .. math::
        \|B(\mu)^{-*} g(\mu)\|_V \leq \min_k \frac{\|B(\bar\mu_k)^{-*} g(\mu)\|_V}{\tau_k^{\text{LB}}(\mu)}, \qquad g(\mu) = l(\mu) - B(\mu)^* W v,
    
    with the anchors :math:`\bar\mu_k` (with :math:`\tau_k^{\text{LB}}(\mu) > 0`) of a `NaturalNormSCMCore`, by :math:`\|B(\mu) u\|_{V'} \geq \tau_k(\mu) \|B(\bar\mu_k) u\|_{V'}`. The bound is infinite if no anchor has :math:`\tau_k^{\text{LB}}(\mu) > 0`.
    
    The norms :math:`\|B(\bar\mu_k)^{-*} g(\mu)\|_V` are evaluated online-efficiently, with ``'min'`` minimized for each anchor.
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
        DualErrorEstimator.__init__(self, core.B)
        _NaturalNormSCMEstimator.__init__(self, core)
        self._add_evaluators()
    
    def _add_evaluators(self):
        r"""Create the evaluators of the anchors added to the core since the last call and let them follow the basis the estimator follows."""
        fom = self.fom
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
        pass
    
    def _add_basis(self, basis: Vector | AffineLinear[Mu, Vector]):
        pass
    
    def _rotate_basis(self, rotation: np.ndarray):
        pass
    
    def assemble(self):
        r"""Perform the computations for all recorded changes of the basis, the anchors and the vectors of the core."""
        DualErrorEstimator.assemble(self)
        _NaturalNormSCMEstimator.assemble(self)
        self._add_evaluators()
        for evaluator in self._evaluators:
            evaluator.assemble()
    
    def _bound(self, mu: Mu, x: Vector | str | None) -> float | np.ndarray:
        bounds = [self._evaluators[k](mu, x) / tau for k, tau in self._positive_anchors(mu)]
        if not bounds:
            warn("No anchor with a positive lower bound of tau_k(mu) among the nearest anchors; the bound of the dual norm is infinite.", RuntimeWarning)
            return np.full(np.shape(self.fom.l.data[0])[1:], np.inf)[()]
        return np.min(bounds, axis=0)  # per output
    
    def _enrich(self, mu: Mu):
        raise NotImplementedError("Use add_anchor and enrich_anchor instead.")