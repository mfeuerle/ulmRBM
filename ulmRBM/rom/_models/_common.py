r"""
Mechanics shared by all reduced-order models: the trial and test basis, the residual provided to the error estimators and the evaluation of error bounds.
"""

from __future__ import annotations

__all__ = [
]

from abc import abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, override

import numpy as np

from ulmRBM.core import Mu, Matrix, Vector
from ulmRBM.affine import AffineLinear
from ulmRBM.products import InnerProduct, EuclideanInnerProduct, orthonormalize

from .._following import BasisKey, _FollowableBasisProvider, _BasisFollower
from .._utils import _quotient, OnlineEfficiencyWarning
from ..estimators import ErrorEstimator, TwoSidedErrorEstimator


def _bounds(estimator: ErrorEstimator | None, name: str, norm: Callable[..., float], args: tuple,
            aub: bool, rub: bool, alb: bool, rlb: bool) -> float | np.ndarray | dict:
    r"""
    The requested bounds of an estimator, each computed only once and only if needed.
    
    The relative bounds are :math:`\Delta(\mu) / (\|w_N(\mu)\| - \Delta(\mu))` (infinite if :math:`\Delta(\mu) \geq \|w_N(\mu)\|`) and :math:`\delta(\mu) / (\|w_N(\mu)\| + \Delta(\mu))`, with the upper and lower bound :math:`\Delta(\mu)` and :math:`\delta(\mu)` of the estimator and the norm :math:`\|w_N(\mu)\|` of the reduced quantity.
    
    Parameters
    ----------
    estimator
        The estimator.
    name
        Name of the estimator for error messages, e.g. ``'state'``.
    norm
        Function evaluating :math:`\|w_N(\mu)\|` as ``norm(*args)``.
    args
        Arguments of ``estimator.upper_bound(*args)``, i.e. the parameter value and the reduced solution(s).
    aub, rub, alb, rlb
        Request the absolute upper, relative upper, absolute lower and relative lower bound.
    
    Returns
    -------
    The requested bound, or a dictionary with the keys ``'aub'``, ``'rub'``, ``'alb'`` and ``'rlb'`` if several bounds are requested.
    """
    if estimator is None:
        raise ValueError(f"No {name} estimator was given to the reduced-order model.")
    if not (aub or rub or alb or rlb):
        raise ValueError("At least one of 'aub', 'rub', 'alb' or 'rlb' must be True.")
    if (alb or rlb) and not isinstance(estimator, TwoSidedErrorEstimator):
        raise ValueError(f"{estimator.__class__.__name__} provides no lower bound.")
    if aub or rub or rlb: delta = estimator.upper_bound(*args)
    if alb or rlb: delta_lower = estimator.lower_bound(*args)
    if rub or rlb: w = norm(*args)
    bounds = {}
    if aub: bounds['aub'] = delta
    if rub: bounds['rub'] = _quotient(delta, w - delta, np.inf)
    if alb: bounds['alb'] = delta_lower
    if rlb: bounds['rlb'] = _quotient(delta_lower, w + delta, 0.0)
    return next(iter(bounds.values())) if len(bounds) == 1 else bounds


def _connect_estimator(model: _ResidualProvider[Mu], estimator: ErrorEstimator[Mu] | None, name: str, kind: type) -> ErrorEstimator[Mu] | None:
    r"""
    Connect an estimator to a model, see `ErrorEstimator.rom`.
    
    Parameters
    ----------
    model
        The reduced-order model.
    estimator
        Optional, the estimator to connect.
    name
        Name of the estimator for error messages, e.g. ``'state'``.
    kind
        Required class of the estimator.
    
    Returns
    -------
    The estimator, ``None`` if it is ``None``.
    """
    if estimator is None:
        return None
    if not isinstance(estimator, kind):
        raise ValueError(f"The {name} estimator must be a {kind.__name__}, got {estimator.__class__.__name__}.")
    estimator.rom = model
    return estimator


class _TrialTestBases(_FollowableBasisProvider[Mu]):
    r"""
    Base class for reduced-order models with a trial basis :math:`U_N` and a test basis :math:`V_N(\mu)` that has a column :math:`T(\mu) u_j` for each column :math:`u_j` of the trial basis.
    
    Both bases are changed together by `add_basis` and `orthonormalize`. The map :math:`T(\mu)` has to act linearly on each column, as `orthonormalize` transforms the test basis like the trial basis. Subclasses implement `_trial2test`.
    """
    
    _trial_space_product: InnerProduct[Mu]
    r"""Inner product of the full-order trial space."""
    _test_space_product: InnerProduct[Mu]
    r"""Inner product of the full-order test space."""
    
    def __init__(self, trial_space_product: InnerProduct[Mu], test_space_product: InnerProduct[Mu]):
        r"""

        Parameters
        ----------
        trial_space_product
            Inner product of the full-order trial space.
        test_space_product
            Inner product of the full-order test space.
        """
        _FollowableBasisProvider.__init__(self)
        self._trial_space_product = trial_space_product
        self._test_space_product = test_space_product
    
    @abstractmethod
    def _trial2test(self, basis: Vector) -> Vector | AffineLinear[Mu, Vector]:
        r"""
        The test basis vectors :math:`T(\mu)` ``basis`` for new trial basis vectors.
        
        Parameters
        ----------
        basis
            New trial basis vectors of shape ``(n, k)``.
        
        Returns
        -------
        The test basis vectors of shape ``(m, k)``, constant or affine in :math:`\mu`.
        """
        ...
    
    def add_basis(self, basis: Vector):
        r"""Add new trial basis vectors and the corresponding test basis vectors.
        
        Parameters
        ----------
        basis
            New trial basis vectors :math:`(n, k)` to append.
        """
        if basis.ndim == 1: basis = basis.reshape(-1,1)
        if basis.shape[0] != self._trial_space_product.shape[0]:
            raise ValueError("Basis vector has incompatible dimension.")
        test = self._trial2test(basis)
        if test.shape[0] != self._test_space_product.shape[0]:
            raise ValueError("The trial-to-test operator gives test basis vectors of incompatible dimension.")
        self._append_basis(BasisKey.TEST, test)
        self._append_basis(BasisKey.TRIAL, basis)
    
    def orthonormalize(self, U: InnerProduct[Mu] | Matrix | None = None):
        r"""
        Orthonormalize the trial basis with respect to a parameter-independent inner product, and transform the test basis accordingly.
        
        This improves numerical stability and ensures well-conditioned reduced system matrices.
        
        Parameters
        ----------
        U
            Optional, parameter-independent inner product for the orthonormalization. If ``None``, the inner product of the trial space if it is parameter-independent, otherwise the Euclidean inner product.
        """
        if U is None:
            if self._trial_space_product.is_parametric:
                U = EuclideanInnerProduct(self._trial_space_product.shape[0])
            else:
                U = self._trial_space_product
        _, Q = orthonormalize(self._basis(BasisKey.TRIAL), U)
        self._rotate_basis(BasisKey.TRIAL, Q)
        self._rotate_basis(BasisKey.TEST, Q)


class _GalerkinBases(_TrialTestBases[Mu]):
    r"""
    Base class for reduced-order models whose test basis is the trial basis.
    
    The map :math:`T(\mu)` is the identity. The test basis is not stored on its own: `_basis` returns the trial basis for it, and `_update_basis` skips it. Followers of the test basis are informed of all changes nonetheless.
    """
    
    @override
    def _trial2test(self, basis: Vector) -> Vector:
        return basis
    
    @override
    def _basis(self, key: BasisKey) -> Vector | None:
        return super()._basis(BasisKey.TRIAL)  # the test basis is the trial basis
    
    @override
    def _update_basis(self, key: BasisKey, change: Callable[[Vector | None], Vector | None]):
        if key == BasisKey.TRIAL: super()._update_basis(key, change)
        # the test basis is the trial basis, so it should not be updated to avoid double updates


class _ResidualProvider(_FollowableBasisProvider[Mu]):
    r"""
    Base class for reduced-order models that provide the dual norm of their residual to residual-based error estimators.
    
    The evaluator of the residual follows the trial basis. It is only built if an estimator requires it, see `_require_residual`. Subclasses implement `_make_residual`.
    """
    
    _residual_evaluator: _BasisFollower[Mu] | None = None
    r"""Evaluator of the dual norm of the residual, set up by `_require_residual`."""
    
    @abstractmethod
    def _make_residual(self) -> _BasisFollower[Mu]:
        r"""
        Build the evaluator of the dual norm of the residual.
        
        Returns
        -------
        The evaluator.
        """
        ...
    
    def _require_residual(self):
        r"""Call this if you need the residual, to ensure that it is online-efficently available."""
        if self._residual_evaluator is None:
            self._residual_evaluator = self._make_residual()
            self._add_follower(self._residual_evaluator, BasisKey.TRIAL)
    
    @property
    def _residual(self) -> _BasisFollower[Mu]:
        r"""Evaluator of the dual norm of the residual. If it was not required by `_require_residual` before, it is set up now with a warning, as its offline computations then happen in the online phase."""
        if self._residual_evaluator is None:
            OnlineEfficiencyWarning.issue("The residual of the reduced-order model", "it was not required before, so its offline computations happen in the online phase; call '_require_residual' when linking the estimator")
            self._require_residual()
        return self._residual_evaluator
