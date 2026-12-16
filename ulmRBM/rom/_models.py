"""
Reduced-order models obtained by (Petrov-)Galerkin projection of full-order models.
"""

from __future__ import annotations

__all__ = [
    'ROM',
    'GalerkinROM',
    'PrimalDualROM',
    'PrimalDualGalerkinROM',
]

from abc import abstractmethod
from collections.abc import Callable
from typing import Generic

import numpy as np
from warnings import warn

from ulmRBM.core import Mu, Matrix, Vector
from ulmRBM.solver import Solver, DirectSolver
from ulmRBM.fom import FOM, GalerkinFOM, PrimalDualFOM, PrimalDualGalerkinFOM
from ulmRBM.products import InnerProduct, EuclideanInnerProduct, orthonormalize
from ulmRBM.affine import AffineLinear, wrap_affinelinear

from ._residuals import (_NormEvaluator, _AffineNormEvaluator, _FullNormEvaluator, _BasisFollower, _quotient,
                         ErrorEstimator, EfficientErrorEstimator, StateEstimator, OutputEstimator, PrimalDualOutputEstimator)

def _bounds(estimator: ErrorEstimator | None, name: str, norm: Callable[..., float], args: tuple,
            aub: bool, rub: bool, alb: bool, rlb: bool) -> float | np.ndarray | dict:
    r"""
    The requested bounds of the ``name`` estimator for the reduced solution ``args`` (passed on as ``estimator.upper_bound(*args)``), each computed only once and only if needed.
    
    ``norm(*args)`` evaluates the norm :math:`\|w_N(\mu)\|` of the reduced quantity. The relative bounds are :math:`\Delta(\mu) / (\|w_N(\mu)\| - \Delta(\mu))` (infinite if :math:`\Delta(\mu) \geq \|w_N(\mu)\|`) and :math:`\delta(\mu) / (\|w_N(\mu)\| + \Delta(\mu))`.
    """
    if estimator is None:
        raise ValueError(f"No {name} estimator was given to the reduced-order model.")
    if not (aub or rub or alb or rlb):
        raise ValueError("At least one of 'aub', 'rub', 'alb' or 'rlb' must be True.")
    if (alb or rlb) and not isinstance(estimator, EfficientErrorEstimator):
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


def _primal_dual_pair(value, message: str) -> list:
    r"""Return ``[primal, dual]`` for a list of two values, otherwise use the single ``value`` for both."""
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(message)
        return list(value)
    return [value, value]


def _connect_estimator(model, estimator: ErrorEstimator[Mu] | None, name: str, kind: type) -> ErrorEstimator[Mu] | None:
    r"""Connect ``estimator`` to ``model`` after checking that it is of the given ``kind``, see `ErrorEstimator.rom`. Returns the estimator, ``None`` if it is ``None``."""
    if estimator is None:
        return None
    if not isinstance(estimator, kind):
        raise ValueError(f"The {name} estimator must be a {kind.__name__}, got {estimator.__class__.__name__}.")
    estimator.rom = model
    return estimator


class _FollowableBasis(Generic[Mu]):
    r"""
    Base class for objects with a basis that other objects follow, e.g. the trial basis of a reduced-order model followed by the evaluator of its residual, see `_BasisFollower`.
    
    The basis is only changed by `_append_basis`, `_rotate_basis` and `_reset_basis`, which also inform the followers. Subclasses implement `_followed_basis` and `_store_basis`, and set ``_followers`` to an empty list in their constructor.
    """
    
    _followers: list[_BasisFollower[Mu]]
    r"""Objects following the basis, see `_add_follower`."""
    
    @property
    @abstractmethod
    def _followed_basis(self) -> Vector | None:
        r"""The basis that is followed, ``None`` if empty."""
        ...
    
    @abstractmethod
    def _store_basis(self, value: Vector | None):
        r"""Store the basis and mark the dependent components for assembly, without informing the followers."""
        ...
    
    def _append_basis(self, basis: Vector):
        r"""Append columns to the basis."""
        self._store_basis(basis if self._followed_basis is None else np.hstack([self._followed_basis, basis]))
        for follower in self._followers:
            follower.add_basis(basis)
    
    def _rotate_basis(self, rotation: np.ndarray):
        r"""Replace the basis :math:`W` by :math:`W \cdot \text{rotation}`."""
        self._store_basis(self._followed_basis @ rotation)
        for follower in self._followers:
            follower.rotate_basis(rotation)
    
    def _reset_basis(self):
        r"""Remove all columns of the basis."""
        self._store_basis(None)
        for follower in self._followers:
            follower.reset_basis()
    
    def _add_follower(self, follower: _BasisFollower[Mu]):
        r"""
        Let ``follower`` follow the basis: it gets the current basis at once and all later changes, and it is assembled by `_assemble_followers`.
        
        Doing so again does nothing; a follower of another object raises a ``ValueError``.
        """
        if follower._follows is self:
            return
        if follower._follows is not None:
            raise ValueError(f"{follower.__class__.__name__} already follows the basis of another reduced-order model.")
        follower.reset_basis()
        if self._followed_basis is not None:
            follower.add_basis(self._followed_basis)
        follower._follows = self
        self._followers.append(follower)
    
    def _assemble_followers(self):
        r"""Assemble all followers."""
        for follower in self._followers:
            follower.assemble()


class _ResidualProvider(_FollowableBasis[Mu]):
    r"""
    Base class for reduced-order models that provide the dual norm of their residual to residual-based error estimators.
    
    The evaluator of the residual follows the basis. It is only built if an estimator requires it, see `_require_residual`. Subclasses implement `_make_residual`.
    """
    
    _residual_evaluator: _BasisFollower[Mu] | None = None
    r"""Evaluator of the dual norm of the residual, set up by `_require_residual`."""
    
    @abstractmethod
    def _make_residual(self) -> _BasisFollower[Mu]:
        r"""Build the evaluator of the dual norm of the residual."""
        ...
    
    def _require_residual(self):
        r"""Set up the evaluator of the dual norm of the residual, to ensure it is precomputed during the offline phase. Called by residual-based estimators when linked to the model. Calling it again does nothing."""
        if self._residual_evaluator is None:
            self._residual_evaluator = self._make_residual()
            self._add_follower(self._residual_evaluator)
    
    @property
    def _residual(self) -> _BasisFollower[Mu]:
        r"""Evaluator of the dual norm of the residual. If it was not required by `_require_residual` before, it is set up now with a warning, as its offline computations then happen in the online phase."""
        if self._residual_evaluator is None:
            warn("The residual of the reduced-order model is used without being required before, so it is set up during the online phase. Call '_require_residual' when linking the estimator to keep the offline/online decomposition.", UserWarning)
            self._require_residual()
        return self._residual_evaluator


class ROM(FOM[Mu], _ResidualProvider[Mu]):
    r"""
    Reduced-order model given by a Petrov-Galerkin projection of a full-order model.
    
    Constructs a reduced-order model by projecting the full-order model onto
    low-dimensional trial and test spaces :math:`U_N` and :math:`V_N` spanned by basis matrices. The reduced
    system has the form:
    
    .. math::
        B_N(\mu) u_N = f_N(\mu)
        
    with an optional output of interest functional
    
    .. math::
        s_N(\mu) = l_N(\mu)^T u_N,
    
    where :math:`B_N(\mu) = V_N^T(\mu) B(\mu) U_N`, :math:`f_N(\mu) = V_N^T(\mu) f(\mu)`
    and :math:`l_N(\mu) = U_N^T l(\mu)`,
    with :math:`U_N \in \mathbb{R}^{n \times N}` the reduced trial basis and
    :math:`V_N(\mu) \in \mathbb{R}^{m \times M}` the reduced test basis with affine parameter dependence.
    Then, :math:`u_N \in \mathbb{R}^N` is the reduced solution vector and :math:`U_N u_N \in \mathbb{R}^n`
    the corresponding approximation of the full-order solution, while :math:`s_N(\mu)\in\mathbb{R}^p` 
    are the output(s) of interest of the reduced solution. 
    
    The reduced test space basis :math:`V_N(\mu)` is defined implicitly by a trial-to-test operator :math:`T(\mu)`, i.e. :math:`V_N(\mu) = T(\mu) U_N`. If the test space inner product is parameter independent, the default trial-to-test operator is given by the supremizing operator of the full-order model which will always lead to a stable reduced-order model.
    
    A-posteriori error bounds are given by error estimators passed to the constructor, see `error_bound` and `output_error_bound`.
    """
    
    fom: FOM[Mu] | GalerkinFOM[Mu]
    """Underlying full-order model."""
    U_basis: Vector | None
    """:math:`(n,N)` trial space basis matrix, where :math:`N` is the dimension of the reduced trial space."""
    V_basis: AffineLinear[Mu, Vector] | None
    """:math:`(m,M)` test space basis matrix, where :math:`M` is the dimension of the reduced test space."""
    
    _U_basis: Vector | None = None
    _V_basis: AffineLinear[Mu, Vector] | None = None
    _B: AffineLinear[Mu, Matrix] | None = None
    _f: AffineLinear[Mu, Vector] | None = None
    _l: AffineLinear[Mu, Matrix] | None = None
    
    _state: StateEstimator[Mu] | None
    r"""Estimator of the state error, required for `error_bound`."""
    _output: OutputEstimator[Mu] | PrimalDualOutputEstimator[Mu] | None
    r"""Estimator of the output error, required for `output_error_bound`."""
    _trial2test: Callable[[Vector], AffineLinear[Mu, Vector]] | None = None
    r"""Internal storage if a custom trial2test function is provided."""
    
    _need_assemble_B: bool = False
    r"""Flag to indicate whether the reduced system matrices needs to be reassembled."""
    _need_assemble_f: bool = False
    r"""Flag to indicate whether the reduced right-hand side needs to be reassembled."""
    _need_assemble_l: bool = False
    r"""Flag to indicate whether the reduced output functional needs to be reassembled."""
    
    @property
    def B(self) -> AffineLinear[Mu, Matrix]:
        self._assemble_B()
        return self._B
        
    @property
    def f(self) -> AffineLinear[Mu, Vector]:
        self._assemble_f()
        return self._f
        
    @property
    def l(self) -> AffineLinear[Mu, Matrix] | None:
        self._assemble_l()
        return self._l

    @property
    def U_basis(self) -> Vector:
        return self._U_basis
    
    @property
    def _followed_basis(self) -> Vector | None:
        return self._U_basis
    
    def _store_basis(self, value: Vector | None):
        self._mark_for_assembly(U=True)
        self._U_basis = value
        self.U = None if value is None else self.fom.U.restrict(value)
        
    @property
    def V_basis(self) -> AffineLinear[Mu, Vector]:
        return self._V_basis
    @V_basis.setter
    def V_basis(self, value: AffineLinear[Mu, Vector]):
        self._mark_for_assembly(V=True)
        self._V_basis = wrap_affinelinear(value)
        self.V = self.fom.V.restrict(self._V_basis)
        
    @property
    def shape(self):
        return (0 if self.V_basis is None else self.V_basis.shape[1],
                0 if self.U_basis is None else self.U_basis.shape[1],
                self.fom.shape[2])

    
    def __init__(self, 
                 fom: FOM[Mu] | GalerkinFOM[Mu],
                 state: StateEstimator[Mu] | None = None,
                 output: OutputEstimator[Mu] | None = None,
                 trial2test: Callable[[Vector], AffineLinear[Mu, Vector]] = None,
                 solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector] = None):
        r"""
        Args:
            fom:
                Full-order model to reduce.
            state:
                Estimator of the state error, e.g. `ResidualStateEstimator`. Required for `error_bound`.
            output:
                Estimator of the output error, e.g. `ResidualOutputEstimator`. Required for `output_error_bound`.
            trial2test:
                Trial-to-Test operator :math:`T(\mu)` to define the test space basis via :math:`V_N(\mu) = T(\mu) U_N`. If ``None`` and the test space inner product of ``fom`` is parameter independent, defaults to the supremizing operator of the full-order model (which always yields a well-posed reduced model), otherwise the user has to provide a custom operator.
            solver:
                Solver for the reduced linear system. Defaults to `DirectSolver`.
        
        The estimators are linked to the model, see `ErrorEstimator.rom`. Both are optional; requesting a bound whose estimator is missing raises a ``ValueError``.
        """
        
        if trial2test is None: trial2test = fom.supremizer
        if solver is None: solver = DirectSolver()
        
        self.fom = fom
        self._solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector] = solver
        self._trial2test = trial2test
        self._followers = []
        
        self._state = _connect_estimator(self, state, 'state', StateEstimator)
        self._output = _connect_estimator(self, output, 'output', OutputEstimator)
    
    def _make_residual(self) -> _NormEvaluator[Mu]:
        r"""Evaluator of :math:`\|f(\mu) - B(\mu) U_N u_N\|_{V'}`, online-efficient unless the test space inner product is parameter-dependent."""
        if self.fom.V.is_parametric:
            warn("An affine decomposition of the residual is not possible for FOMs with parameter-dependent test space inner product. Thus, the error bounds can not be evaluated online efficient.", UserWarning)
            return _FullNormEvaluator(self.fom.V.dual, self.fom.f, self.fom.B)
        return _AffineNormEvaluator(self.fom.V.dual, self.fom.f, self.fom.B)
    
    def enrich_estimators(self, mu: Mu, state: bool = False, output: bool = False):
        r"""
        Enrich the selected estimators with the offline sample :math:`\mu`, see `ErrorEstimator.enrich`.
        
        Everything an estimator is based on is enriched as well. Samples already used are skipped, so estimators of constants shared by several estimators are enriched only once.
        
        Args:
            mu:
                Parameter value :math:`\mu`.
            state:
                If ``True``, enrich the state estimator.
            output:
                If ``True``, enrich the output estimator.
        """
        for name, selected, estimator in [('state', state, self._state), ('output', output, self._output)]:
            if selected:
                if estimator is None:
                    raise ValueError(f"No {name} estimator was given to the reduced-order model.")
                estimator.enrich(mu)
    

    def _mark_for_assembly(self, U: bool = False, V: bool = False):
        r"""Mark components of the reduced-order model for (re)assembly.
        
        Args:
            U:
                If ``True``, marks every component that depends on the trial space basis for reassembly.
            V:
                If ``True``, marks every component that depends on the test space basis for reassembly.
        """
        if U:
            self._need_assemble_B = True
            self._need_assemble_l = True
        if V:
            self._need_assemble_B = True
            self._need_assemble_f = True
            
    def _assemble_B(self):
        r"""Assemble the reduced system matrix :math:`B_N(\mu) = V_N^T(\mu) B(\mu) U_N`."""
        if self._need_assemble_B:
            self._need_assemble_B = False
            if self.V_basis is not None and self.U_basis is not None:
                self._B = self.V_basis.T @ self.fom.B @ self.U_basis
            else:
                self._B = None
    
    def _assemble_f(self):
        r"""Assemble the reduced right-hand side vector :math:`f_N(\mu) = V_N^T(\mu) f(\mu)`."""
        if self._need_assemble_f:
            self._need_assemble_f = False
            if self.V_basis is not None:
                self._f = self.V_basis.T @ self.fom.f
            else:
                self._f = None
                
    def _assemble_l(self):
        r"""Assemble the reduced output functional :math:`l_N(\mu) = U_N^T l(\mu)`."""
        if self._need_assemble_l:
            self._need_assemble_l = False
            if self.U_basis is not None and self.fom.l is not None:
                self._l = self.U_basis.T @ self.fom.l
            else:
                self._l = None
        
    def assemble(self):
        r"""Assemble the reduced-order model.
        
        After calling this method, the reduced-order model is set up for the online phase.
        """
        self._assemble_B()
        self._assemble_f()
        self._assemble_l()
        self._assemble_followers()
        
        
    def add_basis(self, basis: Vector):
        r"""Add new trial basis vectors and update the test basis via the trial-to-test operator.
        
        Args:
            basis:
                New trial basis vectors :math:`(n, k)` to append.        
        """
        self._add_basis_U(basis)
        self._add_basis_V(self._trial2test(basis))
    
    def _add_basis_U(self, basis: Vector):
        r"""Check and append new trial basis vectors."""
        if basis.ndim == 1: basis = basis.reshape(-1,1)
        if basis.shape[0] != self.fom.U.shape[0]:
            raise ValueError("Basis vector has incompatible dimension.")
        self._append_basis(basis)
        
    def _add_basis_V(self, basis: AffineLinear[Mu, Vector] | Vector):
        r"""Check and append new test basis vectors."""
        basis = wrap_affinelinear(basis)
        if len(basis.shape) == 1: 
            basis = basis.apply2data(lambda dq: dq.reshape(-1,1))
        if basis.shape[0] != self.fom.V.shape[0]:
            raise ValueError("Basis vector has incompatible dimension.")
        if self.V_basis is None:
            V_basis = basis
        else:
            if len(self.V_basis) != len(basis):
                raise ValueError("Cannot add basis with different number of affine terms.")
            V_basis = AffineLinear()
            for ((theta, V_old), V_new) in zip(self.V_basis, basis.data):
                V_basis += [(theta, np.hstack([V_old, V_new]))]
        self.V_basis = V_basis
        
    
    def orthonormalize(self, U: InnerProduct[Mu] | Matrix | None = None):
        """
        Orthonormalize the trial space basis with respect to a specified inner product.
        
        Performs orthonormalization using a parameter-independent
        inner product. This improves numerical stability and ensures well-conditioned
        reduced system matrices.
        
        Args:
            U:
                Parameter-independent inner product for trial space orthonormalization.
                If ``None`` and :attr:`fom.U` is parameter-independent, uses :attr:`fom.U`.
                Otherwise uses Euclidean inner product.
        """
        Q = self._orthonormalize_U(U)
        self.V_basis = self.V_basis @ Q
        
    def _orthonormalize_U(self, U: InnerProduct[Mu] | Matrix | None) -> np.ndarray: 
        r"""Orthonormalize the trial basis, see :meth:`orthonormalize`. Returns the rotation of the basis."""
        if U is None: 
            if self.fom.U.is_parametric:
                U = EuclideanInnerProduct(self.fom.U.shape[0])
            else:
                U = self.fom.U
                
        _, Q = orthonormalize(self.U_basis, U)
        self._rotate_basis(Q)
        return Q
    
        
    def reconstruct(self, mu: Mu, u: Vector = None) -> Vector:
        r"""
        Reconstruct a full-order function from the reduced coefficients.
        
        Computes :math:`U_N u_N(\mu)` to obtain the full-order representation of the reduced solution :math:`u_N(\mu)`.
        
        Args:
            mu:
                Parameter value at which to reconstruct the solution.
            u:
                Optional reduced-order solution(s) :math:`(N,)` or :math:`(N,k)`. If ``None``, the reduced solution at :math:`\mu` is computed via :meth:`solve` and then reconstructed.
        
        Returns:
            :math:`(n,)` or :math:`(n,k)` reduced-order approximation of the full-order solution .
        """
        if u is None: u = self.solve(mu)
        return self.U_basis @ u
    
    
    def error(self, mu: Mu, u: Vector = None, u_fom: Vector = None, abs: bool = True, rel: bool = False) -> float:
        r"""
        Compute the true error between reduced and full-order solutions.
        
        Computes :math:`\|u(\mu) - U_N u_N(\mu)\|_U` where :math:`u(\mu)` is the
        full-order solution and :math:`U_N u_N(\mu)` is the reconstructed reduced solution.
        
        Args:
            mu:
                Parameter value at which to compute the error.
            u:
                Reduced-order solution vector :math:`(N,)`. If ``None``, computed via :meth:`solve`.
            u_fom:
                Full-order solution vector :math:`(n,)`. If ``None``, computed via :meth:`fom.solve`.
            abs:
                If ``True``, return the absolute error.
            rel:
                If ``True``, return the relative error :math:`\|u(\mu) - U_N u_N(\mu)\|_U / \|u(\mu)\|_U`.
        
        Returns:
            True error :math:`\|u(\mu) - U_N u_N(\mu)\|_U`, the relative error, or a tuple ``(abs, rel)`` of both, depending on the flags.
        """
        if not (abs or rel):
            raise ValueError("At least one of 'abs' or 'rel' must be True.")
        
        if u_fom is None: u_fom = self.fom.solve(mu)
        abs_err = self.fom.U.norm(mu, u_fom - self.reconstruct(mu, u))
        if rel:
            rel_err = abs_err / self.fom.U.norm(mu, u_fom)
            if abs: return abs_err, rel_err
            else: return rel_err
        else: return abs_err 
    
    def error_bound(self, mu: Mu, u: Vector = None, aub: bool = True, rub: bool = False, alb: bool = False, rlb: bool = False) -> float | dict:
        r"""
        Guaranteed a-posteriori bounds of the state error :math:`\|u(\mu) - U_N u_N(\mu)\|_U`, given by the state estimator.
        
        With the upper and lower bound :math:`\Delta(\mu)` and :math:`\delta(\mu)` of the absolute error, the relative error is bounded by
        
        .. math::
            \frac{\delta(\mu)}{\|U_N u_N(\mu)\|_U + \Delta(\mu)} \leq \frac{\|u(\mu) - U_N u_N(\mu)\|_U}{\|u(\mu)\|_U} \leq \frac{\Delta(\mu)}{\|U_N u_N(\mu)\|_U - \Delta(\mu)},
        
        where the upper bound is infinite if :math:`\Delta(\mu) \geq \|U_N u_N(\mu)\|_U`. The relative bounds are only online-efficient if the trial space inner product is a fixed or affine matrix.
        
        Args:
            mu:
                Parameter value at which to estimate the error.
            u:
                Reduced solution :math:`(N,)`. If ``None``, computed via :meth:`solve`.
            aub, rub, alb, rlb:
                Request the absolute upper, relative upper, absolute lower and relative lower bound. The lower bounds require an estimator with lower bound, e.g. `ResidualStateEstimator` with a continuity estimator.
        
        Returns:
            The requested bound, or a dictionary with the keys ``'aub'``, ``'rub'``, ``'alb'`` and ``'rlb'`` if several bounds are requested.
        """
        if u is None: u = self.solve(mu)
        return _bounds(self._state, 'state', self.U.norm, (mu, u), aub, rub, alb, rlb)

        
    def output_error(self, mu: Mu, u: Vector = None, u_fom: Vector = None) -> float:
        r"""Compute the true error in the output of interest.
        
        Computes :math:`|l(\mu)^T u(\mu) - l_N(\mu)^T u_N(\mu)|` (per output) where :math:`u(\mu)` is the
        full-order solution and :math:`u_N(\mu)` is the reduced solution.
        
        Args:
            mu:
                Parameter value at which to compute the error.
            u:
                Reduced-order solution vector :math:`(N,)`. If ``None``, computed via :meth:`solve`.
            u_fom:
                Full-order solution vector :math:`(n,)`. If ``None``, computed via :meth:`fom.solve`.
        
        Returns:
            True error in the output of interest, an array of shape ``(p,)`` for ``p`` outputs.
        """
        return abs(self.fom.output(mu, u_fom) - self.output(mu, u))
    
    def output_error_bound(self, mu: Mu, u: Vector = None, aub: bool = True, rub: bool = False, alb: bool = False, rlb: bool = False) -> float | np.ndarray | dict:
        r"""
        Guaranteed a-posteriori bounds of the output error :math:`|s(\mu) - s_N(\mu)|` (per output), given by the output estimator.
        
        The relative bounds are formed as in `error_bound`, with :math:`|s_N(\mu)|` instead of :math:`\|U_N u_N(\mu)\|_U`.
        
        .. note::
            For a better error bound, consider `PrimalDualROM` / `PrimalDualGalerkinROM`.
        
        Args:
            mu:
                Parameter value at which to estimate the error.
            u:
                Reduced solution :math:`(N,)`. If ``None``, computed via :meth:`solve`.
            aub, rub, alb, rlb:
                Requested bounds, see `error_bound`.
        
        Returns:
            The requested bound, or a dictionary of the requested bounds, see `error_bound`.
        """
        if u is None: u = self.solve(mu)
        return _bounds(self._output, 'output', lambda mu, u: np.abs(self.output(mu, u)), (mu, u), aub, rub, alb, rlb)


class GalerkinROM(GalerkinFOM[Mu], ROM[Mu]):
    r"""
    Reduced-order Galerkin model.
    
    A Galerkin reduced-order model is a special `ROM` for `GalerkinFOM`, where the trial space :math:`U` and test space :math:`V` are equal and thus also the reduced bases :math:`U_N` and :math:`V_N`, i.e. the trial-to-test operator of the reduced model is the identity.
    
    The flags ``coercive`` and ``symmetric`` are inherited from the FOM (the Galerkin projection preserves both). If the FOM is ``coercive``, its stability constant, used by the error estimators, is the coercivity constant, otherwise the inf-sup constant (see `ParametricGalerkinOperator`).
    """
    
    @property
    def V_basis(self) -> AffineLinear[Mu, Vector]:
        if self.U_basis is None: return None
        return wrap_affinelinear(self.U_basis)
    
    @property
    def coercive(self) -> bool:
        return self.fom.coercive
    
    @property
    def symmetric(self) -> bool:
        return self.fom.symmetric
    
    def __init__(self, 
                 fom: GalerkinFOM[Mu],
                 state: StateEstimator[Mu] | None = None,
                 output: OutputEstimator[Mu] | None = None,
                 solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector] = None):
        r"""
        Args:
            fom:
                Full-order model to reduce.
            state:
                Estimator of the state error. Required for `error_bound`, see `ROM`.
            output:
                Estimator of the output error. Required for `output_error_bound`, see `ROM`.
            solver:
                Solver for the reduced linear system. Defaults to :class:`DirectSolver`.
        """
        if not isinstance(fom, GalerkinFOM):
            raise ValueError("The FOM must be a GalerkinFOM for a GalerkinROM.")
        trial2test = lambda basis: wrap_affinelinear(basis)
        ROM.__init__(self, fom, state, output, trial2test, solver)
        
    def _mark_for_assembly(self, U = False, V = False):
        super()._mark_for_assembly(U, U)

    def add_basis(self, basis: AffineLinear[Mu, Vector] | Vector):
        self._add_basis_U(basis)
    
    def orthonormalize(self, U: InnerProduct[Mu] | Matrix | None = None):
        self._orthonormalize_U(U)        
        
class PrimalDualROM(ROM[Mu], PrimalDualFOM[Mu]):
    r"""
    Primal-dual reduced-order Petrov-Galerkin model, see `ROM` and `PrimalDualFOM`.
    
    The dual model ``dual`` reduces the dual problem :math:`B(\mu)^* z(\mu) = -l(\mu)` with the dual trial basis :math:`Z_N`. Its solution corrects the output by the primal residual :math:`r(\mu) = f(\mu) - B(\mu) U_N u_N(\mu)`,
    
    .. math::
        s_N(\mu) = l(\mu)^T U_N u_N(\mu) - r(\mu)^T Z_N z_N(\mu),
    
    whose error decays like the product of the primal and dual residual, see `PrimalDualResidualOutputEstimator`.
    """
    
    dual: PrimalDualROM[Mu]
    """Dual model."""

    _B_mixed_private: AffineLinear[Mu, Matrix] | None = None
    _need_assemble_B_mixed: bool = False
    r"""Flag to indicate whether the mixed operator needs to be reassembled."""

    @property
    def _B_mixed(self) -> AffineLinear[Mu, Matrix] | None:
        r"""Mixed operator :math:`Z_N^T B(\mu) U_N` of dual and primal trial basis, assembled on demand."""
        self._assemble_B_mixed()
        return self._B_mixed_private
    
    def __init__(self, 
                 fom: PrimalDualFOM[Mu],
                 state: StateEstimator[Mu] | None = None,
                 output: PrimalDualOutputEstimator[Mu] | None = None,
                 dual_state: StateEstimator[Mu] | None = None,
                 primal_trial2test: Callable[[Vector], AffineLinear[Mu, Vector]] = None,
                 dual_trial2test: Callable[[Vector], AffineLinear[Mu, Vector]] = None,
                 solver: list[Solver | Callable[[Matrix, Vector, Vector|None], Vector]] | Solver | Callable[[Matrix, Vector, Vector|None], Vector] = None,
                 _dual: PrimalDualROM[Mu] = None):
        r"""
        Args:
            fom:
                Full-order model to reduce.
            state:
                Estimator of the primal state error. Required for `error_bound`, see `ROM`.
            output:
                Estimator of the error of the primal-dual output, e.g. `PrimalDualResidualOutputEstimator`. Required for `output_error_bound`.
            dual_state:
                Estimator of the dual state error, used by the dual model ``dual``. As the constants of primal and dual model coincide, it can be based on the same estimators of constants as ``state``.
            primal_trial2test:
                Trial-to-Test operator for the primal model. See `ROM` and `PrimalDualFOM` for details.
            dual_trial2test:
                Trial-to-Test operator for the dual model. See `ROM` and `PrimalDualFOM` for details.
            solver:
                List of two solvers for the primal and dual model, respectively. Alternatively, a single solver which is used for both models. See also `ROM` and `PrimalDualFOM`.
        """
        
        solver   = _primal_dual_pair(solver,   "Solver must be a list of two solvers for primal and dual.")
        
        super().__init__(fom, trial2test=primal_trial2test, solver=solver[0])
        self.dual = PrimalDualROM(fom.dual, dual_state, None, None, dual_trial2test, None, solver[1], _dual=self) if _dual is None else _dual
        # linked after the dual model exists, as the estimators may use it
        self._state = _connect_estimator(self, state, 'state', StateEstimator)
        self._output = _connect_estimator(self, output, 'output', PrimalDualOutputEstimator)
        
        
    def _assemble_B_mixed(self):
        r"""Assemble the mixed operator if marked, for this model and its dual model."""
        if self._need_assemble_B_mixed:
            self._need_assemble_B_mixed = False
            self.dual._need_assemble_B_mixed = False
            if self.dual.U_basis is not None and self.U_basis is not None:
                self._B_mixed_private = self.dual.U_basis.T @ self.fom.B @ self.U_basis
                self.dual._B_mixed_private = self._B_mixed_private.T
            else:
                self._B_mixed_private = None
                self.dual._B_mixed_private = None
                
    def _mark_for_assembly(self, U: bool = False, V: bool = False):
        super()._mark_for_assembly(U, V)
        if U: 
            self._need_assemble_B_mixed = True
            self.dual._need_assemble_B_mixed = True
        
    def assemble(self):
        super().assemble()
        super(PrimalDualROM, self.dual).assemble()
        self._assemble_B_mixed()

    def output(self: PrimalDualROM[Mu], mu: Mu, u: Vector | None = None, z: Vector | None = None) -> Vector:
        r"""
        Primal-dual output :math:`s_N(\mu) = l(\mu)^T U_N u_N(\mu) - r(\mu)^T Z_N z_N(\mu)`, see `PrimalDualROM`.
        
        Args:
            mu:
                Parameter value at which to compute the output.
            u:
                Reduced primal solution. If ``None``, computed via :meth:`solve`.
            z:
                Reduced dual solution. If ``None``, computed via ``dual.solve``.
        
        Returns:
            The output, a scalar for a single output and an array of shape ``(p,)`` for ``p`` outputs.
        """
        if self.l is None:
            raise ValueError("No output functional defined for this model.")
        if u is None: u = self.solve(mu)
        if z is None: z = self.dual.solve(mu)
        return (self.l(mu).T @ u # Classical primal output
                + super(PrimalDualROM, self.dual).output(mu, z) + z.T @ self._B_mixed(mu) @ u) # Primal dual correction (primal residual evaluated at dual solution)
    
    def output_error_bound(self: PrimalDualROM[Mu], mu: Mu, u: Vector = None, z: Vector = None,
                           aub: bool = True, rub: bool = False, alb: bool = False, rlb: bool = False) -> float | np.ndarray | dict:
        r"""
        Guaranteed a-posteriori bounds of the error :math:`|s(\mu) - s_N(\mu)|` of the primal-dual output, given by the output estimator.
        
        Args:
            mu:
                Parameter value at which to estimate the error.
            u:
                Reduced primal solution. If ``None``, computed via :meth:`solve`.
            z:
                Reduced dual solution. If ``None``, computed via ``dual.solve``.
            aub, rub, alb, rlb:
                Requested bounds, see `ROM.output_error_bound`.
        """
        if u is None: u = self.solve(mu)
        if z is None: z = self.dual.solve(mu)
        return _bounds(self._output, 'output', lambda mu, u, z: np.abs(self.output(mu, u, z)), (mu, u, z), aub, rub, alb, rlb)
        
        
class PrimalDualGalerkinROM(GalerkinROM[Mu], PrimalDualROM[Mu]):
    r"""Primal-dual reduced-order Galerkin model, see `GalerkinROM` and `PrimalDualGalerkinFOM`.
    """

    dual: PrimalDualGalerkinROM[Mu]
    """Dual model."""
    
    def __init__(self, 
                 fom: PrimalDualGalerkinFOM[Mu],
                 state: StateEstimator[Mu] | None = None,
                 output: PrimalDualOutputEstimator[Mu] | None = None,
                 dual_state: StateEstimator[Mu] | None = None,
                 solver: list[Solver | Callable[[Matrix, Vector, Vector|None], Vector]] | Solver | Callable[[Matrix, Vector, Vector|None], Vector] = None,
                 _dual: PrimalDualGalerkinROM[Mu] = None):
        r"""
        Args:
            fom:
                Full-order model to reduce.
            state, output, dual_state:
                Estimators of the primal state error, of the error of the primal-dual output and of the dual state error, see `PrimalDualROM`.
            solver:
                List of two solvers for the primal and dual model, respectively. Alternatively, a single solver which is used for both models. See also `GalerkinROM` and `PrimalDualGalerkinFOM`.
        """
        
        solver   = _primal_dual_pair(solver,   "Solver must be a list of two solvers for primal and dual.")

        super().__init__(fom, solver=solver[0])
        self.dual = PrimalDualGalerkinROM(fom.dual, dual_state, None, None, solver[1], _dual=self) if _dual is None else _dual
        # linked after the dual model exists, as the estimators may use it
        self._state = _connect_estimator(self, state, 'state', StateEstimator)
        self._output = _connect_estimator(self, output, 'output', PrimalDualOutputEstimator)