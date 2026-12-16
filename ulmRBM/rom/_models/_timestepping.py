r"""
Time-stepping reduced-order models for initial value problems.
"""

from __future__ import annotations

__all__ = [
    'StationaryTimeSteppingGalerkinROM',
]

from collections.abc import Callable

import numpy as np

from ulmRBM.core import NO_MU, Mu, Matrix, Vector
from ulmRBM.solver import Solver, DirectSolver
from ulmRBM.affine import AffineLinear
from ulmRBM.fom import ParametricGalerkinOperator, TimeSteppingSolution, StationaryTimeSteppingGalerkinFOM
from ulmRBM.products import InnerProduct, EuclideanInnerProduct, RestrictedInnerProduct, orthonormalize

from ..estimators import TimeSteppingStateEstimator
from ..estimators._norms import _TimeSteppingResidual
from .._utils import OnlineEfficiencyWarning
from ._common import _ResidualProvider, _bounds, _connect_estimator


class StationaryTimeSteppingGalerkinROM(StationaryTimeSteppingGalerkinFOM[Mu], _ResidualProvider[Mu]):
    r"""Reduced-order model for time-stepping problems with a Galerkin operator and stationary operators.
    
    This reduced-order model approximates the space :math:`W` in `StationaryTimeSteppingGalerkinFOM` by a low-dimensional subspace :math:`W^N \subset W` spanned by :math:`W_{\text{basis}}`.
    
    A-posteriori bounds of the state errors at all time points are given by a state estimator passed to the constructor, see `error_bound`.
    """
    
    fom: StationaryTimeSteppingGalerkinFOM[Mu]
    """Underlying full-order model."""
    
    W_basis: Vector | None
    """:math:`(n,N)` trial space basis matrix, where :math:`N` is the dimension of the reduced trial space."""
    
    _state: TimeSteppingStateEstimator[Mu] | None
    r"""Estimator of the state errors, required for `error_bound`."""
    
    _W_basis: Vector | None = None
    
    _need_assemble: bool = True
     
    @property
    def LI(self) -> ParametricGalerkinOperator[Mu, Matrix]:
        self.assemble()
        return self._LI
    @LI.setter
    def LI(self, value: AffineLinear[Mu, Matrix]):
        if value is not None:
            self._LI = ParametricGalerkinOperator(value, self.W, coercive=self.fom.LI.coercive, symmetric=self.fom.LI.symmetric)
        else:
            self._LI = None
        
    @property
    def LE(self) -> ParametricGalerkinOperator[Mu, Matrix]:
        self.assemble()
        return self._LE
    @LE.setter
    def LE(self, value: AffineLinear[Mu, Matrix]):
        if value is not None:
            self._LE = ParametricGalerkinOperator(value, self.W, coercive=self.fom.LE.coercive, symmetric=self.fom.LE.symmetric)
        else:
            self._LE = None
        
    @property
    def b(self) -> np.ndarray[AffineLinear[Mu, Vector]]:
        self.assemble()
        return self._b
    @b.setter
    def b(self, value: np.ndarray[AffineLinear[Mu, Vector]]):
        self._b = value
        
    @property
    def u0(self) -> AffineLinear[Mu, Vector]:
        self.assemble()
        return self._u0
    @u0.setter
    def u0(self, value: AffineLinear[Mu, Vector]):
        self._u0 = value
        
    @property
    def l(self) -> AffineLinear[Mu, Vector] | None:
        self.assemble()
        return self._l
    @l.setter
    def l(self, value: AffineLinear[Mu, Vector] | None):
        self._l = value
        
    @property
    def W_basis(self) -> Vector:
        return self._W_basis
    
    @property
    def _followed_basis(self) -> Vector | None:
        return self._W_basis
    
    def _store_basis(self, value: Vector | None):
        self._W_basis = value
        self._need_assemble = True
        self.W = None if value is None else self.fom.W.restrict(value)
    
    def _make_residual(self) -> _TimeSteppingResidual[Mu]:
        r"""Evaluator of the residuals of the time steps and of the error of the initial value, online-efficient unless the inner product of :math:`W` is parameter-dependent."""
        if self.fom.W.is_parametric:
            OnlineEfficiencyWarning.issue("The residual of the reduced-order model", "the inner product of W is parameter-dependent, so it is evaluated in the full dimension")
        return _TimeSteppingResidual(self.fom)
        
    
    @property
    def n(self):
        return 0 if self.W_basis is None else self.W_basis.shape[1]

    def __init__(self, fom: StationaryTimeSteppingGalerkinFOM[Mu],
                 state: TimeSteppingStateEstimator[Mu] | None = None,
                 solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector] | None = None):
        r"""
        Args:
            fom:
                Full-order model for which to construct the reduced-order model.
            state:
                Estimator of the state errors, e.g. `ResidualTimeSteppingStateEstimator`. Required for `error_bound`. It is linked to the model, see `ErrorEstimator.rom`.
            solver:
                Solver for the implicit operations. Defaults to a direct solver with factorization.
        """
        self.fom = fom
        self.t = fom.t
        self._solver = solver if solver is not None else DirectSolver(factorize=True)
        self._followers = []
        self._state = _connect_estimator(self, state, 'state', TimeSteppingStateEstimator)
        
    def enrich_estimators(self, mu: Mu, state: bool = False):
        r"""
        Enrich the selected estimators with the offline sample :math:`\mu`, see `ErrorEstimator.enrich`.
        
        Everything an estimator is based on is enriched as well; samples already used are skipped.
        
        Args:
            mu:
                Parameter value :math:`\mu`.
            state:
                If ``True``, enrich the state estimator.
        """
        if state:
            if self._state is None:
                raise ValueError("No state estimator was given to the reduced-order model.")
            self._state.enrich(mu)
        
    def assemble(self):
        r"""Assemble the reduced-order model based on the reduced basis.
        
        This method is in most cases called internally anyways. But if you want to ensure, that the reduced-order model is ready for the online stage, you might call this method.
        """
        self._assemble_followers()
        if not self._need_assemble: return
        self._need_assemble = False
        
        if self.W_basis is not None:
            W_basis = self._W_basis
            self.LI = W_basis.T @ self.fom.LI.B @ W_basis
            self.LE = W_basis.T @ self.fom.LE.B @ W_basis
            self.b = W_basis.T @ self.fom.b
            self.l = W_basis.T @ self.fom.l if self.fom.l is not None else None
            
            if not self.fom.W.is_parametric:
                # orthogonal projection of u0 onto W_basis w.r.t. the self.fom.W inner product if W is parameter-independent
                solver = DirectSolver(factorize=True)
                Ub_U_Ub = self.W(NO_MU)
                Ub_U = W_basis.T @ self.fom.W(NO_MU)
                orthogonal_projection = lambda u: solver(Ub_U_Ub, Ub_U @ u)
                self.u0 = self.fom.u0.apply2data(orthogonal_projection)
            else:
                solver = DirectSolver(factorize=True)
                projection = lambda u: solver(self.W_basis, u)
                self.u0 = self.fom.u0.apply2data(projection)
            
        else:
            self.LI = None
            self.LE = None
            self.b = None
            self.u0 = None
            self.l = None
        
        
    def add_basis(self, basis: Vector):
        r"""Add new basis vectors to ``W_basis``.
        
        Args:
            basis:
                New basis vectors :math:`(n, k)` to append.
        """
        if basis.ndim == 1: basis = basis.reshape(-1,1)
        if basis.shape[0] != self.fom.n:
            raise ValueError("Basis vector has incompatible dimension.")
        self._append_basis(basis)
        
        
    def orthonormalize(self, U: InnerProduct[Mu] | Matrix | None = None):
        """
        Orthonormalize ``W_basis`` with respect to a specified inner product.
        
        Performs orthonormalization using a parameter-independent
        inner product. This improves numerical stability and ensures well-conditioned
        reduced system matrices.
        
        Args:
            U:
                Parameter-independent inner product for orthonormalization.
                If ``None`` and :attr:`fom.W` is parameter-independent, uses :attr:`fom.W`.
                Otherwise uses Euclidean inner product.
        """
        if U is None: 
            if self.fom.W.is_parametric:
                U = EuclideanInnerProduct(self.fom.W.shape[0])
            else:
                U = self.fom.W
                
        _, Q = orthonormalize(self.W_basis, U)
        self._rotate_basis(Q)
        
        
    def reconstruct(self, mu: Mu, u: TimeSteppingSolution = None) -> TimeSteppingSolution:
        r"""
        Reconstruct a full-order function from the reduced coefficients.
        
        Computes :math:`W_{\text{basis}} u_N(\mu)` to obtain the full-order representation of the reduced solution :math:`u_N(\mu)`.
        
        Args:
            mu:
                Parameter value at which to reconstruct the solution.
            u:
                Optional reduced-order solution. If ``None``, the reduced solution at :math:`\mu` is computed via :meth:`solve` and then reconstructed.
        
        Returns:
            :math:`(n,)` reduced-order approximation of the full-order solution.
        """
        if u is None: u = self.solve(mu)
        return TimeSteppingSolution(u.t, self.W_basis @ u.u)
    
    
    def error(self, mu: Mu, u: TimeSteppingSolution = None, u_fom: TimeSteppingSolution = None) -> np.ndarray:
        r"""
        Compute the true error between reduced and full-order solutions at each time step.
        
        Computes :math:`e_k := \|u(t_k;\mu) - W_{\text{basis}} u_N(t_k;\mu)\|_W` where :math:`u(t_k;\mu)` is the full-order solution and :math:`W_{\text{basis}} u_N(t_k;\mu)` is the reconstructed reduced solution at time :math:`t_k`.
        
        Args:
            mu:
                Parameter value at which to compute the error.
            u:
                Reduced-order solution. If ``None``, computed via :meth:`solve`.
            u_fom:
                Full-order solution. If ``None``, computed via :meth:`fom.solve`.
        
        Returns:
            True error :math:`e = (e_0, \ldots, e_K) \in \mathbb{R}^{K+1}`.
        """
        if u is None: u = self.solve(mu)
        if u_fom is None: u_fom = self.fom.solve(mu)
        u = self.reconstruct(mu, u)
        if len(u.t) != len(u_fom.t) or np.max(np.abs(u.t - u_fom.t)) > 1e-12:
            raise ValueError("Time points of ROM and FOM solution do not match.")
        return self.fom.W.norm(mu, u.u - u_fom.u)
        
        
    def error_bound(self, mu: Mu, u: TimeSteppingSolution = None, aub: bool = True, rub: bool = False, alb: bool = False, rlb: bool = False) -> np.ndarray | dict:
        r"""
        Guaranteed a-posteriori bounds of the state errors :math:`e_k := \|u(t_k;\mu) - W_{\text{basis}} u_N(t_k;\mu)\|_W` at all time points, given by the state estimator, see e.g. `ResidualTimeSteppingStateEstimator`.
        
        The relative bounds are formed per time point as in `ROM.error_bound`, with :math:`\|W_{\text{basis}} u_N(t_k;\mu)\|_W`.
        
        Args:
            mu:
                Parameter value at which to estimate the error.
            u:
                Reduced-order solution. If ``None``, computed via :meth:`solve`.
            aub, rub, alb, rlb:
                Requested bounds, see `ROM.error_bound`.
                
        Returns:
            The requested bounds :math:`(\Delta_0, \ldots, \Delta_K)`, or a dictionary of them, see `ROM.error_bound`.
        """
        if u is None: u = self.solve(mu)
        if (rub or rlb) and isinstance(self.W, RestrictedInnerProduct):
            OnlineEfficiencyWarning.issue("The relative error bound", "the inner product of W has no reduced matrix, so the norms of the reduced solution are evaluated in the full dimension")
        return _bounds(self._state, 'state', lambda mu, u: self.W.norm(mu, u.u), (mu, u), aub, rub, alb, rlb)
