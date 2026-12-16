r"""
Time-stepping reduced-order models for initial value problems.
"""

from __future__ import annotations

__all__ = [
    'StationaryTimeSteppingGalerkinROM',
    'DualSTSGalerkinROM',
    'PrimalDualSTSGalerkinROM'
]

from collections.abc import Callable

import numpy as np

from ulmRBM.core import NO_MU, Mu, Matrix, Vector
from ulmRBM.solver import Solver, DirectSolver
from ulmRBM.affine import AffineLinear
from ulmRBM.fom import ParametricGalerkinOperator, TimeSteppingSolution, StationaryTimeSteppingGalerkinFOM, PrimalDualStationaryTimeSteppingGalerkinFOM, DualStationaryTimeSteppingGalerkinFOM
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


    def output_error_bound(self, mu: Mu, u: TimeSteppingSolution = None) -> float:
        r"""FIXME Guaranteed a-posteriori upper bound of the output error.
        
        Computes the error bound
        
        .. math::
            |l(\mu) u(\mu) - l_N(\mu) u_N(\mu)| \leq \|l(\mu)\|_{U'} \frac{\|r(\mu)\|_{V'}}{\sigma_{\text{LB}}(\mu)}
            
        where :math:`r(\mu) = f(\mu) - B(\mu) U_N u_N(\mu)` is the residual and :math:`\sigma_{\text{LB}}(\mu)` is a lower bound for the stability constant of the full-order model.
        
        .. note::
            For an better error bound, consider `PrimalDualROM` / `PrimalDualGalerkinROM`.
        
        Args:
            mu:
                Parameter value at which to compute the error bound.
            u:
                Reduced-order solution vector :math:`(N,)`. If ``None``, computed via :meth:`solve`.
                
        Returns:
            Guaranteed upper bound of the output error.
        """
        return self._residual_evaluator.dual_norm_output(mu) * self.error_bound(mu, u)[-1]

class DualSTSGalerkinROM(StationaryTimeSteppingGalerkinROM[Mu]):
    
    primal: PrimalDualSTSGalerkinROM[Mu]

    _need_assemble_mixed: bool = False

    @property
    def W_basis(self) -> Vector:
        return self._W_basis
    @W_basis.setter
    def W_basis(self, value: Vector):
        self._W_basis = value
        self._need_assemble = True
        self._need_assemble_mixed = True
        self.W = self.fom.W.restrict(self._W_basis)

    def __init__(self, fom: DualStationaryTimeSteppingGalerkinFOM[Mu],
                    M_stability: StabilityEstimator[Mu],
                    A_stability: StabilityEstimator[Mu],
                    primal: PrimalDualSTSGalerkinROM[Mu],
                    solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector] = DirectSolver(factorize=True),
                    residual: None | str = None):
        r"""
        Args:
            fom:
                Full-order model for which to construct the reduced-order model.
            LI_stability:
                Stability estimator for the implicit operator ``fom.LI``.
            LE_continuity:
                Continuity estimator for the explicit operator ``fom.LE``.
            solver:
                Solver for the implicit operations. If ``None``, uses a direct solver with factorization.
            residual: 
                Method to evaluate the residual; takes values ``'affine'`` or ``'full'``.
                Required for residual-based error bounds, see `error_bound`. The option ``'affine'`` is only applicable if the test space inner product is parameter independent. This method exploits the affine structure of the problem and thus is online-efficent. The option ``'full'`` is a fall back that delegates all calculations to the full-order model and is thus not online-efficient. If ``None``, defaults to ``'affine'`` if possible, otherwise ``'full'``.
        """
        self.fom = fom
                        
        if residual is None:
            if fom.W.is_parametric:
                from warnings import warn
                warn("An affine decomposition of the residual is not possible for FOMs with parameter-dependent test space inner product. Thus, the error bounds can not be evaluated online efficient.", UserWarning)
                residual = 'full'
            else:
                residual = 'affine'
        
        self.fom = fom
        self.t = fom.t
        self._solver = solver
        self._A_stability_estimator = A_stability
        self._M_stability_estimator = M_stability
        self._LI_stability_estimator  = None # Not used for this ROM
        self._LE_continuity_estimator = None # Not used for this ROM
        
        if residual == 'affine':
            # self._residual_evaluator = AffineTimeSteppingResidualNormEvaluator(self)
            self._residual_evaluator = FullDualTimeSteppingResidualNormEvaluator(self)
            from warnings import warn
            warn("Affine decomposition of the residual for dual problem not implemented yet.", UserWarning)
        elif residual == 'full':
            self._residual_evaluator = FullDualTimeSteppingResidualNormEvaluator(self)
        else:
            raise ValueError("Invalid option for 'residual'. Must be either 'affine' or 'full' or None.")
        self.primal = primal

    def solve(self, mu: Mu) -> TimeSteppingSolution[Mu]:
        r"""Solve the time-stepping problem for a given parameter.
        
        Args:
            mu:
                Parameter for which to solve the time-stepping problem.
                
        Returns:
            Solution for the given parameter.
        """
        
        LI = self.LI.B(mu)
        LE = self.LE.B(mu)
        b = self.b(mu)
        
        u = np.zeros((self.n, self.K+1))
        u[:,self.K] = self._solver(LI, b)
        for k in range(self.K,0,-1):
            u[:,k-1] = self._solver(LI, LE @ u[:,k], u[:,k])
            
        return TimeSteppingSolution(self.t, u)

    def error_bound(self, mu: Mu, z: TimeSteppingSolution = None) -> np.ndarray:
        r"""FIXME error bound for spatio temporal energy norm 
        """
        if z is None: z = self.solve(mu)

        M_stability = self._M_stability_estimator(mu)
        KplusOne_err = self._residual_evaluator.initial_error(mu, z)
        
        A_stability = self._A_stability_estimator(mu)
        r = self._residual_evaluator.dual_norm(mu, z)
        r2 = np.flip(np.cumsum(np.flip(r**2))) # cumsum backwards

        bound = np.sqrt(r2/A_stability/self.fom.dt + (KplusOne_err**2)/M_stability)

        return np.concatenate((bound, [np.nan])) # bound not defined for t_{K+1}

    def error(self, mu: Mu, z: TimeSteppingSolution = None, z_fom: TimeSteppingSolution = None) -> np.ndarray:
        r"""
            FIXME Compute the true error between reduced and full-order solutions at each time step.
        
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
        if z is None: z = self.solve(mu)
        if z_fom is None: z_fom = self.fom.solve(mu)
        z = self.reconstruct(mu, z)
        if len(z.t) != len(z_fom.t) or np.max(np.abs(z.t - z_fom.t)) > 1e-12:
            raise ValueError("Time points of ROM and FOM solution do not match.")
        return self.fom.spatio_temporal_energy_norm(mu, z.u - z_fom.u)

    def assemble(self):
        r"""Assemble the reduced-order model based on the reduced basis.
        
        This method is in most cases called internally anyways. But if you want to ensure, that the reduced-order model is ready for the online stage, you might call this method.
        """
        if not self._need_assemble: return
        self._need_assemble = False
        
        if self.W_basis is not None:
            W_basis = self._W_basis
            self.LI = W_basis.T @ self.fom.LI.B @ W_basis
            self.LE = W_basis.T @ self.fom.LE.B @ W_basis
            self.b = W_basis.T @ self.fom.b
            
        else:
            self.LI = None
            self.LE = None
            self.b = None

        self.primal.assemble()

class PrimalDualSTSGalerkinROM(StationaryTimeSteppingGalerkinROM[Mu]):
    
    dual: DualSTSGalerkinROM[Mu]

    _A_stability_estimator: StabilityEstimator[Mu]
    _M_stability_estimator: StabilityEstimator[Mu]
    _M_continuity_estimator: ContinuityEstimator[Mu]

    _LI_B_mixed: AffineLinear[Mu, Matrix] | None = None
    _LI_B_mixed_private: AffineLinear[Mu, Matrix] | None = None
    _LE_B_mixed: AffineLinear[Mu, Matrix] | None = None
    _LE_B_mixed_private: AffineLinear[Mu, Matrix] | None = None
    _b_mixed: AffineLinear[Mu, Vector] | None = None
    _b_mixed_private: AffineLinear[Mu, Vector] | None = None
    _need_assemble_mixed: bool = False

    @property
    def _LI_B_mixed(self) -> AffineLinear[Mu, Matrix]:
        self._assemble_B_mixed()
        return self._LI_B_mixed_private

    @property
    def _LE_B_mixed(self) -> AffineLinear[Mu, Matrix]:
        self._assemble_B_mixed()
        return self._LE_B_mixed_private

    @property
    def _b_mixed(self) -> AffineLinear[Mu, Matrix]:
        self._assemble_B_mixed()
        return self._b_mixed_private

    @property
    def W_basis(self) -> Vector:
        return self._W_basis
    @W_basis.setter
    def W_basis(self, value: Vector):
        self._W_basis = value
        self._need_assemble = True
        self._need_assemble_mixed = True
        self.W = self.fom.W.restrict(self._W_basis)

    def __init__(self, fom: PrimalDualStationaryTimeSteppingGalerkinFOM[Mu],
                    LI_stability: StabilityEstimator[Mu],
                    LE_continuity: ContinuityEstimator[Mu],
                    M_stability: StabilityEstimator[Mu],
                    M_continuity: ContinuityEstimator[Mu],
                    A_stability: StabilityEstimator[Mu],
                    solver: list[Solver | Callable[[Matrix, Vector, Vector|None], Vector]] | Solver | Callable[[Matrix, Vector, Vector|None], Vector] = DirectSolver(factorize=True),
                    residual: None | str = None,
                    _dual: DualSTSGalerkinROM[Mu] = None):
        r"""
        Args:
            fom:
                Full-order model for which to construct the reduced-order model.
            LI_stability:
                Stability estimator for the implicit operator ``fom.LI``.
            LE_continuity:
                Continuity estimator for the explicit operator ``fom.LE``.
            solver:
                Solver for the implicit operations. If ``None``, uses a direct solver with factorization.
            residual: 
                Method to evaluate the residual; takes values ``'affine'`` or ``'full'``.
                Required for residual-based error bounds, see `error_bound`. The option ``'affine'`` is only applicable if the test space inner product is parameter independent. This method exploits the affine structure of the problem and thus is online-efficent. The option ``'full'`` is a fall back that delegates all calculations to the full-order model and is thus not online-efficient. If ``None``, defaults to ``'affine'`` if possible, otherwise ``'full'``.
        """
        
        assert fom.l is not None
        assert fom.dual is not None

        try:
            solver = list(solver)
        except TypeError:
            solver = [solver, solver]
            
        try:
            residual = list(residual)
        except TypeError:
            residual = [residual, residual]
            
        if len(solver) != 2:
            raise ValueError("Solver must be a list of two solvers for primal and dual.")
        
        if len(residual) != 2:
            raise ValueError("Residual must be a list of two residual evaluation methods for primal and dual.")

        if LI_stability.B is not fom.LI:
            raise ValueError("The stability estimator does not match the implicit operator.")
        if LE_continuity.B is not fom.LE:
            raise ValueError("The continuity estimator does not match the explicit operator.")

        # Innit primal
        self.fom = fom
                
        if residual[0] is None:
            if fom.W.is_parametric:
                from warnings import warn
                warn("An affine decomposition of the residual is not possible for FOMs with parameter-dependent test space inner product. Thus, the error bounds can not be evaluated online efficient.", UserWarning)
                residual[0] = 'full'
            else:
                residual[0] = 'affine'
        
        self.fom = fom
        self.t = fom.t
        self._solver = solver[0]
        self._LI_stability_estimator  = LI_stability # Not usually used for this ROM
        self._LE_continuity_estimator = LE_continuity # Not usually used for this ROM
        self._A_stability_estimator = A_stability
        self._M_stability_estimator = M_stability
        self._M_continuity_estimator = M_continuity
        
        if residual[0] == 'affine':
            # self._residual_evaluator = AffineTimeSteppingResidualNormEvaluator(self)
            self._residual_evaluator = FullTimeSteppingResidualNormEvaluator(self)
            from warnings import warn
            warn("Affine decomposition of the residual not implemented yet.", UserWarning)
        elif residual[0] == 'full':
            self._residual_evaluator = FullTimeSteppingResidualNormEvaluator(self)
        else:
            raise ValueError("Invalid option for 'residual'. Must be either 'affine' or 'full' or None.")
        
        # Innit dual
        if _dual is None:
            dual = DualSTSGalerkinROM(fom.dual, M_stability, A_stability, self, solver[1], residual[1])
        else:
            dual = _dual

        self.dual = dual
        self.dual.primal = self

    def _assemble_B_mixed(self):
        if self._need_assemble_mixed or self.dual._need_assemble_mixed:
            self._need_assemble_mixed = False
            self.dual._need_assemble_mixed = False
            if self.dual.W_basis is not None and self.W_basis is not None:
                self._LI_B_mixed_private = self.dual.W_basis.T @ self.fom.LI.B @ self.W_basis
                self._LE_B_mixed_private = self.dual.W_basis.T @ self.fom.LE.B @ self.W_basis
            else:
                self._LI_B_mixed_private = None
                self._LE_B_mixed_private = None
            if self.dual.W_basis is not None:
                self._b_mixed_private = self.dual.W_basis.T @ self.fom.b
            else:
                self._b_mixed_private = None
            #self.dual._B_mixed_private = self._B_mixed_private.T
        
    def assemble(self):
        super().assemble()
        self.dual.assemble()
        self._assemble_B_mixed()

    def error_bound(self, mu: Mu, u: TimeSteppingSolution = None) -> np.ndarray:
        r"""FIXME error bound for spatio temporal energy norm 
        """
        if u is None: u = self.solve(mu)

        M_continuity = self._M_continuity_estimator(mu)
        intial_err = self._residual_evaluator.initial_error(mu, u)
        
        A_stability = self._A_stability_estimator(mu)
        r = self._residual_evaluator.dual_norm(mu, u)

        bound = np.sqrt(np.cumsum(r**2)/A_stability/self.fom.dt + M_continuity*intial_err**2)

        return np.concatenate(([np.nan], bound)) # bound not defined for t_0

    def error(self, mu: Mu, u: TimeSteppingSolution = None, u_fom: TimeSteppingSolution = None) -> np.ndarray:
        r"""
         FIXME Compute the true error between reduced and full-order solutions at each time step.
        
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
        return self.fom.spatio_temporal_energy_norm(mu, u.u - u_fom.u)

    def error_state(self, mu: Mu, u: TimeSteppingSolution = None, u_fom: TimeSteppingSolution = None) -> np.ndarray:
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
        return super().error(mu, u, u_fom)

    def error_bound_state(self, mu: Mu, u: TimeSteppingSolution = None) -> np.ndarray:
        r"""Guaranteed a-posteriori upper bound of the absolute error.
        
        Let :math:`e_k := \|u(t_k;\mu) - W_{\text{basis}} u_N(t_k;\mu)\|_W` be the error at time :math:`t_k`, where :math:`u(t_k;\mu)` is the full-order solution and :math:`W_{\text{basis}} u_N(t_k;\mu)` is the reconstructed reduced solution at time :math:`t_k`.
        
        Then, the following error bound is available:
        
        .. math::
            e_k \leq \Delta_k := \frac{1}{\sigma^I_{\text{LB}}(\mu)} (\gamma^E_{\text{UB}}(\mu) \Delta_{k-1} + \|r_k(\mu)\|_{W'}),
            
        where :math:`\sigma^I_{\text{LB}}(\mu)` is a lower bound for the stability constant of the implicit operator, :math:`\gamma^E_{\text{UB}}(\mu)` is an upper bound for the continuity constant of the explicit operator, and :math:`r_k(\mu)` is the residual at time step :math:`k`.
        
        Args:
            mu:
                Parameter value at which to estimate the error.
            u:
                Reduced-order solution. If ``None``, computed via :meth:`solve`.
                
        Returns:
            Error bound :math:`\Delta = (\Delta_0, \ldots, \Delta_K) \in \mathbb{R}^{K+1}`.
            
        .. note::
            Due to the square-root effect, the bounds are only accurate up to ``sqrt(eps)`` where ``eps`` is the machine precision. Thus, for smaller errors, the lower bounds might be wrong and the upper bounds might be overestimated.
            
        .. note::
            As usual for time-stepping schemes, the error bound grows exponentially in the number of time steps with coefficient :math:`\frac{\sigma^I_{\text{LB}}(\mu)}{\gamma^E_{\text{UB}}(\mu)}`. Thus, for long time intervals, the error bound might be extremely pessimistic. 
        """
        return super().error_bound(mu, u)

    def output(self, mu: Mu, u: TimeSteppingSolution | None = None, z: TimeSteppingSolution | None = None):
        r"""
        Compute the output of interest :math:`s(\mu) = l(\mu) u(\mu)` at the given parameter value.
        
        Args:
            mu:
                Parameter for which to solve the time-stepping problem.
            u:
                Optional time-stepping solution. If ``None``, the state is computed via :meth:`solve`.
        
        Returns:
            Output of interest :math:`s(\mu) \in \mathbb{R}^p`.
        """
        if self.l is None:
            raise ValueError("No output functional defined for this model.")
        if u is None: u = self.solve(mu)
        u = u.u
        if z is None: z = self.dual.solve(mu)
        z = z.u

        K = self.fom.K
        LIu = self._LI_B_mixed(mu) @ u[:,1:K+1]
        LEu = self._LE_B_mixed(mu) @ u[:,0:K]
        b = self._b_mixed_private(mu)
        r = LEu + b - LIu
        return (self.l(mu) @ u[:,-1] # Primal output
                + np.sum(np.sum(z[:,:-1] * r))) # Primal-dual correction

    def output_error_bound(self, mu: Mu, u: TimeSteppingSolution = None, z: TimeSteppingSolution = None) -> float:
            r"""FIXME Guaranteed a-posteriori upper bound of the output error.
            
            Computes the error bound
            
            .. math::
                |l(\mu) u(\mu) - l_N(\mu) u_N(\mu)| \leq \|l(\mu)\|_{U'} \frac{\|r(\mu)\|_{V'}}{\sigma_{\text{LB}}(\mu)}
                
            where :math:`r(\mu) = f(\mu) - B(\mu) U_N u_N(\mu)` is the residual and :math:`\sigma_{\text{LB}}(\mu)` is a lower bound for the stability constant of the full-order model.
            
            .. note::
                For an better error bound, consider `PrimalDualROM` / `PrimalDualGalerkinROM`.
            
            Args:
                mu:
                    Parameter value at which to compute the error bound.
                u:
                    Reduced-order solution vector :math:`(N,)`. If ``None``, computed via :meth:`solve`.
                    
            Returns:
                Guaranteed upper bound of the output error.
            """
            return self.error_bound(mu, u)[-1] * self.dual.error_bound(mu, z)[0]