"""
Error estimators for reduced-order models, and evaluators for the norms of residuals they are based on.
"""

from __future__ import annotations


__all__ = [
    'ErrorEstimator',
    'EfficientErrorEstimator',
    'StateEstimator',
    'ResidualStateEstimator',
    'OutputEstimator',
    'ResidualOutputEstimator',
    'PrimalDualOutputEstimator',
    'PrimalDualResidualOutputEstimator',
    'DualNormBound',
    'StabilityDualNorm',
    'ExactDualNorm',
    'TimeSteppingStateEstimator',
    'ResidualTimeSteppingStateEstimator',
]

from abc import abstractmethod
from typing import Generic, TYPE_CHECKING

import numpy as np
import scipy.sparse as sp
from scipy.linalg import block_diag

from ulmRBM.core import NO_MU, Matrix, Mu, Vector
from ulmRBM.affine import AffineLinear, wrap_affinelinear
from ulmRBM.fom import TimeSteppingSolution
from ulmRBM.products import InnerProduct, OperatorInnerProduct
from ulmRBM.rom._constants._interface import _Enrichable

if TYPE_CHECKING:
    from ulmRBM.fom import FOM
    from ulmRBM.rom import ROM, StationaryTimeSteppingGalerkinROM, StabilityEstimator, ContinuityEstimator
    from ulmRBM.fom import StationaryTimeSteppingGalerkinFOM


class _BasisFollower(Generic[Mu]):
    r"""
    Base class for objects whose data depends on a basis :math:`W` given from outside, usually the trial basis of a reduced-order model they follow, see ``ROM._add_follower``.
    
    The basis is changed via :meth:`add_basis`, :meth:`rotate_basis` and :meth:`reset_basis`. The changes are only recorded and merged into a single extension of the basis followed by a single rotation. The (expensive) computations are done by :meth:`assemble`.
    
    Subclasses implement the computations in ``_reset_basis``, ``_add_basis`` and ``_rotate_basis``.
    """
    
    _follows: ROM[Mu] | None = None
    r"""The reduced-order model whose trial basis is followed, ``None`` if the basis is set by hand."""
    
    def __init__(self):
        self.reset_basis()
    
    def add_basis(self, basis: Vector):
        r"""Append new columns to the basis :math:`W`."""
        self._new.append(basis)
        self._rotation = block_diag(self._rotation, np.eye(basis.shape[1]))
    
    def rotate_basis(self, rotation: np.ndarray):
        r"""Replace the basis :math:`W` by :math:`W \cdot \text{rotation}`."""
        self._rotation = self._rotation @ rotation
        self._needs_rotation = True
    
    def reset_basis(self):
        r"""Remove all columns of the basis :math:`W`."""
        self._needs_reset: bool = True
        r"""Whether the basis was reset since the last :meth:`assemble`."""
        self._new: list[Vector] = []
        r"""Columns appended to the basis since the last :meth:`assemble`."""
        self._rotation: np.ndarray = np.zeros((0, 0))
        r"""Merged rotation to apply after appending the new columns."""
        self._needs_rotation: bool = False
        r"""Whether :attr:`_rotation` has to be applied."""
    
    @property
    def _basis_size(self) -> int:
        r"""Number of columns of the basis :math:`W`, including recorded changes."""
        return self._rotation.shape[1]
    
    def assemble(self):
        r"""Perform the computations for all recorded changes of the basis."""
        if self._needs_reset:
            self._reset_basis()
            self._needs_reset = False
        if self._new:
            self._add_basis(np.hstack(self._new))
            self._new = []
        if self._needs_rotation:
            self._rotate_basis(self._rotation)
            self._rotation = np.eye(self._rotation.shape[1])
            self._needs_rotation = False
    
    @abstractmethod
    def _reset_basis(self):
        r"""Compute the data for an empty basis."""
        ...
    
    @abstractmethod
    def _add_basis(self, basis: Vector):
        r"""Extend the data by the new columns ``basis``."""
        ...
    
    @abstractmethod
    def _rotate_basis(self, rotation: np.ndarray):
        r"""Transform the data for the basis :math:`W \cdot \text{rotation}`."""
        ...


class _NormEvaluator(_BasisFollower[Mu]):
    r"""
    Base class for evaluating norms of affine expressions
    
    .. math::
        \|g(\mu) - A(\mu) W x\|,
    
    with :math:`g` and :math:`A` affine in :math:`\mu`, a basis :math:`W` and coefficients :math:`x`, e.g. the dual norm :math:`\|f(\mu) - B(\mu) U_N u_N\|_{V'}` of the residual of a `ROM`.
    
    If :math:`g(\mu)` has :math:`p` columns (e.g. several outputs), the norm is evaluated for each column, with the corresponding column of :math:`x`.
    
    The basis is handled as described in `_BasisFollower`; the first evaluation after a change of the basis calls :meth:`assemble`.
    """
    
    online_efficient: bool
    r"""Whether the cost of an evaluation is independent of the full dimension."""
    
    def __init__(self, ip: InnerProduct[Mu], g: AffineLinear[Mu, Vector], A: AffineLinear[Mu, Matrix]):
        r"""
        Args:
            ip:
                Inner product defining the norm.
            g:
                Affine decomposition of the vector :math:`g(\mu)`.
            A:
                Affine decomposition of the matrix :math:`A(\mu)`.
        """
        self._ip: InnerProduct[Mu] = ip
        r"""Inner product defining the norm."""
        self._g: AffineLinear[Mu, Vector] = g
        r"""Affine decomposition of :math:`g(\mu)`."""
        self._A: AffineLinear[Mu, Matrix] = A
        r"""Affine decomposition of :math:`A(\mu)`."""
        super().__init__()
    
    def __call__(self, mu: Mu, x: Vector | None = None) -> float:
        r"""Evaluate :math:`\|g(\mu) - A(\mu) W x\|`, or :math:`\|g(\mu)\|` if ``x`` is ``None``. A float if :math:`g(\mu)` is a vector, an array of the norms of all columns otherwise."""
        self.assemble()
        return self._norm(mu, x)
    
    @abstractmethod
    def _norm(self, mu: Mu, x: Vector | None) -> float:
        r"""Evaluate the norm with the current data, without :meth:`assemble`."""
        ...


class _FullNormEvaluator(_NormEvaluator[Mu]):
    r"""Evaluates the norm in the full dimension. Not online-efficient, but also applicable for parameter-dependent inner products."""
    
    online_efficient = False
    
    def _reset_basis(self):
        self._W: Vector | None = None
        r"""The basis :math:`W`, ``None`` if empty."""
    
    def _add_basis(self, basis: Vector):
        self._W = basis if self._W is None else np.hstack([self._W, basis])
    
    def _rotate_basis(self, rotation: np.ndarray):
        self._W = self._W @ rotation
    
    def _norm(self, mu: Mu, x: Vector | None) -> float:
        r = self._g(mu)
        if x is not None:
            r = r - self._A(mu) @ (self._W @ x)
        return self._ip.norm(mu, r)


class _AffineNormEvaluator(_NormEvaluator[Mu]):
    r"""Evaluates the norm online-efficiently from precomputed inner products of the affine terms. Only applicable for parameter-independent inner products."""
    
    online_efficient = True
    
    _c: Vector
    r"""Affine terms :math:`g_q` and :math:`A_q w_j`, as columns."""
    
    _r: Vector
    r"""Riesz representatives of the columns of :attr:`_c`."""
    
    _R: np.ndarray
    r"""Gram matrix of the affine terms."""
    
    def __init__(self, ip: InnerProduct[Mu], g: AffineLinear[Mu, Vector], A: AffineLinear[Mu, Matrix]):
        if ip.is_parametric:
            raise ValueError("The affine evaluation of norms only supports parameter-independent inner products.")
        super().__init__(ip, g, A)
        self._Qg: int = len(g)
        r"""Number of affine terms of :math:`g`."""
        self._QA: int = len(A)
        r"""Number of affine terms of :math:`A`."""
        self._columns: int | None = None if np.ndim(g.data[0]) == 1 else np.shape(g.data[0])[1]
        r"""Number of columns of :math:`g(\mu)`, ``None`` if :math:`g(\mu)` is a vector."""
    
    # the Gram matrix is the symmetrized pairing of c and riesz(c), which only solves if the norm requires it (e.g. for dual norms)
    def _reset_basis(self):
        self._c = np.column_stack(self._g.data)  # columns of g_1, then of g_2, ...
        self._r = self._ip.riesz(NO_MU, self._c)
        R = self._c.T @ self._r
        self._R = 0.5 * (R + R.T)
    
    def _add_basis(self, basis: Vector):
        c_new = np.empty((self._c.shape[0], basis.shape[1], self._QA))
        for q, (_, Aq_basis) in enumerate(self._A @ basis):
            c_new[:,:,q] = Aq_basis
        c_new = c_new.reshape((c_new.shape[0], -1))
        r_new = self._ip.riesz(NO_MU, c_new)
        
        R_old_new = 0.5 * (self._c.T @ r_new + self._r.T @ c_new)
        R_new_new = c_new.T @ r_new
        R_new_new = 0.5 * (R_new_new + R_new_new.T)
        
        self._c = np.hstack([self._c, c_new])
        self._r = np.hstack([self._r, r_new])
        self._R = np.block([[self._R,     R_old_new],
                            [R_old_new.T, R_new_new]])
    
    def _rotate_basis(self, rotation: np.ndarray):
        rotation = np.kron(rotation, np.eye(self._QA))
        Qg = self._Qg * (self._columns or 1)
        self._c[:,Qg:] = self._c[:,Qg:] @ rotation
        self._r[:,Qg:] = self._r[:,Qg:] @ rotation
        self._R[Qg:,:] = rotation.T @ self._R[Qg:,:]
        self._R[:,Qg:] = self._R[:,Qg:] @ rotation
    
    def _norm(self, mu: Mu, x: Vector | None) -> float | np.ndarray:
        theta_g = np.array([theta(mu) for theta in self._g.theta]).reshape(-1)
        p = self._columns or 1
        if x is not None:
            theta_A = np.array([theta(mu) for theta in self._A.theta]).reshape(-1)
            x = np.reshape(x, (len(x), -1))
        norms = np.empty(p)
        for i in range(p):
            idx = np.arange(self._Qg) * p + i  # rows of the terms of column i of g
            theta = theta_g
            if x is not None:
                idx = np.concatenate((idx, np.arange(self._Qg * p, self._R.shape[0])))
                theta = np.concatenate((theta_g, np.outer(-x[:, min(i, x.shape[1] - 1)], theta_A).reshape(-1)))
            norms[i] = np.sqrt(abs(theta @ self._R[np.ix_(idx, idx)] @ theta))
        return norms if self._columns else norms[0]
    
    
    
    
def _hstack(left: Matrix, right: Matrix) -> Matrix:
    r"""Horizontal concatenation of two matrices, sparse if one of them is sparse."""
    if sp.issparse(left) or sp.issparse(right):
        return sp.hstack([left, right], format='csr')
    return np.hstack([left, right])


class _TimeSteppingResidual(_BasisFollower[Mu]):
    r"""
    Evaluator of the dual norms of the residuals of a reduced time-stepping scheme, see `StationaryTimeSteppingGalerkinFOM`,
    
    .. math::
        \|r_k(\mu)\|_{W'} = \|b_k(\mu) + \mathcal{L}^E(\mu) W u_{N,k} - \mathcal{L}^I(\mu) W u_{N,k+1}\|_{W'}, \quad k = 0, \ldots, K-1,
    
    and of the error :math:`\|u_0(\mu) - W u_{N,0}\|_W` of the initial value, for a basis :math:`W` and reduced coefficients :math:`u_{N,k}`.
    
    The residuals of all time steps are the columns of :math:`g(\mu) - A(\mu) \tilde W x` with :math:`g = (b_0, \ldots, b_{K-1})`, :math:`A = [\mathcal{L}^I, -\mathcal{L}^E]`, the block basis :math:`\tilde W = \operatorname{diag}(W, W)` and the columns :math:`x_k = (u_{N,k+1}, u_{N,k})`. Both quantities are thus evaluated by norm evaluators, online-efficiently if the inner product of :math:`W` is parameter-independent.
    """
    
    def __init__(self, fom: StationaryTimeSteppingGalerkinFOM[Mu]):
        r"""
        Args:
            fom:
                Full-order time-stepping model.
        """
        evaluator = _FullNormEvaluator if fom.W.is_parametric else _AffineNormEvaluator
        LI, LE = fom.LI.B, fom.LE.B
        zero_I = sp.csr_matrix(LI.shape) if any(sp.issparse(d) for d in LI.data) else np.zeros(LI.shape)
        zero_E = sp.csr_matrix(LE.shape) if any(sp.issparse(d) for d in LE.data) else np.zeros(LE.shape)
        A = AffineLinear([(theta, _hstack(LI_q, zero_E)) for theta, LI_q in LI] + [(theta, _hstack(zero_I, -LE_q)) for theta, LE_q in LE])
        self._residual: _NormEvaluator[Mu] = evaluator(fom.W.dual, fom.b, A)
        r"""Evaluator of the dual norms of the residuals for the block basis :math:`\tilde W`."""
        self._initial: _NormEvaluator[Mu] = evaluator(fom.W, fom.u0, wrap_affinelinear(sp.identity(fom.n, format='csr')))
        r"""Evaluator of the error of the initial value for the basis :math:`W`."""
        super().__init__()
    
    def _reset_basis(self):
        self._residual.reset_basis()
        self._initial.reset_basis()
        self._upper: list[int] = []
        r"""Columns of the block basis :math:`\tilde W` of the form :math:`(w, 0)`, in the order of the columns :math:`w` of :math:`W`."""
        self._lower: list[int] = []
        r"""Columns of the block basis :math:`\tilde W` of the form :math:`(0, w)`, in the order of the columns :math:`w` of :math:`W`."""
    
    def _add_basis(self, basis: Vector):
        n, k = basis.shape
        m = len(self._upper) + len(self._lower)
        self._residual.add_basis(np.vstack([basis, np.zeros((n, k))]))
        self._residual.add_basis(np.vstack([np.zeros((n, k)), basis]))
        self._upper += list(range(m, m + k))
        self._lower += list(range(m + k, m + 2*k))
        self._initial.add_basis(basis)
    
    def _rotate_basis(self, rotation: np.ndarray):
        block_rotation = np.zeros((2*len(self._upper), 2*len(self._upper)))
        block_rotation[np.ix_(self._upper, self._upper)] = rotation
        block_rotation[np.ix_(self._lower, self._lower)] = rotation
        self._residual.rotate_basis(block_rotation)
        self._initial.rotate_basis(rotation)
    
    def residual_norms(self, mu: Mu, u: np.ndarray) -> np.ndarray:
        r"""
        Dual norms :math:`\|r_k(\mu)\|_{W'}`, :math:`k = 0, \ldots, K-1`.
        
        Args:
            mu:
                Parameter value :math:`\mu`.
            u:
                Reduced coefficients :math:`(u_{N,0}, \ldots, u_{N,K})` of shape ``(N, K+1)``.
        """
        self.assemble()
        if not self._upper:
            return self._residual(mu)
        x = np.zeros((2*len(self._upper), u.shape[1] - 1))
        x[self._upper] = u[:, 1:]
        x[self._lower] = u[:, :-1]
        return self._residual(mu, x)
    
    def initial_error(self, mu: Mu, u: np.ndarray) -> float:
        r"""
        Error :math:`\|u_0(\mu) - W u_{N,0}\|_W` of the initial value, for the reduced coefficients ``u`` of shape ``(N, K+1)``.
        """
        self.assemble()
        return self._initial(mu, u[:, 0] if self._upper else None)


def _quotient(a: float | np.ndarray, b: float | np.ndarray, default: float) -> float | np.ndarray:
    r"""Elementwise :math:`a/b`, with ``default`` where :math:`b` is not positive."""
    a, b = np.broadcast_arrays(a, b)
    q = np.full(a.shape, default, dtype=float)
    np.divide(a, b, out=q, where=b > 0)
    return q if q.ndim > 0 else float(q)


class ErrorEstimator(_Enrichable[Mu]):
    r"""
    Base class for a-posteriori estimators of the error between a reduced-order model and its full-order model.
    
    An estimator provides a guaranteed upper bound :math:`\Delta(\mu)` of the absolute error by its method ``upper_bound``, whose arguments depend on the kind of error, see `StateEstimator`, `OutputEstimator` and `PrimalDualOutputEstimator`.
    
    An estimator belongs to exactly one reduced-order model: it is linked to the model it is passed to, see `ROM`, or by ``estimator.rom = rom``. Several estimators can belong to the same model.
    
    :meth:`enrich` enriches the estimator with an offline sample to increase its accuracy; samples already used are skipped. Subclasses implement it in ``_enrich``.
    """
    
    _rom: ROM[Mu] | None = None
    
    @property
    def rom(self) -> ROM[Mu]:
        r"""The reduced-order model whose error is estimated. It can be set only once."""
        if self._rom is None:
            raise ValueError(f"{self.__class__.__name__} belongs to no reduced-order model. Pass it to the constructor of the model or set its 'rom'.")
        return self._rom
    @rom.setter
    def rom(self, rom: ROM[Mu]):
        if rom is self._rom:
            return
        if self._rom is not None:
            raise ValueError(f"{self.__class__.__name__} already belongs to another reduced-order model. Use a separate estimator for each model.")
        self._link_rom(rom)
        self._rom: ROM[Mu] = rom
    
    def _link_rom(self, rom: ROM[Mu]):
        r"""Optional method, called once when the estimator is linked to ``rom``: checks whether the estimator can be used for ``rom`` and sets up what it needs from it, e.g. lets data follow the basis of ``rom``."""
        pass


class _ResidualEstimator(ErrorEstimator[Mu]):
    r"""Base class for estimators based on the dual norm of the residual of the reduced-order model. Linking the estimator to a model sets up the evaluator of the residual of the model, shared by all its estimators."""
    
    def _link_rom(self, rom: ROM[Mu]):
        super()._link_rom(rom)
        rom._require_residual()


class EfficientErrorEstimator(ErrorEstimator[Mu]):
    r"""
    Base class for error estimators that also provide a guaranteed lower bound :math:`\delta(\mu)` of the absolute error by :meth:`lower_bound`, with the same arguments as ``upper_bound``.
    
    The lower bound might require additional data. Whether it is available is given by :attr:`lower_bound_available`, i.e., subclasses are able to provide a lower bound, but it might not be enabled.
    """
    
    def __init__(self, lower_bound_available: bool):
        r"""
        Args:
            lower_bound_available:
                Whether :meth:`lower_bound` can be evaluated.
        """
        self._lower_bound_available: bool = lower_bound_available
    
    @property
    def lower_bound_available(self) -> bool:
        r"""Whether :meth:`lower_bound` can be evaluated."""
        return self._lower_bound_available
    
    def lower_bound(self, mu: Mu, *args) -> float | np.ndarray:
        r"""Guaranteed lower bound of the absolute error, with the same arguments as ``upper_bound``. Raises a ``ValueError`` if it is not available."""
        if not self.lower_bound_available:
            raise ValueError(f"The lower bound of {self.__class__.__name__} is not available, see its documentation for the required data.")
        return self._lower_bound(mu, *args)
    
    @abstractmethod
    def _lower_bound(self, mu: Mu, *args) -> float | np.ndarray:
        r"""Lower bound of the absolute error, only called if it is available."""
        ...


class StateEstimator(ErrorEstimator[Mu]):
    r"""
    Base class for estimators of the state error :math:`\|u(\mu) - U_N u_N(\mu)\|_U`.
    
    For a reduced solution with several columns, e.g. the dual solution of a primal-dual model with several outputs, the error is bounded per column.
    """
    
    @abstractmethod
    def upper_bound(self, mu: Mu, u: Vector) -> float:
        r"""
        Guaranteed upper bound of the state error.
        
        Args:
            mu:
                Parameter value :math:`\mu`.
            u:
                Reduced solution :math:`u_N(\mu)` of shape ``(N,)``.
        """
        ...


class ResidualStateEstimator(StateEstimator[Mu], EfficientErrorEstimator[Mu], _ResidualEstimator[Mu]):
    r"""
    Residual-based estimator of the state error.
    
    With the residual :math:`r(\mu) = f(\mu) - B(\mu) U_N u_N(\mu)`, a lower bound :math:`\sigma_{\text{LB}}(\mu)` of the stability constant and an upper bound :math:`\gamma_{\text{UB}}(\mu)` of the continuity constant of the full-order model, it holds
    
    .. math::
        \frac{\|r(\mu)\|_{V'}}{\gamma_{\text{UB}}(\mu)} \leq \|u(\mu) - U_N u_N(\mu)\|_U \leq \frac{\|r(\mu)\|_{V'}}{\sigma_{\text{LB}}(\mu)}.
    
    The lower bound is only available if an estimator for the continuity constant is given.
    
    For the dual model of a primal-dual reduced-order model, the estimators of the constants of the primal full-order model can be used, as the constants of the primal and dual model coincide.
    
    .. note::
        Due to the square-root effect, the bounds are only accurate up to ``sqrt(eps)`` where ``eps`` is the machine precision. Thus, for smaller errors, the lower bounds might be wrong and the upper bounds might be overestimated.
    """
    
    def __init__(self, stability: StabilityEstimator[Mu], continuity: ContinuityEstimator[Mu] | None = None):
        r"""
        Args:
            stability:
                Estimator for the stability constant of the full-order model.
            continuity:
                Optional estimator for the continuity constant of the full-order model, required for the lower bound.
        """
        EfficientErrorEstimator.__init__(self, continuity is not None)
        self._stability: StabilityEstimator[Mu] = stability
        r"""Estimator for the stability constant."""
        self._continuity: ContinuityEstimator[Mu] | None = continuity
        r"""Optional estimator for the continuity constant, required for the lower bound."""
    
    def _link_rom(self, rom: ROM[Mu]):
        dual = getattr(rom, 'dual', None)
        foms = [rom.fom] if dual is None else [rom.fom, dual.fom]  # the constants of primal and dual model coincide
        for name, constant in [('stability', self._stability), ('continuity', self._continuity)]:
            if constant is not None and not any(constant.B is fom for fom in foms):
                raise ValueError(f"The fom of the {name} estimator does not match the fom of the reduced order model.")
        super()._link_rom(rom)
    
    def _enrich(self, mu: Mu):
        self._stability.enrich(mu)
        if self._continuity is not None:
            self._continuity.enrich(mu)
    
    def upper_bound(self, mu: Mu, u: Vector) -> float:
        return _quotient(self.rom._residual(mu, u),
                         self._stability.lower_bound(mu),
                         np.inf)
    
    def _lower_bound(self, mu: Mu, u: Vector) -> float:
        return _quotient(self.rom._residual(mu, u),
                         self._continuity.upper_bound(mu),
                         0.0)


class DualNormBound(_BasisFollower[Mu], _Enrichable[Mu]):
    r"""
    Base class for upper bounds of
    
    .. math::
        \|B(\mu)^{-*} l(\mu) - W v\|_V
    
    with the operator :math:`B(\mu)` and output functional :math:`l(\mu)` of a full-order model, a basis :math:`W` and coefficients :math:`v`.
    
    **Usage.** The basis :math:`W` starts empty and is controlled by :meth:`add_basis`, :meth:`rotate_basis` and :meth:`reset_basis`, usually following a basis of a reduced-order model. For a bound ``dual_norm``, ``dual_norm(mu, v)`` evaluates the bound for the coefficients :math:`v`, and ``dual_norm(mu, 0)`` the bound of :math:`\|B(\mu)^{-*} l(\mu)\|_V`. For several outputs, i.e. :math:`l(\mu) \in \mathbb{R}^{n \times p}`, it is evaluated for each output.
    
    **Online efficiency.** It holds :math:`B(\mu)^{-*} l(\mu) - W v = B(\mu)^{-*} (l(\mu) - B(\mu)^* W v)`. Subclasses bound this with norms of :math:`l(\mu) - B(\mu)^* W v`, e.g. :math:`\|l(\mu) - B(\mu)^* W v\|_{U'} / \sigma_{\text{LB}}(\mu)`. As this expression is affine in :math:`\mu`, its norms can be evaluated online-efficiently for parameter-independent inner products, from the inner products of the affine terms, precomputed for the current basis.
    
    Subclasses implement ``_bound`` and process the basis :math:`W` in ``_reset_basis``, ``_add_basis`` and ``_rotate_basis``.
    """
    
    def __init__(self, fom: FOM[Mu]):
        r"""
        Args:
            fom:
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
    
    def __call__(self, mu: Mu, v) -> float | np.ndarray:
        r"""
        Upper bound, a float for a single output and an array of shape ``(p,)`` for ``p`` outputs.
        
        Args:
            mu:
                Parameter value :math:`\mu`.
            v:
                ``0``, or coefficients :math:`v` of shape ``(N,)``, or ``(N, p)`` for ``p`` outputs, where :math:`N` is the number of columns of :math:`W`.
        """
        if isinstance(v, str):
            raise ValueError(f"Invalid value v={v!r}, expected 0 or an array of coefficients.")
        if np.isscalar(v) and v == 0:
            x = None
        else:
            x = np.asarray(v)
            if x.shape[0] != self._basis_size:
                raise ValueError(f"v has {x.shape[0]} coefficients, but the basis W has {self._basis_size} columns.")
        self.assemble()
        return self._bound(mu, x)
    
    @abstractmethod
    def _bound(self, mu: Mu, x: Vector | None) -> float | np.ndarray:
        r"""Upper bound for the coefficients ``x`` (``None`` for :math:`v = 0`), with the data of the current basis."""
        ...


class StabilityDualNorm(DualNormBound[Mu]):
    r"""
    Upper bound
    
    .. math::
        \|B(\mu)^{-*} l(\mu) - W v\|_V \leq \frac{\|l(\mu) - B(\mu)^* W v\|_{U'}}{\sigma_{\text{LB}}(\mu)},
    
    with a lower bound :math:`\sigma_{\text{LB}}(\mu)` of the stability constant, see `StabilityEstimator`. If :math:`\sigma_{\text{LB}}(\mu) = 0`, the bound is infinite.
    
    The dual norm in :math:`U'` is evaluated online-efficiently if the inner product of the trial space :math:`U` is parameter-independent, otherwise in the full dimension.
    """
    
    def __init__(self, stability: StabilityEstimator[Mu]):
        r"""
        Args:
            stability:
                Estimator for the stability constant of a full-order model with output functional.
        """
        super().__init__(stability.B)
        fom = stability.B
        evaluator = _FullNormEvaluator if fom.U.is_parametric else _AffineNormEvaluator
        self._norm: _NormEvaluator[Mu] = evaluator(fom.U.dual, fom.l, fom.B.T)
        r"""Evaluator of :math:`\|l(\mu) - B(\mu)^* W v\|_{U'}`."""
        self._stability: StabilityEstimator[Mu] = stability
        r"""Estimator for the stability constant."""
    
    def _reset_basis(self):
        self._norm.reset_basis()
    
    def _add_basis(self, basis: Vector):
        self._norm.add_basis(basis)
    
    def _rotate_basis(self, rotation: np.ndarray):
        self._norm.rotate_basis(rotation)
    
    def _enrich(self, mu: Mu):
        self._stability.enrich(mu)
    
    def _bound(self, mu: Mu, x: Vector | None) -> float | np.ndarray:
        return _quotient(self._norm(mu, x), self._stability.lower_bound(mu), np.inf)


class ExactDualNorm(DualNormBound[Mu]):
    r"""
    The exact value of :math:`\|B(\mu)^{-*} l(\mu) - W v\|_V`, computed in each evaluation with a solve with :math:`B(\mu)^*` by the solver of the full-order model. Not online-efficient, mainly a reference.
    """
    
    def __init__(self, fom: FOM[Mu]):
        r"""
        Args:
            fom:
                Full-order model, needs an output functional ``fom.l``.
        """
        super().__init__(fom)
        ip = OperatorInnerProduct(fom.B, fom.V.dual, fom.solver).dual 
        self._norm: _NormEvaluator[Mu] = _FullNormEvaluator(ip, fom.l, fom.B.T)
        r"""Evaluator of :math:`\|B(\mu)^{-*} l(\mu) - W v\|_V`."""
    
    def _reset_basis(self):
        self._norm.reset_basis()
    
    def _add_basis(self, basis: Vector):
        self._norm.add_basis(basis)
    
    def _rotate_basis(self, rotation: np.ndarray):
        self._norm.rotate_basis(rotation)
    
    def _bound(self, mu: Mu, x: Vector | None) -> float | np.ndarray:
        return self._norm(mu, x)


class OutputEstimator(ErrorEstimator[Mu]):
    r"""
    Base class for estimators of the output error :math:`|s(\mu) - s_N(\mu)|`, per output for several outputs.
    """
    
    @abstractmethod
    def upper_bound(self, mu: Mu, u: Vector) -> float | np.ndarray:
        r"""
        Guaranteed upper bound of the output error, a float for a single output and an array of shape ``(p,)`` for ``p`` outputs.
        
        Args:
            mu:
                Parameter value :math:`\mu`.
            u:
                Reduced solution :math:`u_N(\mu)` of shape ``(N,)``.
        """
        ...


class ResidualOutputEstimator(OutputEstimator[Mu], _ResidualEstimator[Mu]):
    r"""
    Residual-based estimator of the output error, based on
    
    .. math::
        |s(\mu) - s_N(\mu)| = |\langle r(\mu), B(\mu)^{-*} l(\mu) \rangle| \leq \|r(\mu)\|_{V'}\, \|B(\mu)^{-*} l(\mu)\|_V,
    
    with the residual :math:`r(\mu) = f(\mu) - B(\mu) U_N u_N(\mu)`. The second factor is bounded from above by a `DualNormBound` with :math:`v = 0`, e.g. `StabilityDualNorm` or `ExactDualNorm`.
    """
    
    def __init__(self, dual_norm: DualNormBound[Mu]):
        r"""
        Args:
            dual_norm:
                Upper bound of :math:`\|B(\mu)^{-*} l(\mu)\|_V`.
        """
        self._dual_norm: DualNormBound[Mu] = dual_norm
        r"""Upper bound of :math:`\|B(\mu)^{-*} l(\mu)\|_V`."""
    
    def _link_rom(self, rom: ROM[Mu]):
        if self._dual_norm.fom is not rom.fom:
            raise ValueError("The fom of the dual norm bound does not match the fom of the reduced order model.")
        super()._link_rom(rom)
    
    def _enrich(self, mu: Mu):
        self._dual_norm.enrich(mu)
    
    def upper_bound(self, mu: Mu, u: Vector) -> float | np.ndarray:
        return self.rom._residual(mu, u) * self._dual_norm(mu, 0)


class PrimalDualOutputEstimator(ErrorEstimator[Mu]):
    r"""
    Base class for estimators of the output error :math:`|s(\mu) - s_N(\mu)|` of a primal-dual reduced-order model, see `PrimalDualROM`. Its output depends on the reduced primal solution :math:`u_N(\mu)` and the reduced dual solution :math:`z_N(\mu)`.
    """
    
    def _link_rom(self, rom: ROM[Mu]):
        if getattr(rom, 'dual', None) is None:
            raise ValueError(f"{self.__class__.__name__} requires a primal-dual reduced-order model.")
        super()._link_rom(rom)
    
    @abstractmethod
    def upper_bound(self, mu: Mu, u: Vector, z: Vector) -> float | np.ndarray:
        r"""
        Guaranteed upper bound of the output error.
        
        Args:
            mu:
                Parameter value :math:`\mu`.
            u:
                Reduced primal solution :math:`u_N(\mu)` of shape ``(N,)``.
            z:
                Reduced dual solution :math:`z_N(\mu)` of shape ``(N_{\text{dual}},)``.
        """
        ...


class PrimalDualResidualOutputEstimator(PrimalDualOutputEstimator[Mu], _ResidualEstimator[Mu]):
    r"""
    Residual-based estimator of the output error of a primal-dual reduced-order model. With the dual problem :math:`B(\mu)^* z(\mu) = -l(\mu)`, the dual trial basis :math:`Z_N` and the residual :math:`r(\mu) = f(\mu) - B(\mu) U_N u_N(\mu)`, it is based on
    
    .. math::
        |s(\mu) - s_N(\mu)| = |\langle r(\mu), B(\mu)^{-*} l(\mu) + Z_N z_N(\mu) \rangle| \leq \|r(\mu)\|_{V'}\, \|B(\mu)^{-*} l(\mu) - Z_N (-z_N(\mu))\|_V.
    
    The second factor is bounded from above by a `DualNormBound` whose basis :math:`W` is the dual trial basis :math:`Z_N`, with :math:`v = -z_N(\mu)`. When linked to a model, the bound follows the trial basis of its dual model. With `StabilityDualNorm`, this is :math:`\|r(\mu)\|_{V'} \|r_{\text{dual}}(\mu)\|_{U'} / \sigma_{\text{LB}}(\mu)`.
    """
    
    def __init__(self, dual_norm: DualNormBound[Mu]):
        r"""
        Args:
            dual_norm:
                Upper bound of :math:`\|B(\mu)^{-*} l(\mu) - Z_N v\|_V`. Its basis follows the dual trial basis :math:`Z_N` once the estimator is linked to a model.
        """
        self._dual_norm: DualNormBound[Mu] = dual_norm
        r"""Upper bound of :math:`\|B(\mu)^{-*} l(\mu) - Z_N v\|_V`."""
    
    def _link_rom(self, rom: ROM[Mu]):
        if getattr(rom, 'dual', None) is not None and self._dual_norm.fom is not rom.fom:
            raise ValueError("The fom of the dual norm bound does not match the fom of the reduced order model.")
        super()._link_rom(rom)
        rom.dual._add_follower(self._dual_norm)
    
    def _enrich(self, mu: Mu):
        self._dual_norm.enrich(mu)
    
    def upper_bound(self, mu: Mu, u: Vector, z: Vector) -> float | np.ndarray:
        return self.rom._residual(mu, u) * self._dual_norm(mu, -z)


class TimeSteppingStateEstimator(ErrorEstimator[Mu]):
    r"""
    Base class for estimators of the state errors :math:`e_k(\mu) = \|u_k(\mu) - W u_{N,k}(\mu)\|_W` at all time points :math:`t_0, \ldots, t_K` of a reduced time-stepping model, see `StationaryTimeSteppingGalerkinROM`.
    """
    
    @abstractmethod
    def upper_bound(self, mu: Mu, u: TimeSteppingSolution) -> np.ndarray:
        r"""
        Guaranteed upper bounds :math:`\Delta_k(\mu)` of the state errors, an array of shape ``(K+1,)``.
        
        Args:
            mu:
                Parameter value :math:`\mu`.
            u:
                Reduced solution, with the reduced coefficients ``u.u`` of shape ``(N, K+1)``.
        """
        ...


class ResidualTimeSteppingStateEstimator(TimeSteppingStateEstimator[Mu], _ResidualEstimator[Mu]):
    r"""
    Residual-based estimator of the state errors of a reduced time-stepping model, see `StationaryTimeSteppingGalerkinFOM` for the scheme.
    
    With a lower bound :math:`\sigma^I_{\text{LB}}(\mu)` of the stability constant of the implicit operator :math:`\mathcal{L}^I(\mu)`, an upper bound :math:`\gamma^E_{\text{UB}}(\mu)` of the continuity constant of the explicit operator :math:`\mathcal{L}^E(\mu)` and the residuals :math:`r_k(\mu)` of the time steps, it holds :math:`e_k(\mu) \leq \Delta_k(\mu)` with
    
    .. math::
        \Delta_0(\mu) = \|u_0(\mu) - W u_{N,0}(\mu)\|_W, \qquad \Delta_{k+1}(\mu) = \frac{\gamma^E_{\text{UB}}(\mu) \Delta_k(\mu) + \|r_k(\mu)\|_{W'}}{\sigma^I_{\text{LB}}(\mu)}.
    
    .. note::
        As usual for time-stepping schemes, the bound grows exponentially in the number of time steps with the factor :math:`\gamma^E_{\text{UB}}(\mu) / \sigma^I_{\text{LB}}(\mu)`. Thus, for long time intervals, it might be very pessimistic.
    """
    
    def __init__(self, stability: StabilityEstimator[Mu], continuity: ContinuityEstimator[Mu]):
        r"""
        Args:
            stability:
                Estimator for the stability constant of the implicit operator ``fom.LI``.
            continuity:
                Estimator for the continuity constant of the explicit operator ``fom.LE``.
        """
        self._stability: StabilityEstimator[Mu] = stability
        r"""Estimator for the stability constant of the implicit operator."""
        self._continuity: ContinuityEstimator[Mu] = continuity
        r"""Estimator for the continuity constant of the explicit operator."""
    
    def _link_rom(self, rom: StationaryTimeSteppingGalerkinROM[Mu]):
        if self._stability.B is not rom.fom.LI:
            raise ValueError("The stability estimator does not belong to the implicit operator of the reduced order model.")
        if self._continuity.B is not rom.fom.LE:
            raise ValueError("The continuity estimator does not belong to the explicit operator of the reduced order model.")
        super()._link_rom(rom)
    
    def _enrich(self, mu: Mu):
        self._stability.enrich(mu)
        self._continuity.enrich(mu)
    
    def upper_bound(self, mu: Mu, u: TimeSteppingSolution) -> np.ndarray:
        residual = self.rom._residual
        r = residual.residual_norms(mu, u.u)
        stability, continuity = self._stability.lower_bound(mu), self._continuity.upper_bound(mu)
        delta = np.empty(len(r) + 1)
        delta[0] = residual.initial_error(mu, u.u)
        for k in range(len(r)):
            delta[k+1] = _quotient(continuity * delta[k] + r[k], stability, np.inf)
        return delta
