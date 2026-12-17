r"""
Evaluators for norms of affine expressions with respect to a basis, e.g. dual norms of residuals, and the evaluator of the residuals of reduced time-stepping models.
"""

from __future__ import annotations

__all__ = [
]

from abc import abstractmethod
from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sp

from ulmRBM.core import NO_MU, Matrix, Mu, Vector
from ulmRBM.affine import AffineLinear, wrap_affinelinear
from ulmRBM.products import InnerProduct

from .._following import _BasisFollower, _append_columns, _same_coefficient_functions

if TYPE_CHECKING:
    from ulmRBM.fom import StationaryTimeSteppingGalerkinFOM


class _NormEvaluator(_BasisFollower[Mu]):
    r"""
    Base class for evaluating norms of affine expressions
    
    .. math::
        \|g(\mu) - A(\mu) W(\mu) x\|,
    
    with :math:`g`, :math:`A` and the basis :math:`W` affine in :math:`\mu` (a constant basis is the case of one constant term) and coefficients :math:`x`, e.g. the dual norm :math:`\|f(\mu) - B(\mu) U_N u_N\|_{V'}` of the residual of a `ROM`.
    
    The basis is handled as described in `_BasisFollower`; the first evaluation after a change of the basis calls :meth:`assemble`.
    """
    
    online_efficient: bool
    r"""Whether the cost of an evaluation is independent of the full dimension."""
    
    def __init__(self, ip: InnerProduct[Mu], g: AffineLinear[Mu, Vector], A: AffineLinear[Mu, Matrix]):
        r"""

        Parameters
        ----------
        ip
            Inner product defining the norm.
        g
            Affine decomposition of :math:`g(\mu)` of shape ``(n,)`` or ``(n, p)``.
        A
            Affine decomposition of :math:`A(\mu)` of shape ``(n, m)``.
        """
        self._ip: InnerProduct[Mu] = ip
        r"""Inner product defining the norm."""
        self._g: AffineLinear[Mu, Vector] = g
        r"""Affine decomposition of :math:`g(\mu)`."""
        self._A: AffineLinear[Mu, Matrix] = A
        r"""Affine decomposition of :math:`A(\mu)`."""
        super().__init__()
    
    def __call__(self, mu: Mu, x: Vector | str | None = None) -> float | np.ndarray:
        r"""
        Evaluate the norms :math:`\|g_i(\mu) - A(\mu) W(\mu) x_i\|`, :math:`i = 1, \ldots, p`, with the basis :math:`W(\mu)` of shape ``(m, N)``.
        
        Parameters
        ----------
        mu
            Parameter value at which to evaluate the norms.
        x
            Coefficients of shape ``(N,)`` if :math:`g(\mu)` is of shape ``(n,)``, or ``(N, p)`` if it is of shape ``(n, p)``. ``None`` for :math:`x = 0` and ``'min'`` for the :math:`x_i` that minimizes the norm.
        
        Returns
        -------
        The norm, scalar if :math:`g(\mu)` is of shape ``(n,)``, otherwise an array of shape ``(p,)``.
        """
        self.assemble()
        if isinstance(x, str):
            if x != 'min':
                raise ValueError(f"Invalid value x={x!r}, expected 'min', None or an array of coefficients.")
            x = self._minimizer(mu) if self._basis_size else None
        return self._norm(mu, x)
    
    @abstractmethod
    def _norm(self, mu: Mu, x: Vector | None) -> float | np.ndarray:
        r"""
        Evaluate the norms of `__call__` with the current data, without :meth:`assemble`.
        
        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.
        x
            Coefficients as in `__call__`, ``None`` for :math:`x = 0`.
        
        Returns
        -------
        The norms as in `__call__`.
        """
        ...
    
    @abstractmethod
    def _minimizer(self, mu: Mu) -> Vector:
        r"""
        Minimizer of the norms of `__call__` over :math:`x`, for a non-empty basis.
        
        Parameters
        ----------
        mu
            Parameter value at which to minimize.
        
        Returns
        -------
        Minimizer :math:`x`, of the shape of ``x`` in `__call__`.
        """
        ...


class _FullNormEvaluator(_NormEvaluator[Mu]):
    r"""Evaluates the norm in the full dimension. Not online-efficient, but also applicable for parameter-dependent inner products."""
    
    online_efficient = False
    
    def _reset_basis(self):
        self._W: AffineLinear[Mu, Vector] | None = None
        r"""The basis :math:`W(\mu)`, ``None`` if empty."""
    
    def _add_basis(self, basis: Vector | AffineLinear[Mu, Vector]):
        self._W = wrap_affinelinear(_append_columns(self._W, basis))
    
    def _rotate_basis(self, rotation: np.ndarray):
        self._W = self._W @ rotation
    
    def _norm(self, mu: Mu, x: Vector | None) -> float:
        r = self._g(mu)
        if x is not None:
            r = r - self._A(mu) @ (self._W(mu) @ x)
        return self._ip.norm(mu, r)
    
    def _minimizer(self, mu: Mu) -> Vector:
        AW = self._A(mu) @ self._W(mu)
        riesz = self._ip.riesz(mu, AW)
        G = AW.T @ riesz
        return np.linalg.lstsq(0.5 * (G + G.T), riesz.T @ self._g(mu), rcond=None)[0]


class _AffineNormEvaluator(_NormEvaluator[Mu]):
    r"""Evaluates the norm online-efficiently from precomputed inner products of the affine terms. Only applicable for parameter-independent inner products."""
    
    online_efficient = True
    
    _c: Vector
    r"""Affine terms :math:`g_q` and :math:`A_q w_{j,r}` of :math:`W(\mu) = \sum_r \theta^W_r(\mu) W_r`, as columns: for each column :math:`j` of the basis, the terms ordered by :math:`(q, r)`."""
    
    _r: Vector
    r"""Riesz representatives of the columns of :attr:`_c`."""
    
    _R: np.ndarray
    r"""Gram matrix of the affine terms."""
    
    _W_theta: list | None
    r"""Coefficient functions :math:`\theta^W_r` of the basis, ``None`` if the basis is empty."""
    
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
        self._W_theta = None
    
    def _add_basis(self, basis: Vector | AffineLinear[Mu, Vector]):
        basis = wrap_affinelinear(basis)
        if self._W_theta is None:
            self._W_theta = basis.theta
        elif not _same_coefficient_functions(self._W_theta, basis.theta):
            raise ValueError("The new columns have other affine coefficient functions than the basis.")
        AW = self._A @ basis  # terms A_q W_r, ordered by (q, r)
        c_new = np.empty((self._c.shape[0], basis.shape[1], len(AW)))
        for t, (_, AW_t) in enumerate(AW):
            c_new[:,:,t] = AW_t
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
        rotation = np.kron(rotation, np.eye(self._QA * (1 if self._W_theta is None else len(self._W_theta))))
        Qg = self._Qg * (self._columns or 1)
        self._c[:,Qg:] = self._c[:,Qg:] @ rotation
        self._r[:,Qg:] = self._r[:,Qg:] @ rotation
        self._R[Qg:,:] = rotation.T @ self._R[Qg:,:]
        self._R[:,Qg:] = self._R[:,Qg:] @ rotation
    
    def _norm(self, mu: Mu, x: Vector | None) -> float | np.ndarray:
        theta_g = np.array([theta(mu) for theta in self._g.theta]).reshape(-1)
        p = self._columns or 1
        if x is not None:
            theta_AW = self._theta_AW(mu)
            x = np.reshape(x, (len(x), -1))
        norms = np.empty(p)
        for i in range(p):
            idx = np.arange(self._Qg) * p + i  # rows of the terms of column i of g
            theta = theta_g
            if x is not None:
                idx = np.concatenate((idx, np.arange(self._Qg * p, self._R.shape[0])))
                theta = np.concatenate((theta_g, np.outer(-x[:, min(i, x.shape[1] - 1)], theta_AW).reshape(-1)))
            norms[i] = np.sqrt(abs(theta @ self._R[np.ix_(idx, idx)] @ theta))
        return norms if self._columns else norms[0]
    
    def _minimizer(self, mu: Mu) -> Vector:
        # with K = I_N (x) theta_AW, the coefficients of the basis terms are -K x, so the normal equations read K^T R_AA K x = K^T R_Ag theta_g
        theta_g = np.array([theta(mu) for theta in self._g.theta]).reshape(-1)
        p = self._columns or 1
        Qg = self._Qg * p
        K = np.kron(np.eye(self._basis_size), self._theta_AW(mu)[:, None])
        G = K.T @ self._R[Qg:, Qg:] @ K
        b = K.T @ self._R[Qg:, :Qg] @ np.kron(theta_g[:, None], np.eye(p))  # column i of g has the rows q*p + i
        x = np.linalg.lstsq(G, b, rcond=None)[0]
        return x if self._columns else x[:, 0]
    
    def _theta_AW(self, mu: Mu) -> np.ndarray:
        r"""
        Coefficients of :math:`A(\mu) W(\mu) = \sum_{q,r} \theta^A_q(\mu)\, \theta^W_r(\mu)\, A_q W_r`.
        
        Parameters
        ----------
        mu
            Parameter value at which to evaluate the coefficients.
        
        Returns
        -------
        :math:`\theta^A(\mu) \otimes \theta^W(\mu)`, or :math:`\theta^A(\mu)` for an empty basis.
        """
        theta_A = np.array([theta(mu) for theta in self._A.theta]).reshape(-1)
        if self._W_theta is None:
            return theta_A
        return np.kron(theta_A, np.array([theta(mu) for theta in self._W_theta]).reshape(-1))


def _hstack(left: Matrix, right: Matrix) -> Matrix:
    r"""
    Horizontal concatenation of two matrices, sparse if one of them is sparse.
    
    Parameters
    ----------
    left, right
        Matrices of shape ``(n, k)`` and ``(n, l)``.
    
    Returns
    -------
    The matrix ``[left, right]`` of shape ``(n, k + l)``.
    """
    if sp.issparse(left) or sp.issparse(right):
        return sp.hstack([left, right], format='csr')
    return np.hstack([left, right])


class _TimeSteppingNormEvaluator(_BasisFollower[Mu]):
    r"""
    Evaluator of the dual norms of the residuals of a reduced time-stepping scheme, see `StationaryTimeSteppingGalerkinFOM`,
    
    .. math::
        \|r_k(\mu)\|_{W'} = \|b_k(\mu) + \mathcal{L}^E(\mu) W u_{N,k} - \mathcal{L}^I(\mu) W u_{N,k+1}\|_{W'}, \quad k = 0, \ldots, K-1,
    
    and of the error :math:`\|u_0(\mu) - W u_{N,0}\|_W` of the initial value, for a basis :math:`W` and reduced coefficients :math:`u_{N,k}`.
    
    The residuals of all time steps are the columns of :math:`g(\mu) - A(\mu) \tilde W x` with :math:`g = (b_0, \ldots, b_{K-1})`, :math:`A = [\mathcal{L}^I, -\mathcal{L}^E]`, the block basis :math:`\tilde W = \operatorname{diag}(W, W)` and the columns :math:`x_k = (u_{N,k+1}, u_{N,k})`. Both quantities are thus evaluated by norm evaluators, online-efficiently if the inner product of :math:`W` is parameter-independent.
    """
    
    def __init__(self, fom: StationaryTimeSteppingGalerkinFOM[Mu]):
        r"""

        Parameters
        ----------
        fom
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
        
        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.
        u
            Reduced coefficients :math:`(u_{N,0}, \ldots, u_{N,K})` of shape ``(N, K+1)``.
        
        Returns
        -------
        Array of shape ``(K,)`` with the dual norms.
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
        Error :math:`\|u_0(\mu) - W u_{N,0}\|_W` of the initial value.
        
        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.
        u
            Reduced coefficients :math:`(u_{N,0}, \ldots, u_{N,K})` of shape ``(N, K+1)``.
        
        Returns
        -------
        The error.
        """
        self.assemble()
        return self._initial(mu, u[:, 0] if self._upper else None)
