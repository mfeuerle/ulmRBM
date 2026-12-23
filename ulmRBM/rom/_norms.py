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
from scipy.linalg import cho_factor, cho_solve

from ulmRBM.core import NO_MU, Matrix, Mu, Vector
from ulmRBM.affine import AffineLinear, wrap_affinelinear
from ulmRBM.products import InnerProduct

from ._utils import _BasisFollower, _append_columns, _same_coefficient_functions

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
    r"""
    Evaluates the norm online-efficiently from precomputed inner products of the affine terms. Only applicable for parameter-independent inner products.
    
    With :math:`A(\mu) W(\mu) = \sum_i \theta_i(\mu) C_i`, where the terms :math:`A_q W_r` with the same coefficient :math:`\theta^A_q \theta^W_r` are summed up in one :math:`C_i`, it is
    
    .. math::
        \|g(\mu) - A(\mu) W(\mu) x\|^2 = \|g(\mu)\|^2 - 2\, b(\mu)^T x + x^T G(\mu) x, \qquad G(\mu) = \sum_{i \leq j} \theta_i(\mu) \theta_j(\mu) S_{ij},
    
    with :math:`b(\mu) = (A(\mu) W(\mu), g(\mu))` and the symmetrized Gram matrices :math:`S_{ij}` of :math:`C_i` and :math:`C_j`.
    """
    
    online_efficient = True
    
    _W: AffineLinear[Mu, Vector] | None
    r"""The basis :math:`W(\mu)` of the last :meth:`assemble`, ``None`` if empty; the one of the followed object if there is one, so that it is stored only once."""
    
    _gg: np.ndarray
    r"""Gram matrix of the columns of :math:`g_1`, then of :math:`g_2`, ..."""
    
    _b: np.ndarray
    r"""Inner products of the columns of :math:`g_1, g_2, \ldots` and of :math:`C_i`, of shape ``(Qg * p, QC, N)``."""
    
    _S: np.ndarray
    r"""The matrices :math:`S_{ij}`, :math:`i \leq j`, of shape ``(QC (QC + 1) / 2, N, N)`` with the number ``QC`` of the :math:`C_i`."""
    
    _terms: list[list[tuple[int, int]]] | None
    r"""The indices :math:`(q, r)` summed up in each :math:`C_i`, ``None`` if the basis is empty."""
    
    def __init__(self, ip: InnerProduct[Mu], g: AffineLinear[Mu, Vector], A: AffineLinear[Mu, Matrix]):
        if ip.is_parametric:
            raise ValueError("The affine evaluation of norms only supports parameter-independent inner products.")
        super().__init__(ip, g, A)
        self._columns: int | None = None if np.ndim(g.data[0]) == 1 else np.shape(g.data[0])[1]
        r"""Number of columns of :math:`g(\mu)`, ``None`` if :math:`g(\mu)` is a vector."""
    
    def assemble(self):
        super().assemble()
        if self._follows is not None:
            provider, key = self._follows
            basis = provider._basis(key)
            self._W = None if basis is None else wrap_affinelinear(basis)
    
    # the inner products are pairings with riesz(.), which only solves if the norm requires it (e.g. for dual norms)
    def _reset_basis(self):
        self._g_columns = np.column_stack(self._g.data)
        gg = self._g_columns.T @ self._ip.riesz(NO_MU, self._g_columns)
        self._gg = 0.5 * (gg + gg.T)
        self._W = None
        self._terms = None
        self._last = None
    
    def _add_basis(self, basis: Vector | AffineLinear[Mu, Vector]):
        basis = wrap_affinelinear(basis)
        A, AT = self._A, self._A.T
        n, k = self._g_columns.shape[0], basis.shape[1]
        if self._terms is None:
            self._W_theta = basis.theta
            QA, QW = len(A), len(basis)
            if QA > 1 and _same_coefficient_functions(A.theta, basis.theta):
                self._terms = [[(q, r)] if q == r else [(q, r), (r, q)] for q in range(QA) for r in range(q, QW)]
            else:
                self._terms = [[(q, r)] for q in range(QA) for r in range(QW)]
            QC = len(self._terms)
            self._pairs = np.triu_indices(QC)
            self._b = np.zeros((self._g_columns.shape[1], QC, 0))
            self._S = np.zeros((len(self._pairs[0]), 0, 0))
        elif not _same_coefficient_functions(self._W_theta, basis.theta):
            raise ValueError("The new columns have other affine coefficient functions than the basis.")
        QC, N = len(self._terms), self._S.shape[1]
        
        c = np.zeros((n, QC, k))
        for i, terms in enumerate(self._terms):
            for q, r in terms:
                c[:, i] += np.asarray(A.data[q] @ basis.data[r])
        c = c.reshape(n, QC * k)
        riesz = np.asarray(self._ip.riesz(NO_MU, c))
        
        b = (self._g_columns.T @ riesz).reshape(-1, QC, k)
        new = (c.T @ riesz).reshape(QC, k, QC, k).transpose(0, 2, 1, 3)
        old = np.zeros((QC, QC, N, k))   # (C_i w_old, C_j w_new) = w_old^T C_i^T riesz(C_j w_new), without storing C_i w_old
        if N:
            AT_riesz = [np.asarray(AT_q @ riesz) for AT_q in AT.data]
            for i, terms in enumerate(self._terms):
                for q, r in terms:
                    old[i] += (self._W.data[r].T @ AT_riesz[q]).reshape(N, QC, k).transpose(1, 0, 2)
        
        i, j = self._pairs
        weight = np.where(i == j, 0.5, 1.0)[:, None, None]   # S_ij = X_ij + X_ij^T for i < j and S_ii = X_ii
        S = np.empty((len(i), N + k, N + k))
        S[:, :N, :N] = self._S
        S[:, :N, N:] = weight * (old[i, j] + old[j, i])
        S[:, N:, :N] = S[:, :N, N:].transpose(0, 2, 1)
        S[:, N:, N:] = weight * (new[i, j] + new[i, j].transpose(0, 2, 1))
        self._S = S
        self._b = np.concatenate([self._b, b], axis=2)
        self._last = None
        if self._follows is None:
            self._W = wrap_affinelinear(_append_columns(self._W, basis))
    
    def _rotate_basis(self, rotation: np.ndarray):
        if self._terms is None:
            return
        self._S = rotation.T @ self._S @ rotation
        self._b = self._b @ rotation
        self._last = None
        if self._follows is None:
            self._W = wrap_affinelinear(self._W @ rotation)
    
    def _reduced(self, mu: Mu) -> tuple[np.ndarray, np.ndarray]:
        r"""
        The matrix :math:`G(\mu)` and the vectors :math:`b(\mu)`, for a non-empty basis. The last ones are kept, as `_minimizer` and `_norm` are evaluated at the same :math:`\mu`.
        
        Parameters
        ----------
        mu
            Parameter value at which to evaluate.
        
        Returns
        -------
        :math:`G(\mu)` of shape ``(N, N)`` and :math:`b(\mu)` of shape ``(N, p)``, one column per column of :math:`g`.
        """
        theta_A = np.array([theta(mu) for theta in self._A.theta], dtype=float).reshape(-1)
        theta_W = np.array([theta(mu) for theta in self._W_theta], dtype=float).reshape(-1)
        theta_g = self._theta_g(mu)
        key = (theta_A.tobytes(), theta_W.tobytes(), theta_g.tobytes())
        if self._last is None or self._last[0] != key:
            theta = np.array([theta_A[terms[0][0]] * theta_W[terms[0][1]] for terms in self._terms])
            i, j = self._pairs
            N = self._S.shape[1]
            G = ((theta[i] * theta[j]) @ self._S.reshape(len(i), -1)).reshape(N, N)
            b = np.einsum('q,i,qpin->np', theta_g, theta, self._b.reshape(len(theta_g), -1, len(theta), N))
            self._last = (key, G, b)
        return self._last[1:]
    
    def _theta_g(self, mu: Mu) -> np.ndarray:
        r"""
        Coefficients of :math:`g(\mu)`.
        
        Parameters
        ----------
        mu
            Parameter value at which to evaluate the coefficients.
        
        Returns
        -------
        Array of shape ``(Qg,)``.
        """
        return np.array([theta(mu) for theta in self._g.theta], dtype=float).reshape(-1)
    
    def _norm(self, mu: Mu, x: Vector | None) -> float | np.ndarray:
        theta_g = self._theta_g(mu)
        p = self._columns or 1
        gg = self._gg.reshape(len(theta_g), p, len(theta_g), p)
        squares = np.einsum('q,qiri,r->i', theta_g, gg, theta_g)
        if x is not None and self._terms is not None:
            G, b = self._reduced(mu)
            x = np.reshape(x, (len(x), -1))
            squares = squares - 2 * np.sum(b * x, axis=0) + np.sum(x * (G @ x), axis=0)
        norms = np.sqrt(np.abs(squares))
        return norms if self._columns else norms[0]
    
    def _minimizer(self, mu: Mu) -> Vector:
        G, b = self._reduced(mu)
        try:
            x = cho_solve(cho_factor(G), b)
        except np.linalg.LinAlgError:   # numerically linearly dependent columns
            x = np.linalg.lstsq(G, b, rcond=None)[0]
        return x if self._columns else x[:, 0]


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
        zero_I = sp.csr_array(LI.shape) if any(sp.issparse(d) for d in LI.data) else np.zeros(LI.shape)
        zero_E = sp.csr_array(LE.shape) if any(sp.issparse(d) for d in LE.data) else np.zeros(LE.shape)
        A = AffineLinear([(theta, _hstack(LI_q, zero_E)) for theta, LI_q in LI] + [(theta, _hstack(zero_I, -LE_q)) for theta, LE_q in LE])
        self._residual: _NormEvaluator[Mu] = evaluator(fom.W.dual, fom.b, A)
        r"""Evaluator of the dual norms of the residuals for the block basis :math:`\tilde W`."""
        self._initial: _NormEvaluator[Mu] = evaluator(fom.W, fom.u0, wrap_affinelinear(sp.eye_array(fom.n, format='csr')))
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
