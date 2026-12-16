r"""
Evaluators for norms of affine expressions with respect to a basis, e.g. dual norms of residuals.
"""

from __future__ import annotations

__all__ = [
]

from abc import abstractmethod

import numpy as np

from ulmRBM.core import NO_MU, Matrix, Mu, Vector
from ulmRBM.affine import AffineLinear
from ulmRBM.products import InnerProduct

from ._following import _BasisFollower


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
