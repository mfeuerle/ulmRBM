"""
Successive Constraint Method estimators for stability and continuity constants.
"""

from __future__ import annotations

__all__ = [
    'SCMStability',
    'SCMContinuity',
]

from collections.abc import Callable
from warnings import warn

import numpy as np
from scipy.optimize import linprog
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh, LinearOperator, aslinearoperator, onenormest

from ulmRBM.core import Mu, NO_MU, Matrix
from ulmRBM.fom import ParametricGalerkinOperator, ParametricOperator

from ._interface import StabilityEstimator, ContinuityEstimator, TwoSidedConstantEstimator


def _euclidean_distance(mu: Mu, mus: list[Mu]) -> np.ndarray:
    r"""
    Euclidean distance between ``mu`` and each ``mus[i]``.
    
    Parameters
    ----------
    mu
        Parameter value.
    mus
        Parameter values to compare with.
    
    Returns
    -------
    Array of shape ``(len(mus),)`` with the distances.
    """
    mu = np.asarray(mu)
    mus = np.asarray(mus)
    if mu.ndim == 0:
        mu = mu.reshape(1)
        mus = mus.reshape(mus.shape[0], 1)
    return np.linalg.norm(mus - mu, axis=tuple(range(1, mus.ndim)))


def _nearest_neighbors(mu: Mu, mus: list[Mu], M: int, dist: Callable[[Mu, list[Mu]], np.ndarray]) -> np.ndarray:
    r"""
    Indices of the ``M`` parameters in ``mus`` nearest to ``mu``.
    
    Parameters
    ----------
    mu
        Parameter value.
    mus
        Parameter values to select from.
    M
        Number of parameters to select.
    dist
        Distance function, ``dist(mu, mus)[i]`` is the distance between ``mu`` and ``mus[i]``.
    
    Returns
    -------
    Array with the indices, all indices if there are less than ``M`` parameters.
    """
    if M == 0: return []
    if M >= len(mus): return np.arange(len(mus))
    return np.argsort(dist(mu, mus))[:M]


def _start_vector(mu: Mu, mus: list[Mu], W: np.ndarray, dist: Callable[[Mu, list[Mu]], np.ndarray]) -> np.ndarray | None:
    r"""
    Start vector for an iterative eigenvalue solver at ``mu``.
    
    Parameters
    ----------
    mu
        Parameter value.
    mus
        Parameter values with known eigenvectors.
    W
        Eigenvectors, ``W[:,i]`` belongs to ``mus[i]``.
    dist
        Distance function as in `_nearest_neighbors`.
    
    Returns
    -------
    The eigenvector ``W[:,i]`` of the parameter ``mus[i]`` nearest to ``mu``, ``None`` if there are no parameters.
    """
    if len(mus) == 0: return None
    return W[:, _nearest_neighbors(mu, mus, 1, dist)[0]]


def _extreme_eigenpairs(A: Matrix | LinearOperator, M: Matrix | LinearOperator, Minv: Matrix | LinearOperator, method: str, eigsh_options: dict, semidefinite: bool = False) -> tuple[np.ndarray, np.ndarray]:
    r"""Smallest and largest eigenvalue of :math:`Av = \lambda Mv` and the corresponding eigenvectors.
    
    Parameters
    ----------
    A
        Symmetric matrix or linear operator.
    M
        Symmetric positive definite matrix or linear operator.
    Minv
        Inverse of ``M``, only used for ``'iterative'``.
    method
        ``'direct'`` (dense `scipy.linalg.eigh`) or ``'iterative'`` (`scipy.sparse.linalg.eigsh`).
    eigsh_options
        Options for `scipy.sparse.linalg.eigsh`.
    semidefinite
        Whether ``A`` is known to be positive semi-definite, which makes solving easier for ``'iterative'``.
    
    Returns
    -------
    Array of the two eigenvalues and matrix with the eigenvectors as columns. If the iterative solver fails for the smallest eigenvalue of a semi-definite ``A``, it is replaced by its lower bound zero and its eigenvector is missing.
    """
    if method == 'direct':
        I = np.eye(A.shape[0])
        vals, vecs = eigh(A @ I, M @ I, overwrite_a=True, overwrite_b=True)
        return vals[[0,-1]], vecs[:,[0,-1]]
    
    opts = eigsh_options | dict(A=A, M=M)
    if not semidefinite:
        vals, vecs = eigsh(k=2, which='BE', Minv=Minv, **opts)
        idx = np.argsort(vals)
        return vals[idx], vecs[:,idx]
    
    largest, vecs = eigsh(k=1, which='LM', Minv=Minv, **opts)
    try:
        smallest, vec = eigsh(k=1, which='LM', sigma=0.0, **opts)
        vecs = np.hstack([vec, vecs])
    except ValueError as e:
        if "Error in inverting M: function gmres_loose did not converge" not in str(e):
            raise
        smallest = [0.0]
    return np.sort([smallest[0], largest[0]]), vecs


def _solve_lp(c: np.ndarray, A_ub: np.ndarray, b_ub: np.ndarray, bounds: np.ndarray) -> float | None:
    r"""
    Minimum of :math:`c \cdot y` subject to :math:`A_{ub}\, y \leq b_{ub}` and ``bounds``.
    
    Parameters
    ----------
    c
        Coefficients of the objective, of shape ``(k,)``.
    A_ub, b_ub
        Inequality constraints, of shape ``(m, k)`` and ``(m,)``.
    bounds
        Lower and upper bounds of :math:`y`, of shape ``(k, 2)``.
    
    Returns
    -------
    The minimum, ``None`` with a warning if the solver fails.
    """
    res = linprog(c, A_ub, b_ub, bounds=bounds)
    if res.status != 0:
        warn(f"The linear program of the SCM could not be solved, using a trivial bound instead: {res.message}", RuntimeWarning)
        return None
    return res.fun


class _SCMBase(TwoSidedConstantEstimator[Mu]):
    r"""Base class for SCM-based estimators for stability and continuity constants.
    
    See 
        A. Quarteroni, A. Manzoni, and F. Negri. Reduced Basis Methods for Partial Differential Equations.An Introduction. Vol. 92. UNITEXT. Springer, 2015. doi: 10.1007/978-3-319-15431-2
    """
    
    _eigsh_options: dict = {
        'v0': None,
        'ncv': None,
        'maxiter': None,
        'tol': 1e-4,
        'rng': None
    }
    
    def __init__(self, 
                 B: ParametricOperator[Mu],
                 mus: list[Mu],
                 Me: int = 40,
                 Mp: int = 40,
                 dist: Callable[[Mu, list[Mu]], np.ndarray[float]] = None,
                 eigenvalues: Callable[[int | tuple[int,int], ParametricOperator[Mu]], tuple[float, float]] | str = 'iterative'):
        r"""

        Parameters
        ----------
        B
            Parametric operator for which to estimate the constant.
        mus
            Parameter set from which to select the ``Mp`` in the online linear optimization problem. Selecting these parameters is done online for each new parameter value. Thus, the SCM online-phase scales with the length of ``mus``. On the other hand, being able to select parameters from ``mus`` that are close to the parameter for which the bounds are evaluated online might enhance the quality of the bounds.
        Me
            Number of constraints added to the online linear optimization problem based on the exact constants :math:`\sigma(\tilde\mu)`, where the parameters :math:`\tilde\mu` are the ``Me`` nearest neighbors selected from the parameter set that was created using :meth:`enrich`.
        Mp
            Number of constraints added to the online linear optimization problem based on approximations :math:`\hat\sigma(\tilde\mu)`, where the parameters :math:`\tilde\mu` are the ``Mp`` nearest neighbors selected from the parameter set ``mus``.
        dist
            Optional, distance function used to select the ``Me`` and ``Mp`` nearest parameters :math:`\tilde\mu`, ``dist(mu, mus)[i]`` is the distance between ``mu`` and ``mus[i]``. Defaults to the Euclidean distance, provided that the parameters are convertible to numpy arrays.
        eigenvalues
            The online linear optimization problem contains some box constraints on the unknowns. These bounds are given by the largest and smallest eigenvalue of several generalized eigenvalue problems :math:`Ax = \lambda Ux`, where :math:`U` is the inner product matrix on the trial space. Denoting the affine decomposition of the parametric operator by :math:`B(\mu) = \sum_{q=1}^Q \theta_q(\mu) B_q`. For coercive Galerkin problems (for the continuity constant only if additionally symmetric) it holds :math:`A_q := 0.5 (B_q + B_q^T)`, :math:`q=1,\ldots,Q`. Otherwise (with :math:`V = U` for Galerkin problems), it holds :math:`A_{qq} := B_q^T V^{-1} B_q` for :math:`q=1,\ldots,Q` and :math:`A_{pq} := B_p^T V^{-1} B_q + B_q^T V^{-1} B_p` for :math:`p,q=1,\ldots,Q` with :math:`p<q`, where :math:`V^{-1}` is the inverse of the inner product matrix on the test space (or the inner product of the dual space).                
            The ``eigenvalues`` parameter defines how these eigenvalues are computed. If ``eigenvalues`` is set to ``'direct'``, the eigenvalues are computed via the dense solver `scipy.linalg.eigvals`. If ``eigenvalues`` is set to ``'iterative'``, the eigenvalues are computed via iterative solver `scipy.sparse.linalg.eigsh` (you might tweak its options by changing ``estimator._eigsh_options``). If ``eigenvalues`` is set to ``'estimate'``, the eigenvalues are estimated by :math:`\|U^{-1}A\|_1` and :math:`-\|U^{-1}A\|_1` using `scipy.sparse.linalg.onenormest`, except for :math:`A_{qq}`, where the smallest eigenvalue is estimated by zero. Alternatively, a custom function can be provided that returns bounds for the eigenvalues and is called with ``eigenvalues((q,), B)`` in the coercive Galerkin case and ``eigenvalues((p, q), B)`` otherwise.
        """
        super().__init__(B)
        
        if self.B.U.is_parametric or self.B.V.is_parametric:
            raise ValueError("SCM does not support parametric inner products.")
        
        if isinstance(eigenvalues, str) and eigenvalues not in ['direct', 'iterative', 'estimate']:
            raise ValueError("Invalid value for 'eigenvalues' parameter. Expected 'direct', 'iterative', 'estimate' or a callable.")
        
        self._mus = np.array(mus)
        self._Me = Me
        self._Mp = Mp
        self._dist = dist if dist is not None else _euclidean_distance
        self._eigenvalue_solver = eigenvalues
        self._eigsh_options = self._eigsh_options.copy()
        
        
    @property
    def _coercive_branch(self) -> bool:
        r"""Whether the constant is estimated via the :math:`Q` symmetric parts :math:`0.5 (B_q + B_q^T)` (coercive Galerkin case). Otherwise, the squared Petrov-Galerkin formulation with :math:`Q(Q+1)/2` terms is used (with :math:`V = U` for Galerkin operators)."""
        raise NotImplementedError("This property should be implemented in the subclass.")
        
    def _get_exact_constant(self, mu: Mu, v0: np.ndarray | None) -> tuple[float, np.ndarray]:
        raise NotImplementedError("This method should be implemented in the subclass.")
    
    def _lower_bound(self, mu: Mu) -> float:
        raise NotImplementedError("This method should be implemented in the subclass.")
    
    def _upper_bound(self, mu: Mu) -> float:
        raise NotImplementedError("This method should be implemented in the subclass.")
    
    def lower_bound(self, mu: Mu) -> float:
        if not self.num_samples > 0:
            raise RuntimeError("No precomputed constants available. Call 'enrich' at least once.")
        
        val = abs(self._lower_bound(mu))
        if not self._coercive_branch: 
            val = np.sqrt(val)
        return val
    
    def upper_bound(self, mu: Mu) -> float:
        if not self.num_samples > 0:
            raise RuntimeError("No precomputed constants available. Call 'enrich' at least once.")
        
        val = abs(self._upper_bound(mu))
        if not self._coercive_branch: 
            val = np.sqrt(val)
        return val
    
    
    def _eval_theta(self, mu: Mu) -> np.ndarray:
        theta = np.array([theta(mu) for theta in self.B.B.theta])
        if not self._coercive_branch:
            theta = np.tril(np.outer(theta, theta))
            theta = theta[np.tril_indices(theta.shape[0])]
        return theta
    
    
    def _initialize(self):
        self._sigmas_LB = np.zeros(len(self._mus))
        self._thetas_LB = np.vstack([self._eval_theta(mu) for mu in self._mus])
        self._C = self._mus[:0] # get empty array with correct shape
        self._W = np.zeros((self.B.U.shape[0], 0)) # eigenvectors at self._C, for warm starts
        self._sigmas = np.zeros(0,)
        self._thetas = np.zeros((0, self._thetas_LB.shape[1]))
        self._box, W = self._get_box()
        self._Y_UB = self._eval_y(W)
        
        
    def _enrich(self, mu: Mu):
        idx = np.argwhere(self._dist(mu, self._mus) < 1e-14)
        self._mus       = np.delete(self._mus, idx, axis=0)
        self._sigmas_LB = np.delete(self._sigmas_LB, idx, axis=0)
        self._thetas_LB = np.delete(self._thetas_LB, idx, axis=0)
        
        theta = self._eval_theta(mu)
        sigma, w = self._get_exact_constant(mu, _start_vector(mu, self._C, self._W, self._dist))
        w = w.reshape(-1,1)
        if not self._coercive_branch:
            sigma = sigma**2
        
        self._C      = np.concatenate((self._C, [mu]), axis=0)
        self._W      = np.hstack([self._W, w])
        self._sigmas = np.append(self._sigmas, sigma)
        self._thetas = np.vstack([self._thetas, theta.reshape(1,-1)])
        self._Y_UB   = np.vstack([self._Y_UB, self._eval_y(w)])
        
        if self._coercive_branch:
            self._sigmas_LB = np.array([self(mu_) for mu_ in self._mus])
        else:
            self._sigmas_LB = np.array([self(mu_)**2 for mu_ in self._mus])
            
        
    def _eval_y(self, W: np.ndarray) -> np.ndarray:
        r"""
        Evaluate the unknowns :math:`y(w)` of the linear program.
        
        Parameters
        ----------
        W
            Vectors :math:`w` as columns, of shape ``(n, k)``.
        
        Returns
        -------
        Array with the unknowns :math:`y(w)` of each column as rows.
        """
        Y = np.zeros((W.shape[1], self._thetas_LB.shape[1]))
        for i in range(W.shape[1]):
            w = W[:,[i]]
            if self._coercive_branch:
                y = np.array((w.T @ self.B.B @ w).data).reshape(-1)
            else:
                y = self.B.V.dual.inner(NO_MU, np.hstack((self.B.B @ w).data))
                y += np.triu(y, k=1).T
                y = y[np.tril_indices(y.shape[0])]
            Y[i] = y / self.B.U.norm(NO_MU, w)**2
        return Y
    
    
    def _get_box(self) -> tuple[np.ndarray, np.ndarray]:
        r"""
        Box constraints of the linear program.
        
        Returns
        -------
        Array with the lower and upper bound of each unknown as rows, and the corresponding eigenvectors as columns, as far as available.
        """
        vectors = [np.zeros((self.B.U.shape[0], 0))]
        if self._coercive_branch:
            lower = np.zeros((len(self.B.B),))
            upper = np.zeros((len(self.B.B),))
            for p in range(len(self.B.B)):
                A = 0.5 * (self.B.B.data[p].T + self.B.B.data[p])
                (lower[p], upper[p]), W = self._eigenpairs(A, (p,))
                vectors.append(W)
        else:
            lower = np.zeros((len(self.B.B), len(self.B.B)))
            upper = np.zeros((len(self.B.B), len(self.B.B)))
            for p in range(len(self.B.B)):
                def matmul(v: np.ndarray) -> np.ndarray:
                    return self.B.B.data[p].T @ self.B.V.dual.riesz(NO_MU, self.B.B.data[p] @ v)
                A = LinearOperator(self.B.U.shape, matvec=matmul, matmat=matmul, rmatvec=matmul, rmatmat=matmul, dtype=float)
                (lower[p,p], upper[p,p]), W = self._eigenpairs(A, (p, p))
                vectors.append(W)
                for q in range(p):
                    def matmul(v: np.ndarray) -> np.ndarray:
                        val  = self.B.B.data[p].T @ self.B.V.dual.riesz(NO_MU, self.B.B.data[q] @ v)
                        val += self.B.B.data[q].T @ self.B.V.dual.riesz(NO_MU, self.B.B.data[p] @ v)
                        return val
                    A = LinearOperator(self.B.U.shape, matvec=matmul, matmat=matmul, rmatvec=matmul, rmatmat=matmul, dtype=float)
                    (lower[p,q], upper[p,q]), W = self._eigenpairs(A, (p, q))
                    vectors.append(W)
            lower = lower[np.tril_indices(lower.shape[0])]
            upper = upper[np.tril_indices(upper.shape[0])]
        return np.hstack([lower.reshape(-1,1), upper.reshape(-1,1)]), np.hstack(vectors)
        
        
    def _eigenpairs(self, A: Matrix | LinearOperator, pq: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        r"""Solves the eigenvalue problem :math:`Av = \lambda Uv` for the smallest and largest eigenvalue.
        
        Parameters
        ----------
        A
            Symmetric matrix or linear operator defining the eigenvalue problem.
        pq
            Tuple ``(q,)`` (Galerkin) and ``(p,q)`` (Petrov-Galerkin). Used to check if ``p==q``, as only in this case it is known, that the spectrum is either positive or negative (including zero), which makes solving easier.
        
        Returns
        -------
        Array of the two eigenvalues and matrix with the corresponding eigenvectors as columns. There are no eigenvectors if the eigenvalues are only estimated or given by a custom function.
        """
        semidefinite = len(pq) == 2 and pq[0] == pq[1]
        
        if self._eigenvalue_solver in ('direct', 'iterative'):
            M = self.B.U(NO_MU)
            Minv = self.B.U.dual(NO_MU)
            return _extreme_eigenpairs(A, M, Minv, 
                                       self._eigenvalue_solver, 
                                       self._eigsh_options, 
                                       semidefinite)
        
        no_vectors = np.zeros((A.shape[0], 0))
        if self._eigenvalue_solver == 'estimate':
            Minv = aslinearoperator(self.B.U.dual(NO_MU))
            A    = aslinearoperator(A)
            val_max_esti = onenormest(Minv @ A)
            return np.array([0.0 if semidefinite else -val_max_esti, val_max_esti]), no_vectors
        
        return np.sort(self._eigenvalue_solver(pq, self.B)), no_vectors
    
    
class SCMStability(_SCMBase[Mu], StabilityEstimator[Mu]):
    r"""
    SCM estimator of the stability constant.
    
    The lower bound is calculated via a small linear optimization problem.
    
    See 
        A. Quarteroni, A. Manzoni, and F. Negri. Reduced Basis Methods for Partial Differential Equations.An Introduction. Vol. 92. UNITEXT. Springer, 2015. doi: 10.1007/978-3-319-15431-2
    """
    
    
    
    @property
    def _coercive_branch(self) -> bool:
        return isinstance(self.B, ParametricGalerkinOperator) and self.B.coercive
    
    def _get_exact_constant(self, mu: Mu, v0: np.ndarray | None) -> tuple[float, np.ndarray]:
        # in the coercive branch, the stability constant is the coercivity constant (respecting a custom ``stability`` option)
        return self.B.stability(mu, eigenvector=True, v0=v0)
    
    def _lower_bound(self, mu: Mu) -> float:
        theta = self._eval_theta(mu)
        e = _nearest_neighbors(mu, self._C,   self._Me, self._dist)
        p = _nearest_neighbors(mu, self._mus, self._Mp, self._dist)
        
        A = np.concatenate((self._thetas[e], self._thetas_LB[p], theta.reshape(1,-1)))
        b = np.concatenate((self._sigmas[e], self._sigmas_LB[p], [0]))
        
        val = _solve_lp(theta, -A, -b, self._box)
        return 0.0 if val is None else val
    
    def _upper_bound(self, mu: Mu) -> float:
        theta = self._eval_theta(mu)
        return np.min(self._Y_UB @ theta)
    
    
class SCMContinuity(_SCMBase[Mu], ContinuityEstimator[Mu]):
    r"""
    SCM estimator of the continuity constant.
    
    The upper bound is calculated via a small linear optimization problem.
    
    See 
        A. Quarteroni, A. Manzoni, and F. Negri. Reduced Basis Methods for Partial Differential Equations.An Introduction. Vol. 92. UNITEXT. Springer, 2015. doi: 10.1007/978-3-319-15431-2
    """
    
    @property
    def _coercive_branch(self) -> bool:
        return isinstance(self.B, ParametricGalerkinOperator) and self.B.coercive and self.B.symmetric
    
    def _get_exact_constant(self, mu: Mu, v0: np.ndarray | None) -> tuple[float, np.ndarray]:
        return self.B.continuity(mu, eigenvector=True, v0=v0)
    
    def _lower_bound(self, mu: Mu) -> float:
        theta = self._eval_theta(mu)
        return np.max(self._Y_UB @ theta)
    
    def _upper_bound(self, mu: Mu) -> float:
        theta = self._eval_theta(mu)
        e = _nearest_neighbors(mu, self._C,   self._Me, self._dist)
        if self._sigmas_LB.max() != 0.0:
            p = _nearest_neighbors(mu, self._mus, self._Mp, self._dist)
            
            A = np.concatenate((self._thetas[e], self._thetas_LB[p]))
            b = np.concatenate((self._sigmas[e], self._sigmas_LB[p]))
            valid = np.isfinite(b)  # without the trivial bounds of failed linear programs
            A, b = A[valid], b[valid]
        else:
            A = self._thetas[e]
            b = self._sigmas[e]
        
        val = _solve_lp(-theta, A, b, self._box)
        return np.inf if val is None else val
