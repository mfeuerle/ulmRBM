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
from scipy.sparse.linalg import LinearOperator

try:  # optional, much faster for the many small linear programs of the SCM than scipy.optimize.linprog
    import highspy
except ImportError:
    highspy = None

_highs = None
r"""The `highspy` solver, created once and reused for all linear programs."""

from ulmRBM.core import Mu, NO_MU, _warn_if_not_dense
from ulmRBM.fom import ParametricGalerkinOperator, ParametricOperator
from ulmRBM.solver import DirectSolver, _eigenvalues

from .._enrichable import _Enrichable
from .._mixins import _TwoSided, _OperatorBased
from ._interface import StabilityEstimator, ContinuityEstimator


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


def _solve_lp(c: np.ndarray, A_ub: np.ndarray, b_ub: np.ndarray, bounds: np.ndarray,
              A_eq: np.ndarray | None = None, b_eq: np.ndarray | None = None) -> float | None:
    r"""
    Minimum of :math:`c \cdot y` subject to :math:`A_{ub}\, y \leq b_{ub}`, :math:`A_{eq}\, y = b_{eq}` and ``bounds``.
    
    Parameters
    ----------
    c
        Coefficients of the objective, of shape ``(k,)``.
    A_ub, b_ub
        Inequality constraints, of shape ``(m, k)`` and ``(m,)``.
    bounds
        Lower and upper bounds of :math:`y`, of shape ``(k, 2)``.
    A_eq, b_eq
        Optional, equality constraints, of shape ``(l, k)`` and ``(l,)``.
    
    Returns
    -------
    The minimum, ``None`` with a warning if the solver fails.
    
    .. note::
        Solved by `highspy` if installed, otherwise by `scipy.optimize.linprog` (with the same solver, but a large
        overhead for small programs).
    """
    if highspy is None:
        res = linprog(c, A_ub, b_ub, A_eq, b_eq, bounds=bounds)
        if res.status != 0:
            warn(f"The linear program of the SCM could not be solved, using a trivial bound instead: {res.message}", RuntimeWarning)
            return None
        return res.fun
    
    A = A_ub if A_eq is None else np.vstack([A_ub, A_eq])
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = len(c), A.shape[0]
    lp.col_cost_ = np.asarray(c, dtype=float)
    lp.col_lower_, lp.col_upper_ = np.asarray(bounds[:, 0], dtype=float), np.asarray(bounds[:, 1], dtype=float)
    lower = np.full(len(b_ub), -highspy.kHighsInf)
    lp.row_lower_ = lower if A_eq is None else np.concatenate([lower, b_eq])
    lp.row_upper_ = np.asarray(b_ub, dtype=float) if A_eq is None else np.concatenate([b_ub, b_eq]).astype(float)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = np.arange(0, A.size + 1, A.shape[1], dtype=np.int32)
    lp.a_matrix_.index_ = np.tile(np.arange(A.shape[1], dtype=np.int32), A.shape[0])
    lp.a_matrix_.value_ = np.asarray(A, dtype=float).ravel()
    global _highs
    if _highs is None:
        _highs = highspy.Highs()
        _highs.setOptionValue('output_flag', False)
    solver = _highs
    solver.passModel(lp)
    solver.run()
    status = solver.getModelStatus()
    if status != highspy.HighsModelStatus.kOptimal:
        warn(f"The linear program of the SCM could not be solved, using a trivial bound instead: {solver.modelStatusToString(status)}", RuntimeWarning)
        return None
    return solver.getInfo().objective_function_value


class _SCMBase(_TwoSided, _Enrichable[Mu], _OperatorBased[Mu]):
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
                 eigenvalues: str = 'iterative'):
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
            How the box constraints of the linear program are computed: ``'direct'`` (dense), ``'iterative'`` or ``'estimate'``.
        """
        super().__init__(B)
        
        if self.B.U.is_parametric or self.B.V.is_parametric:
            raise ValueError("SCM does not support parametric inner products.")
        
        if eigenvalues not in ['direct', 'iterative', 'estimate']:
            raise ValueError("Invalid value for 'eigenvalues' parameter. Expected 'direct', 'iterative' or 'estimate'.")
        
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
        
    def _get_exact_constant(self, mu: Mu, v0: np.ndarray | None) -> tuple[float, np.ndarray | None]:
        raise NotImplementedError("This method should be implemented in the subclass.")
    
    def _raw_lower_bound(self, mu: Mu) -> float:
        raise NotImplementedError("This method should be implemented in the subclass.")
    
    def _raw_upper_bound(self, mu: Mu) -> float:
        raise NotImplementedError("This method should be implemented in the subclass.")
    
    def _lower_bound(self, mu: Mu) -> float:
        if not self.num_samples > 0:
            raise RuntimeError("No precomputed constants available. Call 'enrich' at least once.")
        
        val = abs(self._raw_lower_bound(mu))
        if not self._coercive_branch: 
            val = np.sqrt(val)
        return val
    
    def _upper_bound(self, mu: Mu) -> float:
        if not self.num_samples > 0:
            raise RuntimeError("No precomputed constants available. Call 'enrich' at least once.")
        
        val = abs(self._raw_upper_bound(mu))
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
        self._C_W = self._mus[:0] # parameters of self._C with an eigenvector
        self._W = np.zeros((self.B.U.shape[0], 0)) # eigenvectors at self._C_W, for warm starts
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
        sigma, w = self._get_exact_constant(mu, _start_vector(mu, self._C_W, self._W, self._dist))
        if not self._coercive_branch:
            sigma = sigma**2
        
        self._C      = np.concatenate((self._C, [mu]), axis=0)
        self._sigmas = np.append(self._sigmas, sigma)
        self._thetas = np.vstack([self._thetas, theta.reshape(1,-1)])
        if w is not None:
            w = w.reshape(-1,1)
            self._C_W  = np.concatenate((self._C_W, [mu]), axis=0)
            self._W    = np.hstack([self._W, w])
            self._Y_UB = np.vstack([self._Y_UB, self._eval_y(w)])
        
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
        if self._eigenvalue_solver == 'direct':
            for B_q in [*self.B.B.data, self.B.U(NO_MU)]:
                _warn_if_not_dense(B_q, "the direct eigenvalue solver of the SCM")
        vectors = [np.zeros((self.B.U.shape[0], 0))]
        if self._coercive_branch:
            lower = np.zeros((len(self.B.B),))
            upper = np.zeros((len(self.B.B),))
            for p in range(len(self.B.B)):
                lower[p], upper[p], W = self._compute_box_bounds(p, p)
                vectors.append(W)
        else:
            lower = np.zeros((len(self.B.B), len(self.B.B)))
            upper = np.zeros((len(self.B.B), len(self.B.B)))
            for p in range(len(self.B.B)):
                lower[p,p], upper[p,p], W = self._compute_box_bounds(p,p)
                vectors.append(W)
                for q in range(p):
                    lower[p,q], upper[p,q], W = self._compute_box_bounds(p,q)
                    vectors.append(W)
            lower = lower[np.tril_indices(lower.shape[0])]
            upper = upper[np.tril_indices(upper.shape[0])]
        return np.hstack([lower.reshape(-1,1), upper.reshape(-1,1)]), np.hstack(vectors)
    
    def _compute_box_bounds(self, p: int, q: int) -> tuple[float, float, np.ndarray]:
        r"""
        Lower and upper bound of the unknown :math:`y_{pq}` of the linear program.
        
        Parameters
        ----------
        p, q
            Indices of the unknown.
        
        Returns
        -------
        Lower and upper bound, and the eigenvectors computed for them as columns.
        """
        Bq = self.B.B.data[q]
        
        if self._coercive_branch:
            if p != q:
                raise ValueError("For coercive operators, only the diagonal unknowns are used.")
            A = 0.5 * (Bq.T + Bq)
            Ainv = None
            definite = 'indefinite'
        else:
            if p == q:
                def matmul(v: np.ndarray) -> np.ndarray:
                    val  = Bq.T @ self.B.V.dual.riesz(NO_MU, Bq @ v)
                    return val
                A = LinearOperator(self.B.U.shape, matvec=matmul, matmat=matmul, rmatvec=matmul, rmatmat=matmul, dtype=float)
                definite = 'semidefinite'
                # A_qq is only semidefinite; the inverse via a square B_q lets the iterative solver compute the smallest eigenvalue instead of the bound 0 (0 again if B_q is singular)
                 # Not happy with the solution as it sets a solver the user never decided for, but missing the lower bound is also bad. To change in future, just always set Ainv=None
                if (self._eigenvalue_solver == 'iterative' and Bq.shape[0] == Bq.shape[1]):
                    Ainv = ParametricOperator(Bq, self.B.U, self.B.V, solver=DirectSolver())._natural_norm().dual(NO_MU)
                else:
                    Ainv = None
                
            else:
                Bp = self.B.B.data[p]
                def matmul(v: np.ndarray) -> np.ndarray:
                    val  = Bp.T @ self.B.V.dual.riesz(NO_MU, Bq @ v)
                    val += Bq.T @ self.B.V.dual.riesz(NO_MU, Bp @ v)
                    return val
                A = LinearOperator(self.B.U.shape, matvec=matmul, matmat=matmul, rmatvec=matmul, rmatmat=matmul, dtype=float)
                Ainv = None
                definite = 'indefinite'
        (lower, upper), vecs = _eigenvalues(A, self.B.U(NO_MU), 
                                            'BE', self._eigenvalue_solver, definite, 
                                            Ainv, self.B.U.dual(NO_MU), 
                                            True, self._eigsh_options)
        W = np.hstack([np.zeros((A.shape[0], 0))] + [vec.reshape(-1, 1) for vec in vecs if vec is not None])
        return lower, upper, W

    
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
    
    def _get_exact_constant(self, mu: Mu, v0: np.ndarray | None) -> tuple[float, np.ndarray | None]:
        return self.B.stability(mu, eigenvector=True, v0=v0)
    
    def _raw_lower_bound(self, mu: Mu) -> float:
        theta = self._eval_theta(mu)
        e = _nearest_neighbors(mu, self._C,   self._Me, self._dist)
        p = _nearest_neighbors(mu, self._mus, self._Mp, self._dist)
        
        A = np.concatenate((self._thetas[e], self._thetas_LB[p], theta.reshape(1,-1)))
        b = np.concatenate((self._sigmas[e], self._sigmas_LB[p], [0]))
        
        val = _solve_lp(theta, -A, -b, self._box)
        return 0.0 if val is None else val
    
    def _raw_upper_bound(self, mu: Mu) -> float:
        theta = self._eval_theta(mu)
        return np.min(self._Y_UB @ theta, initial=np.inf)
    
    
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
    
    def _get_exact_constant(self, mu: Mu, v0: np.ndarray | None) -> tuple[float, np.ndarray | None]:
        return self.B.continuity(mu, eigenvector=True, v0=v0)
    
    def _raw_lower_bound(self, mu: Mu) -> float:
        theta = self._eval_theta(mu)
        return np.max(self._Y_UB @ theta, initial=0.0)
    
    def _raw_upper_bound(self, mu: Mu) -> float:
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
