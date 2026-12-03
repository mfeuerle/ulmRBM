"""
Parametric operators with associated trial and test spaces.
"""

from __future__ import annotations


__all__ = [
    'ParametricOperator',
    'ParametricGalerkinOperator',
]

from collections.abc import Callable
from typing import Generic, NamedTuple
from warnings import warn

import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh, LinearOperator, aslinearoperator, onenormest

from ulmRBM.core import (
    NO_MU, Mu, Matrix, ParametricLinear, Vector, wrap_scalar, KRON_AVAILABLE,
)
from ulmRBM.solver import IterativeSolver, DirectSolver, Solver, wrap_solver
from ulmRBM.affine import AffineLinear, wrap_affinelinear
from ulmRBM.products import InnerProduct, OperatorInnerProduct



class ParametricOperator(Generic[Mu]):
    r"""
    Affine Petrov-Galerkin Operator :math:`B(\mu) : U \to V'`.
    
    For two spaces :math:`U` and :math:`V` of dimension :math:`n` and :math:`m` and (possibly parameter-dependent) inner products :math:`(\cdot, \cdot)_U` and :math:`(\cdot, \cdot)_V`, the operator :math:`B(\mu)` is matrix of shape :math:`(m, n)`, which is affine with respect to the parameter :math:`\mu`.
    """
    
    shape: tuple[int, int]
    r"""``(m, n)``, shape of the operator matrix :math:`B(\mu)`."""
    
    B: AffineLinear[Mu, Matrix]
    r"""Affine decomposition of the operator matrix :math:`B(\mu) = \sum_{q=1}^Q \theta_q^B(\mu) B_q`."""
        
    U: InnerProduct[Mu]
    r"""Inner product :math:`(\cdot, \cdot)_U` on the trial space :math:`U`."""
    
    V: InnerProduct[Mu]
    r"""Inner product :math:`(\cdot, \cdot)_V` on the test space :math:`V`."""
        
    _stability_solver: Callable[[Mu, ParametricOperator[Mu]],float] | str
    """Optional explicit function to compute the stability constant, bypassing the default eigenvalue-based computation."""

    _continuity_solver: Callable[[Mu, ParametricOperator[Mu]],float] | str
    """Optional explicit function to compute the continuity constant, bypassing the default eigenvalue-based computation."""
    
    _solver: Solver
    
    _supremizer_func: Callable[[Vector, ParametricOperator[Mu]], AffineLinear[Mu, Vector]] | None = None
    r"""Internal storage if a custom supremizer function is provided."""
    
    _eigsh_options_stability: dict = {
        'v0': None,
        'ncv': None,
        'maxiter': None,
        'tol': 1e-10,
        'rng': None
    }
    r"""Options for the eigenvalue solver used in the default sparse stability constant computations. If neccessary, these can be updated by the user after initialization, e.g. ``op._eigsh_options['tol'] = 1e-8``."""
    
    _eigsh_options_continuity: dict = {
        'v0': None,
        'ncv': None,
        'maxiter': None,
        'tol': 1e-10,
        'rng': None
    }
    r"""Options for the eigenvalue solver used in the default sparse continuity constant computations. If neccessary, these can be updated by the user after initialization, e.g. ``op._eigsh_options['tol'] = 1e-8``."""
    
    @property
    def shape(self):
        return self.B.shape
    
    @property
    def solver(self) -> Solver:
        r"""Solver for linear systems with :math:`B(\mu)` and :math:`B(\mu)^T`, e.g. used to compute the stability and continuity constants."""
        return self._solver
    @solver.setter
    def solver(self, solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector]):
        self._solver = wrap_solver(solver)
    
    
    def __init__(self,
                 B: AffineLinear[Mu, Matrix] | Matrix,
                 U: InnerProduct[Mu],
                 V: InnerProduct[Mu],
                 stability:  Callable[[Mu, ParametricOperator[Mu]], float] | float | str = None,
                 continuity: Callable[[Mu, ParametricOperator[Mu]], float] | float | str = None,
                 supremizer: Callable[[Vector, ParametricOperator[Mu]], ParametricLinear[Mu, Vector] | AffineLinear[Mu, Vector]] = None,
                 solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector] = None):
        r"""
        Args:
            B:
                Affine decomposition of the operator matrix.
            U:
                Inner product on the trial space.
            V:
                Inner product on the test space.
            stability:
                Parameter how the stability constant is computed. Might take the values ``'iterative'`` (default), ``'direct'``, ``'estimate'``, a scalar number ``s`` or a custom callable with signature ``s,x = stability(mu, op)`` or ``s = stability(mu, op)``.  Defaults to ``'iterative'``.
                
                If set to ``'iterative'``, the stability constant is computed via the iterative solver `scipy.sparse.linalg.eigsh` (you might tweak its options by changing ``op._eigsh_options_stability``). If set to ``'direct'``, the stability constant is computed via the dense solver `scipy.linalg.eigh`. If set to ``'estimate'``, the stability  constant is estimated by the lower bound :math:`\sqrt{1/\|A^{-1}M\|_1}` using `scipy.sparse.linalg.onenormest`.
                
                Explanation to the values ``s`` and ``x``:
                Consider the generalized eigenvalue problem :math:`A x = \lambda M x`, with :math:`A := B(\mu)^T V(\mu)^{-1} B(\mu)` and :math:`M := U(\mu)`, with the operator matrix :math:`B(\mu)` and the inner product matrices :math:`U(\mu)` and :math:`V(\mu)` on trial and test space respectively. The stability constant is then given by squareroot of the smallest eigenvalue. Thus, ``s`` is :math:`\sqrt{\lambda_{\text{min}}}` and ``x`` the corresponding eigenvector.
            continuity:
                See the description of the ``stability`` parameter, with the only difference, that the continuity constant is given by the squareroot of the largest eigenvalue instead of the smallest. Thus, if ``'estimate'`` is selected, the continuity constant is estimated by the upper bound :math:`\sqrt{\|M^{-1}A\|_1}`.  If ``'iterative'`` was selected, you might tweak the options of the underlying eigenvalue solver by changing ``op._eigsh_options_continuity``.
            supremizer:
                Custom function for the supremizing operator. If ``None``, a default implementation is used. See :meth:`supremizer`.
            solver:
                Solver for linear systems with :math:`B(\mu)` and :math:`B(\mu)^T`. Defaults to ``DirectSolver(factorize=True)``.
        """
        
        if B.shape[1] != U.shape[0]:
            raise ValueError("B and U must have compatible dimensions.")
        if B.shape[0] != V.shape[0]:
                raise ValueError("B and V must have compatible dimensions.")
        
        self.B = wrap_affinelinear(B).compress()
        self.U = U
        self.V = V
        self._stability_solver  = _wrap_constant_option(stability, 'stability')
        self._continuity_solver = _wrap_constant_option(continuity, 'continuity')
        self._supremizer_func = supremizer
        self.solver = solver if solver is not None else DirectSolver(factorize=True)
        self._eigsh_options_stability  = self._eigsh_options_stability.copy()
        self._eigsh_options_continuity = self._eigsh_options_continuity.copy()
        
    def __repr__(self):
        shape = f"({self.shape[0]}"
        for s in self.shape[1:]: 
            if s is None: s = 0
            shape += f", {s}"
        shape += ")"
        return f"<{self.__class__.__name__} of shape {shape}>"
    
    
    def stability(self, mu: Mu, eigenvector: bool = False) -> float:
        r"""
        Compute the stability constant at parameter value :math:`\mu`, i.e. the inf-sup constant
        
        .. math::
            \beta(\mu) = \inf_{u \in U} \sup_{v\in V} \frac{| \langle B(\mu) u, v \rangle_{V'\times V} |}{\|u\|_U \|v\|_V}.
        
        For Galerkin operators, see `ParametricGalerkinOperator.stability`.
        
        Args:
            mu:
                Parameter value at which to compute the stability constant.
            eigenvector:
                Whether to return the corresponding eigenvector of the underlying eigenvalue problem defining the stability constant.
                
        Returns:
            Stability constant :math:`\beta(\mu) > 0`.
        """
        return self._constant(mu, eigenvector, self._stability_solver, 'stability', self._stability_problem, self._eigsh_options_stability, largest=False)
        
    def continuity(self, mu: Mu, eigenvector: bool = False) -> float:
        r"""
        Compute the continuity constant at parameter value :math:`\mu`.
        
        .. math::
            \gamma(\mu) = \sup_{u \in U} \sup_{v\in V} \frac{| \langle B(\mu) u, v \rangle_{V'\times V} |}{\|u\|_U \|v\|_V}
        
        The constant is equivalent to the operator norm of :math:`\|B(\mu)\|_{L(U,V')}`.
        
        Args:
            mu:
                Parameter value at which to compute the continuity constant.
            eigenvector:
                Whether to also return the corresponding eigenvector of the underlying eigenvalue problem defining the continuity constant.
                
        Returns:
            Continuity constant :math:`\gamma(\mu) < \infty`.
        """
        return self._constant(mu, eigenvector, self._continuity_solver, 'continuity', self._continuity_problem, self._eigsh_options_continuity, largest=True)
    
    def _constant(self, mu: Mu, eigenvector: bool, option, name: str, problem: Callable[[Mu], _EigenProblem], eigsh_options: dict, largest: bool):
        r"""Evaluate a constant given by the smallest (``largest=False``) or largest eigenvalue of the eigenvalue problem ``problem(mu)``, according to ``option`` (see the ``stability`` argument of `__init__`)."""
        if isinstance(option, str):
            P = problem(mu)
            if option == 'estimate':
                if eigenvector:
                    warn(f"{name.capitalize()} estimation does not provide an eigenvector, but 'eigenvector=True' was requested. Using default iterative implementation.")
                    val, vec = _eig_sparse(P, largest, eigsh_options)
                else:
                    val = _eig_estimate(P, largest)
            elif option == 'direct':
                val, vec = _eig_dense(P, largest)
            else:
                val, vec = _eig_sparse(P, largest, eigsh_options)
        
        else:
            val_vec = option(mu, self)
            try:
                val, vec = val_vec
            except:
                val = val_vec
                if eigenvector:
                    warn(f"Provided {name} function does not return an eigenvector, but 'eigenvector=True' was requested. Using default iterative implementation.")
                    val, vec = _eig_sparse(problem(mu), largest, eigsh_options)

        if eigenvector:
            return val, vec
        else:
            return val
    
    def _stability_problem(self, mu: Mu) -> _EigenProblem:
        r"""Eigenvalue problem whose smallest eigenvalue defines the stability constant."""
        return self._normal_problem(mu)
    
    def _continuity_problem(self, mu: Mu) -> _EigenProblem:
        r"""Eigenvalue problem whose largest eigenvalue defines the continuity constant."""
        return self._normal_problem(mu)
        
    def _normal_problem(self, mu: Mu) -> _EigenProblem:
        r"""Eigenvalue problem :math:`B(\mu)^T V(\mu)^{-1} B(\mu) x = \lambda U(\mu) x`."""
        M = self.U(mu)
        Minv = self.U.dual(mu)
        if self.B.shape[0] == self.B.shape[1]:
            # evaluate B(mu) once, such that the solver can reuse a factorization for all solves with B(mu) and B(mu)^T
            A = OperatorInnerProduct(self.B(mu), self.V.dual, self.solver)
            return _EigenProblem(A(mu), M, A.dual(mu), Minv, 'normal')
        else:
            A = self.V.dual.restrict(self.B(mu))
            return _EigenProblem(A(mu), M, None, Minv, 'normal')
    
    def supremizer(self, u: Vector) -> ParametricLinear[Mu, Vector] | AffineLinear[Mu, Vector]:
        r"""
        Application of the supremizing operator to given vector(s).
        
        The supremizing operator :math:`S(\mu): U \to V` is the unique isomorphic operator given by
        :math:`S(\mu) := R_V^{-1} B(\mu)` where :math:`R_V : V \to V'` is the Riesz map of :math:`V`.
        This function returns for given :math:`u` the result :math:`S(\mu) u` as a function in :math:`\mu`.
        
        If a custom supremizer function was provided during initialization, it is used. Otherwise, the supremizer is constructed from the system matrix and test space inner product. Thereby, if the test space inner product is parameter-independent, the supremizer :math:`S(\mu)` is affine with respect to :math:`\mu` and the result is an `AffineLinear`. Otherweise, a parameter-dependend function with no additional structure is returned.
        
        Args:
            u:
                Trial vector(s) :math:`(N,)` or :math:`(N, k)` to which the supremizer is applied.
        Returns:
            Supremizer applied to :math:`u`, i.e. :math:`S(\mu) u` as a function of :math:`\mu`.
        """
        if self._supremizer_func is not None:
            return self._supremizer_func(u, self)
        else:
            if self.V.is_parametric:
                return lambda mu: self.V.dual(mu) @ (self.B(mu) @ wrap_affinelinear(u)(mu))
            else:
                return self.V.dual(NO_MU) @ (self.B @ u)
        
        
        
class ParametricGalerkinOperator(ParametricOperator[Mu]):
    r"""
    Affine Galerkin Operator :math:`B(\mu) : U \to U'`.
    
    This is a special case of the more general :class:`ParametricOperator`, where the trial and test space coincide, i.e. :math:`U = V` and :math:`m = n`.
    
    If the operator is flagged as ``coercive``, the stability constant is the coercivity constant (see :meth:`coercivity`) and all error bounds are coercivity-based (faster to compute, but less accurate for non-symmetric operators). Otherwise, the stability constant is the inf-sup constant as for :class:`ParametricOperator`.
    """
    
    _coercive: bool = False
    _symmetric: bool = False
    
    _coercivity_solver: Callable[[Mu, ParametricGalerkinOperator[Mu]],float] | str = 'iterative'
    """Optional explicit function to compute the coercivity constant, bypassing the default eigenvalue-based computation."""
    
    _eigsh_options_coercivity: dict = {
        'v0': None,
        'ncv': None,
        'maxiter': None,
        'tol': 1e-10,
        'rng': None
    }
    r"""Options for the eigenvalue solver used in the default sparse coercivity constant computations, see ``_eigsh_options_stability``."""
    
    @property
    def V(self) -> InnerProduct[Mu]:
        return self.U
    @V.setter
    def V(self, value: InnerProduct[Mu] | None):
        if value not in (self.U, None):
            raise AttributeError("Cannot set V to something else the U for Galerkin models, as U=V.")
    
    @property
    def coercive(self) -> bool:
        r"""Whether the operator is coercive, i.e. the constants are coercivity-based (see `ParametricGalerkinOperator`)."""
        return self._coercive
    
    @property
    def symmetric(self) -> bool:
        r"""Whether the operator is symmetric, i.e. :math:`B(\mu) = B(\mu)^T`."""
        return self._symmetric
    
    def __init__(self,
                 B: AffineLinear[Mu, Matrix] | Matrix,
                 U: InnerProduct[Mu],
                 stability:  Callable[[Mu, ParametricGalerkinOperator[Mu]], float] | float | str = None,
                 continuity: Callable[[Mu, ParametricGalerkinOperator[Mu]], float] | float | str = None,
                 supremizer: Callable[[Vector, ParametricGalerkinOperator[Mu]], ParametricLinear[Mu, Vector] | AffineLinear[Mu, Vector]] = None,
                 solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector] = None,
                 coercive: bool = False,
                 symmetric: bool | None = None,
                 coercivity: Callable[[Mu, ParametricGalerkinOperator[Mu]], float] | float | str = None):
        r"""
        Args:
            B:
                Affine decomposition of the operator matrix.
            U:
                Inner product on the trial space.
            stability:
                Parameter how the stability constant is computed. Might take the values ``'iterative'`` (default), ``'direct'``, ``'estimate'``, a scalar number ``s`` or a custom callable with signature ``s,x = stability(mu, op)`` or ``s = stability(mu, op)``. Defaults to ``'iterative'``.
                
                If set to ``'iterative'``, the stability constant is computed via the iterative solver `scipy.sparse.linalg.eigsh` (you might tweak its options by changing ``op._eigsh_options_stability``). If set to ``'direct'``, the stability constant is computed via the dense solver `scipy.linalg.eigh`. If set to ``'estimate'``, the stability constant is estimated by the lower bound :math:`1/\|A^{-1}M\|_1` (with square root in the non-symmetric, non-coercive case) using `scipy.sparse.linalg.onenormest`.
                
                Explanation to the values ``s`` and ``x``:
                Consider the generalized eigenvalue problem :math:`A x = \lambda M x` with :math:`M := U(\mu)`. If ``coercive``, :math:`A := 0.5 (B(\mu)^T + B(\mu))` and ``s`` is :math:`\lambda_{\text{min}}` (see :meth:`coercivity`). Otherwise, if ``symmetric``, :math:`A := B(\mu)` and ``s`` is the smallest :math:`|\lambda|`, else :math:`A := B(\mu)^T U(\mu)^{-1} B(\mu)` and ``s`` is :math:`\sqrt{\lambda_{\text{min}}}` (see `ParametricOperator`). In all cases, ``x`` is the corresponding eigenvector.
            continuity:
                See the description of the ``stability`` parameter, with the difference, that the continuity constant :math:`\|B(\mu)\|` is given by the largest (absolute) eigenvalue instead of the smallest, where :math:`A := 0.5 (B(\mu)^T + B(\mu))` is only used if the operator is ``symmetric`` and ``coercive``. If ``'estimate'`` is selected, the continuity constant is estimated by the upper bound :math:`\|AM^{-1}\|_1` (with square root in the non-symmetric case).  If ``'iterative'`` was selected, you might tweak the options of the underlying eigenvalue solver by changing ``op._eigsh_options_continuity``.
            supremizer:
                Custom function for the supremizing operator. If ``None``, a default implementation is used. See :meth:`supremizer`. For Galerkin models, the supremizer is normally not needed.
            solver:
                Solver for linear systems with :math:`B(\mu)` and :math:`B(\mu)^T`. Defaults to ``DirectSolver(factorize=True)``.
            coercive:
                Whether the operator is coercive. If ``True``, the stability constant is the coercivity constant and all error bounds are coercivity-based (faster to compute, less accurate for non-symmetric operators). Otherwise, inf-sup based constants are used. Defaults to ``False``.
            symmetric:
                Whether the operator is symmetric. If ``None``, this is detected once from the affine terms of ``B`` (falls back to ``False`` with a warning for matrix-free terms).
            coercivity:
                Parameter how the coercivity constant is computed, see :meth:`coercivity`. Takes the same values as ``stability``, with the eigenvalue problem for :math:`A := 0.5 (B(\mu)^T + B(\mu))`. Defaults to ``'iterative'`` (tweak via ``op._eigsh_options_coercivity``). Note that ``'iterative'`` computes the eigenvalue closest to zero (shift-invert), which is the smallest one only for coercive operators; use ``'direct'`` to reliably check coercivity.
        """
        super().__init__(B, U, U, stability, continuity, supremizer, solver)
        self._coercive = bool(coercive)
        self._symmetric = _detect_symmetry(self.B) if symmetric is None else bool(symmetric)
        self._coercivity_solver = _wrap_constant_option(coercivity, 'coercivity')
        self._eigsh_options_coercivity = self._eigsh_options_coercivity.copy()
    
    def _flags(self) -> dict:
        r"""Keyword arguments to create a Galerkin operator with the same flags and coercivity option (e.g. for :math:`B(\mu)^T`)."""
        return dict(coercive=self.coercive, symmetric=self.symmetric, coercivity=self._coercivity_solver)
    
    def stability(self, mu: Mu, eigenvector: bool = False) -> float:
        r"""
        Compute the stability constant at parameter value :math:`\mu`.
        
        If the operator is ``coercive``, this is the coercivity constant (see :meth:`coercivity`). Otherwise, this is the inf-sup constant
        
        .. math::
            \beta(\mu) = \inf_{u \in U} \sup_{v\in U} \frac{| \langle B(\mu) u, v \rangle_{U'\times U} |}{\|u\|_U \|v\|_U},
        
        which is the smallest :math:`|\lambda|` of :math:`B(\mu) x = \lambda U(\mu) x` if the operator is ``symmetric``.
        
        Args:
            mu:
                Parameter value at which to compute the stability constant.
            eigenvector:
                Whether to return the corresponding eigenvector of the underlying eigenvalue problem defining the stability constant.
                
        Returns:
            Stability constant :math:`\beta(\mu) > 0`.
        """
        result = super().stability(mu, eigenvector)
        if self.coercive:
            self._check_coercivity(result[0] if eigenvector else result)
        return result
    
    def continuity(self, mu: Mu, eigenvector: bool = False) -> float:
        r"""
        Compute the continuity constant :math:`\gamma(\mu) = \|B(\mu)\|_{L(U,U')}` at parameter value :math:`\mu`.
        
        If the operator is ``symmetric``, this is the largest :math:`|\lambda|` of :math:`B(\mu) x = \lambda U(\mu) x`. See `ParametricOperator.continuity`.
        
        Args:
            mu:
                Parameter value at which to compute the continuity constant.
            eigenvector:
                Whether to also return the corresponding eigenvector of the underlying eigenvalue problem defining the continuity constant.
                
        Returns:
            Continuity constant :math:`\gamma(\mu) < \infty`.
        """
        return super().continuity(mu, eigenvector)
    
    def coercivity(self, mu: Mu, eigenvector: bool = False) -> float:
        r"""
        Compute the coercivity constant at parameter value :math:`\mu`.
        
        .. math::
            \alpha(\mu) = \inf_{u \in U} \frac{\langle B(\mu) u, u \rangle_{U'\times U}}{\|u\|_U^2},
        
        i.e. the smallest eigenvalue of :math:`0.5 (B(\mu)^T + B(\mu)) x = \lambda U(\mu) x`. Warns if the operator is flagged ``coercive`` but :math:`\alpha(\mu) \leq 0`.
        
        Args:
            mu:
                Parameter value at which to compute the coercivity constant.
            eigenvector:
                Whether to return the corresponding eigenvector of the underlying eigenvalue problem.
                
        Returns:
            Coercivity constant :math:`\alpha(\mu)`.
        """
        result = self._constant(mu, eigenvector, self._coercivity_solver, 'coercivity', self._coercivity_problem, self._eigsh_options_coercivity, largest=False)
        if self.coercive:
            self._check_coercivity(result[0] if eigenvector else result)
        return result
    
    def _check_coercivity(self, val: float):
        if val <= 0:
            warn(f"Operator is flagged as coercive, but the computed coercivity constant {val} is not positive.", UserWarning)
    
    def _stability_problem(self, mu: Mu) -> _EigenProblem:
        if self.coercive:
            return self._coercivity_problem(mu)
        if self.symmetric:
            return self._symmetric_problem(mu)
        return self._normal_problem(mu)
    
    def _continuity_problem(self, mu: Mu) -> _EigenProblem:
        if self.symmetric:
            # for symmetric coercive operators, the symmetric part is B itself and positive definite (cheaper, no inverse needed)
            return self._coercivity_problem(mu) if self.coercive else self._symmetric_problem(mu)
        return self._normal_problem(mu)
    
    def _coercivity_problem(self, mu: Mu) -> _EigenProblem:
        r"""Eigenvalue problem :math:`0.5 (B(\mu)^T + B(\mu)) x = \lambda U(\mu) x`."""
        B = self.B(mu)
        A = 0.5 * (B.T + B)
        return _EigenProblem(A, self.U(mu), None, self.U.dual(mu), 'coercive')
    
    def _symmetric_problem(self, mu: Mu) -> _EigenProblem:
        r"""Eigenvalue problem :math:`B(\mu) x = \lambda U(\mu) x` for symmetric :math:`B(\mu)`, with :math:`B(\mu)^{-1}` applied via ``self.solver``."""
        B = self.B(mu)
        solve   = lambda x: self.solver(B, x)
        solve_T = lambda x: self.solver(B, x, transpose=True)
        Binv = LinearOperator(shape=B.shape, matvec=solve, matmat=solve, rmatvec=solve_T, rmatmat=solve_T, dtype=float)
        return _EigenProblem(B, self.U(mu), Binv, self.U.dual(mu), 'symmetric')


def _wrap_constant_option(option, name: str):
    r"""Validate and wrap the ``stability``, ``continuity`` or ``coercivity`` argument of a `ParametricOperator`."""
    if option is None:
        return 'iterative'
    if isinstance(option, str):
        if option not in ['direct', 'iterative', 'estimate']:
            raise ValueError(f"Invalid value for '{name}' parameter. Expected 'direct', 'iterative', 'estimate' or a callable.")
        return option
    return wrap_scalar(option)


class _EigenProblem(NamedTuple):
    r"""Generalized eigenvalue problem :math:`A x = \lambda M x` defining a constant of a `ParametricOperator`."""
    A: Matrix
    M: Matrix
    Ainv: Matrix | None
    """Optional inverse of ``A`` (used for the smallest eigenvalue)."""
    Minv: Matrix
    kind: str
    r"""``'normal'``: :math:`A = B^T V^{-1} B`, the constant is :math:`\sqrt{\lambda}`. ``'coercive'``: :math:`A = \frac12 (B + B^T)`, the constant is the (signed) :math:`\lambda`. ``'symmetric'``: :math:`A = B = B^T`, the constant is :math:`|\lambda|`."""
    

def _eig_postprocess(P: _EigenProblem, val):
    if P.kind == 'coercive':
        return val
    val = np.abs(val)
    if P.kind == 'normal':
        val = np.sqrt(val)
    return val

def _eig_dense(P: _EigenProblem, largest: bool):
    A, M = P.A, P.M
    if not isinstance(A, np.ndarray):
        A = A @ np.eye(A.shape[0])
    if not isinstance(M, np.ndarray):
        M = M @ np.eye(M.shape[0])
    eigs, vecs = eigh(A, M)
    if P.kind == 'symmetric':
        i = np.argmax(np.abs(eigs)) if largest else np.argmin(np.abs(eigs))
    else:
        i = -1 if largest else 0
    return _eig_postprocess(P, eigs[i]), vecs[:,i]

def _eig_sparse(P: _EigenProblem, largest: bool, eigsh_options: dict):
    eigsh_opts = eigsh_options.copy()
    eigsh_opts['A'] = P.A
    eigsh_opts['M'] = P.M
    eigsh_opts['k'] = 1
    if largest:
        eigsh_opts['Minv'] = P.Minv
        eigsh_opts['which'] = 'LM' if P.kind == 'symmetric' else 'LA'
    else:
        # shift-invert at zero, i.e. the eigenvalue closest to zero ('LA' for the positive semi-definite 'normal' case)
        if P.Ainv is not None:
            eigsh_opts['OPinv'] = P.Ainv
        eigsh_opts['sigma'] = 0.0
        eigsh_opts['which'] = 'LA' if P.kind == 'normal' else 'LM'
    val, vec = eigsh(**eigsh_opts)
    return _eig_postprocess(P, val[0]), vec[:,0]

def _eig_estimate(P: _EigenProblem, largest: bool):
    if largest:
        # upper bound ||A M^{-1}||_1 for the largest |eigenvalue|
        val = onenormest(aslinearoperator(P.A) @ aslinearoperator(P.Minv))
    else:
        # lower bound 1/||A^{-1} M||_1 for the smallest |eigenvalue|
        Ainv = P.Ainv
        if Ainv is None:
            solver = IterativeSolver(spd=True)
            A = P.A
            matmul = lambda x: solver(A, x)
            Ainv = LinearOperator(shape=A.shape, matvec=matmul, matmat=matmul, rmatvec=matmul, rmatmat=matmul, dtype=A.dtype)
        val = 1/onenormest(aslinearoperator(Ainv) @ aslinearoperator(P.M))
    if P.kind == 'normal':
        val = np.sqrt(val)
    return val


def _is_symmetric(A) -> bool | None:
    r"""Check whether ``A`` is symmetric. Returns ``None`` if this can not be decided."""
    if KRON_AVAILABLE:
        import kron
        if kron.iskron(A):
            layers = [A.getklayer(k) for k in range(A.kdim)]
            return True if all(_is_symmetric(L) is True for L in layers) else None
        if kron.iskronsum(A):
            return True if all(_is_symmetric(term) is True for term in A._data) else None
    if isinstance(A, np.ndarray) or sp.issparse(A):
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            return False
        if A.shape[0] == 0:
            return True
        return bool(abs(A - A.T).max() <= 1e-12 * abs(A).max())
    return None

def _detect_symmetry(B: AffineLinear) -> bool:
    r"""Check whether all terms of the affine decomposition ``B`` are symmetric. Warns if this can not be decided."""
    results = [_is_symmetric(Bq) for Bq in B.data]
    if all(r is True for r in results):
        return True
    if any(r is None for r in results) and not any(r is False for r in results):
        warn("Could not detect symmetry, using symmetric=False.", UserWarning)
    return False
