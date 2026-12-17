"""
Parametric operators with associated trial and test spaces.
"""

from __future__ import annotations


__all__ = [
    'ParametricOperator',
    'ParametricGalerkinOperator',
]

from collections.abc import Callable
from typing import NamedTuple, override
from warnings import warn

import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh, LinearOperator, aslinearoperator, onenormest

from ulmRBM.core import (
    NO_MU, Mu, Matrix, ParametricLinear, Vector, wrap_scalar, KRON_AVAILABLE,
)
from ulmRBM.solver import IterativeSolver, Solver, _SolvableObject
from ulmRBM.affine import AffineLinear, wrap_affinelinear
from ulmRBM.products import InnerProduct



class ParametricOperator(_SolvableObject[Mu]):
    r"""
    Affine Petrov-Galerkin Operator :math:`B(\mu) : U \to V'`.
    
    For two spaces :math:`U` and :math:`V` of dimension :math:`n` and :math:`m` and (possibly parameter-dependent) inner products :math:`(\cdot, \cdot)_U` and :math:`(\cdot, \cdot)_V`, the operator :math:`B(\mu)` is matrix of shape :math:`(m, n)`, which is affine with respect to the parameter :math:`\mu`.
    
    Systems with :math:`B(\mu)` and :math:`B(\mu)^T` are solved by `solve`, reusing the factorization of the last :math:`\mu` and those held by `factorize`; the solver can be set later by `set_solver`.
    """
    
    shape: tuple[int, int]
    r"""``(m, n)``, shape of the operator matrix :math:`B(\mu)`."""
    
    U: InnerProduct[Mu]
    r"""Inner product :math:`(\cdot, \cdot)_U` on the trial space :math:`U`."""
    
    V: InnerProduct[Mu]
    r"""Inner product :math:`(\cdot, \cdot)_V` on the test space :math:`V`."""
        
    _stability_method: Callable[[Mu, ParametricOperator[Mu]],float] | str
    """Optional explicit function to compute the stability constant, bypassing the default eigenvalue-based computation."""

    _continuity_method: Callable[[Mu, ParametricOperator[Mu]],float] | str
    """Optional explicit function to compute the continuity constant, bypassing the default eigenvalue-based computation."""
    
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
    def B(self) -> AffineLinear[Mu, Matrix] | None:
        r"""Affine decomposition of the operator matrix :math:`B(\mu) = \sum_{q=1}^Q \theta_q^B(\mu) B_q`."""
        return self._matrix()
    
    
    def __init__(self,
                 B: AffineLinear[Mu, Matrix] | Matrix | None,
                 U: InnerProduct[Mu] | None,
                 V: InnerProduct[Mu] | None,
                 stability:  Callable[[Mu, ParametricOperator[Mu]], float] | float | str = None,
                 continuity: Callable[[Mu, ParametricOperator[Mu]], float] | float | str = None,
                 supremizer: Callable[[Vector, ParametricOperator[Mu]], ParametricLinear[Mu, Vector] | AffineLinear[Mu, Vector]] = None,
                 solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector] = None):
        r"""

        Parameters
        ----------
        B
            Affine decomposition of the operator matrix.
        U
            Inner product on the trial space.
        V
            Inner product on the test space.
        stability
            Optional, parameter how the stability constant is computed. Might take the values ``'iterative'`` (default), ``'direct'``, ``'estimate'``, a scalar number ``s`` or a custom callable with signature ``s,x = stability(mu, op)`` or ``s = stability(mu, op)``.  Defaults to ``'iterative'``.

            If set to ``'iterative'``, the stability constant is computed via the iterative solver `scipy.sparse.linalg.eigsh` (you might tweak its options by changing ``op._eigsh_options_stability``). If set to ``'direct'``, the stability constant is computed via the dense solver `scipy.linalg.eigh`. If set to ``'estimate'``, the stability  constant is estimated by the lower bound :math:`\sqrt{1/\|A^{-1}M\|_1}` using `scipy.sparse.linalg.onenormest`.

            Explanation to the values ``s`` and ``x``:
            Consider the generalized eigenvalue problem :math:`A x = \lambda M x`, with :math:`A := B(\mu)^T V(\mu)^{-1} B(\mu)` and :math:`M := U(\mu)`, with the operator matrix :math:`B(\mu)` and the inner product matrices :math:`U(\mu)` and :math:`V(\mu)` on trial and test space respectively. The stability constant is then given by squareroot of the smallest eigenvalue. Thus, ``s`` is :math:`\sqrt{\lambda_{\text{min}}}` and ``x`` the corresponding eigenvector.
        continuity
            Optional, see the description of the ``stability`` parameter, with the only difference, that the continuity constant is given by the squareroot of the largest eigenvalue instead of the smallest. Thus, if ``'estimate'`` is selected, the continuity constant is estimated by the upper bound :math:`\sqrt{\|M^{-1}A\|_1}`.  If ``'iterative'`` was selected, you might tweak the options of the underlying eigenvalue solver by changing ``op._eigsh_options_continuity``.
        supremizer
            Optional, custom function for the supremizing operator. If ``None``, a default implementation is used. See :meth:`supremizer`.
        solver
            Optional, solver for the linear systems with :math:`B(\mu)` and :math:`B(\mu)^T`, see `solve`.
        """
        
        _SolvableObject.__init__(self, None, solver)
        self.U = None
        self.V = None
        self._update(B, U, V)
        self._stability_method  = _wrap_constant_option(stability, 'stability')
        self._continuity_method = _wrap_constant_option(continuity, 'continuity')
        self._supremizer_func = supremizer
        self._eigsh_options_stability  = self._eigsh_options_stability.copy()
        self._eigsh_options_continuity = self._eigsh_options_continuity.copy()
        
    def _update(self, B: AffineLinear[Mu, Matrix] | Matrix | None = None, U: InnerProduct[Mu] | None = None, V: InnerProduct[Mu] | None = None):
        r"""
        Replace the operator matrix and the inner products; a new matrix discards all factorizations.
        
        Parameters
        ----------
        B
            Optional, new affine decomposition of the operator matrix, ``None`` to keep it.
        U
            Optional, new inner product on the trial space, ``None`` to keep it.
        V
            Optional, new inner product on the test space, ``None`` to keep it.
        """
        new_B = B if B is not None else self._solvable_matrix  # the stored matrix, without assembling it
        new_U = U if U is not None else self.U
        new_V = V if V is not None else self.V
        if new_B is not None and new_U is not None and new_B.shape[1] != new_U.shape[0]:
            raise ValueError("B and U must have compatible dimensions.")
        if new_B is not None and new_V is not None and new_B.shape[0] != new_V.shape[0]:
            raise ValueError("B and V must have compatible dimensions.")
        if B is not None:
            self._set_matrix(wrap_affinelinear(B).compress())
        if U is not None:
            self.U = U
        if V is not None:
            self.V = V
    
    def __repr__(self):
        shape = f"({self.shape[0]}"
        for s in self.shape[1:]: 
            if s is None: s = 0
            shape += f", {s}"
        shape += ")"
        return f"<{self.__class__.__name__} of shape {shape}>"
    
    
    def stability(self, mu: Mu, eigenvector: bool = False, v0: Vector = None) -> float:
        r"""
        Compute the stability constant at parameter value :math:`\mu`, i.e. the inf-sup constant
        
        .. math::
            \beta(\mu) = \inf_{u \in U} \sup_{v\in V} \frac{| \langle B(\mu) u, v \rangle_{V'\times V} |}{\|u\|_U \|v\|_V}.
        
        For Galerkin operators, see `ParametricGalerkinOperator.stability`.
        
        Parameters
        ----------
        mu
            Parameter value at which to compute the stability constant.
        eigenvector
            Whether to return the corresponding eigenvector of the underlying eigenvalue problem defining the stability constant.
        v0
            Optional, start vector for the iterative eigenvalue solver, e.g. the eigenvector of a nearby parameter. Ignored if a start vector is set in ``op._eigsh_options_stability`` or if the constant is not computed iteratively.
                
        Returns
        -------
        Stability constant :math:`\beta(\mu) > 0`.
        """
        options = _set_start_vector(self._eigsh_options_stability, v0)
        return self._constant(mu, eigenvector, 'stability', self._stability_method, options, largest=False)
        
    def continuity(self, mu: Mu, eigenvector: bool = False, v0: Vector = None) -> float:
        r"""
        Compute the continuity constant at parameter value :math:`\mu`.
        
        .. math::
            \gamma(\mu) = \sup_{u \in U} \sup_{v\in V} \frac{| \langle B(\mu) u, v \rangle_{V'\times V} |}{\|u\|_U \|v\|_V}
        
        The constant is equivalent to the operator norm of :math:`\|B(\mu)\|_{L(U,V')}`.
        
        Parameters
        ----------
        mu
            Parameter value at which to compute the continuity constant.
        eigenvector
            Whether to also return the corresponding eigenvector of the underlying eigenvalue problem defining the continuity constant.
        v0
            Optional, start vector for the iterative eigenvalue solver, e.g. the eigenvector of a nearby parameter. Ignored if a start vector is set in ``op._eigsh_options_continuity`` or if the constant is not computed iteratively.
                
        Returns
        -------
        Continuity constant :math:`\gamma(\mu) < \infty`.
        """
        options = _set_start_vector(self._eigsh_options_continuity, v0)
        return self._constant(mu, eigenvector, 'continuity', self._continuity_method, options, largest=True)
    
    def _constant(self, mu: Mu, eigenvector: bool, constant: str, method, eigsh_options: dict, largest: bool):
        r"""
        Evaluate a constant, given by the smallest or largest eigenvalue of its eigenvalue problem.
        
        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.
        eigenvector
            Whether to also return the eigenvector.
        constant
            ``'stability'`` or ``'continuity'``.
        method
            How to compute the constant, see the ``stability`` argument of `__init__`.
        eigsh_options
            Options for `scipy.sparse.linalg.eigsh`.
        largest
            Whether the constant is given by the largest (``True``) or smallest (``False``) eigenvalue.
        
        Returns
        -------
        The constant, and the eigenvector if ``eigenvector`` is ``True``.
        """
        if isinstance(method, str):
            P = self._get_eigenvalue_problem(mu, constant)
            if method == 'estimate':
                if eigenvector:
                    warn(f"{constant.capitalize()} estimation does not provide an eigenvector, but 'eigenvector=True' was requested. Using default iterative implementation.")
                    val, vec = _eig_sparse(P, largest, eigsh_options)
                else:
                    val = _eig_estimate(P, largest)
            elif method == 'direct':
                val, vec = _eig_dense(P, largest)
            else:
                val, vec = _eig_sparse(P, largest, eigsh_options)
        
        else:
            val_vec = method(mu, self)
            try:
                val, vec = val_vec
            except:
                val = val_vec
                if eigenvector:
                    warn(f"Provided {constant} function does not return an eigenvector, but 'eigenvector=True' was requested. Using default iterative implementation.")
                    val, vec = _eig_sparse(self._get_eigenvalue_problem(mu, constant), largest, eigsh_options)

        if eigenvector:
            return val, vec
        else:
            return val
    
    def _get_eigenvalue_problem(self, mu: Mu, constant: str) -> _EigenProblem:
        r"""Eigenvalue problem defining ``constant`` (smallest eigenvalue for the stability, largest for the continuity constant): :math:`B(\mu)^T V(\mu)^{-1} B(\mu) x = \lambda U(\mu) x`.
        
        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.
        constant
            ``'stability'`` or ``'continuity'``.
        
        Returns
        -------
        The eigenvalue problem.
        """
        A = self._natural_norm()
        square = self.B.shape[0] == self.B.shape[1]  # for rectangular B, the dual of the natural norm needs underdetermined solves
        return _EigenProblem(A(mu), self.U(mu), A.dual(mu) if square else None, self.U.dual(mu), 'normal')
    
    def _natural_norm(self) -> InnerProduct[Mu]:
        r"""
        The natural norm of the operator on the trial space, given by the inner product
        
        .. math::
            (u, v)_{\mu} = (B(\mu) u, B(\mu) v)_{V'}, \quad \text{i.e. the matrix } B(\mu)^T V(\mu)^{-1} B(\mu).
        
        Its dual (only for square :math:`B(\mu)`) has the matrix :math:`B(\mu)^{-1} V(\mu) B(\mu)^{-T}`, i.e. :math:`\|f\|_{\mu,*} = \|B(\mu)^{-T} f\|_V`, with the systems solved by `solve`.
        
        Returns
        -------
        The inner product, parametric if :math:`B` or :math:`V` is.
        """
        return _NaturalNorm(self)
    
    def supremizer(self, u: Vector) -> ParametricLinear[Mu, Vector] | AffineLinear[Mu, Vector]:
        r"""
        Application of the supremizing operator to given vector(s).
        
        The supremizing operator :math:`S(\mu): U \to V` is the unique isomorphic operator given by
        :math:`S(\mu) := R_V^{-1} B(\mu)` where :math:`R_V : V \to V'` is the Riesz map of :math:`V`.
        This function returns for given :math:`u` the result :math:`S(\mu) u` as a function in :math:`\mu`.
        
        If a custom supremizer function was provided during initialization, it is used. Otherwise, the supremizer is constructed from the system matrix and test space inner product. Thereby, if the test space inner product is parameter-independent, the supremizer :math:`S(\mu)` is affine with respect to :math:`\mu` and the result is an `AffineLinear`. Otherweise, a parameter-dependend function with no additional structure is returned.
        
        Parameters
        ----------
        u
            Trial vector(s) :math:`(N,)` or :math:`(N, k)` to which the supremizer is applied.

        Returns
        -------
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
    
    By default, the stability constant is the inf-sup constant :math:`\beta(\mu)`, as for :class:`ParametricOperator`. The flag ``coercive`` may only be set for coercive operators and switches to the coercivity constant

    .. math::
        \alpha(\mu) = \inf_{u \in U} \frac{\langle B(\mu) u, u \rangle_{U'\times U}}{\|u\|_U^2} \leq \beta(\mu),

    i.e. all stability-based error bounds and estimators become coercivity-based: often faster, but less sharp for non-symmetric operators (for symmetric ones, :math:`\alpha = \beta`). Not setting the flag for a coercive operator is legitimate and keeps the sharper inf-sup based bounds.
    """
    
    _coercive: bool = False
    _symmetric: bool = False
    
    @property
    @override
    def V(self) -> InnerProduct[Mu]:
        return self.U
    @V.setter
    def V(self, value: InnerProduct[Mu] | None):
        if value not in (self.U, None):
            raise AttributeError("Cannot set V to something else the U for Galerkin models, as U=V.")
    
    @property
    def coercive(self) -> bool:
        r"""Whether the stability constant is the coercivity constant (see `ParametricGalerkinOperator`)."""
        return self._coercive
    
    @property
    def symmetric(self) -> bool:
        r"""Whether the operator is symmetric, i.e. :math:`B(\mu) = B(\mu)^T`."""
        return self._symmetric
    
    def __init__(self,
                 B: AffineLinear[Mu, Matrix] | Matrix,
                 U: InnerProduct[Mu],
                 coercive: bool = False,
                 symmetric: bool | None = None,
                 stability:  Callable[[Mu, ParametricGalerkinOperator[Mu]], float] | float | str = None,
                 continuity: Callable[[Mu, ParametricGalerkinOperator[Mu]], float] | float | str = None,
                 supremizer: Callable[[Vector, ParametricGalerkinOperator[Mu]], ParametricLinear[Mu, Vector] | AffineLinear[Mu, Vector]] = None,
                 solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector] = None):
        r"""

        Parameters
        ----------
        B
            Affine decomposition of the operator matrix.
        U
            Inner product on the trial space.
        coercive
            Only for coercive operators: use the coercivity instead of the inf-sup constant as stability constant (see `ParametricGalerkinOperator`). Defaults to ``False``.
        symmetric
            Optional, whether the operator is symmetric. If ``None``, this is detected once from the affine terms of ``B`` (falls back to ``False`` with a warning for matrix-free terms).
        stability
            Optional, parameter how the stability constant is computed. Might take the values ``'iterative'`` (default), ``'direct'``, ``'estimate'``, a scalar number ``s`` or a custom callable with signature ``s,x = stability(mu, op)`` or ``s = stability(mu, op)``. Defaults to ``'iterative'``.

            If set to ``'iterative'``, the stability constant is computed via the iterative solver `scipy.sparse.linalg.eigsh` (you might tweak its options by changing ``op._eigsh_options_stability``). If set to ``'direct'``, the stability constant is computed via the dense solver `scipy.linalg.eigh`. If set to ``'estimate'``, the stability constant is estimated by the lower bound :math:`1/\|A^{-1}M\|_1` (with square root in the non-symmetric, non-coercive case) using `scipy.sparse.linalg.onenormest`.

            Explanation to the values ``s`` and ``x``:
            Consider the generalized eigenvalue problem :math:`A x = \lambda M x` with :math:`M := U(\mu)`. If ``coercive``, :math:`A := 0.5 (B(\mu)^T + B(\mu))` and ``s`` is :math:`\lambda_{\text{min}}`. Otherwise, if ``symmetric``, :math:`A := B(\mu)` and ``s`` is the smallest :math:`|\lambda|`, else :math:`A := B(\mu)^T U(\mu)^{-1} B(\mu)` and ``s`` is :math:`\sqrt{\lambda_{\text{min}}}` (see `ParametricOperator`). In all cases, ``x`` is the corresponding eigenvector.
        continuity
            Optional, see the description of the ``stability`` parameter, with the difference, that the continuity constant :math:`\|B(\mu)\|` is given by the largest (absolute) eigenvalue instead of the smallest, and ``coercive`` is ignored. If ``'estimate'`` is selected, the continuity constant is estimated by the upper bound :math:`\|AM^{-1}\|_1` (with square root in the non-symmetric case).  If ``'iterative'`` was selected, you might tweak the options of the underlying eigenvalue solver by changing ``op._eigsh_options_continuity``.
        supremizer
            Optional, custom function for the supremizing operator. If ``None``, a default implementation is used. See :meth:`supremizer`. For Galerkin models, the supremizer is normally not needed.
        solver
            Optional, solver for the linear systems with :math:`B(\mu)` and :math:`B(\mu)^T`, see `ParametricOperator`.
        """
        super().__init__(B, U, U, stability, continuity, supremizer, solver)
        self._coercive = bool(coercive)
        self._symmetric = _detect_symmetry(self.B) if symmetric is None else bool(symmetric)
    
    @override
    def _update(self, B: AffineLinear[Mu, Matrix] | Matrix | None = None, U: InnerProduct[Mu] | None = None, V: InnerProduct[Mu] | None = None):
        super()._update(B, U, U)  # the test space is the trial space
    
    def _flags(self) -> dict:
        r"""
        Keyword arguments to create a Galerkin operator with the same flags (e.g. for :math:`B(\mu)^T`).
        
        Returns
        -------
        Dictionary with ``coercive`` and ``symmetric``.
        """
        return dict(coercive=self.coercive, symmetric=self.symmetric)
    
    @override
    def _constant(self, mu: Mu, eigenvector: bool, constant: str, method, eigsh_options: dict, largest: bool):
        result = super()._constant(mu, eigenvector, constant, method, eigsh_options, largest)
        if self.coercive and constant == 'stability' and (result[0] if eigenvector else result) <= 0:
            warn("Operator is flagged as coercive, but its coercivity constant is not positive.", UserWarning)
        return result
    
    @override
    def _get_eigenvalue_problem(self, mu: Mu, constant: str) -> _EigenProblem:
        r"""
        Eigenvalue problem defining ``constant``, depending on the flags:
        
        - stability constant of ``coercive`` operators (coercivity constant): :math:`\frac12 (B(\mu)^T + B(\mu)) x = \lambda U(\mu) x`,
        - other constants of ``symmetric`` operators: :math:`B(\mu) x = \lambda U(\mu) x` (smallest/largest :math:`|\lambda|`),
        - otherwise: see `ParametricOperator`.
        
        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.
        constant
            ``'stability'`` or ``'continuity'``.
        
        Returns
        -------
        The eigenvalue problem.
        """
        B = self.B(mu)
        if constant == 'stability' and self.coercive:
            A = B if self.symmetric else 0.5 * (B.T + B)
            return _EigenProblem(A, self.U(mu), None, self.U.dual(mu), 'coercive')
        if self.symmetric:
            solve   = lambda x: self.solve(mu, x)
            solve_T = lambda x: self.solve(mu, x, transpose=True)
            Binv = LinearOperator(shape=B.shape, matvec=solve, matmat=solve, rmatvec=solve_T, rmatmat=solve_T, dtype=float)
            return _EigenProblem(B, self.U(mu), Binv, self.U.dual(mu), 'symmetric')
        return super()._get_eigenvalue_problem(mu, constant)


class _NaturalNorm(InnerProduct[Mu]):
    r"""Natural norm of a `ParametricOperator`, see `ParametricOperator._natural_norm`."""
    
    def __init__(self, op: ParametricOperator[Mu]):
        r"""

        Parameters
        ----------
        op
            The operator :math:`B(\mu)`.
        """
        super().__init__((op.B.shape[1], op.B.shape[1]), op.B.is_parametric or op.V.is_parametric)
        self._op: ParametricOperator[Mu] = op
        r"""The operator :math:`B(\mu)`."""
    
    def riesz(self, mu: Mu, u: Vector) -> Vector:
        B = self._op.B(mu)
        return B.T @ self._op.V.dual.riesz(mu, B @ u)
    
    def inner(self, mu: Mu, u: Vector, v: Vector = None) -> np.ndarray | float:
        B = self._op.B(mu)
        if v is None:
            return self._op.V.dual.inner(mu, B @ u)
        return self._op.V.dual.inner(mu, B @ u, B @ v)
    
    def _get_inverse(self) -> _InverseNaturalNorm[Mu]:
        return _InverseNaturalNorm(self)


class _InverseNaturalNorm(InnerProduct[Mu]):
    r"""Dual of the natural norm of a `ParametricOperator`, with matrix :math:`B(\mu)^{-1} V(\mu) B(\mu)^{-T}`, see `ParametricOperator._natural_norm`."""
    
    def __init__(self, norm: _NaturalNorm[Mu]):
        r"""

        Parameters
        ----------
        norm
            The natural norm to invert.
        """
        super().__init__(norm.shape, norm.is_parametric)
        self._op: ParametricOperator[Mu] = norm._op
        r"""The operator :math:`B(\mu)`."""
    
    def riesz(self, mu: Mu, u: Vector) -> Vector:
        V = self._op.V.dual.dual
        return self._op.solve(mu, V.riesz(mu, self._op.solve(mu, u, transpose=True)))
    
    def inner(self, mu: Mu, u: Vector, v: Vector = None) -> np.ndarray | float:
        V = self._op.V.dual.dual
        Binv_u = self._op.solve(mu, u, transpose=True)
        if v is None:
            return V.inner(mu, Binv_u)
        return V.inner(mu, Binv_u, self._op.solve(mu, v, transpose=True))


def _wrap_constant_option(option, name: str):
    r"""
    Validate and wrap the ``stability`` or ``continuity`` argument of a `ParametricOperator`.
    
    Parameters
    ----------
    option
        The argument, ``None`` for ``'iterative'``.
    name
        ``'stability'`` or ``'continuity'``, for the error message.
    
    Returns
    -------
    The method name, or the constant wrapped as a parametric object.
    """
    if option is None:
        return 'iterative'
    if isinstance(option, str):
        if option not in ['direct', 'iterative', 'estimate']:
            raise ValueError(f"Invalid value for '{name}' parameter. Expected 'direct', 'iterative', 'estimate' or a callable.")
        return option
    return wrap_scalar(option)


def _set_start_vector(eigsh_options: dict, v0: Vector | None) -> dict:
    r"""
    Add a start vector to the options of the iterative eigenvalue solver, unless they already contain one.
    
    Parameters
    ----------
    eigsh_options
        Options for `scipy.sparse.linalg.eigsh`.
    v0
        Optional, start vector.
    
    Returns
    -------
    The options with the start vector.
    """
    if v0 is None or eigsh_options.get('v0') is not None:
        return eigsh_options
    return eigsh_options | {'v0': v0}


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
    r"""
    Check whether a matrix is symmetric.
    
    Parameters
    ----------
    A
        Matrix, dense, sparse or a Kronecker product.
    
    Returns
    -------
    Whether ``A`` is symmetric, ``None`` if this can not be decided.
    """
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
    r"""
    Check whether all terms of an affine decomposition are symmetric. Warns if this can not be decided.
    
    Parameters
    ----------
    B
        The affine decomposition.
    
    Returns
    -------
    ``True`` if all terms are symmetric.
    """
    results = [_is_symmetric(Bq) for Bq in B.data]
    if all(r is True for r in results):
        return True
    if any(r is None for r in results) and not any(r is False for r in results):
        warn("Could not detect symmetry, using symmetric=False.", UserWarning)
    return False
