"""
Linear system solvers for the ulmRBM package.

Classes
-------
.. autosummary::
   :toctree: generated/

    Solver
    DirectSolver
    IterativeSolver

Wrapper Utilities
-----------------
.. autosummary::
   :toctree: generated/

    wrap_solver
"""

from __future__ import annotations

__all__ = [
    'Solver',
    'DirectSolver',
    'IterativeSolver',
    'wrap_solver',
]

import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Generic
from warnings import warn

import numpy as np
import scipy as sp
from scipy.linalg import eigh, lu_factor, lu_solve, solve_triangular
from scipy.sparse.linalg._interface import MatrixLinearOperator
from scipy.sparse.linalg import LinearOperator, aslinearoperator, cg, eigsh, gmres, lsmr, minres, onenormest, splu

from ulmRBM.core import Matrix, Vector, Mu, ParametricLinear, TrivialParametric, KRON_AVAILABLE, wrap_linear, _ensure_dense, _same_mu, _copy_mu


_Inverse = Callable[[Vector, bool, Vector | None], Vector]
r"""Type of the callable ``inv(b, transpose=False, x0=None)`` returned by `Solver.invert`."""


class Solver(ABC):
    r"""
    Abstract base class for linear system solvers.

    A solver is used via `invert`, which prepares a matrix once (e.g. by a factorization) and returns a callable solving systems with it. Solvers hold no state of their own and can be shared.

    Subclasses implement ``_invert``.
    """

    def invert(self, A: Matrix) -> _Inverse:
        r"""
        Prepare the matrix ``A`` for solving linear systems.

        Parameters
        ----------
        A
            Matrix of shape ``(m, n)``.

        Returns
        -------
        Callable ``inv(b, transpose=False, x0=None)``, returning the solution :math:`x` of :math:`Ax = b`, or of :math:`A^T x = b` if ``transpose``, the least-squares solution for overdetermined systems. Underdetermined systems are not supported, i.e. ``m >= n`` is required for the system and ``m <= n`` for the transposed one. ``b`` has a row for each row of the system, the optional initial guess ``x0`` (used by iterative solvers only) a row for each unknown; both are vectors or matrices with a column per right-hand side. The solution has the shape of ``x0`` if given, otherwise of ``b``. The callable can be used any number of times.
        """
        inverse = self._invert(A)
        m, n = A.shape

        def inv(b: Vector, transpose: bool = False, x0: Vector | None = None) -> Vector:
            if (m > n) if transpose else (m < n):
                raise ValueError("Underdetermined systems are not supported.")
            b = np.asarray(b)
            is_1d = (x0.ndim == 1) if x0 is not None else (b.ndim == 1)
            if b.ndim == 1: b = b.reshape(-1, 1)
            if x0 is not None and x0.ndim == 1: x0 = x0.reshape(-1, 1)
            x = inverse(b, transpose, x0)
            if x.ndim == 1: x = x.reshape(-1, 1)
            return x.reshape(-1) if is_1d else x
        return inv

    @abstractmethod
    def _invert(self, A: Matrix) -> _Inverse:
        r"""
        Prepare the matrix ``A`` for solving linear systems.

        Parameters
        ----------
        A
            Matrix of shape ``(m, n)``.

        Returns
        -------
        Callable ``inverse(b, transpose, x0)`` as in `invert`, but always with two-dimensional ``b`` and ``x0`` (or ``None``), returning a two-dimensional solution. It is only called for systems that are not underdetermined.
        """
        ...


def _assemble(A: Matrix) -> np.ndarray | sp.sparse.sparray:
    r"""
    Assemble implicitly stored matrices, with a warning.

    Parameters
    ----------
    A
        Matrix, also a Kronecker product or a `LinearOperator`.

    Returns
    -------
    ``A`` as dense or sparse array.
    """
    if KRON_AVAILABLE:
        import kron
        if kron.iskronrelated(A):
            warn("Efficiency warning: assembling implicitly stored Kronecker product", UserWarning)
            A = A.assemble()
    if isinstance(A, MatrixLinearOperator):
        A = A.A
    if isinstance(A, LinearOperator):
        A = _ensure_dense(A, "a direct solver")
    if not (isinstance(A, np.ndarray) or sp.sparse.issparse(A)):
        raise TypeError("Matrix A must be a NumPy array or SciPy sparse array.")
    return A


class DirectSolver(Solver):
    r"""
    Direct solver based on a factorization of the matrix.

    - sparse square matrices: LU factorization :func:`scipy.sparse.linalg.splu`, with the ordering ``'MMD_AT_PLUS_A'`` for matrices with a nearly symmetric pattern (as of finite elements) and threshold pivoting that prefers the diagonal,
    - dense square matrices: LU factorization :func:`scipy.linalg.lu_factor`,
    - rectangular matrices: QR factorization of the matrix or its transpose (whichever has more rows), giving the least-squares solution of the overdetermined system (sparse matrices are converted to dense ones).

    The factorization is used for the system and the transposed system. Implicitly given matrices (`LinearOperator`, Kronecker products) are assembled. A singular square matrix raises a :class:`numpy.linalg.LinAlgError`.
    """

    def __init__(self, pivot_threshold: float = 0.1):
        r"""

        Parameters
        ----------
        pivot_threshold
            Threshold of the sparse LU factorization: the diagonal entry is the pivot if its modulus is at least ``pivot_threshold`` times the largest one of its column, ``1`` is partial pivoting. Smaller values keep the ordering, e.g. of saddle point systems, at the risk of less stability.
        """
        self.pivot_threshold: float = pivot_threshold
        r"""Threshold of the sparse LU factorization."""

    def _invert(self, A: Matrix) -> _Inverse:
        A = _assemble(A)
        square = A.shape[0] == A.shape[1]

        if sp.sparse.issparse(A):
            if square:
                try:
                    lu = splu(sp.sparse.csc_array(A), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=self.pivot_threshold,
                              options=dict(SymmetricMode=self.pivot_threshold < 1))
                except RuntimeError as e:
                    raise np.linalg.LinAlgError(f"Singular matrix: {e}") from e
                return lambda b, transpose, x0: lu.solve(b, trans='T' if transpose else 'N')
            A = _ensure_dense(A, "a direct solver (no sparse factorization of rectangular matrices)")

        if square:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', sp.linalg.LinAlgWarning)
                lu, piv = lu_factor(A)
            if np.any(np.diag(lu) == 0):
                raise np.linalg.LinAlgError("Singular matrix.")
            return lambda b, transpose, x0: lu_solve((lu, piv), b, trans=1 if transpose else 0)

        # the overdetermined system is A x = b for a tall A and A^T x = b for a wide A
        Q, R = np.linalg.qr(A if A.shape[0] > A.shape[1] else A.T, mode='reduced')
        return lambda b, transpose, x0: solve_triangular(R, Q.T @ b, lower=False)


class IterativeSolver(Solver):
    """
    Iterative solver using scipy's iterative methods.

    Depending on the matrix type and the ``spd`` and ``symmetric`` flags, uses:

    - :func:`scipy.sparse.linalg.cg` for SPD square systems
    - :func:`scipy.sparse.linalg.minres` for symmetric square systems
    - :func:`scipy.sparse.linalg.gmres` for non-symmetric square systems
    - :func:`scipy.sparse.linalg.lsmr` for rectangular (overdetermined) systems

    Each right-hand side is solved on its own. If a method does not converge, a warning is issued and the last iterate is returned.
    """

    def __init__(self, spd: bool = False, symmetric: bool = False, rtol: float = None, atol: float = None,
                 btol: float = None, maxiter: int = None, damp: float = None, conlim: float = None,
                 restart: int = None, M: LinearOperator = None):
        r"""
        Optional arguments that are ``None`` use the defaults of SciPy.

        Parameters
        ----------
        spd
            Whether to use a solver for symmetric positive definite matrices.
            If ``True``, :func:`cg` is used, otherwise :func:`gmres`.
            If the system is not square, :func:`lsmr` is used regardless of this flag.
        symmetric
            Whether to use a solver for symmetric (possibly indefinite) matrices.
            If ``True`` and ``spd`` is ``False``, :func:`minres` is used instead of :func:`gmres`.
        rtol
            Optional, relative tolerance for CG, MINRES and GMRES.
        atol
            Optional, absolute tolerance for CG, GMRES, and LSMR.
        btol
            Optional, second tolerance for LSMR.
        maxiter
            Optional, maximum number of iterations.
        damp
            Optional, damping parameter for LSMR.
        conlim
            Optional, condition number limit for LSMR.
        restart
            Optional, number of iterations between restarts for GMRES.
        M
            Optional, preconditioner for CG, MINRES and GMRES (symmetric positive definite for CG and MINRES).
        """
        self.spd: bool = spd
        self.symmetric: bool = symmetric
        self.rtol: float | None = rtol
        self.atol: float | None = atol
        self.maxiter: int | None = maxiter
        self.M: LinearOperator | None = M
        self.btol: float | None = btol
        self.damp: float | None = damp
        self.conlim: float | None = conlim
        self.restart: int | None = restart

    def _options(self, *names: str) -> dict:
        r"""
        The options given by the user among ``names``.

        Parameters
        ----------
        names
            Names of the options (attributes) supported by the method.

        Returns
        -------
        Dictionary of the options that are not ``None``.
        """
        return {name: getattr(self, name) for name in names if getattr(self, name) is not None}

    def _invert(self, A: Matrix) -> _Inverse:
        square = A.shape[0] == A.shape[1]
        if (self.spd or self.symmetric) and not square:
            raise ValueError("A non-square matrix can not be symmetric.")

        if self.spd:
            def solve(A, b, x0, transpose):
                kwargs = self._options('rtol', 'atol', 'maxiter')
                if self.M is not None: kwargs['M'] = self.M.T if transpose else self.M
                x, info = cg(A, b, x0=x0, **kwargs)
                if info > 0: warn(f"CG did not converge after {info} iterations.", UserWarning)
                return x
        elif self.symmetric:
            def solve(A, b, x0, transpose):
                x, info = minres(A, b, x0=x0, **self._options('rtol', 'maxiter', 'M'))
                if info > 0: warn(f"MINRES did not converge after {info} iterations.", UserWarning)
                return x
        elif square:
            def solve(A, b, x0, transpose):
                kwargs = self._options('rtol', 'atol', 'maxiter', 'restart')
                if self.M is not None: kwargs['M'] = self.M.T if transpose else self.M
                x, info = gmres(A, b, x0=x0, **kwargs)
                if info > 0: warn(f"GMRES did not converge after {info} iterations.", UserWarning)
                return x
        else:
            def solve(A, b, x0, transpose):
                x, istop, itn, normr, normar = lsmr(A, b, x0=x0, **self._options('atol', 'btol', 'maxiter', 'damp', 'conlim'))[:5]
                if istop in (3, 6):
                    warn(f"LSMR stopped after {itn} iterations: the condition number of A exceeds conlim "
                         f"(norm(A^T (b - Ax)) = {normar:.2e}).", UserWarning)
                elif istop == 7:
                    warn(f"LSMR did not converge after {itn} iterations (norm(A^T (b - Ax)) = {normar:.2e}).", UserWarning)
                return x

        def inverse(b: np.ndarray, transpose: bool, x0: np.ndarray | None) -> np.ndarray:
            A_ = A.T if transpose else A
            x = np.empty((A_.shape[1], b.shape[1]))
            for i in range(b.shape[1]):
                x[:, i] = solve(A_, b[:, i], None if x0 is None else x0[:, i], transpose)
            return x
        return inverse


class _WrapCallableAsSolver(Solver):
    r"""
    Wrapper to use a callable ``func(A, b, x0) -> x`` as a `Solver`.

    The callable is first tried with all right-hand sides at once; if it fails, it is called for each right-hand side on its own, also for all later systems.
    """

    def __init__(self, func: Callable[[Matrix, Vector, Vector|None], Vector]):
        r"""

        Parameters
        ----------
        func
            Callable ``func(A, b, x0) -> x`` returning the solution of :math:`Ax = b` for the initial guess ``x0`` (may be ``None``).
        """
        self._func: Callable[[Matrix, Vector, Vector|None], Vector] = func
        self._needs1d: bool = False
        r"""Whether ``func`` only accepts single right-hand sides."""

    def _invert(self, A: Matrix) -> _Inverse:
        def inverse(b: np.ndarray, transpose: bool, x0: np.ndarray | None) -> np.ndarray:
            A_ = A.T if transpose else A
            if not self._needs1d:
                try:
                    return self._func(A_, b, x0)
                except Exception:
                    self._needs1d = True
            x = np.empty((A_.shape[1], b.shape[1]))
            for i in range(b.shape[1]):
                x[:, i] = self._func(A_, b[:, i], None if x0 is None else x0[:, i])
            return x
        return inverse


def wrap_solver(solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector]) -> Solver:
    """
    Wrap a callable as a Solver if necessary.

    Parameters
    ----------
    solver
        Either a :class:`Solver` instance or a callable with signature
        ``(A, b, x0) -> x``.

    Returns
    -------
    A :class:`Solver` instance.
    """
    if not isinstance(solver, Solver):
        solver = _WrapCallableAsSolver(solver)
    return solver


_ALL = object()
r"""Default of `_SolvableObject.discard_factorization`: all held factorizations (``None`` is a parameter value, `ulmRBM.core.NO_MU`)."""


class _SolvableObject(Generic[Mu]):
    r"""
    Base class for objects that solve linear systems with a (parametric) matrix :math:`A(\mu)` of shape ``(m, n)``, ``m >= n``, by `solve`.

    The prepared inverse (e.g. a factorization) of :math:`A(\mu)` is cached on two tracks:

    - lazily: the inverse at the last used :math:`\mu`, so that consecutive solves at the same :math:`\mu` reuse it,
    - on explicit request: inverses held by `factorize` until `discard_factorization`.

    For a parameter-independent matrix, one inverse serves all :math:`\mu`. Parameters are recognized by `ulmRBM.core._same_mu`; arrays are stored as copies, other parameter objects must not be changed in place.

    If no solver was set, the `default_solver` is used, with a warning on first use.
    """

    default_solver: Solver = DirectSolver()
    r"""Solver used if no solver was set."""

    _solvable_matrix: ParametricLinear[Mu, Matrix] | None
    r"""The matrix :math:`A(\mu)`, ``None`` if not (yet) given."""
    _solver: Solver | None
    r"""The solver, ``None`` if not set."""
    _last: tuple[Mu, _Inverse] | None
    r"""Parameter and inverse of the last solve."""
    _held: list[tuple[Mu, _Inverse]]
    r"""Parameters and inverses held by `factorize`."""
    _transposed: _SolvableObject[Mu] | None
    r"""Object whose matrix is the transpose of this matrix, used for all solves, see `_solve_via_transpose`."""

    def __init__(self, A: ParametricLinear[Mu, Matrix] | Matrix | None, solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector] | None = None):
        r"""

        Parameters
        ----------
        A
            The matrix :math:`A(\mu)` of shape ``(m, n)``, constant or parametric; ``None`` if not yet given.
        solver
            Optional, solver for the linear systems with :math:`A(\mu)`.
        """
        self._held = []
        self._last = None
        self._transposed = None
        self._solver = None
        self._set_matrix(A)
        self.set_solver(solver)

    def set_solver(self, solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector] | None):
        r"""
        Set the solver for the linear systems and discard all factorizations.

        Parameters
        ----------
        solver
            The solver, or ``None`` for the `default_solver` (with a warning on first use).
        """
        if self._transposed is not None:
            self._transposed.set_solver(solver)
            return
        self._solver = wrap_solver(solver) if solver is not None else None
        self._discard_all()

    def solve(self, mu: Mu, b: Vector, transpose: bool = False, x0: Vector | None = None) -> Vector:
        r"""
        Solve :math:`A(\mu) x = b`, or :math:`A(\mu)^T x = b` if ``transpose``.

        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.
        b
            Right-hand side(s) of shape ``(m,)`` or ``(m, k)``.
        transpose
            Whether to solve the transposed system; underdetermined systems are not supported, see `Solver.invert`.
        x0
            Optional, initial guess of shape ``(n,)`` or ``(n, k)`` for iterative solvers.

        Returns
        -------
        Solution :math:`x` (least-squares solution for overdetermined systems), of the shape of ``x0`` if given, otherwise of ``b``.
        """
        if self._transposed is not None:
            return self._transposed.solve(mu, b, not transpose, x0)
        inverse = self._lookup(mu)
        if inverse is None:
            inverse = self._new_inverse(mu)
            self._last = (_copy_mu(mu), inverse)
        return inverse(b, transpose, x0)

    def factorize(self, mu: Mu):
        r"""
        Hold the factorization of :math:`A(\mu)` until `discard_factorization`, e.g. to move its cost into the offline phase or to alternate between several :math:`\mu`.

        .. note::
            Whether a factorization is computed depends on the solver: an iterative solver holds the matrix instead. Call it nonetheless wherever a factorization would pay off.

        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.
        """
        if self._transposed is not None:
            self._transposed.factorize(mu)
            return
        if any(self._matches(other, mu) for other, _ in self._held):
            return
        if self._last is not None and self._matches(self._last[0], mu):
            self._held.append(self._last)
        else:
            inverse = self._new_inverse(mu)  # first, as setting the default solver discards all factorizations
            self._held.append((_copy_mu(mu), inverse))

    def discard_factorization(self, mu: Mu = _ALL, last: bool = False):
        r"""
        Release the factorization held by `factorize` for :math:`\mu`, or without ``mu`` all of them.

        Parameters
        ----------
        mu
            Optional, parameter value :math:`\mu`.
        last
            Whether to release also the factorization of the last solve (for :math:`\mu` if given).
        """
        if self._transposed is not None:
            self._transposed.discard_factorization(mu, last)
            return
        if last and self._last is not None and (mu is _ALL or self._matches(self._last[0], mu)):
            self._last = None
        if mu is _ALL:
            self._held = []
            return
        self._held = [(other, inverse) for other, inverse in self._held if not self._matches(other, mu)]

    def _matrix(self) -> ParametricLinear[Mu, Matrix] | None:
        r"""
        The matrix :math:`A(\mu)`.

        Returns
        -------
        The matrix, ``None`` if not given.
        """
        return self._solvable_matrix

    def _set_matrix(self, A: ParametricLinear[Mu, Matrix] | Matrix | None):
        r"""
        Replace the matrix :math:`A(\mu)` and discard all factorizations.

        Parameters
        ----------
        A
            The new matrix, ``None`` if not given.
        """
        self._solvable_matrix = wrap_linear(A) if A is not None else None
        self._discard_all()

    def _solve_via_transpose(self, other: _SolvableObject[Mu]):
        r"""
        Solve all systems by ``other``, whose matrix is the transpose of this matrix: :math:`A(\mu) x = b` is solved as the transposed system of ``other``. Both share solver and factorizations; `set_solver`, `factorize` and `discard_factorization` act on ``other``.

        Parameters
        ----------
        other
            Object with matrix :math:`A(\mu)^T`.
        """
        self._transposed = other
        self._discard_all()

    def _discard_all(self):
        r"""Discard the factorization of the last solve and all held factorizations."""
        self._last = None
        self._held = []

    def _matches(self, stored: Mu, mu: Mu) -> bool:
        r"""
        Whether an inverse stored for ``stored`` serves :math:`\mu`.

        Parameters
        ----------
        stored
            Stored parameter value.
        mu
            Requested parameter value :math:`\mu`.

        Returns
        -------
        ``True`` if the matrix is parameter-independent or both parameters are the same.
        """
        A = self._matrix()
        parametric = not isinstance(A, TrivialParametric) and getattr(A, 'is_parametric', True)
        return not parametric or _same_mu(stored, mu)

    def _lookup(self, mu: Mu) -> _Inverse | None:
        r"""
        The cached inverse at :math:`\mu`: first the one of the last solve, then the held ones.

        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.

        Returns
        -------
        The inverse, ``None`` if none is cached.
        """
        if self._last is not None and self._matches(self._last[0], mu):
            return self._last[1]
        for other, inverse in self._held:
            if self._matches(other, mu):
                return inverse
        return None

    def _new_inverse(self, mu: Mu) -> _Inverse:
        r"""
        Prepare the inverse of :math:`A(\mu)` with the solver.

        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.

        Returns
        -------
        The inverse, see `Solver.invert`.
        """
        A = self._matrix()
        if A is None:
            raise ValueError(f"{self.__class__.__name__} has no matrix to solve with.")
        if self._solver is None:
            warn(f"No solver specified; using default solver ({self.__class__.__name__}).", UserWarning)
            self.set_solver(self.default_solver)
        return self._solver.invert(A(mu))


def _eigenvalues(A: Matrix, M: Matrix, which: str, method: str, definiteness: str,
                 Ainv: Matrix | None = None, Minv: Matrix | None = None,
                 eigenvectors: bool = False, eigsh_options: dict | None = None
                 ) -> np.ndarray | tuple[np.ndarray, list[np.ndarray | None]]:
    r"""
    Extreme eigenvalues of the generalized eigenvalue problem :math:`A x = \lambda M x`, with :math:`A` symmetric and :math:`M` symmetric positive definite.
    
    Parameters
    ----------
    A
        Symmetric matrix of shape ``(n, n)``.
    M
        Symmetric positive definite matrix of shape ``(n, n)``.
    which
        The requested eigenvalues (names of `scipy.sparse.linalg.eigsh`): ``'LA'`` largest, ``'SA'`` smallest, ``'BE'`` smallest and largest, ``'LM'`` largest :math:`|\lambda|`, ``'SM'`` smallest :math:`|\lambda|`.
    method
        ``'direct'`` (dense `scipy.linalg.eigh`), ``'iterative'`` (`scipy.sparse.linalg.eigsh`) or ``'estimate'`` (bounds by `scipy.sparse.linalg.onenormest`).
    definiteness
        ``'definite'`` (:math:`\lambda > 0`), ``'semidefinite'`` (:math:`\lambda \geq 0`, invertibility unknown) or ``'indefinite'``.
    Ainv
        Optional, :math:`A^{-1}`, for the eigenvalues closest to zero.
    Minv
        :math:`M^{-1}`, required for ``'iterative'`` without shift and for ``'estimate'``.
    eigenvectors
        Whether to also return the eigenvectors, if available (see Returns).
    eigsh_options
        Optional, options for `scipy.sparse.linalg.eigsh`, e.g. a start vector ``v0``.
    
    Returns
    -------
    The eigenvalues :math:`\lambda` of shape ``(1,)``, ``(2,)`` for ``'BE'`` (smallest, largest). For ``eigenvectors``, also a list of the same length with an eigenvector of shape ``(n,)`` for each eigenvalue, ``None`` if not available, i.e.
    
    - for ``'estimate'``,
    - for an eigenvalue of a semidefinite ``A`` set to ``0`` (``'SA'``, ``'SM'`` and the lower end of ``'BE'`` for ``'iterative'`` without ``Ainv`` or if the shift-invert fails, see notes).
    
    .. note::
        Eigenvalues close to zero (``'SA'``, ``'SM'`` and the lower end of ``'BE'``) for ``'iterative'``:
        
        - with ``Ainv``, they are computed by shift-invert at zero; for ``'SA'`` of an indefinite ``A``, no shift is used,
        - without ``Ainv``, no shift is used; ``'SM'`` of an indefinite ``A`` then raises a ``ValueError``,
        - for a semidefinite ``A``, the smallest eigenvalue is computed by shift-invert only with ``Ainv``, and is ``0`` without ``Ainv`` or if this fails (exact for singular ``A``, only a lower bound for a definite ``A``),
        - ``'BE'`` is computed in one run only without shift and for a not semidefinite ``A``.
    
    .. note::
        ``'estimate'`` gives bounds in the valid direction, with :math:`\|M^{-1}A\|_1 \geq \max|\lambda|` and :math:`1/\|A^{-1}M\|_1 \leq \min|\lambda|`:
        
        - ``'LA'``, ``'LM'`` and the upper end of ``'BE'``: :math:`\|M^{-1}A\|_1`,
        - ``'SA'`` and the lower end of ``'BE'``: :math:`-\|M^{-1}A\|_1` for an indefinite ``A``, :math:`1/\|A^{-1}M\|_1` otherwise; for a semidefinite ``A``, ``0`` without ``Ainv`` or if this fails,
        - ``'SM'``: :math:`1/\|A^{-1}M\|_1`, for a semidefinite ``A`` as for ``'SA'``,
        - without ``Ainv`` (and not semidefinite), :math:`A^{-1}` is applied by an iterative solver with ``rtol=1e-4`` (CG, MINRES for an indefinite ``A``).
    """
    if which not in ('LA', 'SA', 'BE', 'LM', 'SM'):
        raise ValueError(f"Invalid value '{which}' for 'which'.")
    if method not in ('direct', 'iterative', 'estimate'):
        raise ValueError(f"Invalid value '{method}' for 'method'.")
    if definiteness not in ('definite', 'semidefinite', 'indefinite'):
        raise ValueError(f"Invalid value '{definiteness}' for 'definiteness'.")
    
    if method == 'estimate':
        vals, vecs = _eig_estimate(A, M, which, definiteness, Ainv, Minv)
    elif method == 'direct':
        vals, vecs = _eig_direct(A, M, which)
    else:
        vals, vecs = _eig_iterative(A, M, which, definiteness, Ainv, Minv, eigsh_options or {})
    vals = np.asarray(vals)
    return (vals, vecs) if eigenvectors else vals


def _eig_direct(A: Matrix, M: Matrix, which: str) -> tuple[list[float], list[np.ndarray]]:
    r"""
    Selected eigenpairs of :math:`A x = \lambda M x` by the dense solver, see `_eigenvalues`.
    
    Parameters
    ----------
    A, M, which
        See `_eigenvalues`.
    
    Returns
    -------
    The eigenvalues and eigenvectors.
    """
    dense = lambda X: _ensure_dense(X, "the direct eigenvalue solver", warn=False)  # the operands are built internally, e.g. B^T V^{-1} B
    vals, vecs = eigh(dense(A), dense(M))
    idx = {'LA': [-1], 'SA': [0], 'BE': [0, -1], 'LM': [np.argmax(np.abs(vals))], 'SM': [np.argmin(np.abs(vals))]}[which]
    return [vals[i] for i in idx], [vecs[:, i] for i in idx]


def _eig_iterative(A: Matrix, M: Matrix, which: str, definiteness: str, Ainv: Matrix | None, Minv: Matrix | None,
                   eigsh_options: dict) -> tuple[list[float], list[np.ndarray | None]]:
    r"""
    Selected eigenpairs of :math:`A x = \lambda M x` by `scipy.sparse.linalg.eigsh`, see `_eigenvalues`.
    
    Parameters
    ----------
    A, M, which, definiteness, Ainv, Minv, eigsh_options
        See `_eigenvalues`.
    
    Returns
    -------
    The eigenvalues and eigenvectors (``None`` if not computed).
    """
    def run(which: str, k: int = 1, shift: bool = False):
        opts = eigsh_options | dict(A=A, M=M, k=k, which=which)
        if shift:
            opts.update(sigma=0.0, OPinv=aslinearoperator(Ainv))
        else:
            if Minv is None:
                raise ValueError("Minv is required for iterative eigenvalue computations without shift.")
            opts.update(Minv=aslinearoperator(Minv))
        vals, vecs = eigsh(**opts)
        idx = np.argsort(vals)
        return list(vals[idx]), [vecs[:, i] for i in idx]
    
    def closest_to_zero(which: str):
        # which: 'SA' or 'SM'
        if definiteness == 'indefinite':
            if which == 'SA':
                return run('SA')
            if Ainv is None:
                raise ValueError("'SM' of an indefinite matrix requires Ainv.")
            return run('LM', shift=True)
        if Ainv is None:
            return ([0.0], [None]) if definiteness == 'semidefinite' else run('SA')
        if definiteness == 'semidefinite':
            try:
                return run('LA', shift=True)
            except Exception:
                return [0.0], [None]
        return run('LA', shift=True)
    
    if which in ('LA', 'LM'):
        return run(which)
    if which in ('SA', 'SM'):
        return closest_to_zero(which)
    if definiteness == 'semidefinite' or (definiteness == 'definite' and Ainv is not None):
        (lower, lower_vec), (upper, upper_vec) = closest_to_zero('SA'), run('LA')
        return lower + upper, lower_vec + upper_vec
    return run('BE', k=2)


def _eig_estimate(A: Matrix, M: Matrix, which: str, definiteness: str, Ainv: Matrix | None, Minv: Matrix | None) -> tuple[list[float], list[None]]:
    r"""
    Bounds of the selected eigenvalues of :math:`A x = \lambda M x` by `scipy.sparse.linalg.onenormest`, see `_eigenvalues`.
    
    Parameters
    ----------
    A, M, which, definiteness, Ainv, Minv
        See `_eigenvalues`.
    
    Returns
    -------
    The bounds, and ``None`` for each as no eigenvectors are computed.
    """
    if Minv is None:
        raise ValueError("Minv is required for estimates.")
    upper = lambda: onenormest(aslinearoperator(Minv) @ aslinearoperator(A))
    
    def lower_abs():
        inverse = Ainv
        if inverse is None:
            if definiteness == 'semidefinite':
                return 0.0
            solver = IterativeSolver(spd=definiteness == 'definite', symmetric=True, rtol=1e-4)
            inv = solver.invert(A)
            inverse = LinearOperator(A.shape, matvec=inv, matmat=inv, rmatvec=inv, rmatmat=inv, dtype=float)
        try:
            return 1 / onenormest(aslinearoperator(inverse) @ aslinearoperator(M))
        except Exception:
            if definiteness == 'semidefinite':
                return 0.0
            raise
    
    lower = lambda: -upper() if definiteness == 'indefinite' else lower_abs()
    match which:
        case 'LA' | 'LM': return [upper()], [None]
        case 'SA': return [lower()], [None]
        case 'SM': return [lower_abs()], [None]
        case 'BE': return [lower(), upper()], [None, None]
