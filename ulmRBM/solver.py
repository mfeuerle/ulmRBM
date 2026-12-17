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

import numpy as np
import scipy as sp
from scipy.sparse.linalg import LinearOperator, cg, gmres, lsmr

from abc import ABC, abstractmethod
from collections.abc import Callable
from warnings import warn

from ulmRBM.core import Matrix, Vector, KRON_AVAILABLE


# Probably should any mechanism to check for convergence, right now you wont get informed at all


class Solver(ABC):
    """Abstract base class for linear system solvers."""
    
    @abstractmethod
    def __call__(self, A: Matrix, b: Vector, x0: Vector = None, transpose: bool = False) -> Vector:
        r"""
        Solve the linear system ``A x = b`` (or ``A.T x = b`` if ``transpose``).
        
        Parameters
        ----------
        A
            Matrix of shape ``(m, n)``, ``m >= n``.
        b
            Vector of shape ``(m,)`` or ``(m, k)``.
        x0
            Optional, initial guess of shape ``(n,)`` or ``(n, k)`` for iterative solvers. Ignored by direct solvers.
        transpose
            If ``True``, solve the transposed system ``A.T x = b`` instead (``A`` has to be square). Solvers that store a factorization of ``A`` reuse it for the transposed system.
        
        Returns
        -------
        Solution or linear system / least-squares approximation of ``Ax = b`` as ``(n,)`` or ``(n,k)`` vector (depending on the shape of ``x0`` if given, otherwise on the shape of ``b``).
        """
        pass


class _WrapCallableAsSolver(Solver):
    """Wrapper to use a callable as a Solver."""
    
    def __init__(self, func: Callable[[Matrix, Vector, Vector|None], Vector], needs1d: bool = False):
        self._func = func
        self._needs1d = needs1d

    def __call__(self, A: Matrix, b: Vector, x0: Vector = None, transpose: bool = False) -> Vector:
        if transpose: A = A.T
        if A.shape[0] < A.shape[1]:
            raise ValueError("Underdetermined systems are not supported.")
        
        # Preserve original shape (x0, priority over b)
        if x0 is not None:
            is_1d = x0.ndim == 1
            if x0.ndim == 1: x0 = x0.reshape(-1, 1)
        else:
            is_1d = b.ndim == 1
            
        if b.ndim == 1: b = b.reshape(-1, 1)
        
        if not self._needs1d:
            try:
                x = self._func(A, b, x0)
            except Exception:
                self._needs1d = True
                
        if self._needs1d:        
            x = np.empty((A.shape[1], b.shape[1]))
            for i in range(b.shape[1]):
                x0_i = x0[:, i].reshape(-1) if x0 is not None else None
                x[:, i] = self._func(A, b[:, i].reshape(-1), x0_i)
                
        if x.ndim == 1: x = x.reshape(-1, 1)
        
        return x.reshape(-1) if is_1d else x


class DirectSolver(Solver):
    """
    Direct solver using numpy/scipy linear algebra routines.
    
    For square systems, uses :func:`numpy.linalg.solve` (dense) or 
    :func:`scipy.sparse.linalg.spsolve` (sparse).
    
    For overdetermined systems, uses :func:`numpy.linalg.lstsq` for dense and sparse, as there is no direct sparse least-squares solver.
    
    If ``factorize`` is ``True``, the last matrix ``A`` is factorized (:func:`scipy.sparse.linalg.splu` for sparse, QR for dense matrices) and the factorization is reused as long as the solver is called with the same object ``A``, also for the transposed system.
    """
    
    _A = None
    _solveA = None
    
    def __init__(self, factorize: bool = False):
        self.factorize = factorize
    
    def __call__(self, A: np.ndarray | sp.sparse.sparray, b: Vector, x0: Vector = None, transpose: bool = False) -> Vector:
        if self.factorize:
            if self._A is not A:
                self._factorize(A)
            # wrap it to handle the shape of x0 consistently with the other solvers
            return _WrapCallableAsSolver(lambda A_, b_, x0_: self._solveA(b_, transpose))(A, b, x0, transpose)
        
        A = self._assemble(A)
        if transpose: A = A.T
        
        if sp.sparse.issparse(A):
            A = A.tocsc()
            if A.shape[0] == A.shape[1]:
                if sp.sparse.issparse(b): b = b.tocsc()
                solver = lambda A, b, x0: sp.sparse.linalg.spsolve(A, b)
            else:
                from warnings import warn
                warn("no direct least-squares solver for sparse matrices; converting to dense", sp.sparse.SparseEfficiencyWarning)
                A = A.toarray()
                solver = lambda A, b, x0: np.linalg.lstsq(A, b, rcond=None)[0]
        elif isinstance(A, np.ndarray):
            if A.shape[0] == A.shape[1]:
                solver = lambda A, b, x0: np.linalg.solve(A, b)
            else:
                solver = lambda A, b, x0: np.linalg.lstsq(A, b, rcond=None)[0]
        else:
            raise TypeError("Matrix A must be a NumPy array or SciPy sparse array.")
        
        return _WrapCallableAsSolver(solver)(A, b, x0)  # mostly wrap it to handle multiple rhs correctly
    
    @staticmethod
    def _assemble(A):
        if KRON_AVAILABLE:
            import kron
            if kron.iskronrelated(A):
                from warnings import warn
                warn("Efficiency warning: assembling implicitly stored Kronecker product", UserWarning)
                A = A.assemble()
                
        if isinstance(A, LinearOperator):
            from warnings import warn
            warn("Efficiency warning: assembling implicitly defined LinearOperator", UserWarning)
            A = A @ np.eye(A.shape[1])
        return A
    
    def _factorize(self, A):
        r"""
        Factorize ``A`` and store ``self._solveA(b, transpose)``.
        
        Parameters
        ----------
        A
            Matrix to factorize.
        """
        self._A = A
        A = self._assemble(A)
        if not (isinstance(A, np.ndarray) or sp.sparse.issparse(A)):
            raise TypeError("Matrix A must be a NumPy array or SciPy sparse array.")
        
        if sp.sparse.issparse(A):
            if A.shape[0] != A.shape[1]:
                from warnings import warn
                warn("no sparse factorization for rectangular matrices; converting to dense", sp.sparse.SparseEfficiencyWarning)
                A = A.toarray()
            else:
                lu = sp.sparse.linalg.splu(A.tocsc())
                self._solveA = lambda b, transpose=False: lu.solve(np.asarray(b), trans='T' if transpose else 'N')
                return
            
        Q, R = np.linalg.qr(A, mode='reduced')
        def solveA(b, transpose=False):
            if transpose:  # A.T x = R.T Q.T x = b, only for square A
                return Q @ sp.linalg.solve_triangular(R, b, trans='T', lower=False)
            return sp.linalg.solve_triangular(R, Q.T @ b, lower=False)
        self._solveA = solveA


class IterativeSolver(Solver):
    """
    Iterative solver using scipy's iterative methods.
    
    Depending on the matrix type and ``spd`` flag, uses:
    
    - :func:`scipy.sparse.linalg.cg` for SPD square systems
    - :func:`scipy.sparse.linalg.gmres` for non-SPD square systems
    - :func:`scipy.sparse.linalg.lsmr` for rectangular (overdetermined) systems
    """
    
    def __init__(self, spd: bool = False, rtol: float = None, atol: float = None, 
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
        rtol
            Optional, relative tolerance for CG and GMRES.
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
            Optional, preconditioner for CG and GMRES.
        """
        self.spd = spd
        self.rtol = rtol
        self.atol = atol
        self.maxiter = maxiter
        self.M = M
        self.btol = btol
        self.damp = damp
        self.conlim = conlim
        self.restart = restart
        
    def __call__(self, A: Matrix, b: Vector, x0: Vector = None, transpose: bool = False) -> Vector:
        if transpose: A = A.T
        
        kwargs = {}
        if self.maxiter is not None:kwargs['maxiter'] = self.maxiter
        if self.atol is not None:   kwargs['atol']    = self.atol
        
        if self.spd:
            if A.shape[0] != A.shape[1]:
                raise ValueError("SPD solver can only be used for square matrices.")
            if self.rtol is not None:   kwargs['rtol']    = self.rtol
            if self.M is not None:      kwargs['M']       = self.M.T if transpose else self.M
            def solver(A, b, x0):
                    x, info = cg(A, b, x0=x0, **kwargs)
                    if info > 0: warn(f"CG did not converge after {info} iterations.", UserWarning)
                    return x
        else:
            if A.shape[0] != A.shape[1]:
                if self.btol is not None:   kwargs['btol']    = self.btol
                if self.damp is not None:   kwargs['damp']    = self.damp
                if self.conlim is not None: kwargs['conlim']  = self.conlim
                def solver(A, b, x0):
                    x, info = lsmr(A, b, x0=x0, **kwargs)[:2]  # lsmr info is wild
                    return x
            else:
                if self.rtol is not None:   kwargs['rtol']    = self.rtol
                if self.restart is not None:kwargs['restart'] = self.restart
                if self.M is not None:      kwargs['M']       = self.M.T if transpose else self.M
                def solver(A, b, x0):
                    x, info = gmres(A, b, x0=x0, **kwargs)
                    if info > 0: warn(f"GMRES did not converge after {info} iterations.", UserWarning)
                    return x
        
        solver = _WrapCallableAsSolver(solver, needs1d=True)  # mostly wrap it to handle multiple rhs correctly
        return solver(A, b, x0)


def wrap_solver(solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector]) -> Solver:
    """
    Wrap a callable as a Solver if necessary.
    
    Parameters
    ----------
    solver
        Either a :class:`Solver` instance or a callable with signature
        ``(A, b, x0=None) -> x``.
    
    Returns
    -------
    A :class:`Solver` instance.
    """
    if not isinstance(solver, Solver):
        solver = _WrapCallableAsSolver(solver)
    return solver
