"""
Evaluators for norms of affine expressions, e.g. the dual norm of the full-order residual of reduced-order models.
"""

from __future__ import annotations


__all__ = [
    'TimeSteppingResidualNormEvaluator',
    'FullTimeSteppingResidualNormEvaluator',
    'AffineTimeSteppingResidualNormEvaluator',
]

from abc import abstractmethod
from typing import Generic, TYPE_CHECKING

import numpy as np
from scipy.linalg import block_diag

from ulmRBM.core import NO_MU, Matrix, Mu, Vector
from ulmRBM.affine import AffineLinear
from ulmRBM.fom import TimeSteppingSolution
from ulmRBM.products import InnerProduct

if TYPE_CHECKING:
    from ulmRBM.rom import StationaryTimeSteppingGalerkinROM


class _NormEvaluator(Generic[Mu]):
    r"""
    Base class for evaluating norms of affine expressions
    
    .. math::
        \|g(\mu) - A(\mu) W x\|,
    
    with :math:`g` and :math:`A` affine in :math:`\mu`, a basis :math:`W` and coefficients :math:`x`, e.g. the dual norm :math:`\|f(\mu) - B(\mu) U_N u_N\|_{V'}` of the residual of a `ROM`.
    
    The evaluator is informed about all changes of the basis via :meth:`add_basis`, :meth:`rotate_basis` and :meth:`reset_basis`. They are only recorded and merged into a single extension of the basis followed by a single rotation. The (expensive) computations are done by :meth:`assemble`, which is called by the first evaluation after a change.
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
        self._ip = ip
        self._g = g
        self._A = A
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
        self._needs_reset = True
        self._new = []                      # columns to append to the basis
        self._rotation = np.zeros((0, 0))   # rotation to apply after appending the new columns
        self._needs_rotation = False
    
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
    
    def __call__(self, mu: Mu, x: Vector | None = None) -> float:
        r"""Evaluate :math:`\|g(\mu) - A(\mu) W x\|`, or :math:`\|g(\mu)\|` if ``x`` is ``None``."""
        self.assemble()
        return self._norm(mu, x)
    
    @abstractmethod
    def _reset_basis(self):
        ...
    
    @abstractmethod
    def _add_basis(self, basis: Vector):
        ...
    
    @abstractmethod
    def _rotate_basis(self, rotation: np.ndarray):
        ...
    
    @abstractmethod
    def _norm(self, mu: Mu, x: Vector | None) -> float:
        ...


class _FullNormEvaluator(_NormEvaluator[Mu]):
    r"""Evaluates the norm in the full dimension. Not online-efficient, but also applicable for parameter-dependent inner products."""
    
    online_efficient = False
    
    def _reset_basis(self):
        self._W = None
    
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
    
    _r: Vector
    r"""Riesz representatives of the affine terms :math:`g_q` and :math:`A_q w_j`, as columns."""
    
    _R: np.ndarray
    r"""Gram matrix of the affine terms."""
    
    def __init__(self, ip: InnerProduct[Mu], g: AffineLinear[Mu, Vector], A: AffineLinear[Mu, Matrix]):
        if ip.is_parametric:
            raise ValueError("The affine evaluation of norms only supports parameter-independent inner products.")
        super().__init__(ip, g, A)
        self._Qg = len(g)
        self._QA = len(A)
    
    def _reset_basis(self):
        self._r = self._ip.riesz(NO_MU, np.column_stack(self._g.data))
        self._R = self._ip.dual.inner(NO_MU, self._r)
    
    def _add_basis(self, basis: Vector):
        r_new = np.empty((self._r.shape[0], basis.shape[1], self._QA))
        for q, (_, Aq_basis) in enumerate(self._A @ basis):
            r_new[:,:,q] = self._ip.riesz(NO_MU, Aq_basis)
        r_new = r_new.reshape((r_new.shape[0], -1))
        
        R_old_new = self._ip.dual.inner(NO_MU, self._r, r_new)
        R_new_new = self._ip.dual.inner(NO_MU, r_new)
        
        self._r = np.hstack([self._r, r_new])
        self._R = np.block([[self._R,     R_old_new],
                            [R_old_new.T, R_new_new]])
    
    def _rotate_basis(self, rotation: np.ndarray):
        rotation = np.kron(rotation, np.eye(self._QA))
        Qg = self._Qg
        self._r[:,Qg:] = self._r[:,Qg:] @ rotation
        self._R[Qg:,:] = rotation.T @ self._R[Qg:,:]
        self._R[:,Qg:] = self._R[:,Qg:] @ rotation
    
    def _norm(self, mu: Mu, x: Vector | None) -> float:
        theta = np.array([theta(mu) for theta in self._g.theta]).reshape(-1)
        R = self._R[:self._Qg,:self._Qg]
        if x is not None:
            theta_A = np.array([theta(mu) for theta in self._A.theta])
            theta = np.concatenate((theta, np.outer(-x, theta_A).reshape(-1)))
            R = self._R
        return np.sqrt(abs(theta @ R @ theta))
    
    
    
    
class TimeSteppingResidualNormEvaluator(Generic[Mu]):
    r"""
    Base class for computing the dual norm of the full-order residual of a :class:`StationaryTimeSteppingGalerkinROM`.
    """
    
    online_efficient: bool
    r"""Whether the residual norm evaluator provides online-efficient computation of the dual norm of the residual."""
    
    rom: StationaryTimeSteppingGalerkinROM[Mu]
    r"""The reduced-order model for which the residual is evaluated."""
    
    def __init__(self, rom: StationaryTimeSteppingGalerkinROM[Mu]):
        self.rom = rom
        self._initialize()
        if rom.W_basis is not None: self.add_basis(rom.W_basis)
        
    def _initialize(self):
        r"""
        Setup the the norm evaluater.
        """
        pass
        
    def add_basis(self, basis: Vector):
        r"""
        Extend the reduced trial basis :math:`U_{\text{basis}}`.
        """
        pass
    
    def rotate_basis(self, rotation: np.ndarray):
        r"""
        Rotate the reduced trial basis :math:`U_{\text{basis}}`, i.e. replace :math:`U_{\text{basis}}` by :math:`U_{\text{basis}} \cdot \text{rotation}`.
        """
        pass
        
    @abstractmethod
    def dual_norm(self, mu: Mu, u: TimeSteppingSolution) -> float:
        r"""
        Compute the dual norm of the residual at parameter :math:`\mu` for the reduced solution :math:`u`.
        """
        ...
    
    @abstractmethod    
    def initial_error(self, mu: Mu, u: TimeSteppingSolution) -> float:
        r"""
        Compute the error of the initial value.
        """
        ...
    
    def __repr__(self):
        return f"<{self.__class__.__name__} for {repr(self.rom)}>"
    
    

class FullTimeSteppingResidualNormEvaluator(TimeSteppingResidualNormEvaluator[Mu]):
    """Default implementation that delegates all computations to the full-order model. This is not online-efficient.
    """
    
    online_efficient = False
    
    def dual_norm(self, mu: Mu, u: TimeSteppingSolution) -> float:
        u = self.rom.reconstruct(mu, u).u
        K = self.rom.fom.K
        LIu = self.rom.fom.LI.B(mu) @ u[:,1:K+1]
        LEu = self.rom.fom.LE.B(mu) @ u[:,0:K]
        b = self.rom.fom.b(mu)
        r = LEu + b - LIu
        return self.rom.fom.W.dual.norm(mu, r)
    
    def initial_error(self, mu: Mu, u: TimeSteppingSolution) -> float:
        u0 = self.rom.reconstruct(mu, u).u[:,0]
        return self.rom.fom.W.norm(mu, u0 - self.rom.fom.u0(mu))
        
        
    
    
class AffineTimeSteppingResidualNormEvaluator(TimeSteppingResidualNormEvaluator[Mu]):
    """Exploiting the affine structure of the full-order model for online-efficient residual norm evaluation. Only applicable for FOMs with parameter-independent test space inner product.
    """
    
    online_efficient = True
    
    def _initialize(self):
        pass
    
    def add_basis(self, basis: Vector):
        pass
    
    def rotate_basis(self, rotation: np.ndarray):
        pass
    
    def dual_norm(self, mu: Mu, u: TimeSteppingSolution) -> float:
        pass
    
    def initial_error(self, mu: Mu, u: TimeSteppingSolution) -> float:
        pass