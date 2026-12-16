r"""
Interfaces of error estimators for reduced-order models.
"""

from __future__ import annotations

__all__ = [
    'ErrorEstimator',
    'EfficientErrorEstimator',
    'StateEstimator',
    'OutputEstimator',
    'PrimalDualOutputEstimator',
    'TimeSteppingStateEstimator',
]

from abc import abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from ulmRBM.core import Mu, Vector
from ulmRBM.fom import TimeSteppingSolution

from .._enrichable import _Enrichable

if TYPE_CHECKING:
    from ulmRBM.rom import ROM


class ErrorEstimator(_Enrichable[Mu]):
    r"""
    Base class for a-posteriori estimators of the error between a reduced-order model and its full-order model.
    
    An estimator provides a guaranteed upper bound :math:`\Delta(\mu)` of the absolute error by its method ``upper_bound``, whose arguments depend on the kind of error, see `StateEstimator`, `OutputEstimator` and `PrimalDualOutputEstimator`.
    
    An estimator belongs to exactly one reduced-order model: it is linked to the model it is passed to, see `ROM`, or by ``estimator.rom = rom``. Several estimators can belong to the same model.
    
    :meth:`enrich` enriches the estimator with an offline sample to increase its accuracy; samples already used are skipped. Subclasses implement it in ``_enrich``.
    """
    
    _rom: ROM[Mu] | None = None
    
    @property
    def rom(self) -> ROM[Mu]:
        r"""The reduced-order model whose error is estimated. It can be set only once."""
        if self._rom is None:
            raise ValueError(f"{self.__class__.__name__} belongs to no reduced-order model. Pass it to the constructor of the model or set its 'rom'.")
        return self._rom
    @rom.setter
    def rom(self, rom: ROM[Mu]):
        if rom is self._rom:
            return
        if self._rom is not None:
            raise ValueError(f"{self.__class__.__name__} already belongs to another reduced-order model. Use a separate estimator for each model.")
        self._link_rom(rom)
        self._rom: ROM[Mu] = rom
    
    def _link_rom(self, rom: ROM[Mu]):
        r"""Optional method, called once when the estimator is linked to ``rom``: checks whether the estimator can be used for ``rom`` and sets up what it needs from it, e.g. lets data follow the basis of ``rom``."""
        pass


class _ResidualEstimator(ErrorEstimator[Mu]):
    r"""Base class for estimators based on the dual norm of the residual of the reduced-order model. Linking the estimator to a model sets up the evaluator of the residual of the model, shared by all its estimators."""
    
    def _link_rom(self, rom: ROM[Mu]):
        super()._link_rom(rom)
        rom._require_residual()


class EfficientErrorEstimator(ErrorEstimator[Mu]):
    r"""
    Base class for error estimators that also provide a guaranteed lower bound :math:`\delta(\mu)` of the absolute error by :meth:`lower_bound`, with the same arguments as ``upper_bound``.
    
    The lower bound might require additional data. Whether it is available is given by :attr:`lower_bound_available`, i.e., subclasses are able to provide a lower bound, but it might not be enabled.
    """
    
    def __init__(self, lower_bound_available: bool):
        r"""
        Args:
            lower_bound_available:
                Whether :meth:`lower_bound` can be evaluated.
        """
        self._lower_bound_available: bool = lower_bound_available
    
    @property
    def lower_bound_available(self) -> bool:
        r"""Whether :meth:`lower_bound` can be evaluated."""
        return self._lower_bound_available
    
    def lower_bound(self, mu: Mu, *args) -> float | np.ndarray:
        r"""Guaranteed lower bound of the absolute error, with the same arguments as ``upper_bound``. Raises a ``ValueError`` if it is not available."""
        if not self.lower_bound_available:
            raise ValueError(f"The lower bound of {self.__class__.__name__} is not available, see its documentation for the required data.")
        return self._lower_bound(mu, *args)
    
    @abstractmethod
    def _lower_bound(self, mu: Mu, *args) -> float | np.ndarray:
        r"""Lower bound of the absolute error, only called if it is available."""
        ...


class StateEstimator(ErrorEstimator[Mu]):
    r"""
    Base class for estimators of the state error :math:`\|u(\mu) - U_N u_N(\mu)\|_U`.
    
    For a reduced solution with several columns, e.g. the dual solution of a primal-dual model with several outputs, the error is bounded per column.
    """
    
    @abstractmethod
    def upper_bound(self, mu: Mu, u: Vector) -> float:
        r"""
        Guaranteed upper bound of the state error.
        
        Args:
            mu:
                Parameter value :math:`\mu`.
            u:
                Reduced solution :math:`u_N(\mu)` of shape ``(N,)``.
        """
        ...


class OutputEstimator(ErrorEstimator[Mu]):
    r"""
    Base class for estimators of the output error :math:`|s(\mu) - s_N(\mu)|`, per output for several outputs.
    """
    
    @abstractmethod
    def upper_bound(self, mu: Mu, u: Vector) -> float | np.ndarray:
        r"""
        Guaranteed upper bound of the output error, a float for a single output and an array of shape ``(p,)`` for ``p`` outputs.
        
        Args:
            mu:
                Parameter value :math:`\mu`.
            u:
                Reduced solution :math:`u_N(\mu)` of shape ``(N,)``.
        """
        ...


class PrimalDualOutputEstimator(ErrorEstimator[Mu]):
    r"""
    Base class for estimators of the output error :math:`|s(\mu) - s_N(\mu)|` of a primal-dual reduced-order model, see `PrimalDualROM`. Its output depends on the reduced primal solution :math:`u_N(\mu)` and the reduced dual solution :math:`z_N(\mu)`.
    """
    
    def _link_rom(self, rom: ROM[Mu]):
        if getattr(rom, 'dual', None) is None:
            raise ValueError(f"{self.__class__.__name__} requires a primal-dual reduced-order model.")
        super()._link_rom(rom)
    
    @abstractmethod
    def upper_bound(self, mu: Mu, u: Vector, z: Vector) -> float | np.ndarray:
        r"""
        Guaranteed upper bound of the output error.
        
        Args:
            mu:
                Parameter value :math:`\mu`.
            u:
                Reduced primal solution :math:`u_N(\mu)` of shape ``(N,)``.
            z:
                Reduced dual solution :math:`z_N(\mu)` of shape ``(N_{\text{dual}},)``.
        """
        ...


class TimeSteppingStateEstimator(ErrorEstimator[Mu]):
    r"""
    Base class for estimators of the state errors :math:`e_k(\mu) = \|u_k(\mu) - W u_{N,k}(\mu)\|_W` at all time points :math:`t_0, \ldots, t_K` of a reduced time-stepping model, see `StationaryTimeSteppingGalerkinROM`.
    """
    
    @abstractmethod
    def upper_bound(self, mu: Mu, u: TimeSteppingSolution) -> np.ndarray:
        r"""
        Guaranteed upper bounds :math:`\Delta_k(\mu)` of the state errors, an array of shape ``(K+1,)``.
        
        Args:
            mu:
                Parameter value :math:`\mu`.
            u:
                Reduced solution, with the reduced coefficients ``u.u`` of shape ``(N, K+1)``.
        """
        ...
