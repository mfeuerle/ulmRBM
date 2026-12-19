r"""
Interfaces of the estimators of the error between a reduced-order model and its full-order model.
"""

from __future__ import annotations

__all__ = [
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

from ._mixins import _UpperBound, _ROMBased

if TYPE_CHECKING:
    from ulmRBM.rom import ROM


class StateEstimator(_UpperBound[Mu], _ROMBased[Mu]):
    r"""
    Upper bound of the state error :math:`\|u(\mu) - U_N u_N(\mu)\|_U`, evaluated by ``estimator(mu, u)``.
    """

    @abstractmethod
    def _upper_bound(self, mu: Mu, u: Vector) -> float | np.ndarray:
        r"""
        Guaranteed upper bound of the state error.

        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.
        u
            Reduced solution :math:`u_N(\mu)` of shape ``(N,)``, or ``(N, p)`` for several columns, e.g. the dual solution of a primal-dual model with :math:`p` outputs.

        Returns
        -------
        The bound, scalar for ``u`` of shape ``(N,)``, otherwise an array of shape ``(p,)`` with the bound of each column.
        """
        ...


class OutputEstimator(_UpperBound[Mu], _ROMBased[Mu]):
    r"""
    Upper bound of the output error :math:`|s(\mu) - s_N(\mu)|`, per output for several outputs, evaluated by ``estimator(mu, u)``.
    """

    @abstractmethod
    def _upper_bound(self, mu: Mu, u: Vector) -> float | np.ndarray:
        r"""
        Guaranteed upper bound of the output error.

        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.
        u
            Reduced solution :math:`u_N(\mu)` of shape ``(N,)``.

        Returns
        -------
        The bound, scalar for a single output, otherwise an array of shape ``(p,)`` for the :math:`p` outputs.
        """
        ...


class PrimalDualOutputEstimator(_UpperBound[Mu], _ROMBased[Mu]):
    r"""
    Upper bound of the output error :math:`|s(\mu) - s_N(\mu)|` of a primal-dual reduced-order model, see `PrimalDualROM`, evaluated by ``estimator(mu, u, z)``.
    """

    def _link_rom(self, rom: ROM[Mu]):
        if getattr(rom, 'dual', None) is None:
            raise ValueError(f"{self.__class__.__name__} requires a primal-dual reduced-order model.")
        super()._link_rom(rom)

    @abstractmethod
    def _upper_bound(self, mu: Mu, u: Vector, z: Vector) -> float | np.ndarray:
        r"""
        Guaranteed upper bound of the output error.

        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.
        u
            Reduced primal solution :math:`u_N(\mu)` of shape ``(N,)``.
        z
            Reduced dual solution :math:`z_N(\mu)` of shape ``(N_dual,)``, or ``(N_dual, p)`` for :math:`p` outputs.

        Returns
        -------
        The bound, scalar for a single output, otherwise an array of shape ``(p,)`` for the :math:`p` outputs.
        """
        ...


class TimeSteppingStateEstimator(_UpperBound[Mu], _ROMBased[Mu]):
    r"""
    Upper bounds :math:`\Delta_k(\mu)` of the state errors :math:`e_k(\mu) = \|u_k(\mu) - W u_{N,k}(\mu)\|_W` at all time points :math:`t_0, \ldots, t_K` of a reduced time-stepping model, see `StationaryTimeSteppingGalerkinROM`, evaluated by ``estimator(mu, u)``.
    """

    @abstractmethod
    def _upper_bound(self, mu: Mu, u: TimeSteppingSolution) -> np.ndarray:
        r"""
        Guaranteed upper bounds of the state errors.

        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.
        u
            Reduced solution, with the reduced coefficients ``u.u`` of shape ``(N, K+1)``.

        Returns
        -------
        Array of shape ``(K+1,)`` with :math:`\Delta_0(\mu), \ldots, \Delta_K(\mu)`.
        """
        ...
