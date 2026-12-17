r"""
Residual-based error estimators.
"""

from __future__ import annotations

__all__ = [
    'ResidualStateEstimator',
    'ResidualOutputEstimator',
    'OrthogonalResidualOutputEstimator',
    'PrimalDualResidualOutputEstimator',
    'TimeSteppingResidualStateEstimator',
]

from typing import TYPE_CHECKING

import numpy as np

from ulmRBM.core import Mu, Vector
from ulmRBM.fom import TimeSteppingSolution

from .._following import BasisKey
from .._utils import _quotient
from ._interface import _ResidualEstimator, TwoSidedErrorEstimator, StateEstimator, OutputEstimator, PrimalDualOutputEstimator, TimeSteppingStateEstimator

if TYPE_CHECKING:
    from ulmRBM.rom import ROM, StationaryTimeSteppingGalerkinROM
    from ulmRBM.rom.estimators import StabilityEstimator, ContinuityEstimator, DualErrorEstimator


class ResidualStateEstimator(StateEstimator[Mu], TwoSidedErrorEstimator[Mu], _ResidualEstimator[Mu]):
    r"""
    Residual-based estimator of the state error.
    
    With the residual :math:`r(\mu) = f(\mu) - B(\mu) U_N u_N(\mu)`, a lower bound :math:`\sigma_{\text{LB}}(\mu)` of the stability constant and an upper bound :math:`\gamma_{\text{UB}}(\mu)` of the continuity constant of the full-order model, it holds
    
    .. math::
        \frac{\|r(\mu)\|_{V'}}{\gamma_{\text{UB}}(\mu)} \leq \|u(\mu) - U_N u_N(\mu)\|_U \leq \frac{\|r(\mu)\|_{V'}}{\sigma_{\text{LB}}(\mu)}.
    
    The lower bound is only available if an estimator for the continuity constant is given.
    
    For the dual model of a primal-dual reduced-order model, the estimators of the constants of the primal full-order model can be used, as the constants of the primal and dual model coincide.
    
    .. note::
        Due to the square-root effect, the bounds are only accurate up to ``sqrt(eps)`` where ``eps`` is the machine precision. Thus, for smaller errors, the lower bounds might be wrong and the upper bounds might be overestimated.
    """
    
    def __init__(self, stability: StabilityEstimator[Mu], continuity: ContinuityEstimator[Mu] | None = None):
        r"""
        Args:
            stability:
                Estimator for the stability constant of the full-order model.
            continuity:
                Optional estimator for the continuity constant of the full-order model, required for the lower bound.
        """
        TwoSidedErrorEstimator.__init__(self, continuity is not None)
        self._stability: StabilityEstimator[Mu] = stability
        r"""Estimator for the stability constant."""
        self._continuity: ContinuityEstimator[Mu] | None = continuity
        r"""Optional estimator for the continuity constant, required for the lower bound."""
    
    def _link_rom(self, rom: ROM[Mu]):
        dual = getattr(rom, 'dual', None)
        foms = [rom.fom] if dual is None else [rom.fom, dual.fom]  # the constants of primal and dual model coincide
        for name, constant in [('stability', self._stability), ('continuity', self._continuity)]:
            if constant is not None and not any(constant.B is fom for fom in foms):
                raise ValueError(f"The fom of the {name} estimator does not match the fom of the reduced order model.")
        super()._link_rom(rom)
    
    def _enrich(self, mu: Mu):
        self._stability.enrich(mu)
        if self._continuity is not None:
            self._continuity.enrich(mu)
    
    def upper_bound(self, mu: Mu, u: Vector) -> float:
        return _quotient(self.rom._residual(mu, u),
                         self._stability.lower_bound(mu),
                         np.inf)
    
    def _lower_bound(self, mu: Mu, u: Vector) -> float:
        return _quotient(self.rom._residual(mu, u),
                         self._continuity.upper_bound(mu),
                         0.0)


class ResidualOutputEstimator(OutputEstimator[Mu], _ResidualEstimator[Mu]):
    r"""
    Residual-based estimator of the output error, based on
    
    .. math::
        |s(\mu) - s_N(\mu)| = |\langle r(\mu), B(\mu)^{-*} l(\mu) \rangle| \leq \|r(\mu)\|_{V'}\, \|B(\mu)^{-*} l(\mu)\|_V,
    
    with the residual :math:`r(\mu) = f(\mu) - B(\mu) U_N u_N(\mu)`. The second factor is bounded from above by a `DualErrorEstimator` with :math:`v = 0`, e.g. `StabilityDualError` or `ExactDualError`.
    """
    
    def __init__(self, dual_error: DualErrorEstimator[Mu]):
        r"""
        Args:
            dual_error:
                Upper bound of :math:`\|B(\mu)^{-*} l(\mu)\|_V`.
        """
        self._dual_error: DualErrorEstimator[Mu] = dual_error
        r"""Upper bound of :math:`\|B(\mu)^{-*} l(\mu)\|_V`."""
    
    def _link_rom(self, rom: ROM[Mu]):
        if self._dual_error.fom is not rom.fom:
            raise ValueError("The fom of the dual error estimator does not match the fom of the reduced order model.")
        super()._link_rom(rom)
    
    def _enrich(self, mu: Mu):
        self._dual_error.enrich(mu)
    
    def upper_bound(self, mu: Mu, u: Vector) -> float | np.ndarray:
        return self.rom._residual(mu, u) * self._dual_error(mu, 0)


class OrthogonalResidualOutputEstimator(ResidualOutputEstimator[Mu]):
    r"""
    Residual-based estimator of the output error that uses the orthogonality :math:`\langle r(\mu), V_N(\mu) v \rangle = 0` of the residual to the test basis,
    
    .. math::
        |s(\mu) - s_N(\mu)| = |\langle r(\mu), B(\mu)^{-*} l(\mu) - V_N(\mu) v \rangle| \leq \|r(\mu)\|_{V'} \min_v \|B(\mu)^{-*} l(\mu) - V_N(\mu) v\|_V.
    
    The second factor is bounded by a `DualErrorEstimator`. The bound is at most the one of `ResidualOutputEstimator` with the same dual error estimator.
    """
    
    def __init__(self, dual_error: DualErrorEstimator[Mu]):
        r"""
        Args:
            dual_error:
                Method for bounding :math:`\|B(\mu)^{-*} l(\mu) - V_N(\mu) v\|_V` from above.
        """
        super().__init__(dual_error)
    
    def _link_rom(self, rom: ROM[Mu]):
        super()._link_rom(rom)
        rom._add_follower(self._dual_error, BasisKey.TEST)
    
    def upper_bound(self, mu: Mu, u: Vector) -> float | np.ndarray:
        return self.rom._residual(mu, u) * self._dual_error(mu, 'min')


class PrimalDualResidualOutputEstimator(PrimalDualOutputEstimator[Mu], _ResidualEstimator[Mu]):
    r"""
    Residual-based estimator of the output error of a primal-dual reduced-order model. With the dual problem :math:`B(\mu)^* z(\mu) = -l(\mu)`, the dual trial basis :math:`Z_N` and the residual :math:`r(\mu) = f(\mu) - B(\mu) U_N u_N(\mu)`, it is based on
    
    .. math::
        |s(\mu) - s_N(\mu)| = |\langle r(\mu), B(\mu)^{-*} l(\mu) + Z_N z_N(\mu) \rangle| \leq \|r(\mu)\|_{V'}\, \|B(\mu)^{-*} l(\mu) - Z_N (-z_N(\mu))\|_V.
    
    The second factor is bounded from above by a `DualErrorEstimator` whose basis :math:`W` is the dual trial basis :math:`Z_N`, with :math:`v = -z_N(\mu)`. When linked to a model, the bound follows the trial basis of its dual model. With `StabilityDualError`, this is :math:`\|r(\mu)\|_{V'} \|r_{\text{dual}}(\mu)\|_{U'} / \sigma_{\text{LB}}(\mu)`.
    """
    
    def __init__(self, dual_error: DualErrorEstimator[Mu]):
        r"""
        Args:
            dual_error:
                Upper bound of :math:`\|B(\mu)^{-*} l(\mu) - Z_N v\|_V`. Its basis follows the dual trial basis :math:`Z_N` once the estimator is linked to a model.
        """
        self._dual_error: DualErrorEstimator[Mu] = dual_error
        r"""Upper bound of :math:`\|B(\mu)^{-*} l(\mu) - Z_N v\|_V`."""
    
    def _link_rom(self, rom: ROM[Mu]):
        if getattr(rom, 'dual', None) is not None and self._dual_error.fom is not rom.fom:
            raise ValueError("The fom of the dual error estimator does not match the fom of the reduced order model.")
        super()._link_rom(rom)
        rom.dual._add_follower(self._dual_error, BasisKey.TRIAL)
    
    def _enrich(self, mu: Mu):
        self._dual_error.enrich(mu)
    
    def upper_bound(self, mu: Mu, u: Vector, z: Vector) -> float | np.ndarray:
        return self.rom._residual(mu, u) * self._dual_error(mu, -z)


class TimeSteppingResidualStateEstimator(TimeSteppingStateEstimator[Mu], _ResidualEstimator[Mu]):
    r"""
    Residual-based estimator of the state errors of a reduced time-stepping model, see `StationaryTimeSteppingGalerkinFOM` for the scheme.
    
    With a lower bound :math:`\sigma^I_{\text{LB}}(\mu)` of the stability constant of the implicit operator :math:`\mathcal{L}^I(\mu)`, an upper bound :math:`\gamma^E_{\text{UB}}(\mu)` of the continuity constant of the explicit operator :math:`\mathcal{L}^E(\mu)` and the residuals :math:`r_k(\mu)` of the time steps, it holds :math:`e_k(\mu) \leq \Delta_k(\mu)` with
    
    .. math::
        \Delta_0(\mu) = \|u_0(\mu) - W u_{N,0}(\mu)\|_W, \qquad \Delta_{k+1}(\mu) = \frac{\gamma^E_{\text{UB}}(\mu) \Delta_k(\mu) + \|r_k(\mu)\|_{W'}}{\sigma^I_{\text{LB}}(\mu)}.
    
    .. note::
        As usual for time-stepping schemes, the bound grows exponentially in the number of time steps with the factor :math:`\gamma^E_{\text{UB}}(\mu) / \sigma^I_{\text{LB}}(\mu)`. Thus, for long time intervals, it might be very pessimistic.
    """
    
    def __init__(self, stability: StabilityEstimator[Mu], continuity: ContinuityEstimator[Mu]):
        r"""
        Args:
            stability:
                Estimator for the stability constant of the implicit operator ``fom.LI``.
            continuity:
                Estimator for the continuity constant of the explicit operator ``fom.LE``.
        """
        self._stability: StabilityEstimator[Mu] = stability
        r"""Estimator for the stability constant of the implicit operator."""
        self._continuity: ContinuityEstimator[Mu] = continuity
        r"""Estimator for the continuity constant of the explicit operator."""
    
    def _link_rom(self, rom: StationaryTimeSteppingGalerkinROM[Mu]):
        if self._stability.B is not rom.fom.LI:
            raise ValueError("The stability estimator does not belong to the implicit operator of the reduced order model.")
        if self._continuity.B is not rom.fom.LE:
            raise ValueError("The continuity estimator does not belong to the explicit operator of the reduced order model.")
        super()._link_rom(rom)
    
    def _enrich(self, mu: Mu):
        self._stability.enrich(mu)
        self._continuity.enrich(mu)
    
    def upper_bound(self, mu: Mu, u: TimeSteppingSolution) -> np.ndarray:
        residual = self.rom._residual
        r = residual.residual_norms(mu, u.u)
        stability, continuity = self._stability.lower_bound(mu), self._continuity.upper_bound(mu)
        delta = np.empty(len(r) + 1)
        delta[0] = residual.initial_error(mu, u.u)
        for k in range(len(r)):
            delta[k+1] = _quotient(continuity * delta[k] + r[k], stability, np.inf)
        return delta
