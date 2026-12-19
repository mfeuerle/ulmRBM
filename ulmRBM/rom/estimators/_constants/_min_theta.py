"""
Min/Max-theta estimators for stability and continuity constants.
"""

from __future__ import annotations

__all__ = [
    'MinThetaStability',
    'MaxThetaContinuity',
]

from collections.abc import Callable

import numpy as np

from ulmRBM.core import Mu
from ulmRBM.fom import ParametricGalerkinOperator, ParametricOperator

from .._enrichable import _Enrichable
from .._mixins import _TwoSided, _OperatorBased
from ._interface import StabilityEstimator, ContinuityEstimator


class _MinThetaBase(_TwoSided, _Enrichable[Mu], _OperatorBased[Mu]):
    r"""
    Min/Max-theta estimator.
    
    Not applicable to all parametric operators, see notes below!
    
    For a parameter :math:`\mu`, let :math:`\sigma(\mu)` be the parameter-dependent constant of the operator (stability or continuity constant). Denote the affine decomposition of the operator by :math:`B(\mu) = \sum_{q=1}^Q \theta_q(\mu) B_q` and let :math:`\sigma(\tilde\mu)` be known for some parameter :math:`\tilde\mu`.
    Then, for Galerkin problems, we have the lower and upper bounds
    
    .. math::
        \sigma(\tilde\mu)\min_{q=1,\ldots,Q} \frac{\theta_q(\mu)}{\theta_q(\tilde\mu)} =: \sigma_{\text{LB}}(\mu) \leq \sigma(\mu) \leq \sigma_{\text{UB}}(\mu) := \sigma(\tilde\mu) \max_{q=1,\ldots,Q} \frac{\theta_q(\mu)}{\theta_q(\tilde\mu)}.
        
    and for Petrov-Galerkin problems, we have
    
    .. math::
        \sigma(\tilde\mu)\min_{p,q=1,\ldots,Q,\ p\leq q} \sqrt{\frac{\theta_p(\mu)\theta_q(\mu)}{\theta_p(\tilde\mu)\theta_q(\tilde\mu)}} =: \sigma_{\text{LB}}(\mu) \leq \sigma(\mu) \leq \sigma_{\text{UB}}(\mu) := \sigma(\tilde\mu)\max_{p,q=1,\ldots,Q,\ p\leq q} \sqrt{\frac{\theta_p(\mu)\theta_q(\mu)}{\theta_p(\tilde\mu)\theta_q(\tilde\mu)}}.
        
    To enhance the quality of the bounds, one precomputes :math:`\sigma(\tilde\mu)` for several parameters :math:`\tilde\mu` using :meth:`enrich` and takes the largest lower bound and the smallest upper bound over these precomputed parameters :math:`\tilde\mu`. 
        
    These bounds only hold, if the operator :math:`B(\mu)` is affine semi-definite, i.e. if for Galerkin problems it holds for each :math:`q=1,\ldots,Q` that :math:`\theta_q(\mu) > 0` for all :math:`\mu` and :math:`B_q^T + B_q` is positive semi-definite, or :math:`\theta_q(\mu) < 0` for all :math:`\mu` and :math:`B_q^T + B_q` is negative semi-definite, while for Petrov-Galerkin problems it holds for each :math:`p,q=1,\ldots,Q` that :math:`\theta_p(\mu)\theta_q(\mu) > 0` for all :math:`\mu` and :math:`B_p^T V^{-1} B_q + B_q^T V^{-1} B_p` is positive semi-definite, or :math:`\theta_p(\mu)\theta_q(\mu) < 0` for all :math:`\mu` and :math:`B_p^T V^{-1} B_q + B_q^T V^{-1} B_p` is negative semi-definite, where :math:`V` is the test space inner product matrix.

    The implementation checks the signs of the affine coefficients, but the
    semi-definiteness of the underlying matrices must be guaranteed by the user.
    """
    
    def _get_exact_constant(self, mu: Mu) -> float:
        raise NotImplementedError("This method should be implemented in the subclass.")
    
    _signs: np.ndarray | None = None
    r"""Signs of the affine coefficients, fixed by the first evaluation."""
    
    def _initialize(self):
        if self.B.U.is_parametric or self.B.V.is_parametric:
            raise ValueError("Min/Max-Theta does not support parametric inner products. This could be extended to affine products, but was not done yet.")
        self._sigmas = None
        self._thetas = None
        self._signs = None
    
    def _enrich(self, mu: Mu):
        if self._sigmas is None:
            self._sigmas = np.array([self._get_exact_constant(mu)])
            self._thetas = np.array(self._eval_theta(mu))
        else:
            self._sigmas = np.append(self._sigmas, self._get_exact_constant(mu))
            self._thetas = np.vstack([self._thetas, self._eval_theta(mu)])

    def _upper_bound(self, mu: Mu):
        if not self.num_samples > 0:
            raise RuntimeError("No precomputed constants available. Call 'enrich' at least once.")
        theta = self._eval_theta(mu)
        max = np.max(theta.T / self._thetas.T, axis=0)
        if not isinstance(self.B, ParametricGalerkinOperator): max = np.sqrt(max)
        return np.min(self._sigmas * max)
    
    def _lower_bound(self, mu: Mu):
        if not self.num_samples > 0:
            raise RuntimeError("No precomputed constants available. Call 'enrich' at least once.")
        theta = self._eval_theta(mu)
        min = np.min(theta.T / self._thetas.T, axis=0)
        if not isinstance(self.B, ParametricGalerkinOperator): min = np.sqrt(min)
        return np.max(self._sigmas * min)
    
    def _eval_theta(self, mu: Mu) -> np.ndarray:
        theta = np.array([theta(mu) for theta in self.B.B.theta])
        
        if not isinstance(self.B, ParametricGalerkinOperator):
            theta = np.outer(theta, theta)
            theta += np.triu(theta, k=1).T
            theta = theta[np.tril_indices(theta.shape[0])]
        
        if self._signs is None:
            self._signs = np.sign(theta)
            
        if not np.all(self._signs == np.sign(theta)):
            raise ValueError("Min/Max-Theta only supports theta functions with fixed signs.")
        
        return theta.reshape(1,-1)
    
    
class MinThetaStability(_MinThetaBase[Mu], StabilityEstimator[Mu]):
    __doc__ = _MinThetaBase.__doc__ + r"""
    For Galerkin operators, only ``coercive`` operators are supported, for which the coercivity constant is estimated.
    """
    
    def __init__(self, B: ParametricOperator[Mu]):
        if isinstance(B, ParametricGalerkinOperator) and not B.coercive:
            raise ValueError("MinThetaStability supports Galerkin operators only if they are coercive (coercive=True).")
        super().__init__(B)
        
    def _get_exact_constant(self, mu: Mu) -> float:
        # for (the required) coercive Galerkin operators, this is the coercivity constant
        return self.B.stability(mu)
        
class MaxThetaContinuity(_MinThetaBase[Mu], ContinuityEstimator[Mu]):
    __doc__ = _MinThetaBase.__doc__ + r"""
    For Galerkin operators, only ``symmetric`` and ``coercive`` operators are supported.
    """
    
    def __init__(self, B: ParametricOperator[Mu]):
        if isinstance(B, ParametricGalerkinOperator) and not (B.coercive and B.symmetric):
            raise ValueError("MaxThetaContinuity supports Galerkin operators only if they are symmetric and coercive (symmetric=True, coercive=True).")
        super().__init__(B)
        
    def _get_exact_constant(self, mu: Mu) -> float:
        return self.B.continuity(mu)
