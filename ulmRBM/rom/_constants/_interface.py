"""
Interfaces for estimators of stability and continuity constants.
"""

from __future__ import annotations

__all__ = [
    'ConstantEstimator',
    'StabilityEstimator',
    'ContinuityEstimator',
    'EfficientConstantEstimator',
]

from abc import abstractmethod
from typing import Generic

import numpy as np

from ulmRBM.core import Mu
from ulmRBM.fom import ParametricOperator

class _Enrichable(Generic[Mu]):
    r"""
    Base class for objects that are enriched with offline samples :math:`\mu` by :meth:`enrich`.
    
    A sample already used is skipped. Samples can be arbitrary objects and are compared by identity, numpy arrays additionally by their entries.
    
    Subclasses implement ``_enrich`` and ``_initialize`` if needed.
    """
    
    _samples: list[Mu] | None = None
    r"""Samples already used by :meth:`enrich`, ``None`` before the first one."""
    
    @property
    def num_samples(self) -> int:
        r"""Number of offline samples used so far."""
        return 0 if self._samples is None else len(self._samples)
    
    def enrich(self, mu: Mu):
        r"""
        Enrich with the offline sample :math:`\mu`. Does nothing if :math:`\mu` was already used.
        
        Args:
            mu:
                Parameter value :math:`\mu`.
        """
        if self._has_sample(mu):
            return
        if self._samples is None:
            self._initialize()
            self._samples = []
        self._samples.append(mu)  # already counted in _enrich, removed again if it fails
        try:
            self._enrich(mu)
        except BaseException:
            self._samples.pop()
            raise
    
    def _has_sample(self, mu: Mu) -> bool:
        r"""Whether :math:`\mu` was already used by :meth:`enrich`."""
        for other in self._samples or []:
            if other is mu:
                return True
            if isinstance(mu, np.ndarray) and isinstance(other, np.ndarray) and np.array_equal(mu, other):
                return True
        return False
    
    def _initialize(self):
        r"""Setup before the first offline sample. Does nothing by default."""
        pass
    
    def _enrich(self, mu: Mu):
        r"""Enrich with the new offline sample :math:`\mu`. Does nothing by default."""
        pass


class ConstantEstimator(_Enrichable[Mu]):
    r"""
    Base class for estimating stability and continuity constants of a `ParametricOperator`.
    
    For a parameter :math:`\mu`, let :math:`\sigma(\mu)` be the parameter-dependent constant of the operator (stability or continuity constant). Then, the constant estimator provides an estimate :math:`\hat\sigma(\mu) \approx \sigma(\mu)`.

    The estimator can be used with an offline/online workflow. During the
    offline stage, :meth:`enrich` is called for selected training parameters
    :math:`\mu` for which subclasses might precompute expensive operations. During
    the online stage, :meth:`__call__` evaluates the estimator :math:`\hat\sigma(\mu)`
    for new parameter value using only the stored data.

    Subclasses implement the actual bound logic by defining :meth:`__call__`, and if needed the offline computations in ``_initialize`` (before the first sample) and ``_enrich`` (for each new sample). Samples already used are skipped by :meth:`enrich`.
    """
    
    @property
    def B(self) -> ParametricOperator[Mu]:
        r"""The operator for which the constant is estimated."""
        return self._B
    
    def __init__(self, B: ParametricOperator[Mu]):
        r"""
        Args:
            B:
                Operator for which to estimate the constant.
        """
        self._B: ParametricOperator[Mu] = B
    
    @abstractmethod
    def __call__(self, mu: Mu) -> float:
        r"""
        Approximate the constant :math:`\sigma(\mu)`.

        Args:
            mu:
                Parameter value :math:`\mu`.

        Returns:
            Estimated constant :math:`\hat\sigma(\mu)`.
        """
        ...
            
    def __repr__(self):
        return f"<{self.__class__.__name__} for {repr(self.B)}>"
        

class StabilityEstimator(ConstantEstimator[Mu]):
    r"""
    Base class for lower-bound estimators of the stability constant.

    Provides a lower bound :math:`\sigma_{\text{LB}}(\mu) \leq \sigma(\mu)` for the stability constant, which is defined by

    .. math::
        \sigma(\mu) = \inf_{u \in U \setminus \{0\}}
        \frac{\sup_{v \in V \setminus \{0\}} |\langle B(\mu)u, v \rangle_{V'\times V}|}
        {\|u\|_U\,\|v\|_V}.

    For Galerkin operators flagged ``coercive``, it is the coercivity constant instead, see `ParametricGalerkinOperator`.

    Subclasses only need to implement :meth:`lower_bound`; the default
    :meth:`__call__` returns that lower bound.
    """
    
        
    @abstractmethod
    def lower_bound(self, mu: Mu) -> float:
        r"""
        Lower bound for the stability constant :math:`\sigma(\mu)`.

        Args:
            mu:
                Parameter value :math:`\mu`.

        Returns:
            Lower bound :math:`\sigma_{\text{LB}}(\mu)`.
        """
        ...
        
    def __call__(self, mu: Mu) -> float:
        rf"""{StabilityEstimator.lower_bound.__doc__}"""
        return self.lower_bound(mu)
    

class ContinuityEstimator(ConstantEstimator[Mu]):
    r"""
    Base class for upper-bound estimators of the continuity constant
    :math:`\sigma(\mu)`.

    Provides an upper bound :math:`\sigma_{\text{UB}}(\mu) \geq \sigma(\mu)` for the continuity constant. 
    The continuity constant is the operator norm of the bilinear form induced
    by :math:`B(\mu)`:

    .. math::
        \sigma(\mu) = \|B(\mu)\|_{\mathcal L(U,V')} =
        \sup_{u \in U \setminus \{0\}}\sup_{v \in V \setminus \{0\}}
        \frac{|\langle B(\mu)u, v \rangle_{V'\times V}|}{\|u\|_U\,\|v\|_V}.

    Subclasses only need to implement :meth:`upper_bound`; the default
    :meth:`__call__` returns that upper bound.
    """
    
    
    @abstractmethod
    def upper_bound(self, mu: Mu) -> float:
        r"""
        Upper bound for the continuity constant :math:`\sigma(\mu)`.

        Args:
            mu:
                Parameter value :math:`\mu`.

        Returns:
            Upper bound :math:`\sigma_{\text{UB}}(\mu)`.
        """
        ...
        
    def __call__(self, mu: Mu) -> float:
        rf"""{ContinuityEstimator.upper_bound.__doc__}"""
        return self.upper_bound(mu)
    
    
class EfficientConstantEstimator(ConstantEstimator[Mu]):
    r"""
    Base class for estimators that provide both lower and upper bounds.

    For a parameter :math:`\mu`, let :math:`\sigma(\mu)` be the parameter-dependent constant of the operator (stability or continuity constant). Then, the efficient constant estimator provides not only an estimate :math:`\hat\sigma(\mu) \approx \sigma(\mu)` but also bounds on the constant
    
    .. math::
        \sigma_{\text{LB}}(\mu) \leq \sigma(\mu) \leq \sigma_{\text{UB}}(\mu).
        
    The gap between both bounds quantifies the approximation quality of the estimator, see :meth:`gap`:
    
    .. math::
        \|\sigma(\mu) - \hat\sigma(\mu)\| \leq \|\sigma_{\text{UB}}(\mu) - \sigma_{\text{LB}}(\mu)\|.
    
    and
    
    .. math::
        \frac{\|\sigma(\mu) - \hat\sigma(\mu)\|}{\|\sigma(\mu)\|} \leq \frac{\|\sigma_{\text{UB}}(\mu) - \sigma_{\text{LB}}(\mu)\|}{\|\sigma_{\text{LB}}(\mu)\|}.

    Subclasses implement :meth:`__call__`, :meth:`lower_bound` and :meth:`upper_bound`.
    """
    
    @abstractmethod
    def upper_bound(self, mu: Mu) -> float:
        r"""
        Upper bound for the constant :math:`\sigma(\mu)`.

        Args:
            mu:
                Parameter value :math:`\mu`.

        Returns:
            Upper bound :math:`\sigma_{\text{UB}}(\mu)`.
        """
        ...
        
    @abstractmethod
    def lower_bound(self, mu: Mu) -> float:
        r"""
        Lower bound for the constant :math:`\sigma(\mu)`.

        Args:
            mu:
                Parameter value :math:`\mu`.

        Returns:
            Lower bound :math:`\sigma_{\text{LB}}(\mu)`.
        """
        ...

    def gap(self, mu: Mu, rel: bool = True, abs: bool = False) -> float | tuple[float, float]:
        r"""
        Gap between the upper and lower bound of the constant :math:`\sigma(\mu)`, which bounds the error of the estimate :math:`\hat\sigma(\mu)`.

        Absolute gap:
        
        .. math::
            \|\sigma(\mu) - \hat\sigma(\mu)\| \leq \|\sigma_{\text{UB}}(\mu) - \sigma_{\text{LB}}(\mu)\|.
        
        Relative gap:
        
        .. math::
            \frac{\|\sigma(\mu) - \hat\sigma(\mu)\|}{\|\sigma(\mu)\|} \leq \frac{\|\sigma_{\text{UB}}(\mu) - \sigma_{\text{LB}}(\mu)\|}{\|\sigma_{\text{LB}}(\mu)\|}.
        
        Args:
            mu:
                Parameter value :math:`\mu`.
            rel:
                If ``True``, return the relative gap.
            abs:
                If ``True``, return the absolute gap.

        Returns:
            Either the relative gap, the absolute gap, or a tuple with the first being the relative and the second being the absolute gap, depending on the flags.
        """
        lb = self.lower_bound(mu)
        ub = self.upper_bound(mu)
        abs_err = np.abs(ub-lb)
        with np.errstate(divide='ignore'):
            rel_err = abs_err/np.abs(lb)
        
        if rel and abs: return rel_err, abs_err
        if rel: return rel_err
        if abs: return abs_err
