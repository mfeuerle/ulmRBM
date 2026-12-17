r"""
Objects enriched with offline samples, e.g. estimators of constants and error estimators.
"""

from __future__ import annotations

__all__ = [
]

from typing import Generic

import numpy as np

from ulmRBM.core import Mu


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
        
        Parameters
        ----------
        mu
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
        r"""
        Whether :math:`\mu` was already used by :meth:`enrich`.
        
        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.
        
        Returns
        -------
        ``True`` if :math:`\mu` was already used.
        """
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
        r"""
        Enrich with the new offline sample :math:`\mu`. Does nothing by default.
        
        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.
        """
        pass
