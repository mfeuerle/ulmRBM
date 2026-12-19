r"""
Mixins of the estimators. Each provides one capability; an estimator takes exactly the ones it needs.
"""

from __future__ import annotations

__all__ = [
]

from abc import abstractmethod
from typing import TYPE_CHECKING, Generic

import numpy as np

from ulmRBM.core import Mu
from ulmRBM.fom import ParametricOperator

from .._utils import _quotient
from ._enrichable import _Enrichable

if TYPE_CHECKING:
    from ulmRBM.rom import ROM


class _Estimator(Generic[Mu]):
    r"""
    An estimator evaluated by ``estimator(mu, ...)``. The arguments after :math:`\mu` are fixed by the family of the estimator, e.g. the reduced solution of a `StateEstimator`. Subclasses implement ``_estimate``.
    """

    def __call__(self, mu: Mu, *args):
        r"""
        Evaluate the estimator.

        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.

        Returns
        -------
        The value of the estimator.
        """
        return self._estimate(mu, *args)

    @abstractmethod
    def _estimate(self, mu: Mu, *args):
        r"""
        The value of ``__call__``.

        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.

        Returns
        -------
        The value of the estimator.
        """
        ...


class _LowerBound(_Estimator[Mu]):
    r"""An estimator whose value is a guaranteed lower bound :math:`\delta(\mu) \leq q(\mu)`. Subclasses implement ``_lower_bound``."""

    def _estimate(self, mu: Mu, *args):
        return self._lower_bound(mu, *args)

    @abstractmethod
    def _lower_bound(self, mu: Mu, *args):
        r"""
        Guaranteed lower bound :math:`\delta(\mu) \leq q(\mu)`.

        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.

        Returns
        -------
        The lower bound :math:`\delta(\mu)`.
        """
        ...


class _UpperBound(_Estimator[Mu]):
    r"""An estimator whose value is a guaranteed upper bound :math:`\Delta(\mu) \geq q(\mu)`. Subclasses implement ``_upper_bound``."""

    def _estimate(self, mu: Mu, *args):
        return self._upper_bound(mu, *args)

    @abstractmethod
    def _upper_bound(self, mu: Mu, *args):
        r"""
        Guaranteed upper bound :math:`\Delta(\mu) \geq q(\mu)`.

        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.

        Returns
        -------
        The upper bound :math:`\Delta(\mu)`.
        """
        ...


class _Assessable:
    r"""
    An estimator that assesses its quality by :meth:`indicator`, e.g. to select the samples of `greedy_estimator`. Subclasses implement :meth:`indicator`.
    """

    @abstractmethod
    def indicator(self, mu: Mu) -> float:
        r"""
        Indicator of the quality of the estimator: larger is worse, :math:`0` is exact, :math:`\infty` is allowed.

        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.

        Returns
        -------
        The indicator.
        """
        ...


class _TwoSided(_Assessable):
    r"""
    An estimator with a guaranteed lower and upper bound of a quantity :math:`q(\mu) > 0`,

    .. math::
        \delta(\mu) \leq q(\mu) \leq \Delta(\mu).

    :meth:`bounds` provides the bounds, :meth:`error_bounds` the bounds of the estimation error and :meth:`indicator` the relative one. Subclasses implement ``_lower_bound`` and ``_upper_bound``.
    """

    @abstractmethod
    def _lower_bound(self, mu: Mu, *args):
        r"""
        Guaranteed lower bound :math:`\delta(\mu) \leq q(\mu)`.

        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.

        Returns
        -------
        The lower bound :math:`\delta(\mu)`.
        """
        ...

    @abstractmethod
    def _upper_bound(self, mu: Mu, *args):
        r"""
        Guaranteed upper bound :math:`\Delta(\mu) \geq q(\mu)`.

        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.

        Returns
        -------
        The upper bound :math:`\Delta(\mu)`.
        """
        ...

    def bounds(self, mu: Mu, *args, lower: bool = False, upper: bool = False):
        r"""
        The guaranteed bounds :math:`\delta(\mu) \leq q(\mu) \leq \Delta(\mu)`.
        
        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.
        lower
            Request the lower bound :math:`\delta(\mu)`.
        upper
            Request the upper bound :math:`\Delta(\mu)`.
        
        Returns
        -------
        The requested bound, or the tuple :math:`(\delta(\mu), \Delta(\mu))` for both.
        """
        if not (lower or upper):
            raise ValueError("At least one of 'lower' or 'upper' must be True.")
        if not upper:
            return self._lower_bound(mu, *args)
        if not lower:
            return self._upper_bound(mu, *args)
        return self._lower_bound(mu, *args), self._upper_bound(mu, *args)
    
    def error_bounds(self, mu: Mu, *args, abs: bool = False, rel: bool = False):
        r"""
        Upper bounds of the error of every estimate :math:`\hat q \in [\delta(\mu), \Delta(\mu)]`, in particular of both bounds:
        
        .. math::
            |\hat q - q(\mu)| \leq \Delta(\mu) - \delta(\mu), \qquad \frac{|\hat q - q(\mu)|}{q(\mu)} \leq \frac{\Delta(\mu) - \delta(\mu)}{\delta(\mu)}.
        
        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.
        abs
            Request the absolute error bound.
        rel
            Request the relative error bound, :math:`\infty` for :math:`\delta(\mu) = 0`.
        
        Returns
        -------
        The requested bound, or the tuple of the absolute and the relative bound for both.
        """
        if not (abs or rel):
            raise ValueError("At least one of 'abs' or 'rel' must be True.")
        lower, upper = self.bounds(mu, *args, lower=True, upper=True)
        with np.errstate(invalid='ignore'):  # equal infinite bounds
            gap = np.where(np.equal(upper, lower), 0.0, np.subtract(upper, lower))
        relative = np.where(gap > 0, _quotient(gap, lower, np.inf), 0.0)[()]
        gap = gap[()]
        if not rel:
            return gap
        if not abs:
            return relative
        return gap, relative
    
    def indicator(self, mu: Mu) -> float:
        return self.error_bounds(mu, rel=True)


class _Exact(_TwoSided, _Enrichable[Mu]):
    r"""
    An estimator with the exact value: both bounds are exact, the error bounds and the indicator are :math:`0`, and enriching changes nothing. Subclasses implement ``_exact``.
    """

    @abstractmethod
    def _exact(self, mu: Mu, *args):
        r"""
        The exact value :math:`q(\mu)`.

        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.

        Returns
        -------
        The exact value.
        """
        ...

    def _lower_bound(self, mu: Mu, *args):
        return self._exact(mu, *args)

    def _upper_bound(self, mu: Mu, *args):
        return self._exact(mu, *args)

    def indicator(self, mu: Mu) -> float:
        return 0.0


class _OperatorBased(Generic[Mu]):
    r"""An estimator of a quantity of a `ParametricOperator` :math:`B(\mu)`, e.g. its stability constant."""

    def __init__(self, B: ParametricOperator[Mu]):
        r"""

        Parameters
        ----------
        B
            The operator.
        """
        self._B: ParametricOperator[Mu] = B

    @property
    def B(self) -> ParametricOperator[Mu]:
        r"""The operator."""
        return self._B

    def __repr__(self):
        return f"<{self.__class__.__name__} for {repr(self.B)}>"


class _ROMBased(Generic[Mu]):
    r"""
    An estimator of the error of a reduced-order model. It belongs to exactly one model: it is linked to the model it is passed to, see `ROM`, or by ``estimator.rom = rom``. Several estimators can belong to the same model. Subclasses implement ``_link_rom`` if needed.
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
        r"""
        Called once when the estimator is linked to ``rom``: checks whether the estimator can be used for ``rom`` and sets up what it needs from it.

        Parameters
        ----------
        rom
            The reduced-order model.
        """
        pass
