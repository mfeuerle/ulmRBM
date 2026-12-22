r"""
Base of the estimators: objects enriched with offline samples, the mixins of the estimators (each provides one capability; an estimator takes exactly the ones it needs), and the interfaces of the estimators of stability and continuity constants and of the error between a reduced-order model and its full-order model.
"""

from __future__ import annotations

__all__ = [
    'StabilityEstimator',
    'ContinuityEstimator',
    'StateEstimator',
    'OutputEstimator',
    'PrimalDualOutputEstimator',
    'TimeSteppingStateEstimator',
]

from abc import abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, Generic

import numpy as np

from ulmRBM.core import Mu, Vector, _same_mu, _copy_mu
from ulmRBM.fom import ParametricOperator, TimeSteppingSolution

from .._utils import _quotient

if TYPE_CHECKING:
    from ulmRBM.rom import ROM


class _Enrichable(Generic[Mu]):
    r"""
    Base class for objects that are enriched with offline samples :math:`\mu` by :meth:`enrich`.
    
    A sample already used is skipped. Samples can be arbitrary objects and are recognized by `ulmRBM.core._same_mu`; arrays are stored as copies, other objects must not be changed in place.
    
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
        self._samples.append(_copy_mu(mu))  # already counted in _enrich, removed again if it fails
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
        return any(_same_mu(other, mu) for other in self._samples or [])
    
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

    def bounds(self, mu: Mu, *args, lower: bool = False, upper: bool = False) -> tuple | np.ndarray | float:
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
    
    def error_bounds(self, mu: Mu, *args, abs: bool = False, rel: bool = False) -> tuple | np.ndarray | float:
        r"""
        Upper bounds of the error of every estimate :math:`\hat q \in [\delta(\mu), \Delta(\mu)]`, in particular of both bounds:
        
        .. math::
            |\hat q - q(\mu)| \leq \Delta(\mu) - \delta(\mu), \qquad \frac{|\hat q - q(\mu)|}{|q(\mu)|} \leq \frac{\Delta(\mu) - \delta(\mu)}{\min(|\delta(\mu)|, |\Delta(\mu)|)},
        
        the relative bound :math:`\infty` if :math:`0 \in [\delta(\mu), \Delta(\mu)]` and the bounds differ.
        
        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.
        abs
            Request the absolute error bound.
        rel
            Request the relative error bound.
        
        Returns
        -------
        The requested bound, or the tuple of the absolute and the relative bound for both.
        """
        if not (abs or rel):
            raise ValueError("At least one of 'abs' or 'rel' must be True.")
        lower, upper = self.bounds(mu, *args, lower=True, upper=True)
        invalid = np.isnan(lower) | np.isnan(upper)
        with np.errstate(invalid='ignore'):  # equal infinite bounds
            gap = np.where(np.equal(upper, lower), 0.0, np.maximum(np.subtract(upper, lower), 0.0))
        gap = np.where(invalid, np.inf, gap)
        gap = float(gap) if gap.ndim == 0 else gap
        if not rel:
            return gap
        
        with np.errstate(divide='ignore', invalid='ignore'):
            rel_gap = gap / np.minimum(np.abs(lower), np.abs(upper))
        rel_gap = np.where((lower <= 0) & (upper >= 0) | invalid, np.inf, rel_gap)
        rel_gap = np.where(gap == 0, 0.0, rel_gap)
        rel_gap = float(rel_gap) if rel_gap.ndim == 0 else rel_gap
        if not abs:
            return rel_gap
        
        return gap, rel_gap
    
    def indicator(self, mu: Mu) -> float:
        return float(np.max(self.error_bounds(mu, rel=True)))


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

class _Anchor(Generic[Mu]):
    r"""An object belonging to an anchor :math:`\bar\mu`, e.g. a local estimator. Subclasses implement :attr:`anchor`."""

    @property
    @abstractmethod
    def anchor(self) -> Mu:
        r"""The anchor :math:`\bar\mu`."""
        ...


class _TrainableAnchor(_Anchor[Mu], _TwoSided, _Enrichable[Mu]):
    r"""An anchor with guaranteed bounds that is enriched with offline samples."""
    pass


class _AnchorBased[Anchor: _Anchor]:
    r"""
    An estimator built on anchors :math:`\bar\mu_k`. Anchors are added by :meth:`add_anchor` and enriched by ``anchors[k].enrich(mu)``.

    Subclasses implement :attr:`anchors` and ``_add_anchor``.
    """

    @property
    @abstractmethod
    def anchors(self) -> Sequence[Anchor]:
        r"""The anchors, in the order of :meth:`add_anchor`."""
        ...

    def add_anchor(self, mu: Mu) -> int:
        r"""
        Add the anchor :math:`\bar\mu = \mu`. Does nothing if :math:`\mu` is already an anchor.

        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.

        Returns
        -------
        The index :math:`k` of the anchor in :attr:`anchors`.
        """
        for k, anchor in enumerate(self.anchors):
            if _same_mu(anchor.anchor, mu):
                return k
        self._add_anchor(mu)
        return len(self.anchors) - 1

    @abstractmethod
    def _add_anchor(self, mu: Mu):
        r"""
        Add the new anchor :math:`\bar\mu = \mu` at the end of :attr:`anchors`.

        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.
        """
        ...


class StabilityEstimator(_LowerBound[Mu], _OperatorBased[Mu]):
    r"""
    Lower bound :math:`\sigma_{\text{LB}}(\mu) \leq \sigma(\mu)` of the stability constant of a `ParametricOperator`, evaluated by ``estimator(mu)``,

    .. math::
        \sigma(\mu) = \inf_{u \in U \setminus \{0\}} \sup_{v \in V \setminus \{0\}}
        \frac{|\langle B(\mu)u, v \rangle_{V'\times V}|}{\|u\|_U\,\|v\|_V}.

    For Galerkin operators flagged ``coercive``, it is the coercivity constant instead, see `ParametricGalerkinOperator`.
    """


class ContinuityEstimator(_UpperBound[Mu], _OperatorBased[Mu]):
    r"""
    Upper bound :math:`\gamma_{\text{UB}}(\mu) \geq \gamma(\mu)` of the continuity constant of a `ParametricOperator`, evaluated by ``estimator(mu)``,

    .. math::
        \gamma(\mu) = \|B(\mu)\|_{\mathcal L(U,V')} =
        \sup_{u \in U \setminus \{0\}}\sup_{v \in V \setminus \{0\}}
        \frac{|\langle B(\mu)u, v \rangle_{V'\times V}|}{\|u\|_U\,\|v\|_V}.
    """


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
