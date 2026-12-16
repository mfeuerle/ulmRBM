r"""
Mechanics shared by all reduced-order models: the residual provided to the error estimators and the evaluation of error bounds.
"""

from __future__ import annotations

__all__ = [
]

from abc import abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from warnings import warn

from ulmRBM.core import Mu

from .._following import _FollowableBasis, _BasisFollower
from .._utils import _quotient
from .._estimators import ErrorEstimator, EfficientErrorEstimator


def _bounds(estimator: ErrorEstimator | None, name: str, norm: Callable[..., float], args: tuple,
            aub: bool, rub: bool, alb: bool, rlb: bool) -> float | np.ndarray | dict:
    r"""
    The requested bounds of the ``name`` estimator for the reduced solution ``args`` (passed on as ``estimator.upper_bound(*args)``), each computed only once and only if needed.
    
    ``norm(*args)`` evaluates the norm :math:`\|w_N(\mu)\|` of the reduced quantity. The relative bounds are :math:`\Delta(\mu) / (\|w_N(\mu)\| - \Delta(\mu))` (infinite if :math:`\Delta(\mu) \geq \|w_N(\mu)\|`) and :math:`\delta(\mu) / (\|w_N(\mu)\| + \Delta(\mu))`.
    """
    if estimator is None:
        raise ValueError(f"No {name} estimator was given to the reduced-order model.")
    if not (aub or rub or alb or rlb):
        raise ValueError("At least one of 'aub', 'rub', 'alb' or 'rlb' must be True.")
    if (alb or rlb) and not isinstance(estimator, EfficientErrorEstimator):
        raise ValueError(f"{estimator.__class__.__name__} provides no lower bound.")
    if aub or rub or rlb: delta = estimator.upper_bound(*args)
    if alb or rlb: delta_lower = estimator.lower_bound(*args)
    if rub or rlb: w = norm(*args)
    bounds = {}
    if aub: bounds['aub'] = delta
    if rub: bounds['rub'] = _quotient(delta, w - delta, np.inf)
    if alb: bounds['alb'] = delta_lower
    if rlb: bounds['rlb'] = _quotient(delta_lower, w + delta, 0.0)
    return next(iter(bounds.values())) if len(bounds) == 1 else bounds


def _connect_estimator(model: _ResidualProvider[Mu], estimator: ErrorEstimator[Mu] | None, name: str, kind: type) -> ErrorEstimator[Mu] | None:
    r"""Connect ``estimator`` to ``model`` after checking that it is of the given ``kind``, see `ErrorEstimator.rom`. Returns the estimator, ``None`` if it is ``None``."""
    if estimator is None:
        return None
    if not isinstance(estimator, kind):
        raise ValueError(f"The {name} estimator must be a {kind.__name__}, got {estimator.__class__.__name__}.")
    estimator.rom = model
    return estimator


class _ResidualProvider(_FollowableBasis[Mu]):
    r"""
    Base class for reduced-order models that provide the dual norm of their residual to residual-based error estimators.
    
    The evaluator of the residual follows the basis. It is only built if an estimator requires it, see `_require_residual`. Subclasses implement `_make_residual`.
    """
    
    _residual_evaluator: _BasisFollower[Mu] | None = None
    r"""Evaluator of the dual norm of the residual, set up by `_require_residual`."""
    
    @abstractmethod
    def _make_residual(self) -> _BasisFollower[Mu]:
        r"""Build the evaluator of the dual norm of the residual."""
        ...
    
    def _require_residual(self):
        r"""Set up the evaluator of the dual norm of the residual, to ensure it is precomputed during the offline phase. Called by residual-based estimators when linked to the model. Calling it again does nothing."""
        if self._residual_evaluator is None:
            self._residual_evaluator = self._make_residual()
            self._add_follower(self._residual_evaluator)
    
    @property
    def _residual(self) -> _BasisFollower[Mu]:
        r"""Evaluator of the dual norm of the residual. If it was not required by `_require_residual` before, it is set up now with a warning, as its offline computations then happen in the online phase."""
        if self._residual_evaluator is None:
            warn("The residual of the reduced-order model is used without being required before, so it is set up during the online phase. Call '_require_residual' when linking the estimator to keep the offline/online decomposition.", UserWarning)
            self._require_residual()
        return self._residual_evaluator
