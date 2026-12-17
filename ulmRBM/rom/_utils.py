r"""
Small helpers shared by the reduced-order models and their estimators.
"""

from __future__ import annotations

__all__ = [
    'OnlineEfficiencyWarning',
]

import os
from warnings import warn

import numpy as np


_LIBRARY: tuple[str] = (os.path.dirname(os.path.dirname(os.path.abspath(__file__))),)
r"""Path of the package, passed as ``skip_file_prefixes`` to `warnings.warn`, such that warnings point to the first line of code outside the package."""


class OnlineEfficiencyWarning(UserWarning):
    r"""
    Warning that a part of a reduced-order model is not online-efficient, i.e. its evaluation depends on the dimension of the full-order model.
    
    Issued by ``OnlineEfficiencyWarning.issue(what, reason)``, such that it points to the code of the user. It is shown by default. To suppress it, e.g. for an exact reference, use ``warnings.filterwarnings('ignore', category=OnlineEfficiencyWarning)``.
    """
    
    def __init__(self, what: str, reason: str):
        r"""

        Parameters
        ----------
        what
            The part that is not online-efficient, e.g. ``"ExactDualError"``.
        reason
            Why, e.g. ``"it solves a full-order system in each evaluation"``.
        """
        super().__init__(f"{what} is not online-efficient, as {reason}.")
    
    @classmethod
    def issue(cls, what: str, reason: str):
        r"""
        Issue the warning, pointing to the first line of code outside the package.
        
        Parameters
        ----------
        what, reason
            See `__init__`.
        """
        warn(cls(what, reason), skip_file_prefixes=_LIBRARY)


def _quotient(a: float | np.ndarray, b: float | np.ndarray, default: float) -> float | np.ndarray:
    r"""
    Elementwise quotient :math:`a/b`.
    
    Parameters
    ----------
    a, b
        Numerator and denominator, broadcastable.
    default
        Value where :math:`b` is not positive.
    
    Returns
    -------
    The quotient, a float for scalar ``a`` and ``b``.
    """
    a, b = np.broadcast_arrays(a, b)
    q = np.full(a.shape, default, dtype=float)
    np.divide(a, b, out=q, where=b > 0)
    return q if q.ndim > 0 else float(q)
