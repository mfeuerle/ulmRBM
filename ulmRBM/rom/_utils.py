r"""
Small helpers shared by the reduced-order models and their estimators.
"""

from __future__ import annotations

__all__ = [
]

import numpy as np


def _quotient(a: float | np.ndarray, b: float | np.ndarray, default: float) -> float | np.ndarray:
    r"""Elementwise :math:`a/b`, with ``default`` where :math:`b` is not positive."""
    a, b = np.broadcast_arrays(a, b)
    q = np.full(a.shape, default, dtype=float)
    np.divide(a, b, out=q, where=b > 0)
    return q if q.ndim > 0 else float(q)
