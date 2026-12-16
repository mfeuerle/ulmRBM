"""Helpers shared by the tests of the reduced-order models and their estimators."""

import numpy as np

from ulmRBM.rom.estimators import ExactStability, ExactContinuity

SNAPSHOT_MUS = np.array([[0.5, 0.5], [2.0, 1.0], [1.0, 2.0]])
TEST_MUS = np.array([[0.8, 1.3], [1.7, 0.6], [1.2, 1.9], [0.6, 1.6]])
"""Parameters different from the snapshot parameters, such that the reduced solutions are not exact."""


def count_calls(obj, name):
    """Replace the method ``name`` of ``obj`` by a spy; returns the list of arguments of all calls."""
    calls, method = [], getattr(obj, name)

    def spy(*args, **kwargs):
        calls.append(args)
        return method(*args, **kwargs)

    setattr(obj, name, spy)
    return calls


class CountingStability(ExactStability):
    def enrich(self, mu):
        self.calls = getattr(self, 'calls', 0) + 1
        super().enrich(mu)


class CountingContinuity(ExactContinuity):
    def enrich(self, mu):
        self.calls = getattr(self, 'calls', 0) + 1
        super().enrich(mu)
