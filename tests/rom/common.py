"""Helpers shared by the tests of the reduced-order models and their estimators."""

import numpy as np

from ulmRBM.affine import AffineLinear
from ulmRBM.rom.estimators import ExactStability, ExactContinuity
from ulmRBM.rom._following import _BasisFollower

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


class BasisRecorder(_BasisFollower):
    """Follower that applies each change of its basis at once, evaluated at the parameter ``mu``, to compare it with the basis of the model."""

    def __init__(self, mu):
        self.mu = mu
        super().__init__()

    def add_basis(self, basis):
        basis = basis(self.mu) if isinstance(basis, AffineLinear) else basis
        self.W = basis if self.W is None else np.hstack([self.W, basis])

    def rotate_basis(self, rotation):
        self.W = self.W @ rotation

    def reset_basis(self):
        self.W = None

    def assemble(self):
        pass
