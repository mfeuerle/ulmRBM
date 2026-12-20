"""Tests for the mixins of the estimators: evaluation, bounds, indicator and the training of composed estimators."""

import numpy as np
import pytest

from ulmRBM.fom import ParametricGalerkinOperator
from ulmRBM.rom.estimators import StabilityEstimator, ContinuityEstimator, StabilityDualError, ExactStability, greedy_estimator
from ulmRBM.rom.estimators._enrichable import _Enrichable
from ulmRBM.rom.estimators._mixins import _TwoSided, _Assessable
from tests.problems import StationaryProblem


@pytest.fixture
def operator():
    problem = StationaryProblem(galerkin=True)
    return ParametricGalerkinOperator(problem.B, problem.U, stability='direct', continuity='direct', coercive=True)


class Tangents(StabilityEstimator, _TwoSided, _Enrichable):
    """Bounds of ``sigma(mu) = mu**2`` on ``[0, 1]`` from the samples: tangents below, secants above. No operator."""

    def __init__(self):
        pass

    def _lower_bound(self, mu):
        return max([0.0] + [2 * s * mu - s * s for s in self._samples or []])

    def _upper_bound(self, mu):
        samples = self._samples or []
        lo = [s for s in samples if s <= mu]
        hi = [s for s in samples if s >= mu]
        if not lo or not hi:
            return np.inf
        a = max(lo)
        b = min(hi)
        return a * a + (a + b) * (mu - a)


class Interval(ContinuityEstimator, _TwoSided):
    """Fixed bounds ``[lower, upper]``."""

    def __init__(self, lower, upper):
        self.lower = lower
        self.upper = upper

    def _lower_bound(self, mu):
        return self.lower

    def _upper_bound(self, mu):
        return self.upper


def test_value_is_the_bound_of_the_family():
    assert Interval(2.0, 3.0)(0.0) == 3.0
    estimator = Tangents()
    estimator.enrich(0.5)
    assert estimator(0.75) == estimator._lower_bound(0.75)


def test_bounds():
    estimator = Interval(2.0, 3.0)
    assert estimator.bounds(0.0, lower=True) == 2.0
    assert estimator.bounds(0.0, upper=True) == 3.0
    assert estimator.bounds(0.0, lower=True, upper=True) == (2.0, 3.0)
    with pytest.raises(ValueError, match="At least one"):
        estimator.bounds(0.0)


def test_error_bounds():
    estimator = Interval(2.0, 3.0)
    assert estimator.error_bounds(0.0, abs=True) == 1.0
    assert estimator.error_bounds(0.0, rel=True) == 0.5
    assert estimator.error_bounds(0.0, abs=True, rel=True) == (1.0, 0.5)
    with pytest.raises(ValueError, match="At least one"):
        estimator.error_bounds(0.0)


def test_relative_error_bounds_without_sign():
    """Relative to the smallest |q| in [lower, upper]: infinite if 0 lies in between, 0 for equal bounds."""
    assert Interval(-3.0, -2.0).error_bounds(0.0, rel=True) == 0.5
    assert Interval(-1.0, 1.0).error_bounds(0.0, rel=True) == np.inf
    assert Interval(0.0, 1.0).error_bounds(0.0, rel=True) == np.inf
    assert Interval(-np.inf, -2.0).error_bounds(0.0, rel=True) == np.inf
    assert Interval(0.0, 0.0).error_bounds(0.0, rel=True) == 0.0


def test_bounds_compute_only_what_is_requested():
    class Counting(Interval):
        calls = []

        def _upper_bound(self, mu):
            self.calls.append(mu)
            return super()._upper_bound(mu)

    estimator = Counting(2.0, 3.0)
    estimator.bounds(0.0, lower=True)
    assert estimator.calls == []
    estimator.bounds(0.0, upper=True)
    assert estimator.calls == [0.0]


def test_infinite_and_equal_bounds():
    no_samples = Tangents()
    assert no_samples.bounds(0.5, lower=True, upper=True) == (0.0, np.inf)
    assert no_samples.error_bounds(0.5, abs=True, rel=True) == (np.inf, np.inf)
    assert Interval(0.0, 0.0).error_bounds(0.0, abs=True, rel=True) == (0.0, 0.0)
    assert Interval(np.inf, np.inf).error_bounds(0.0, abs=True, rel=True) == (0.0, 0.0)
    assert Interval(0.0, 1.0).error_bounds(0.0, rel=True) == np.inf


def test_indicator_is_relative_error_bound():
    estimator = Tangents()
    estimator.enrich(0.5)
    estimator.enrich(1.0)
    assert estimator.indicator(0.75) == estimator.error_bounds(0.75, rel=True)


def test_exact(operator):
    exact = ExactStability(operator)
    mu = np.array([0.7, 1.1])
    value = exact(mu)
    assert value == operator.stability(mu)
    assert exact.indicator(mu) == 0.0
    assert exact.bounds(mu, lower=True, upper=True) == (value, value)
    assert exact.error_bounds(mu, abs=True, rel=True) == (0.0, 0.0)
    exact.enrich(mu)  # nothing to gain, but fits every composed estimator
    assert isinstance(exact, _Enrichable)


def test_greedy_trains_composed_estimator():
    """The indicator and the enrichment of a composed estimator are the ones of its components."""
    stability = Tangents()
    dual_error = StabilityDualError.__new__(StabilityDualError)  # composed of the stability estimator only
    dual_error._stability = stability
    assert isinstance(dual_error, _Assessable) and isinstance(dual_error, _Enrichable)
    grid = np.concatenate([[0.1, 1.0], np.linspace(0.1, 1.0, 20)[1:-1]])  # the ends first: the upper bound is infinite outside the samples
    flag, err, idx = greedy_estimator(dual_error, grid, N=20, tol=0.5)
    assert flag == 0 and err[-1] <= 0.5
    assert stability.num_samples == len(idx)
    assert max(stability.indicator(mu) for mu in grid) <= 0.5


def test_greedy_tie_break_among_infinite_indicators():
    """Among infinite relative error bounds, the largest absolute one is selected."""
    class Pointwise(ContinuityEstimator, _TwoSided, _Enrichable):
        def __init__(self, gaps):
            self.gaps = gaps

        def _lower_bound(self, mu):
            return 0.0

        def _upper_bound(self, mu):
            return self.gaps[mu]

    estimator = Pointwise({0: 1.0, 1: 3.0, 2: 2.0})
    estimator.enrich(0)  # an existing sample: the greedy selects by the indicator from the start
    flag, err, idx = greedy_estimator(estimator, [0, 1, 2], N=2, tol=0.0)
    assert list(idx) == [1, 2]  # all relative bounds are infinite; without the tie-break, 0 would come first


def test_greedy_requires_indicator_and_enrichment(operator):
    class Plain(StabilityEstimator):
        def _lower_bound(self, mu):
            return 1.0

    class NoEnrich(StabilityEstimator, _TwoSided):
        def _lower_bound(self, mu):
            return 1.0

        def _upper_bound(self, mu):
            return 2.0

    for estimator in [Plain(operator), NoEnrich(operator)]:
        with pytest.raises(TypeError, match="cannot be trained"):
            greedy_estimator(estimator, [0.5], N=1)


def test_composed_estimator_fails_where_component_lacks_capability():
    class Bare(StabilityEstimator):
        def __init__(self):
            pass

        def _lower_bound(self, mu):
            return 1.0

    dual_error = StabilityDualError.__new__(StabilityDualError)
    dual_error._stability = Bare()
    with pytest.raises(AttributeError, match="indicator"):
        dual_error.indicator(0.5)
    with pytest.raises(AttributeError, match="enrich"):
        dual_error.enrich(0.5)
