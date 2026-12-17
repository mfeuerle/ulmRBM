"""Tests for :mod:`ulmRBM.core`."""

import numpy as np
import scipy as sp
import pytest

from ulmRBM.core import TrivialParametric, NO_MU, wrap_linear, wrap_scalar, unwrap, _same_mu, _copy_mu


class TestTrivialParametric:

    def test_returns_data_for_any_parameter(self):
        A = np.eye(3)
        p = TrivialParametric(A)
        assert p(NO_MU) is A
        assert p(1.0) is A
        assert p() is A

    def test_delegates_attributes_to_data(self):
        A = sp.sparse.csr_array(np.arange(6.0).reshape(2, 3))
        p = TrivialParametric(A)
        assert p.shape == (2, 3)
        assert p.nnz == A.nnz


@pytest.mark.parametrize("value", [np.ones(3), np.eye(2), sp.sparse.eye_array(2), sp.sparse.linalg.aslinearoperator(np.eye(2))])
def test_wrap_linear_wraps_vectors_and_matrices(value):
    wrapped = wrap_linear(value)
    assert isinstance(wrapped, TrivialParametric)
    assert unwrap(wrapped) is value


@pytest.mark.parametrize("value", [2, 2.5, np.float64(3.0)])
def test_wrap_scalar_wraps_numbers(value):
    wrapped = wrap_scalar(value)
    assert isinstance(wrapped, TrivialParametric)
    assert wrapped(1.0) == value


def test_wrappers_pass_through_other_objects():
    func = lambda mu: mu
    assert wrap_linear(func) is func
    assert wrap_scalar(func) is func
    assert unwrap(func) is func


class Point:
    """Parameter type comparing by value."""

    def __init__(self, x):
        self.x = x

    def __eq__(self, other):
        return isinstance(other, Point) and self.x == other.x


@pytest.mark.parametrize('mu1, mu2, same', [
    (0.5, 0.5, True),
    (0.5, 1.5, False),
    (np.array([1.0, 2.0]), np.array([1.0, 2.0]), True),
    (np.array([1.0, 2.0]), np.array([1.0, 3.0]), False),
    ([1.0, 2.0], [1.0, 2.0], True),
    ([1.0, 2.0], [1.0, 2.0, 3.0], False),
    (Point(1), Point(1), True),
    (Point(1), Point(2), False),
    (None, None, True),
    ({'a': np.ones(2)}, {'a': np.ones(2)}, False),  # comparison fails
])
def test_same_mu(mu1, mu2, same):
    assert _same_mu(mu1, mu2) is same


def test_same_mu_identity():
    mu = {'a': np.ones(2)}
    assert _same_mu(mu, mu)


def test_copy_mu():
    mu = np.array([1.0, 2.0])
    stored = _copy_mu(mu)
    mu[0] = 5.0
    assert not _same_mu(stored, mu)
    other = Point(1)
    assert _copy_mu(other) is other
