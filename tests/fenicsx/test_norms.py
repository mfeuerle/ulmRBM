"""Tests for :mod:`ulmRBM.fenicsx.norms`: the dual space-time norms against dense reference matrices."""

import numpy as np
import pytest

pytest.importorskip("dolfinx")

from ulmRBM.core import NO_MU
from ulmRBM.solver import DirectSolver
from ulmRBM.products import SchurInnerProduct
from ulmRBM.fenicsx import norms, SpaceTimeKey, FEniCSxSpaceWithDirichletBCs
from ulmRBM.fenicsx.problems import simple_heat

SPACE, TIME = SpaceTimeKey.SPACE, SpaceTimeKey.TIME


@pytest.fixture(scope='module')
def space():
    return simple_heat(3, 4)[2]


def _matrix(U, KEY, ip):
    M = ip(FEniCSxSpaceWithDirichletBCs(U.space[KEY], []), bcs=False)._M(NO_MU)
    return M[:, U.dofs[KEY]][U.dofs[KEY], :].toarray()


@pytest.mark.parametrize('dual', [SPACE, TIME])
def test_dual_norm(space, dual):
    """'h10 dual' is M X^{-1} M with the H^1_0 matrix X and the L^2 matrix M; matrix and inverse are exact."""
    U = space
    other = TIME if dual == SPACE else SPACE
    ip = norms.space_time(U, [{SPACE: 'l2', TIME: 'l2'}, {dual: 'h10 dual', other: 'h10'}], solver=DirectSolver())
    assert isinstance(ip, SchurInnerProduct)

    M, X = {K: _matrix(U, K, norms.l2) for K in SpaceTimeKey}, {K: _matrix(U, K, norms.h10) for K in SpaceTimeKey}
    factor = {dual: M[dual] @ np.linalg.solve(X[dual], M[dual]), other: X[other]}
    ref = np.kron(M[SPACE], M[TIME]) + np.kron(factor[SPACE], factor[TIME])

    I = np.eye(ip.shape[0])
    np.testing.assert_allclose(ip.riesz(NO_MU, I), ref, rtol=1e-10, atol=1e-12 * np.abs(ref).max())
    np.testing.assert_allclose(ip.dual.riesz(NO_MU, I), np.linalg.inv(ref), rtol=1e-8, atol=1e-10 * np.abs(np.linalg.inv(ref)).max())


def test_without_dual_is_matrix(space):
    ip = norms.space_time(space, [{SPACE: 'h10', TIME: 'l2'}], solver=DirectSolver())
    assert not isinstance(ip, SchurInnerProduct)


def test_end_has_no_dual(space):
    with pytest.raises(ValueError):
        norms.space_time(space, [{SPACE: 'l2', TIME: 'end dual'}])
