"""Tests for the evaluators of norms of affine expressions."""

import warnings

import numpy as np
import pytest

from ulmRBM.fom import FOM, GalerkinFOM, PrimalDualFOM, PrimalDualGalerkinFOM
from ulmRBM.rom import ROM, GalerkinROM, PrimalDualROM, PrimalDualGalerkinROM
from ulmRBM.rom.estimators import SCMStability, SCMContinuity, ResidualStateEstimator, ResidualOutputEstimator, PrimalDualResidualOutputEstimator, StabilityDualError, ExactDualError, StabilityEstimator, ExactStability, ExactContinuity
from ulmRBM.solver import DirectSolver
from ulmRBM.products import EuclideanInnerProduct
from ulmRBM.affine import AffineLinear
from tests.problems import StationaryProblem, as_dense
from ulmRBM.rom.estimators._norms import _AffineNormEvaluator, _FullNormEvaluator
from tests.rom.common import SNAPSHOT_MUS, TEST_MUS, count_calls, CountingStability, CountingContinuity


@pytest.mark.parametrize("evaluator", [_AffineNormEvaluator, _FullNormEvaluator])
@pytest.mark.parametrize("dual", [False, True])
class TestNormEvaluator:
    """Norm of the primal residual ``f - B W x`` in ``V'`` and of the dual residual ``l - B^T W x`` in ``U'``."""

    @pytest.fixture
    def setup(self, evaluator, dual):
        """Evaluator, function computing the norm for a basis ``W`` with dense matrices, and the dimension."""
        problem = StationaryProblem(galerkin=False)
        if dual:
            norm = evaluator(problem.U.dual, problem.l, problem.B.T)
            M, g, A = problem.MU, problem.l_dense, lambda mu: problem.B_dense(mu).T
        else:
            norm = evaluator(problem.V.dual, problem.f, problem.B)
            M, g, A = problem.MV, problem.f_dense, problem.B_dense
        def exact(mu, W=None, x=None):
            r = g(mu) if x is None else g(mu) - A(mu) @ (W @ x)
            return np.sqrt(r @ np.linalg.solve(M, r))
        return norm, exact, problem.n

    @pytest.mark.parametrize("evaluate_always", [True, False])
    def test_basis_changes(self, setup, rng, evaluate_always):
        """The norm is correct after a sequence of basis changes, evaluated after each change or only at the end."""
        norm, exact, n = setup
        W = np.zeros((n, 0))
        changes = [('add', 2), ('rotate', 2), ('add', 1), ('rotate', 3), ('add', 2)]
        for i, (change, N) in enumerate(changes):
            if change == 'add':
                new = rng.standard_normal((n, N))
                norm.add_basis(new)
                W = np.hstack([W, new])
            else:
                Q = rng.standard_normal((N, N))
                norm.rotate_basis(Q)
                W = W @ Q
            if evaluate_always or i == len(changes) - 1:
                for mu in TEST_MUS:
                    x = rng.standard_normal(W.shape[1])
                    np.testing.assert_allclose(norm(mu, x), exact(mu, W, x), rtol=1e-6)
                    np.testing.assert_allclose(norm(mu), exact(mu), rtol=1e-6)

    def test_computes_only_when_needed(self, setup, rng, monkeypatch):
        """Basis changes are merged and computed once, by the first evaluation or by ``assemble``."""
        norm, _, n = setup
        calls = []
        def spy(name):
            original = getattr(type(norm), name)
            monkeypatch.setattr(norm, name, lambda *args: (calls.append(name), original(norm, *args)))
        for name in ('_reset_basis', '_add_basis', '_rotate_basis'):
            spy(name)
        norm.reset_basis()
        norm.add_basis(rng.standard_normal((n, 2)))
        norm.rotate_basis(rng.standard_normal((2, 2)))
        norm.add_basis(rng.standard_normal((n, 1)))
        norm.rotate_basis(rng.standard_normal((3, 3)))
        assert calls == []
        norm(TEST_MUS[0], np.ones(3))
        assert calls == ['_reset_basis', '_add_basis', '_rotate_basis']
        norm(TEST_MUS[1], np.ones(3))
        norm.assemble()
        assert len(calls) == 3
        norm.add_basis(rng.standard_normal((n, 1)))
        norm.assemble()
        assert calls[3:] == ['_add_basis']


class TestSeveralColumns:
    """The norm evaluators evaluate the norm for each column of ``g``, with the corresponding column of ``x``."""

    @pytest.mark.parametrize("evaluator", [_AffineNormEvaluator, _FullNormEvaluator])
    def test_columns(self, evaluator, rng):
        problem = StationaryProblem(galerkin=False)
        g = AffineLinear(problem.l.theta, [np.column_stack([l_q, 2 * l_q + 1]) for l_q in problem.l_terms])
        single = [evaluator(problem.U.dual, AffineLinear(problem.l.theta, [G[:, i] for G in g.data]), problem.B.T) for i in range(2)]
        both = evaluator(problem.U.dual, g, problem.B.T)
        W, Q = rng.standard_normal((problem.n, 3)), rng.standard_normal((3, 3))
        for norm in single + [both]:
            norm.add_basis(W)
            norm.rotate_basis(Q)
        x = rng.standard_normal((3, 2))
        for mu in TEST_MUS:
            values = both(mu, x)
            assert values.shape == (2,)
            np.testing.assert_allclose(values, [single[i](mu, x[:, i]) for i in range(2)], rtol=1e-10)
            np.testing.assert_allclose(both(mu), [single[i](mu) for i in range(2)], rtol=1e-10)
