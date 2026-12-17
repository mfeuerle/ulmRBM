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
from ulmRBM.rom._following import _BasisFollower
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
            if isinstance(x, str):  # minimizer of the normal equations
                AW = A(mu) @ W
                x = np.linalg.lstsq(AW.T @ np.linalg.solve(M, AW), AW.T @ np.linalg.solve(M, g(mu)), rcond=None)[0]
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

    def test_affine_basis(self, setup, rng):
        r"""The norm is correct for a basis :math:`W(\mu) = \mu_0 W_1 + W_2` affine in :math:`\mu`, after adding and rotating columns."""
        norm, exact, n = setup
        theta = lambda mu: mu[0]
        W1, W2 = np.zeros((n, 0)), np.zeros((n, 0))
        for change, N in [('add', 2), ('rotate', 2), ('add', 1)]:
            if change == 'add':
                new1, new2 = rng.standard_normal((n, N)), rng.standard_normal((n, N))
                norm.add_basis(AffineLinear([theta, 1.0], [new1, new2]))
                W1, W2 = np.hstack([W1, new1]), np.hstack([W2, new2])
            else:
                Q = rng.standard_normal((N, N))
                norm.rotate_basis(Q)
                W1, W2 = W1 @ Q, W2 @ Q
        for mu in TEST_MUS:
            x = rng.standard_normal(W1.shape[1])
            np.testing.assert_allclose(norm(mu, x), exact(mu, mu[0] * W1 + W2, x), rtol=1e-6)
            np.testing.assert_allclose(norm(mu), exact(mu), rtol=1e-6)
            np.testing.assert_allclose(norm(mu, 'min'), exact(mu, mu[0] * W1 + W2, 'min'), rtol=1e-6)

    def test_affine_basis_needs_same_coefficient_functions(self, setup, rng):
        """Columns with other coefficient functions than the basis cannot be added."""
        norm, _, n = setup
        norm.add_basis(AffineLinear([lambda mu: mu[0]], [rng.standard_normal((n, 1))]))
        norm(TEST_MUS[0], np.ones(1))
        norm.add_basis(AffineLinear([lambda mu: mu[0]], [rng.standard_normal((n, 1))]))
        with pytest.raises(ValueError, match="other affine coefficient functions"):
            norm(TEST_MUS[0], np.ones(2))

    def test_minimum(self, setup, rng):
        """With ``x='min'``, the norm is the minimum over all x, also after basis changes, for a linearly dependent basis and for an empty basis."""
        norm, exact, n = setup
        for mu in TEST_MUS:
            np.testing.assert_allclose(norm(mu, 'min'), exact(mu), rtol=1e-10)
        W1, W2, Q = rng.standard_normal((n, 2)), rng.standard_normal((n, 1)), rng.standard_normal((3, 3))
        norm.add_basis(W1)
        norm.add_basis(W2)
        norm.rotate_basis(Q)
        norm.add_basis(W1[:, :1] + W2)  # linearly dependent
        W = np.hstack([np.hstack([W1, W2]) @ Q, W1[:, :1] + W2])
        for mu in TEST_MUS:
            value = norm(mu, 'min')
            np.testing.assert_allclose(value, exact(mu, W, 'min'), rtol=1e-6)
            assert value < exact(mu)
            assert value <= norm(mu, rng.standard_normal(4))
        norm.reset_basis()
        np.testing.assert_allclose(norm(TEST_MUS[0], 'min'), exact(TEST_MUS[0]), rtol=1e-10)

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


class _ColumnRecorder(_BasisFollower):
    """Follower that records the merged columns passed to ``_add_basis``."""

    def _reset_basis(self):
        self.added = []

    def _add_basis(self, basis):
        self.added.append(basis)

    def _rotate_basis(self, rotation):
        pass


class TestMergedColumns:
    r"""Columns added to a follower are merged into one extension by `assemble`, term by term if they are affine in :math:`\mu`."""

    def test_affine_columns(self, rng):
        r"""Columns with the same coefficient functions give one affine block :math:`W(\mu) = \sum_q \theta_q(\mu) [W_q^1, W_q^2]`."""
        theta = lambda mu: mu[0]
        W1, W2 = rng.standard_normal((5, 2)), rng.standard_normal((5, 1))
        follower = _ColumnRecorder()
        follower.add_basis(AffineLinear([theta, 1.0], [W1, 2 * W1]))
        follower.add_basis(AffineLinear([theta, 1.0], [W2, 2 * W2]))
        follower.assemble()
        [merged] = follower.added
        assert len(merged) == 2
        for mu in TEST_MUS:
            np.testing.assert_allclose(merged(mu), (mu[0] + 2) * np.hstack([W1, W2]))

    def test_constant_columns(self, rng):
        """Constant columns, also wrapped as an affine expression with a constant coefficient, are merged into one block."""
        W1, W2 = rng.standard_normal((5, 2)), rng.standard_normal((5, 1))
        follower = _ColumnRecorder()
        follower.add_basis(W1)
        follower.add_basis(AffineLinear([1.0], [W2]))
        follower.assemble()
        [merged] = follower.added
        np.testing.assert_allclose(merged(TEST_MUS[0]), np.hstack([W1, W2]))

    def test_other_coefficient_functions(self, rng):
        """Columns with other coefficient functions cannot be merged term by term."""
        follower = _ColumnRecorder()
        follower.add_basis(rng.standard_normal((5, 2)))
        follower.add_basis(AffineLinear([lambda mu: mu[0]], [rng.standard_normal((5, 1))]))
        with pytest.raises(ValueError, match="other affine coefficient functions"):
            follower.assemble()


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
            np.testing.assert_allclose(both(mu, 'min'), [single[i](mu, 'min') for i in range(2)], rtol=1e-8)
