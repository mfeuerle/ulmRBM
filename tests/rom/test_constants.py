"""Tests for the constant estimators in :mod:`ulmRBM.rom`.

All estimators are checked via `EstimatorContract` on Galerkin and Petrov-Galerkin operators with
analytically known constants (`tests.problems.StationaryProblem`). The affine terms of these problems are
positive semi-definite with positive coefficients, which is the assumption of the Min/Max-Theta estimators.
"""

import warnings

import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.optimize import OptimizeResult

from ulmRBM.fom import ParametricOperator, ParametricGalerkinOperator
from ulmRBM.rom.estimators import StabilityEstimator, ContinuityEstimator, ExactStability, ExactContinuity, MinThetaStability, MaxThetaContinuity, SCMStability, SCMContinuity, greedy_estimator
from ulmRBM.affine import AffineLinear
from ulmRBM.products import EuclideanInnerProduct
from ulmRBM.rom.estimators._constants import _scm
from ulmRBM.rom.estimators._constants._scm import _solve_lp
from ulmRBM.rom.estimators._mixins import _TwoSided
from ulmRBM.rom.estimators._enrichable import _Enrichable
from tests.problems import StationaryProblem, parameter_grid, THETA

TRAIN = parameter_grid(5)
TEST = parameter_grid(4) + 0.1
RTOL = 1e-6


@pytest.fixture(params=['galerkin', 'galerkin-inf-sup', 'petrov-galerkin'])
def kind(request):
    """Galerkin operators are flagged ``coercive`` except for ``'galerkin-inf-sup'`` (same constants, as the problem is symmetric positive definite)."""
    return request.param


@pytest.fixture
def problem(kind):
    return StationaryProblem(galerkin=kind != 'petrov-galerkin')


@pytest.fixture
def operator(problem, kind):
    if problem.galerkin:
        return ParametricGalerkinOperator(problem.B, problem.U, stability='direct', continuity='direct',
                                          coercive=kind == 'galerkin')
    return ParametricOperator(problem.B, problem.U, problem.V, stability='direct', continuity='direct')


def nonsymmetric_operator(coercive: bool):
    r"""Galerkin operator :math:`B(\mu) = G (\operatorname{diag}(s(\mu)) + S(\mu)) G^T` with skew-symmetric :math:`S(\mu)`, whose coercivity constant is :math:`\min_i s_i(\mu)`."""
    problem = StationaryProblem(galerkin=True)
    rng = np.random.default_rng(5)
    terms = []
    for s_q in problem.s_terms:
        S = rng.standard_normal((problem.n, problem.n))
        terms.append(problem.G @ (np.diag(s_q) + 0.3 * (S - S.T)) @ problem.G.T)
    B = AffineLinear(THETA, terms)
    op = ParametricGalerkinOperator(B, problem.U, stability='direct', continuity='direct', coercive=coercive)
    return op, problem


class RequiresCoerciveGalerkin:
    """Min/Max-Theta estimators are not applicable to the ``'galerkin-inf-sup'`` operators."""

    @pytest.fixture
    def operator(self, operator):
        if isinstance(operator, ParametricGalerkinOperator) and not operator.coercive:
            pytest.skip("Min/Max-Theta requires coercive Galerkin operators.")
        return operator


class EstimatorContract:
    """Tests valid for all estimators. Subclasses define `make` and the estimated `constant`."""

    constant: str  # 'stability' or 'continuity'

    def make(self, operator):
        raise NotImplementedError

    def exact(self, problem, mu):
        return getattr(problem, self.constant)(mu)

    @pytest.fixture
    def estimator(self, operator):
        estimator = self.make(operator)
        for mu in TRAIN[::6]:
            estimator.enrich(mu)
        return estimator

    def test_operator(self, operator):
        assert self.make(operator).B is operator

    def test_rigorous_bound(self, estimator, problem):
        for mu in TEST:
            if self.constant == 'stability':
                assert isinstance(estimator, StabilityEstimator)
                assert 0 <= estimator._lower_bound(mu) <= self.exact(problem, mu) * (1 + RTOL)
                assert estimator(mu) == estimator._lower_bound(mu)
            else:
                assert isinstance(estimator, ContinuityEstimator)
                assert estimator._upper_bound(mu) >= self.exact(problem, mu) * (1 - RTOL)
                assert estimator(mu) == estimator._upper_bound(mu)

    def test_efficient_bounds_enclose_constant(self, estimator, problem):
        assert isinstance(estimator, _TwoSided)
        for mu in TEST:
            lb, ub, exact = estimator._lower_bound(mu), estimator._upper_bound(mu), self.exact(problem, mu)
            assert lb <= exact * (1 + RTOL) and exact <= ub * (1 + RTOL)
            assert estimator.bounds(mu, lower=True, upper=True) == (lb, ub)
            assert estimator.bounds(mu, lower=True) == lb and estimator.bounds(mu, upper=True) == ub
            abs_err, rel_err = estimator.error_bounds(mu, abs=True, rel=True)
            np.testing.assert_allclose([abs_err, rel_err], [ub - lb, (ub - lb) / lb], rtol=1e-12, atol=1e-14)
            assert estimator.indicator(mu) == rel_err

    def test_exact_at_sampled_parameters(self, estimator, problem):
        for mu in TRAIN[::6]:
            np.testing.assert_allclose(estimator(mu), self.exact(problem, mu), rtol=RTOL)

    def test_improves_with_updates(self, operator):
        estimator = self.make(operator)
        estimator.enrich(TRAIN[0])
        before = max(estimator.indicator(mu) for mu in TEST)
        for mu in TRAIN[1::3]:
            estimator.enrich(mu)
        assert max(estimator.indicator(mu) for mu in TEST) <= before * (1 + 1e-10)


class OfflineEstimatorContract(EstimatorContract):
    """Estimators that require offline samples before evaluation."""

    def test_counts_updates(self, operator):
        estimator = self.make(operator)
        assert estimator.num_samples == 0
        estimator.enrich(TRAIN[0])
        estimator.enrich(TRAIN[1])
        assert estimator.num_samples == 2

    def test_skips_known_parameters(self, operator):
        """A parameter already used is skipped, also with other parameters in between and for numpy arrays with the same entries."""
        estimator = self.make(operator)
        for mu in [TRAIN[0], TRAIN[1], TRAIN[0], TRAIN[0].copy()]:
            estimator.enrich(mu)
        assert estimator.num_samples == 2

    def test_requires_update(self, operator):
        with pytest.raises(RuntimeError):
            self.make(operator)._lower_bound(TEST[0])

    def test_rejects_parametric_inner_products(self, problem):
        U = problem.U
        Up = type(U)(AffineLinear([lambda mu: mu[0], 1.0], [problem.MU, problem.MU]))
        op = ParametricGalerkinOperator(problem.B, Up, coercive=True) if problem.galerkin else ParametricOperator(problem.B, Up, problem.V)
        with pytest.raises(ValueError):
            estimator = self.make(op)
            estimator.enrich(TRAIN[0])


class TestExactStability(EstimatorContract):
    constant = 'stability'

    def make(self, operator):
        return ExactStability(operator)

    def test_zero_error(self, estimator):
        exact = estimator(TEST[0])
        assert estimator.indicator(TEST[0]) == 0.0
        assert estimator.bounds(TEST[0], lower=True, upper=True) == (exact, exact)
        assert estimator.error_bounds(TEST[0], abs=True, rel=True) == (0.0, 0.0)


def test_parameters_compared_by_value():
    """Samples are recognized by their values; arrays are stored as copies, so changing them in place gives a new sample."""
    estimator = _Enrichable()
    estimator.enrich([0.5, 1.0])
    estimator.enrich([0.5, 1.0])
    assert estimator.num_samples == 1
    mu = np.array([0.7, 1.2])
    estimator.enrich(mu)
    mu[0] = 0.8
    estimator.enrich(mu)
    estimator.enrich(np.array([0.7, 1.2]))
    assert estimator.num_samples == 3


class TestExactContinuity(TestExactStability):
    constant = 'continuity'

    def make(self, operator):
        return ExactContinuity(operator)


class TestThetaStability(RequiresCoerciveGalerkin, OfflineEstimatorContract):
    constant = 'stability'

    def make(self, operator):
        return MinThetaStability(operator)

    def test_exact_for_single_affine_term(self):
        r"""For :math:`B(\mu) = \theta(\mu) B_1`, the constant scales exactly with :math:`\theta(\mu)`."""
        B = AffineLinear([lambda mu: mu[0] * mu[1]], [np.diag([1.0, 2.0, 3.0])])
        op = ParametricGalerkinOperator(B, EuclideanInnerProduct(3), stability='direct', continuity='direct', coercive=True)
        estimator = self.make(op)
        estimator.enrich(TRAIN[0])
        for mu in TEST:
            np.testing.assert_allclose(estimator._lower_bound(mu), getattr(op, self.constant)(mu), rtol=1e-10)
            np.testing.assert_allclose(estimator._upper_bound(mu), getattr(op, self.constant)(mu), rtol=1e-10)

    def test_rejects_sign_changing_coefficients(self):
        B = AffineLinear([lambda mu: mu], [np.eye(2)])
        estimator = self.make(ParametricGalerkinOperator(B, EuclideanInnerProduct(2), stability='direct', continuity='direct', coercive=True))
        estimator.enrich(1.0)
        with pytest.raises(ValueError):
            estimator._lower_bound(-1.0)


    def test_rejects_non_coercive_galerkin(self):
        op, _ = nonsymmetric_operator(coercive=False)
        with pytest.raises(ValueError, match="coercive"):
            self.make(op)

    def test_coercivity_of_nonsymmetric_operator(self):
        op, problem = nonsymmetric_operator(coercive=True)
        estimator = MinThetaStability(op)
        for mu in TRAIN[::6]:
            estimator.enrich(mu)
        for mu in TEST:
            assert estimator._lower_bound(mu) <= problem.stability(mu) * (1 + RTOL) <= estimator._upper_bound(mu) * (1 + 2 * RTOL)


class TestThetaContinuity(TestThetaStability):
    constant = 'continuity'

    def make(self, operator):
        return MaxThetaContinuity(operator)

    def test_rejects_non_coercive_galerkin(self):
        op, _ = nonsymmetric_operator(coercive=True)
        with pytest.raises(ValueError, match="symmetric"):
            self.make(op)
        problem = StationaryProblem(galerkin=True)
        with pytest.raises(ValueError, match="coercive"):
            self.make(ParametricGalerkinOperator(problem.B, problem.U))

    test_coercivity_of_nonsymmetric_operator = None


@pytest.mark.slow
class TestSCMStability(OfflineEstimatorContract):
    constant = 'stability'

    @pytest.fixture(params=['direct', 'iterative'])
    def eigenvalues(self, request):
        return request.param

    @pytest.fixture
    def operator(self, operator, eigenvalues):
        self._eigenvalues = eigenvalues
        return operator

    def make(self, operator):
        estimator = SCMStability(operator, TRAIN, Me=10, Mp=10, eigenvalues=getattr(self, '_eigenvalues', 'direct'))
        estimator._eigsh_options['rng'] = 0  # reproducible start vectors of the iterative eigenvalue solver
        return estimator

    def test_estimate_box_constraints(self, operator, problem):
        """With estimated (wider) box constraints, the bounds are still rigorous."""
        estimator_class = SCMStability if self.constant == 'stability' else SCMContinuity
        estimator = estimator_class(operator, TRAIN, Me=10, Mp=10, eigenvalues='estimate')
        for mu in TRAIN[::6]:
            estimator.enrich(mu)
        for mu in TEST:
            assert estimator._lower_bound(mu) <= self.exact(problem, mu) * (1 + RTOL) <= estimator._upper_bound(mu) * (1 + 2 * RTOL)

    def test_without_sample_eigenvectors(self, operator, problem):
        """Without eigenvectors at the samples (custom constant without eigenvector), the bounds stay rigorous."""
        operator._stability_method = operator._continuity_method = lambda mu, op: self.exact(problem, mu)
        estimator = self.make(operator)
        for mu in TRAIN[::6]:
            estimator.enrich(mu)
        assert estimator._W.shape[1] == 0
        for mu in TEST:
            assert estimator._lower_bound(mu) <= self.exact(problem, mu) * (1 + RTOL) <= estimator._upper_bound(mu) * (1 + 2 * RTOL)

    def test_invalid_eigenvalue_method(self, operator):
        with pytest.raises(ValueError):
            SCMStability(operator, TRAIN, eigenvalues='foo')

    def test_box_eigenvectors(self, operator, problem):
        """The eigenvectors of the box constraints sharpen the bound from the other side, the linear program is not affected."""
        estimator, reference = self.make(operator), self.make(operator)
        for est in (estimator, reference):
            est.enrich(TRAIN[0])
        assert len(estimator._Y_UB) > 1
        reference._Y_UB = reference._Y_UB[-1:]  # only the sample
        improved = False
        for mu in TEST:
            lb, ub, exact = estimator._lower_bound(mu), estimator._upper_bound(mu), self.exact(problem, mu)
            lb_ref, ub_ref = reference._lower_bound(mu), reference._upper_bound(mu)
            assert lb <= exact * (1 + RTOL) and exact <= ub * (1 + RTOL)
            if self.constant == 'stability':
                np.testing.assert_allclose(lb, lb_ref, rtol=1e-3)
                assert ub <= ub_ref * (1 + RTOL)
                improved |= ub < 0.999 * ub_ref
            else:
                np.testing.assert_allclose(ub, ub_ref, rtol=1e-3)
                assert lb >= lb_ref * (1 - RTOL)
                improved |= lb > 1.001 * lb_ref
        if self.constant == 'continuity' or not estimator._coercive_branch:  # no improvement for the coercivity constant of this problem
            assert improved

    def test_warm_start_changing_eigenvector(self, rng):
        """The exact constants are correct, even if the eigenvector of the nearest parameter is orthogonal to the wanted one (here in another decoupled block)."""
        def block(smallest, largest, m=30):
            Q = np.linalg.qr(rng.standard_normal((m, m)))[0]
            return Q * np.concatenate([[smallest], np.linspace(2, 3, m - 2), [largest]]) @ Q.T
        B1 = block_diag(block(1, 4), block(2, 3))
        B2 = block_diag(block(2, 3), block(1, 4))
        B = AffineLinear([(lambda mu: mu[0], B1), (lambda mu: mu[1], B2)])
        op = ParametricGalerkinOperator(B, EuclideanInnerProduct(60), coercive=True)
        mus = np.array([[1, 0.1], [0.1, 1]])
        estimator = (SCMStability if self.constant == 'stability' else SCMContinuity)(op, mus)
        for mu in mus:
            estimator.enrich(mu)
        exact = [np.linalg.eigvalsh(mu[0] * B1 + mu[1] * B2)[0 if self.constant == 'stability' else -1] for mu in mus]
        np.testing.assert_allclose(estimator._sigmas, exact, rtol=RTOL)

    def test_failed_linear_program(self, operator, monkeypatch):
        """If the linear program cannot be solved, a warning is issued and the trivial bound is used."""
        estimator = self.make(operator)
        estimator.enrich(TRAIN[0])
        monkeypatch.setattr('ulmRBM.rom.estimators._constants._scm.highspy', None)  # the scipy path
        monkeypatch.setattr('ulmRBM.rom.estimators._constants._scm.linprog', lambda *args, **kwargs: OptimizeResult(status=4, message='failed', fun=None))
        with pytest.warns(RuntimeWarning, match="linear program"):
            assert estimator(TEST[0]) == (0.0 if self.constant == 'stability' else np.inf)
            estimator.enrich(TRAIN[1])
        monkeypatch.undo()
        assert 0 < estimator(TEST[0]) < np.inf

    @pytest.mark.parametrize("coercive", [True, False])
    def test_nonsymmetric_operator(self, coercive):
        """Coercivity (``coercive=True``, stability only) and inf-sup / continuity constants (squared Petrov-Galerkin branch with :math:`V = U`)."""
        op, problem = nonsymmetric_operator(coercive)
        estimator = self.make(op)
        exact = (lambda mu: problem.stability(mu)) if coercive and self.constant == 'stability' else (lambda mu: getattr(op, self.constant)(mu))
        for mu in TRAIN[::6]:
            estimator.enrich(mu)
            np.testing.assert_allclose(estimator(mu), exact(mu), rtol=RTOL)
        for mu in TEST:
            assert estimator._lower_bound(mu) <= exact(mu) * (1 + RTOL) <= estimator._upper_bound(mu) * (1 + 2 * RTOL)


@pytest.mark.slow
class TestSCMContinuity(TestSCMStability):
    constant = 'continuity'

    def make(self, operator):
        estimator = SCMContinuity(operator, TRAIN, Me=10, Mp=10, eigenvalues=getattr(self, '_eigenvalues', 'direct'))
        estimator._eigsh_options['rng'] = 0  # reproducible start vectors of the iterative eigenvalue solver
        return estimator


def test_solve_lp_with_equality():
    """The equality constraint restricts the minimum: min y_1 s.t. y_1 + y_2 = 1, y in [-1, 1]^2 is 0."""
    c = np.array([1.0, 0.0])
    bounds = np.array([[-1.0, 1.0], [-1.0, 1.0]])
    no_ub = (np.zeros((0, 2)), np.zeros(0))
    assert _solve_lp(c, *no_ub, bounds) == pytest.approx(-1.0)
    assert _solve_lp(c, *no_ub, bounds, A_eq=np.array([[1.0, 1.0]]), b_eq=np.array([1.0])) == pytest.approx(0.0)


@pytest.mark.skipif(_scm.highspy is None, reason="highspy is not installed")
def test_solve_lp_highspy_matches_scipy(monkeypatch):
    """highspy and scipy.optimize.linprog give the same minimum, also with equality constraints and infeasibility."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        k, m = int(rng.integers(2, 6)), int(rng.integers(0, 20))
        args = (rng.standard_normal(k), -rng.random((m, k)), -0.1 * rng.random(m), np.tile([-5.0, 5.0], (k, 1)))
        eq = (np.ones((1, k)), np.ones(1))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            fast = [_solve_lp(*args), _solve_lp(*args, *eq)]
            monkeypatch.setattr(_scm, 'highspy', None)
            slow = [_solve_lp(*args), _solve_lp(*args, *eq)]
            monkeypatch.undo()
        for a, b in zip(fast, slow):
            assert (a is None and b is None) or a == pytest.approx(b, abs=1e-10)


@pytest.mark.parametrize("estimator_class, coercive, symmetric, expected", [
    (SCMStability, True, True, True), (SCMStability, True, False, True), (SCMStability, False, True, False),
    (SCMContinuity, True, True, True), (SCMContinuity, True, False, False), (SCMContinuity, False, True, False)])
def test_scm_branch(estimator_class, coercive, symmetric, expected):
    """The :math:`Q`-term (coercive) branch is used for coercive stability and symmetric coercive continuity."""
    problem = StationaryProblem(galerkin=True)
    op = ParametricGalerkinOperator(problem.B, problem.U, coercive=coercive, symmetric=symmetric)
    estimator = estimator_class(op, TRAIN)
    assert estimator._coercive_branch == expected
    assert estimator._eval_theta(TRAIN[0]).size == (3 if expected else 6)
    assert not estimator_class(ParametricOperator(problem.B, problem.U, problem.U), TRAIN)._coercive_branch


class TestGreedyEstimator(RequiresCoerciveGalerkin):

    @pytest.mark.parametrize("estimator_class", [MinThetaStability, MaxThetaContinuity])
    def test_reaches_tolerance(self, operator, estimator_class):
        estimator = estimator_class(operator)
        tol = 0.5
        flag, err, idx = greedy_estimator(estimator, TRAIN, N=len(TRAIN), tol=tol)
        assert flag == 0
        assert err[-1] <= tol
        assert max(estimator.indicator(mu) for mu in TRAIN) <= tol
        assert len(set(idx)) == len(idx) == estimator.num_samples

    def test_maximum_number_of_updates(self, operator):
        estimator = MinThetaStability(operator)
        flag, err, idx = greedy_estimator(estimator, TRAIN, N=2, tol=0.0)
        assert flag == 1
        assert estimator.num_samples == 2 and len(idx) == 2
        assert np.isnan(err[-1])

    def test_training_set_exhausted(self, operator):
        estimator = MinThetaStability(operator)
        flag, _, idx = greedy_estimator(estimator, TRAIN[:3], N=10, tol=-1.0)
        assert flag == 2
        assert sorted(idx) == [0, 1, 2]

    def test_callback(self, operator):
        calls = []
        greedy_estimator(MinThetaStability(operator), TRAIN, N=3, tol=0.0, callback=lambda est, mu: calls.append(mu))
        assert len(calls) == 3
