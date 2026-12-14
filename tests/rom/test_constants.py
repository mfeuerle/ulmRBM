"""Tests for the constant estimators in :mod:`ulmRBM.rom`.

All estimators are checked via `EstimatorContract` on Galerkin and Petrov-Galerkin operators with
analytically known constants (`tests.problems.StationaryProblem`). The affine terms of these problems are
positive semi-definite with positive coefficients, which is the assumption of the Min-Theta estimators.
"""

import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.optimize import OptimizeResult

from ulmRBM.fom import ParametricOperator, ParametricGalerkinOperator, FOM, GalerkinFOM
from ulmRBM.rom import (
    StabilityEstimator, ContinuityEstimator, EfficientConstantEstimator, OutputConstantEstimator,
    ExactStability, ExactContinuity, ThetaStability, ThetaContinuity, SCMStability, SCMContinuity,
    ExactOutput, StabilityOutput, greedy_constant_estimator,
    NaturalNormSCM, NaturalNormSCMStability, NaturalNormSCMOutput,
)
from ulmRBM.solver import DirectSolver
from ulmRBM.products import MatrixInnerProduct
from ulmRBM.affine import AffineLinear
from ulmRBM.products import EuclideanInnerProduct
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
    """Min-Theta estimators are not applicable to the ``'galerkin-inf-sup'`` operators."""

    @pytest.fixture
    def operator(self, operator):
        if isinstance(operator, ParametricGalerkinOperator) and not operator.coercive:
            pytest.skip("Min-Theta requires coercive Galerkin operators.")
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
            estimator.update(mu)
        return estimator

    def test_counts_updates(self, operator):
        estimator = self.make(operator)
        assert estimator.n == 0
        estimator.update(TRAIN[0])
        estimator.update(TRAIN[1])
        assert estimator.n == 2
        assert estimator.B is operator

    def test_rigorous_bound(self, estimator, problem):
        for mu in TEST:
            if self.constant == 'stability':
                assert isinstance(estimator, StabilityEstimator)
                assert 0 <= estimator.lower_bound(mu) <= self.exact(problem, mu) * (1 + RTOL)
                assert estimator(mu) == estimator.lower_bound(mu)
            else:
                assert isinstance(estimator, ContinuityEstimator)
                assert estimator.upper_bound(mu) >= self.exact(problem, mu) * (1 - RTOL)
                assert estimator(mu) == estimator.upper_bound(mu)

    def test_efficient_bounds_enclose_constant(self, estimator, problem):
        assert isinstance(estimator, EfficientConstantEstimator)
        for mu in TEST:
            lb, ub, exact = estimator.lower_bound(mu), estimator.upper_bound(mu), self.exact(problem, mu)
            assert lb <= exact * (1 + RTOL) and exact <= ub * (1 + RTOL)
            rel, abs_ = estimator.error_bound(mu, rel=True, abs=True)
            np.testing.assert_allclose(abs_, abs(ub - lb), rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(rel, abs(ub - lb) / lb, rtol=1e-12, atol=1e-14)
            assert estimator.error_bound(mu) == rel
            assert estimator.error_bound(mu, rel=False, abs=True) == abs_

    def test_exact_at_sampled_parameters(self, estimator, problem):
        for mu in TRAIN[::6]:
            np.testing.assert_allclose(estimator(mu), self.exact(problem, mu), rtol=RTOL)

    def test_improves_with_updates(self, operator):
        estimator = self.make(operator)
        estimator.update(TRAIN[0])
        before = max(estimator.error_bound(mu) for mu in TEST)
        for mu in TRAIN[1::3]:
            estimator.update(mu)
        assert max(estimator.error_bound(mu) for mu in TEST) <= before * (1 + 1e-10)


class OfflineEstimatorContract(EstimatorContract):
    """Estimators that require offline samples before evaluation."""

    def test_requires_update(self, operator):
        with pytest.raises(RuntimeError):
            self.make(operator).lower_bound(TEST[0])

    def test_rejects_parametric_inner_products(self, problem):
        U = problem.U
        Up = type(U)(AffineLinear([lambda mu: mu[0], 1.0], [problem.MU, problem.MU]))
        op = ParametricGalerkinOperator(problem.B, Up, coercive=True) if problem.galerkin else ParametricOperator(problem.B, Up, problem.V)
        with pytest.raises(ValueError):
            estimator = self.make(op)
            estimator.update(TRAIN[0])


class TestExactStability(EstimatorContract):
    constant = 'stability'

    def make(self, operator):
        return ExactStability(operator)

    def test_zero_error(self, estimator):
        assert estimator.error_bound(TEST[0]) == 0.0
        assert estimator.error_bound(TEST[0], abs=True) == (0.0, 0.0)


class TestExactContinuity(TestExactStability):
    constant = 'continuity'

    def make(self, operator):
        return ExactContinuity(operator)


class TestThetaStability(RequiresCoerciveGalerkin, OfflineEstimatorContract):
    constant = 'stability'

    def make(self, operator):
        return ThetaStability(operator)

    def test_exact_for_single_affine_term(self):
        r"""For :math:`B(\mu) = \theta(\mu) B_1`, the constant scales exactly with :math:`\theta(\mu)`."""
        B = AffineLinear([lambda mu: mu[0] * mu[1]], [np.diag([1.0, 2.0, 3.0])])
        op = ParametricGalerkinOperator(B, EuclideanInnerProduct(3), stability='direct', continuity='direct', coercive=True)
        estimator = self.make(op)
        estimator.update(TRAIN[0])
        for mu in TEST:
            np.testing.assert_allclose(estimator.lower_bound(mu), getattr(op, self.constant)(mu), rtol=1e-10)
            np.testing.assert_allclose(estimator.upper_bound(mu), getattr(op, self.constant)(mu), rtol=1e-10)

    def test_rejects_sign_changing_coefficients(self):
        B = AffineLinear([lambda mu: mu], [np.eye(2)])
        estimator = self.make(ParametricGalerkinOperator(B, EuclideanInnerProduct(2), stability='direct', continuity='direct', coercive=True))
        estimator.update(1.0)
        with pytest.raises(ValueError):
            estimator.lower_bound(-1.0)


    def test_rejects_non_coercive_galerkin(self):
        op, _ = nonsymmetric_operator(coercive=False)
        with pytest.raises(ValueError, match="coercive"):
            self.make(op)

    def test_coercivity_of_nonsymmetric_operator(self):
        op, problem = nonsymmetric_operator(coercive=True)
        estimator = ThetaStability(op)
        for mu in TRAIN[::6]:
            estimator.update(mu)
        for mu in TEST:
            assert estimator.lower_bound(mu) <= problem.stability(mu) * (1 + RTOL) <= estimator.upper_bound(mu) * (1 + 2 * RTOL)


class TestThetaContinuity(TestThetaStability):
    constant = 'continuity'

    def make(self, operator):
        return ThetaContinuity(operator)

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
        return SCMStability(operator, TRAIN, Me=10, Mp=10, eigenvalues=getattr(self, '_eigenvalues', 'direct'))

    def test_estimate_box_constraints(self, operator, problem):
        """With estimated (wider) box constraints, the bounds are still rigorous."""
        estimator_class = SCMStability if self.constant == 'stability' else SCMContinuity
        estimator = estimator_class(operator, TRAIN, Me=10, Mp=10, eigenvalues='estimate')
        for mu in TRAIN[::6]:
            estimator.update(mu)
        for mu in TEST:
            assert estimator.lower_bound(mu) <= self.exact(problem, mu) * (1 + RTOL) <= estimator.upper_bound(mu) * (1 + 2 * RTOL)

    def test_invalid_eigenvalue_method(self, operator):
        with pytest.raises(ValueError):
            SCMStability(operator, TRAIN, eigenvalues='foo')

    def test_box_eigenvectors(self, operator, problem):
        """The eigenvectors of the box constraints sharpen the bound from the other side, the linear program is not affected."""
        estimator, reference = self.make(operator), self.make(operator)
        for est in (estimator, reference):
            est.update(TRAIN[0])
        assert len(estimator._Y_UB) > 1
        reference._Y_UB = reference._Y_UB[-1:]  # only the sample
        improved = False
        for mu in TEST:
            lb, ub, exact = estimator.lower_bound(mu), estimator.upper_bound(mu), self.exact(problem, mu)
            lb_ref, ub_ref = reference.lower_bound(mu), reference.upper_bound(mu)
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
            estimator.update(mu)
        exact = [np.linalg.eigvalsh(mu[0] * B1 + mu[1] * B2)[0 if self.constant == 'stability' else -1] for mu in mus]
        np.testing.assert_allclose(estimator._sigmas, exact, rtol=RTOL)

    def test_failed_linear_program(self, operator, monkeypatch):
        """If the linear program cannot be solved, a warning is issued and the trivial bound is used."""
        estimator = self.make(operator)
        estimator.update(TRAIN[0])
        monkeypatch.setattr('ulmRBM.rom._constants._scm.linprog', lambda *args, **kwargs: OptimizeResult(status=4, message='failed', fun=None))
        with pytest.warns(RuntimeWarning, match="linear program"):
            assert estimator(TEST[0]) == (0.0 if self.constant == 'stability' else np.inf)
            estimator.update(TRAIN[1])
        monkeypatch.undo()
        assert 0 < estimator(TEST[0]) < np.inf

    @pytest.mark.parametrize("coercive", [True, False])
    def test_nonsymmetric_operator(self, coercive):
        """Coercivity (``coercive=True``, stability only) and inf-sup / continuity constants (squared Petrov-Galerkin branch with :math:`V = U`)."""
        op, problem = nonsymmetric_operator(coercive)
        estimator = self.make(op)
        exact = (lambda mu: problem.stability(mu)) if coercive and self.constant == 'stability' else (lambda mu: getattr(op, self.constant)(mu))
        for mu in TRAIN[::6]:
            estimator.update(mu)
            np.testing.assert_allclose(estimator(mu), exact(mu), rtol=RTOL)
        for mu in TEST:
            assert estimator.lower_bound(mu) <= exact(mu) * (1 + RTOL) <= estimator.upper_bound(mu) * (1 + 2 * RTOL)


@pytest.mark.slow
class TestSCMContinuity(TestSCMStability):
    constant = 'continuity'

    def make(self, operator):
        return SCMContinuity(operator, TRAIN, Me=10, Mp=10, eigenvalues=getattr(self, '_eigenvalues', 'direct'))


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


class TestGreedyConstantEstimator(RequiresCoerciveGalerkin):

    @pytest.mark.parametrize("estimator_class", [ThetaStability, ThetaContinuity])
    def test_reaches_tolerance(self, operator, estimator_class):
        estimator = estimator_class(operator)
        tol = 0.5
        flag, err, idx = greedy_constant_estimator(estimator, TRAIN, N=len(TRAIN), tol=tol)
        assert flag == 0
        assert err[-1] <= tol
        assert max(estimator.error_bound(mu) for mu in TRAIN) <= tol
        assert len(set(idx)) == len(idx) == estimator.n

    def test_maximum_number_of_updates(self, operator):
        estimator = ThetaStability(operator)
        flag, err, idx = greedy_constant_estimator(estimator, TRAIN, N=2, tol=0.0)
        assert flag == 1
        assert estimator.n == 2 and len(idx) == 2
        assert np.isnan(err[-1])

    def test_training_set_exhausted(self, operator):
        estimator = ThetaStability(operator)
        flag, _, idx = greedy_constant_estimator(estimator, TRAIN[:3], N=10, tol=-1.0)
        assert flag == 2
        assert sorted(idx) == [0, 1, 2]

    def test_callback(self, operator):
        calls = []
        greedy_constant_estimator(ThetaStability(operator), TRAIN, N=3, tol=0.0, callback=lambda est, mu: calls.append(mu))
        assert len(calls) == 3


def make_fom(problem, l=None, U=None):
    """Full-order model of ``problem`` with analytic stability constant."""
    kwargs = dict(l=problem.l if l is None else l, stability=lambda mu, B: problem.stability(mu), solver=DirectSolver())
    U = problem.U if U is None else U
    if problem.galerkin:
        return GalerkinFOM(problem.B, problem.f, U, **kwargs)
    return FOM(problem.B, problem.f, U, problem.V, **kwargs)


class TestOutputEstimators:
    r"""Residual-to-output constant :math:`c_l(\mu) = \|B(\mu)^{-T} l(\mu)^T\|_V \leq \|l(\mu)\|_{U'} / \beta(\mu)`."""

    def exact(self, problem, mu):
        z = np.linalg.solve(problem.B_dense(mu).T, problem.l_dense(mu))
        return np.sqrt(z @ problem.MV @ z)

    def dual_norm_l(self, problem, mu):
        l = problem.l_dense(mu)
        return np.sqrt(l @ np.linalg.solve(problem.MU, l))

    def test_exact_output(self, problem):
        estimator = ExactOutput(make_fom(problem))
        assert isinstance(estimator, OutputConstantEstimator) and isinstance(estimator, EfficientConstantEstimator)
        for mu in TEST:
            np.testing.assert_allclose(estimator(mu), self.exact(problem, mu), rtol=1e-10)
            assert estimator.lower_bound(mu) == estimator.upper_bound(mu) == estimator(mu)
            assert isinstance(estimator(mu), float)
        assert estimator.error_bound(TEST[0]) == 0.0

    @pytest.mark.parametrize("estimator_class", [ExactOutput, StabilityOutput])
    def test_multiple_outputs(self, problem, estimator_class):
        r"""For :math:`l(\mu) \in \mathbb{R}^{n \times p}`, the constant is evaluated for each output separately."""
        l2 = AffineLinear(problem.l.theta, [np.column_stack([l_q, 2 * l_q + 1]) for l_q in problem.l_terms])
        l1 = AffineLinear(problem.l.theta, [2 * l_q + 1 for l_q in problem.l_terms])
        fom, fom1, fom2 = make_fom(problem), make_fom(problem, l=l1), make_fom(problem, l=l2)
        estimators = [estimator_class(f) for f in (fom, fom1, fom2)]
        if estimator_class is StabilityOutput:
            for estimator, f in zip(estimators, (fom, fom1, fom2)):
                estimator._bind_stability(ExactStability(f))
        for mu in TEST[:3]:
            value = estimators[2](mu)
            assert value.shape == (2,)
            np.testing.assert_allclose(value, [estimators[0](mu), estimators[1](mu)], rtol=1e-10)

    def test_stability_output(self, problem):
        fom = make_fom(problem)
        estimator = StabilityOutput(fom, ExactStability(fom))
        assert estimator.online_efficient
        for mu in TEST:
            np.testing.assert_allclose(estimator.dual_norm_output(mu), self.dual_norm_l(problem, mu), rtol=1e-10)
            np.testing.assert_allclose(estimator(mu), self.dual_norm_l(problem, mu) / problem.stability(mu), rtol=1e-10)
            assert estimator(mu) == estimator.upper_bound(mu)

    def test_stability_output_bounds_exact_output(self, problem):
        fom = make_fom(problem)
        exact, stab = ExactOutput(fom), StabilityOutput(fom, ExactStability(fom))
        for mu in TEST:
            assert exact(mu) <= stab(mu) * (1 + 1e-10)

    def test_stability_output_parametric_inner_product(self, problem):
        """Falls back to the non-efficient evaluation of the dual norm."""
        U = MatrixInnerProduct(AffineLinear([lambda mu: mu[0], 1.0], [problem.MU, problem.MU]), solver=DirectSolver())
        fom = make_fom(problem, U=U)
        with pytest.warns(UserWarning, match="not online-efficient"):
            estimator = StabilityOutput(fom)
        assert not estimator.online_efficient
        for mu in TEST[:3]:
            np.testing.assert_allclose(estimator.dual_norm_output(mu), self.dual_norm_l(problem, mu) / np.sqrt(1 + mu[0]), rtol=1e-10)

    def test_stability_output_requires_stability(self, problem):
        fom = make_fom(problem)
        estimator = StabilityOutput(fom)
        with pytest.raises(ValueError, match="stability estimator"):
            estimator(TEST[0])
        with pytest.raises(ValueError, match="stability estimator"):
            estimator._bind_stability(None)
        with pytest.raises(ValueError):
            StabilityOutput(fom, ExactStability(make_fom(problem)))

    def test_stability_output_without_positive_stability(self, problem):
        fom = make_fom(problem)
        zero = ExactStability(FOM(problem.B, problem.f, problem.U, problem.V, l=problem.l, stability=0.0))
        estimator = StabilityOutput(fom)
        estimator.stability = zero
        assert estimator(TEST[0]) == np.inf

    def test_bind_stability_keeps_explicit_estimator(self, problem):
        fom = make_fom(problem)
        own, other = ExactStability(fom), ExactStability(fom)
        estimator = StabilityOutput(fom, own)
        estimator._bind_stability(other)
        assert estimator.stability is own
        estimator = StabilityOutput(fom)
        estimator._bind_stability(other)
        assert estimator.stability is other

    @pytest.mark.parametrize("estimator_class", [ExactOutput, StabilityOutput])
    def test_requires_output_functional(self, problem, estimator_class):
        fom = make_fom(problem)
        fom.l = None
        with pytest.raises(ValueError, match="output functional"):
            estimator_class(fom)


# ---------------------------------------------------------------------------------------------------------------------
# Natural-norm SCM


def natural_norm_tau(op, mu_bar, mu):
    r"""Dense reference :math:`\tau_{\bar\mu}(\mu)`: smallest eigenvalue of :math:`\mathrm{sym}(B(\mu)^T V^{-1} B(\bar\mu))` relative to :math:`B(\bar\mu)^T V^{-1} B(\bar\mu)`."""
    from scipy.linalg import eigh
    from tests.problems import as_dense
    Bb, Bm = as_dense(op.B(mu_bar)), as_dense(op.B(mu))
    Vinv = np.linalg.inv(as_dense(op.V(None)))
    S = Bm.T @ Vinv @ Bb
    return eigh(0.5 * (S + S.T), Bb.T @ Vinv @ Bb, eigvals_only=True)[0]


def two_term_operator(n=12, seed=3):
    r"""Petrov-Galerkin operator :math:`B(\mu) = B_0 + \mu B_1` with a 1-D parameter (:math:`Q = 2`)."""
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((n, n))
    B = AffineLinear([lambda mu: 1.0, lambda mu: mu], [rng.standard_normal((n, n)) + 6 * np.eye(n), rng.standard_normal((n, n))])
    return ParametricOperator(B, MatrixInnerProduct(G @ G.T + n * np.eye(n)), MatrixInnerProduct(np.eye(n)), stability='direct')


class TestNaturalNormSCM:

    @pytest.mark.parametrize("eigenvalues", ['direct', 'iterative'])
    def test_exact_for_two_terms(self, eigenvalues):
        """For Q = 2, the lower bound of every anchor is the exact natural-norm stability factor."""
        op = two_term_operator()
        core = NaturalNormSCM(op, neighbors=None, eigenvalues=eigenvalues)
        for mu_bar in [0.0, 0.5, 1.0]:
            core.update(mu_bar)
        for mu in np.linspace(-0.3, 1.3, 9):
            idx, lb, ub = core.tau_bounds(mu)
            exact = np.array([natural_norm_tau(op, core.anchors[k], mu) for k in idx])
            # iterative: eigenvalue bounds are widened by 10*tol (relative) for safety
            tol = 1e-7 if eigenvalues == 'direct' else 10 * core._eigsh_options['tol'] * 10
            np.testing.assert_allclose(lb, exact, rtol=tol, atol=tol)
            assert np.all(lb <= exact + 1e-12)
            assert np.all(ub >= exact - 1e-8)

    def test_lower_bound_for_more_terms(self, problem, kind):
        """For Q = 3, the bound is rigorous and improves with samples."""
        if kind == 'galerkin':
            pytest.skip("covered by the inf-sup variant")
        op = ParametricOperator(problem.B, problem.U, problem.V)
        core = NaturalNormSCM(op, neighbors=None, eigenvalues='direct')
        core.update(TRAIN[12])
        before = [core.lower_bound(mu) for mu in TEST]
        core.add_sample(TRAIN[0], 0)
        core.add_sample(TRAIN[-1], 0)
        for mu, b in zip(TEST, before):
            exact = natural_norm_tau(op, TRAIN[12], mu)
            assert b <= core.lower_bound(mu) + 1e-12 <= exact + 1e-8
            assert core.upper_bound(mu) >= exact - 1e-8

    def test_warm_start(self):
        """Warm starts change only the start vector of the eigenvalue solver, not the bounds."""
        cores = [NaturalNormSCM(two_term_operator(), neighbors=None, warm_start=w) for w in (True, False)]
        for core in cores:
            for mu_bar in [0.0, 0.1, 0.2]:
                core.update(mu_bar)
        assert cores[0]._anchors[1].v0 is not None and cores[1]._anchors[1].v0 is None
        mus = np.linspace(0, 0.3, 7)
        np.testing.assert_allclose([cores[0].lower_bound(mu) for mu in mus], [cores[1].lower_bound(mu) for mu in mus], rtol=1e-5)

    def test_anchors(self):
        core = NaturalNormSCM(two_term_operator(), eigenvalues='direct')
        with pytest.raises(RuntimeError):
            core.lower_bound(0.5)
        core.update(0.5)
        core.update(0.5)
        assert len(core.anchors) == 1 and core.anchor_index(0.5) == 0 and core.anchor_index(0.4) is None
        np.testing.assert_allclose(core(0.5), 1.0, rtol=1e-10)
        assert core.error_bound(0.7) == 1 - core.lower_bound(0.7)

    def test_nearest_anchors(self):
        core = NaturalNormSCM(two_term_operator(), neighbors=2, eigenvalues='direct')
        for mu_bar in [0.0, 0.3, 0.6, 1.0]:
            core.update(mu_bar)
        idx = core.tau_bounds(0.55)[0]
        assert sorted(idx) == [1, 2]

    def test_greedy(self):
        core = NaturalNormSCM(two_term_operator(), eigenvalues='direct')
        train = np.linspace(0, 1, 21)
        flag, err, idx = greedy_constant_estimator(core, train, N=21, tol=0.5)
        assert flag == 0
        assert min(core.lower_bound(mu) for mu in train) >= 0.5

    def test_rejects_invalid_operators(self, problem):
        Up = MatrixInnerProduct(AffineLinear([lambda mu: mu[0], 1.0], [problem.MV, problem.MV]))
        with pytest.raises(ValueError):
            NaturalNormSCM(ParametricOperator(problem.B, problem.U, Up))
        with pytest.raises(ValueError):
            NaturalNormSCM(two_term_operator(), eigenvalues='foo')


class TestNaturalNormSCMStability(OfflineEstimatorContract):
    constant = 'stability'

    def make(self, operator):
        return NaturalNormSCMStability(operator, neighbors=None, eigenvalues='direct')

    def test_rejects_nonsymmetric_coercive_operators(self):
        op, _ = nonsymmetric_operator(coercive=True)
        with pytest.raises(ValueError, match="coercive"):
            NaturalNormSCMStability(op)

    def test_nonsymmetric_galerkin(self):
        op, _ = nonsymmetric_operator(coercive=False)
        estimator = NaturalNormSCMStability(op, neighbors=None, eigenvalues='direct')
        for mu in TRAIN[::6]:
            estimator.update(mu)
        for mu in TEST:
            assert estimator.lower_bound(mu) <= op.stability(mu) * (1 + RTOL) <= estimator.upper_bound(mu) * (1 + 2 * RTOL)


class TestNaturalNormSCMOutput:

    exact = TestOutputEstimators.exact

    @pytest.fixture
    def fom(self, problem):
        if problem.galerkin:
            return GalerkinFOM(problem.B, problem.f, problem.U, l=problem.l, solver=DirectSolver())
        return FOM(problem.B, problem.f, problem.U, problem.V, l=problem.l, solver=DirectSolver())

    def test_bounds(self, fom, problem):
        estimator = NaturalNormSCMOutput(fom, neighbors=None, eigenvalues='direct')
        assert isinstance(estimator, OutputConstantEstimator) and isinstance(estimator, EfficientConstantEstimator)
        for mu in TRAIN[::6]:
            estimator.update(mu)
            np.testing.assert_allclose(estimator(mu), self.exact(problem, mu), rtol=1e-8)
            np.testing.assert_allclose(estimator.lower_bound(mu), self.exact(problem, mu), rtol=1e-8)
        for mu in TEST:
            exact = self.exact(problem, mu)
            assert estimator.lower_bound(mu) <= exact * (1 + 1e-8) and exact <= estimator(mu) * (1 + 1e-8)
            assert isinstance(estimator(mu), float)

    def test_sharper_than_stability_output(self, fom, problem):
        """With the same anchors, the natural-norm bound is never worse than the inf-sup based one."""
        core = NaturalNormSCM(fom, neighbors=None, eigenvalues='direct')
        out, stab = NaturalNormSCMOutput(core), NaturalNormSCMStability(core)
        for mu in TRAIN[::6]:
            out.update(mu)
        stab.setup()
        via_stability = StabilityOutput(fom, stab)
        for mu in TEST:
            assert out(mu) <= via_stability(mu) * (1 + 1e-10)

    def test_lazy_anchor_values(self, fom):
        """Estimators sharing a core only compute their own anchor values, unless set up explicitly."""
        core = NaturalNormSCM(fom, eigenvalues='direct')
        out, stab = NaturalNormSCMOutput(core), NaturalNormSCMStability(core)
        out.update(TRAIN[0])
        out.update(TRAIN[12])
        assert len(core.anchors) == 2 and len(out._values) == 2 and len(stab._values) == 0
        with pytest.raises(RuntimeError):
            stab.lower_bound(TEST[0])
        stab.update(TRAIN[12])
        assert len(core.anchors) == 2 and len(stab._values) == 1
        stab.setup()
        assert len(stab._values) == 2
        with pytest.raises(ValueError):
            NaturalNormSCMOutput(core, neighbors=3)

    def test_rom_output_error_bound(self, fom, problem):
        from ulmRBM.rom import ROM, GalerkinROM
        out = NaturalNormSCMOutput(fom, eigenvalues='direct')
        rom = (GalerkinROM if problem.galerkin else ROM)(fom, output=out)
        rom.add_basis(np.column_stack([problem.solution(mu) for mu in TRAIN[:2]]))
        rom.orthonormalize()
        for mu in TRAIN[::6]:
            rom.update_estimators(mu, output=True)
        for mu in TEST:
            assert abs(rom.output(mu) - problem.output(mu)) <= rom.output_error_bound(mu) * (1 + 1e-8)
