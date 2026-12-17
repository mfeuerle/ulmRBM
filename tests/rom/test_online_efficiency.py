"""Tests for the `OnlineEfficiencyWarning`: issued where a reduced-order model computes in the full dimension in the online phase, and only there."""

import warnings

import numpy as np
import pytest

from ulmRBM.fom import GalerkinFOM, ParametricGalerkinOperator, StationaryTimeSteppingGalerkinFOM
from ulmRBM.rom import OnlineEfficiencyWarning, GalerkinROM, StationaryTimeSteppingGalerkinROM
from ulmRBM.rom.estimators import ExactStability, ExactContinuity, ResidualStateEstimator, ResidualOutputEstimator, StabilityDualError, ExactDualError, TimeSteppingResidualStateEstimator
from ulmRBM.solver import DirectSolver
from ulmRBM.products import MatrixInnerProduct
from ulmRBM.affine import AffineLinear
from tests.problems import StationaryProblem
from tests.fom.test_timestepping import SCHEMES
from tests.rom.common import SNAPSHOT_MUS, TEST_MUS


def make_fom(problem, U=None, constants='analytic'):
    """Galerkin model with the inner product ``U`` (default: the one of ``problem``) and analytic or eigenvalue-based constants."""
    if constants == 'analytic':
        kwargs = dict(stability=lambda mu, op: problem.stability(mu), continuity=lambda mu, op: problem.continuity(mu))
    else:
        kwargs = dict(stability=constants, continuity=constants)
    return GalerkinFOM(problem.B, problem.f, problem.U if U is None else U, l=problem.l, coercive=True, solver=DirectSolver(), **kwargs)


def parametric(M):
    """The inner product of the matrix ``M``, but flagged parameter-dependent."""
    return MatrixInnerProduct(AffineLinear([lambda mu: 0.5, lambda mu: 0.5], [M, M]), solver=DirectSolver())


def assert_warns_here(record, match):
    """The online efficiency warnings in ``record`` all match, and they point to this file (not into the package)."""
    record = [w for w in record if issubclass(w.category, OnlineEfficiencyWarning)]
    assert record and all(match in str(w.message) and w.filename == __file__ for w in record), [(str(w.message), w.filename) for w in record]


@pytest.fixture
def problem():
    return StationaryProblem(galerkin=True)


@pytest.fixture
def silent():
    """Raise on any online efficiency warning."""
    with warnings.catch_warnings():
        warnings.simplefilter('error', OnlineEfficiencyWarning)
        yield


class TestExactConstants:

    @pytest.mark.parametrize("estimator", [ExactStability, ExactContinuity])
    @pytest.mark.parametrize("method", ['direct', 'iterative', 'estimate'])
    def test_eigenvalue_problem_warns(self, problem, estimator, method):
        fom = make_fom(problem, constants=method)
        with pytest.warns(OnlineEfficiencyWarning) as record:
            estimator(fom)
        assert_warns_here(record, f"{estimator.__name__} is not online-efficient")

    @pytest.mark.parametrize("estimator", [ExactStability, ExactContinuity])
    def test_analytic_constants_are_silent(self, problem, estimator, silent):
        estimator(make_fom(problem))


class TestDualErrors:

    def test_exact_dual_error_warns(self, problem):
        with pytest.warns(OnlineEfficiencyWarning) as record:
            ExactDualError(make_fom(problem))
        assert_warns_here(record, "ExactDualError is not online-efficient")

    def test_stability_dual_error_with_parametric_inner_product_warns(self, problem):
        fom = make_fom(problem, U=parametric(problem.MU))
        with pytest.warns(OnlineEfficiencyWarning) as record:
            StabilityDualError(ExactStability(fom))
        assert_warns_here(record, "StabilityDualError is not online-efficient")

    def test_stability_dual_error_is_silent(self, problem, silent):
        StabilityDualError(ExactStability(make_fom(problem)))


class TestStationaryModel:

    def make_rom(self, fom):
        stability = ExactStability(fom)
        rom = GalerkinROM(fom, ResidualStateEstimator(stability, ExactContinuity(fom)), ResidualOutputEstimator(StabilityDualError(stability)))
        rom.add_basis(np.column_stack([fom.solve(mu) for mu in SNAPSHOT_MUS]))
        return rom

    def test_efficient_model_is_silent(self, problem, silent):
        """With analytic constants and a fixed inner product, building and evaluating the model issues no warning."""
        rom = self.make_rom(make_fom(problem))
        for mu in TEST_MUS:
            rom.error_bound(mu, aub=True, rub=True, alb=True, rlb=True)
            rom.output_error_bound(mu, rub=True)

    def test_relative_bound_without_reduced_inner_product_warns(self, problem):
        """The dual of a matrix inner product has no reduced matrix, so the norm of the reduced solution is computed in the full dimension."""
        rom = self.make_rom(make_fom(problem, U=problem.U.dual))
        with warnings.catch_warnings():
            warnings.simplefilter('error', OnlineEfficiencyWarning)
            rom.error_bound(TEST_MUS[0])  # the absolute bound needs no norm of the reduced solution
        with pytest.warns(OnlineEfficiencyWarning) as record:
            rom.error_bound(TEST_MUS[0], rub=True)
        assert_warns_here(record, "relative error bound is not online-efficient")


class TestTimeSteppingModel:

    def make_rom(self, heat_problem, W):
        LI, LE, b, t = SCHEMES['implicit_euler'](heat_problem.A, heat_problem.M, heat_problem.f, (0, heat_problem.T), heat_problem.K)
        LI = ParametricGalerkinOperator(LI, W, stability=lambda mu, op: 1.0, coercive=True)
        LE = ParametricGalerkinOperator(LE, W, continuity=lambda mu, op: 1.0)
        fom = StationaryTimeSteppingGalerkinFOM(LI, LE, b, heat_problem.u0, t)
        rom = StationaryTimeSteppingGalerkinROM(fom, TimeSteppingResidualStateEstimator(ExactStability(LI), ExactContinuity(LE)))
        rom.add_basis(fom.solve(1.0).u[:, [2, -1]])
        return rom

    def test_efficient_model_is_silent(self, heat_problem, silent):
        rom = self.make_rom(heat_problem, heat_problem.W)
        rom.error_bound(1.3, rub=True)

    def test_parametric_inner_product_warns(self, heat_problem):
        W = parametric(heat_problem.M)
        with pytest.warns(OnlineEfficiencyWarning) as record:
            self.make_rom(heat_problem, W)
        assert_warns_here(record, "residual of the reduced-order model is not online-efficient")

    def test_relative_bound_without_reduced_inner_product_warns(self, heat_problem):
        rom = self.make_rom(heat_problem, heat_problem.W.dual)
        with pytest.warns(OnlineEfficiencyWarning) as record:
            rom.error_bound(1.3, rub=True)
        assert_warns_here(record, "relative error bound is not online-efficient")
