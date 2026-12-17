"""Tests for the error estimators and the dual error estimators they are based on."""

import warnings

import numpy as np
import pytest

from ulmRBM.fom import FOM, GalerkinFOM, PrimalDualFOM, PrimalDualGalerkinFOM
from ulmRBM.rom import ROM, GalerkinROM, PrimalDualROM, PrimalDualGalerkinROM
from ulmRBM.rom.estimators import SCMStability, SCMContinuity, ResidualStateEstimator, ResidualOutputEstimator, OrthogonalResidualOutputEstimator, PrimalDualResidualOutputEstimator, StabilityDualError, ExactDualError, StabilityEstimator, ExactStability, ExactContinuity
from ulmRBM.solver import DirectSolver
from ulmRBM.products import EuclideanInnerProduct
from ulmRBM.affine import AffineLinear
from tests.problems import StationaryProblem, as_dense
from tests.rom.common import SNAPSHOT_MUS, TEST_MUS, count_calls, CountingStability, CountingContinuity


class TestResidualStateEstimator:

    @pytest.fixture(params=[True, False], ids=['galerkin', 'petrov-galerkin'])
    def problem(self, request):
        return StationaryProblem(galerkin=request.param)

    def make_rom(self, problem):
        kwargs = dict(stability='direct', continuity='direct', solver=DirectSolver())
        if problem.galerkin:
            rom = GalerkinROM(GalerkinFOM(problem.B, problem.f, problem.U, coercive=True, **kwargs))
        else:
            rom = ROM(FOM(problem.B, problem.f, problem.U, problem.V, **kwargs))
        rom.add_basis(np.column_stack([problem.solution(mu) for mu in SNAPSHOT_MUS]))
        return rom

    @pytest.fixture
    def rom(self, problem):
        return self.make_rom(problem)

    def make(self, rom, continuity=True):
        estimator = ResidualStateEstimator(ExactStability(rom.fom), ExactContinuity(rom.fom) if continuity else None)
        estimator.rom = rom
        return estimator

    def test_bounds(self, problem, rom):
        estimator = self.make(rom)
        assert estimator.rom is rom and estimator.lower_bound_available
        for mu in TEST_MUS:
            u = rom.solve(mu)
            error = rom.fom.U.norm(mu, problem.solution(mu) - rom.reconstruct(mu, u))
            ub, lb = estimator.upper_bound(mu, u), estimator.lower_bound(mu, u)
            assert 0 < lb <= error * (1 + 1e-8) and error <= ub * (1 + 1e-8)
            r = problem.f_dense(mu) - problem.B_dense(mu) @ rom.reconstruct(mu, u)
            r = np.sqrt(r @ np.linalg.solve(problem.MV, r))
            np.testing.assert_allclose([lb, ub], [r / problem.continuity(mu), r / problem.stability(mu)], rtol=1e-6)

    def test_several_estimators(self, rom):
        """Several estimators can belong to the same model."""
        first, second = self.make(rom), self.make(rom, continuity=False)
        u = rom.solve(TEST_MUS[0])
        assert first.rom is second.rom is rom
        assert first.upper_bound(TEST_MUS[0], u) == second.upper_bound(TEST_MUS[0], u)

    def test_vanishing_stability(self, rom):
        class VanishingStability(StabilityEstimator):
            def lower_bound(self, mu):
                return 0.0
        estimator = ResidualStateEstimator(VanishingStability(rom.fom), ExactContinuity(rom.fom))
        estimator.rom = rom
        u = rom.solve(TEST_MUS[0])
        assert estimator.upper_bound(TEST_MUS[0], u) == np.inf

    def test_update(self, rom):
        """The update is passed on to the estimators of the constants."""
        stability = SCMStability(rom.fom, TEST_MUS, eigenvalues='direct')
        continuity = SCMContinuity(rom.fom, TEST_MUS, eigenvalues='direct')
        ResidualStateEstimator(stability, continuity).enrich(TEST_MUS[0])
        assert stability.num_samples == 1 and continuity.num_samples == 1

    def test_known_parameter_is_not_passed_on(self, rom):
        """A parameter already used is skipped by the error estimator itself."""
        stability = CountingStability(rom.fom)
        estimator = ResidualStateEstimator(stability)
        estimator.enrich(TEST_MUS[0])
        estimator.enrich(TEST_MUS[0].copy())
        assert stability.calls == 1

    def test_lower_bound_requires_continuity(self, rom):
        estimator = self.make(rom, continuity=False)
        assert not estimator.lower_bound_available
        with pytest.raises(ValueError, match="lower bound"):
            estimator.lower_bound(TEST_MUS[0], rom.solve(TEST_MUS[0]))

    def test_invalid_use(self, problem, rom):
        estimator = self.make(rom)
        estimator.rom = rom   # the same model again is fine
        other = self.make_rom(problem)
        with pytest.raises(ValueError, match="another reduced-order model"):
            estimator.rom = other
        with pytest.raises(ValueError, match="does not match"):
            ResidualStateEstimator(ExactStability(other.fom)).rom = rom
        with pytest.raises(ValueError, match="belongs to no"):
            ResidualStateEstimator(ExactStability(rom.fom)).upper_bound(TEST_MUS[0], np.ones(3))


class TestResidualOutputEstimator:

    @pytest.fixture(params=[True, False], ids=['galerkin', 'petrov-galerkin'])
    def problem(self, request):
        return StationaryProblem(galerkin=request.param)

    def make_fom(self, problem, l=None):
        kwargs = dict(l=problem.l if l is None else l, stability='direct', continuity='direct', solver=DirectSolver())
        if problem.galerkin:
            return GalerkinFOM(problem.B, problem.f, problem.U, coercive=True, **kwargs)
        return FOM(problem.B, problem.f, problem.U, problem.V, **kwargs)

    @pytest.fixture
    def rom(self, problem):
        fom = self.make_fom(problem)
        rom = (GalerkinROM if problem.galerkin else ROM)(fom)
        rom.add_basis(np.column_stack([problem.solution(mu) for mu in SNAPSHOT_MUS]))
        return rom

    @pytest.mark.parametrize("kind", ['stability', 'exact'])
    def test_several_outputs(self, problem, kind):
        l2 = AffineLinear(problem.l.theta, [np.column_stack([l_q, 2 * l_q + 1]) for l_q in problem.l_terms])
        l1 = AffineLinear(problem.l.theta, [2 * l_q + 1 for l_q in problem.l_terms])
        foms = [self.make_fom(problem, l) for l in (None, l1, l2)]
        bounds = [StabilityDualError(ExactStability(f)) if kind == 'stability' else ExactDualError(f) for f in foms]
        for mu in TEST_MUS:
            value = bounds[2](mu, 0)
            assert value.shape == (2,)
            np.testing.assert_allclose(value, [bounds[0](mu, 0), bounds[1](mu, 0)], rtol=1e-10)

    @pytest.mark.parametrize("kind", ['stability', 'exact'])
    def test_bounds(self, problem, rom, kind):
        dual_error = StabilityDualError(ExactStability(rom.fom)) if kind == 'stability' else ExactDualError(rom.fom)
        estimator = ResidualOutputEstimator(dual_error)
        estimator.rom = rom
        for mu in TEST_MUS:
            u = rom.solve(mu)
            error = abs(problem.output(mu) - rom.output(mu, u))
            assert error <= estimator.upper_bound(mu, u) * (1 + 1e-8)

    @pytest.mark.parametrize("kind", ['stability', 'exact'])
    def test_basis(self, problem, rom, kind, rng):
        """With a basis W, the bound is the norm of l - B^* W v, also after basis changes; with v='min', its minimum over v."""
        fom = rom.fom
        dual_error = StabilityDualError(ExactStability(fom)) if kind == 'stability' else ExactDualError(fom)
        W1, W2, Q = rng.standard_normal((problem.n, 2)), rng.standard_normal((problem.n, 1)), rng.standard_normal((3, 3))
        dual_error.add_basis(W1)
        dual_error.add_basis(W2)
        dual_error.rotate_basis(Q)
        W = np.hstack([W1, W2]) @ Q
        for mu in TEST_MUS:
            v = rng.standard_normal(3)
            g = problem.l_dense(mu) - problem.B_dense(mu).T @ W @ v
            if kind == 'stability':
                expected = np.sqrt(g @ np.linalg.solve(problem.MU, g)) / problem.stability(mu)
            else:
                z = np.linalg.solve(problem.B_dense(mu).T, g)
                expected = np.sqrt(z @ problem.MV @ z)
            np.testing.assert_allclose(dual_error(mu, v), expected, rtol=1e-6)
            z = np.linalg.solve(problem.B_dense(mu).T, problem.l_dense(mu))
            if kind == 'stability':  # min_v ||B^T (z - W v)||_{U'} / beta
                BW, Bz = problem.B_dense(mu).T @ W, problem.B_dense(mu).T @ z
                v_min = np.linalg.solve(BW.T @ np.linalg.solve(problem.MU, BW), BW.T @ np.linalg.solve(problem.MU, Bz))
                e = Bz - BW @ v_min
                expected_min = np.sqrt(e @ np.linalg.solve(problem.MU, e)) / problem.stability(mu)
            else:  # min_v ||z - W v||_V
                e = z - W @ np.linalg.solve(W.T @ problem.MV @ W, W.T @ problem.MV @ z)
                expected_min = np.sqrt(e @ problem.MV @ e)
            np.testing.assert_allclose(dual_error(mu, 'min'), expected_min, rtol=1e-6)
            assert dual_error(mu, 'min') <= dual_error(mu, v)
        dual_error.reset_basis()
        np.testing.assert_allclose(dual_error(TEST_MUS[0], 0), ExactDualError(fom)(TEST_MUS[0], 0) if kind == 'exact' else StabilityDualError(ExactStability(fom))(TEST_MUS[0], 0), rtol=1e-10)
        with pytest.raises(ValueError, match="coefficients"):
            dual_error(TEST_MUS[0], np.ones(3))

    def test_invalid_use(self, problem, rom):
        dual_error = ExactDualError(rom.fom)
        with pytest.raises(ValueError, match="coefficients"):
            dual_error(TEST_MUS[0], np.ones(3))   # W is empty
        with pytest.raises(ValueError, match="Invalid value"):
            dual_error(TEST_MUS[0], 'max')
        with pytest.raises(TypeError):
            dual_error(TEST_MUS[0])   # v is mandatory
        other = self.make_fom(problem)
        with pytest.raises(ValueError, match="does not match"):
            ResidualOutputEstimator(ExactDualError(other)).rom = rom
        other.l = None
        with pytest.raises(ValueError, match="output functional"):
            ExactDualError(other)

    def test_shared_constant_is_updated_once(self, rom):
        """A constant shared by a state and an output estimator is enriched only once for the same parameter."""
        stability = SCMStability(rom.fom, TEST_MUS, eigenvalues='direct')
        state, output = ResidualStateEstimator(stability), ResidualOutputEstimator(StabilityDualError(stability))
        state.enrich(TEST_MUS[0])
        output.enrich(TEST_MUS[0])
        assert stability.num_samples == 1

    def test_update(self, rom):
        """The update is passed on to the stability estimator."""
        stability = SCMStability(rom.fom, TEST_MUS, eigenvalues='direct')
        dual_error = StabilityDualError(stability)
        dual_error.enrich(TEST_MUS[0])
        assert stability.num_samples == 1
        ResidualOutputEstimator(dual_error).enrich(TEST_MUS[1])
        assert stability.num_samples == 2

    def test_known_parameter_is_not_passed_on(self, rom):
        """A parameter already used is skipped by the dual error estimator itself."""
        stability = CountingStability(rom.fom)
        dual_error = StabilityDualError(stability)
        dual_error.enrich(TEST_MUS[0])
        dual_error.enrich(TEST_MUS[0].copy())
        assert stability.calls == 1


class TestOrthogonalResidualOutputEstimator:
    """Due to the orthogonality of the residual to the test basis, the dual error estimator is minimized over the test basis, which it follows."""

    @pytest.fixture(params=[True, False], ids=['galerkin', 'petrov-galerkin'])
    def problem(self, request):
        return StationaryProblem(galerkin=request.param)

    make_fom = TestResidualOutputEstimator.make_fom

    def make_rom(self, problem, fom=None, output=None):
        rom = (GalerkinROM if problem.galerkin else ROM)(self.make_fom(problem) if fom is None else fom, output=output)
        rom.add_basis(np.column_stack([problem.solution(mu) for mu in SNAPSHOT_MUS[:2]]))
        return rom

    @pytest.fixture
    def rom(self, problem):
        return self.make_rom(problem)

    def make_dual_error(self, fom, kind):
        return StabilityDualError(ExactStability(fom)) if kind == 'stability' else ExactDualError(fom)

    def exact_bound(self, problem, rom, mu, u):
        """``||r||_{V'} min_v ||B^{-*} l - V_N(mu) v||_V`` with dense matrices."""
        r = problem.f_dense(mu) - problem.B_dense(mu) @ rom.reconstruct(mu, u)
        z = np.linalg.solve(problem.B_dense(mu).T, problem.l_dense(mu))
        V = rom.V_basis(mu)
        e = z - V @ np.linalg.solve(V.T @ problem.MV @ V, V.T @ problem.MV @ z)
        return np.sqrt(r @ np.linalg.solve(problem.MV, r)) * np.sqrt(e @ problem.MV @ e)

    @pytest.mark.parametrize("kind", ['stability', 'exact'])
    def test_bounds(self, problem, rom, kind):
        """The bound is valid and at most the bound of `ResidualOutputEstimator`; with `ExactDualError`, it is the residual norm times the best approximation error of the dual solution in the test space."""
        estimator = OrthogonalResidualOutputEstimator(self.make_dual_error(rom.fom, kind))
        residual = ResidualOutputEstimator(self.make_dual_error(rom.fom, kind))
        estimator.rom = residual.rom = rom
        for mu in TEST_MUS:
            u = rom.solve(mu)
            error = abs(problem.output(mu) - rom.output(mu, u))
            ub = estimator.upper_bound(mu, u)
            assert error <= ub * (1 + 1e-8)
            assert ub <= residual.upper_bound(mu, u) * (1 + 1e-8)
            if kind == 'exact':
                np.testing.assert_allclose(ub, self.exact_bound(problem, rom, mu, u), rtol=1e-6)

    def test_follows_test_basis(self, problem, rom):
        """After linking, the dual error estimator follows later changes of the test basis."""
        estimator = OrthogonalResidualOutputEstimator(ExactDualError(rom.fom))
        estimator.rom = rom
        rom.add_basis(problem.solution(np.array([1.5, 1.5])))
        rom.orthonormalize()
        for mu in TEST_MUS:
            u = rom.solve(mu)
            np.testing.assert_allclose(estimator.upper_bound(mu, u), self.exact_bound(problem, rom, mu, u), rtol=1e-6)

    @pytest.mark.parametrize("kind", ['stability', 'exact'])
    def test_several_outputs(self, problem, kind):
        l2 = AffineLinear(problem.l.theta, [np.column_stack([l_q, 2 * l_q + 1]) for l_q in problem.l_terms])
        l1 = AffineLinear(problem.l.theta, [2 * l_q + 1 for l_q in problem.l_terms])
        estimators = []
        for l in (None, l1, l2):
            fom = self.make_fom(problem, l)
            estimators.append(OrthogonalResidualOutputEstimator(self.make_dual_error(fom, kind)))
            self.make_rom(problem, fom, output=estimators[-1])
        for mu in TEST_MUS:
            u = estimators[0].rom.solve(mu)
            value = estimators[2].upper_bound(mu, u)
            assert value.shape == (2,)
            np.testing.assert_allclose(value, [estimators[0].upper_bound(mu, u), estimators[1].upper_bound(mu, u)], rtol=1e-8)

    def test_other_fom(self, problem, rom):
        with pytest.raises(ValueError, match="does not match"):
            OrthogonalResidualOutputEstimator(ExactDualError(self.make_fom(problem))).rom = rom


class TestPrimalDualResidualOutputEstimator:
    """Linking the estimator lets its dual error estimator follow the dual trial basis."""

    @pytest.fixture(params=[True, False], ids=['galerkin', 'petrov-galerkin'])
    def problem(self, request):
        return StationaryProblem(galerkin=request.param)

    @pytest.fixture
    def rom(self, problem):
        kwargs = dict(l=problem.l, stability='direct', continuity='direct', solver=DirectSolver())
        if problem.galerkin:
            fom = PrimalDualGalerkinFOM(problem.B, problem.f, problem.U, coercive=True, **kwargs)
            rom = PrimalDualGalerkinROM(fom)
        else:
            fom = PrimalDualFOM(problem.B, problem.f, problem.U, problem.V, **kwargs)
            rom = PrimalDualROM(fom)
        rom.add_basis(np.column_stack([problem.solution(mu) for mu in SNAPSHOT_MUS[:2]]))
        rom.dual.add_basis(np.column_stack([problem.dual_solution(mu) for mu in SNAPSHOT_MUS]))
        return rom

    def make_estimator(self, rom, kind):
        dual_error = StabilityDualError(ExactStability(rom.fom)) if kind == 'stability' else ExactDualError(rom.fom)
        estimator = PrimalDualResidualOutputEstimator(dual_error)
        estimator.rom = rom
        return estimator, dual_error

    def test_product_of_residuals(self, problem, rom):
        """With `StabilityDualError`, the bound is the product of the primal and dual residual norms divided by the stability constant."""
        estimator, _ = self.make_estimator(rom, 'stability')
        for mu in TEST_MUS:
            u, z = rom.solve(mu), rom.dual.solve(mu)
            r = problem.f_dense(mu) - problem.B_dense(mu) @ rom.reconstruct(mu, u)
            r_dual = problem.l_dense(mu) + problem.B_dense(mu).T @ rom.dual.reconstruct(mu, z)
            expected = np.sqrt(r @ np.linalg.solve(problem.MV, r)) * np.sqrt(r_dual @ np.linalg.solve(problem.MU, r_dual)) / problem.stability(mu)
            np.testing.assert_allclose(estimator.upper_bound(mu, u, z), expected, rtol=1e-6)

    def test_follows_dual_basis(self, problem, rom):
        """After linking, the dual error estimator follows later changes of the dual trial basis."""
        estimator, dual_error = self.make_estimator(rom, 'exact')
        rom.dual.add_basis(problem.dual_solution(np.array([1.5, 1.5])))
        rom.dual.orthonormalize()
        for mu in TEST_MUS:
            z = rom.dual.solve(mu)
            e = problem.dual_solution(mu) - rom.dual.reconstruct(mu, z)
            np.testing.assert_allclose(dual_error(mu, -z), np.sqrt(e @ problem.MV @ e), rtol=1e-6)

    def test_bound_belongs_to_one_model(self, problem, rom):
        """A dual error estimator can follow the basis of only one model."""
        _, dual_error = self.make_estimator(rom, 'exact')
        other = (PrimalDualGalerkinROM if problem.galerkin else PrimalDualROM)(rom.fom)
        with pytest.raises(ValueError, match="already follows another basis"):
            PrimalDualResidualOutputEstimator(dual_error).rom = other

    @pytest.mark.parametrize("kind", ['stability', 'exact'])
    def test_bounds(self, problem, rom, kind):
        estimator, dual_error = self.make_estimator(rom, kind)
        for mu in TEST_MUS:
            u, z = rom.solve(mu), rom.dual.solve(mu)
            error = abs(problem.output(mu) - rom.output(mu, u, z))
            assert error <= estimator.upper_bound(mu, u, z) * (1 + 1e-8)
            if kind == 'exact':
                e = problem.dual_solution(mu) - rom.dual.U_basis @ z
                np.testing.assert_allclose(dual_error(mu, -z), np.sqrt(e @ problem.MV @ e), rtol=1e-6)

    def test_update(self, rom):
        """The update is passed on to the dual error estimator."""
        stability = SCMStability(rom.fom, TEST_MUS, eigenvalues='direct')
        PrimalDualResidualOutputEstimator(StabilityDualError(stability)).enrich(TEST_MUS[0])
        assert stability.num_samples == 1

    def test_invalid_rom(self, problem, rom):
        primal = ROM(rom.fom) if not problem.galerkin else GalerkinROM(rom.fom)
        with pytest.raises(ValueError, match="primal-dual"):
            PrimalDualResidualOutputEstimator(ExactDualError(rom.fom)).rom = primal
        other = PrimalDualFOM(problem.B, problem.f, problem.U, problem.V, problem.l)
        with pytest.raises(ValueError, match="does not match"):
            PrimalDualResidualOutputEstimator(ExactDualError(other)).rom = rom
