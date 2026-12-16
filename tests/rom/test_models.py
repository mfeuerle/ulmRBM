"""Tests for the stationary reduced-order models in :mod:`ulmRBM.rom`.

`ROMContract` collects the tests valid for every reduced-order model, mostly properties known from
RB theory (exactness for a full basis, Galerkin orthogonality, quasi-optimality, rigorous error bounds).
The primal-dual ROMs inherit all tests of their primal counterparts and fulfill `PrimalDualROMContract`.
"""

import numpy as np
import pytest

from ulmRBM.fom import FOM, GalerkinFOM, PrimalDualFOM, PrimalDualGalerkinFOM
from ulmRBM.rom import SCMStability, SCMContinuity, ResidualStateEstimator, ResidualOutputEstimator, PrimalDualResidualOutputEstimator, StabilityDualNorm, ExactDualNorm, StabilityEstimator, ROM, GalerkinROM, PrimalDualROM, PrimalDualGalerkinROM, ExactStability, ExactContinuity, ExactOutput, StabilityOutput
from ulmRBM.solver import DirectSolver
from ulmRBM.rom._models import _MissingEstimator
from ulmRBM.products import EuclideanInnerProduct
from ulmRBM.affine import AffineLinear
from tests.problems import StationaryProblem, as_dense
from ulmRBM.rom._residuals import _AffineNormEvaluator, _FullNormEvaluator

SNAPSHOT_MUS = np.array([[0.5, 0.5], [2.0, 1.0], [1.0, 2.0]])
TEST_MUS = np.array([[0.8, 1.3], [1.7, 0.6], [1.2, 1.9], [0.6, 1.6]])
"""Parameters different from the snapshot parameters, such that the reduced solutions are not exact."""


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
    def test_same_as_old_estimators(self, rom, kind):
        """The bounds equal those of `StabilityOutput` and `ExactOutput`."""
        fom = rom.fom
        if kind == 'stability':
            new, old = StabilityDualNorm(ExactStability(fom)), StabilityOutput(fom, ExactStability(fom))
        else:
            new, old = ExactDualNorm(fom), ExactOutput(fom)
        estimator = ResidualOutputEstimator(new)
        estimator.rom = rom
        for mu in TEST_MUS:
            u = rom.solve(mu)
            np.testing.assert_allclose(new(mu, 0), old.upper_bound(mu), rtol=1e-8)
            np.testing.assert_allclose(estimator.upper_bound(mu, u), old.upper_bound(mu) * rom._residual_norm(mu, u), rtol=1e-8)

    @pytest.mark.parametrize("kind", ['stability', 'exact'])
    def test_several_outputs(self, problem, kind):
        l2 = AffineLinear(problem.l.theta, [np.column_stack([l_q, 2 * l_q + 1]) for l_q in problem.l_terms])
        l1 = AffineLinear(problem.l.theta, [2 * l_q + 1 for l_q in problem.l_terms])
        foms = [self.make_fom(problem, l) for l in (None, l1, l2)]
        bounds = [StabilityDualNorm(ExactStability(f)) if kind == 'stability' else ExactDualNorm(f) for f in foms]
        for mu in TEST_MUS:
            value = bounds[2](mu, 0)
            assert value.shape == (2,)
            np.testing.assert_allclose(value, [bounds[0](mu, 0), bounds[1](mu, 0)], rtol=1e-10)

    @pytest.mark.parametrize("kind", ['stability', 'exact'])
    def test_bounds(self, problem, rom, kind):
        dual_norm = StabilityDualNorm(ExactStability(rom.fom)) if kind == 'stability' else ExactDualNorm(rom.fom)
        estimator = ResidualOutputEstimator(dual_norm)
        estimator.rom = rom
        for mu in TEST_MUS:
            u = rom.solve(mu)
            error = abs(problem.output(mu) - rom.output(mu, u))
            assert error <= estimator.upper_bound(mu, u) * (1 + 1e-8)

    @pytest.mark.parametrize("kind", ['stability', 'exact'])
    def test_basis(self, problem, rom, kind, rng):
        """With a basis W, the bound is the norm of l - B^* W v, also after basis changes."""
        fom = rom.fom
        dual_norm = StabilityDualNorm(ExactStability(fom)) if kind == 'stability' else ExactDualNorm(fom)
        W1, W2, Q = rng.standard_normal((problem.n, 2)), rng.standard_normal((problem.n, 1)), rng.standard_normal((3, 3))
        dual_norm.add_basis(W1)
        dual_norm.add_basis(W2)
        dual_norm.rotate_basis(Q)
        W = np.hstack([W1, W2]) @ Q
        for mu in TEST_MUS:
            v = rng.standard_normal(3)
            g = problem.l_dense(mu) - problem.B_dense(mu).T @ W @ v
            if kind == 'stability':
                expected = np.sqrt(g @ np.linalg.solve(problem.MU, g)) / problem.stability(mu)
            else:
                z = np.linalg.solve(problem.B_dense(mu).T, g)
                expected = np.sqrt(z @ problem.MV @ z)
            np.testing.assert_allclose(dual_norm(mu, v), expected, rtol=1e-6)
        dual_norm.reset_basis()
        np.testing.assert_allclose(dual_norm(TEST_MUS[0], 0), ExactDualNorm(fom)(TEST_MUS[0], 0) if kind == 'exact' else StabilityDualNorm(ExactStability(fom))(TEST_MUS[0], 0), rtol=1e-10)
        with pytest.raises(ValueError, match="coefficients"):
            dual_norm(TEST_MUS[0], np.ones(3))

    def test_invalid_use(self, problem, rom):
        dual_norm = ExactDualNorm(rom.fom)
        with pytest.raises(ValueError, match="coefficients"):
            dual_norm(TEST_MUS[0], np.ones(3))   # W is empty
        with pytest.raises(ValueError, match="Invalid value"):
            dual_norm(TEST_MUS[0], 'min')
        with pytest.raises(TypeError):
            dual_norm(TEST_MUS[0])   # v is mandatory
        other = self.make_fom(problem)
        with pytest.raises(ValueError, match="does not match"):
            ResidualOutputEstimator(ExactDualNorm(other)).rom = rom
        other.l = None
        with pytest.raises(ValueError, match="output functional"):
            ExactDualNorm(other)

    def test_shared_constant_is_updated_once(self, rom):
        """A constant shared by a state and an output estimator is enriched only once for the same parameter."""
        stability = SCMStability(rom.fom, TEST_MUS, eigenvalues='direct')
        state, output = ResidualStateEstimator(stability), ResidualOutputEstimator(StabilityDualNorm(stability))
        state.enrich(TEST_MUS[0])
        output.enrich(TEST_MUS[0])
        assert stability.num_samples == 1

    def test_update(self, rom):
        """The update is passed on to the stability estimator."""
        stability = SCMStability(rom.fom, TEST_MUS, eigenvalues='direct')
        dual_norm = StabilityDualNorm(stability)
        dual_norm.enrich(TEST_MUS[0])
        assert stability.num_samples == 1
        ResidualOutputEstimator(dual_norm).enrich(TEST_MUS[1])
        assert stability.num_samples == 2

    def test_known_parameter_is_not_passed_on(self, rom):
        """A parameter already used is skipped by the dual norm bound itself."""
        stability = CountingStability(rom.fom)
        dual_norm = StabilityDualNorm(stability)
        dual_norm.enrich(TEST_MUS[0])
        dual_norm.enrich(TEST_MUS[0].copy())
        assert stability.calls == 1


class TestPrimalDualResidualOutputEstimator:
    """The basis of the dual norm bound is set to the dual trial basis by hand, the automatic link with the ROM follows later."""

    @pytest.fixture(params=[True, False], ids=['galerkin', 'petrov-galerkin'])
    def problem(self, request):
        return StationaryProblem(galerkin=request.param)

    @pytest.fixture
    def rom(self, problem):
        kwargs = dict(l=problem.l, stability='direct', continuity='direct', solver=DirectSolver())
        if problem.galerkin:
            fom = PrimalDualGalerkinFOM(problem.B, problem.f, problem.U, coercive=True, **kwargs)
            rom = PrimalDualGalerkinROM(fom, ExactStability(fom))
        else:
            fom = PrimalDualFOM(problem.B, problem.f, problem.U, problem.V, **kwargs)
            rom = PrimalDualROM(fom, ExactStability(fom))
        rom.add_basis(np.column_stack([problem.solution(mu) for mu in SNAPSHOT_MUS[:2]]))
        rom.dual.add_basis(np.column_stack([problem.dual_solution(mu) for mu in SNAPSHOT_MUS]))
        return rom

    def make_estimator(self, rom, kind):
        dual_norm = StabilityDualNorm(ExactStability(rom.fom)) if kind == 'stability' else ExactDualNorm(rom.fom)
        dual_norm.add_basis(rom.dual.U_basis)
        estimator = PrimalDualResidualOutputEstimator(dual_norm)
        estimator.rom = rom
        return estimator, dual_norm

    def test_same_as_old_bound(self, rom):
        """With `StabilityDualNorm`, the bound is the former primal-dual bound, the product of the residual norms."""
        estimator, _ = self.make_estimator(rom, 'stability')
        for mu in TEST_MUS:
            u, z = rom.solve(mu), rom.dual.solve(mu)
            np.testing.assert_allclose(estimator.upper_bound(mu, u, z), rom.output_error_bound(mu, u, z), rtol=1e-8)

    @pytest.mark.parametrize("kind", ['stability', 'exact'])
    def test_bounds(self, problem, rom, kind):
        estimator, dual_norm = self.make_estimator(rom, kind)
        for mu in TEST_MUS:
            u, z = rom.solve(mu), rom.dual.solve(mu)
            error = abs(problem.output(mu) - rom.output(mu, u, z))
            assert error <= estimator.upper_bound(mu, u, z) * (1 + 1e-8)
            if kind == 'exact':
                e = problem.dual_solution(mu) - rom.dual.U_basis @ z
                np.testing.assert_allclose(dual_norm(mu, -z), np.sqrt(e @ problem.MV @ e), rtol=1e-6)

    def test_update(self, rom):
        """The update is passed on to the dual norm bound."""
        stability = SCMStability(rom.fom, TEST_MUS, eigenvalues='direct')
        PrimalDualResidualOutputEstimator(StabilityDualNorm(stability)).enrich(TEST_MUS[0])
        assert stability.num_samples == 1

    def test_invalid_rom(self, problem, rom):
        primal = ROM(rom.fom, ExactStability(rom.fom)) if not problem.galerkin else GalerkinROM(rom.fom, ExactStability(rom.fom))
        with pytest.raises(ValueError, match="primal-dual"):
            PrimalDualResidualOutputEstimator(ExactDualNorm(rom.fom)).rom = primal
        other = PrimalDualFOM(problem.B, problem.f, problem.U, problem.V, problem.l)
        with pytest.raises(ValueError, match="does not match"):
            PrimalDualResidualOutputEstimator(ExactDualNorm(other)).rom = rom


class ROMContract:
    """Tests for reduced-order models. Subclasses define `fom_class`, `rom_class` and `galerkin`."""

    fom_class: type
    rom_class: type
    galerkin: bool

    @pytest.fixture
    def problem(self):
        return StationaryProblem(galerkin=self.galerkin)

    @pytest.fixture
    def fom(self, problem):
        kwargs = dict(l=problem.l, stability='direct', continuity='direct', solver=DirectSolver())
        if self.galerkin:
            return self.fom_class(problem.B, problem.f, problem.U, coercive=True, **kwargs)
        return self.fom_class(problem.B, problem.f, problem.U, problem.V, **kwargs)

    @pytest.fixture(params=['affine', 'full'])
    def residual(self, request):
        return request.param

    @pytest.fixture
    def mus(self):
        return TEST_MUS

    def estimators(self, fom):
        return dict(stability=ExactStability(fom), continuity=ExactContinuity(fom), output=StabilityOutput(fom))

    def make_rom(self, fom, **kwargs):
        return self.rom_class(fom, **{**self.estimators(fom), **kwargs})

    def add_basis(self, rom, basis, dual_basis=None):
        """Enrich the reduced model. Primal-dual subclasses also enrich the dual model."""
        rom.add_basis(basis)

    def snapshots(self, problem):
        return np.column_stack([problem.solution(mu) for mu in SNAPSHOT_MUS])

    def dual_snapshots(self, problem):
        return np.column_stack([problem.dual_solution(mu) for mu in SNAPSHOT_MUS])

    @pytest.fixture
    def rom(self, fom, problem, residual):
        rom = self.make_rom(fom, residual=residual)
        self.add_basis(rom, self.snapshots(problem), self.dual_snapshots(problem))
        return rom

    @pytest.fixture
    def full_rom(self, fom, problem, residual):
        rom = self.make_rom(fom, residual=residual)
        basis = np.linalg.qr(np.random.default_rng(0).standard_normal((problem.n, problem.n)))[0]
        self.add_basis(rom, basis[:, :3])
        self.add_basis(rom, basis[:, 3:])
        return rom

    # --- construction

    def test_empty_rom(self, fom, problem):
        rom = self.make_rom(fom)
        assert rom.shape == (0, 0, problem.n)
        assert rom.U_basis is None and rom.V_basis is None

    def test_add_basis(self, rom, problem):
        assert rom.shape == (3, 3, problem.n)
        assert rom.U_basis.shape == (problem.n, 3)
        assert rom.V_basis.shape == (problem.n, 3)
        self.add_basis(rom, problem.solution(np.array([1.5, 1.5])))
        assert rom.shape[:2] == (4, 4)

    def test_add_basis_dimension_mismatch(self, rom, problem):
        with pytest.raises(ValueError):
            rom.add_basis(np.ones(problem.n + 1))

    def test_estimators_must_belong_to_fom(self, fom, problem):
        other = self.fom_class(fom.B, fom.f, fom.U, **({} if self.galerkin else {'V': fom.V}), l=fom.l)
        with pytest.raises(ValueError):
            self.rom_class(fom, ExactStability(other))
        with pytest.raises(ValueError):
            self.rom_class(fom, ExactStability(fom), ExactContinuity(other))
        if 'output' in self.estimators(fom):
            with pytest.raises(ValueError):
                self.make_rom(fom, output=ExactOutput(other))

    # --- solutions

    def test_full_basis_reproduces_fom(self, full_rom, problem, mus):
        for mu in mus:
            np.testing.assert_allclose(full_rom.reconstruct(mu), problem.solution(mu), rtol=1e-8, atol=1e-10)
            np.testing.assert_allclose(full_rom.output(mu), problem.output(mu), rtol=1e-8)
            assert full_rom.error(mu) < 1e-10
            assert full_rom.error_bound(mu) < 1e-6  # square-root effect

    def test_snapshots_are_reproduced(self, rom, problem):
        for mu in SNAPSHOT_MUS:
            np.testing.assert_allclose(rom.reconstruct(mu), problem.solution(mu), rtol=1e-8, atol=1e-10)

    def test_reconstruct(self, rom, problem):
        mu = problem.mus()[4]
        u_N = rom.solve(mu)
        assert u_N.shape == (3,)
        np.testing.assert_allclose(rom.reconstruct(mu, u_N), rom.U_basis @ u_N)
        np.testing.assert_allclose(rom.reconstruct(mu), rom.U_basis @ u_N)

    def test_petrov_galerkin_orthogonality(self, rom, problem, mus):
        r"""The residual :math:`r = f - B U_N u_N` is orthogonal to the reduced test space."""
        for mu in mus:
            r = problem.f_dense(mu) - problem.B_dense(mu) @ rom.reconstruct(mu)
            np.testing.assert_allclose(rom.V_basis(mu).T @ r, 0, atol=1e-10)

    def test_quasi_optimality(self, rom, problem, mus):
        r"""Céa's lemma: :math:`\|u - u_N\|_U \leq (1 + \gamma/\beta) \inf_{v_N} \|u - v_N\|_U`."""
        MU, UN = problem.MU, rom.U_basis
        for mu in mus:
            u = problem.solution(mu)
            best = UN @ np.linalg.solve(UN.T @ MU @ UN, UN.T @ MU @ u)
            best_error = np.sqrt((u - best) @ MU @ (u - best))
            assert rom.error(mu) <= (1 + problem.continuity(mu) / problem.stability(mu)) * best_error * (1 + 1e-10)

    # --- errors and error bounds

    def test_error(self, rom, problem, mus):
        for mu in mus:
            e = problem.solution(mu) - rom.reconstruct(mu)
            abs_err = np.sqrt(e @ problem.MU @ e)
            rel_err = abs_err / np.sqrt(problem.solution(mu) @ problem.MU @ problem.solution(mu))
            np.testing.assert_allclose(rom.error(mu), abs_err, rtol=1e-8)
            np.testing.assert_allclose(rom.error(mu, abs=False, rel=True), rel_err, rtol=1e-8)
            np.testing.assert_allclose(rom.error(mu, rel=True), (abs_err, rel_err), rtol=1e-8)
        with pytest.raises(ValueError):
            rom.error(mus[0], abs=False, rel=False)

    def test_error_bounds_are_rigorous(self, rom, problem, mus):
        for mu in mus:
            bounds = rom.error_bounds(mu, aub=True, rub=True, alb=True, rlb=True)
            abs_err, rel_err = rom.error(mu, rel=True)
            assert bounds['alb'] <= abs_err <= bounds['aub']
            assert bounds['rlb'] <= rel_err <= bounds['rub']
            assert rom.error_bound(mu) == bounds['aub']

    def test_error_bound_effectivity(self, rom, problem, mus):
        r"""The effectivity of the residual-based bound is bounded by :math:`\gamma(\mu)/\beta(\mu)`."""
        for mu in mus:
            effectivity = rom.error_bound(mu) / rom.error(mu)
            assert 1 <= effectivity <= problem.continuity(mu) / problem.stability(mu) * (1 + 1e-8)

    def test_residual_norm_after_replacing_basis(self, rom, problem, rng):
        rom.error_bound(TEST_MUS[0])
        basis = rng.standard_normal((problem.n, 2))
        rom.U_basis = basis
        x, mu = np.array([1.0, -2.0]), TEST_MUS[1]
        r = problem.f_dense(mu) - problem.B_dense(mu) @ basis @ x
        np.testing.assert_allclose(rom._residual_norm(mu, x), np.sqrt(r @ np.linalg.solve(problem.MV, r)), rtol=1e-6)

    def test_residual_norm(self, rom, problem):
        mu = problem.mus()[2]
        r = problem.f_dense(mu) - problem.B_dense(mu) @ rom.reconstruct(mu)
        f = problem.f_dense(mu)
        np.testing.assert_allclose(rom._residual_norm(mu, rom.solve(mu)), np.sqrt(r @ np.linalg.solve(problem.MV, r)), rtol=1e-6)
        np.testing.assert_allclose(rom._residual_norm(mu), np.sqrt(f @ np.linalg.solve(problem.MV, f)), rtol=1e-6)

    def test_output_error(self, rom, problem, mus):
        for mu in mus:
            np.testing.assert_allclose(rom.output_error(mu), abs(problem.output(mu) - rom.output(mu)), rtol=1e-8)
            assert rom.output_error(mu) <= rom.output_error_bound(mu)

    # --- output estimators and missing estimators

    def test_stability_output_bound(self, rom, problem, mus):
        r"""With `StabilityOutput`, the bound is :math:`\|l(\mu)\|_{U'} \|r(\mu)\|_{V'} / \beta(\mu)` (the former default)."""
        for mu in mus:
            l, r = problem.l_dense(mu), problem.f_dense(mu) - problem.B_dense(mu) @ rom.reconstruct(mu)
            expected = np.sqrt(l @ np.linalg.solve(problem.MU, l)) * np.sqrt(r @ np.linalg.solve(problem.MV, r)) / problem.stability(mu)
            np.testing.assert_allclose(rom.output_error_bound(mu), expected, rtol=1e-6)
            np.testing.assert_allclose(rom.output_error_bound(mu), rom._output_estimator.dual_norm_output(mu) * rom.error_bound(mu), rtol=1e-12)

    def test_output_bound_hierarchy(self, fom, problem, mus, residual):
        r"""True output error :math:`\leq` bound with `ExactOutput` :math:`\leq` bound with `StabilityOutput` (exact stability)."""
        rom_exact = self.make_rom(fom, residual=residual, output=ExactOutput(fom))
        rom_stab = self.make_rom(fom, residual=residual)
        for rom in (rom_exact, rom_stab):
            self.add_basis(rom, self.snapshots(problem)[:, :2])
        for mu in mus:
            err, exact, stab = rom_exact.output_error(mu), rom_exact.output_error_bound(mu), rom_stab.output_error_bound(mu)
            assert err <= exact * (1 + 1e-8)
            assert exact <= stab * (1 + 1e-8)

    def test_stability_output_uses_rom_stability(self, fom):
        stability, output = ExactStability(fom), StabilityOutput(fom)
        rom = self.make_rom(fom, stability=stability, output=output)
        assert rom._output_estimator is output and output.stability is stability

    def test_stability_output_with_own_stability(self, fom, problem, mus):
        class HalfStability(ExactStability):
            def lower_bound(self, mu):
                return super().lower_bound(mu) / 2

        own = HalfStability(fom)
        rom = self.make_rom(fom, output=StabilityOutput(fom, own))
        reference = self.make_rom(fom)
        assert rom._output_estimator.stability is own
        assert rom._stability_estimator is not own
        self.add_basis(rom, self.snapshots(problem))
        self.add_basis(reference, self.snapshots(problem))
        for mu in mus:
            np.testing.assert_allclose(rom.output_error_bound(mu), 2 * reference.output_error_bound(mu), rtol=1e-10)
            np.testing.assert_allclose(rom.error_bound(mu), reference.error_bound(mu), rtol=1e-12)

    def test_stability_output_requires_stability(self, fom):
        with pytest.raises(ValueError, match="stability estimator"):
            self.make_rom(fom, stability=None, output=StabilityOutput(fom))

    def test_missing_estimators(self, rom, fom, problem):
        mu = TEST_MUS[0]
        stability, continuity, output = rom._stability_estimator, rom._continuity_estimator, rom._output_estimator

        rom._stability_estimator = _MissingEstimator('stability')
        for bound in ['aub', 'rub', 'rlb']:
            with pytest.raises(ValueError, match="stability estimator"):
                rom.error_bounds(mu, **{bound: True})
        with pytest.raises(ValueError, match="stability estimator"):
            rom.error_bound(mu)
        assert 'alb' in rom.error_bounds(mu, alb=True)

        rom._stability_estimator, rom._continuity_estimator = stability, _MissingEstimator('continuity')
        for bound in ['alb', 'rub', 'rlb']:
            with pytest.raises(ValueError, match="continuity estimator"):
                rom.error_bounds(mu, **{bound: True})
        assert rom.error_bound(mu) > 0

        rom._output_estimator = _MissingEstimator('output')
        with pytest.raises(ValueError, match="output estimator"):
            rom.output_error_bound(mu)

    def test_all_estimators_optional(self, fom, problem):
        rom = self.make_rom(fom, stability=None, continuity=None, output=None)
        self.add_basis(rom, self.snapshots(problem))
        mu = TEST_MUS[0]
        assert rom.output_error(mu) >= 0
        with pytest.raises(ValueError):
            rom.error_bound(mu)
        with pytest.raises(ValueError):
            rom.output_error_bound(mu)

    # --- orthonormalization

    def test_orthonormalize(self, rom, problem, mus):
        before = [(rom.reconstruct(mu), rom.error_bound(mu)) for mu in mus]
        rom.orthonormalize()
        np.testing.assert_allclose(rom.U_basis.T @ problem.MU @ rom.U_basis, np.eye(3), atol=1e-10)
        for mu, (u, bound) in zip(mus, before):
            np.testing.assert_allclose(rom.reconstruct(mu), u, rtol=1e-8, atol=1e-10)
            np.testing.assert_allclose(rom.error_bound(mu), bound, rtol=1e-6)

    def test_orthonormalize_custom_inner_product(self, rom, problem):
        rom.orthonormalize(EuclideanInnerProduct(problem.n))
        np.testing.assert_allclose(rom.U_basis.T @ rom.U_basis, np.eye(3), atol=1e-10)


class PrimalDualROMContract:
    """Tests for primal-dual reduced-order models."""

    def estimators(self, fom):
        return dict(stability=ExactStability(fom), continuity=ExactContinuity(fom))

    # primal-dual models have their own output error bound and take no output estimator
    test_stability_output_bound = None
    test_output_bound_hierarchy = None
    test_stability_output_uses_rom_stability = None
    test_stability_output_with_own_stability = None
    test_stability_output_requires_stability = None
    test_missing_estimators = None
    test_all_estimators_optional = None

    def add_basis(self, rom, basis, dual_basis=None):
        rom.add_basis(basis)
        rom.dual.add_basis(basis if dual_basis is None else dual_basis)

    def test_dual_rom(self, rom):
        assert rom.dual.fom is rom.fom.dual
        assert rom.dual.dual is rom
        assert rom.dual._stability_estimator is rom._stability_estimator

    def test_dual_snapshots_are_reproduced(self, rom, problem):
        for mu in SNAPSHOT_MUS:
            np.testing.assert_allclose(rom.dual.reconstruct(mu), problem.dual_solution(mu), rtol=1e-8, atol=1e-10)

    def test_corrected_output_is_exact_for_exact_dual(self, fom, problem, mus):
        r"""With an exact dual solution, the primal-dual output :math:`l^T u_N - z^T r(u_N)` is exact."""
        rom = self.make_rom(fom)
        rom.add_basis(problem.solution(SNAPSHOT_MUS[0]))
        rom.dual.add_basis(np.eye(problem.n))
        for mu in mus:
            np.testing.assert_allclose(rom.output(mu), problem.output(mu), rtol=1e-8)

    def test_output_error_bound_is_product_of_residuals(self, rom, problem, mus):
        for mu in mus:
            u, z = rom.solve(mu), rom.dual.solve(mu)
            expected = (rom._residual_norm(mu, u) * rom.dual._residual_norm(mu, z)
                        / problem.stability(mu))
            np.testing.assert_allclose(rom.output_error_bound(mu), expected, rtol=1e-8)

    @pytest.mark.parametrize("method", ['affine', 'full'])
    def test_single_residual_method(self, fom, method):
        rom = self.make_rom(fom, residual=method)
        assert type(rom._residual_norm) is type(rom.dual._residual_norm)

    @pytest.mark.parametrize("method", ['affine', 'full'])
    def test_residual_methods(self, fom, method):
        rom = self.make_rom(fom, residual=[method, 'full'])
        assert isinstance(rom._residual_norm, {'affine': _AffineNormEvaluator, 'full': _FullNormEvaluator}[method])
        assert isinstance(rom.dual._residual_norm, _FullNormEvaluator)

    def test_invalid_number_of_residual_methods(self, fom):
        with pytest.raises(ValueError):
            self.make_rom(fom, residual=['full'] * 3)

    def test_assemble_with_primal_basis_only(self, fom, problem):
        rom = self.make_rom(fom)
        rom.add_basis(problem.solution(SNAPSHOT_MUS[0]))
        rom.assemble()
        assert rom._B_mixed is None and rom.dual._B_mixed is None

    def test_assemble_with_dual_basis_only(self, fom, problem):
        rom = self.make_rom(fom)
        rom.dual.add_basis(problem.dual_solution(SNAPSHOT_MUS[0]))
        rom.assemble()
        assert rom._B_mixed is None and rom.dual._B_mixed is None


class TestROM(ROMContract):
    fom_class, rom_class, galerkin = FOM, ROM, False

    def test_test_basis_is_supremizer(self, rom, problem):
        mu = problem.mus()[5]
        np.testing.assert_allclose(rom.V_basis(mu), np.linalg.solve(problem.MV, problem.B_dense(mu) @ rom.U_basis), rtol=1e-6)

    def test_custom_trial2test(self, fom, problem):
        rom = self.make_rom(fom, trial2test=lambda basis: basis)
        rom.add_basis(self.snapshots(problem))
        np.testing.assert_allclose(rom.V_basis(None), rom.U_basis)

    def test_rectangular_fom(self):
        B = np.vstack([np.eye(3), np.ones((1, 3))])
        fom = FOM(B, np.ones(4), EuclideanInnerProduct(3), EuclideanInnerProduct(4), stability='direct', continuity='direct')
        rom = ROM(fom, ExactStability(fom), trial2test=lambda basis: np.vstack([basis, np.zeros((1, basis.shape[1]))]))
        rom.add_basis(np.eye(3)[:, :2])
        assert rom.shape[:2] == (2, 2)
        rom.add_basis(np.eye(3)[:, [2]])
        assert rom.U_basis.shape == (3, 3) and rom.V_basis.shape == (4, 3)
        with pytest.raises(ValueError):
            rom.add_basis(np.ones(4))

    def test_shape_follows_fom_convention(self, rom):
        """Like ``FOM.shape``, ``ROM.shape`` is (test dimension, trial dimension, number of outputs)."""
        assert rom.shape == (rom.V_basis.shape[1], rom.U_basis.shape[1], rom.fom.shape[2])


class TestGalerkinROM(ROMContract):
    fom_class, rom_class, galerkin = GalerkinFOM, GalerkinROM, True

    def make_rom(self, fom, trial2test=None, **kwargs):
        return self.rom_class(fom, **{**self.estimators(fom), **kwargs})

    def test_test_basis_is_trial_basis(self, rom):
        np.testing.assert_array_equal(rom.V_basis(None), rom.U_basis)
        assert rom.V_basis.shape == rom.U_basis.shape

    def test_galerkin_projection_is_energy_optimal(self, rom, problem, mus, rng):
        r"""For symmetric coercive :math:`B`, the Galerkin solution minimizes the energy norm error."""
        for mu in mus:
            B = problem.B_dense(mu)
            e = problem.solution(mu) - rom.reconstruct(mu)
            for _ in range(5):
                v = problem.solution(mu) - rom.U_basis @ (rom.solve(mu) + 1e-2 * rng.standard_normal(3))
                assert e @ B @ e <= v @ B @ v

    def test_requires_galerkin_fom(self, problem):
        fom = FOM(problem.B, problem.f, problem.U, problem.V)
        with pytest.raises(ValueError):
            GalerkinROM(fom, ExactStability(fom))

    @pytest.mark.parametrize("coercive, symmetric", [(True, True), (False, False)])
    def test_flags_from_fom(self, problem, coercive, symmetric):
        fom = self.fom_class(problem.B, problem.f, problem.U, l=problem.l, coercive=coercive, symmetric=symmetric)
        rom = self.make_rom(fom)
        assert rom.coercive == coercive and rom.symmetric == symmetric


class TestPrimalDualROM(PrimalDualROMContract, TestROM):
    fom_class, rom_class = PrimalDualFOM, PrimalDualROM

    def make_rom(self, fom, trial2test=None, **kwargs):
        return self.rom_class(fom, primal_trial2test=trial2test, **{**self.estimators(fom), **kwargs})

    @pytest.fixture
    def residual(self):
        return None  # explicit residual methods are broken, see test_residual_methods

    # covered by test_output_error_bound_is_product_of_residuals, as the primal-dual bound replaces the primal one
    def test_output_error(self, rom, problem, mus):
        for mu in mus:
            np.testing.assert_allclose(rom.output_error(mu), abs(problem.output(mu) - rom.output(mu)), rtol=1e-6, atol=1e-12)
            assert rom.output_error(mu) <= rom.output_error_bound(mu)

    def test_custom_trial2test(self, fom, problem):
        rom = self.make_rom(fom, trial2test=lambda basis: basis)
        self.add_basis(rom, self.snapshots(problem))
        np.testing.assert_allclose(rom.V_basis(None), rom.U_basis)

    test_rectangular_fom = None


class TestPrimalDualGalerkinROM(PrimalDualROMContract, TestGalerkinROM):
    fom_class, rom_class = PrimalDualGalerkinFOM, PrimalDualGalerkinROM

    residual = TestPrimalDualROM.residual

    test_output_error = TestPrimalDualROM.test_output_error

    def test_requires_galerkin_fom(self, problem):
        fom = PrimalDualFOM(problem.B, problem.f, problem.U, problem.V, problem.l)
        with pytest.raises(ValueError):
            PrimalDualGalerkinROM(fom, ExactStability(fom))


class CountingStability(ExactStability):
    def enrich(self, mu):
        self.calls = getattr(self, 'calls', 0) + 1
        super().enrich(mu)


class CountingContinuity(ExactContinuity):
    def enrich(self, mu):
        self.calls = getattr(self, 'calls', 0) + 1
        super().enrich(mu)


class TestUpdateEstimators:
    """`ROM.update_estimators` updates the targets of the selected estimators once each."""

    @pytest.fixture
    def fom(self):
        problem = StationaryProblem()
        return GalerkinFOM(problem.B, problem.f, problem.U, l=problem.l, stability='direct', continuity='direct', solver=DirectSolver())

    def calls(self, *estimators):
        return [getattr(estimator, 'calls', 0) for estimator in estimators]

    def test_shared_stability_is_updated_once(self, fom):
        stability, continuity = CountingStability(fom), CountingContinuity(fom)
        rom = GalerkinROM(fom, stability, continuity, output=StabilityOutput(fom))
        rom.update_estimators(TEST_MUS[0], stability=True, output=True)
        assert self.calls(stability, continuity) == [1, 0]
        rom.update_estimators(TEST_MUS[1], output=True)
        assert self.calls(stability, continuity) == [2, 0]
        rom.update_estimators(TEST_MUS[2], continuity=True)
        assert self.calls(stability, continuity) == [2, 1]
        rom.update_estimators(TEST_MUS[3])
        assert self.calls(stability, continuity) == [2, 1]

    def test_own_stability_of_output_estimator(self, fom):
        stability, own = CountingStability(fom), CountingStability(fom)
        rom = GalerkinROM(fom, stability, output=StabilityOutput(fom, own))
        rom.update_estimators(TEST_MUS[0], output=True)
        assert self.calls(stability, own) == [0, 1]
        rom.update_estimators(TEST_MUS[1], stability=True, output=True)
        assert self.calls(stability, own) == [1, 2]

    def test_exact_output_has_no_targets(self, fom):
        stability = CountingStability(fom)
        rom = GalerkinROM(fom, stability, output=ExactOutput(fom))
        rom.update_estimators(TEST_MUS[0], output=True)
        assert self.calls(stability) == [0] and rom._output_estimator.num_samples == 0

    def test_missing_selected_estimator(self, fom):
        rom = GalerkinROM(fom, ExactStability(fom))
        with pytest.raises(ValueError, match="continuity"):
            rom.update_estimators(TEST_MUS[0], continuity=True)
        with pytest.raises(ValueError, match="output"):
            rom.update_estimators(TEST_MUS[0], output=True)


def test_missing_estimator():
    """Placeholder for missing estimators: ``False`` in boolean context, any use raises."""
    missing = _MissingEstimator('stability')
    assert not missing
    with pytest.raises(ValueError, match="No stability estimator"):
        missing.lower_bound(1.0)
    with pytest.raises(ValueError, match="No stability estimator"):
        missing(1.0)
    with pytest.raises(ValueError, match="No stability estimator"):
        missing._update_targets()
