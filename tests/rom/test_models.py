"""Tests for the stationary reduced-order models in :mod:`ulmRBM.rom`.

`ROMContract` collects the tests valid for every reduced-order model, mostly properties known from
RB theory (exactness for a full basis, Galerkin orthogonality, quasi-optimality, rigorous error bounds).
The primal-dual ROMs inherit all tests of their primal counterparts and fulfill `PrimalDualROMContract`.
"""

import warnings

import numpy as np
import pytest

from ulmRBM.fom import FOM, GalerkinFOM, PrimalDualFOM, PrimalDualGalerkinFOM
from ulmRBM.rom import SCMStability, SCMContinuity, ResidualStateEstimator, ResidualOutputEstimator, PrimalDualResidualOutputEstimator, StabilityDualNorm, ExactDualNorm, StabilityEstimator, ROM, GalerkinROM, PrimalDualROM, PrimalDualGalerkinROM, ExactStability, ExactContinuity
from ulmRBM.solver import DirectSolver
from ulmRBM.products import EuclideanInnerProduct
from ulmRBM.affine import AffineLinear
from tests.problems import StationaryProblem, as_dense
from ulmRBM.rom._residuals import _AffineNormEvaluator, _FullNormEvaluator

def count_calls(obj, name):
    """Replace the method ``name`` of ``obj`` by a spy; returns the list of arguments of all calls."""
    calls, method = [], getattr(obj, name)

    def spy(*args, **kwargs):
        calls.append(args)
        return method(*args, **kwargs)

    setattr(obj, name, spy)
    return calls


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
    """Linking the estimator lets its dual norm bound follow the dual trial basis."""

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
        dual_norm = StabilityDualNorm(ExactStability(rom.fom)) if kind == 'stability' else ExactDualNorm(rom.fom)
        estimator = PrimalDualResidualOutputEstimator(dual_norm)
        estimator.rom = rom
        return estimator, dual_norm

    def test_product_of_residuals(self, problem, rom):
        """With `StabilityDualNorm`, the bound is the product of the primal and dual residual norms divided by the stability constant."""
        estimator, _ = self.make_estimator(rom, 'stability')
        for mu in TEST_MUS:
            u, z = rom.solve(mu), rom.dual.solve(mu)
            r = problem.f_dense(mu) - problem.B_dense(mu) @ rom.reconstruct(mu, u)
            r_dual = problem.l_dense(mu) + problem.B_dense(mu).T @ rom.dual.reconstruct(mu, z)
            expected = np.sqrt(r @ np.linalg.solve(problem.MV, r)) * np.sqrt(r_dual @ np.linalg.solve(problem.MU, r_dual)) / problem.stability(mu)
            np.testing.assert_allclose(estimator.upper_bound(mu, u, z), expected, rtol=1e-6)

    def test_follows_dual_basis(self, problem, rom):
        """After linking, the dual norm bound follows later changes of the dual trial basis."""
        estimator, dual_norm = self.make_estimator(rom, 'exact')
        rom.dual.add_basis(problem.dual_solution(np.array([1.5, 1.5])))
        rom.dual.orthonormalize()
        for mu in TEST_MUS:
            z = rom.dual.solve(mu)
            e = problem.dual_solution(mu) - rom.dual.reconstruct(mu, z)
            np.testing.assert_allclose(dual_norm(mu, -z), np.sqrt(e @ problem.MV @ e), rtol=1e-6)

    def test_bound_belongs_to_one_model(self, problem, rom):
        """A dual norm bound can follow the basis of only one model."""
        _, dual_norm = self.make_estimator(rom, 'exact')
        other = (PrimalDualGalerkinROM if problem.galerkin else PrimalDualROM)(rom.fom)
        with pytest.raises(ValueError, match="another reduced-order model"):
            PrimalDualResidualOutputEstimator(dual_norm).rom = other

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
        primal = ROM(rom.fom) if not problem.galerkin else GalerkinROM(rom.fom)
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

    def make_fom(self, problem, l=None):
        kwargs = dict(l=problem.l if l is None else l, stability='direct', continuity='direct', solver=DirectSolver())
        if self.galerkin:
            return self.fom_class(problem.B, problem.f, problem.U, coercive=True, **kwargs)
        return self.fom_class(problem.B, problem.f, problem.U, problem.V, **kwargs)

    @pytest.fixture
    def fom(self, problem):
        return self.make_fom(problem)

    @pytest.fixture
    def mus(self):
        return TEST_MUS

    def output_estimator(self, dual_norm):
        return ResidualOutputEstimator(dual_norm)

    def estimators(self, fom):
        """State and output estimator, sharing the stability estimator."""
        stability = ExactStability(fom)
        return dict(state=ResidualStateEstimator(stability, ExactContinuity(fom)), output=self.output_estimator(StabilityDualNorm(stability)))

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
    def rom(self, fom, problem):
        rom = self.make_rom(fom)
        self.add_basis(rom, self.snapshots(problem), self.dual_snapshots(problem))
        return rom

    @pytest.fixture
    def full_rom(self, fom, problem):
        rom = self.make_rom(fom)
        basis = np.linalg.qr(np.random.default_rng(0).standard_normal((problem.n, problem.n)))[0]
        self.add_basis(rom, basis[:, :3])
        self.add_basis(rom, basis[:, 3:])
        return rom

    # --- construction

    def test_empty_rom(self, fom, problem):
        rom = self.make_rom(fom)
        assert rom.shape == (0, 0, 1)
        assert rom.U_basis is None and rom.V_basis is None

    def test_add_basis(self, rom, problem):
        assert rom.shape == (3, 3, 1)
        assert rom.U_basis.shape == (problem.n, 3)
        assert rom.V_basis.shape == (problem.n, 3)
        self.add_basis(rom, problem.solution(np.array([1.5, 1.5])))
        assert rom.shape[:2] == (4, 4)

    def test_basis_is_read_only(self, rom):
        """The trial basis is only changed by adding basis vectors and orthonormalizing."""
        with pytest.raises(AttributeError):
            rom.U_basis = rom.U_basis

    def test_add_basis_dimension_mismatch(self, rom, problem):
        with pytest.raises(ValueError):
            rom.add_basis(np.ones(problem.n + 1))

    def test_estimators_must_belong_to_fom(self, fom, problem):
        other = self.fom_class(fom.B, fom.f, fom.U, **({} if self.galerkin else {'V': fom.V}), l=fom.l)
        with pytest.raises(ValueError, match="does not match"):
            self.make_rom(fom, state=ResidualStateEstimator(ExactStability(other)))
        with pytest.raises(ValueError, match="does not match"):
            self.make_rom(fom, state=ResidualStateEstimator(ExactStability(fom), ExactContinuity(other)))
        with pytest.raises(ValueError, match="does not match"):
            self.make_rom(fom, output=self.output_estimator(ExactDualNorm(other)))

    def test_estimators_must_have_right_kind(self, fom):
        with pytest.raises(ValueError, match="must be a StateEstimator"):
            self.make_rom(fom, state=self.output_estimator(ExactDualNorm(fom)))
        with pytest.raises(ValueError, match="must be a"):
            self.make_rom(fom, output=ResidualStateEstimator(ExactStability(fom)))

    def test_estimator_linked_later(self, fom, problem, mus):
        """An estimator linked after the basis was built gets the current basis."""
        rom, reference = self.make_rom(fom, state=None), self.make_rom(fom)
        for r in (rom, reference):
            self.add_basis(r, self.snapshots(problem), self.dual_snapshots(problem))
        estimator = ResidualStateEstimator(ExactStability(fom))
        estimator.rom = rom
        for mu in mus:
            np.testing.assert_allclose(estimator.upper_bound(mu, rom.solve(mu)), reference.error_bound(mu), rtol=1e-8)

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
            bounds = rom.error_bound(mu, aub=True, rub=True, alb=True, rlb=True)
            abs_err, rel_err = rom.error(mu, rel=True)
            assert bounds['alb'] <= abs_err <= bounds['aub']
            assert bounds['rlb'] <= rel_err <= bounds['rub']
            assert rom.error_bound(mu) == bounds['aub']

    def test_error_bound_effectivity(self, rom, problem, mus):
        r"""The effectivity of the residual-based bound is bounded by :math:`\gamma(\mu)/\beta(\mu)`."""
        for mu in mus:
            effectivity = rom.error_bound(mu) / rom.error(mu)
            assert 1 <= effectivity <= problem.continuity(mu) / problem.stability(mu) * (1 + 1e-8)

    def test_residual_norm_after_reset(self, rom, problem, rng):
        """Resetting the trial basis is passed on to the followers."""
        rom.error_bound(TEST_MUS[0])
        basis = rng.standard_normal((problem.n, 2))
        rom._reset_basis()
        assert rom.U_basis is None
        rom._append_basis(basis)
        x, mu = np.array([1.0, -2.0]), TEST_MUS[1]
        r = problem.f_dense(mu) - problem.B_dense(mu) @ basis @ x
        np.testing.assert_allclose(rom._residual(mu, x), np.sqrt(r @ np.linalg.solve(problem.MV, r)), rtol=1e-6)

    def test_residual_norm(self, rom, problem):
        mu = problem.mus()[2]
        r = problem.f_dense(mu) - problem.B_dense(mu) @ rom.reconstruct(mu)
        f = problem.f_dense(mu)
        np.testing.assert_allclose(rom._residual(mu, rom.solve(mu)), np.sqrt(r @ np.linalg.solve(problem.MV, r)), rtol=1e-6)
        np.testing.assert_allclose(rom._residual(mu), np.sqrt(f @ np.linalg.solve(problem.MV, f)), rtol=1e-6)

    def test_output_error(self, rom, problem, mus):
        for mu in mus:
            np.testing.assert_allclose(rom.output_error(mu), abs(problem.output(mu) - rom.output(mu)), rtol=1e-8)
            assert rom.output_error(mu) <= rom.output_error_bound(mu)

    # --- output bounds, relative bounds and missing estimators

    def test_stability_output_bound(self, rom, problem, mus):
        r"""With `StabilityDualNorm`, the output bound is :math:`\|l(\mu)\|_{U'} \|r(\mu)\|_{V'} / \beta(\mu)`."""
        for mu in mus:
            l, r = problem.l_dense(mu), problem.f_dense(mu) - problem.B_dense(mu) @ rom.reconstruct(mu)
            expected = np.sqrt(l @ np.linalg.solve(problem.MU, l)) * np.sqrt(r @ np.linalg.solve(problem.MV, r)) / problem.stability(mu)
            np.testing.assert_allclose(rom.output_error_bound(mu), expected, rtol=1e-6)

    def test_output_bound_hierarchy(self, fom, problem, mus):
        r"""True output error :math:`\leq` bound with `ExactDualNorm` :math:`\leq` bound with `StabilityDualNorm` (exact stability)."""
        rom_exact = self.make_rom(fom, output=self.output_estimator(ExactDualNorm(fom)))
        rom_stab = self.make_rom(fom)
        for rom in (rom_exact, rom_stab):
            self.add_basis(rom, self.snapshots(problem)[:, :2])
        for mu in mus:
            err, exact, stab = rom_exact.output_error(mu), rom_exact.output_error_bound(mu), rom_stab.output_error_bound(mu)
            assert err <= exact * (1 + 1e-8)
            assert exact <= stab * (1 + 1e-8)

    def test_relative_bounds(self, rom, problem, mus):
        r"""The relative bounds are :math:`\Delta / (\|U_N u_N\|_U - \Delta)` and :math:`\delta / (\|U_N u_N\|_U + \Delta)`."""
        for mu in mus:
            b = rom.error_bound(mu, aub=True, rub=True, alb=True, rlb=True)
            w = np.sqrt(rom.reconstruct(mu) @ problem.MU @ rom.reconstruct(mu))
            np.testing.assert_allclose([b['rub'], b['rlb']], [b['aub'] / (w - b['aub']), b['alb'] / (w + b['aub'])], rtol=1e-10)
            assert set(rom.error_bound(mu, aub=False, rub=True, rlb=True)) == {'rub', 'rlb'}
            np.testing.assert_allclose(rom.error_bound(mu, aub=False, rub=True), b['rub'], rtol=1e-12)

    def test_relative_output_bound(self, rom, mus):
        for mu in mus:
            b = rom.output_error_bound(mu, rub=True)
            np.testing.assert_allclose(b['rub'], b['aub'] / (abs(rom.output(mu)) - b['aub']), rtol=1e-10)

    def test_large_errors(self, rom, mus):
        """If the bound exceeds the norm of the reduced solution, there is no upper bound of the relative error."""
        mu = mus[0]
        b = rom.error_bound(mu, 1e-6 * rom.solve(mu), rub=True, rlb=True)
        assert b['aub'] < np.inf and b['rub'] == np.inf and 0 < b['rlb'] <= 1

    def test_lower_bounds(self, fom, problem, mus):
        """Lower bounds require an estimator providing them."""
        rom = self.make_rom(fom, state=ResidualStateEstimator(ExactStability(fom)))
        self.add_basis(rom, self.snapshots(problem), self.dual_snapshots(problem))
        assert set(rom.error_bound(mus[0], rub=True)) == {'aub', 'rub'}
        with pytest.raises(ValueError, match="not available"):
            rom.error_bound(mus[0], alb=True)
        with pytest.raises(ValueError, match="no lower bound"):
            rom.output_error_bound(mus[0], alb=True)
        with pytest.raises(ValueError, match="At least one"):
            rom.error_bound(mus[0], aub=False)

    def test_missing_estimators(self, fom, problem):
        rom = self.make_rom(fom, state=None, output=None)
        self.add_basis(rom, self.snapshots(problem), self.dual_snapshots(problem))
        mu = TEST_MUS[0]
        assert rom.output_error(mu) >= 0
        with pytest.raises(ValueError, match="No state estimator"):
            rom.error_bound(mu)
        with pytest.raises(ValueError, match="No output estimator"):
            rom.output_error_bound(mu)
        with pytest.raises(ValueError, match="No state estimator"):
            rom.enrich_estimators(mu, state=True)
        with pytest.raises(ValueError, match="No output estimator"):
            rom.enrich_estimators(mu, output=True)

    def test_several_outputs(self, problem, mus):
        """For two outputs, output, output error and output bounds are given per output, and the bounds hold for each."""
        l2 = AffineLinear(problem.l.theta, [np.column_stack([l_q, 2 * l_q + 1]) for l_q in problem.l_terms])
        fom = self.make_fom(problem, l=l2)
        rom = self.make_rom(fom)
        dual_snapshots = np.hstack([fom.dual.solve(mu) for mu in SNAPSHOT_MUS]) if hasattr(fom, 'dual') else None
        self.add_basis(rom, self.snapshots(problem)[:, :2], dual_snapshots)
        assert rom.shape[2] == 2
        for mu in mus:
            err, s = rom.output_error(mu), fom.output(mu)
            b = rom.output_error_bound(mu, rub=True)
            assert rom.output(mu).shape == err.shape == b['aub'].shape == b['rub'].shape == (2,)
            assert np.all(err <= b['aub'] * (1 + 1e-8)) and np.all(err / np.abs(s) <= b['rub'] * (1 + 1e-8))

    # --- nothing is computed that is not needed

    def test_no_residual_without_residual_estimator(self, fom, problem):
        rom = self.make_rom(fom, state=None, output=None)
        self.add_basis(rom, self.snapshots(problem), self.dual_snapshots(problem))
        rom.assemble()
        assert rom._residual_evaluator is None and rom._followers == []

    def test_residual_without_requirement(self, fom, problem, mus):
        """Using the residual without requiring it before sets it up on the fly, with a warning."""
        rom = self.make_rom(fom, state=None, output=None)
        self.add_basis(rom, self.snapshots(problem), self.dual_snapshots(problem))
        with pytest.warns(UserWarning, match="without being required"):
            residual = rom._residual
        assert residual in rom._followers
        r = problem.f_dense(mus[0]) - problem.B_dense(mus[0]) @ rom.reconstruct(mus[0])
        np.testing.assert_allclose(residual(mus[0], rom.solve(mus[0])), np.sqrt(r @ np.linalg.solve(problem.MV, r)), rtol=1e-6)

    def test_one_residual_for_all_estimators(self, rom):
        residual = rom._residual
        assert rom._state.rom is rom._output.rom is rom
        assert [follower for follower in rom._followers if follower is residual] == [residual]
        assert rom._residual is residual

    def test_bounds_computed_once(self, rom, mus):
        upper, lower = count_calls(rom._state, 'upper_bound'), count_calls(rom._state, 'lower_bound')
        rom.error_bound(mus[0], aub=True, rub=True, alb=True, rlb=True)
        assert len(upper) == 1 and len(lower) == 1

    def test_norm_only_for_relative_bounds(self, rom, mus):
        norm, output = count_calls(rom.U, 'norm'), count_calls(rom, 'output')
        rom.error_bound(mus[0], alb=True)
        rom.output_error_bound(mus[0])
        assert norm == [] and output == []
        rom.error_bound(mus[0], rub=True)
        rom.output_error_bound(mus[0], rub=True)
        assert len(norm) == 1 and len(output) == 1

    def test_continuity_only_for_lower_bounds(self, fom, problem, mus):
        continuity = ExactContinuity(fom)
        calls = count_calls(continuity, 'upper_bound')
        rom = self.make_rom(fom, state=ResidualStateEstimator(ExactStability(fom), continuity))
        self.add_basis(rom, self.snapshots(problem), self.dual_snapshots(problem))
        rom.error_bound(mus[0], rub=True)
        assert calls == []
        rom.error_bound(mus[0], alb=True)
        assert len(calls) == 1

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

    def output_estimator(self, dual_norm):
        return PrimalDualResidualOutputEstimator(dual_norm)

    def estimators(self, fom):
        """Primal and dual state estimator and output estimator, all sharing the stability estimator."""
        stability, continuity = ExactStability(fom), ExactContinuity(fom)
        return dict(state=ResidualStateEstimator(stability, continuity), output=self.output_estimator(StabilityDualNorm(stability)),
                    dual_state=ResidualStateEstimator(stability, continuity))

    # the primal-dual output bound is the product of the residuals, see test_output_error_bound_is_product_of_residuals
    test_stability_output_bound = None

    def add_basis(self, rom, basis, dual_basis=None):
        rom.add_basis(basis)
        rom.dual.add_basis(basis if dual_basis is None else dual_basis)

    def test_dual_rom(self, rom):
        assert rom.dual.fom is rom.fom.dual
        assert rom.dual.dual is rom
        assert rom.dual._state.rom is rom.dual and rom._output.rom is rom

    def test_shared_stability_enriched_once(self, rom):
        stability = rom._state._stability
        rom.enrich_estimators(TEST_MUS[0], state=True, output=True)
        rom.dual.enrich_estimators(TEST_MUS[0], state=True)
        assert stability.num_samples == 1  # shared by primal and dual state and output estimator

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
            expected = (rom._residual(mu, u) * rom.dual._residual(mu, z)
                        / problem.stability(mu))
            np.testing.assert_allclose(rom.output_error_bound(mu), expected, rtol=1e-8)

    def test_affine_residuals(self, rom):
        """Primal and dual model evaluate their residuals by the affine decomposition, as the inner products are parameter-independent."""
        assert isinstance(rom._residual, _AffineNormEvaluator) and isinstance(rom.dual._residual, _AffineNormEvaluator)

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
        rom = ROM(fom, trial2test=lambda basis: np.vstack([basis, np.zeros((1, basis.shape[1]))]))
        rom.add_basis(np.eye(3)[:, :2])
        assert rom.shape[:2] == (2, 2)
        rom.add_basis(np.eye(3)[:, [2]])
        assert rom.U_basis.shape == (3, 3) and rom.V_basis.shape == (4, 3)
        with pytest.raises(ValueError):
            rom.add_basis(np.ones(4))

    def test_residual_warning_only_if_needed(self, problem):
        """With a parameter-dependent test space inner product, the warning about the residual is only issued if an estimator needs it."""
        V = type(problem.V)(AffineLinear([lambda mu: mu[0], 1.0], [problem.MV, problem.MV]))
        fom = FOM(problem.B, problem.f, problem.U, V, l=problem.l, stability='direct', continuity='direct', solver=DirectSolver())
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            rom = ROM(fom, trial2test=lambda basis: basis)
        with pytest.warns(UserWarning, match="affine decomposition of the residual"):
            ResidualStateEstimator(ExactStability(fom)).rom = rom
        assert isinstance(rom._residual, _FullNormEvaluator)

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
            GalerkinROM(fom)

    @pytest.mark.parametrize("coercive, symmetric", [(True, True), (False, False)])
    def test_flags_from_fom(self, problem, coercive, symmetric):
        fom = self.fom_class(problem.B, problem.f, problem.U, l=problem.l, coercive=coercive, symmetric=symmetric)
        rom = self.make_rom(fom)
        assert rom.coercive == coercive and rom.symmetric == symmetric


class TestPrimalDualROM(PrimalDualROMContract, TestROM):
    fom_class, rom_class = PrimalDualFOM, PrimalDualROM

    def make_rom(self, fom, trial2test=None, **kwargs):
        return self.rom_class(fom, primal_trial2test=trial2test, **{**self.estimators(fom), **kwargs})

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

    test_output_error = TestPrimalDualROM.test_output_error

    def test_requires_galerkin_fom(self, problem):
        fom = PrimalDualFOM(problem.B, problem.f, problem.U, problem.V, problem.l)
        with pytest.raises(ValueError):
            PrimalDualGalerkinROM(fom)


class CountingStability(ExactStability):
    def enrich(self, mu):
        self.calls = getattr(self, 'calls', 0) + 1
        super().enrich(mu)


class CountingContinuity(ExactContinuity):
    def enrich(self, mu):
        self.calls = getattr(self, 'calls', 0) + 1
        super().enrich(mu)


class TestEnrichEstimators:
    """`ROM.enrich_estimators` enriches the selected estimators and everything they are based on, shared estimators of constants once."""

    @pytest.fixture
    def fom(self):
        problem = StationaryProblem()
        return GalerkinFOM(problem.B, problem.f, problem.U, l=problem.l, stability='direct', continuity='direct', solver=DirectSolver())

    def test_shared_stability_is_enriched_once(self, fom):
        stability, continuity = CountingStability(fom), CountingContinuity(fom)
        rom = GalerkinROM(fom, ResidualStateEstimator(stability, continuity), ResidualOutputEstimator(StabilityDualNorm(stability)))
        rom.enrich_estimators(TEST_MUS[0], state=True, output=True)
        assert (stability.num_samples, continuity.num_samples) == (1, 1)
        rom.enrich_estimators(TEST_MUS[1], output=True)
        assert (stability.num_samples, continuity.num_samples) == (2, 1)
        rom.enrich_estimators(TEST_MUS[2])
        assert (stability.num_samples, continuity.num_samples) == (2, 1)

    def test_exact_dual_norm_has_nothing_to_enrich(self, fom):
        stability = ExactStability(fom)
        rom = GalerkinROM(fom, ResidualStateEstimator(stability), ResidualOutputEstimator(ExactDualNorm(fom)))
        rom.enrich_estimators(TEST_MUS[0], output=True)
        assert stability.num_samples == 0
