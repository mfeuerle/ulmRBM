"""Tests for the stationary reduced-order models in :mod:`ulmRBM.rom`.

`ROMContract` collects the tests valid for every reduced-order model, mostly properties known from
RB theory (exactness for a full basis, Galerkin orthogonality, quasi-optimality, rigorous error bounds).
The primal-dual ROMs inherit all tests of their primal counterparts and fulfill `PrimalDualROMContract`.
"""

import warnings

import numpy as np
import pytest

from ulmRBM.fom import FOM, GalerkinFOM, PrimalDualFOM, PrimalDualGalerkinFOM
from ulmRBM.rom import OnlineEfficiencyWarning, ROM, GalerkinROM, PrimalDualROM, PrimalDualGalerkinROM
from ulmRBM.rom.estimators import SCMStability, SCMContinuity, ResidualStateEstimator, ResidualOutputEstimator, PrimalDualResidualOutputEstimator, StabilityDualError, ExactDualError, StabilityEstimator, ExactStability, ExactContinuity
from ulmRBM.solver import DirectSolver
from ulmRBM.products import EuclideanInnerProduct
from ulmRBM.affine import AffineLinear
from tests.problems import StationaryProblem, as_dense
from ulmRBM.rom.estimators._norms import _AffineNormEvaluator, _FullNormEvaluator
from ulmRBM.rom._following import BasisKey
from tests.rom.common import SNAPSHOT_MUS, TEST_MUS, count_calls, CountingStability, CountingContinuity, BasisRecorder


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

    def output_estimator(self, dual_error):
        return ResidualOutputEstimator(dual_error)

    def estimators(self, fom):
        """State and output estimator, sharing the stability estimator."""
        stability = ExactStability(fom)
        return dict(state=ResidualStateEstimator(stability, ExactContinuity(fom)), output=self.output_estimator(StabilityDualError(stability)))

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
        """The bases are only changed by adding basis vectors and orthonormalizing."""
        with pytest.raises(AttributeError):
            rom.U_basis = rom.U_basis
        with pytest.raises(AttributeError):
            rom.V_basis = rom.V_basis

    @pytest.mark.parametrize("key", [BasisKey.TRIAL, BasisKey.TEST])
    def test_follower_gets_the_basis(self, rom, problem, key):
        """A follower of the trial or test basis gets the current basis and all later changes."""
        mu = TEST_MUS[0]
        basis = lambda: rom.U_basis if key == BasisKey.TRIAL else rom.V_basis(mu)
        recorder = BasisRecorder(mu)
        rom._add_follower(recorder, key)
        np.testing.assert_allclose(recorder.W, basis(), rtol=1e-12)
        new = np.array([1.5, 1.5])
        self.add_basis(rom, problem.solution(new), problem.dual_solution(new))
        np.testing.assert_allclose(recorder.W, basis(), rtol=1e-12)
        rom.orthonormalize()
        np.testing.assert_allclose(recorder.W, basis(), rtol=1e-10, atol=1e-12)

    def test_follower_follows_one_basis(self, rom):
        """Adding a follower again does nothing; a follower of one basis cannot follow another one, even if both coincide as for a Galerkin model."""
        recorder = BasisRecorder(TEST_MUS[0])
        rom._add_follower(recorder, BasisKey.TRIAL)
        rom._add_follower(recorder, BasisKey.TRIAL)
        assert sum(follower is recorder for followers in rom._followers.values() for follower in followers) == 1
        with pytest.raises(ValueError, match="already follows another basis"):
            rom._add_follower(recorder, BasisKey.TEST)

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
            self.make_rom(fom, output=self.output_estimator(ExactDualError(other)))

    def test_estimators_must_have_right_kind(self, fom):
        with pytest.raises(ValueError, match="must be a StateEstimator"):
            self.make_rom(fom, state=self.output_estimator(ExactDualError(fom)))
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
        """Resetting the bases is passed on to the followers."""
        rom.error_bound(TEST_MUS[0])
        basis = rng.standard_normal((problem.n, 2))
        rom._reset_basis(BasisKey.TRIAL)
        rom._reset_basis(BasisKey.TEST)
        assert rom.U_basis is None and rom.V_basis is None
        rom.add_basis(basis)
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
        r"""With `StabilityDualError`, the output bound is :math:`\|l(\mu)\|_{U'} \|r(\mu)\|_{V'} / \beta(\mu)`."""
        for mu in mus:
            l, r = problem.l_dense(mu), problem.f_dense(mu) - problem.B_dense(mu) @ rom.reconstruct(mu)
            expected = np.sqrt(l @ np.linalg.solve(problem.MU, l)) * np.sqrt(r @ np.linalg.solve(problem.MV, r)) / problem.stability(mu)
            np.testing.assert_allclose(rom.output_error_bound(mu), expected, rtol=1e-6)

    def test_output_bound_hierarchy(self, fom, problem, mus):
        r"""True output error :math:`\leq` bound with `ExactDualError` :math:`\leq` bound with `StabilityDualError` (exact stability)."""
        rom_exact = self.make_rom(fom, output=self.output_estimator(ExactDualError(fom)))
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
        assert rom._residual_evaluator is None and all(followers == [] for followers in rom._followers.values())

    def test_residual_without_requirement(self, fom, problem, mus):
        """Using the residual without requiring it before sets it up on the fly, with a warning."""
        rom = self.make_rom(fom, state=None, output=None)
        self.add_basis(rom, self.snapshots(problem), self.dual_snapshots(problem))
        with pytest.warns(OnlineEfficiencyWarning, match="not required before"):
            residual = rom._residual
        assert residual in rom._followers[BasisKey.TRIAL]
        r = problem.f_dense(mus[0]) - problem.B_dense(mus[0]) @ rom.reconstruct(mus[0])
        np.testing.assert_allclose(residual(mus[0], rom.solve(mus[0])), np.sqrt(r @ np.linalg.solve(problem.MV, r)), rtol=1e-6)

    def test_one_residual_for_all_estimators(self, rom):
        residual = rom._residual
        assert rom._state.rom is rom._output.rom is rom
        assert [follower for follower in rom._followers[BasisKey.TRIAL] if follower is residual] == [residual]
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

    def output_estimator(self, dual_error):
        return PrimalDualResidualOutputEstimator(dual_error)

    def estimators(self, fom):
        """Primal and dual state estimator and output estimator, all sharing the stability estimator."""
        stability, continuity = ExactStability(fom), ExactContinuity(fom)
        return dict(state=ResidualStateEstimator(stability, continuity), output=self.output_estimator(StabilityDualError(stability)),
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

    def test_invalid_test_basis_changes_nothing(self, fom, problem):
        """If the trial-to-test operator gives invalid test basis vectors, neither basis nor any follower is changed."""
        rom = self.make_rom(fom, trial2test=lambda basis: basis if basis.shape[1] > 1 else np.ones((problem.n + 1, 1)))
        rom.add_basis(self.snapshots(problem))
        recorder = BasisRecorder(TEST_MUS[0])
        rom._add_follower(recorder, BasisKey.TRIAL)
        U, V = rom.U_basis.copy(), rom.V_basis(None).copy()
        with pytest.raises(ValueError, match="incompatible dimension"):
            rom.add_basis(problem.solution(np.array([1.5, 1.5])))
        np.testing.assert_array_equal(rom.U_basis, U)
        np.testing.assert_array_equal(rom.V_basis(None), V)
        np.testing.assert_array_equal(recorder.W, U)

    def test_test_basis_needs_same_coefficient_functions(self, fom, problem):
        r"""New test basis vectors are appended term by term, so they need the coefficient functions :math:`\theta_q(\mu)` of the test basis; otherwise nothing is changed."""
        theta = lambda mu: mu[0]
        rom = self.make_rom(fom, trial2test=lambda basis: AffineLinear([theta], [basis]))
        rom.add_basis(self.snapshots(problem)[:, :2])
        rom.add_basis(self.snapshots(problem)[:, 2:])  # the same coefficient function: appended
        mu = TEST_MUS[0]
        np.testing.assert_allclose(rom.V_basis(mu), mu[0] * rom.U_basis)
        U, V = rom.U_basis.copy(), rom.V_basis(mu).copy()
        rom._trial2test_operator = lambda basis: AffineLinear([lambda mu: mu[0]], [basis])  # equal, but another object
        with pytest.raises(ValueError, match="other affine coefficient functions"):
            rom.add_basis(problem.solution(np.array([1.5, 1.5])))
        rom._trial2test_operator = lambda basis: basis  # constant columns for a test basis with theta(mu) = mu[0]
        with pytest.raises(ValueError, match="other affine coefficient functions"):
            rom.add_basis(problem.solution(np.array([1.5, 1.5])))
        np.testing.assert_array_equal(rom.U_basis, U)
        np.testing.assert_array_equal(rom.V_basis(mu), V)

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
        with pytest.warns(OnlineEfficiencyWarning, match="residual of the reduced-order model is not online-efficient"):
            ResidualStateEstimator(ExactStability(fom)).rom = rom
        assert isinstance(rom._residual, _FullNormEvaluator)

    def test_parametric_test_space_needs_trial2test(self, problem):
        """For a parameter-dependent test space inner product, the default supremizer gives no affine test basis."""
        V = type(problem.V)(AffineLinear([lambda mu: mu[0], 1.0], [problem.MV, problem.MV]))
        fom = FOM(problem.B, problem.f, problem.U, V, l=problem.l, solver=DirectSolver())
        with pytest.raises(ValueError, match="trial-to-test operator"):
            ROM(fom).add_basis(problem.solution(SNAPSHOT_MUS[0]))
        ROM(fom, trial2test=lambda basis: basis).add_basis(problem.solution(SNAPSHOT_MUS[0]))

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

    def test_test_space_is_trial_space(self, rom, problem):
        """The reduced test space inner product is the reduced trial space inner product, also after changes of the basis."""
        assert rom.V is rom.U
        self.add_basis(rom, problem.solution(np.array([1.5, 1.5])), problem.dual_solution(np.array([1.5, 1.5])))
        rom.orthonormalize()
        assert rom.V is rom.U

    def test_parametric_inner_product(self, problem):
        """A Galerkin model needs no trial-to-test operator, also for a parameter-dependent inner product."""
        U = type(problem.U)(AffineLinear([lambda mu: mu[0], 1.0], [problem.MU, problem.MU]))
        rom = self.rom_class(self.fom_class(problem.B, problem.f, U, l=problem.l, solver=DirectSolver()))
        self.add_basis(rom, self.snapshots(problem), self.dual_snapshots(problem))
        np.testing.assert_array_equal(rom.V_basis(None), rom.U_basis)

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


class TestEnrichEstimators:
    """`ROM.enrich_estimators` enriches the selected estimators and everything they are based on, shared estimators of constants once."""

    @pytest.fixture
    def fom(self):
        problem = StationaryProblem()
        return GalerkinFOM(problem.B, problem.f, problem.U, l=problem.l, stability='direct', continuity='direct', solver=DirectSolver())

    def test_shared_stability_is_enriched_once(self, fom):
        stability, continuity = CountingStability(fom), CountingContinuity(fom)
        rom = GalerkinROM(fom, ResidualStateEstimator(stability, continuity), ResidualOutputEstimator(StabilityDualError(stability)))
        rom.enrich_estimators(TEST_MUS[0], state=True, output=True)
        assert (stability.num_samples, continuity.num_samples) == (1, 1)
        rom.enrich_estimators(TEST_MUS[1], output=True)
        assert (stability.num_samples, continuity.num_samples) == (2, 1)
        rom.enrich_estimators(TEST_MUS[2])
        assert (stability.num_samples, continuity.num_samples) == (2, 1)

    def test_exact_dual_error_has_nothing_to_enrich(self, fom):
        stability = ExactStability(fom)
        rom = GalerkinROM(fom, ResidualStateEstimator(stability), ResidualOutputEstimator(ExactDualError(fom)))
        rom.enrich_estimators(TEST_MUS[0], output=True)
        assert stability.num_samples == 0
