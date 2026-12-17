"""Tests for :class:`ulmRBM.rom.StationaryTimeSteppingGalerkinROM`."""

import numpy as np
import pytest

from ulmRBM.rom import StationaryTimeSteppingGalerkinROM
from ulmRBM.rom.estimators import ExactStability, ExactContinuity, TimeSteppingResidualStateEstimator, StabilityEstimator
from ulmRBM.rom.estimators._norms import _TimeSteppingNormEvaluator
from ulmRBM.rom.estimators._norms import _AffineNormEvaluator, _FullNormEvaluator
from ulmRBM.rom._following import BasisKey
from ulmRBM.fom import ParametricGalerkinOperator, StationaryTimeSteppingGalerkinFOM
from ulmRBM.products import MatrixInnerProduct
from ulmRBM.affine import AffineLinear, wrap_affinelinear
from ulmRBM.products import EuclideanInnerProduct
from tests.fom.test_timestepping import build_fom, SCHEMES
from tests.rom.common import BasisRecorder
from tests.problems import CountingSolver

MUS = [0.6, 1.3, 1.9]
SNAPSHOT_MU = 1.0


@pytest.fixture(params=list(SCHEMES))
def scheme(request):
    return request.param


@pytest.fixture
def fom(heat_problem, scheme):
    return build_fom(heat_problem, scheme, l=wrap_affinelinear(heat_problem.l_vec))


def make_state(fom):
    return TimeSteppingResidualStateEstimator(ExactStability(fom.LI), ExactContinuity(fom.LE))


def make_rom(fom, **kwargs):
    kwargs.setdefault('state', make_state(fom))
    return StationaryTimeSteppingGalerkinROM(fom, **kwargs)


@pytest.fixture
def rom(fom):
    """ROM with a (non-exact) two-dimensional basis."""
    rom = make_rom(fom)
    rom.add_basis(fom.solve(SNAPSHOT_MU).u[:, [2, -1]])
    return rom


@pytest.fixture
def full_rom(fom, heat_problem):
    rom = make_rom(fom)
    rom.add_basis(np.linalg.qr(np.random.default_rng(0).standard_normal((heat_problem.n, heat_problem.n)))[0])
    return rom


def test_add_basis(fom, heat_problem):
    rom = make_rom(fom)
    assert rom.n == 0
    rom.add_basis(np.ones(heat_problem.n))
    rom.add_basis(np.eye(heat_problem.n)[:, :2])
    assert rom.n == 3 and rom.W_basis.shape == (heat_problem.n, 3)
    with pytest.raises(ValueError):
        rom.add_basis(np.ones(heat_problem.n + 1))


def test_basis_is_read_only(rom):
    with pytest.raises(AttributeError):
        rom.W_basis = rom.W_basis


def test_flags_from_fom(rom):
    assert rom.LI.coercive and rom.LI.symmetric
    assert not rom.LE.coercive and rom.LE.symmetric


def test_estimator_kind(fom):
    with pytest.raises(ValueError, match="must be a TimeSteppingStateEstimator"):
        make_rom(fom, state=ExactStability(fom.LI))


def test_residual_is_affine(rom):
    """For a parameter-independent inner product, the residual is evaluated online-efficiently."""
    assert isinstance(rom._residual, _TimeSteppingNormEvaluator)
    assert isinstance(rom._residual._residual, _AffineNormEvaluator)
    assert rom._residual in rom._followers[BasisKey.TRIAL]


@pytest.mark.parametrize("key", [BasisKey.TRIAL, BasisKey.TEST])
def test_follower_gets_the_basis(rom, fom, key):
    """A follower of the trial or test basis, both the basis W, gets the current basis and all later changes."""
    recorder = BasisRecorder(None)
    rom._add_follower(recorder, key)
    np.testing.assert_allclose(recorder.W, rom.W_basis, rtol=1e-12)
    rom.add_basis(fom.solve(MUS[0]).u[:, [-1]])
    np.testing.assert_allclose(recorder.W, rom.W_basis, rtol=1e-12)
    rom.orthonormalize()
    np.testing.assert_allclose(recorder.W, rom.W_basis, rtol=1e-10, atol=1e-12)


def test_no_residual_without_estimator(fom):
    rom = make_rom(fom, state=None)
    rom.add_basis(fom.solve(SNAPSHOT_MU).u[:, [2, -1]])
    rom.assemble()
    assert rom._residual_evaluator is None and all(followers == [] for followers in rom._followers.values())


def test_full_basis_reproduces_fom(full_rom, fom):
    for mu in MUS:
        u = full_rom.reconstruct(mu)
        np.testing.assert_allclose(u.u, fom.solve(mu).u, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(u.t, fom.t)
        assert np.max(full_rom.error(mu)) < 1e-10
        assert np.max(full_rom.error_bound(mu)) < 1e-6


def test_galerkin_orthogonality_per_time_step(rom, fom):
    W = rom.W_basis
    for mu in MUS:
        u = rom.reconstruct(mu).u
        r = fom.LE.B(mu) @ u[:, :-1] + fom.b(mu) - fom.LI.B(mu) @ u[:, 1:]
        np.testing.assert_allclose(W.T @ r, 0, atol=1e-10)


def test_initial_value_is_orthogonal_projection(rom, fom, heat_problem):
    W, M = rom.W_basis, heat_problem.M
    for mu in MUS:
        u0 = fom.u0(mu)
        expected = W @ np.linalg.solve(W.T @ M @ W, W.T @ M @ u0)
        np.testing.assert_allclose(rom.reconstruct(mu).u[:, 0], expected, rtol=1e-8, atol=1e-12)


def test_error_matches_definition(rom, fom, heat_problem):
    for mu in MUS:
        e = fom.solve(mu).u - rom.reconstruct(mu).u
        expected = np.sqrt(np.einsum('ik,ij,jk->k', e, heat_problem.M, e))
        np.testing.assert_allclose(rom.error(mu), expected, rtol=1e-8, atol=1e-14)


def test_error_bound_is_rigorous(rom):
    for mu in MUS:
        error, bound = rom.error(mu), rom.error_bound(mu)
        assert error.shape == bound.shape == (rom.K + 1,)
        assert np.all(error <= bound * (1 + 1e-8) + 1e-14)


def test_orthonormalize(rom, heat_problem):
    before = [rom.reconstruct(mu).u for mu in MUS]
    rom.orthonormalize()
    np.testing.assert_allclose(rom.W_basis.T @ heat_problem.M @ rom.W_basis, np.eye(rom.n), atol=1e-10)
    for mu, u in zip(MUS, before):
        np.testing.assert_allclose(rom.reconstruct(mu).u, u, rtol=1e-8, atol=1e-10)
    rom.orthonormalize(EuclideanInnerProduct(heat_problem.n))
    np.testing.assert_allclose(rom.W_basis.T @ rom.W_basis, np.eye(rom.n), atol=1e-10)


def test_reduced_operators_keep_constants(full_rom, fom):
    np.testing.assert_allclose(full_rom.LI.stability(MUS[0]), fom.LI.stability(MUS[0]), rtol=1e-6)


def test_output(full_rom, fom):
    np.testing.assert_allclose(full_rom.output(MUS[0]), fom.output(MUS[0]), rtol=1e-8)


def test_several_outputs(heat_problem, scheme):
    L = np.column_stack([heat_problem.l_vec, np.ones(heat_problem.n)])
    fom = build_fom(heat_problem, scheme, l=wrap_affinelinear(L))
    rom = make_rom(fom)
    rom.add_basis(np.eye(heat_problem.n))
    out = rom.output(MUS[0])
    assert out.shape == (2,)
    np.testing.assert_allclose(out, fom.output(MUS[0]), rtol=1e-8)


def test_empty_rom_has_no_operators(fom):
    rom = make_rom(fom)
    assert rom.LI.B is None and rom.LE is None and rom.l is None


def test_solver_is_kept_on_basis_changes(fom, heat_problem):
    """The solver of the reduced model is used for all bases, each basis factorized once per parameter."""
    solver = CountingSolver()
    rom = make_rom(fom, solver=solver)
    for N in (2, 4):
        rom.add_basis(fom.solve(SNAPSHOT_MU).u[:, [N, -N]])
        rom.solve(MUS[0])
        rom.solve(MUS[0])
    assert solver.count == 2


@pytest.mark.parametrize('parametric', [False, True])
def test_initial_value_projection(heat_problem, parametric):
    r"""The reduced initial value is the orthogonal projection onto the basis in the inner product of :math:`W`, least squares for a parameter-dependent :math:`W`."""
    fom = build_fom(heat_problem, 'implicit_euler')
    if parametric:
        fom.W = MatrixInnerProduct(AffineLinear([lambda mu: 1.0], [heat_problem.M]))
    rom = make_rom(fom)
    Wb = np.random.default_rng(0).standard_normal((heat_problem.n, 3))
    rom.add_basis(Wb)
    rom.assemble()
    u0 = fom.u0(MUS[0])
    if parametric:
        expected = np.linalg.lstsq(Wb, u0, rcond=None)[0]
    else:
        M = heat_problem.M if not hasattr(heat_problem.M, 'toarray') else heat_problem.M.toarray()
        expected = np.linalg.solve(Wb.T @ M @ Wb, Wb.T @ M @ u0)
    np.testing.assert_allclose(rom.u0(MUS[0]), expected, rtol=1e-8)


def test_missing_estimator(fom):
    rom = make_rom(fom, state=None)
    rom.add_basis(fom.solve(SNAPSHOT_MU).u[:, [2, -1]])
    rom.solve(MUS[0])
    with pytest.raises(ValueError, match="No state estimator"):
        rom.error_bound(MUS[0])
    with pytest.raises(ValueError, match="No state estimator"):
        rom.enrich_estimators(MUS[0], state=True)


def test_enrich_estimators(fom):
    stability, continuity = ExactStability(fom.LI), ExactContinuity(fom.LE)
    rom = make_rom(fom, state=TimeSteppingResidualStateEstimator(stability, continuity))
    rom.enrich_estimators(MUS[0])
    assert stability.num_samples == continuity.num_samples == 0
    rom.enrich_estimators(MUS[0], state=True)
    assert stability.num_samples == continuity.num_samples == 1


def test_relative_bounds(rom, fom, heat_problem):
    """The relative bound per time point is :math:`\\Delta_k / (\\|W u_{N,k}\\|_W - \\Delta_k)`; there is no lower bound."""
    for mu in MUS:
        b = rom.error_bound(mu, rub=True)
        u = rom.reconstruct(mu).u
        w = np.sqrt(np.einsum('ik,ij,jk->k', u, heat_problem.M, u))
        expected = np.where(b['aub'] < w, b['aub'] / np.where(b['aub'] < w, w - b['aub'], 1), np.inf)
        np.testing.assert_allclose(b['rub'], expected, rtol=1e-10)
        error, norm = rom.error(mu), np.sqrt(np.einsum('ik,ij,jk->k', fom.solve(mu).u, heat_problem.M, fom.solve(mu).u))
        assert np.all(error / norm <= b['rub'] * (1 + 1e-8) + 1e-14)
    with pytest.raises(ValueError, match="no lower bound"):
        rom.error_bound(MUS[0], alb=True)


@pytest.mark.parametrize("parametric", [False, True], ids=['affine', 'full'])
class TestTimeSteppingResidual:
    """Residual norms and initial error of the reduced time-stepping scheme against dense references, for the affine and the full evaluation."""

    @pytest.fixture
    def setup(self, heat_problem, scheme, parametric):
        """Residual evaluator and the dense references for a basis ``W`` and coefficients ``u``."""
        problem = heat_problem
        W = problem.W
        if parametric:  # the same inner product, but flagged parameter-dependent, so the full evaluation is used
            W = MatrixInnerProduct(AffineLinear([lambda mu: 0.5, lambda mu: 0.5], [problem.M, problem.M]))
        LI, LE, b, t = SCHEMES[scheme](problem.A, problem.M, problem.f, (0, problem.T), problem.K)
        fom = StationaryTimeSteppingGalerkinFOM(ParametricGalerkinOperator(LI, W, coercive=True), ParametricGalerkinOperator(LE, W), b, problem.u0, t)
        residual = _TimeSteppingNormEvaluator(fom)
        M = problem.M

        def residual_norms(mu, Wb, u):
            r = fom.b(mu) + fom.LE.B(mu) @ Wb @ u[:, :-1] - fom.LI.B(mu) @ Wb @ u[:, 1:]
            return np.sqrt(np.einsum('ik,ik->k', r, np.linalg.solve(M, r)))

        def initial_error(mu, Wb, u):
            e = fom.u0(mu) - Wb @ u[:, 0]
            return np.sqrt(e @ M @ e)

        return fom, residual, residual_norms, initial_error

    def test_evaluator_kind(self, setup, parametric):
        _, residual, _, _ = setup
        kind = _FullNormEvaluator if parametric else _AffineNormEvaluator
        assert isinstance(residual._residual, kind) and isinstance(residual._initial, kind)

    def test_empty_basis(self, setup, heat_problem):
        fom, residual, residual_norms, initial_error = setup
        u, Wb = np.zeros((0, fom.K + 1)), np.zeros((heat_problem.n, 0))
        for mu in MUS:
            np.testing.assert_allclose(residual.residual_norms(mu, u), residual_norms(mu, Wb, u), rtol=1e-8)
            np.testing.assert_allclose(residual.initial_error(mu, u), initial_error(mu, Wb, u), rtol=1e-8)

    @pytest.mark.parametrize("evaluate_always", [True, False])
    def test_basis_changes(self, setup, heat_problem, rng, evaluate_always):
        """Correct after a sequence of basis changes, evaluated after each change or only at the end."""
        fom, residual, residual_norms, initial_error = setup
        Wb = np.zeros((heat_problem.n, 0))
        changes = [('add', 2), ('rotate', 2), ('add', 1), ('rotate', 3), ('reset', 0), ('add', 2), ('rotate', 2)]
        for i, (change, N) in enumerate(changes):
            if change == 'add':
                new = rng.standard_normal((heat_problem.n, N))
                residual.add_basis(new)
                Wb = np.hstack([Wb, new])
            elif change == 'rotate':
                Q = rng.standard_normal((N, N))
                residual.rotate_basis(Q)
                Wb = Wb @ Q
            else:
                residual.reset_basis()
                Wb = np.zeros((heat_problem.n, 0))
            if evaluate_always or i == len(changes) - 1:
                u = rng.standard_normal((Wb.shape[1], fom.K + 1))
                for mu in MUS:
                    np.testing.assert_allclose(residual.residual_norms(mu, u), residual_norms(mu, Wb, u), rtol=1e-6)
                    np.testing.assert_allclose(residual.initial_error(mu, u), initial_error(mu, Wb, u), rtol=1e-6)


class TestResidualTimeSteppingStateEstimator:

    def test_recursion(self, rom, fom, heat_problem):
        r"""The bound is :math:`\\Delta_0 = \\|u_0 - W u_{N,0}\\|_W` and :math:`\\Delta_{k+1} = (\\gamma^E \\Delta_k + \\|r_k\\|_{W'}) / \\sigma^I`."""
        M = heat_problem.M
        for mu in MUS:
            u = rom.reconstruct(mu).u
            r = fom.b(mu) + fom.LE.B(mu) @ u[:, :-1] - fom.LI.B(mu) @ u[:, 1:]
            r = np.sqrt(np.einsum('ik,ik->k', r, np.linalg.solve(M, r)))
            e0 = fom.u0(mu) - u[:, 0]
            delta = [np.sqrt(e0 @ M @ e0)]
            for r_k in r:
                delta.append((fom.LE.continuity(mu) * delta[-1] + r_k) / fom.LI.stability(mu))
            bound = rom._state.upper_bound(mu, rom.solve(mu))
            assert bound.shape == (rom.K + 1,)
            np.testing.assert_allclose(bound, delta, rtol=1e-6)
            np.testing.assert_allclose(rom.error_bound(mu), bound, rtol=1e-12)

    def test_operators_must_match(self, fom, rom):
        with pytest.raises(ValueError, match="implicit operator"):
            make_rom(fom, state=TimeSteppingResidualStateEstimator(ExactStability(fom.LE), ExactContinuity(fom.LE)))
        with pytest.raises(ValueError, match="explicit operator"):
            make_rom(fom, state=TimeSteppingResidualStateEstimator(ExactStability(fom.LI), ExactContinuity(fom.LI)))

    def test_enrich(self, fom):
        stability, continuity = ExactStability(fom.LI), ExactContinuity(fom.LE)
        TimeSteppingResidualStateEstimator(stability, continuity).enrich(MUS[0])
        assert stability.num_samples == continuity.num_samples == 1

    def test_vanishing_stability(self, fom, rom):
        class VanishingStability(StabilityEstimator):
            def lower_bound(self, mu):
                return 0.0
        vanishing = make_rom(fom, state=TimeSteppingResidualStateEstimator(VanishingStability(fom.LI), ExactContinuity(fom.LE)))
        vanishing.add_basis(rom.W_basis)
        assert np.all(vanishing.error_bound(MUS[0])[1:] == np.inf)
