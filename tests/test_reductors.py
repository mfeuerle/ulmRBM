"""Tests for :mod:`ulmRBM.reductors`.

The algorithms are tested by their defining properties: the returned flags and indices, the size of the
constructed bases and the (estimated) error after termination on the training set.
"""

import numpy as np
import pytest

from ulmRBM.fom import GalerkinFOM, FOM, PrimalDualFOM, PrimalDualGalerkinFOM
from ulmRBM.rom import (GalerkinROM, ROM, PrimalDualGalerkinROM, StationaryTimeSteppingGalerkinROM, ExactStability, ExactContinuity,
                        ResidualStateEstimator, ResidualOutputEstimator, PrimalDualResidualOutputEstimator, StabilityDualNorm)
from ulmRBM.reductors import greedy_rbm, pod_rbm, pod_greedy_rbm, primaldual_greedy_rbm
from ulmRBM.affine import AffineLinear, wrap_affinelinear
from ulmRBM.solver import DirectSolver
from ulmRBM.products import EuclideanInnerProduct
from tests.problems import StationaryProblem, HeatProblem, parameter_grid
from tests.fom.test_timestepping import build_fom

TRAIN = parameter_grid(6)


@pytest.fixture(params=[True, False], ids=['galerkin', 'petrov-galerkin'])
def problem(request):
    return StationaryProblem(n=12, galerkin=request.param)


def make_rom(problem, fom_class=None, rom_class=None, stability_class=ExactStability, l=None):
    """Reduced model with state and output estimator (and dual state estimator for primal-dual models), all sharing one stability estimator."""
    kwargs = dict(l=problem.l if l is None else l, stability='direct', continuity='direct', solver=DirectSolver())
    if problem.galerkin:
        fom = (fom_class or GalerkinFOM)(problem.B, problem.f, problem.U, coercive=True, **kwargs)
        rom_class = rom_class or GalerkinROM
    else:
        fom = (fom_class or FOM)(problem.B, problem.f, problem.U, problem.V, **kwargs)
        rom_class = rom_class or ROM
    stability, continuity = stability_class(fom), ExactContinuity(fom)
    estimators = dict(state=ResidualStateEstimator(stability, continuity))
    if isinstance(fom, PrimalDualFOM):
        estimators.update(output=PrimalDualResidualOutputEstimator(StabilityDualNorm(stability)), dual_state=ResidualStateEstimator(stability, continuity))
    else:
        estimators.update(output=ResidualOutputEstimator(StabilityDualNorm(stability)))
    return rom_class(fom, **estimators)


class TestGreedy:

    @pytest.mark.parametrize("strong", [False, True], ids=['weak', 'strong'])
    @pytest.mark.parametrize("use_output", [False, True], ids=['state', 'output'])
    def test_reaches_tolerance(self, problem, strong, use_output):
        tol = 1e-3
        rom = make_rom(problem)
        flag, err, idx = greedy_rbm(rom, TRAIN, N=problem.n, tol=tol, strong=strong, use_output=use_output, display=False)
        assert flag == 0
        assert err[-1] < tol
        assert len(idx) == rom.shape[1] == len(set(idx))
        if use_output:
            measure = rom.output_error if strong else rom.output_error_bound
        else:
            measure = rom.error if strong else rom.error_bound
        assert max(measure(mu) for mu in TRAIN) < tol

    @pytest.mark.parametrize("strong", [False, True], ids=['weak', 'strong'])
    def test_several_outputs(self, problem, strong):
        """For several outputs, the greedy uses the maximum over the outputs."""
        l2 = AffineLinear(problem.l.theta, [np.column_stack([l_q, 2 * l_q + 1]) for l_q in problem.l_terms])
        rom, tol = make_rom(problem, l=l2), 1e-3
        flag, err, _ = greedy_rbm(rom, TRAIN, N=problem.n, tol=tol, strong=strong, use_output=True, display=False)
        measure = rom.output_error if strong else rom.output_error_bound
        assert flag == 0 and max(np.max(measure(mu)) for mu in TRAIN) < tol

    def test_errors_decrease(self, problem):
        rom = make_rom(problem)
        _, err, _ = greedy_rbm(rom, TRAIN, N=6, tol=0.0, strong=True, display=False)
        assert np.all(np.diff(err[1:-1]) <= 1e-12)  # strong greedy errors are monotone

    def test_selects_maximum_error(self, problem):
        rom = make_rom(problem)
        greedy_rbm(rom, TRAIN, N=2, tol=0.0, display=False)
        expected = np.argmax([rom.error_bound(mu) for mu in TRAIN])
        _, _, idx = greedy_rbm(rom, TRAIN, N=1, tol=0.0, display=False)
        assert idx[0] == expected

    def test_maximum_basis_size(self, problem):
        rom = make_rom(problem)
        flag, err, idx = greedy_rbm(rom, TRAIN, N=3, tol=0.0, display=False)
        assert flag == 1 and rom.shape[1] == 3 and len(idx) == 3
        assert np.isnan(err[-1])

    def test_training_set_exhausted(self, problem):
        rom = make_rom(problem)
        flag, _, idx = greedy_rbm(rom, TRAIN[:3], N=10, tol=-1.0, display=False)
        assert flag == 2 and sorted(idx) == [0, 1, 2]

    def test_basis_is_orthonormal(self, problem):
        rom = make_rom(problem)
        greedy_rbm(rom, TRAIN, N=4, tol=0.0, display=False)
        np.testing.assert_allclose(rom.U_basis.T @ problem.MU @ rom.U_basis, np.eye(4), atol=1e-10)
        rom = make_rom(problem)
        greedy_rbm(rom, TRAIN, N=4, tol=0.0, ortho=EuclideanInnerProduct(problem.n), display=False)
        np.testing.assert_allclose(rom.U_basis.T @ rom.U_basis, np.eye(4), atol=1e-10)

    def test_provided_snapshots_and_callback(self, problem):
        rom = make_rom(problem)
        snapshots = [problem.solution(mu) for mu in TRAIN]
        calls = []
        greedy_rbm(rom, TRAIN, N=2, tol=0.0, strong=snapshots, display=False, callback=lambda *args: calls.append(args))
        assert len(calls) == 2
        _, mu, u = calls[0]
        np.testing.assert_allclose(u, problem.solution(mu))
        with pytest.raises(ValueError):
            greedy_rbm(make_rom(problem), TRAIN, N=2, strong=snapshots[:-1], display=False)

    def test_infinite_error_bound_is_selected(self, problem):
        class VanishingStability(ExactStability):
            def lower_bound(self, mu):
                return 0.0 if np.allclose(mu, TRAIN[5]) else super().lower_bound(mu)

        rom = make_rom(problem, stability_class=VanishingStability)
        _, _, idx = greedy_rbm(rom, TRAIN, N=2, tol=0.0, display=False)
        assert idx[1] == 5

    def test_all_infinite_error_bounds_can_be_selected(self, problem):
        class VanishingStability(ExactStability):
            def lower_bound(self, mu):
                return 0.0 if np.allclose(mu, TRAIN[4]) or np.allclose(mu, TRAIN[5]) else super().lower_bound(mu)

        selected = set()
        np.random.seed(0)
        for _ in range(20):
            rom = make_rom(problem, stability_class=VanishingStability)
            selected.add(greedy_rbm(rom, TRAIN, N=2, tol=0.0, display=False)[2][1])
        assert selected == {4, 5}

    def test_output_requires_functional(self, problem):
        rom = make_rom(problem)
        rom.fom.l = None
        with pytest.raises(ValueError):
            greedy_rbm(rom, TRAIN, N=2, use_output=True, display=False)


class TestPOD:

    def test_error_matches_projection_error(self, problem):
        """The returned POD error is the root mean square projection error onto the POD space."""
        rom = make_rom(problem)
        S = np.array([problem.solution(mu) for mu in TRAIN])
        _, err, err_full = pod_rbm(rom, S, N=4, tol=1e-14, snapshots=True, display=False)
        assert rom.shape[1] == 4
        P = rom.U_basis  # orthonormal w.r.t. U
        M = problem.MU
        E = S.T - P @ (P.T @ M @ S.T)
        rms = np.sqrt(np.mean(np.einsum('ik,ij,jk->k', E, M, E)))
        np.testing.assert_allclose(err_full[3], rms, rtol=1e-6)  # err_full[i-1] uses i basis vectors
        np.testing.assert_array_equal(err, err_full[:4])

    @pytest.mark.parametrize("tol", [1e-1, 1e-3])
    def test_reaches_tolerance(self, problem, tol):
        rom = make_rom(problem)
        flag, err, err_full = pod_rbm(rom, TRAIN, N=problem.n, tol=tol, display=False)
        assert flag == 0
        assert err[-1] < tol
        assert len(err) == rom.shape[1]

    def test_maximum_basis_size(self, problem):
        rom = make_rom(problem)
        flag, _, _ = pod_rbm(rom, TRAIN, N=2, tol=1e-14, display=False)
        assert flag == 1 and rom.shape[1] == 2

    def test_zero_tolerance(self, problem):
        rom = make_rom(problem)
        flag, _, _ = pod_rbm(rom, TRAIN, N=2, tol=0.0, display=False)
        assert flag == 1 and rom.shape[1] == 2

    def test_rejects_parametric_inner_product(self, problem):
        from ulmRBM.products import MatrixInnerProduct
        from ulmRBM.affine import AffineLinear
        U = MatrixInnerProduct(AffineLinear([lambda mu: mu[0]], [problem.MU]))
        with pytest.raises(ValueError):
            pod_rbm(make_rom(problem), TRAIN, N=2, U=U, display=False)


@pytest.mark.parametrize("tol", [1e-1, 1e-3])
def test_pod_minimal_number_of_modes(tol):
    """POD adds the smallest number of modes reaching the tolerance."""
    problem = StationaryProblem(n=12)
    rom = make_rom(problem)
    _, _, err_full = pod_rbm(rom, TRAIN, N=problem.n, tol=tol, display=False)
    n = rom.shape[1]
    assert err_full[n - 1] < tol
    assert n == 1 or err_full[n - 2] >= tol


class TestPODGreedy:

    @pytest.fixture
    def heat(self):
        return HeatProblem(n=10, K=10)

    @pytest.fixture
    def rom(self, heat):
        fom = build_fom(heat, 'implicit_euler', l=wrap_affinelinear(heat.l_vec))
        return StationaryTimeSteppingGalerkinROM(fom, ExactStability(fom.LI), ExactContinuity(fom.LE), residual='full')

    @pytest.mark.parametrize("strong", [False, True], ids=['weak', 'strong'])
    @pytest.mark.parametrize("eig", ['direct', 'iterative'])
    def test_reaches_tolerance(self, rom, strong, eig):
        tol, mus = 1e-4, np.linspace(0.5, 2, 6)
        flag, err, idx = pod_greedy_rbm(rom, mus, N=10, tol=tol, Npod=1, strong=strong, eig=eig, display=False)
        assert flag == 0 and err[-1] < tol
        measure = rom.error if strong else rom.error_bound
        assert max(np.max(measure(mu)) for mu in mus) < tol

    @pytest.mark.parametrize("Npod", [1, 2, 3])
    def test_basis_size(self, rom, Npod):
        flag, _, idx = pod_greedy_rbm(rom, np.linspace(0.5, 2, 6), N=5, tol=0.0, Npod=Npod, display=False)
        assert flag == 1 and rom.n == 5

    def test_invalid_eig(self, rom):
        with pytest.raises(ValueError):
            pod_greedy_rbm(rom, [1.0], N=1, eig='foo', display=False)


class TestPrimalDualGreedy:

    @pytest.fixture
    def rom(self):
        return make_rom(StationaryProblem(n=12), PrimalDualGalerkinFOM, PrimalDualGalerkinROM)

    @pytest.mark.parametrize("strong", [False, True], ids=['weak', 'strong'])
    @pytest.mark.parametrize("mode", [0, 1])
    def test_reaches_output_tolerance(self, rom, strong, mode):
        tol = 1e-6
        flag, (err_out, err, err_dual), idx = primaldual_greedy_rbm(rom, TRAIN, N=12, tol=tol, strong=strong, mu_select_mode=mode, display=False)
        assert flag == 0 and err_out[-1] < tol
        measure = rom.output_error if strong else rom.output_error_bound
        assert max(measure(mu) for mu in TRAIN) < tol
        assert rom.shape[1] == rom.dual.shape[1]

    @pytest.mark.parametrize("strong", [False, True], ids=['weak', 'strong'])
    def test_several_outputs(self, strong):
        problem = StationaryProblem(n=12)
        l2 = AffineLinear(problem.l.theta, [np.column_stack([l_q, 2 * l_q + 1]) for l_q in problem.l_terms])
        rom, tol = make_rom(problem, PrimalDualGalerkinFOM, PrimalDualGalerkinROM, l=l2), 1e-6
        flag, (err_out, _, _), _ = primaldual_greedy_rbm(rom, TRAIN, N=12, tol=tol, strong=strong, display=False)
        measure = rom.output_error if strong else rom.output_error_bound
        assert flag == 0 and max(np.max(measure(mu)) for mu in TRAIN) < tol

    def test_output_bound_better_than_primal_bound(self, rom):
        """The primal-dual output bound decays like the product of primal and dual residual."""
        primaldual_greedy_rbm(rom, TRAIN, N=3, tol=0.0, display=False)
        mu = TRAIN[7]
        primal_only = rom._residual(mu, rom.solve(mu)) * np.linalg.norm(rom.fom.l(mu)) / ExactStability(rom.fom)(mu)
        assert rom.output_error_bound(mu) < primal_only

    def test_single_iteration_with_display(self, rom, capsys):
        flag, (err_out, _, _), _ = primaldual_greedy_rbm(rom, TRAIN, N=1, tol=0.0, display=True)
        assert flag == 1 and rom.shape[1] == rom.dual.shape[1] == 1
        assert np.isnan(err_out[-1])
        assert "Nmax reached" in capsys.readouterr().out

    def test_invalid_mu_select_mode(self, rom):
        with pytest.raises(ValueError, match="mu_select_mode"):
            primaldual_greedy_rbm(rom, TRAIN, N=2, mu_select_mode=2, display=False)
        assert rom.shape[1] == 0  # raised before any enrichment


def _heat_rom():
    heat = HeatProblem(n=10, K=10)
    fom = build_fom(heat, 'implicit_euler', l=wrap_affinelinear(heat.l_vec))
    return StationaryTimeSteppingGalerkinROM(fom, ExactStability(fom.LI), ExactContinuity(fom.LE), residual='full')


@pytest.mark.parametrize("strong", [False, True], ids=['weak', 'strong'])
@pytest.mark.parametrize("reductor", [
    lambda strong: greedy_rbm(make_rom(StationaryProblem()), TRAIN, N=2, tol=0.0, strong=strong, display=False),
    lambda strong: pod_rbm(make_rom(StationaryProblem()), TRAIN, N=2, display=False),
    lambda strong: pod_greedy_rbm(_heat_rom(), np.linspace(0.5, 2, 4), N=2, tol=0.0, strong=strong, display=False),
    lambda strong: primaldual_greedy_rbm(make_rom(StationaryProblem(), PrimalDualGalerkinFOM, PrimalDualGalerkinROM),
                                         TRAIN, N=2, tol=0.0, strong=strong, display=False),
], ids=['greedy', 'pod', 'pod_greedy', 'primaldual_greedy'])
def test_display_false_prints_nothing(reductor, strong, capsys):
    reductor(strong)
    assert capsys.readouterr().out == ""


def _record_enrichments(rom):
    """Replace ``rom.enrich_estimators`` by a spy recording the selected estimators of each call."""
    calls, enrich = [], rom.enrich_estimators

    def spy(mu, **flags):
        calls.append({k for k, v in flags.items() if v})
        enrich(mu, **flags)

    rom.enrich_estimators = spy
    return calls


class TestEstimatorEnrichment:

    @pytest.mark.parametrize("flags", [dict(), dict(enrich_state=True), dict(enrich_output=True), dict(enrich_state=True, enrich_output=True)])
    def test_greedy_flags(self, flags):
        rom = make_rom(StationaryProblem())
        calls = _record_enrichments(rom)
        greedy_rbm(rom, TRAIN, N=2, tol=0.0, display=False, **flags)
        expected = {k.removeprefix('enrich_') for k in flags}
        assert calls == ([expected] * 2 if expected else [])

    def test_greedy_shared_stability_enriched_once(self):
        rom = make_rom(StationaryProblem())
        greedy_rbm(rom, TRAIN, N=3, tol=0.0, enrich_state=True, enrich_output=True, display=False)
        assert rom._state._stability.num_samples == 3 and rom._state._continuity.num_samples == 3

    @pytest.mark.parametrize("flags", [dict(update_LI_stability=True), dict(update_LE_continuity=True),
                                       dict(update_LI_stability=True, update_LE_continuity=True)])
    def test_pod_greedy_flags(self, flags):
        rom = _heat_rom()
        calls, update = [], rom.update_estimators

        def spy(mu, **selected):
            calls.append({k for k, v in selected.items() if v})
            update(mu, **selected)

        rom.update_estimators = spy
        pod_greedy_rbm(rom, np.linspace(0.5, 2, 4), N=2, tol=0.0, display=False, **flags)
        assert calls == [{k.removeprefix('update_') for k in flags}] * 2
        assert rom._LI_stability_estimator.num_samples == 2 * ('update_LI_stability' in flags)
        assert rom._LE_continuity_estimator.num_samples == 2 * ('update_LE_continuity' in flags)

    def test_primaldual_greedy_flags(self):
        rom = make_rom(StationaryProblem(), PrimalDualGalerkinFOM, PrimalDualGalerkinROM)
        primal, dual = _record_enrichments(rom), _record_enrichments(rom.dual)
        primaldual_greedy_rbm(rom, TRAIN, N=2, tol=0.0, enrich_state=True, enrich_output=True, display=False)
        assert primal == [{'state', 'output'}] * 2 and dual == [{'state'}] * 2
