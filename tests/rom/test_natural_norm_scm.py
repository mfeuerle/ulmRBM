"""Tests for the natural-norm SCM."""

import numpy as np
import scipy as sp
import pytest
from scipy.linalg import eigh

from ulmRBM.affine import AffineLinear
from ulmRBM.fom import ParametricOperator
from ulmRBM.products import MatrixInnerProduct
from ulmRBM.solver import DirectSolver, _mumps_available
from ulmRBM.rom.estimators._constants import _natural_norm_scm
from ulmRBM.rom.estimators._constants._natural_norm_scm import _NaturalNormAnchor, NaturalNormSCMCore, NaturalNormSCMStability
from ulmRBM.rom.estimators import (
    StabilityDualError,
    NaturalNormDualError,
    certified_natural_norm_scm_greedy,
    natural_norm_scm_greedy,
    joint_natural_norm_scm_greedy,
)
from ulmRBM.rom._following import _FollowableBasisProvider, BasisKey
from ulmRBM.fom import FOM
from ulmRBM.rom.estimators._constants._scm import _euclidean_distance
from tests.problems import StationaryProblem, CountingSolver, parameter_grid, THETA

TRAIN = parameter_grid(5)
TEST = parameter_grid(4) + 0.1
MU_BAR = np.array([1.0, 1.0])
RTOL = 1e-6


class Problem:
    r"""Petrov-Galerkin operator :math:`B(\mu) = H (\operatorname{diag}(s(\mu)) + S(\mu)) G^T` with skew-symmetric :math:`S(\mu)`, not separable."""

    def __init__(self, galerkin: bool):
        base = StationaryProblem(galerkin=galerkin)
        rng = np.random.default_rng(3)
        self.terms = []
        for s_q in base.s_terms:
            S = rng.standard_normal((base.n, base.n))
            self.terms.append(base.H @ (np.diag(s_q) + 0.3 * (S - S.T)) @ base.G.T)
        self.MU, self.MV = base.MU, base.MV

    def B(self, mu) -> np.ndarray:
        return sum(theta(mu) * B_q for theta, B_q in zip(THETA, self.terms))

    def operator(self, solver=None) -> ParametricOperator:
        return ParametricOperator(AffineLinear(THETA, self.terms), MatrixInnerProduct(self.MU), MatrixInnerProduct(self.MV),
                                  stability='direct', continuity='direct', solver=solver or DirectSolver())

    def product(self, C, D) -> np.ndarray:
        r""":math:`C^T V^{-1} D`."""
        return C.T @ np.linalg.solve(self.MV, D)

    def tau(self, mu, anchor=MU_BAR) -> float:
        B_bar = self.B(anchor)
        A = self.product(self.B(mu), B_bar)
        return eigh(0.5 * (A + A.T), self.product(B_bar, B_bar), eigvals_only=True)[0]

    def gammas(self) -> np.ndarray:
        return np.array([np.sqrt(eigh(self.product(B_q, B_q), self.MU, eigvals_only=True)[-1]) for B_q in self.terms])

    def grams(self, W) -> np.ndarray:
        r"""Gram matrices :math:`[\langle B_q w, V^{-1} B_{q'} w \rangle]_{q,q'}` of the columns of ``W``."""
        return np.array([[[self.product(B_q @ w, B_p @ w) for B_p in self.terms] for B_q in self.terms] for w in W.T])


@pytest.fixture(params=['galerkin', 'petrov-galerkin'])
def problem(request):
    return Problem(galerkin=request.param == 'galerkin')


def make(problem, box='exact', eigenvalues='direct', tau='direct', solver=None, anchor=MU_BAR, grams=None, transferred=None):
    gammas = problem.gammas() if box == 'bound' else None
    def transfer(sender, W):
        if transferred is not None:
            transferred.append(W)
        return problem.grams(W)
    return _NaturalNormAnchor(problem.operator(solver), anchor, box, eigenvalues, tau, {'rng': 0}, _euclidean_distance, gammas, grams, transfer)


def train(anchor, problem, mus=TRAIN[::4]):
    for mu in mus:
        anchor.enrich(mu)


@pytest.mark.parametrize("box, eigenvalues, tau", [
    ('exact', 'direct', 'direct'), ('exact', 'iterative', 'iterative'), ('exact', 'estimate', 'direct'), ('bound', 'direct', 'direct')])
def test_bounds_enclose_tau(problem, box, eigenvalues, tau):
    anchor = make(problem, box, eigenvalues, tau)
    train(anchor, problem)
    for mu in TEST:
        exact = problem.tau(mu)
        assert anchor._lower_bound(mu) <= exact + RTOL and exact <= anchor._upper_bound(mu) + RTOL
        assert anchor(mu) == anchor._lower_bound(mu)


@pytest.mark.parametrize("box", ['exact', 'bound'])
def test_exact_at_samples(problem, box):
    """At the anchor both bounds are 1, at the samples :math:`\\tau` itself."""
    anchor = make(problem, box)
    train(anchor, problem)
    np.testing.assert_allclose([anchor._lower_bound(MU_BAR), anchor._upper_bound(MU_BAR)], 1.0, rtol=RTOL)
    for mu in TRAIN[::4]:
        np.testing.assert_allclose([anchor._lower_bound(mu), anchor._upper_bound(mu)], problem.tau(mu), rtol=RTOL, atol=RTOL)


def test_box_contains_y(problem):
    """Both boxes contain :math:`y(w)` of all vectors, ``'bound'`` is wider."""
    exact, bound = make(problem, 'exact'), make(problem, 'bound')
    rng = np.random.default_rng(1)
    exact._receive_grams(problem.grams(rng.standard_normal((problem.MU.shape[0], 20))))
    for box in (exact._box, bound._box):
        assert np.all(box[:, 0] <= exact._Y.min(axis=0) + RTOL) and np.all(exact._Y.max(axis=0) <= box[:, 1] + RTOL)
    assert np.all(bound._box[:, 0] <= exact._box[:, 0] + RTOL) and np.all(exact._box[:, 1] <= bound._box[:, 1] + RTOL)


def test_eigenpairs(problem):
    """Direct and iterative (matrix-free) eigenpairs agree with the dense reference, also for the box."""
    anchor, iterative = make(problem), make(problem, 'exact', 'iterative', 'iterative')
    np.testing.assert_allclose(iterative._box, anchor._box, rtol=1e-6)
    for mu in TRAIN[::6]:
        for a in (anchor, iterative):
            (tau,), (w,) = a._eigenpairs(problem.B(mu), 'SA', a._tau_method, a._eigsh_options)
            np.testing.assert_allclose(tau, problem.tau(mu), rtol=1e-6)
            A, B_bar = problem.product(problem.B(mu), problem.B(MU_BAR)), problem.B(MU_BAR)
            np.testing.assert_allclose(w @ (0.5 * (A + A.T)) @ w, tau * (w @ problem.product(B_bar, B_bar) @ w), rtol=1e-6)


def test_vectors_reach_upper_bound(problem):
    """All computed vectors are transferred once; with their Gram matrices, also another anchor's upper bound is valid."""
    transferred = []
    anchor = make(problem, transferred=transferred)
    anchor.enrich(TRAIN[0])
    anchor.enrich(MU_BAR)  # the anchor is a sample from the start
    anchor.beta
    anchor.beta
    W = np.column_stack(transferred)
    assert W.shape[1] == len(anchor._Y) == 2 * len(problem.terms) + 2
    other_mu = np.array([2.0, 0.5])
    other = make(problem, 'exact', 'estimate', anchor=other_mu, grams=problem.grams(W))
    for mu in TEST:
        assert problem.tau(mu, other_mu) <= other._upper_bound(mu) + RTOL < np.inf


def test_warm_start(problem, monkeypatch):
    """For ``tau='iterative'``, the eigenvector of the nearest sample is the start vector."""
    anchor = make(problem, 'exact', 'direct', 'iterative')
    used = []
    eigsh = sp.sparse.linalg.eigsh
    monkeypatch.setattr('ulmRBM.solver.eigsh', lambda *args, **kwargs: used.append(kwargs.get('v0')) or eigsh(*args, **kwargs))
    anchor.enrich(TRAIN[0])
    anchor.enrich(TRAIN[1])
    assert used[0] is None and np.array_equal(used[1], anchor._tau_vectors[:, 0])


def test_one_factorization(problem):
    solver = CountingSolver()
    anchor = make(problem, 'exact', 'iterative', 'iterative', solver=solver)
    anchor.beta
    for mu in TRAIN[::6]:
        anchor.enrich(mu)
    assert solver.count == 1


def test_invalid_options(problem):
    op = problem.operator()
    for box, eigenvalues, tau in (('foo', 'direct', 'direct'), ('exact', 'foo', 'direct'), ('exact', 'direct', 'estimate'), ('bound', 'direct', 'direct')):
        with pytest.raises(ValueError):
            _NaturalNormAnchor(op, MU_BAR, box, eigenvalues, tau, {}, _euclidean_distance, None, None, lambda sender, W: problem.grams(W))


def sparse_operator(problem) -> ParametricOperator:
    return ParametricOperator(AffineLinear(THETA, [sp.sparse.csr_array(B_q) for B_q in problem.terms]), MatrixInnerProduct(problem.MU),
                              MatrixInnerProduct(sp.sparse.csr_array(problem.MV)), stability='direct', continuity='direct', solver=DirectSolver())


def make_shift_invert(problem):
    return _NaturalNormAnchor(sparse_operator(problem), MU_BAR, 'exact', 'direct', 'shift-invert', {'rng': 0}, _euclidean_distance,
                              None, None, lambda sender, W: problem.grams(W))


@pytest.mark.skipif(not _mumps_available(), reason="MUMPS not available")
def test_shift_invert_tau(problem):
    """``tau='shift-invert'`` gives the exact :math:`\\tau`, and the bounds enclose it."""
    anchor = make_shift_invert(problem)
    train(anchor, problem)
    np.testing.assert_allclose(anchor._taus, [problem.tau(mu) for mu in TRAIN[::4]], rtol=RTOL, atol=RTOL)
    for mu in TEST:
        exact = problem.tau(mu)
        assert anchor._lower_bound(mu) <= exact + RTOL and exact <= anchor._upper_bound(mu) + RTOL


@pytest.mark.skipif(not _mumps_available(), reason="MUMPS not available")
def test_shift_invert_lowers_shift(problem, monkeypatch):
    """A shift above :math:`\\tau` is detected by the inertia, and a lower one is tried."""
    anchor = make_shift_invert(problem)
    mu = TRAIN[7]
    exact = problem.tau(mu)
    monkeypatch.setattr(_NaturalNormAnchor, '_upper_bound', lambda self, mu: exact + 3.0)
    counts = []
    inertia = _natural_norm_scm._inertia_inverse
    monkeypatch.setattr(_natural_norm_scm, '_inertia_inverse', lambda K: counts.append(1) or inertia(K))
    anchor.enrich(mu)
    assert len(counts) == 2
    np.testing.assert_allclose(anchor._taus[-1], exact, rtol=RTOL, atol=RTOL)


def test_shift_invert_requires_sparse(problem):
    anchor = make(problem, tau='shift-invert')
    with pytest.raises(ValueError, match="sparse"):
        anchor.enrich(TRAIN[3])


# --- NaturalNormSCMCore

def make_core(problem, box=None, **kwargs):
    return NaturalNormSCMCore(problem.operator(), box=box, **kwargs)


def test_core_grams(problem):
    r""":math:`\theta(\mu)^T G_w \theta(\mu) = \|B(\mu) w\|_{V'}^2` for all vectors of the pool."""
    core = make_core(problem, 'exact')
    core.add_anchor(MU_BAR)
    core.anchors[-1].enrich(TRAIN[0])
    assert core.W.shape[1] == len(core.grams) == 2 * len(problem.terms) + 1
    for mu in TEST[::3]:
        theta = np.array([t(mu) for t in THETA])
        for w, G in zip(core.W.T, core.grams):
            np.testing.assert_allclose(theta @ G @ theta, problem.product(problem.B(mu) @ w, problem.B(mu) @ w), rtol=1e-10)


@pytest.mark.parametrize("box", ['exact', 'bound'])
def test_core_anchors_share_pool(problem, box):
    """Every anchor receives all vectors of the pool, also the ones from before it was added; all bounds enclose :math:`\\tau_k`."""
    core = make_core(problem, box)
    anchors = [MU_BAR, np.array([2.0, 0.5])]
    core.add_anchor(anchors[0])
    for mu in TRAIN[::8]:
        core.anchors[-1].enrich(mu)
    core.add_anchor(anchors[1])
    core.add_anchor(anchors[0])  # skipped
    for mu in TRAIN[1::8]:
        core.anchors[-1].enrich(mu)
        core.anchors[0].enrich(mu)
    core.anchors[0].beta  # its eigenvector reaches the pool by the callback
    assert len(core.anchors) == 2
    for anchor, mu_bar in zip(core.anchors, anchors):
        assert len(anchor._Y) == core.W.shape[1]
        for mu in TEST:
            exact = problem.tau(mu, mu_bar)
            assert anchor._lower_bound(mu) <= exact + RTOL and exact <= anchor._upper_bound(mu) + RTOL


def test_core_gammas(problem):
    r""":math:`\gamma_q = \|B_q\|_{\mathcal L(U, V')}`, an upper bound for ``'estimate'``."""
    exact = problem.gammas()
    np.testing.assert_allclose(make_core(problem, 'bound')._compute_gammas(None), exact, rtol=1e-8)
    np.testing.assert_allclose(make_core(problem, 'bound', eigenvalues='iterative')._compute_gammas(None), exact, rtol=1e-6)
    assert np.all(make_core(problem, 'bound', eigenvalues='estimate')._compute_gammas(None) >= exact * (1 - 1e-10))


def test_core_options(problem):
    """Default box ``'bound'``, ``'exact'`` for parametric U (``'bound'`` warns there); parametric V raises."""
    assert make_core(problem)._box == 'bound'
    op = problem.operator()
    U = MatrixInnerProduct(AffineLinear([lambda mu: 1.0 + mu[0]], [problem.MU]))
    V = MatrixInnerProduct(AffineLinear([lambda mu: 1.0 + mu[0]], [problem.MV]))
    assert NaturalNormSCMCore(ParametricOperator(op.B, U, op.V, solver=DirectSolver()))._box == 'exact'
    with pytest.warns(UserWarning, match="'exact'"):
        NaturalNormSCMCore(ParametricOperator(op.B, U, op.V, solver=DirectSolver()), box='bound')
    with pytest.raises(ValueError, match="parameter-independent"):
        NaturalNormSCMCore(ParametricOperator(op.B, op.U, V, solver=DirectSolver()))
    with pytest.raises(ValueError):
        make_core(problem, tau='estimate')


# --- NaturalNormSCMStability

def beta(problem, mu) -> float:
    B = problem.B(mu)
    return np.sqrt(eigh(problem.product(B, B), problem.MU, eigvals_only=True)[0])


def make_stability(problem, anchors=(MU_BAR, np.array([2.0, 0.5])), **kwargs):
    core = make_core(problem, **kwargs)
    for mu_bar in anchors:
        core.add_anchor(mu_bar)
        for mu in TRAIN[::6]:
            core.anchors[-1].enrich(mu)
    return NaturalNormSCMStability(core)


@pytest.mark.parametrize("box", ['exact', 'bound'])
def test_stability_bounds_enclose_beta(problem, box):
    stability = make_stability(problem, box=box)
    for mu in TEST:
        exact = beta(problem, mu)
        assert 0 < stability._lower_bound(mu) <= exact * (1 + RTOL) and exact <= stability._upper_bound(mu) * (1 + RTOL)
        assert stability(mu) == stability._lower_bound(mu)
    for mu_bar in (MU_BAR, np.array([2.0, 0.5])):
        np.testing.assert_allclose(stability._lower_bound(mu_bar), beta(problem, mu_bar), rtol=RTOL)


def test_stability_follows_core(problem):
    """Vectors and anchors added to the core after the construction are used, each vector is processed once."""
    stability = make_stability(problem, anchors=(MU_BAR,))
    mu = np.array([2.0, 0.5])
    before = stability._lower_bound(mu), stability._upper_bound(mu)
    stability.core.add_anchor(mu)
    np.testing.assert_allclose([stability._lower_bound(mu), stability._upper_bound(mu)], beta(problem, mu), rtol=RTOL)
    assert before[0] <= stability._lower_bound(mu) and stability._upper_bound(mu) <= before[1]
    assert len(stability._norms_U) == stability.core.W.shape[1]


def test_stability_anchor_search(problem, monkeypatch):
    """At least ``M`` anchors are evaluated, further ones until ``Mmin`` are positive, at most ``Mmax``."""
    anchors = [np.array([0.5 + 0.25 * i, 1.0]) for i in range(6)]
    stability = make_stability(problem, anchors=anchors, M=2, Mmin=2, Mmax=4)
    taus = {}
    monkeypatch.setattr(_NaturalNormAnchor, '_lower_bound', lambda self, mu: taus[tuple(self.anchor)])
    mu = anchors[0]
    order = [tuple(a) for a in anchors]  # sorted by distance to mu
    for values, expected in [((1, 1, 1, 1, 1, 1), 2), ((-1, 1, 1, 1, 1, 1), 2), ((-1, -1, 1, 1, 1, 1), 2), ((-1, -1, -1, 1, 1, 1), 1), ((-1,) * 6, 0)]:
        taus.update(zip(order, values))
        assert len(stability._positive_anchors(mu)) == expected


def test_stability_evaluates_nearest_anchors(problem, monkeypatch):
    """The ``M`` nearest anchors are evaluated, not the first ones, and without ``Mmax`` all anchors if necessary."""
    anchors = [np.array([0.5 + 0.25 * i, 1.0]) for i in range(6)]
    stability = make_stability(problem, anchors=anchors, M=2, Mmin=1)
    monkeypatch.setattr(_NaturalNormAnchor, '_lower_bound', lambda self, mu: 1.0)
    assert {k for k, _ in stability._positive_anchors(anchors[-1])} == {4, 5}
    monkeypatch.setattr(_NaturalNormAnchor, '_lower_bound', lambda self, mu: 1.0 if self.anchor[0] == 0.5 else -1.0)
    assert [k for k, _ in stability._positive_anchors(anchors[-1])] == [0]


def test_stability_nn_scm_output_bound():
    """NN-SCM: ``StabilityDualError`` with the natural-norm SCM bounds the dual norm :math:`\\|B(\\mu)^{-*} l(\\mu)\\|_V`."""
    problem = Problem(galerkin=False)
    base = StationaryProblem(galerkin=False)
    fom = FOM(AffineLinear(THETA, problem.terms), base.f, MatrixInnerProduct(problem.MU), MatrixInnerProduct(problem.MV),
              l=base.l, stability='direct', continuity='direct', solver=DirectSolver())
    core = NaturalNormSCMCore(fom)
    core.add_anchor(MU_BAR)
    for mu in TRAIN[::6]:
        core.anchors[-1].enrich(mu)
    dual_error = StabilityDualError(NaturalNormSCMStability(core))
    for mu in TEST:
        exact = np.sqrt(np.linalg.solve(problem.B(mu).T, base.l_dense(mu)) @ problem.MV @ np.linalg.solve(problem.B(mu).T, base.l_dense(mu)))
        assert exact <= dual_error(mu, 0) * (1 + RTOL)


def test_stability_options(problem):
    op = problem.operator()
    U = MatrixInnerProduct(AffineLinear([lambda mu: 1.0 + mu[0]], [problem.MU]))
    with pytest.raises(ValueError, match="parameter-independent inner product U"):
        NaturalNormSCMStability(NaturalNormSCMCore(ParametricOperator(op.B, U, op.V, solver=DirectSolver())))
    with pytest.raises(ValueError, match="Mmin <= M <= Mmax"):
        make_core(problem, M=3, Mmin=4)
    with pytest.raises(ValueError, match="Mmin <= M <= Mmax"):
        make_core(problem, M=3, Mmax=2)


def test_natural_norm_scm_greedy_covers_training_set(problem):
    mus = TRAIN[::8]
    estimator = NaturalNormSCMStability(make_core(problem, box='exact'))

    flag, err, idx = natural_norm_scm_greedy(estimator, mus, tol=0.2)

    assert flag == 0
    assert len(idx) == len(estimator.core.anchors)
    assert len(idx) > 0
    assert np.all(np.isfinite(err))
    for mu in mus:
        assert any(anchor.bounds(mu, lower=True) > 0 for anchor in estimator.core.anchors)


def test_certified_natural_norm_scm_greedy_stability(problem):
    estimator = NaturalNormSCMStability(make_core(problem, box='exact'))

    flag, err, idx = certified_natural_norm_scm_greedy(
        estimator, [MU_BAR], global_tol=0.1, max_rounds=1
    )

    assert flag == 0
    assert err.shape == idx.shape == (1,)
    assert err[0] <= 0.1
    np.testing.assert_array_equal(idx, [0])


def test_certified_natural_norm_scm_greedy_dual_error_round_limit(problem):
    fom, _ = make_fom(problem)
    estimator = NaturalNormDualError(NaturalNormSCMCore(fom, box='bound'))

    flag, err, idx = certified_natural_norm_scm_greedy(
        estimator, [MU_BAR], global_tol=0.1, max_rounds=1
    )

    assert flag == 1
    assert err.shape == idx.shape == (1,)
    assert err[0] > 0.1
    np.testing.assert_array_equal(idx, [0])


def test_natural_norm_scm_greedy_supports_dual_error(problem):
    fom, _ = make_fom(problem)
    estimator = NaturalNormDualError(NaturalNormSCMCore(fom, box='exact'))
    mus = TRAIN[::8]

    flag, _, idx = natural_norm_scm_greedy(estimator, mus, tol=0.2)

    assert flag == 0
    assert len(idx) == len(estimator.core.anchors)
    for mu in mus:
        assert any(anchor.bounds(mu, lower=True) > 0 for anchor in estimator.core.anchors)



def test_joint_natural_norm_scm_greedy(problem):
    fom, _ = make_fom(problem)
    core = NaturalNormSCMCore(fom, box='exact')
    estimators = [NaturalNormSCMStability(core), NaturalNormDualError(core)]
    mus = TRAIN[::8]

    results, times = joint_natural_norm_scm_greedy(estimators, mus, tol=0.2, global_tol=10.0, max_rounds=3)

    for flag, err, idx in results:
        assert flag in (0, 1, 2)
        assert len(err) >= 1 and len(idx) >= 1
    assert times['core'] > 0
    assert np.all(times['assemble'] >= 0) and np.all(times['select'] > 0)
    for mu in mus:
        assert any(anchor.bounds(mu, lower=True) > 0 for anchor in core.anchors)


@pytest.mark.parametrize("display", [True, False])
def test_progress_output(problem, capsys, display):
    """The algorithms print their progress (anchors, enrichments, rounds) only with ``display``."""
    fom, _ = make_fom(problem)
    mus = TRAIN[::8]
    natural_norm_scm_greedy(NaturalNormSCMCore(fom, box='exact'), TRAIN, tol=0.2, phi=lambda mu, mu_bar: 0.9, display=display)
    certified_natural_norm_scm_greedy(NaturalNormSCMStability(NaturalNormSCMCore(fom, box='exact')), mus, tol=0.2, max_rounds=1, display=display)
    core = NaturalNormSCMCore(fom, box='exact')
    joint_natural_norm_scm_greedy([NaturalNormSCMStability(core), NaturalNormDualError(core)], mus, tol=0.2, max_rounds=1, display=display)
    out = capsys.readouterr().out
    if not display:
        assert out == ""
        return
    for text in ("adding anchor", "enriching at", "round 1", "estimator 1: ", "finished"):
        assert text in out


# --- NaturalNormDualError

ANCHORS = (MU_BAR, np.array([2.0, 0.5]))


def make_fom(problem):
    base = StationaryProblem(galerkin=False)
    return FOM(AffineLinear(THETA, problem.terms), base.f, MatrixInnerProduct(problem.MU), MatrixInnerProduct(problem.MV),
               l=base.l, stability='direct', continuity='direct', solver=DirectSolver()), base


def make_onn(fom, anchors=ANCHORS, **kwargs):
    core = NaturalNormSCMCore(fom, **kwargs)
    for mu_bar in anchors:
        core.add_anchor(mu_bar)
        for mu in TRAIN[::6]:
            core.anchors[-1].enrich(mu)
    return NaturalNormDualError(core)


def dual_norm(problem, base, mu, W=None, v=None) -> float:
    r""":math:`\|B(\mu)^{-*} l(\mu) - W v\|_V`, with the minimizing :math:`v` for ``v='min'``."""
    z = np.linalg.solve(problem.B(mu).T, base.l_dense(mu))
    if v is not None:
        if isinstance(v, str):
            L = np.linalg.cholesky(problem.MV)
            v = np.linalg.lstsq(L.T @ W, L.T @ z, rcond=None)[0]
        z = z - W @ v
    return np.sqrt(z @ problem.MV @ z)


class Provider(_FollowableBasisProvider):
    r"""Provider of a trial basis, as a reduced-order model."""

    def _basis_changed(self, key):
        pass


def follow(estimator, basis) -> Provider:
    r"""Let ``estimator`` follow a provider with the basis ``basis``."""
    provider = Provider()
    provider._add_follower(estimator, BasisKey.TRIAL)
    provider._append_basis(BasisKey.TRIAL, basis)
    return provider


@pytest.fixture
def basis(problem):
    return np.random.default_rng(7).standard_normal((problem.MU.shape[0], 3))


def test_dual_error_bounds(problem, basis):
    """Dual norm <= ONN-SCM bound <= NN-SCM bound, for v = 0, coefficients and 'min'."""
    fom, base = make_fom(problem)
    onn = make_onn(fom)
    nn = StabilityDualError(NaturalNormSCMStability(onn.core))
    follow(onn, basis)
    nn.add_basis(basis)
    v = np.array([0.3, -0.2, 0.1])
    for mu in TEST:
        exact = dual_norm(problem, base, mu)
        assert exact <= onn(mu, 0) * (1 + RTOL)
        assert onn(mu, 0) <= nn(mu, 0) * (1 + RTOL)
        assert dual_norm(problem, base, mu, basis, v) <= onn(mu, v) * (1 + RTOL)
        assert dual_norm(problem, base, mu, basis, 'min') <= onn(mu, 'min') * (1 + RTOL) <= onn(mu, 0) * (1 + 2 * RTOL)


def test_dual_error_exact_at_anchor(problem):
    """At an anchor, :math:`\tau = 1` and the bound is the exact dual norm."""
    fom, base = make_fom(problem)
    onn = make_onn(fom)
    for mu_bar in ANCHORS:
        np.testing.assert_allclose(onn(mu_bar, 0), dual_norm(problem, base, mu_bar), rtol=RTOL)


def test_dual_error_follows_basis(problem, basis):
    """Evaluators of anchors existing before following and added later get the current basis and all changes, also a rotation."""
    fom, base = make_fom(problem)
    onn = make_onn(fom, anchors=ANCHORS[:1])
    provider = Provider()
    provider._append_basis(BasisKey.TRIAL, basis[:, :2])
    provider._add_follower(onn, BasisKey.TRIAL)
    onn(MU_BAR, 0)  # assembled with one anchor
    onn.core.add_anchor(ANCHORS[1])
    for mu in TRAIN[::6]:
        onn.core.anchors[-1].enrich(mu)
    provider._append_basis(BasisKey.TRIAL, basis[:, 2:])
    Q = np.linalg.qr(np.random.default_rng(2).standard_normal((3, 3)))[0]
    provider._rotate_basis(BasisKey.TRIAL, Q)
    v = np.array([0.3, -0.2, 0.1])
    for mu in TEST[::3]:
        assert dual_norm(problem, base, mu, basis @ Q, v) <= onn(mu, v) * (1 + RTOL)
        assert dual_norm(problem, base, mu, basis, 'min') <= onn(mu, 'min') * (1 + RTOL)
    np.testing.assert_allclose(onn(ANCHORS[1], v), dual_norm(problem, base, ANCHORS[1], basis @ Q, v), rtol=RTOL)


def test_dual_error_shared_core(problem):
    """A core shared with the stability estimator gives the same bounds as a separate one."""
    fom, _ = make_fom(problem)
    shared = make_onn(fom)
    NaturalNormSCMStability(shared.core)._lower_bound(TEST[0])  # also adds the vectors of beta to the pool
    separate = make_onn(fom)
    for mu in TEST[::3]:
        np.testing.assert_allclose(shared(mu, 0), separate(mu, 0), rtol=1e-8)


def test_dual_error_lower_bound(problem, basis):
    """The test-vector lower bound encloses the dual norm with the upper bound, for v = 0 and coefficients, also after a rotation of the basis."""
    fom, base = make_fom(problem)
    onn = make_onn(fom)
    provider = follow(onn, basis[:, :2])
    provider._append_basis(BasisKey.TRIAL, basis[:, 2:])
    Q = np.linalg.qr(np.random.default_rng(3).standard_normal((3, 3)))[0]
    provider._rotate_basis(BasisKey.TRIAL, Q)
    v = np.array([0.3, -0.2, 0.1])
    for mu in TEST:
        lower, upper = onn.bounds(mu, lower=True, upper=True)
        assert 0 < lower <= dual_norm(problem, base, mu) * (1 + RTOL) and dual_norm(problem, base, mu) <= upper * (1 + RTOL)
        lower, upper = onn.bounds(mu, v, lower=True, upper=True)
        assert lower <= dual_norm(problem, base, mu, basis @ Q, v) * (1 + RTOL) <= upper * (1 + 2 * RTOL)
        assert onn.indicator(mu) == onn.error_bounds(mu, rel=True) < np.inf


def test_dual_error_lower_bound_not_available(problem, basis):
    fom, _ = make_fom(problem)
    onn = make_onn(fom)
    with pytest.raises(NotImplementedError, match="'min'"):
        onn.bounds(TEST[0], 'min', lower=True)
    onn.add_basis(AffineLinear([lambda mu: mu[0]], [basis]))
    with pytest.raises(NotImplementedError, match="basis W"):
        onn.bounds(TEST[0], np.ones(3), lower=True)
    assert onn.bounds(TEST[0], lower=True) > 0  # v = 0 needs no basis
