"""Tests for the natural-norm SCM."""

import numpy as np
import scipy as sp
import pytest
from scipy.linalg import eigh

from ulmRBM.affine import AffineLinear
from ulmRBM.fom import ParametricOperator
from ulmRBM.products import MatrixInnerProduct
from ulmRBM.solver import DirectSolver
from ulmRBM.rom.estimators._constants._natural_norm_scm import _Anchor, NaturalNormSCMCore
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


def make(problem, box='exact', eigenvalues='direct', tau='direct', solver=None, anchor=MU_BAR, grams=None):
    gammas = problem.gammas() if box == 'bound' else None
    return _Anchor(problem.operator(solver), anchor, box, eigenvalues, tau, {'rng': 0}, _euclidean_distance, gammas, grams)


def train(anchor, problem, mus=TRAIN[::4]):
    for mu in mus:
        anchor.enrich(mu)
    anchor._receive_grams(problem.grams(anchor._transfer_new_vectors()))


@pytest.mark.parametrize("box, eigenvalues, tau", [
    ('exact', 'direct', 'direct'), ('exact', 'iterative', 'iterative'), ('exact', 'estimate', 'direct'), ('bound', 'direct', 'direct')])
def test_bounds_enclose_tau(problem, box, eigenvalues, tau):
    anchor = make(problem, box, eigenvalues, tau)
    train(anchor, problem)
    for mu in TEST:
        exact = problem.tau(mu)
        assert anchor.lower_bound(mu) <= exact + RTOL and exact <= anchor.upper_bound(mu) + RTOL
        assert anchor(mu) == anchor.lower_bound(mu)


@pytest.mark.parametrize("box", ['exact', 'bound'])
def test_exact_at_samples(problem, box):
    """At the anchor both bounds are 1, at the samples :math:`\\tau` itself."""
    anchor = make(problem, box)
    train(anchor, problem)
    np.testing.assert_allclose([anchor.lower_bound(MU_BAR), anchor.upper_bound(MU_BAR)], 1.0, rtol=RTOL)
    for mu in TRAIN[::4]:
        np.testing.assert_allclose([anchor.lower_bound(mu), anchor.upper_bound(mu)], problem.tau(mu), rtol=RTOL, atol=RTOL)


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
    """All computed vectors are handed over once; with their Gram matrices, also another anchor's upper bound is valid."""
    anchor = make(problem)
    anchor.enrich(TRAIN[0])
    anchor.enrich(MU_BAR)  # the anchor is a sample from the start
    anchor.beta
    W = anchor._transfer_new_vectors()
    assert W.shape[1] == 2 * len(problem.terms) + 2 and anchor._transfer_new_vectors().shape[1] == 0
    other_mu = np.array([2.0, 0.5])
    other = make(problem, 'exact', 'estimate', anchor=other_mu, grams=problem.grams(W))
    for mu in TEST:
        assert problem.tau(mu, other_mu) <= other.upper_bound(mu) + RTOL < np.inf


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
            _Anchor(op, MU_BAR, box, eigenvalues, tau, {}, _euclidean_distance, None, None)


# --- NaturalNormSCMCore

def make_core(problem, box=None, **kwargs):
    return NaturalNormSCMCore(problem.operator(), box=box, **kwargs)


def test_core_grams(problem):
    r""":math:`\theta(\mu)^T G_w \theta(\mu) = \|B(\mu) w\|_{V'}^2` for all vectors of the pool."""
    core = make_core(problem, 'exact')
    core.add_anchor(MU_BAR)
    core.enrich_anchor(TRAIN[0])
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
        core.enrich_anchor(mu)
    core.add_anchor(anchors[1])
    core.add_anchor(anchors[0])  # skipped
    for mu in TRAIN[1::8]:
        core.enrich_anchor(mu)
        core.enrich_anchor(mu, anchor=0)
    core.anchors[0].beta  # its eigenvector reaches the pool by assemble
    core.assemble()
    assert len(core.anchors) == 2
    for anchor, mu_bar in zip(core.anchors, anchors):
        assert len(anchor._Y) == core.W.shape[1]
        for mu in TEST:
            exact = problem.tau(mu, mu_bar)
            assert anchor.lower_bound(mu) <= exact + RTOL and exact <= anchor.upper_bound(mu) + RTOL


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
