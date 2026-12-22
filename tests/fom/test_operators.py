"""Tests for :mod:`ulmRBM.fom` operators.

`OperatorContract` collects the tests of the functionality of `ParametricOperator`. It is also inherited by
the model tests in ``test_models.py``, such that the operator functionality is checked for every subclass.
Subclasses provide a ``case`` fixture returning ``(operator, problem)``, where ``problem`` is a
`tests.problems.StationaryProblem` with analytically known constants.
"""

import warnings

import numpy as np
import pytest
import scipy as sp
from scipy.sparse.linalg import aslinearoperator

from ulmRBM.fom import ParametricOperator, ParametricGalerkinOperator
from ulmRBM.affine import AffineLinear
from ulmRBM.products import MatrixInnerProduct, EuclideanInnerProduct
from ulmRBM.solver import DirectSolver
from tests.problems import StationaryProblem, as_dense, CountingSolver

MU = np.array([0.7, 1.6])
RTOL = 1e-7


def rayleigh_quotient(op, problem: StationaryProblem, mu, x):
    """Value of the quotient whose extrema define stability and continuity constant."""
    B = problem.B_dense(mu)
    if isinstance(op, ParametricGalerkinOperator):
        return (x @ B @ x) / (x @ problem.MU @ x)
    return np.sqrt((B @ x) @ np.linalg.solve(problem.MV, B @ x) / (x @ problem.MU @ x))


class OperatorContract:
    """Tests for the functionality of `ParametricOperator`, valid for all subclasses."""

    def make(self, problem, **kwargs):
        """Construct the object under test. Subclasses may override."""
        raise NotImplementedError

    def make_seeded(self, problem, **kwargs):
        """Like `make`, but with a fixed ARPACK start vector, since a random one rarely converges less accurate than the test tolerances."""
        op = self.make(problem, **kwargs)
        v0 = np.random.default_rng(0).standard_normal(problem.n)
        op._eigsh_options_stability['v0'] = op._eigsh_options_continuity['v0'] = v0
        return op

    @pytest.fixture
    def case(self, problem, fmt):
        problem.fmt = fmt
        return self.make(problem), problem

    def test_shape(self, case):
        op, problem = case
        assert op.shape[:2] == (problem.n, problem.n)

    def test_operator_matrix(self, case):
        op, problem = case
        np.testing.assert_allclose(as_dense(op.B(MU)), problem.B_dense(MU), rtol=1e-12)

    @pytest.mark.parametrize("method", ['direct', 'iterative'])
    def test_stability_exact(self, case, method):
        op, problem = case
        op = self.make_seeded(problem, stability=method)
        np.testing.assert_allclose(op.stability(MU), problem.stability(MU), rtol=RTOL)

    @pytest.mark.parametrize("method", ['direct', 'iterative'])
    def test_continuity_exact(self, case, method):
        op, problem = case
        op = self.make_seeded(problem, continuity=method)
        np.testing.assert_allclose(op.continuity(MU), problem.continuity(MU), rtol=RTOL)

    @pytest.mark.parametrize("method", ['direct', 'iterative'])
    def test_eigenvectors(self, case, method):
        op, problem = case
        op = self.make_seeded(problem, stability=method, continuity=method)
        val, x = op.stability(MU, eigenvector=True)
        np.testing.assert_allclose(rayleigh_quotient(op, problem, MU, x), val, rtol=1e-6)
        val, x = op.continuity(MU, eigenvector=True)
        np.testing.assert_allclose(rayleigh_quotient(op, problem, MU, x), val, rtol=1e-6)

    @pytest.mark.parametrize("constant", ['stability', 'continuity'])
    def test_start_vector(self, case, constant, monkeypatch):
        """``v0`` is passed to the iterative solver without changing the result, start vectors of the options have priority."""
        op, problem = case
        used = []
        monkeypatch.setattr('ulmRBM.solver.eigsh', lambda *args, **kwargs: used.append(kwargs['v0']) or sp.sparse.linalg.eigsh(*args, **kwargs))
        options = getattr(op, f'_eigsh_options_{constant}')
        options['v0'] = None
        exact = getattr(problem, constant)(MU)
        _, w = getattr(op, constant)(MU + 0.1, eigenvector=True)
        np.testing.assert_allclose(getattr(op, constant)(MU, v0=w), exact, rtol=RTOL)
        assert used[-1] is w and options['v0'] is None
        options['v0'] = v0 = np.random.default_rng(0).standard_normal(len(w))
        getattr(op, constant)(MU, v0=w)
        assert used[-1] is v0

    def test_estimates_are_bounds(self, case):
        op, problem = case
        op = self.make(problem, stability='estimate', continuity='estimate')
        assert 0 < op.stability(MU) <= problem.stability(MU) * (1 + 1e-10)
        assert op.continuity(MU) >= problem.continuity(MU) * (1 - 1e-10)

    def test_no_eigenvector_available(self, case):
        """Estimates and custom constants without eigenvector return ``None`` as eigenvector."""
        op, problem = case
        op = self.make(problem, stability='estimate', continuity=lambda mu, op: 3.0)
        val, vec = op.stability(MU, eigenvector=True)
        assert vec is None and val == op.stability(MU)
        assert op.continuity(MU, eigenvector=True) == (3.0, None)

    def test_custom_constants(self, case):
        op, problem = case
        op = self.make(problem, stability=lambda mu, op: 42.0 * mu[0], continuity=3.0)
        assert op.stability(MU) == 42.0 * MU[0]
        assert op.continuity(MU) == 3.0

    def test_invalid_method(self, case):
        _, problem = case
        with pytest.raises(ValueError):
            self.make(problem, stability='foo')
        with pytest.raises(ValueError):
            self.make(problem, continuity='foo')

    def test_supremizer(self, case, rng):
        op, problem = case
        u = rng.standard_normal((problem.n, 2))
        S = op.supremizer(u)
        expected = np.linalg.solve(problem.MV, problem.B_dense(MU) @ u)
        np.testing.assert_allclose(S(MU), expected, rtol=1e-6)

    def test_custom_supremizer(self, case):
        _, problem = case
        op = self.make(problem, supremizer=lambda u, op: 2 * u)
        np.testing.assert_array_equal(op.supremizer(np.ones(problem.n)), 2 * np.ones(problem.n))

    def test_solve(self, case, rng):
        op, problem = case
        B = problem.B_dense(MU)
        x = rng.standard_normal((problem.n, 2))
        np.testing.assert_allclose(op.solve(MU, B @ x), x, rtol=1e-8)
        np.testing.assert_allclose(op.solve(MU, B.T @ x[:, 0], transpose=True), x[:, 0], rtol=1e-8)

    def test_default_solver_warns_once(self, problem, rng):
        op = self.make(problem, solver=None)
        B = problem.B_dense(MU)
        x = rng.standard_normal(problem.n)
        with pytest.warns(UserWarning, match="No solver specified"):
            np.testing.assert_allclose(op.solve(MU, B @ x), x, rtol=1e-8)
        with warnings.catch_warnings():
            warnings.simplefilter('error', UserWarning)
            np.testing.assert_allclose(op.solve(2 * MU, problem.B_dense(2 * MU) @ x), x, rtol=1e-8)

    @pytest.mark.parametrize('method', ['direct', 'iterative'])
    def test_one_factorization_for_solve_and_constants(self, problem, method, rng):
        r"""Solving at :math:`\mu` and computing both constants at :math:`\mu` factorize :math:`B(\mu)` only once."""
        problem.fmt = 'sparse'
        solver = CountingSolver()
        op = self.make_seeded(problem, solver=solver, stability=method, continuity=method)
        op.solve(MU, rng.standard_normal(problem.n))
        np.testing.assert_allclose(op.stability(MU), problem.stability(MU), rtol=1e-6)
        np.testing.assert_allclose(op.continuity(MU), problem.continuity(MU), rtol=1e-6)
        assert solver.count == 1

    def test_natural_norm(self, case, rng):
        r"""Natural norm :math:`B^T V^{-1} B` and its dual :math:`B^{-1} V B^{-T}` against dense references."""
        op, problem = case
        B, MV = problem.B_dense(MU), problem.MV
        norm = op._natural_norm()
        M_ref = B.T @ np.linalg.solve(MV, B)
        Minv_ref = np.linalg.solve(B, MV @ np.linalg.inv(B).T)
        np.testing.assert_allclose(as_dense(norm(MU)), M_ref, rtol=1e-8)
        np.testing.assert_allclose(as_dense(norm.dual(MU)), Minv_ref, rtol=1e-8)
        u, v = rng.standard_normal((problem.n, 2)), rng.standard_normal((problem.n, 3))
        np.testing.assert_allclose(norm.inner(MU, u, v), u.T @ M_ref @ v, rtol=1e-8)
        np.testing.assert_allclose(norm.dual.inner(MU, u, v), u.T @ Minv_ref @ v, rtol=1e-8)
        np.testing.assert_allclose(norm.dual.norm(MU, u), np.sqrt(np.einsum('ik,ij,jk->k', u, Minv_ref, u)), rtol=1e-8)
        assert norm.is_parametric

    def test_natural_norm_assembles_once(self, case, rng, monkeypatch):
        r"""The operator ``norm(mu)`` assembles :math:`B(\mu)` once, not in every application."""
        op, problem = case
        norm = op._natural_norm()
        calls = []
        call = type(op.B).__call__
        monkeypatch.setattr(type(op.B), '__call__', lambda self, mu: calls.append(1) or call(self, mu))
        A = norm(MU)
        for _ in range(3):
            A @ rng.standard_normal(problem.n)
        assert len(calls) == 1

    @pytest.mark.parametrize('method', ['direct', 'iterative'])
    def test_constants_use_solver(self, problem, method):
        """The given solver is used for the constants, and calls are counted to check that it is really used."""
        problem.fmt = 'sparse'
        calls = []
        def solver(A, b, x0):
            calls.append(1)
            return np.linalg.solve(as_dense(A), b)
        op = self.make_seeded(problem, solver=solver, stability=method)
        np.testing.assert_allclose(op.stability(MU), problem.stability(MU), rtol=1e-6)
        # only the shift-invert of the iterative method solves with B, not needed for coercivity constants
        if method == 'iterative' and not (isinstance(op, ParametricGalerkinOperator) and op.coercive):
            assert len(calls) > 0


class TestParametricOperator(OperatorContract):

    @pytest.fixture(params=[False, True], ids=['petrov-galerkin-problem', 'galerkin-problem'])
    def problem(self, request):
        return StationaryProblem(galerkin=request.param)

    def make(self, problem, **kwargs):
        return ParametricOperator(problem.B, problem.U, problem.V, **kwargs)

    def test_dimension_mismatch(self, problem):
        with pytest.raises(ValueError):
            ParametricOperator(problem.B, MatrixInnerProduct(np.eye(problem.n + 1)), problem.V)
        with pytest.raises(ValueError):
            ParametricOperator(problem.B, problem.U, MatrixInnerProduct(np.eye(problem.n + 1)))

    def test_update_checks_dimensions(self, problem, rng):
        """Replacing parts of the operator keeps it consistent, and a new matrix is used for solving."""
        op = ParametricOperator(problem.B, problem.U, problem.V, solver=DirectSolver())
        with pytest.raises(ValueError):
            op._update(U=MatrixInnerProduct(np.eye(problem.n + 1)))
        B = rng.standard_normal((problem.n, problem.n)) + problem.n * np.eye(problem.n)
        op._update(B=B)
        x = rng.standard_normal(problem.n)
        np.testing.assert_allclose(op.solve(MU, B @ x), x, rtol=1e-8)


class TestParametricGalerkinOperator(OperatorContract):
    """The symmetric positive definite test problem has coincident coercivity and inf-sup constants, so the contract holds with and without ``coercive``."""

    @pytest.fixture(params=[True, False], ids=['coercive', 'inf-sup'])
    def problem(self, request):
        self.coercive = request.param
        return StationaryProblem(galerkin=True)

    def make(self, problem, **kwargs):
        kwargs.setdefault('coercive', self.coercive)
        return ParametricGalerkinOperator(problem.B, problem.U, **kwargs)

    def test_test_space_is_trial_space(self, case):
        op, problem = case
        assert op.V is op.U
        with pytest.raises(AttributeError):
            op.V = MatrixInnerProduct(np.eye(problem.n))

    def test_coercivity_uses_symmetric_part(self):
        """For a nonsymmetric operator, the coercivity constant only depends on the symmetric part."""
        rng = np.random.default_rng(0)
        S = np.diag(rng.uniform(1, 2, 5))
        K = rng.standard_normal((5, 5))
        K = K - K.T  # skew-symmetric part does not change u^T B u
        op = ParametricGalerkinOperator(S + K, MatrixInnerProduct(np.eye(5)), stability='direct', coercive=True)
        np.testing.assert_allclose(op.stability(None), np.min(np.diag(S)), rtol=1e-10)


def galerkin_case(name: str, n: int = 6, seed: int = 3):
    r"""Galerkin operator :math:`B = G C G^T` with inner product :math:`U = G G^T` and ``C`` of the given type."""
    rng = np.random.default_rng(seed)
    G = np.linalg.qr(rng.standard_normal((n, n)))[0] @ np.diag(rng.uniform(0.5, 2.0, n))
    d = rng.uniform(0.5, 2.0, n)
    S = rng.standard_normal((n, n))
    S = S - S.T
    C = {'symmetric-coercive':     np.diag(d),
         'nonsymmetric-coercive':  np.diag(d) + S,
         'symmetric-indefinite':   np.diag(d * np.where(np.arange(n) % 2, -1.0, 1.0)),
         'nonsymmetric-indefinite': np.diag(d * np.where(np.arange(n) % 2, -1.0, 1.0)) + S}[name]
    return G @ C @ G.T, G @ G.T


def dense_constants(B, U):
    """Dense references: inf-sup, continuity (via :math:`B^T U^{-1} B`) and coercivity (via the symmetric part)."""
    from scipy.linalg import eigh
    normal = eigh(B.T @ np.linalg.solve(U, B), U, eigvals_only=True)
    sym = eigh(0.5 * (B + B.T), U, eigvals_only=True)
    return np.sqrt(normal[0]), np.sqrt(normal[-1]), sym[0]


GALERKIN_CASES = [('symmetric-coercive', True), ('symmetric-coercive', False), ('nonsymmetric-coercive', True),
                  ('nonsymmetric-coercive', False), ('symmetric-indefinite', False), ('nonsymmetric-indefinite', False)]


class TestGalerkinFlags:
    """Constants of Galerkin operators for all combinations of ``symmetric`` and ``coercive`` against dense references."""

    @pytest.fixture(params=GALERKIN_CASES, ids=[f"{n}-{'coercive' if c else 'inf-sup'}" for n, c in GALERKIN_CASES])
    def case(self, request):
        name, coercive = request.param
        B, U = galerkin_case(name)
        return name, coercive, B, U

    def make(self, B, U, coercive, method, fmt='dense'):
        from tests.problems import to_format
        op = ParametricGalerkinOperator(to_format(B, fmt), MatrixInnerProduct(U), coercive=coercive,
                                        stability=method, continuity=method)
        v0 = np.random.default_rng(0).standard_normal(B.shape[0])
        for opts in (op._eigsh_options_stability, op._eigsh_options_continuity):
            opts['v0'] = v0
        return op

    @pytest.mark.parametrize("fmt", ['dense', 'sparse'])
    @pytest.mark.parametrize("method", ['direct', 'iterative'])
    def test_constants(self, case, method, fmt):
        name, coercive, B, U = case
        inf_sup, continuity, coercivity = dense_constants(B, U)
        op = self.make(B, U, coercive, method, fmt)
        rtol = 1e-10 if method == 'direct' else 1e-6
        assert op.symmetric == name.startswith('symmetric') and op.coercive == coercive
        np.testing.assert_allclose(op.stability(None), coercivity if coercive else inf_sup, rtol=rtol)
        np.testing.assert_allclose(op.continuity(None), continuity, rtol=rtol)

    @pytest.mark.parametrize("method", ['direct', 'iterative'])
    def test_eigenvectors(self, case, method):
        _, coercive, B, U = case
        op = self.make(B, U, coercive, method)
        normal_quotient = lambda x: np.sqrt((B @ x) @ np.linalg.solve(U, B @ x) / (x @ U @ x))
        val, x = op.stability(None, eigenvector=True)
        np.testing.assert_allclose((x @ B @ x) / (x @ U @ x) if coercive else normal_quotient(x), val, rtol=1e-6)
        val, x = op.continuity(None, eigenvector=True)
        np.testing.assert_allclose(normal_quotient(x), val, rtol=1e-6)

    def test_estimates_are_bounds(self, case):
        _, coercive, B, U = case
        inf_sup, continuity, coercivity = dense_constants(B, U)
        op = self.make(B, U, coercive, 'estimate')
        assert 0 < op.stability(None) <= (coercivity if coercive else inf_sup) * (1 + 1e-10)
        assert op.continuity(None) >= continuity * (1 - 1e-10)

    def test_coercivity_warning(self):
        B, U = galerkin_case('symmetric-indefinite')
        op = ParametricGalerkinOperator(B, MatrixInnerProduct(U), coercive=True, stability='direct')
        with pytest.warns(UserWarning, match="coercive"):
            assert op.stability(None) < 0
        op = ParametricGalerkinOperator(B, MatrixInnerProduct(U), stability='direct')
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter('always')
            assert op.stability(None) > 0
        assert not any('coercive' in str(w.message) for w in record)

    def test_flags_are_read_only(self):
        B, U = galerkin_case('symmetric-coercive')
        op = ParametricGalerkinOperator(B, MatrixInnerProduct(U))
        with pytest.raises(AttributeError):
            op.coercive = True
        with pytest.raises(AttributeError):
            op.symmetric = False


class TestSymmetryDetection:

    def detect(self, *terms, **kwargs):
        B = AffineLinear([1.0] * len(terms), list(terms))
        return ParametricGalerkinOperator(B, EuclideanInnerProduct(terms[0].shape[0]), **kwargs).symmetric

    @pytest.fixture
    def matrices(self):
        B, _ = galerkin_case('symmetric-coercive')
        N, _ = galerkin_case('nonsymmetric-coercive')
        return B, N

    @pytest.mark.parametrize("fmt", ['dense', 'sparse'])
    def test_dense_and_sparse(self, matrices, fmt):
        from tests.problems import to_format
        B, N = (to_format(A, fmt) for A in matrices)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert self.detect(B, B) is True
            assert self.detect(B, N) is False
            # relative perturbation 1e-14 is within the tolerance
            assert self.detect(to_format(matrices[0] + 1e-14 * abs(matrices[0]).max() * np.triu(np.ones(B.shape)), fmt)) is True

    def test_linear_operator_warns(self, matrices):
        B, _ = matrices
        with pytest.warns(UserWarning, match="Could not detect symmetry"):
            assert self.detect(aslinearoperator(B)) is False

    def test_explicit_flag_skips_detection(self, matrices):
        B, N = matrices
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert self.detect(aslinearoperator(B), symmetric=True) is True
            assert self.detect(B, symmetric=False) is False

    def test_kron(self):
        kron = pytest.importorskip('kron')
        A = np.array([[2.0, 1.0], [1.0, 3.0]])
        C = sp.sparse.csr_array(np.array([[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]]))
        N = np.array([[2.0, 1.0], [0.0, 3.0]])
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert self.detect(kron.kron(A, C)) is True
            assert self.detect(kron.kron(A, C) + kron.kron(np.eye(2), C)) is True
        with pytest.warns(UserWarning, match="Could not detect symmetry"):
            assert self.detect(kron.kron(N, C)) is False
        with pytest.warns(UserWarning, match="Could not detect symmetry"):
            assert self.detect(kron.kron(A, C) + kron.kron(N, C)) is False
