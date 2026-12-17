"""Tests for :mod:`ulmRBM.solver`.

Every solver has to fulfill the same contract (`SolverContract`) for the callable returned by ``invert``:
solve square systems, keep the shape of single and multiple right-hand sides, respect the shape of a
given initial guess and be reusable. Solvers that support least-squares problems additionally fulfill
`LeastSquaresContract`. `_SolvableObject` is tested for its solutions and the number of factorizations.
"""

import warnings

import numpy as np
import scipy as sp
import pytest

from ulmRBM.affine import AffineLinear
from ulmRBM.solver import Solver, DirectSolver, IterativeSolver, wrap_solver, _SolvableObject
from tests.problems import to_format, CountingSolver

TOL = 1e-8


def spd_matrix(n=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, n))
    return X @ X.T + n * np.eye(n)


def nonsymmetric_matrix(n=6, seed=1):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, n)) + n * np.eye(n)


class SolverContract:
    """Base tests for all solvers. Subclasses provide the ``solver`` fixture and the supported ``formats``."""

    formats = ['dense', 'sparse', 'linop']
    symmetric_only = False

    @pytest.fixture
    def matrix(self, request):
        return spd_matrix() if self.symmetric_only else nonsymmetric_matrix()

    @pytest.fixture(params=formats)
    def A(self, request, matrix):
        if request.param not in self.formats:
            pytest.skip(f"{request.param} not supported by {type(self).__name__}")
        return to_format(matrix, request.param)

    def test_is_solver(self, solver):
        assert isinstance(wrap_solver(solver), Solver)

    def test_single_rhs(self, solver, A, matrix, rng):
        x = rng.standard_normal(matrix.shape[1])
        x_sol = solver.invert(A)(matrix @ x)
        assert x_sol.shape == x.shape
        np.testing.assert_allclose(x_sol, x, rtol=TOL)

    def test_multiple_rhs(self, solver, A, matrix, rng):
        X = rng.standard_normal((matrix.shape[1], 3))
        X_sol = solver.invert(A)(matrix @ X)
        assert X_sol.shape == X.shape
        np.testing.assert_allclose(X_sol, X, rtol=TOL)

    def test_column_rhs_keeps_2d_shape(self, solver, A, matrix, rng):
        x = rng.standard_normal((matrix.shape[1], 1))
        assert solver.invert(A)(matrix @ x).shape == (matrix.shape[1], 1)

    def test_initial_guess_determines_shape(self, solver, A, matrix, rng):
        x = rng.standard_normal(matrix.shape[1])
        x_sol = solver.invert(A)((matrix @ x).reshape(-1, 1), x0=np.zeros(matrix.shape[1]))
        assert x_sol.shape == x.shape
        np.testing.assert_allclose(x_sol, x, rtol=TOL)

    def test_transposed_system(self, solver, A, matrix, rng):
        X = rng.standard_normal((matrix.shape[0], 2))
        X_sol = solver.invert(A)(matrix.T @ X, transpose=True)
        assert X_sol.shape == X.shape
        np.testing.assert_allclose(X_sol, X, rtol=TOL)

    def test_inverse_is_reusable(self, solver, A, matrix, rng):
        """The same callable solves several systems, alternating between the system and the transposed one."""
        inv = solver.invert(A)
        for _ in range(2):
            for transpose in (False, True):
                x = rng.standard_normal(matrix.shape[1])
                b = (matrix.T if transpose else matrix) @ x
                np.testing.assert_allclose(inv(b, transpose), x, rtol=TOL)

    def test_inverses_are_independent(self, solver, A, matrix, rng):
        """Inverting another matrix does not change an earlier inverse, so solvers can be shared."""
        inv = solver.invert(A)
        other = 2 * matrix + np.eye(matrix.shape[0])
        inv_other = solver.invert(other)
        x = rng.standard_normal(matrix.shape[1])
        np.testing.assert_allclose(inv(matrix @ x), x, rtol=TOL)
        np.testing.assert_allclose(inv_other(other @ x), x, rtol=TOL)


class LeastSquaresContract:
    """Solvers supporting overdetermined systems return the least-squares solution."""

    def test_least_squares(self, solver, rng):
        A = rng.standard_normal((10, 4))
        b = rng.standard_normal(10)
        expected = np.linalg.lstsq(A, b, rcond=None)[0]
        x = solver.invert(A)(b)
        np.testing.assert_allclose(x, expected, rtol=1e-6)

    def test_transposed_least_squares(self, solver, rng):
        """For a wide matrix, the transposed system is overdetermined."""
        A = rng.standard_normal((4, 10))
        b = rng.standard_normal(10)
        expected = np.linalg.lstsq(A.T, b, rcond=None)[0]
        np.testing.assert_allclose(solver.invert(A)(b, transpose=True), expected, rtol=1e-6)

    @pytest.mark.parametrize('shape, transpose', [((10, 4), True), ((4, 10), False)])
    def test_rejects_underdetermined_systems(self, solver, rng, shape, transpose):
        inv = solver.invert(rng.standard_normal(shape))
        with pytest.raises(ValueError, match="Underdetermined"):
            inv(np.ones(shape[1] if transpose else shape[0]), transpose=transpose)


class TestDirectSolver(SolverContract, LeastSquaresContract):

    @pytest.fixture
    def solver(self):
        return DirectSolver()


    @pytest.mark.parametrize('fmt', ['dense', 'sparse'])
    def test_singular_matrix_raises(self, solver, fmt):
        A = np.ones((3, 3))
        with pytest.raises(np.linalg.LinAlgError):
            solver.invert(to_format(A, fmt))


class TestGMRES(SolverContract, LeastSquaresContract):
    """``IterativeSolver(spd=False)`` uses GMRES for square and LSMR for rectangular systems."""

    @pytest.fixture
    def solver(self):
        return IterativeSolver(rtol=1e-12, atol=1e-14)

    def test_least_squares_converged_does_not_warn(self, solver, rng):
        A, b = rng.standard_normal((10, 4)), rng.standard_normal(10)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            solver.invert(A)(b)

    def test_least_squares_not_converged_warns(self, rng):
        A, b = rng.standard_normal((10, 4)), rng.standard_normal(10)
        with pytest.warns(UserWarning, match="LSMR did not converge"):
            IterativeSolver(maxiter=1).invert(A)(b)


class TestCG(SolverContract):
    symmetric_only = True

    @pytest.fixture
    def solver(self):
        return IterativeSolver(spd=True, rtol=1e-12, atol=1e-14)

    def test_rejects_rectangular_systems(self, solver):
        with pytest.raises(ValueError):
            solver.invert(np.ones((3, 2)))


class TestMINRES(SolverContract):
    """``IterativeSolver(symmetric=True)`` solves symmetric indefinite systems."""

    @pytest.fixture
    def matrix(self):
        # symmetric with eigenvalues -3, -2, -1, 1, 2, 3
        Q = np.linalg.qr(np.random.default_rng(2).standard_normal((6, 6)))[0]
        return Q @ np.diag([-3., -2., -1., 1., 2., 3.]) @ Q.T

    @pytest.fixture
    def solver(self):
        return IterativeSolver(symmetric=True, rtol=1e-12)

    def test_rejects_rectangular_systems(self, solver):
        with pytest.raises(ValueError):
            solver.invert(np.ones((3, 2)))


class TestWrappedCallable(SolverContract):
    """Callables are wrapped to fulfill the solver contract, even if they only accept 1D right-hand sides."""
    formats = ['dense']

    @pytest.fixture(params=['2d', '1d-only'])
    def solver(self, request):
        if request.param == '2d':
            return wrap_solver(lambda A, b, x0: np.linalg.solve(A, b))

        def solve_1d(A, b, x0):
            if b.ndim != 1:
                raise ValueError("only 1D right-hand sides")
            return np.linalg.solve(A, b)
        return wrap_solver(solve_1d)

    def test_rejects_underdetermined_systems(self, solver):
        with pytest.raises(ValueError):
            solver.invert(np.ones((2, 3)))(np.ones(2))


A0, A1 = nonsymmetric_matrix(seed=3), nonsymmetric_matrix(seed=4)


def parametric_matrix():
    r""":math:`A(\mu) = A_0 + \mu A_1`, invertible for the tested :math:`\mu \in [0, 2]`."""
    return AffineLinear([lambda mu: 1.0, lambda mu: float(np.asarray(mu).reshape(-1)[0])], [A0, A1])


def A_ref(mu):
    return A0 + float(np.asarray(mu).reshape(-1)[0]) * A1


class TestSolvableObject:

    @pytest.fixture
    def solver(self):
        return CountingSolver()

    @pytest.fixture
    def obj(self, solver):
        return _SolvableObject(parametric_matrix(), solver)

    @pytest.mark.parametrize('transpose', [False, True])
    def test_solve(self, obj, rng, transpose):
        x = rng.standard_normal((A0.shape[0], 2))
        for mu in [0.5, 1.5]:
            A = A_ref(mu).T if transpose else A_ref(mu)
            np.testing.assert_allclose(obj.solve(mu, A @ x, transpose), x, rtol=TOL)

    def test_last_mu_is_reused(self, obj, solver, rng):
        b = rng.standard_normal(A0.shape[0])
        obj.solve(0.5, b)
        obj.solve(0.5, b, transpose=True)
        assert solver.count == 1
        obj.solve(1.5, b)
        obj.solve(0.5, b)
        assert solver.count == 3

    def test_held_factorizations(self, obj, solver, rng):
        b = rng.standard_normal(A0.shape[0])
        obj.factorize(0.5)
        obj.factorize(1.5)
        for mu in [0.5, 1.5, 0.5, 1.5]:
            np.testing.assert_allclose(obj.solve(mu, b), np.linalg.solve(A_ref(mu), b), rtol=TOL)
        assert solver.count == 2

    def test_held_factorization_does_not_replace_last(self, obj, solver, rng):
        b = rng.standard_normal(A0.shape[0])
        obj.factorize(0.5)
        obj.solve(1.5, b)
        obj.solve(0.5, b)
        obj.solve(1.5, b)
        assert solver.count == 2

    def test_factorize_reuses_existing(self, obj, solver, rng):
        obj.solve(0.5, rng.standard_normal(A0.shape[0]))
        obj.factorize(0.5)
        obj.factorize(0.5)
        assert solver.count == 1

    def test_discard_factorization(self, obj, solver, rng):
        b = rng.standard_normal(A0.shape[0])
        obj.factorize(0.5)
        obj.solve(1.5, b)
        obj.discard_factorization(0.5)
        np.testing.assert_allclose(obj.solve(0.5, b), np.linalg.solve(A_ref(0.5), b), rtol=TOL)
        assert solver.count == 3

    def test_constant_matrix_is_inverted_once(self, solver, rng):
        obj = _SolvableObject(A0, solver)
        x = rng.standard_normal(A0.shape[0])
        for mu in [0.5, 1.5, None]:
            np.testing.assert_allclose(obj.solve(mu, A0 @ x), x, rtol=TOL)
        assert solver.count == 1

    def test_array_parameter_changed_in_place(self, obj, solver, rng):
        """A parameter array changed in place after a solve is a new parameter."""
        b = rng.standard_normal(A0.shape[0])
        mu = np.array([0.5])
        obj.solve(mu, b)
        mu[0] = 1.5
        np.testing.assert_allclose(obj.solve(mu, b), np.linalg.solve(A_ref(1.5), b), rtol=TOL)
        obj.solve(np.array([1.5]), b)  # same values, other object
        assert solver.count == 2

    def test_set_solver_discards_factorizations(self, obj, rng):
        b = rng.standard_normal(A0.shape[0])
        obj.factorize(0.5)
        other = CountingSolver()
        obj.set_solver(other)
        np.testing.assert_allclose(obj.solve(0.5, b), np.linalg.solve(A_ref(0.5), b), rtol=TOL)
        assert other.count == 1

    def test_default_solver_warns_once(self, rng):
        obj = _SolvableObject(parametric_matrix())
        b = rng.standard_normal(A0.shape[0])
        with pytest.warns(UserWarning, match="No solver specified"):
            x = obj.solve(0.5, b)
        np.testing.assert_allclose(x, np.linalg.solve(A_ref(0.5), b), rtol=TOL)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            obj.solve(1.5, b)

    def test_solve_via_transpose(self, obj, solver, rng):
        """An object with the transposed matrix solves via the factorizations of the other one."""
        transposed = _SolvableObject(parametric_matrix().T)
        transposed._solve_via_transpose(obj)
        x = rng.standard_normal(A0.shape[0])
        obj.solve(0.5, A_ref(0.5) @ x)
        np.testing.assert_allclose(transposed.solve(0.5, A_ref(0.5).T @ x), x, rtol=TOL)
        np.testing.assert_allclose(transposed.solve(0.5, A_ref(0.5) @ x, transpose=True), x, rtol=TOL)
        assert solver.count == 1
