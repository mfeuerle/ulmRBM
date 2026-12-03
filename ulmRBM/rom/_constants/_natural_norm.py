"""
Natural-norm successive constraint method for inf-sup and residual-to-output constants.
"""

from __future__ import annotations

__all__ = [
    'NaturalNormSCM',
    'NaturalNormSCMStability',
    'NaturalNormSCMOutput',
]

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linprog
from scipy.sparse.linalg import eigsh, LinearOperator

from ulmRBM.core import Mu, NO_MU
from ulmRBM.fom import ParametricGalerkinOperator, ParametricOperator

from ._interface import EfficientConstantEstimator, StabilityEstimator
from ._output import OutputConstantEstimator

if TYPE_CHECKING:
    from ulmRBM.fom import FOM


def _euclidean_dist(mu, mus):
    mu = np.asarray(mu)
    mus = np.asarray(mus)
    if mu.ndim == 0:
        mu = mu.reshape(1)
        mus = mus.reshape(mus.shape[0], 1)
    return np.linalg.norm(mus - mu, axis=tuple(range(1, mus.ndim)))


def _linop(n: int, f: Callable) -> LinearOperator:
    return LinearOperator((n, n), matvec=f, matmat=f, rmatvec=f, rmatmat=f, dtype=float)


class _Anchor:
    r"""Offline data of one anchor :math:`\bar\mu` of the natural-norm SCM."""

    def __init__(self, mu: Mu, theta: np.ndarray):
        self.mu = np.asarray(mu)
        self.theta = theta                              # theta(mu_bar), (Q,)
        self.e = int(np.argmax(np.abs(theta)))          # variable eliminated by the equality constraint
        self.box = np.zeros((len(theta) - 1, 2))        # bounds of the remaining variables
        self.samples = []                               # constraints (theta(mu'), tau(mu'))
        self.Y = np.zeros((0, len(theta)))              # y(w) of known functions w (upper bound)
        self.interval = None                            # Q = 2: feasible interval of the free variable
        self.v0 = None                                  # start vector for warm starts at neighbouring anchors


class NaturalNormSCM(EfficientConstantEstimator[Mu]):
    r"""
    Natural-norm SCM for the natural-norm stability factor.

    For an anchor :math:`\bar\mu` with supremizer :math:`T^{\bar\mu} = V^{-1} B(\bar\mu)`, the natural-norm stability factor

    .. math::
        \tau_{\bar\mu}(\mu) = \inf_{w} \frac{\langle B(\mu) w, T^{\bar\mu} w \rangle}{\|T^{\bar\mu} w\|_V^2}

    bounds the equivalence of the natural norms :math:`\|w\|_{\bar\mu} := \|B(\bar\mu) w\|_{V'}`, i.e. :math:`\|B(\mu) w\|_{V'} \geq \tau_{\bar\mu}(\mu) \|B(\bar\mu) w\|_{V'}`. It is affine in :math:`\theta(\mu)` with :math:`Q` terms. Its lower bound is a small linear program with box constraints given by extreme eigenvalues and the equality :math:`\sum_q \theta_q(\bar\mu) y_q = 1`; for :math:`Q = 2` this is exact and evaluated in closed form.

    This class is the core of `NaturalNormSCMStability` and `NaturalNormSCMOutput`, which can share one core. As constant estimator, it estimates :math:`\tau(\mu) = \max_k \tau_{\bar\mu_k}(\mu)` over the anchors :math:`\bar\mu_k`, added via :meth:`update`. Its :meth:`error_bound` is the coverage deficit :math:`1 - \tau_{\text{LB}}(\mu)`, such that `greedy_constant_estimator` adds anchors where the parameter domain is covered worst.

    See
        D.B.P. Huynh, D.J. Knezevic, Y. Chen, J.S. Hesthaven, and A.T. Patera. A natural-norm Successive Constraint Method for inf-sup lower bounds. CMAME 199 (2010). doi: 10.1016/j.cma.2010.02.011
    """

    _eigsh_options: dict = {
        'v0': None,
        'ncv': None,
        'maxiter': None,
        'tol': 1e-6,
    }
    r"""Options for `scipy.sparse.linalg.eigsh` (``eigenvalues='iterative'``). The eigenvalue bounds are widened by ``10*tol`` relative to their magnitude."""

    def __init__(self,
                 B: ParametricOperator[Mu],
                 neighbors: int | None = 4,
                 dist: Callable[[Mu, np.ndarray], np.ndarray] = None,
                 eigenvalues: str = 'iterative',
                 warm_start: bool = True):
        r"""
        Args:
            B:
                Square parametric operator with parameter-independent test space inner product. Linear systems with :math:`B(\bar\mu)` and :math:`B(\bar\mu)^T` are solved by ``B.solver``.
            neighbors:
                Number of nearest anchors considered when evaluating the bounds. ``None`` considers all anchors.
            dist:
                Distance function, ``dist(mu, mus)[i]`` is the distance between ``mu`` and ``mus[i]``. Defaults to the Euclidean distance.
            eigenvalues:
                ``'iterative'`` (`scipy.sparse.linalg.eigsh`, options in ``_eigsh_options``) or ``'direct'`` (dense `scipy.linalg.eigh`) to solve the eigenvalue problems at the anchors.
            warm_start:
                For ``'iterative'``, start the eigenvalue solver at a new anchor with the eigenvectors of the nearest existing anchor (unless ``_eigsh_options['v0']`` is set). Stores one vector per anchor.
        """
        super().__init__(B)
        if B.shape[0] != B.shape[1]:
            raise ValueError("The natural-norm SCM requires a square operator.")
        if B.V.is_parametric:
            raise ValueError("The natural-norm SCM requires a parameter-independent test space inner product.")
        if eigenvalues not in ('iterative', 'direct'):
            raise ValueError("Invalid value for 'eigenvalues' parameter. Expected 'iterative' or 'direct'.")
        self._neighbors = neighbors
        self._dist = dist if dist is not None else _euclidean_dist
        self._eigenvalue_solver = eigenvalues
        self._warm_start = warm_start
        self._eigsh_options = self._eigsh_options.copy()
        self._anchors: list[_Anchor] = []
        self._cache = (None, None)  # (anchor index, B(mu_bar)): the same matrix object lets the solver reuse its factorization


    @property
    def anchors(self) -> np.ndarray:
        r"""Anchor parameters :math:`\bar\mu_k`."""
        return np.array([a.mu for a in self._anchors])

    def anchor_index(self, mu: Mu) -> int | None:
        r"""Index of the anchor at ``mu``, ``None`` if ``mu`` is no anchor."""
        if not self._anchors: return None
        d = self._dist(mu, self.anchors)
        k = int(np.argmin(d))
        return k if d[k] < 1e-14 else None

    def _theta(self, mu: Mu) -> np.ndarray:
        return np.array([theta(mu) for theta in self.B.B.theta], dtype=float).reshape(-1)

    def _anchor_matrix(self, k: int):
        if self._cache[0] != k:
            self._cache = (k, self.B.B(self._anchors[k].mu))
        return self._cache[1]

    def _anchor_operators(self, k: int) -> tuple:
        r""":math:`B(\bar\mu)`, :math:`V^{-1}` and :math:`A = B(\bar\mu)^T V^{-1} B(\bar\mu)`, :math:`A^{-1}` of anchor ``k``."""
        Bm = self._anchor_matrix(k)
        solver = self.B.solver
        V = self.B.V(NO_MU)
        Vinv = lambda x: self.B.V.dual.riesz(NO_MU, x)
        n = Bm.shape[1]
        A = _linop(n, lambda x: Bm.T @ Vinv(Bm @ x))
        Ainv = _linop(n, lambda x: solver(Bm, V @ solver(Bm, x, transpose=True)))
        return Bm, Vinv, A, Ainv

    def _solve_anchor(self, k: int, b: np.ndarray, transpose: bool = False) -> np.ndarray:
        r"""Solve :math:`B(\bar\mu_k) x = b` (or the transposed system) with ``B.solver``."""
        return self.B.solver(self._anchor_matrix(k), b, transpose=transpose)

    def _y(self, k: int, w: np.ndarray) -> np.ndarray:
        r"""Rows :math:`y_q(w) = \langle B_q w, T^{\bar\mu} w\rangle / \|T^{\bar\mu} w\|_V^2` for the columns of ``w``."""
        Bm, Vinv, _, _ = self._anchor_operators(k)
        w = w.reshape(w.shape[0], -1)
        Tw = Vinv(Bm @ w)
        nrm = np.einsum('ij,ij->j', Bm @ w, Tw)
        return np.array([np.einsum('ij,ij->j', Bq @ w, Tw) / nrm for Bq in self.B.B.data]).T

    def _eigenpairs(self, k: int, M, which: str) -> tuple[np.ndarray, np.ndarray]:
        r"""Extreme eigenpairs of :math:`\mathrm{sym}(M^T V^{-1} B(\bar\mu))` relative to :math:`A` (``which``: ``'BE'`` both ends, ``'SA'`` smallest)."""
        Bm, Vinv, A, Ainv = self._anchor_operators(k)
        n = Bm.shape[1]
        S = lambda x: 0.5 * (M.T @ Vinv(Bm @ x) + Bm.T @ Vinv(M @ x))
        if self._eigenvalue_solver == 'direct':
            I = np.eye(n)
            vals, vecs = eigh(S(I), A @ I)
            idx = [0, -1] if which == 'BE' else [0]
            return vals[idx], vecs[:, idx]
        opts = self._eigsh_options.copy()
        if opts['v0'] is None and self._warm_start:
            opts['v0'] = self._start_vector(k)
        vals, vecs = eigsh(_linop(n, S), k=2 if which == 'BE' else 1, M=A, Minv=Ainv, which=which, **opts)
        idx = np.argsort(vals)
        return vals[idx], vecs[:, idx]

    def _start_vector(self, k: int) -> np.ndarray | None:
        r"""Stored eigenvector of the anchor nearest to anchor ``k`` (for warm starts), if any."""
        candidates = [j for j, a in enumerate(self._anchors) if j != k and a.v0 is not None]
        if not candidates:
            return None
        d = self._dist(self._anchors[k].mu, np.array([self._anchors[j].mu for j in candidates]))
        return self._anchors[candidates[int(np.argmin(d))]].v0.astype(float)
    
    def _update(self, mu: Mu):
        if self.anchor_index(mu) is not None:
            return
        a = _Anchor(mu, self._theta(mu))
        self._anchors.append(a)
        k = len(self._anchors) - 1
        tol = self._eigsh_options['tol'] if self._eigenvalue_solver == 'iterative' else 1e-12
        vecs = []
        for i, q in enumerate(q for q in range(len(a.theta)) if q != a.e):
            vals, w = self._eigenpairs(k, self.B.B.data[q], 'BE')
            widen = 10 * tol * max(np.max(np.abs(vals)), 1.0)
            a.box[i] = [vals[0] - widen, vals[-1] + widen]
            vecs.append(w)
        if vecs:
            a.Y = self._y(k, np.hstack(vecs))
            if self._warm_start and self._eigenvalue_solver == 'iterative':
                a.v0 = np.hstack(vecs).sum(axis=1).astype(np.float32)
        self._set_interval(a)

    def add_sample(self, mu: Mu, anchor: int):
        r"""Add the exact value :math:`\tau_{\bar\mu}(\mu)` as constraint to the anchor with index ``anchor``. This sharpens the lower bound for :math:`Q > 2`.

        Args:
            mu:
                Parameter value :math:`\mu`.
            anchor:
                Index of the anchor :math:`\bar\mu`.
        """
        vals, w = self._eigenpairs(anchor, self.B.B(mu), 'SA')
        a = self._anchors[anchor]
        a.samples.append((self._theta(mu), vals[0]))
        a.Y = np.vstack([a.Y, self._y(anchor, w)])
        self._set_interval(a)

    def _reduce(self, a: _Anchor, theta: np.ndarray) -> tuple[float, np.ndarray]:
        r"""Write :math:`\theta \cdot y = c_0 + c \cdot z` with :math:`y_e` eliminated by :math:`\theta(\bar\mu) \cdot y = 1`."""
        r = theta[a.e] / a.theta[a.e]
        return r, np.delete(theta - r * a.theta, a.e)

    def _set_interval(self, a: _Anchor):
        if len(a.theta) != 2:
            return
        lo, hi = a.box[0]
        for theta_s, tau_s in a.samples:
            c0, c = self._reduce(a, theta_s)
            if c[0] > 0: lo = max(lo, (tau_s - c0) / c[0])
            elif c[0] < 0: hi = min(hi, (tau_s - c0) / c[0])
        a.interval = (lo, hi)

    def _nearest(self, mu: Mu, among: list[int] | None) -> np.ndarray:
        idx = np.arange(len(self._anchors)) if among is None else np.asarray(among, dtype=int)
        if len(idx) == 0:
            raise RuntimeError("No anchors available. Call 'update' at least once.")
        if self._neighbors is None or self._neighbors >= len(idx):
            return idx
        d = self._dist(mu, self.anchors[idx])
        return idx[np.argpartition(d, self._neighbors - 1)[:self._neighbors]]

    def tau_bounds(self, mu: Mu, anchors: list[int] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""Lower and upper bounds of :math:`\tau_{\bar\mu_k}(\mu)` for the nearest anchors.

        Args:
            mu:
                Parameter value :math:`\mu`.
            anchors:
                Indices of the anchors to choose the nearest from. Defaults to all anchors.

        Returns:
            Indices ``k`` of the considered anchors, and the lower and upper bounds of :math:`\tau_{\bar\mu_k}(\mu)`.
        """
        idx = self._nearest(mu, anchors)
        theta = self._theta(mu)
        lb, ub = np.empty(len(idx)), np.empty(len(idx))
        for i, k in enumerate(idx):
            a = self._anchors[k]
            c0, c = self._reduce(a, theta)
            if a.interval is not None:
                lo, hi = a.interval
                lb[i] = c0 + min(c[0] * lo, c[0] * hi) if lo <= hi else -np.inf
            else:
                cons = [self._reduce(a, theta_s) + (tau_s,) for theta_s, tau_s in a.samples]
                A_ub = np.array([-cs for _, cs, _ in cons]) if cons else None
                b_ub = np.array([cs0 - tau_s for cs0, _, tau_s in cons]) if cons else None
                res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=a.box)
                lb[i] = c0 + res.fun if res.status == 0 else -np.inf
            ub[i] = np.min(a.Y @ theta) if len(a.Y) else np.inf
        return idx, lb, ub

    def lower_bound(self, mu: Mu) -> float:
        return float(np.max(self.tau_bounds(mu)[1]))

    def upper_bound(self, mu: Mu) -> float:
        return float(np.max(self.tau_bounds(mu)[2]))

    def __call__(self, mu: Mu) -> float:
        return self.lower_bound(mu)

    def error_bound(self, mu: Mu, rel: bool = True, abs: bool = False) -> float | tuple[float, float]:
        r"""Coverage deficit :math:`1 - \tau_{\text{LB}}(\mu)`, returned for ``rel`` and ``abs`` alike."""
        err = 1 - self.lower_bound(mu)
        if rel and abs: return err, err
        return err


class _NaturalNormEstimator(EfficientConstantEstimator[Mu]):
    r"""Common base class of estimators built on a `NaturalNormSCM` core with lazily computed anchor values."""

    core: NaturalNormSCM[Mu]
    """The natural-norm SCM core holding the anchors."""

    def __init__(self, B: ParametricOperator[Mu] | NaturalNormSCM[Mu], **kwargs):
        if isinstance(B, NaturalNormSCM):
            if kwargs:
                raise ValueError("Arguments of NaturalNormSCM can only be given together with an operator, not with a core.")
            self.core = B
        else:
            self.core = NaturalNormSCM(B, **kwargs)
        super().__init__(self.core.B)
        self._values = {}  # anchor index -> data of this estimator

    def _update(self, mu: Mu):
        self.core.update(mu)
        self._compute(self.core.anchor_index(mu))

    def setup(self):
        r"""Compute the values of this estimator for all anchors of the core that do not have them yet."""
        for k in range(len(self.core._anchors)):
            self._compute(k)

    def _compute(self, k: int):
        if k not in self._values:
            self._values[k] = self._anchor_value(k)

    def _anchor_value(self, k: int):
        raise NotImplementedError

    def _tau(self, mu: Mu) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self._values:
            raise RuntimeError("No anchor values available. Call 'update' or 'setup' first.")
        return self.core.tau_bounds(mu, list(self._values))


class NaturalNormSCMStability(_NaturalNormEstimator[Mu], StabilityEstimator[Mu]):
    r"""
    Natural-norm SCM lower bound of the inf-sup constant.

    With the anchors :math:`\bar\mu_k` of a `NaturalNormSCM` core, the inf-sup constant is bounded by

    .. math::
        \beta(\mu) \geq \beta_{\text{LB}}(\mu) = \max_k \beta(\bar\mu_k)\, \tau_{\text{LB},k}(\mu).

    The upper bound is :math:`\beta(\mu) \leq \min_k \|B(\mu) w_k\|_{V'} / \|w_k\|_U` with the inf-sup eigenfunctions :math:`w_k` of the anchors.

    The inf-sup constants :math:`\beta(\bar\mu_k)` are only computed for anchors added by :meth:`update` of this estimator or by :meth:`setup`, i.e. anchors added to a shared core by other estimators are not used until :meth:`setup` is called. For Galerkin operators, the inf-sup constant is estimated (with :math:`V = U`); ``coercive`` operators are only supported if they are ``symmetric`` (then the coercivity and inf-sup constant coincide), see `SCMStability` otherwise.
    """

    def __init__(self, B: ParametricOperator[Mu] | NaturalNormSCM[Mu], **kwargs):
        r"""
        Args:
            B:
                Parametric operator, or a `NaturalNormSCM` core to share with other estimators.
            kwargs:
                Arguments of `NaturalNormSCM` if ``B`` is an operator.
        """
        super().__init__(B, **kwargs)
        if self.B.U.is_parametric:
            raise ValueError("NaturalNormSCMStability requires a parameter-independent trial space inner product.")
        if isinstance(self.B, ParametricGalerkinOperator) and self.B.coercive and not self.B.symmetric:
            raise ValueError("NaturalNormSCMStability estimates the inf-sup constant, which differs from the stability (coercivity) constant "
                             "of non-symmetric coercive operators. Use SCMStability, or coercive=False for inf-sup-based bounds.")

    def _anchor_value(self, k: int):
        beta, w = self.B.stability(self.core._anchors[k].mu, eigenvector=True)
        w = np.asarray(w).reshape(-1, 1)
        Bw = np.hstack([Bq @ w for Bq in self.B.B.data])
        return float(np.ravel(beta)[0]), self.B.V.dual.inner(NO_MU, Bw), float(np.ravel(self.B.U.norm(NO_MU, w))[0])**2

    def lower_bound(self, mu: Mu) -> float:
        idx, lb, _ = self._tau(mu)
        beta = np.array([self._values[k][0] for k in idx])
        return float(max(np.max(beta * lb), 0.0))

    def upper_bound(self, mu: Mu) -> float:
        if not self._values:
            raise RuntimeError("No anchor values available. Call 'update' or 'setup' first.")
        theta = self.core._theta(mu)
        return float(np.sqrt(min(abs(theta @ G @ theta) / wU for _, G, wU in self._values.values())))


class NaturalNormSCMOutput(_NaturalNormEstimator[Mu], OutputConstantEstimator[Mu]):
    r"""
    Natural-norm SCM upper bound of the residual-to-output constant.

    The residual-to-output constant :math:`c_l(\mu) = \sup_u |l(\mu) u| / \|B(\mu) u\|_{V'}` (see `OutputConstantEstimator`) is the dual norm of :math:`l(\mu)` in the natural norm of :math:`\mu`. With the anchors :math:`\bar\mu_k` of a `NaturalNormSCM` core,

    .. math::
        c_l(\mu) \leq \min_k \frac{\|l(\mu)\|_{\bar\mu_k}'}{\tau_{\text{LB},k}(\mu)},
        \qquad \|l(\mu)\|_{\bar\mu}' = \|B(\bar\mu)^{-T} l(\mu)^T\|_V,

    where :math:`\|l(\mu)\|_{\bar\mu}'` is affine in the coefficients of :math:`l`. The lower bound is :math:`c_l(\mu) \geq |l(\mu) w_k| / \|B(\mu) w_k\|_{V'}` with the maximizers :math:`w_k` at the anchors. In contrast to `StabilityOutput`, no stability constant and no trial space norm is involved.

    The anchor values (one solve with :math:`B(\bar\mu_k)^T` per affine term of :math:`l`) are only computed for anchors added by :meth:`update` of this estimator or by :meth:`setup`.
    """

    B: FOM[Mu]

    def __init__(self, fom: FOM[Mu] | NaturalNormSCM[Mu], **kwargs):
        r"""
        Args:
            fom:
                Full-order model with output functional, or a `NaturalNormSCM` core of such a model to share with other estimators.
            kwargs:
                Arguments of `NaturalNormSCM` if ``fom`` is a model.
        """
        super().__init__(fom, **kwargs)
        if getattr(self.B, 'l', None) is None:
            raise ValueError("The full-order model has no output functional.")

    def _anchor_value(self, k: int):
        core, l = self.core, self.B.l
        n = self.B.shape[1]
        a = core._anchors[k]
        L = np.stack([np.asarray(l_r).reshape(n, -1) for l_r in l.data], axis=1)  # (n, R, p)
        R, p = L.shape[1], L.shape[2]
        Z = core._solve_anchor(k, L.reshape(n, -1), transpose=True).reshape(n, R, p)
        VZ = (self.B.V(NO_MU) @ Z.reshape(n, -1)).reshape(n, R, p)
        G = np.einsum('nri,nsi->irs', Z, VZ)                       # Gram matrices of l_r in the natural norm, per output
        # maximizers w = B(mu_bar)^{-1} V z(mu_bar) for the lower bound
        theta_l = np.array([theta(a.mu) for theta in l.theta]).reshape(-1)
        W = core._solve_anchor(k, np.einsum('nri,r->ni', VZ, theta_l))   # (n, p)
        lW = np.einsum('nri,ni->ir', L, W)                         # l_r w, (p, R)
        BW = np.stack([Bq @ W for Bq in self.B.B.data], axis=1)     # (n, Q, p)
        H = np.einsum('nqi,nri->iqr', BW, self.B.V.dual.riesz(NO_MU, BW.reshape(n, -1)).reshape(BW.shape))
        return G, lW, H

    def _theta_l(self, mu: Mu) -> np.ndarray:
        return np.array([theta(mu) for theta in self.B.l.theta]).reshape(-1)

    def upper_bound(self, mu: Mu) -> float | np.ndarray:
        idx, lb, _ = self._tau(mu)
        t = self._theta_l(mu)
        with np.errstate(divide='ignore'):
            values = [np.sqrt(np.abs(np.einsum('r,irs,s->i', t, self._values[k][0], t))) / tau if tau > 0 else
                      np.full(self._values[k][0].shape[0], np.inf) for k, tau in zip(idx, lb)]
        return self._per_output(np.min(values, axis=0), self.B.l.data[0])

    def lower_bound(self, mu: Mu) -> float | np.ndarray:
        if not self._values:
            raise RuntimeError("No anchor values available. Call 'update' or 'setup' first.")
        t, theta = self._theta_l(mu), self.core._theta(mu)
        values = [np.abs(lW @ t) / np.sqrt(np.abs(np.einsum('q,iqr,r->i', theta, H, theta))) for _, lW, H in self._values.values()]
        return self._per_output(np.max(values, axis=0), self.B.l.data[0])
