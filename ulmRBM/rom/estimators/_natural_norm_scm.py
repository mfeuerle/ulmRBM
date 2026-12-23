"""
Natural-norm successive constraint method (NN-SCM): the core with the anchors, the stability estimator and the dual error estimator on it.
"""

from __future__ import annotations

__all__ = [
    'NaturalNormSCMCore',
    'NaturalNormSCMStability',
    'NaturalNormDualError',
]

from collections.abc import Callable
from warnings import warn

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from ulmRBM.core import Mu, Matrix, Vector, NO_MU, _copy_mu, _ensure_dense, _warn_if_not_dense
from ulmRBM.affine import AffineLinear
from ulmRBM.fom import ParametricOperator, ParametricGalerkinOperator
from ulmRBM.products import MatrixInnerProduct
from ulmRBM.solver import _eigenvalues, _inertia_inverse

from .._utils import _FollowableBasisProvider, BasisKey, _quotient
from .._norms import _AffineNormEvaluator
from ._base import _LowerBound, _TwoSided, _OperatorBased, _TrainableAnchor, _AnchorBased, StabilityEstimator
from ._scm import _solve_lp, _start_vector, _euclidean_distance
from ._dual_errors import DualErrorEstimator


class _NaturalNormAnchor(_LowerBound[Mu], _TrainableAnchor[Mu], _OperatorBased[Mu]):
    r"""
    SCM bounds of the natural-norm stability factor at an anchor :math:`\bar\mu`,

    .. math::
        \tau_{\bar\mu}(\mu) = \inf_{u \in U} \frac{\langle B(\mu) u, V^{-1} B(\bar\mu) u \rangle}{\|B(\bar\mu) u\|_{V'}^2} = \inf_{u \in U} \theta(\mu) \cdot y(u),
        \qquad y_q(u) = \frac{\langle B_q u, V^{-1} B(\bar\mu) u \rangle}{\|B(\bar\mu) u\|_{V'}^2},

    with :math:`B(\mu) = \sum_q \theta_q(\mu) B_q` and :math:`U = U(\bar\mu)`, :math:`V = V(\bar\mu)`.

    - Lower bound: :math:`\min \theta(\mu) \cdot y` over the box :math:`y \in \mathcal B`, subject to :math:`\theta(\bar\mu) \cdot y = 1` and :math:`\theta(\mu') \cdot y \geq \tau_{\bar\mu}(\mu')` for all samples :math:`\mu'`.
    - Upper bound: :math:`\min_w \theta(\mu) \cdot y(w)` over all vectors :math:`w` whose Gram matrices were received.

    The anchor :math:`\bar\mu` is a sample from the start.

    The indicator is the relative error bound of `_TwoSided`; it is :math:`\infty` where :math:`0` lies between the bounds, in particular outside the domain of relevance of the anchor.
    """

    def __init__(self,
                 B: ParametricOperator[Mu],
                 anchor: Mu,
                 box: str,
                 eigenvalues: str,
                 tau: str,
                 eigsh_options: dict,
                 dist: Callable[[Mu, list[Mu]], np.ndarray],
                 gammas: np.ndarray | None,
                 grams: np.ndarray | None,
                 transfer: Callable[[_NaturalNormAnchor[Mu], np.ndarray], np.ndarray]):
        r"""

        Parameters
        ----------
        B
            The operator :math:`B(\mu)`.
        anchor
            The anchor :math:`\bar\mu`.
        box
            The box :math:`\mathcal B`:

            - ``'exact'``: :math:`y_q \in [\lambda_{\min}, \lambda_{\max}]` of :math:`\frac12 (B_q^T V^{-1} B(\bar\mu) + B(\bar\mu)^T V^{-1} B_q) x = \lambda B(\bar\mu)^T V^{-1} B(\bar\mu) x`,
            - ``'bound'``: :math:`|y_q| \leq \gamma_q / \beta(\bar\mu)`.
        eigenvalues
            How the eigenvalues of ``'exact'`` are computed: ``'direct'``, ``'iterative'`` or ``'estimate'``, see `ulmRBM.solver._eigenvalues`, or ``'shift-invert'``, see `_shift_invert`.
        tau
            How :math:`\tau_{\bar\mu}(\mu')` is computed: ``'direct'``, ``'iterative'`` (without shift) or ``'shift-invert'`` (see `_shift_invert`).
        eigsh_options
            Options for `scipy.sparse.linalg.eigsh`.
        dist
            Distance function, ``dist(mu, mus)[i]`` is the distance between ``mu`` and ``mus[i]``; the eigenvector of the nearest sample is the start vector for ``tau='iterative'`` and ``'shift-invert'``.
        gammas
            :math:`\gamma_q = \|B_q\|_{\mathcal L(U, V')}` for ``'bound'``, else ``None``.
        grams
            Gram matrices of already known vectors :math:`w`, see `_receive_grams`.
        transfer
            Receives every newly computed set of vectors :math:`w`, ``transfer(anchor, W)`` with the vectors as columns, and returns their Gram matrices, see `_receive_grams`.
        """
        super().__init__(B)
        if box not in ('exact', 'bound'):
            raise ValueError(f"Invalid value '{box}' for 'box'. Expected 'exact' or 'bound'.")
        if eigenvalues not in ('direct', 'iterative', 'shift-invert', 'estimate'):
            raise ValueError(f"Invalid value '{eigenvalues}' for 'eigenvalues'. Expected 'direct', 'iterative', 'shift-invert' or 'estimate'.")
        if tau not in ('direct', 'iterative', 'shift-invert'):
            raise ValueError(f"Invalid value '{tau}' for 'tau'. Expected 'direct', 'iterative' or 'shift-invert'.")
        if box == 'bound' and gammas is None:
            raise ValueError("The box 'bound' requires 'gammas'.")

        self._anchor: Mu = _copy_mu(anchor)
        self._samples = [_copy_mu(anchor)]
        self._tau_method: str = tau
        self._eigsh_options: dict = dict(eigsh_options)
        self._dist = dist
        self._Z: np.ndarray | None = None
        r""":math:`V^{-1} B(\bar\mu)` as dense matrix, for the direct eigenvalue solver."""
        self._beta: float | None = None
        self._transfer = transfer

        self.B.factorize(self.anchor)
        self._B_bar: Matrix = self.B.B(self.anchor)
        self._theta_bar: np.ndarray = self._theta(self.anchor)
        Q = len(self._theta_bar)
        self._thetas: np.ndarray = np.zeros((0, Q))
        r""":math:`\theta(\mu')` of the samples :math:`\mu' \neq \bar\mu` as rows."""
        self._tau_vectors: np.ndarray = np.zeros((self.B.U.shape[0], 0))
        r"""Eigenvectors of :math:`\tau_{\bar\mu}(\mu')` of the samples :math:`\mu' \neq \bar\mu` as columns, for warm starts."""
        self._taus: np.ndarray = np.zeros(0)
        r""":math:`\tau_{\bar\mu}(\mu')` of the samples :math:`\mu' \neq \bar\mu`."""
        self._Y: np.ndarray = np.zeros((0, Q))
        r""":math:`y(w)` of the received vectors :math:`w` as rows."""
        self._lower_bounds: dict[bytes, float] = {}
        r"""Lower bounds :math:`\tau^{\text{LB}}(\mu)` by :math:`\theta(\mu)`, valid until the next enrichment."""

        if grams is not None:
            self._receive_grams(grams)
        if box == 'exact':
            self._box: np.ndarray = self._exact_box(eigenvalues)
        else:
            radius = np.asarray(gammas, dtype=float) / self.beta
            self._box = np.column_stack([-radius, radius])

    @property
    def anchor(self) -> Mu:
        r"""The anchor :math:`\bar\mu`."""
        return self._anchor

    @property
    def beta(self) -> float:
        r"""The stability constant :math:`\beta(\bar\mu)`, given by ``B.stability``."""
        if self._beta is None:
            self._beta, w = self.B.stability(self.anchor, eigenvector=True)
            if w is not None:
                self._add_vectors(w.reshape(-1, 1))
        return self._beta

    def _lower_bound(self, mu: Mu) -> float:
        theta = self._theta(mu)
        key = theta.tobytes()
        if key not in self._lower_bounds:
            val = _solve_lp(theta, -self._thetas, -self._taus, self._box, self._theta_bar.reshape(1, -1), np.ones(1))
            if val is None:
                val = np.sum(np.minimum(theta * self._box[:, 0], theta * self._box[:, 1]))
            self._lower_bounds[key] = val
        return self._lower_bounds[key]

    def _upper_bound(self, mu: Mu) -> float:
        return np.min(self._Y @ self._theta(mu), initial=np.inf)

    def _enrich(self, mu: Mu):
        options = self._eigsh_options
        if self._tau_method != 'direct' and options.get('v0') is None:
            options = options | {'v0': _start_vector(mu, self._samples[1:-1], self._tau_vectors, self._dist)}
        if self._tau_method == 'shift-invert':
            upper = self._upper_bound(mu)
            tau, w = self._shift_invert(self.B.B(mu), upper if np.isfinite(upper) else self._lower_bound(mu), options)
        else:
            (tau,), (w,) = self._eigenpairs(self.B.B(mu), 'SA', self._tau_method, options)
        self._thetas = np.vstack([self._thetas, self._theta(mu)])
        self._taus = np.append(self._taus, tau)
        self._lower_bounds.clear()
        self._tau_vectors = np.column_stack([self._tau_vectors, w])
        self._add_vectors(w.reshape(-1, 1))

    def _add_vectors(self, W: np.ndarray):
        r"""
        Transfer new vectors :math:`w` and add them to the upper bound.
        
        Parameters
        ----------
        W
            The vectors :math:`w` as columns.
        """
        self._receive_grams(self._transfer(self, W))

    def _receive_grams(self, grams: np.ndarray):
        r"""
        Add the vectors :math:`w` to the upper bound by their Gram matrices

        .. math::
            G_w = \big[\langle B_q w, V^{-1} B_{q'} w \rangle\big]_{q,q'}, \qquad y(w) = \frac{G_w \theta(\bar\mu)}{\theta(\bar\mu)^T G_w \theta(\bar\mu)}.

        Parameters
        ----------
        grams
            The Gram matrices :math:`G_w`, of shape ``(k, Q, Q)``.
        """
        G_theta = np.asarray(grams).reshape(-1, len(self._theta_bar), len(self._theta_bar)) @ self._theta_bar
        norms = G_theta @ self._theta_bar
        valid = norms > 0
        if not np.all(valid):
            warn(f"{np.sum(~valid)} vectors w with B(anchor) w = 0 (numerically) are skipped; B(anchor) should be invertible.", RuntimeWarning)
        self._Y = np.vstack([self._Y, G_theta[valid] / norms[valid, None]])

    def _theta(self, mu: Mu) -> np.ndarray:
        r"""
        The coefficients :math:`\theta(\mu)`.

        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.

        Returns
        -------
        Array of shape ``(Q,)``.
        """
        return np.array([theta(mu) for theta in self.B.B.theta], dtype=float)

    def _eigenpairs(self, C: Matrix, which: str, method: str, eigsh_options: dict) -> tuple[np.ndarray, list[np.ndarray | None]]:
        r"""
        Eigenpairs of :math:`\frac12 (C^T V^{-1} B(\bar\mu) + B(\bar\mu)^T V^{-1} C) x = \lambda B(\bar\mu)^T V^{-1} B(\bar\mu) x`.
        
        Parameters
        ----------
        C
            Matrix :math:`C` of the shape of :math:`B`.
        which, method, eigsh_options
            See `ulmRBM.solver._eigenvalues`.
        
        Returns
        -------
        The eigenvalues and eigenvectors, see `ulmRBM.solver._eigenvalues`.
        """
        norm = self.B._natural_norm()
        if method == 'direct':
            if self._Z is None:
                B_bar = _ensure_dense(self._B_bar, "the direct eigenvalue solver of the natural-norm SCM")
                self._Z = self.B.V.dual.riesz(self.anchor, B_bar)
            CZ = np.asarray(C.T @ self._Z)
            A, M = 0.5 * (CZ + CZ.T), np.asarray(self._B_bar.T @ self._Z)
            return _eigenvalues(A, M, which, method, 'indefinite', None, None, True, eigsh_options)
        
        return _eigenvalues(self._operator(C), norm(self.anchor), which, method, 'indefinite', None, norm.dual(self.anchor), True, eigsh_options)

    def _operator(self, C: Matrix) -> LinearOperator:
        r"""
        The operator :math:`\frac12 (C^T V^{-1} B(\bar\mu) + B(\bar\mu)^T V^{-1} C)`.

        Parameters
        ----------
        C
            Matrix :math:`C` of the shape of :math:`B`.

        Returns
        -------
        The operator.
        """
        n = self.B.U.shape[0]
        def matmul(v: np.ndarray) -> np.ndarray:
            V = v.reshape(n, -1)
            X = self.B.V.dual.riesz(self.anchor, np.hstack([np.asarray(self._B_bar @ V), np.asarray(C @ V)]))
            k = V.shape[1]
            return (0.5 * (C.T @ X[:, :k] + self._B_bar.T @ X[:, k:])).reshape(v.shape)
        return LinearOperator((n, n), matvec=matmul, matmat=matmul, rmatvec=matmul, rmatmat=matmul, dtype=float)

    def _shift_invert(self, C: Matrix, start: float, eigsh_options: dict, attempts: int = 8) -> tuple[float, np.ndarray]:
        r"""
        The smallest eigenvalue :math:`\tau` of :math:`A x = \lambda M x` with :math:`A = \frac12 (C^T V^{-1} \bar B + \bar B^T V^{-1} C)`, :math:`M = \bar B^T V^{-1} \bar B`, :math:`\bar B = B(\bar\mu)`, by shift-invert at a shift :math:`\sigma` below it.

        With :math:`G = [C; \bar B]`, :math:`S = \begin{bmatrix} 0 & 1/2 \\ 1/2 & -\sigma \end{bmatrix}` and :math:`X = S^{-1} \otimes V = \begin{bmatrix} 4 \sigma V & 2 V \\ 2 V & 0 \end{bmatrix}`,

        .. math::
            A - \sigma M = G^T X^{-1} G, \qquad
            K = \begin{bmatrix} 0 & G^T \\ G & -X \end{bmatrix}, \qquad
            (A - \sigma M)^{-1} r = \big[K^{-1} [r; 0]\big]_{1:n},

        so that :math:`(A - \sigma M)^{-1}` is applied by one sparse :math:`L D L^T` factorization of :math:`K`. As :math:`-X` has :math:`m` negative eigenvalues (:math:`V \in \mathbb R^{m \times m}`), :math:`A - \sigma M` has :math:`\nu(K) - m` (Haynsworth), with :math:`\nu(K)` the negative eigenvalues of :math:`K` given by the factorization. The shift :math:`\sigma` is accepted only if this is :math:`0`, i.e. :math:`\sigma < \tau` is guaranteed; it starts at :math:`s - d` with an estimate :math:`s` of :math:`\tau` and :math:`d = 0.1 \max(1, |s|)`, with :math:`d` multiplied by :math:`10` after each failure. The smallest eigenvalue :math:`\lambda` of the positive definite :math:`A - \sigma M` relative to :math:`M` is then computed by shift-invert at :math:`0`, and :math:`\tau = \sigma + \lambda`.

        Parameters
        ----------
        C
            Matrix :math:`C` of the shape of :math:`B`, e.g. :math:`B(\mu)`.
        start
            The estimate :math:`s`, best an upper bound of :math:`\tau`.
        eigsh_options
            Options for `scipy.sparse.linalg.eigsh`.
        attempts
            Maximal number of shifts tried.

        Returns
        -------
        :math:`\tau` and its eigenvector.
        """
        B_bar, V = self._B_bar, self.B.V(self.anchor)
        if not (sp.issparse(C) and sp.issparse(B_bar) and sp.issparse(V)):
            raise ValueError("'shift-invert' requires sparse matrices B(mu), B_q and V.")
        n, m = C.shape[1], C.shape[0]
        G = sp.vstack([C, B_bar], format='csr')
        step = 0.1 * max(1.0, abs(start))
        for _ in range(attempts):
            sigma = start - step
            X = sp.block_array([[4 * sigma * V, 2 * V], [2 * V, None]])
            K = sp.block_array([[None, G.T], [G, -X]], format='csr')
            try:
                inverse, negative = _inertia_inverse(K)
            except np.linalg.LinAlgError:   # sigma is an eigenvalue
                negative = None
            if negative == m:
                break
            step *= 10
        else:
            raise RuntimeError(f"No shift below the smallest eigenvalue found after {attempts} attempts.")

        def solve(r: np.ndarray) -> np.ndarray:
            R = np.asarray(r).reshape(n, -1)
            return inverse(np.vstack([R, np.zeros((2 * m, R.shape[1]))]), False, None)[:n].reshape(np.shape(r))
        shifted = self._operator(C) - sigma * self.B._natural_norm()(self.anchor)
        Ainv = LinearOperator((n, n), matvec=solve, matmat=solve, rmatvec=solve, rmatmat=solve, dtype=float)
        (lam,), (w,) = _eigenvalues(shifted, self.B._natural_norm()(self.anchor), 'SA', 'iterative', 'definite', Ainv, None, True, eigsh_options)
        return sigma + lam, w
    
    def _exact_box(self, eigenvalues: str) -> np.ndarray:
        r"""
        The box ``'exact'``, see `__init__`.
        
        Parameters
        ----------
        eigenvalues
            How the eigenvalues are computed.
        
        Returns
        -------
        Lower and upper bound of each :math:`y_q` as rows.
        """
        box = []
        for q, B_q in enumerate(self.B.B.data):
            if eigenvalues == 'shift-invert':
                y = self._Y[:, q]
                lower, w_lower = self._shift_invert(B_q, np.min(y, initial=0.0), self._eigsh_options)
                upper, w_upper = self._shift_invert(-B_q, np.min(-y, initial=0.0), self._eigsh_options)
                vals, vecs = [lower, -upper], [w_lower, w_upper]
            else:
                vals, vecs = self._eigenpairs(B_q, 'BE', eigenvalues, self._eigsh_options)
            box.append(vals)
            vecs = [w for w in vecs if w is not None]
            if vecs:
                self._add_vectors(np.column_stack(vecs))
        return np.array(box, dtype=float)


class NaturalNormSCMCore(_AnchorBased[_NaturalNormAnchor[Mu]]):
    r"""
    Core of the natural-norm SCM: anchors :math:`\bar\mu_k` with SCM bounds of
    
    .. math::
        \tau_k(\mu) = \inf_{u \in U} \frac{\langle B(\mu) u, V^{-1} B(\bar\mu_k) u \rangle}{\|B(\bar\mu_k) u\|_{V'}^2} = \inf_{u \in U} \theta(\mu) \cdot y(u),
        \qquad y_q(u) = \frac{\langle B_q u, V^{-1} B(\bar\mu_k) u \rangle}{\|B(\bar\mu_k) u\|_{V'}^2},
    
    and a common pool of vectors :math:`w` with their Gram matrices
    
    .. math::
        G_w = \big[\langle B_q w, V^{-1} B_{q'} w \rangle\big]_{q,q'}, \qquad \|B(\mu) w\|_{V'}^2 = \theta(\mu)^T G_w \theta(\mu),
    
    shared by all anchors for their upper bounds. The lower bound is the linear program :math:`\min \theta(\mu) \cdot y` over the box :math:`y \in \mathcal B`, subject to :math:`\theta(\bar\mu_k) \cdot y = 1` and :math:`\theta(\mu') \cdot y \geq \tau_k(\mu')` for the samples :math:`\mu'` of the anchor; the upper bound is :math:`\min_w \theta(\mu) \cdot y(w)`. Each anchor gives :math:`\|B(\mu) u\|_{V'} \geq \tau_k(\mu) \|B(\bar\mu_k) u\|_{V'}`.
    
    See
        D. Huynh, D. Knezevic, Y. Chen, J. Hesthaven, and A. Patera. A natural-norm Successive Constraint Method for inf-sup lower bounds. Computer Methods in Applied Mechanics and Engineering 199 (2010), pp. 1963-1975.
    """
    
    def __init__(self,
                 B: ParametricOperator[Mu],
                 M: int = 20,
                 Mmin: int | None = None,
                 Mmax: int | float = np.inf,
                 box: str | None = None,
                 eigenvalues: str = 'direct',
                 tau: str = 'direct',
                 dist: Callable[[Mu, list[Mu]], np.ndarray] | None = None,
                 eigsh_options: dict | None = None):
        r"""
        
        Parameters
        ----------
        B
            The operator :math:`B(\mu) = \sum_q \theta_q(\mu) B_q`, with parameter-independent :math:`V`.
        M
            Number of anchors nearest to :math:`\mu` evaluated online.
        Mmin
            Number of anchors with a positive lower bound of :math:`\tau_k(\mu)` searched for online: if less than ``Mmin`` of the ``M`` nearest anchors give one, further anchors are evaluated in the order of their distance to :math:`\mu`, up to ``Mmax``. Defaults to ``ceil(0.2 * M)``.
        Mmax
            Maximal number of anchors evaluated online. By default all anchors, if necessary; with a limit, the bounds might be infinite although an anchor covers :math:`\mu`.
        box
            Optional, box :math:`\mathcal B` of the linear programs: ``'exact'``, the eigenvalues of :math:`\frac12 (B_q^T V^{-1} B(\bar\mu) + B(\bar\mu)^T V^{-1} B_q)` relative to :math:`B(\bar\mu)^T V^{-1} B(\bar\mu)`, or ``'bound'``, :math:`|y_q| \leq \gamma_q / \beta(\bar\mu)` with :math:`\gamma_q = \|B_q\|_{\mathcal L(U, V')}`. Defaults to ``'bound'``, for parametric :math:`U` to ``'exact'``.
        eigenvalues
            How the eigenvalues of the box are computed: ``'direct'``, ``'iterative'``, ``'estimate'``, or ``'shift-invert'`` for ``'exact'`` (needs sparse matrices :math:`B_q`, :math:`V` and MUMPS).
        tau
            How :math:`\tau_k(\mu')` is computed: ``'direct'``, ``'iterative'`` (without shift) or ``'shift-invert'`` (with a shift below :math:`\tau_k(\mu')`, needs sparse matrices :math:`B(\mu)`, :math:`V` and MUMPS).
        dist
            Optional, distance function, ``dist(mu, mus)[i]`` is the distance between ``mu`` and ``mus[i]``. Defaults to the Euclidean distance.
        eigsh_options
            Optional, options for `scipy.sparse.linalg.eigsh`.
        """
        Mmin = int(np.ceil(0.2 * M)) if Mmin is None else Mmin
        if not Mmin <= M <= Mmax:
            raise ValueError(f"Expected Mmin <= M <= Mmax, got Mmin={Mmin}, M={M}, Mmax={Mmax}.")
        if B.V.is_parametric:
            raise ValueError("The natural-norm SCM requires a parameter-independent inner product V.")
        if box is None:
            box = 'exact' if B.U.is_parametric else 'bound'
        if box not in ('exact', 'bound'):
            raise ValueError(f"Invalid value '{box}' for 'box'. Expected 'exact' or 'bound'.")
        if eigenvalues not in ('direct', 'iterative', 'shift-invert', 'estimate'):
            raise ValueError(f"Invalid value '{eigenvalues}' for 'eigenvalues'. Expected 'direct', 'iterative', 'shift-invert' or 'estimate'.")
        if tau not in ('direct', 'iterative', 'shift-invert'):
            raise ValueError(f"Invalid value '{tau}' for 'tau'. Expected 'direct', 'iterative' or 'shift-invert'.")
        if box == 'bound' and eigenvalues == 'shift-invert':
            raise ValueError("eigenvalues='shift-invert' is only available for the box 'exact'.")
        if box == 'bound' and B.U.is_parametric:
            warn("The box 'bound' with a parametric inner product U needs gamma_q at each anchor; "
                 "'exact' gives a better box at practically the same cost.", UserWarning)
        
        self._B: ParametricOperator[Mu] = B
        self._box: str = box
        self._eigenvalue_method: str = eigenvalues
        self._tau_method: str = tau
        self._eigsh_options: dict = dict(eigsh_options or {})
        self._dist = dist if dist is not None else _euclidean_distance
        self._M: int = M
        self._Mmin: int = Mmin
        self._Mmax: int | float = Mmax
        self._gammas: np.ndarray | None = None
        r""":math:`\gamma_q` for ``'bound'`` and parameter-independent :math:`U`."""
        self._anchors: list[_NaturalNormAnchor[Mu]] = []
        n = B.U.shape[0]
        self._W: np.ndarray = np.zeros((n, 0))
        self._grams: np.ndarray = np.zeros((0, len(B.B.theta), len(B.B.theta)))
    
    @property
    def B(self) -> ParametricOperator[Mu]:
        r"""The operator :math:`B(\mu)`."""
        return self._B
    
    @property
    def anchors(self) -> tuple[_NaturalNormAnchor[Mu], ...]:
        r"""The anchors, in the order of `add_anchor`."""
        return tuple(self._anchors)
    
    @property
    def W(self) -> np.ndarray:
        r"""The vectors :math:`w` of the pool as columns, in the order of their transfer."""
        return self._W
    
    @property
    def grams(self) -> np.ndarray:
        r"""The Gram matrices :math:`G_w` of the columns of `W`, of shape ``(k, Q, Q)``."""
        return self._grams
    
    def _add_anchor(self, mu: Mu):
        gammas = None
        if self._box == 'bound':
            if self.B.U.is_parametric:
                gammas = self._compute_gammas(mu)
            else:
                if self._gammas is None:
                    self._gammas = self._compute_gammas(NO_MU)
                gammas = self._gammas
        self._anchors.append(_NaturalNormAnchor(self.B, mu, 
                                     self._box, 
                                     self._eigenvalue_method, 
                                     self._tau_method,
                                     self._eigsh_options, 
                                     self._dist, gammas, 
                                     self._grams,
                                     self._receive_vectors))
    
    def _receive_vectors(self, sender: _NaturalNormAnchor[Mu], W: np.ndarray) -> np.ndarray:
        r"""
        Add new vectors :math:`w` of an anchor to the pool and pass their Gram matrices to all other anchors.
        
        Parameters
        ----------
        sender
            The anchor that computed the vectors.
        W
            The vectors :math:`w` as columns.
        
        Returns
        -------
        Their Gram matrices, for the sender.
        """
        grams = self._compute_grams(W)
        for anchor in self._anchors:
            if anchor is not sender:
                anchor._receive_grams(grams)
        self._W = np.column_stack([self._W, W])
        self._grams = np.concatenate([self._grams, grams])
        return grams
    
    def _compute_grams(self, W: np.ndarray) -> np.ndarray:
        r"""
        The Gram matrices :math:`G_w` of the vectors :math:`w`.
        
        Parameters
        ----------
        W
            The vectors :math:`w` as columns, of shape ``(n, k)``.
        
        Returns
        -------
        Array of shape ``(k, Q, Q)``.
        """
        Q, k = len(self.B.B.theta), W.shape[1]
        BW = np.column_stack([np.asarray(B_q @ W) for B_q in self.B.B.data])  # (m, Q k), blocks B_q W
        RW = self.B.V.dual.riesz(NO_MU, BW)
        BW, RW = BW.reshape(-1, Q, k), np.asarray(RW).reshape(-1, Q, k)
        return np.einsum('nqi,npi->iqp', BW, RW)
    
    def _compute_gammas(self, mu: Mu) -> np.ndarray:
        r"""
        The norms :math:`\gamma_q = \|B_q\|_{\mathcal L(U, V')}`, an upper bound for ``eigenvalues='estimate'``.
        
        Parameters
        ----------
        mu
            Parameter value of :math:`U`.
        
        Returns
        -------
        Array of shape ``(Q,)``.
        """
        gammas = []
        for B_q in self.B.B.data:
            if self._eigenvalue_method == 'direct':
                _warn_if_not_dense(B_q, "the direct eigenvalue solver of the natural-norm SCM")
            A = ParametricOperator(B_q, self.B.U, self.B.V)._natural_norm()  # B_q^T V^{-1} B_q, no solves with B_q
            vals = _eigenvalues(A(mu), self.B.U(mu), 'LA', self._eigenvalue_method, 'semidefinite',
                                None, self.B.U.dual(mu), False, self._eigsh_options)
            gammas.append(np.sqrt(max(vals[0], 0.0)))
        return np.array(gammas)


class _NaturalNormSCMEstimator(_AnchorBased[_NaturalNormAnchor[Mu]]):
    r"""
    Base class of the estimators on a `NaturalNormSCMCore`: follows the pool of the core and selects the anchors with a positive lower bound :math:`\tau_k^{\text{LB}}(\mu) > 0` online.
    
    Subclasses implement ``_add_vectors`` for the data they need of each new vector :math:`w`.
    """
    
    def __init__(self, core: NaturalNormSCMCore[Mu]):
        r"""
        
        Parameters
        ----------
        core
            The core.
        """
        self._core: NaturalNormSCMCore[Mu] = core
        self._num_vectors: int = 0
        r"""Number of vectors of the pool already passed to ``_add_vectors``."""
    
    @property
    def core(self) -> NaturalNormSCMCore[Mu]:
        r"""The core."""
        return self._core
    
    @property
    def anchors(self) -> tuple[_NaturalNormAnchor[Mu], ...]:
        r"""The anchors of the core."""
        return self.core.anchors
    
    def _add_anchor(self, mu: Mu):
        self.core.add_anchor(mu)
    
    def assemble(self):
        r"""Pass the vectors added to the pool of the core since the last call to ``_add_vectors``."""
        W = self.core.W[:, self._num_vectors:]
        if W.shape[1] > 0:
            self._add_vectors(W)
            self._num_vectors += W.shape[1]
    
    def _add_vectors(self, W: np.ndarray):
        r"""
        Process new vectors of the pool. Does nothing by default.
        
        Parameters
        ----------
        W
            The new vectors :math:`w` as columns, their Gram matrices are the last entries of ``core.grams``.
        """
        pass
    
    def _positive_anchors(self, mu: Mu) -> list[tuple[int, float]]:
        r"""
        The anchors with :math:`\tau_k^{\text{LB}}(\mu) > 0`: the ``M`` nearest ones, and further ones up to ``Mmax`` until ``Mmin`` are found, see `NaturalNormSCMCore`.
        
        Parameters
        ----------
        mu
            Parameter value :math:`\mu`.
        
        Returns
        -------
        Pairs of the index :math:`k` in ``core.anchors`` and :math:`\tau_k^{\text{LB}}(\mu)`.
        """
        core = self.core
        anchors = core.anchors
        positive = []
        if not anchors:
            return positive
        order = np.argsort(core._dist(mu, [anchor.anchor for anchor in anchors]))
        for i, k in enumerate(order):
            if i >= core._Mmax or (i >= core._M and len(positive) >= core._Mmin):
                break
            tau = anchors[k](mu)
            if tau > 0:
                positive.append((k, tau))
        return positive


class NaturalNormSCMStability(_NaturalNormSCMEstimator[Mu], StabilityEstimator[Mu], _TwoSided):
    r"""
    Natural-norm SCM bounds of the inf-sup constant :math:`\beta(\mu)`,
    
    .. math::
        \max_k \beta(\bar\mu_k)\, \tau_k^{\text{LB}}(\mu) \leq \beta(\mu) \leq \min_w \frac{\|B(\mu) w\|_{V'}}{\|w\|_U},
    
    with the anchors :math:`\bar\mu_k` (with :math:`\tau_k^{\text{LB}}(\mu) > 0`) and the vectors :math:`w` of a `NaturalNormSCMCore`, :math:`\beta(\bar\mu_k)` given by ``B.stability``.
    
    The lower bound is :math:`0` if no anchor has :math:`\tau_k^{\text{LB}}(\mu) > 0`, the upper bound :math:`\infty` without vectors.
    """
    
    def __init__(self, core: NaturalNormSCMCore[Mu]):
        r"""
        
        Parameters
        ----------
        core
            The core, with parameter-independent :math:`U`.
        """
        StabilityEstimator.__init__(self, core.B)
        _NaturalNormSCMEstimator.__init__(self, core)
        if self.B.U.is_parametric:
            raise ValueError("NaturalNormSCMStability requires a parameter-independent inner product U.")
        if isinstance(self.B, ParametricGalerkinOperator) and self.B.coercive:
            warn("The operator is coercive: NaturalNormSCMStability bounds the inf-sup constant, which is not necessarily "
                 "a lower bound of the coercivity constant given by B.stability.", UserWarning)
        self._norms_U: np.ndarray = np.zeros(0)
        r""":math:`\|w\|_U^2` of the vectors of the pool."""
    
    def assemble(self):
        r"""Compute :math:`\beta(\bar\mu_k)` of new anchors and process the new vectors of the pool."""
        for anchor in self.core.anchors:
            anchor.beta  # trigger computation of betas
        super().assemble()
    
    def _add_vectors(self, W: np.ndarray):
        self._norms_U = np.append(self._norms_U, [self.B.U.norm(NO_MU, w)**2 for w in W.T])
    
    def _lower_bound(self, mu: Mu) -> float:
        self.assemble()
        positive = self._positive_anchors(mu)
        if not positive:
            warn("No anchor with a positive lower bound of tau_k(mu) among the nearest anchors; the lower bound of the "
                 "stability constant is 0.", RuntimeWarning)
            return 0.0
        return max(self.core.anchors[k].beta * tau for k, tau in positive)
    
    def _upper_bound(self, mu: Mu) -> float:
        self.assemble()
        if len(self._norms_U) == 0:
            warn("No vectors w for the upper bound of the stability constant, it is infinite. Possible reasons: no "
                 "eigenvectors were computed (box 'estimate', B.stability without eigenvectors, no samples besides the "
                 "anchors).", RuntimeWarning)
            return np.inf
        theta = np.array([theta(mu) for theta in self.B.B.theta], dtype=float)
        norms_V = (self.core.grams[:len(self._norms_U)] @ theta) @ theta  # ||B(mu) w||_{V'}^2
        return float(np.sqrt(max(np.min(norms_V / self._norms_U), 0.0)))


class NaturalNormDualError(_NaturalNormSCMEstimator[Mu], DualErrorEstimator[Mu], _TwoSided):
    r"""
    Output natural-norm SCM (ONN-SCM) bound

    .. math::
        \|B(\mu)^{-*} g(\mu)\|_V \leq \min_k \frac{\|B(\bar\mu_k)^{-*} g(\mu)\|_V}{\tau_k^{\text{LB}}(\mu)}, \qquad g(\mu) = l(\mu) - B(\mu)^* W v,

    with the anchors :math:`\bar\mu_k` (with :math:`\tau_k^{\text{LB}}(\mu) > 0`) of a `NaturalNormSCMCore`, by :math:`\|B(\mu) u\|_{V'} \geq \tau_k(\mu) \|B(\bar\mu_k) u\|_{V'}`. The bound is infinite if no anchor has :math:`\tau_k^{\text{LB}}(\mu) > 0`.

    The norms :math:`\|B(\bar\mu_k)^{-*} g(\mu)\|_V` are evaluated online-efficiently, with ``'min'`` minimized for each anchor.
    
    The lower bound uses the vectors :math:`w` of the pool of the core as test vectors: with :math:`z = B(\mu)^{-*} g(\mu)`, it holds :math:`\langle g(\mu), w \rangle = \langle B(\mu) w, z \rangle \leq \|B(\mu) w\|_{V'} \|z\|_V`, so
    
    .. math::
        \|B(\mu)^{-*} g(\mu)\|_V \geq \max_w \frac{|\langle g(\mu), w \rangle|}{\|B(\mu) w\|_{V'}},
    
    with :math:`\|B(\mu) w\|_{V'}^2` from the Gram matrices of the core. It is :math:`0` without vectors; it requires a constant basis :math:`W` and is not available for ``'min'``.
    """

    def __init__(self, core: NaturalNormSCMCore[Mu]):
        r"""

        Parameters
        ----------
        core
            The core, its operator a full-order model with output functional.
        """
        self._evaluators: list[_AffineNormEvaluator[Mu]] = []
        r"""Evaluators of :math:`\|B(\bar\mu_k)^{-*} g(\mu)\|_V`, one per anchor of the core, following the same basis as the estimator."""
        self._BW: np.ndarray = np.zeros((core.B.shape[0], len(core.B.B.theta), 0))
        r""":math:`B_q w` of the vectors :math:`w` of the pool, of shape ``(m, Q, k)``."""
        self._lw: np.ndarray = np.zeros((0, len(core.B.l.theta)) + np.shape(core.B.l.data[0])[1:])
        r""":math:`l_q^T w` of the vectors :math:`w` of the pool, of shape ``(k, Q_l)`` or ``(k, Q_l, p)``."""
        DualErrorEstimator.__init__(self, core.B)
        _NaturalNormSCMEstimator.__init__(self, core)
        self._add_evaluators()

    def _add_evaluators(self):
        r"""Create the evaluators of the anchors added to the core since the last call and let them follow the basis the estimator follows."""
        fom = self.B
        for anchor in self.core.anchors[len(self._evaluators):]:
            ip = MatrixInnerProduct(fom._natural_norm().dual(anchor.anchor))
            evaluator = _AffineNormEvaluator(ip, fom.l, fom.B.T)
            if self._follows is not None:
                self._follows[0]._add_follower(evaluator, self._follows[1])
            self._evaluators.append(evaluator)

    def _subscribe(self, provider: _FollowableBasisProvider[Mu], key: BasisKey):
        super()._subscribe(provider, key)
        for evaluator in self._evaluators:
            provider._add_follower(evaluator, key)

    def _reset_basis(self):
        self._W: np.ndarray | None = np.zeros((self.B.shape[0], 0))
        r"""The basis :math:`W`, ``None`` if it is affine (then without lower bound)."""
        self._C: np.ndarray = np.zeros((0, self._BW.shape[1], self._BW.shape[2]))
        r""":math:`W^T B_q w` of the vectors :math:`w` of the pool, of shape ``(N, Q, k)``."""

    def _add_basis(self, basis: Vector | AffineLinear[Mu, Vector]):
        if isinstance(basis, AffineLinear) or self._W is None:
            self._W = None
            return
        basis = np.asarray(basis).reshape(basis.shape[0], -1)
        self._W = np.column_stack([self._W, basis])
        self._C = np.concatenate([self._C, np.einsum('mj,mqk->jqk', basis, self._BW)])

    def _rotate_basis(self, rotation: np.ndarray):
        if self._W is None:
            return
        self._W = self._W @ rotation
        self._C = np.einsum('jl,jqk->lqk', rotation, self._C)

    def _add_vectors(self, W: np.ndarray):
        BW = np.stack([np.asarray(B_q @ W) for B_q in self.B.B.data], axis=1)  # (m, Q, k)
        self._BW = np.concatenate([self._BW, BW], axis=2)
        lw = np.stack([np.tensordot(W.T, np.asarray(l_q), axes=1) for l_q in self.B.l.data], axis=1)  # (k, Q_l[, p])
        self._lw = np.concatenate([self._lw, lw])
        if self._W is not None:
            self._C = np.concatenate([self._C, np.einsum('mj,mqk->jqk', self._W, BW)], axis=2)

    def assemble(self):
        r"""Perform the computations for all recorded changes of the basis, the anchors and the vectors of the core."""
        DualErrorEstimator.assemble(self)
        _NaturalNormSCMEstimator.assemble(self)
        self._add_evaluators()
        for evaluator in self._evaluators:
            evaluator.assemble()

    def _upper_bound(self, mu: Mu, v: Vector | int | str = 0) -> float | np.ndarray:
        self.assemble()
        x = self._coefficients(v)
        bounds = [self._evaluators[k](mu, x) / tau for k, tau in self._positive_anchors(mu)]
        if not bounds:
            warn("No anchor with a positive lower bound of tau_k(mu) among the nearest anchors; the bound of the dual norm is infinite.", RuntimeWarning)
            return np.full(np.shape(self.B.l.data[0])[1:], np.inf)[()]
        return np.min(bounds, axis=0)  # per output
    
    def _lower_bound(self, mu: Mu, v: Vector | int | str = 0) -> float | np.ndarray:
        self.assemble()
        x = self._coefficients(v)
        if isinstance(x, str):
            raise NotImplementedError("The lower bound is not available for v='min'.")
        if x is not None and self._W is None:
            raise NotImplementedError("The lower bound is not available for v!=0 with an basis W.")
        k = self._lw.shape[0]
        if k == 0:
            return np.zeros(np.shape(self.B.l.data[0])[1:])[()]
        theta = np.array([theta(mu) for theta in self.B.B.theta], dtype=float)
        theta_l = np.array([theta(mu) for theta in self.B.l.theta], dtype=float)
        pairings = np.einsum('kq...,q->k...', self._lw, theta_l)  # <l(mu), w>
        if x is not None:
            pairings = pairings - np.einsum('j...,jqk,q->k...', x, self._C, theta)  # - v^T W^T B(mu) w
        norms = np.sqrt(np.maximum((self.core.grams[:k] @ theta) @ theta, 0.0))  # ||B(mu) w||_{V'}
        norms = norms.reshape((k,) + (1,) * (pairings.ndim - 1))
        return np.max(_quotient(np.abs(pairings), norms, 0.0), axis=0)[()]
