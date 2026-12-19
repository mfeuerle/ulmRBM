"""
Natural-norm successive constraint method (NN-SCM).
"""

from __future__ import annotations

__all__ = [
]

from collections.abc import Callable
from warnings import warn

import numpy as np
import scipy as sp
from scipy.sparse.linalg import LinearOperator

from ulmRBM.core import Mu, Matrix, _copy_mu
from ulmRBM.fom import ParametricOperator
from ulmRBM.solver import _eigenvalues

from ._interface import TwoSidedConstantEstimator
from ._scm import _solve_lp, _start_vector


class _Anchor(TwoSidedConstantEstimator[Mu]):
    r"""
    SCM bounds of the natural-norm stability factor at an anchor :math:`\bar\mu`,

    .. math::
        \tau_{\bar\mu}(\mu) = \inf_{u \in U} \frac{\langle B(\mu) u, V^{-1} B(\bar\mu) u \rangle}{\|B(\bar\mu) u\|_{V'}^2} = \inf_{u \in U} \theta(\mu) \cdot y(u),
        \qquad y_q(u) = \frac{\langle B_q u, V^{-1} B(\bar\mu) u \rangle}{\|B(\bar\mu) u\|_{V'}^2},

    with :math:`B(\mu) = \sum_q \theta_q(\mu) B_q` and :math:`U = U(\bar\mu)`, :math:`V = V(\bar\mu)`.

    - Lower bound: :math:`\min \theta(\mu) \cdot y` over the box :math:`y \in \mathcal B`, subject to :math:`\theta(\bar\mu) \cdot y = 1` and :math:`\theta(\mu') \cdot y \geq \tau_{\bar\mu}(\mu')` for all samples :math:`\mu'`.
    - Upper bound: :math:`\min_w \theta(\mu) \cdot y(w)` over all vectors :math:`w` whose Gram matrices were received.

    The anchor :math:`\bar\mu` is a sample from the start.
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
                 grams: np.ndarray | None):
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
            How the eigenvalues of ``'exact'`` are computed: ``'direct'``, ``'iterative'`` or ``'estimate'``, see `ulmRBM.solver._eigenvalues`.
        tau
            How :math:`\tau_{\bar\mu}(\mu')` is computed: ``'direct'`` or ``'iterative'``.
        eigsh_options
            Options for `scipy.sparse.linalg.eigsh`.
        dist
            Distance function, ``dist(mu, mus)[i]`` is the distance between ``mu`` and ``mus[i]``; the eigenvector of the nearest sample is the start vector for ``tau='iterative'``.
        gammas
            :math:`\gamma_q = \|B_q\|_{\mathcal L(U, V')}` for ``'bound'``, else ``None``.
        grams
            Gram matrices of already known vectors :math:`w`, see `_receive_grams`.
        """
        super().__init__(B)
        if box not in ('exact', 'bound'):
            raise ValueError(f"Invalid value '{box}' for 'box'. Expected 'exact' or 'bound'.")
        if eigenvalues not in ('direct', 'iterative', 'estimate'):
            raise ValueError(f"Invalid value '{eigenvalues}' for 'eigenvalues'. Expected 'direct', 'iterative' or 'estimate'.")
        if tau not in ('direct', 'iterative'):
            raise ValueError(f"Invalid value '{tau}' for 'tau'. Expected 'direct' or 'iterative'.")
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
        self._new_vectors: list[np.ndarray] = []
        r"""Vectors :math:`w` not yet transferred, see `_transfer_new_vectors`."""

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

        if box == 'exact':
            self._box: np.ndarray = self._exact_box(eigenvalues)
        else:
            radius = np.asarray(gammas, dtype=float) / self.beta
            self._box = np.column_stack([-radius, radius])
        if grams is not None:
            self._receive_grams(grams)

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
                self._new_vectors.append(w)
        return self._beta

    def __call__(self, mu: Mu) -> float:
        return self.lower_bound(mu)

    def lower_bound(self, mu: Mu) -> float:
        theta = self._theta(mu)
        val = _solve_lp(theta, -self._thetas, -self._taus, self._box, self._theta_bar.reshape(1, -1), np.ones(1))
        if val is None:
            val = np.sum(np.minimum(theta * self._box[:, 0], theta * self._box[:, 1]))
        return val

    def upper_bound(self, mu: Mu) -> float:
        return np.min(self._Y @ self._theta(mu), initial=np.inf)

    def _enrich(self, mu: Mu):
        options = self._eigsh_options
        if self._tau_method == 'iterative' and options.get('v0') is None:
            options = options | {'v0': _start_vector(mu, self._samples[1:-1], self._tau_vectors, self._dist)}
        (tau,), (w,) = self._eigenpairs(self.B.B(mu), 'SA', self._tau_method, options)
        self._thetas = np.vstack([self._thetas, self._theta(mu)])
        self._taus = np.append(self._taus, tau)
        self._tau_vectors = np.column_stack([self._tau_vectors, w])
        self._new_vectors.append(w)

    def _transfer_new_vectors(self) -> np.ndarray:
        r"""
        Hand over the vectors :math:`w` computed since the last call.

        Returns
        -------
        The vectors :math:`w` as columns.
        """
        W = np.column_stack(self._new_vectors) if self._new_vectors else np.zeros((self.B.U.shape[0], 0))
        self._new_vectors = []
        return W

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
                B_bar = self._B_bar.toarray() if sp.sparse.issparse(self._B_bar) else np.asarray(self._B_bar @ np.eye(self._B_bar.shape[1]))
                self._Z = self.B.V.dual.riesz(self.anchor, B_bar)
            CZ = np.asarray(C.T @ self._Z)
            A, M = 0.5 * (CZ + CZ.T), np.asarray(self._B_bar.T @ self._Z)
            return _eigenvalues(A, M, which, method, 'indefinite', None, None, True, eigsh_options)
        
        n = self.B.U.shape[0]
        def matmul(v: np.ndarray) -> np.ndarray:
            V = v.reshape(n, -1)
            X = self.B.V.dual.riesz(self.anchor, np.hstack([np.asarray(self._B_bar @ V), np.asarray(C @ V)]))
            k = V.shape[1]
            return (0.5 * (C.T @ X[:, :k] + self._B_bar.T @ X[:, k:])).reshape(v.shape)
        A = LinearOperator((n, n), matvec=matmul, matmat=matmul, rmatvec=matmul, rmatmat=matmul, dtype=float)
        return _eigenvalues(A, norm(self.anchor), which, method, 'indefinite', None, norm.dual(self.anchor), True, eigsh_options)
    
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
        for B_q in self.B.B.data:
            vals, vecs = self._eigenpairs(B_q, 'BE', eigenvalues, self._eigsh_options)
            box.append(vals)
            self._new_vectors += [w for w in vecs if w is not None]
        return np.array(box, dtype=float)
