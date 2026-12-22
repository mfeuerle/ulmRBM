r"""
Small helpers shared by the reduced-order models and their estimators, and the mechanics for objects that follow the basis of another object, usually the trial basis of a reduced-order model.
"""

from __future__ import annotations

__all__ = [
    'OnlineEfficiencyWarning',
]

import os
from abc import abstractmethod
from enum import IntEnum, auto
from functools import reduce
from collections.abc import Callable
from typing import Generic
from warnings import warn

import numpy as np
from scipy.linalg import block_diag

from ulmRBM.core import Mu, Vector, TrivialParametric
from ulmRBM.affine import AffineLinear, wrap_affinelinear


_LIBRARY: tuple[str] = (os.path.dirname(os.path.dirname(os.path.abspath(__file__))),)
r"""Path of the package, passed as ``skip_file_prefixes`` to `warnings.warn`, such that warnings point to the first line of code outside the package."""


class OnlineEfficiencyWarning(UserWarning):
    r"""
    Warning that a part of a reduced-order model is not online-efficient, i.e. its evaluation depends on the dimension of the full-order model.
    
    Issued by ``OnlineEfficiencyWarning.issue(what, reason)``, such that it points to the code of the user. It is shown by default. To suppress it, e.g. for an exact reference, use ``warnings.filterwarnings('ignore', category=OnlineEfficiencyWarning)``.
    """
    
    def __init__(self, what: str, reason: str):
        r"""

        Parameters
        ----------
        what
            The part that is not online-efficient, e.g. ``"ExactDualError"``.
        reason
            Why, e.g. ``"it solves a full-order system in each evaluation"``.
        """
        super().__init__(f"{what} is not online-efficient, as {reason}.")
    
    @classmethod
    def issue(cls, what: str, reason: str):
        r"""
        Issue the warning, pointing to the first line of code outside the package.
        
        Parameters
        ----------
        what, reason
            See `__init__`.
        """
        warn(cls(what, reason), skip_file_prefixes=_LIBRARY)


def _quotient(a: float | np.ndarray, b: float | np.ndarray, default: float) -> float | np.ndarray:
    r"""
    Elementwise quotient :math:`a/b`.
    
    Parameters
    ----------
    a, b
        Numerator and denominator, broadcastable.
    default
        Value where :math:`b` is not positive.
    
    Returns
    -------
    The quotient, a float for scalar ``a`` and ``b``.
    """
    a, b = np.broadcast_arrays(a, b)
    q = np.full(a.shape, default)
    np.divide(a, b, out=q, where=b > 0)
    return q if q.ndim > 0 else float(q)


def _same_coefficient_functions(theta: list, other: list) -> bool:
    r"""
    Whether the coefficient functions of two affine expressions are the same, i.e. the same objects or equal constants, in the same order.
    
    Parameters
    ----------
    theta, other
        Lists of coefficient functions :math:`\theta_q`.
    
    Returns
    -------
    ``True`` if they are the same.
    """
    return len(theta) == len(other) and all(
        a is b or (isinstance(a, TrivialParametric) and isinstance(b, TrivialParametric) and a.data == b.data)
        for a, b in zip(theta, other))


def _append_columns(basis: Vector | AffineLinear[Mu, Vector] | None, columns: Vector | AffineLinear[Mu, Vector]) -> Vector | AffineLinear[Mu, Vector]:
    r"""
    Append columns to a basis.
    
    If one of them is affine, the columns are appended term by term, so both need the same coefficient functions :math:`\theta_q(\mu)`, i.e. the same objects or equal constants.
    
    Parameters
    ----------
    basis
        The basis of shape ``(n, N)``, ``None`` if empty.
    columns
        The columns of shape ``(n, k)`` to append.
    
    Returns
    -------
    The basis of shape ``(n, N + k)``, affine if one of them is affine.
    """
    if basis is None:
        return columns
    if not (isinstance(basis, AffineLinear) or isinstance(columns, AffineLinear)):
        return np.hstack([basis, columns])
    basis, columns = wrap_affinelinear(basis), wrap_affinelinear(columns)
    if not _same_coefficient_functions(basis.theta, columns.theta):
        raise ValueError("The new columns have other affine coefficient functions than the basis.")
    return AffineLinear(basis.theta, [np.hstack([b, c]) for b, c in zip(basis.data, columns.data)])


class BasisKey(IntEnum):
    r"""Roles of the bases of a reduced-order model that can be followed, see `_FollowableBasisProvider`."""
    
    TRIAL = auto()
    r"""The basis of the reduced solution."""
    TEST = auto()
    r"""The basis the residual is orthogonal to."""


class _FollowableBasisProvider(Generic[Mu]):
    r"""
    Base class for objects with bases that other objects follow, e.g. the trial and test basis of a reduced-order model, see `_BasisFollower`.
    
    The bases are identified by a `BasisKey`, stored here and changed only by `_append_basis`, `_rotate_basis` and `_reset_basis`, which store the change by `_update_basis` and inform the followers of the changed basis. Each basis is changed on its own; keeping several bases consistent is up to the subclass.
    
    Subclasses call ``_FollowableBasisProvider.__init__`` in their constructor and implement `_basis_changed` to update what they derive from the bases. A basis that is not stored on its own (e.g. the test basis of a Galerkin model, which is the trial basis) is read from the other basis in `_basis` and skipped in `_update_basis`; its followers are informed nonetheless.
    """
    
    _bases: dict[BasisKey, Vector | AffineLinear[Mu, Vector] | None]
    r"""The stored bases, ``None`` if empty."""
    _followers: dict[BasisKey, list[_BasisFollower[Mu]]]
    r"""Objects following each basis, see `_add_follower`."""
    
    def __init__(self):
        r"""Start with empty bases without followers."""
        self._bases = {key: None for key in BasisKey}
        self._followers = {key: [] for key in BasisKey}
    
    @abstractmethod
    def _basis_changed(self, key: BasisKey):
        r"""
        Update what is derived from a basis after it was changed, without informing the followers.
        
        Parameters
        ----------
        key
            The changed basis.
        """
        ...
    
    def _basis(self, key: BasisKey) -> Vector | AffineLinear[Mu, Vector] | None:
        r"""
        A stored basis.
        
        Parameters
        ----------
        key
            The basis.
        
        Returns
        -------
        The basis, ``None`` if empty.
        """
        return self._bases[key]
    
    def _update_basis(self, key: BasisKey, change: Callable[[Vector | AffineLinear[Mu, Vector] | None], Vector | AffineLinear[Mu, Vector] | None]):
        r"""
        Store a changed basis.
        
        Parameters
        ----------
        key
            The basis to change.
        change
            Function mapping the current basis to the new one.
        """
        self._bases[key] = change(self._bases[key])
        self._basis_changed(key)
    
    def _append_basis(self, key: BasisKey, basis: Vector | AffineLinear[Mu, Vector]):
        r"""
        Append columns to a basis, i.e. :math:`W \mapsto [W, W_{new}]`.
        
        If one of them is affine, the columns are appended term by term, so both need the same coefficient functions :math:`\theta_q(\mu)`, i.e. the same objects or equal constants.
        
        Parameters
        ----------
        key
            The basis to extend.
        basis
            The columns :math:`W_{new}` to append.
        """
        self._update_basis(key, lambda old: _append_columns(old, basis))
        for follower in self._followers[key]:
            follower.add_basis(basis)
    
    def _rotate_basis(self, key: BasisKey, rotation: np.ndarray):
        r"""
        Replace a basis :math:`W` by :math:`W \cdot \text{rotation}`.
        
        Parameters
        ----------
        key
            The basis to rotate.
        rotation
            Matrix of shape ``(N, N')`` for a basis with :math:`N` columns.
        """
        self._update_basis(key, lambda old: old @ rotation)
        for follower in self._followers[key]:
            follower.rotate_basis(rotation)
    
    def _reset_basis(self, key: BasisKey):
        r"""
        Remove all columns of a basis.
        
        Parameters
        ----------
        key
            The basis to reset.
        """
        self._update_basis(key, lambda old: None)
        for follower in self._followers[key]:
            follower.reset_basis()
    
    def _add_follower(self, follower: _BasisFollower[Mu], key: BasisKey):
        r"""
        Let ``follower`` follow the basis ``key``: it gets the current basis at once and all later changes, and it is assembled by `_assemble_followers`. Doing so again does nothing.
        
        Parameters
        ----------
        follower
            The object to follow the basis.
        key
            The basis to follow.
        """
        if any(follower is other for other in self._followers[key]):
            return
        if follower._follows is not None:
            raise ValueError(f"{follower.__class__.__name__} already follows another basis.")
        follower.reset_basis()
        if self._basis(key) is not None:
            follower.add_basis(self._basis(key))
        follower._subscribe(self, key)
        self._followers[key].append(follower)
    
    def _assemble_followers(self):
        r"""Assemble all followers."""
        for followers in self._followers.values():
            for follower in followers:
                follower.assemble()


class _BasisFollower(Generic[Mu]):
    r"""
    Base class for objects whose data depends on a basis :math:`W` given from outside, usually a basis of a reduced-order model they follow, see `_FollowableBasisProvider._add_follower`.
    
    The basis is changed via :meth:`add_basis`, :meth:`rotate_basis` and :meth:`reset_basis`. The changes are only recorded and merged into a single extension of the basis followed by a single rotation. The (expensive) computations are done by :meth:`assemble`.
    
    Subclasses implement the computations in ``_reset_basis``, ``_add_basis`` and ``_rotate_basis``.
    """
    
    _follows: tuple[_FollowableBasisProvider[Mu], BasisKey] | None = None
    r"""The object and the key of the basis followed, ``None`` if the basis is set by hand."""
    
    def __init__(self):
        self.reset_basis()
    
    def _subscribe(self, provider: _FollowableBasisProvider[Mu], key: BasisKey):
        r"""
        Record that the basis ``key`` of ``provider`` is followed, called by `_FollowableBasisProvider._add_follower`, dont call it directly.
        
        Parameters
        ----------
        provider
            The object whose basis is followed.
        key
            The basis followed.
        """
        self._follows = (provider, key)
    
    def add_basis(self, basis: Vector | AffineLinear[Mu, Vector]):
        r"""
        Append new columns to the basis, i.e. :math:`W \mapsto [W, W_{new}]`.
        
        If one of them is affine, the columns are appended term by term, so both need the same coefficient functions :math:`\theta_q(\mu)`, i.e. the same objects or equal constants.
        
        Parameters
        ----------
        basis
            The new columns :math:`W_{new}` of shape ``(n, k)``, constant or affine in :math:`\mu`.
        """
        self._pending_columns.append(basis)
        self._pending_rotation = block_diag(self._pending_rotation, np.eye(basis.shape[1]))
    
    def rotate_basis(self, rotation: np.ndarray):
        r"""
        Replace the basis :math:`W` by :math:`W \cdot \text{rotation}`.
        
        Parameters
        ----------
        rotation
            Matrix of shape ``(N, N')`` for a basis with :math:`N` columns.
        """
        self._pending_rotation = self._pending_rotation @ rotation
        self._needs_rotation = True
    
    def reset_basis(self):
        r"""Remove all columns of the basis :math:`W`."""
        self._needs_reset: bool = True
        r"""Whether the basis was reset since the last :meth:`assemble`."""
        self._pending_columns: list[Vector | AffineLinear[Mu, Vector]] = []
        r"""Columns appended to the basis since the last :meth:`assemble`."""
        self._pending_rotation: np.ndarray = np.zeros((0, 0))
        r"""Merged rotation to apply after appending the new columns."""
        self._needs_rotation: bool = False
        r"""Whether :attr:`_pending_rotation` has to be applied."""
    
    @property
    def _basis_size(self) -> int:
        r"""Number of columns of the basis :math:`W`, including recorded changes."""
        return self._pending_rotation.shape[1]
    
    def assemble(self):
        r"""Perform the computations for all recorded changes of the basis."""
        if self._needs_reset:
            self._reset_basis()
            self._needs_reset = False
        if self._pending_columns:
            self._add_basis(reduce(_append_columns, self._pending_columns))
            self._pending_columns = []
        if self._needs_rotation:
            self._rotate_basis(self._pending_rotation)
            self._pending_rotation = np.eye(self._pending_rotation.shape[1])
            self._needs_rotation = False
    
    @abstractmethod
    def _reset_basis(self):
        r"""Compute the data for an empty basis."""
        ...
    
    @abstractmethod
    def _add_basis(self, basis: Vector | AffineLinear[Mu, Vector]):
        r"""
        Extend the data by new columns of the basis.
        
        Parameters
        ----------
        basis
            The new columns of shape ``(n, k)``, constant or affine in :math:`\mu`.
        """
        ...
    
    @abstractmethod
    def _rotate_basis(self, rotation: np.ndarray):
        r"""
        Transform the data for the basis :math:`W \cdot \text{rotation}`.
        
        Parameters
        ----------
        rotation
            Matrix of shape ``(N, N')`` for a basis with :math:`N` columns.
        """
        ...
