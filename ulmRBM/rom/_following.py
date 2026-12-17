r"""
Mechanics for objects that follow the basis of another object, usually the trial basis of a reduced-order model.
"""

from __future__ import annotations

__all__ = [
]

from abc import abstractmethod
from enum import IntEnum, auto
from collections.abc import Callable
from typing import Generic

import numpy as np
from scipy.linalg import block_diag

from ulmRBM.core import Mu, Vector, TrivialParametric
from ulmRBM.affine import AffineLinear, wrap_affinelinear


class BasisKey(IntEnum):
    r"""Roles of the bases of a reduced-order model that can be followed, see `_FollowableBasis`."""
    
    TRIAL = auto()
    r"""The basis of the reduced solution."""
    TEST = auto()
    r"""The basis the residual is orthogonal to."""


class _FollowableBasis(Generic[Mu]):
    r"""
    Base class for objects with bases that other objects follow, e.g. the trial and test basis of a reduced-order model, see `_BasisFollower`.
    
    The bases are identified by a `BasisKey`, stored here and changed only by `_append_basis`, `_rotate_basis` and `_reset_basis`, which store the change by `_update_basis` and inform the followers of the changed basis. Each basis is changed on its own; keeping several bases consistent is up to the subclass.
    
    Subclasses call ``_FollowableBasis.__init__`` in their constructor and implement `_basis_changed` to update what they derive from the bases. A basis that is not stored on its own (e.g. the test basis of a Galerkin model, which is the trial basis) is read from the other basis in `_followed_basis` and skipped in `_update_basis`; its followers are informed nonetheless.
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
        r"""Update what is derived from the basis ``key`` after it was changed, without informing the followers."""
        ...
    
    def _followed_basis(self, key: BasisKey) -> Vector | AffineLinear[Mu, Vector] | None:
        r"""The basis ``key``, ``None`` if empty."""
        return self._bases[key]
    
    def _update_basis(self, key: BasisKey, change: Callable[[Vector | AffineLinear[Mu, Vector] | None], Vector | AffineLinear[Mu, Vector] | None]):
        r"""Store the basis ``key`` changed by ``change``, which maps the current basis to the new one."""
        self._bases[key] = change(self._bases[key])
        self._basis_changed(key)
    
    def _append_basis(self, key: BasisKey, basis: Vector | AffineLinear[Mu, Vector]):
        r"""Append the columns ``basis`` to the basis ``key``. If the basis or the new columns are affine, both need the same coefficient functions :math:`\theta_q(\mu)`, i.e. the same objects or equal constants, as the columns are appended term by term."""
        current = self._followed_basis(key)
        if current is not None and (isinstance(current, AffineLinear) or isinstance(basis, AffineLinear)):
            current_theta, new_theta = wrap_affinelinear(current).theta, wrap_affinelinear(basis).theta
            if len(current_theta) != len(new_theta) or not all(
                    a is b or (isinstance(a, TrivialParametric) and isinstance(b, TrivialParametric) and a.data == b.data)
                    for a, b in zip(current_theta, new_theta)):
                raise ValueError(f"The new columns of the basis {key.name} have other affine coefficient functions than the basis.")
        def append(old: Vector | AffineLinear[Mu, Vector] | None) -> Vector | AffineLinear[Mu, Vector]:
            if old is None:
                return basis
            if isinstance(old, AffineLinear) or isinstance(basis, AffineLinear):  # same coefficient functions, checked above
                value = AffineLinear()
                for (theta, old_q), new_q in zip(wrap_affinelinear(old), wrap_affinelinear(basis).data):
                    value += [(theta, np.hstack([old_q, new_q]))]
                return value
            return np.hstack([old, basis])
        self._update_basis(key, append)
        for follower in self._followers[key]:
            follower.add_basis(basis)
    
    def _rotate_basis(self, key: BasisKey, rotation: np.ndarray):
        r"""Replace the basis :math:`W` of ``key`` by :math:`W \cdot \text{rotation}`."""
        self._update_basis(key, lambda old: old @ rotation)
        for follower in self._followers[key]:
            follower.rotate_basis(rotation)
    
    def _reset_basis(self, key: BasisKey):
        r"""Remove all columns of the basis ``key``."""
        self._update_basis(key, lambda old: None)
        for follower in self._followers[key]:
            follower.reset_basis()
    
    def _add_follower(self, follower: _BasisFollower[Mu], key: BasisKey):
        r"""
        Let ``follower`` follow the basis ``key``: it gets the current basis at once and all later changes, and it is assembled by `_assemble_followers`.
        
        Doing so again does nothing; a follower of another basis raises a ``ValueError``.
        """
        if any(follower is other for other in self._followers[key]):
            return
        if follower._follows is not None:
            raise ValueError(f"{follower.__class__.__name__} already follows another basis.")
        follower.reset_basis()
        if self._followed_basis(key) is not None:
            follower.add_basis(self._followed_basis(key))
        follower._follows = self
        self._followers[key].append(follower)
    
    def _assemble_followers(self):
        r"""Assemble all followers."""
        for followers in self._followers.values():
            for follower in followers:
                follower.assemble()


class _BasisFollower(Generic[Mu]):
    r"""
    Base class for objects whose data depends on a basis :math:`W` given from outside, usually a basis of a reduced-order model they follow, see `_FollowableBasis._add_follower`.
    
    The basis is changed via :meth:`add_basis`, :meth:`rotate_basis` and :meth:`reset_basis`. The changes are only recorded and merged into a single extension of the basis followed by a single rotation. The (expensive) computations are done by :meth:`assemble`.
    
    Subclasses implement the computations in ``_reset_basis``, ``_add_basis`` and ``_rotate_basis``.
    """
    
    _follows: _FollowableBasis[Mu] | None = None
    r"""The object whose basis is followed, ``None`` if the basis is set by hand."""
    
    def __init__(self):
        self.reset_basis()
    
    def add_basis(self, basis: Vector):
        r"""Append new columns to the basis :math:`W`."""
        self._new.append(basis)
        self._rotation = block_diag(self._rotation, np.eye(basis.shape[1]))
    
    def rotate_basis(self, rotation: np.ndarray):
        r"""Replace the basis :math:`W` by :math:`W \cdot \text{rotation}`."""
        self._rotation = self._rotation @ rotation
        self._needs_rotation = True
    
    def reset_basis(self):
        r"""Remove all columns of the basis :math:`W`."""
        self._needs_reset: bool = True
        r"""Whether the basis was reset since the last :meth:`assemble`."""
        self._new: list[Vector] = []
        r"""Columns appended to the basis since the last :meth:`assemble`."""
        self._rotation: np.ndarray = np.zeros((0, 0))
        r"""Merged rotation to apply after appending the new columns."""
        self._needs_rotation: bool = False
        r"""Whether :attr:`_rotation` has to be applied."""
    
    @property
    def _basis_size(self) -> int:
        r"""Number of columns of the basis :math:`W`, including recorded changes."""
        return self._rotation.shape[1]
    
    def assemble(self):
        r"""Perform the computations for all recorded changes of the basis."""
        if self._needs_reset:
            self._reset_basis()
            self._needs_reset = False
        if self._new:
            self._add_basis(np.hstack(self._new))
            self._new = []
        if self._needs_rotation:
            self._rotate_basis(self._rotation)
            self._rotation = np.eye(self._rotation.shape[1])
            self._needs_rotation = False
    
    @abstractmethod
    def _reset_basis(self):
        r"""Compute the data for an empty basis."""
        ...
    
    @abstractmethod
    def _add_basis(self, basis: Vector):
        r"""Extend the data by the new columns ``basis``."""
        ...
    
    @abstractmethod
    def _rotate_basis(self, rotation: np.ndarray):
        r"""Transform the data for the basis :math:`W \cdot \text{rotation}`."""
        ...
