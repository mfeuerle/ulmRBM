r"""
Mechanics for objects that follow the basis of another object, usually the trial basis of a reduced-order model.
"""

from __future__ import annotations

__all__ = [
]

from abc import abstractmethod
from typing import Generic, TYPE_CHECKING

import numpy as np
from scipy.linalg import block_diag

from ulmRBM.core import Mu, Vector

if TYPE_CHECKING:
    from ulmRBM.rom import ROM


class _FollowableBasis(Generic[Mu]):
    r"""
    Base class for objects with a basis that other objects follow, e.g. the trial basis of a reduced-order model followed by the evaluator of its residual, see `_BasisFollower`.
    
    The basis is only changed by `_append_basis`, `_rotate_basis` and `_reset_basis`, which also inform the followers. Subclasses implement `_followed_basis` and `_store_basis`, and set ``_followers`` to an empty list in their constructor.
    """
    
    _followers: list[_BasisFollower[Mu]]
    r"""Objects following the basis, see `_add_follower`."""
    
    @property
    @abstractmethod
    def _followed_basis(self) -> Vector | None:
        r"""The basis that is followed, ``None`` if empty."""
        ...
    
    @abstractmethod
    def _store_basis(self, value: Vector | None):
        r"""Store the basis without informing the followers."""
        ...
    
    def _append_basis(self, basis: Vector):
        r"""Append columns to the basis."""
        self._store_basis(basis if self._followed_basis is None else np.hstack([self._followed_basis, basis]))
        for follower in self._followers:
            follower.add_basis(basis)
    
    def _rotate_basis(self, rotation: np.ndarray):
        r"""Replace the basis :math:`W` by :math:`W \cdot \text{rotation}`."""
        self._store_basis(self._followed_basis @ rotation)
        for follower in self._followers:
            follower.rotate_basis(rotation)
    
    def _reset_basis(self):
        r"""Remove all columns of the basis."""
        self._store_basis(None)
        for follower in self._followers:
            follower.reset_basis()
    
    def _add_follower(self, follower: _BasisFollower[Mu]):
        r"""
        Let ``follower`` follow the basis: it gets the current basis at once and all later changes, and it is assembled by `_assemble_followers`.
        
        Doing so again does nothing; a follower of another object raises a ``ValueError``.
        """
        if follower._follows is self:
            return
        if follower._follows is not None:
            raise ValueError(f"{follower.__class__.__name__} already follows the basis of another reduced-order model.")
        follower.reset_basis()
        if self._followed_basis is not None:
            follower.add_basis(self._followed_basis)
        follower._follows = self
        self._followers.append(follower)
    
    def _assemble_followers(self):
        r"""Assemble all followers."""
        for follower in self._followers:
            follower.assemble()


class _BasisFollower(Generic[Mu]):
    r"""
    Base class for objects whose data depends on a basis :math:`W` given from outside, usually the trial basis of a reduced-order model they follow, see ``ROM._add_follower``.
    
    The basis is changed via :meth:`add_basis`, :meth:`rotate_basis` and :meth:`reset_basis`. The changes are only recorded and merged into a single extension of the basis followed by a single rotation. The (expensive) computations are done by :meth:`assemble`.
    
    Subclasses implement the computations in ``_reset_basis``, ``_add_basis`` and ``_rotate_basis``.
    """
    
    _follows: ROM[Mu] | None = None
    r"""The reduced-order model whose trial basis is followed, ``None`` if the basis is set by hand."""
    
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
