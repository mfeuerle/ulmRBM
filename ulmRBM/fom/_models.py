"""
Classic (full-order) models for parametric linear systems of equations.
"""

from __future__ import annotations


__all__ = [
    'FOM',
    'GalerkinFOM',
    'PrimalDualFOM',
    'PrimalDualGalerkinFOM',
]

from abc import abstractmethod
from collections.abc import Callable
from typing import Generic, override

from ulmRBM.core import (
    NO_MU, Mu, Matrix, ParametricLinear, Vector
)
from ulmRBM.solver import Solver
from ulmRBM.affine import AffineLinear, wrap_affinelinear
from ulmRBM.products import InnerProduct

from ._operators import ParametricOperator, ParametricGalerkinOperator
    
    
class _Model(Generic[Mu]):
    r"""Internal mixin for models given by a parametric linear system of equations.
    
    Extends a `ParametricOperator`, which has to follow in the bases, by adding a right-hand side and an optional output of interest functional, thus representing a parametric linear system of the form
    
    .. math::
        B(\mu) u(\mu) = f(\mu)
        
    with an optional output of interest functional
    
    .. math::
        s(\mu) = l(\mu)^T u(\mu),
    
    where :math:`B(\mu) \in \mathbb{R}^{m \times n}` is the system matrix, :math:`f(\mu) \in \mathbb{R}^{m}` is the right-hand side and :math:`l(\mu) \in \mathbb{R}^{n \times p}` is the output of interest functional (a vector for a single output, a column for each output otherwise), all with affine parameter dependence, and :math:`u(\mu) \in \mathbb{R}^n` is the unknown solution vector and :math:`s(\mu)\in \mathbb{R}^p` the optional output of interest.
    """
    
    shape: tuple[int, int, int]
    r"""``(m, n, p)``, shape of the system matrix :math:`B(\mu)` and output :math:`s(\mu)`, where :math:`m` is the test space dimension, :math:`n` is the trial space dimension, and :math:`p` is the output dimension."""
    
    dim: tuple[int, int, int]
    r"""for backwards compatibility, alias for `shape`."""

    _f: AffineLinear[Mu, Vector] | None
    r"""Storage of `f`."""
    
    _l: AffineLinear[Mu, Vector] | None
    r"""Storage of `l`."""
    
    @property
    def f(self) -> AffineLinear[Mu, Vector] | None:
        r"""Affine decomposition of the right-hand side :math:`f(\mu) = \sum_{q=1}^{Q_f} \theta_q^f(\mu) f_q`."""
        return self._f
    @f.setter
    def f(self, value: AffineLinear[Mu, Vector] | None):
        self._f = value
    
    @property
    def l(self) -> AffineLinear[Mu, Vector] | None:
        r"""Affine decomposition of the output(s) of interest functional :math:`l(\mu) = \sum_{q=1}^{Q_l} \theta_q^l(\mu) l_q`. Might be ``None``, if no output of interest is given."""
        return self._l
    @l.setter
    def l(self, value: AffineLinear[Mu, Vector] | None):
        self._l = value
    
    @property
    @override
    def shape(self):
        if self.l is None: p = 0
        elif len(self.l.shape) == 1: p = 1
        else: p = self.l.shape[1]
        return (*super().shape,p)
    
    @property
    def dim(self):
        return self.shape
    
    
    def __init__(self, f: AffineLinear[Mu, Vector] | Vector | None, l: AffineLinear[Mu, Vector] | Vector | None = None):
        r"""This class is not designed to be instantiated directly.
        
        Call this constructor only from child classes that also call the constructor of `ParametricOperator` prior to this constructor.
        
        Parameters
        ----------
        f
            Affine decomposition of the right-hand side, ``None`` if not yet given.
        l
            Optional, affine decomposition of the output(s) of interest functional.
        """
        if f is not None and self.B.shape[0] != f.shape[0]:
            raise ValueError("B and f must have compatible dimensions.")
        if l is not None and l.shape[0] != self.U.shape[0]:
            raise ValueError("l and U must have compatible dimensions.")
    
        self._f = wrap_affinelinear(f).compress() if f is not None else None
        self._l = wrap_affinelinear(l).compress() if l is not None else None
    
    @override
    def solve(self, mu: Mu, b: Vector | None = None, transpose: bool = False, x0: Vector | None = None) -> Vector:
        r"""
        Solve the parametric system :math:`B(\mu) u = b`, by default with the right-hand side :math:`b = f(\mu)`, i.e. the state :math:`u(\mu)`.
        
        Parameters
        ----------
        mu
            Parameter value at which to solve the system.
        b
            Optional, right-hand side(s) of shape ``(m,)`` or ``(m, k)``. If ``None``, the right-hand side :math:`f(\mu)`.
        transpose
            Whether to solve the transposed system :math:`B(\mu)^T u = b` instead; underdetermined systems are not supported.
        x0
            Optional, initial guess for iterative solvers.
        
        Returns
        -------
        Solution :math:`u`, for ``b=None`` the state :math:`u(\mu) \in \mathbb{R}^n`.
        """
        if b is None: b = self.f(mu)
        return super().solve(mu, b, transpose, x0)
    
    def output(self, mu: Mu, u: Vector | None = None) -> Vector:
        r"""
        Compute the output of interest :math:`s(\mu) = l(\mu)^T u(\mu)` at the given parameter value.
        
        Parameters
        ----------
        mu
            Parameter value at which to compute the output.
        u
            Optional, state vector to use instead of solving for :math:`u(\mu)`. If ``None``, the state is computed via :meth:`solve`.
        
        Returns
        -------
        Output of interest :math:`s(\mu) \in \mathbb{R}^p`, a scalar for a single output.
        """
        if self.l is None:
            raise ValueError("No output functional defined for this model.")
        if u is None: u = self.solve(mu)
        return self.l(mu).T @ u
    
    
class FOM(_Model[Mu], ParametricOperator[Mu]):
    r"""Petrov-Galerkin full-order model given by a parametric linear system of equations.
    
    Extends `ParametricOperator` by adding a right-hand side and an optional output of interest functional, thus representing a parametric linear system of the form
    
    .. math::
        B(\mu) u(\mu) = f(\mu)
        
    with an optional output of interest functional
    
    .. math::
        s(\mu) = l(\mu)^T u(\mu),
    
    where :math:`B(\mu) \in \mathbb{R}^{m \times n}` is the system matrix, :math:`f(\mu) \in \mathbb{R}^{m}` is the right-hand side and :math:`l(\mu) \in \mathbb{R}^{n \times p}` is the output of interest functional (a vector for a single output, a column for each output otherwise), all with affine parameter dependence, and :math:`u(\mu) \in \mathbb{R}^n` is the unknown solution vector and :math:`s(\mu)\in \mathbb{R}^p` the optional output of interest.
    """
    
    def __init__(self,
                 B: AffineLinear[Mu, Matrix] | Matrix | ParametricOperator[Mu],
                 f: AffineLinear[Mu, Vector] | Vector,
                 U: InnerProduct[Mu] = None,
                 V: InnerProduct[Mu] = None,
                 l: AffineLinear[Mu, Vector] | Vector | None = None,
                 stability:  Callable[[Mu, ParametricOperator[Mu]], float] | float | str = None,
                 continuity: Callable[[Mu, ParametricOperator[Mu]], float] | float | str = None,
                 solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector] = None,
                 supremizer: Callable[[Vector, ParametricOperator[Mu]], ParametricLinear[Mu, Vector] | AffineLinear[Mu, Vector]] = None):
        r"""

        Parameters
        ----------
        B
            Affine decomposition of the system matrix.
        f
            Affine decomposition of the right-hand side.
        U
            Optional, inner product on the trial space.
        V
            Optional, inner product on the test space.
        l
            Optional, affine decomposition of the output(s) of interest functional.
        stability, continuity
            Optional, see `ParametricOperator`.
        solver
            Optional, solver for the linear system (also used for the stability and continuity constants, see `ParametricOperator`). Defaults to the solver of ``B`` if ``B`` is a `ParametricOperator`.
        supremizer
            Optional, see `ParametricOperator`.
        """
        
        if isinstance(B, ParametricOperator):
            U = U if U is not None else B.U
            V = V if V is not None else B.V
            stability  = stability if stability   is not None else B._stability_method
            continuity = continuity if continuity is not None else B._continuity_method
            supremizer = supremizer if supremizer is not None else B._supremizer_func
            solver = solver if solver is not None else B._solver
            B = B.B
        elif U is None or V is None:
            raise ValueError("Inner products U and V must be provided when B is not a ParametricOperator.")
        
        ParametricOperator.__init__(self, B, U, V, stability, continuity, supremizer, solver)
        _Model.__init__(self, f, l)
        

class GalerkinFOM(_Model[Mu], ParametricGalerkinOperator[Mu]):
    r"""Galerkin full-order model given by a parametric linear system of equations.
    
    Extends `ParametricGalerkinOperator` by adding a right-hand side and an optional output of interest functional, thus representing a parametric linear system of the form
    
    .. math::
        B(\mu) u(\mu) = f(\mu)
        
    with an optional output of interest functional
    
    .. math::
        s(\mu) = l(\mu)^T u(\mu),
    
    where :math:`B(\mu) \in \mathbb{R}^{n \times n}` is the system matrix, :math:`f(\mu) \in \mathbb{R}^{n}` is the right-hand side and :math:`l(\mu) \in \mathbb{R}^{n \times p}` is the output of interest functional (a vector for a single output, a column for each output otherwise), all with affine parameter dependence, and :math:`u(\mu) \in \mathbb{R}^n` is the unknown solution vector and :math:`s(\mu)\in \mathbb{R}^p` the optional output of interest.
    """
    
    def __init__(self,
                 B: AffineLinear[Mu, Matrix] | Matrix | ParametricGalerkinOperator[Mu],
                 f: AffineLinear[Mu, Vector] | Vector,
                 U: InnerProduct[Mu] = None,
                 l: AffineLinear[Mu, Vector] | Vector | None = None,
                 coercive: bool | None = None,
                 symmetric: bool | None = None,
                 stability:  Callable[[Mu, ParametricGalerkinOperator[Mu]], float] | float | str = None,
                 continuity: Callable[[Mu, ParametricGalerkinOperator[Mu]], float] | float | str = None,
                 solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector] = None,
                 supremizer: Callable[[Vector, ParametricGalerkinOperator[Mu]], ParametricLinear[Mu, Vector] | AffineLinear[Mu, Vector]] = None):
        r"""

        Parameters
        ----------
        B
            Affine decomposition of the system matrix.
        f
            Affine decomposition of the right-hand side.
        U
            Optional, inner product on the trial and test space.
        l
            Optional, affine decomposition of the output(s) of interest functional.
        stability, continuity
            Optional, see `ParametricGalerkinOperator`.
        coercive
            Optional, only for coercive operators: coercivity- instead of inf-sup based constants and error bounds, see `ParametricGalerkinOperator`. Defaults to ``False``, or to the flag of ``B`` if ``B`` is a `ParametricGalerkinOperator`.
        symmetric
            Optional, see `ParametricGalerkinOperator`. Default to the values of ``B`` if ``B`` is a `ParametricGalerkinOperator`.
        solver
            Optional, solver for the linear system (also used for the stability and continuity constants, see `ParametricOperator`). Defaults to the solver of ``B`` if ``B`` is a `ParametricOperator`.
        supremizer
            Optional, see `ParametricGalerkinOperator`.
        """
        
        if isinstance(B, ParametricOperator):
            if not isinstance(B, ParametricGalerkinOperator):
                raise ValueError("For GalerkinFOM, the operator B must be a ParametricGalerkinOperator.")
            U = U if U is not None else B.U
            stability  = stability if stability   is not None else B._stability_method
            continuity = continuity if continuity is not None else B._continuity_method
            supremizer = supremizer if supremizer is not None else B._supremizer_func
            solver = solver if solver is not None else B._solver
            coercive   = coercive   if coercive   is not None else B.coercive
            symmetric  = symmetric  if symmetric  is not None else B.symmetric
            B = B.B
        elif U is None:
            raise ValueError("Inner product U must be provided when B is not a ParametricOperator.")
        
        ParametricGalerkinOperator.__init__(self, B, U, coercive=bool(coercive), symmetric=symmetric, stability=stability,
                                            continuity=continuity, supremizer=supremizer, solver=solver)
        _Model.__init__(self, f, l)
        
        
        
        
class _PrimalDualModel(Generic[Mu]):
    r"""Internal mixin for primal-dual models given by a parametric linear system of equations.
    
    The primal model is as in `_Model`, while the corresponding dual model is given by :math:`B_{\text{dual}}(\mu) = B(\mu)^T`, :math:`f_{\text{dual}}(\mu) = -l(\mu)` and :math:`l_{\text{dual}}(\mu) = -f(\mu)`, :math:`U_{\text{dual}} = V` and :math:`V_{\text{dual}} = U`.
    
    As a important note, the stability and continuity constant of the primal and dual model coincide.
    """
    
    dual: _Model[Mu]
    r"""Dual model."""
    
    def __init__(self, dual: _Model[Mu] | None = None, **kwargs):
        r"""This class is not designed to be instantiated directly.
        
        Call this constructor only from child classes after ``self`` is set up.
        
        Parameters
        ----------
        dual
            Optional, existing dual model. If ``None``, it is built by `_make_dual` and linked by `_link_dual`.
        kwargs
            Arguments of `_make_dual`.
        """
        if dual is None:
            dual = self._make_dual(**kwargs)
            self._link_dual(dual)
        self.dual = dual
    
    @abstractmethod
    def _make_dual(self, **kwargs) -> _Model[Mu]:
        r"""
        Build the dual model.
        
        Parameters
        ----------
        kwargs
            Arguments specific to the subclass.
        
        Returns
        -------
        The dual model.
        """
        ...
    
    def _link_dual(self, dual: _Model[Mu]):
        r"""
        Link a newly built dual model to this model, nothing by default.
        
        Parameters
        ----------
        dual
            The dual model.
        """
        
class PrimalDualFOM(_PrimalDualModel[Mu], FOM[Mu]):
    r"""Primal-dual full-order Petrov-Galerkin model given by a parametric linear system of equations.
    
    For the primal model, see `FOM`. The dual model is given by :math:`B_{\text{dual}}(\mu) = B(\mu)^T`, :math:`f_{\text{dual}}(\mu) = -l(\mu)` and :math:`l_{\text{dual}}(\mu) = -f(\mu)`, :math:`U_{\text{dual}} = V` and :math:`V_{\text{dual}} = U`.
    
    As a important note, the stability and continuity constant of the primal and dual model coincide.
    """
    
    dual: FOM[Mu]
    r"""Dual model."""
    
    def __init__(self,
                 B: AffineLinear[Mu, Matrix] | Matrix | ParametricOperator[Mu],
                 f: AffineLinear[Mu, Vector] | Vector,
                 U: InnerProduct[Mu] = None,
                 V: InnerProduct[Mu] = None,
                 l: AffineLinear[Mu, Vector] | Vector | None = None,
                 stability:  Callable[[Mu, ParametricOperator[Mu]], float] | float | str = None,
                 continuity: Callable[[Mu, ParametricOperator[Mu]], float] | float | str = None,
                 solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector] = None,
                 primal_supremizer: Callable[[Vector, ParametricOperator[Mu]], ParametricLinear[Mu, Vector] | AffineLinear[Mu, Vector]] = None,
                 dual_supremizer: Callable[[Vector, ParametricOperator[Mu]], ParametricLinear[Mu, Vector] | AffineLinear[Mu, Vector]] = None):
        r"""

        Parameters
        ----------
        B,f,U,V,l
            See `FOM`. The output functional ``l`` is required, as it defines the right-hand side of the dual model.
        stability
            Optional, stability constant used for primal and dual model (as they coincide). See also `FOM`.
        continuity
            Optional, continuity constant used for primal and dual model (as they coincide). See also `FOM`.
        solver
            Optional, solver for the primal model, see `FOM`. The dual model solves the transposed systems with it.
        primal_supremizer
            Optional, supremizer function for the primal model. See also `FOM`.
        dual_supremizer
            Optional, supremizer function for the dual model. See also `FOM`.
        """
        
        if l is None:
            raise ValueError("Primal-dual models require an output functional l, as it defines the right-hand side of the dual model.")
        
        FOM.__init__(self, B, f, U, V, l, stability, continuity, solver, primal_supremizer)
        _PrimalDualModel.__init__(self, supremizer=dual_supremizer)
    
    @override
    def _make_dual(self, supremizer: Callable[[Vector, ParametricOperator[Mu]], ParametricLinear[Mu, Vector] | AffineLinear[Mu, Vector]] | None) -> FOM[Mu]:
        # use the attributes of self, since B might have been given as ParametricOperator
        return FOM(self.B.T, -self.l, self.V, self.U, -self.f, supremizer=supremizer)
    
    @override
    def _link_dual(self, dual: FOM[Mu]):
        r"""
        Solve the dual systems as transposed systems of this model, with its solver and factorizations, and copy the stability and continuity constants, as they coincide.
        
        Parameters
        ----------
        dual
            The dual model.
        """
        dual._solve_via_transpose(self)
        dual.stability = self.stability
        dual.continuity = self.continuity
        
class PrimalDualGalerkinFOM(GalerkinFOM[Mu], PrimalDualFOM[Mu]):
    r"""Primal-dual full-order Galerkin model given by a parametric linear system of equations.
    
    For the primal model, see `GalerkinFOM`. The dual model is given by :math:`B_{\text{dual}}(\mu) = B(\mu)^T`, :math:`f_{\text{dual}}(\mu) = -l(\mu)` and :math:`l_{\text{dual}}(\mu) = -f(\mu)` and :math:`U_{\text{dual}} = U`.
    
    As a important note, the stability and continuity constant of the primal and dual model coincide.
    """
    
    dual: GalerkinFOM[Mu]
    r"""Dual model."""
    
    def __init__(self,
                 B: AffineLinear[Mu, Matrix] | Matrix | ParametricGalerkinOperator[Mu],
                 f: AffineLinear[Mu, Vector] | Vector,
                 U: InnerProduct[Mu] = None,
                 l: AffineLinear[Mu, Vector] | Vector | None = None,
                 coercive: bool | None = None,
                 symmetric: bool | None = None,
                 stability:  Callable[[Mu, ParametricGalerkinOperator[Mu]], float] | float | str = None,
                 continuity: Callable[[Mu, ParametricGalerkinOperator[Mu]], float] | float | str = None,
                 solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector] = None,
                 primal_supremizer: Callable[[Vector, ParametricGalerkinOperator[Mu]], ParametricLinear[Mu, Vector] | AffineLinear[Mu, Vector]] = None,
                 dual_supremizer: Callable[[Vector, ParametricGalerkinOperator[Mu]], ParametricLinear[Mu, Vector] | AffineLinear[Mu, Vector]] = None):
        r"""

        Parameters
        ----------
        B,f,U,l
            See `GalerkinFOM`. The output functional ``l`` is required, as it defines the right-hand side of the dual model.
        stability
            Optional, stability constant used for primal and dual model (as they coincide). See also `GalerkinFOM`.
        continuity
            Optional, continuity constant used for primal and dual model (as they coincide). See also `GalerkinFOM`.
        solver
            Optional, solver for the primal model, see `GalerkinFOM`. The dual model solves the transposed systems with it.
        primal_supremizer
            Optional, supremizer function for the primal model. See also `GalerkinFOM`.
        dual_supremizer
            Optional, supremizer function for the dual model. See also `GalerkinFOM`.
        coercive, symmetric
            Optional, used for primal and dual model (:math:`B(\mu)^T` shares symmetry and coercivity with :math:`B(\mu)`). See `GalerkinFOM`.
        """
        
        if l is None:
            raise ValueError("Primal-dual models require an output functional l, as it defines the right-hand side of the dual model.")
        
        GalerkinFOM.__init__(self, B, f, U, l, coercive, symmetric, stability, continuity, solver, primal_supremizer)
        _PrimalDualModel.__init__(self, supremizer=dual_supremizer)
    
    @override
    def _make_dual(self, supremizer: Callable[[Vector, ParametricGalerkinOperator[Mu]], ParametricLinear[Mu, Vector] | AffineLinear[Mu, Vector]] | None) -> GalerkinFOM[Mu]:
        # use the attributes of self, since B might have been given as ParametricGalerkinOperator
        return GalerkinFOM(self.B.T, -self.l, self.U, -self.f, supremizer=supremizer, **self._flags())