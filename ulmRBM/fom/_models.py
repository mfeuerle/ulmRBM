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

from collections.abc import Callable
from typing import override

from ulmRBM.core import (
    NO_MU, Mu, Matrix, ParametricLinear, Vector
)
from ulmRBM.solver import Solver, IterativeSolver, wrap_solver
from ulmRBM.affine import AffineLinear, wrap_affinelinear
from ulmRBM.products import InnerProduct

from ._operators import ParametricOperator, ParametricGalerkinOperator
    
    
class _Model(ParametricOperator[Mu]):
    r"""Internal base class for models given by a parametric linear system of equations.
    
    Extends `ParametricOperator` by adding a right-hand side and an optional output of interest functional, thus representing a parametric linear system of the form
    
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

    f: AffineLinear[Mu, Vector]
    r"""Affine decomposition of the right-hand side :math:`f(\mu) = \sum_{q=1}^{Q_f} \theta_q^f(\mu) f_q`."""
    
    l: AffineLinear[Mu, Vector] | None
    r"""Affine decomposition of the output(s) of interest functional :math:`l(\mu) = \sum_{q=1}^{Q_l} \theta_q^l(\mu) l_q`. Might be ``None``, if no output of interest is given."""
    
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
    
    
    def __init__(self, f: AffineLinear[Mu, Vector] | Vector, l: AffineLinear[Mu, Vector] | Vector | None = None, solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector] | None = None):
        r"""This class is not designed to be instantiated directly.
        
        Call this constructor only from child classes that also call the constructor of `ParametricOperator` prior to this constructor.
        
        Parameters
        ----------
        f
            Affine decomposition of the right-hand side.
        l
            Optional, affine decomposition of the output(s) of interest functional.
        solver
            Optional, solver for the linear system. Defaults to `IterativeSolver`.
        """
        if self.B.shape[0] != f.shape[0]:
            raise ValueError("B and f must have compatible dimensions.")
        if l is not None and l.shape[0] != self.U.shape[0]:
            raise ValueError("l and U must have compatible dimensions.")
        
        if solver is None: solver = IterativeSolver()
    
        self.f = wrap_affinelinear(f).compress()
        self.l = wrap_affinelinear(l).compress() if l is not None else None
        self.solver = solver
    
    def solve(self, mu: Mu, u0=None) -> Vector:
        r"""
        Solve the parametric system :math:`B(\mu) u = f(\mu)` for the given parameter value.
        
        Parameters
        ----------
        mu
            Parameter value at which to solve the system.
        u0
            Optional, initial guess for iterative solvers.
        
        Returns
        -------
        State vector :math:`u(\mu) \in \mathbb{R}^n`.
        """
        return self._solver(self.B(mu), self.f(mu), u0)
    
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
            Optional, solver for the linear system (also used for the stability and continuity constants, see `ParametricOperator`). Defaults to `IterativeSolver`, or to the solver of ``B`` if ``B`` is a `ParametricOperator`.
        supremizer
            Optional, see `ParametricOperator`.
        """
        
        if isinstance(B, ParametricOperator):
            U = U if U is not None else B.U
            V = V if V is not None else B.V
            stability  = stability if stability   is not None else B._stability_method
            continuity = continuity if continuity is not None else B._continuity_method
            supremizer = supremizer if supremizer is not None else B._supremizer_func
            solver = solver if solver is not None else B.solver
            B = B.B
        elif U is None or V is None:
            raise ValueError("Inner products U and V must be provided when B is not a ParametricOperator.")
        
        ParametricOperator.__init__(self, B, U, V, stability, continuity, supremizer)
        _Model.__init__(self, f, l, solver)
        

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
            Optional, solver for the linear system (also used for the stability and continuity constants, see `ParametricOperator`). Defaults to `IterativeSolver`, or to the solver of ``B`` if ``B`` is a `ParametricOperator`.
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
            solver = solver if solver is not None else B.solver
            coercive   = coercive   if coercive   is not None else B.coercive
            symmetric  = symmetric  if symmetric  is not None else B.symmetric
            B = B.B
        elif U is None:
            raise ValueError("Inner product U must be provided when B is not a ParametricOperator.")
        
        ParametricGalerkinOperator.__init__(self, B, U, coercive=bool(coercive), symmetric=symmetric, stability=stability,
                                            continuity=continuity, supremizer=supremizer)
        _Model.__init__(self, f, l, solver)
        
        
        
        
class _PrimalDualModel(_Model[Mu]):
    r"""Internal base class for primal-dual models given by a parametric linear system of equations.
    
    The primal model is as in `_Model`, while the corresponding dual model is given by :math:`B_{\text{dual}}(\mu) = B(\mu)^T`, :math:`f_{\text{dual}}(\mu) = -l(\mu)` and :math:`l_{\text{dual}}(\mu) = -f(\mu)`, :math:`U_{\text{dual}} = V` and :math:`V_{\text{dual}} = U`.
    
    As a important note, the stability and continuity constant of the primal and dual model coincide.
    """
    
    dual: _Model[Mu]
    r"""Dual model."""
    
    def __init__(self, dual: _Model[Mu]):
        r"""This class is not designed to be instantiated directly.
        
        Call this constructor only from child classes that setup ``self`` and ``dual``. This constructor only establishes the link between the primal and dual model and copies the stability and continuity constants from the primal to the dual model as they coincide.
        
        Parameters
        ----------
        dual
            Dual model.
        """
        self.dual = dual
        self.dual.stability = self.stability
        self.dual.continuity = self.continuity
        
class PrimalDualFOM(FOM[Mu], _PrimalDualModel[Mu]):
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
                 solver: list[Solver | Callable[[Matrix, Vector, Vector|None], Vector]] | Solver | Callable[[Matrix, Vector, Vector|None], Vector] = [None, None],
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
            List of two solvers for the primal and dual model, respectively. Alternatively, a single solver which is used for both models. See also `FOM`.
        primal_supremizer
            Optional, supremizer function for the primal model. See also `FOM`.
        dual_supremizer
            Optional, supremizer function for the dual model. See also `FOM`.
        """
        
        if l is None:
            raise ValueError("Primal-dual models require an output functional l, as it defines the right-hand side of the dual model.")
        
        try:
            solver = list(solver)
        except TypeError:
            solver = [solver, solver]
            
        if len(solver) != 2:
            raise ValueError("Solver must be a list of two solvers for primal and dual.")
            
        super().__init__(B, f, U, V, l, stability, continuity, solver[0], primal_supremizer)
        # use the attributes of self, since B might have been given as ParametricOperator
        dual = FOM(self.B.T, -self.l, self.V, self.U, -self.f, solver=solver[1], supremizer=dual_supremizer)
        _PrimalDualModel.__init__(self, dual)
        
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
                 solver: list[Solver | Callable[[Matrix, Vector, Vector|None], Vector]] | Solver | Callable[[Matrix, Vector, Vector|None], Vector] = [None, None],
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
            List of two solvers for the primal and dual model, respectively. Alternatively, a single solver which is used for both models. See also `GalerkinFOM`.
        primal_supremizer
            Optional, supremizer function for the primal model. See also `GalerkinFOM`.
        dual_supremizer
            Optional, supremizer function for the dual model. See also `GalerkinFOM`.
        coercive, symmetric
            Optional, used for primal and dual model (:math:`B(\mu)^T` shares symmetry and coercivity with :math:`B(\mu)`). See `GalerkinFOM`.
        """
        
        if l is None:
            raise ValueError("Primal-dual models require an output functional l, as it defines the right-hand side of the dual model.")
        
        try:
            solver = list(solver)
        except TypeError:
            solver = [solver, solver]
            
        if len(solver) != 2:
            raise ValueError("Solver must be a list of two solvers for primal and dual.")
            
        GalerkinFOM.__init__(self, B, f, U, l, coercive, symmetric, stability, continuity, solver[0], primal_supremizer)
        # use the attributes of self, since B might have been given as ParametricGalerkinOperator
        dual = GalerkinFOM(self.B.T, -self.l, self.U, -self.f, solver=solver[1], supremizer=dual_supremizer, **self._flags())
        _PrimalDualModel.__init__(self, dual)