"""
Reduced-order models obtained by (Petrov-)Galerkin projection of full-order models.
"""

from __future__ import annotations

__all__ = [
    'ROM',
    'GalerkinROM',
    'PrimalDualROM',
    'PrimalDualGalerkinROM',
]

from collections.abc import Callable

import numpy as np
from warnings import warn

from ulmRBM.core import Mu, Matrix, Vector
from ulmRBM.solver import Solver, DirectSolver
from ulmRBM.fom import FOM, GalerkinFOM, PrimalDualFOM, PrimalDualGalerkinFOM
from ulmRBM.products import InnerProduct, EuclideanInnerProduct, orthonormalize
from ulmRBM.affine import AffineLinear, wrap_affinelinear

from ._constants import ConstantEstimator, StabilityEstimator, ContinuityEstimator, OutputConstantEstimator
from ._residuals import _NormEvaluator, _AffineNormEvaluator, _FullNormEvaluator

class _MissingEstimator:
    r"""Placeholder for an estimator that was not given to a reduced-order model: any use raises a ``ValueError``, and it is ``False`` in boolean context."""
    
    def __init__(self, name: str):
        self._name = name
    
    def __getattr__(self, attr: str):
        raise ValueError(f"No {self._name} estimator was given to the reduced-order model.")
    
    def __call__(self, *args, **kwargs):
        self.__getattr__('__call__')
    
    def __bool__(self) -> bool:
        return False
    
    def __repr__(self):
        return f"<missing {self._name} estimator>"


def _update_estimators(mu: Mu, estimators: list[ConstantEstimator]):
    r"""Update the targets of the given estimators once each (by identity)."""
    targets = {}
    for estimator in estimators:
        for target in estimator._update_targets():
            targets.setdefault(id(target), target)
    for target in targets.values():
        target.update(mu)


def _primal_dual_pair(value, message: str) -> list:
    r"""Return ``[primal, dual]`` for a list of two values, otherwise use the single ``value`` for both."""
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(message)
        return list(value)
    return [value, value]


class ROM(FOM[Mu]):
    r"""
    Reduced-order model given by a Petrov-Galerkin projection of a full-order model.
    
    Constructs a reduced-order model by projecting the full-order model onto
    low-dimensional trial and test spaces :math:`U_N` and :math:`V_N` spanned by basis matrices. The reduced
    system has the form:
    
    .. math::
        B_N(\mu) u_N = f_N(\mu)
        
    with an optional output of interest functional
    
    .. math::
        s_N(\mu) = l_N(\mu) u_N,
    
    where :math:`B_N(\mu) = V_N^T(\mu) B(\mu) U_N`, :math:`f_N(\mu) = V_N^T(\mu) f(\mu)`
    and :math:`l_N(\mu) = l(\mu) U_N`,
    with :math:`U_N \in \mathbb{R}^{n \times N}` the reduced trial basis and
    :math:`V_N(\mu) \in \mathbb{R}^{m \times M}` the reduced test basis with affine parameter dependence.
    Then, :math:`u_N \in \mathbb{R}^N` is the reduced solution vector and :math:`U_N u_N \in \mathbb{R}^n`
    the corresponding approximation of the full-order solution, while :math:`s_N(\mu)\in\mathbb{R}^p` 
    are the output(s) of interest of the reduced solution. 
    
    The reduced test space basis :math:`V_N(\mu)` is defined implicitly by a trial-to-test operator :math:`T(\mu)`, i.e. :math:`V_N(\mu) = T(\mu) U_N`. If the test space inner product is parameter independent, the default trial-to-test operator is given by the supremizing operator of the full-order model which will always lead to a stable reduced-order model.
    """
    
    fom: FOM[Mu] | GalerkinFOM[Mu]
    """Underlying full-order model."""
    U_basis: Vector | None
    """:math:`(n,N)` trial space basis matrix, where :math:`N` is the dimension of the reduced trial space."""
    V_basis: AffineLinear[Mu, Vector] | None
    """:math:`(m,M)` test space basis matrix, where :math:`M` is the dimension of the reduced test space."""
    
    _U_basis: Vector | None = None
    _V_basis: AffineLinear[Mu, Vector] | None = None
    _B: AffineLinear[Mu, Matrix] | None = None
    _f: AffineLinear[Mu, Vector] | None = None
    _l: AffineLinear[Mu, Matrix] | None = None
    
    _stability_estimator: StabilityEstimator[Mu] | _MissingEstimator
    r"""Estimator :math:`\beta_{\text{LB}}(\mu)` for the FOM stability constant, required for error estimation."""
    _continuity_estimator: ContinuityEstimator[Mu] | _MissingEstimator
    r"""Estimator :math:`\gamma_{\text{UB}}(\mu)` for the FOM continuity constant."""
    _output_estimator: OutputConstantEstimator[Mu] | _MissingEstimator
    r"""Estimator :math:`c_{l,\text{UB}}(\mu)` for the FOM residual-to-output constant, required for output error estimation."""
    _residual_norm: _NormEvaluator[Mu]
    r"""Evaluator for the dual norm of the residual, required for error estimation."""
    
    _trial2test: Callable[[Vector], AffineLinear[Mu, Vector]] | None = None
    r"""Internal storage if a custom trial2test function is provided."""
    
    _need_assemble_B: bool = False
    r"""Flag to indicate whether the reduced system matrices needs to be reassembled."""
    _need_assemble_f: bool = False
    r"""Flag to indicate whether the reduced right-hand side needs to be reassembled."""
    _need_assemble_l: bool = False
    r"""Flag to indicate whether the reduced output functional needs to be reassembled."""
    
    @property
    def B(self) -> AffineLinear[Mu, Matrix]:
        self._assemble_B()
        return self._B
        
    @property
    def f(self) -> AffineLinear[Mu, Vector]:
        self._assemble_f()
        return self._f
        
    @property
    def l(self) -> AffineLinear[Mu, Matrix] | None:
        self._assemble_l()
        return self._l

    @property
    def U_basis(self) -> Vector:
        return self._U_basis
    @U_basis.setter
    def U_basis(self, value: Vector):
        self._set_U_basis(value)
        self._residual_norm.reset_basis()
        self._residual_norm.add_basis(value)
        
    def _set_U_basis(self, value: Vector):
        self._mark_for_assembly(U=True)
        self._U_basis = value
        self.U = self.fom.U.restrict(self._U_basis)
        
    @property
    def V_basis(self) -> AffineLinear[Mu, Vector]:
        return self._V_basis
    @V_basis.setter
    def V_basis(self, value: AffineLinear[Mu, Vector]):
        self._mark_for_assembly(V=True)
        self._V_basis = wrap_affinelinear(value)
        self.V = self.fom.V.restrict(self._V_basis)
        
    @property
    def shape(self):
        return (0 if self.V_basis is None else self.V_basis.shape[1],
                0 if self.U_basis is None else self.U_basis.shape[1],
                self.fom.shape[2])

    
    def __init__(self, 
                 fom: FOM[Mu] | GalerkinFOM[Mu],
                 stability: StabilityEstimator[Mu] | None = None,
                 continuity: ContinuityEstimator[Mu] | None = None,
                 output: OutputConstantEstimator[Mu] | None = None,
                 trial2test: Callable[[Vector], AffineLinear[Mu, Vector]] = None,
                 solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector] = None,
                 residual: None | str = None):
        r"""
        Args:
            fom:
                Full-order model to reduce.
            stability:
                Estimator for the FOM stability constant. Required for the error bounds ``aub``, ``rub`` and ``rlb``, see `error_bound` and `error_bounds`.
            continuity:
                Estimator for the FOM continuity constant. Required for the error bounds ``alb``, ``rub`` and ``rlb``, see `error_bounds`.
            output:
                Estimator for the FOM residual-to-output constant, e.g. `StabilityOutput` or `ExactOutput`. Required for `output_error_bound`. A `StabilityOutput` without own stability estimator uses ``stability``.
            trial2test:
                Trial-to-Test operator :math:`T(\mu)` to define the test space basis via :math:`V_N(\mu) = T(\mu) U_N`. If ``None`` and the test space inner product of ``fom`` is parameter independent, defaults to the supremizing operator of the full-order model (which always yields a well-posed reduced model), otherwise the user has to provide a custom operator.
            solver:
                Solver for the reduced linear system. Defaults to `DirectSolver`.
            residual: 
                Method to evaluate the residual; takes values ``'affine'`` or ``'full'``.
                Required for residual-based error bounds, see `error_bound` and `error_bounds`. The option ``'affine'`` is only applicable if the test space inner product is parameter independent. This method exploits the affine structure of the problem and thus is online-efficent. The option ``'full'`` is a fall back that delegates all calculations to the full-order model and is thus not online-efficient. If ``None``, defaults to ``'affine'`` if possible, otherwise ``'full'``.
        
        All estimators are optional. Requesting an error bound whose estimator is missing raises a ``ValueError``.
        """
        
        if trial2test is None: trial2test = fom.supremizer
        if solver is None: solver = DirectSolver()
        
        if residual is None:
            if fom.V.is_parametric:
                warn("An affine decomposition of the residual is not possible for FOMs with parameter-dependent test space inner product. Thus, the error bounds can not be evaluated online efficient.", UserWarning)
                residual = 'full'
            else:
                residual = 'affine'
        
        for name, estimator in [('stability', stability), ('continuity', continuity), ('output', output)]:
            if estimator is not None and estimator.B is not fom:
                raise ValueError(f"The fom of the {name} estimator does not match the fom of the reduced order model.")
        if output is not None:
            output._bind_stability(stability)
        
        self.fom = fom
        self._stability_estimator  = stability  if stability  is not None else _MissingEstimator('stability')
        self._continuity_estimator = continuity if continuity is not None else _MissingEstimator('continuity')
        self._output_estimator     = output     if output     is not None else _MissingEstimator('output')
        self._solver = solver
        self._trial2test = trial2test
            
        if residual == 'affine':
            self._residual_norm = _AffineNormEvaluator(fom.V.dual, fom.f, fom.B)
        elif residual == 'full':
            self._residual_norm = _FullNormEvaluator(fom.V.dual, fom.f, fom.B)
        else:
            raise ValueError("Invalid option for 'residual'. Must be either 'affine' or 'full' or None.")
        
    def update_estimators(self, mu: Mu, stability: bool = False, continuity: bool = False, output: bool = False):
        r"""
        Update the selected estimators with the offline sample :math:`\mu`, see `ConstantEstimator.update`.
        
        Estimators shared between the selected ones (e.g. the stability estimator of a `StabilityOutput`) are updated only once. Non-selected estimators sharing data with selected ones are thus enriched as well.
        
        Args:
            mu:
                Parameter value :math:`\mu`.
            stability:
                If ``True``, update the stability estimator.
            continuity:
                If ``True``, update the continuity estimator.
            output:
                If ``True``, update the output estimator.
        """
        _update_estimators(mu, [estimator for estimator, selected in [(self._stability_estimator, stability),
                                                                        (self._continuity_estimator, continuity),
                                                                        (self._output_estimator, output)] if selected])
    

    def _mark_for_assembly(self, U: bool = False, V: bool = False):
        r"""Mark components of the reduced-order model for (re)assembly.
        
        Args:
            U:
                If ``True``, makrs every component that depends on the trial space basis for reassembly.
            V:
                If ``True``, makrs every component that depends on the test space basis for reassembly.
        """
        if U:
            self._need_assemble_B = True
            self._need_assemble_l = True
        if V:
            self._need_assemble_B = True
            self._need_assemble_f = True
            
    def _assemble_B(self):
        r"""Assemble the reduced system matrix :math:`B_N(\mu) = V_N^T(\mu) B(\mu) U_N`."""
        if self._need_assemble_B:
            self._need_assemble_B = False
            if self.V_basis is not None and self.U_basis is not None:
                self._B = self.V_basis.T @ self.fom.B @ self.U_basis
            else:
                self._B = None
    
    def _assemble_f(self):
        r"""Assemble the reduced right-hand side vector :math:`f_N(\mu) = V_N^T(\mu) f(\mu)`."""
        if self._need_assemble_f:
            self._need_assemble_f = False
            if self.V_basis is not None:
                self._f = self.V_basis.T @ self.fom.f
            else:
                self._f = None
                
    def _assemble_l(self):
        r"""Assemble the reduced output functional :math:`l_N(\mu) = l(\mu) U_N`."""
        if self._need_assemble_l:
            self._need_assemble_l = False
            if self.U_basis is not None and self.fom.l is not None:
                self._l = self.fom.l @ self.U_basis
            else:
                self._l = None
        
    def assemble(self):
        r"""Assemble the reduced-order model.
        
        After calling this methid, the reduced-order model is setup for the online phase.
        """
        self._assemble_B()
        self._assemble_f()
        self._assemble_l()
        self._residual_norm.assemble()
        
        
    def add_basis(self, basis: Vector):
        r"""Add new trial basis vectors and update the test basis via trial-2-test relation.
        
        Args:
            basis:
                New trial basis vectors :math:`(n, k)` to append.        
        """
        self._add_basis_U(basis)
        self._add_basis_V(self._trial2test(basis))
    
    def _add_basis_U(self, basis: Vector):
        if basis.ndim == 1: basis = basis.reshape(-1,1)
        if basis.shape[0] != self.fom.U.shape[0]:
            raise ValueError("Basis vector has incompatible dimension.")
        if self.U_basis is None:
            self._set_U_basis(basis)
        else:
            self._set_U_basis(np.hstack([self.U_basis, basis]))
        self._residual_norm.add_basis(basis)
        
    def _add_basis_V(self, basis: AffineLinear[Mu, Vector] | Vector):
        basis = wrap_affinelinear(basis)
        if len(basis.shape) == 1: 
            basis = basis.apply2data(lambda dq: dq.reshape(-1,1))
        if basis.shape[0] != self.fom.V.shape[0]:
            raise ValueError("Basis vector has incompatible dimension.")
        if self.V_basis is None:
            V_basis = basis
        else:
            if len(self.V_basis) != len(basis):
                raise ValueError("Cannot add basis with different number of affine terms.")
            V_basis = AffineLinear()
            for ((theta, V_old), V_new) in zip(self.V_basis, basis.data):
                V_basis += [(theta, np.hstack([V_old, V_new]))]
        self.V_basis = V_basis
        
    
    def orthonormalize(self, U: InnerProduct[Mu] | Matrix | None = None):
        """
        Orthonormalize the trial space basis with respect to a specified inner product.
        
        Performs orthonormalization using a parameter-independent
        inner product. This improves numerical stability and ensures well-conditioned
        reduced system matrices.
        
        Args:
            U:
                Parameter-independent inner product for trial space orthonormalization.
                If ``None`` and :attr:`fom.U` is parameter-independent, uses :attr:`fom.U`.
                Otherwise uses Euclidean inner product.
        """
        Q = self._orthonormalize_U(U)
        self.V_basis = self.V_basis @ Q
        
    def _orthonormalize_U(self, U: InnerProduct[Mu] | Matrix | None) -> np.ndarray: 
        if U is None: 
            if self.fom.U.is_parametric:
                U = EuclideanInnerProduct(self.fom.U.shape[0])
            else:
                U = self.fom.U
                
        basis, Q = orthonormalize(self.U_basis, U)
        self._set_U_basis(basis)
        self._residual_norm.rotate_basis(Q)
        return Q
    
        
    def reconstruct(self, mu: Mu, u: Vector = None) -> Vector:
        r"""
        Reconstruct a full-order function from the reduced coefficients.
        
        Computes :math:`U_N u_N(\mu)` to obtain the full-order representation of the reduced solution :math:`u_N(\mu)`.
        
        Args:
            mu:
                Parameter value at which to reconstruct the solution.
            u:
                Optional reduced-order solution(s) :math:`(N,)` or :math:`(N,k)`. If ``None``, the reduced solution at :math:`\mu` is computed via :meth:`solve` and then reconstructed.
        
        Returns:
            :math:`(n,)` or :math:`(n,k)` reduced-order approximation of the full-order solution .
        """
        if u is None: u = self.solve(mu)
        return self.U_basis @ u
    
    
    def error(self, mu: Mu, u: Vector = None, u_fom: Vector = None, abs: bool = True, rel: bool = False) -> float:
        r"""
        Compute the true error between reduced and full-order solutions.
        
        Computes :math:`\|u(\mu) - U_N u_N(\mu)\|_U` where :math:`u(\mu)` is the
        full-order solution and :math:`U_N u_N(\mu)` is the reconstructed reduced solution.
        
        Args:
            mu:
                Parameter value at which to compute the error.
            u:
                Reduced-order solution vector :math:`(N,)`. If ``None``, computed via :meth:`solve`.
            u_fom:
                Full-order solution vector :math:`(n,)`. If ``None``, computed via :meth:`fom.solve`.
            abs:
                If ``True``, return the absolute error.
            rel:
                If ``True``, return the relative error :math:`\|u(\mu) - U_N u_N(\mu)\|_U / \|u(\mu)\|_U`.
        
        Returns:
            True error :math:`\|u(\mu) - U_N u_N(\mu)\|_U`, the relative error, or a tuple ``(abs, rel)`` of both, depending on the flags.
        """
        if not (abs or rel):
            raise ValueError("At least one of 'abs' or 'rel' must be True.")
        
        if u_fom is None: u_fom = self.fom.solve(mu)
        abs_err = self.fom.U.norm(mu, u_fom - self.reconstruct(mu, u))
        if rel:
            rel_err = abs_err / self.fom.U.norm(mu, u_fom)
            if abs: return abs_err, rel_err
            else: return rel_err
        else: return abs_err 
    
    def error_bound(self, mu: Mu, u: Vector = None) -> float:
        r"""Guaranteed a-posteriori upper bound of the absolute error.
        
        Just a shorthand for ``error_bounds(mu, u, aub=True)['aub']``, as this is the most common error quantity to evaluate, see `error_bounds` for details.
        """
        return self.error_bounds(mu, u, aub=True)['aub']
        
    def error_bounds(self, mu: Mu, u: Vector = None, aub: bool = False, rub: bool = False, alb: bool = False, rlb: bool = False) -> dict:
        r"""Guaranteed a-posteriori error bounds on the reduced solution.
        
        For :math:`\mu`, let :math:`u(\mu)` be the full-order solution, :math:`u_N(\mu)` the reduced solution and :math:`U_N u_N(\mu)` the reconstructed reduced solution. Further, let :math:`\sigma_{\text{LB}}(\mu)` and :math:`\gamma_{\text{UB}}(\mu)` be lower and upper bounds for the stability and continuity constants of the full-order model, respectively, and :math:`r(\mu) = f(\mu) - B(\mu) U_N u_N(\mu)` the residual.
        
        Then, the following absolute error bounds are available:
        
        .. math::
            \frac{\|r(\mu)\|_{V'}}{\gamma_{\text{UB}}(\mu)} \leq \|u(\mu) - U_N u_N(\mu)\|_U \leq \frac{\|r(\mu)\|_{V'}}{\sigma_{\text{LB}}(\mu)}
            
        And the following relative error bounds are available:
        
        .. math::
            \frac{\|r(\mu)\|_{V'}}{\gamma_{\text{UB}}(\mu)}\frac{\sigma_{\text{LB}}(\mu)}{\|f(\mu)\|_{V'}} \leq \frac{\|u(\mu) - U_N u_N(\mu)\|_U}{\|u(\mu)\|_U} \leq \frac{\|r(\mu)\|_{V'}}{\sigma_{\text{LB}}(\mu)}\frac{\gamma_{\text{UB}}(\mu)}{\|f(\mu)\|_{V'}}
        
        Args:
            mu:
                Parameter value at which to estimate the error.
            u:
                Reduced-order solution vector :math:`(N,)`. If ``None``, computed via :meth:`solve`.
            aub:
                If ``True``, compute the absolute upper bound (requires a stability estimator).
            rub:
                If ``True``, compute the relative upper bound (requires a stability and a continuity estimator).
            alb:
                If ``True``, compute the absolute lower bound (requires a continuity estimator).
            rlb:
                If ``True``, compute the relative lower bound (requires a stability and a continuity estimator).
        
        Returns:
            Dictionary containing the computed error bounds. The keys are 'aub', 'rub', 'alb' and 'rlb' for each requested bound.
            
        .. note::
            Due to the square-root effect, the bounds are only accurate up to ``sqrt(eps)`` where ``eps`` is the machine precision. Thus, for smaller errors, the lower bounds might be wrong and the upper bounds might be overestimated.
        """
            
        if aub or rub or rlb:
            beta_LB = self._stability_estimator.lower_bound(mu)
        if alb or rub or rlb:
            gamma_UB = self._continuity_estimator.upper_bound(mu)
            
        if rlb or rub:
            f = self._residual_norm(mu)
        
        if u is None: u = self.solve(mu)
        r = self._residual_norm(mu, u)
            
        err = dict()
        if aub: err['aub'] = r / beta_LB
        if alb: err['alb'] = r / gamma_UB
        if rub: err['rub'] = gamma_UB/beta_LB * r/f
        if rlb: err['rlb'] = beta_LB/gamma_UB * r/f
        return err

        
    def output_error(self, mu: Mu, u: Vector = None, u_fom: Vector = None) -> float:
        r"""Compute the true error in the output of interest.
        
        Computes :math:`|l(\mu) u(\mu) - l_N(\mu) u_N(\mu)|` where :math:`u(\mu)` is the
        full-order solution and :math:`u_N(\mu)` is the reduced output of interest.
        
        Args:
            mu:
                Parameter value at which to compute the error.
            u:
                Reduced-order solution vector :math:`(N,)`. If ``None``, computed via :meth:`solve`.
            u_fom:
                Full-order solution vector :math:`(n,)`. If ``None``, computed via :meth:`fom.solve`.
        
        Returns:
            True error in the output of interest.
        """
        return abs(self.fom.output(mu, u_fom) - self.output(mu, u))
    
    def output_error_bound(self, mu: Mu, u: Vector = None) -> float:
        r"""Guaranteed a-posteriori upper bound of the output error.
        
        Computes the error bound
        
        .. math::
            |l(\mu) u(\mu) - l_N(\mu) u_N(\mu)| \leq c_{l,\text{UB}}(\mu) \|r(\mu)\|_{V'}
            
        where :math:`r(\mu) = f(\mu) - B(\mu) U_N u_N(\mu)` is the residual and :math:`c_{l,\text{UB}}(\mu)` is an upper bound of the residual-to-output constant given by the output estimator, see `OutputConstantEstimator`. Requires an output estimator.
        
        .. note::
            For an better error bound, consider `PrimalDualROM` / `PrimalDualGalerkinROM`.
        
        Args:
            mu:
                Parameter value at which to compute the error bound.
            u:
                Reduced-order solution vector :math:`(N,)`. If ``None``, computed via :meth:`solve`.
                
        Returns:
            Guaranteed upper bound of the output error (per output).
        """
        c_l = self._output_estimator.upper_bound(mu)
        if u is None: u = self.solve(mu)
        return c_l * self._residual_norm(mu, u)


class GalerkinROM(GalerkinFOM[Mu], ROM[Mu]):
    r"""
    Reduced-order Galerkin model.
    
    A Galerkin reduced-order model is a special `ROM` for `GalerkinFOM`, where the trial space :math:`U` and test space :math:`V` are equal and thus also the reduced bases :math:`U_N` and :math:`V_N`, i.e. the trial-to-test operator of the reduced model is the identity.
    
    The flags ``coercive`` and ``symmetric`` are inherited from the FOM (the Galerkin projection preserves both). If the FOM is ``coercive``, all error bounds are coercivity-based, otherwise inf-sup based (see `ParametricGalerkinOperator`).
    """
    
    @property
    def V_basis(self) -> AffineLinear[Mu, Vector]:
        if self.U_basis is None: return None
        return wrap_affinelinear(self.U_basis)
    
    @property
    def coercive(self) -> bool:
        return self.fom.coercive
    
    @property
    def symmetric(self) -> bool:
        return self.fom.symmetric
    
    def __init__(self, 
                 fom: GalerkinFOM[Mu],
                 stability: StabilityEstimator[Mu] | None = None,
                 continuity: ContinuityEstimator[Mu] | None = None,
                 output: OutputConstantEstimator[Mu] | None = None,
                 solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector] = None,
                 residual: None | str = None):
        r"""
        Args:
            fom:
                Full-order model to reduce.
            stability:
                Estimator for the FOM stability constant. Required for the error bounds ``aub``, ``rub`` and ``rlb``, see `error_bound` and `error_bounds`.
            continuity:
                Estimator for the FOM continuity constant. Required for the error bounds ``alb``, ``rub`` and ``rlb``, see `error_bounds`.
            output:
                Estimator for the FOM residual-to-output constant. Required for `output_error_bound`, see `ROM`.
            solver:
                Solver for the reduced linear system. Defaults to :class:`DirectSolver`.
            residual: 'affine' or 'full' or None
                Method to evaluate the residual. Required for online-efficient residual-based error bounds, see `error_bound` and `error_bounds`. The option 'affine' is only applicable if the test space inner product is parameter independent. This method exploits the affine structure of the problem is thus online-efficent. The option 'full' is a fall back that delegates all calculations to the full-order model and is thus not online-efficient. If ``None``, defaults to 'affine' if the FOM test space inner product is parameter independent and to 'full' otherwise.
        """
        if not isinstance(fom, GalerkinFOM):
            raise ValueError("The FOM must be a GalerkinFOM for a GalerkinROM.")
        trial2test = lambda basis: wrap_affinelinear(basis)
        ROM.__init__(self, fom, stability, continuity, output, trial2test, solver, residual)
        
    def _mark_for_assembly(self, U = False, V = False):
        super()._mark_for_assembly(U, U)

    def add_basis(self, basis: AffineLinear[Mu, Vector] | Vector):
        self._add_basis_U(basis)
    
    def orthonormalize(self, U: InnerProduct[Mu] | Matrix | None = None):
        self._orthonormalize_U(U)        
        
class PrimalDualROM(ROM[Mu], PrimalDualFOM[Mu]):
    r"""Primal-dual reduced-order Petrov-Galerkin model given, see `ROM` and `PrimalDualFOM`.
    """
    
    dual: PrimalDualROM[Mu]
    """Dual model."""

    _B_mixed: AffineLinear[Mu, Matrix] | None = None
    _B_mixed_private: AffineLinear[Mu, Matrix] | None = None
    _need_assemble_B_mixed: bool = False
    r"""Flag to indicate whether the mixed operator needs to be reassembled."""

    @property
    def _B_mixed(self) -> AffineLinear[Mu, Matrix]:
        self._assemble_B_mixed()
        return self._B_mixed_private
    
    def __init__(self, 
                 fom: PrimalDualFOM[Mu],
                 stability: StabilityEstimator[Mu],
                 continuity: ContinuityEstimator[Mu] | None = None,
                 primal_trial2test: Callable[[Vector], AffineLinear[Mu, Vector]] = None,
                 dual_trial2test: Callable[[Vector], AffineLinear[Mu, Vector]] = None,
                 solver: list[Solver | Callable[[Matrix, Vector, Vector|None], Vector]] | Solver | Callable[[Matrix, Vector, Vector|None], Vector] = None,
                 residual: list[None | str] | None | str = None,
                 _dual: PrimalDualROM[Mu] = None):
        r"""
        Args:
            fom:
                Full-order model to reduce.
            stability:
                Estimator for the primal and dual full-order stability constant (they coincide). See `ROM` and `PrimalDualFOM` for details.
            continuity:
                Estimator for the primal and dual full-order continuity constant (they coincide). See `ROM` and `PrimalDualFOM` for details.
            primal_trial2test:
                Trial-to-Test operator for the primal model. See `ROM` and `PrimalDualFOM` for details.
            dual_trial2test:
                Trial-to-Test operator for the dual model. See `ROM` and `PrimalDualFOM` for details.
            solver:
                List of two solvers for the primal and dual model, respectively. Alternatively, a single solver which is used for both models. See also `ROM` and `PrimalDualFOM`.
            residual:
                List of two residual evaluation methods for the primal and dual model, respectively. Alternatively, a single method which is used for both models. See `ROM` and `PrimalDualFOM`.
        """
        
        solver   = _primal_dual_pair(solver,   "Solver must be a list of two solvers for primal and dual.")
        residual = _primal_dual_pair(residual, "Residual must be a list of two residual evaluation methods for primal and dual.")
        
        super().__init__(fom, stability, continuity, trial2test=primal_trial2test, solver=solver[0], residual=residual[0])
        
        if _dual is None:
            dual = PrimalDualROM(fom.dual, None, None, dual_trial2test, None, solver[1], residual[1], _dual=self)
            dual._stability_estimator  = self._stability_estimator
            dual._continuity_estimator = self._continuity_estimator
        else:
            dual = _dual
            
        self.dual = dual
        
        
    def _assemble_B_mixed(self):
        if self._need_assemble_B_mixed:
            self._need_assemble_B_mixed = False
            self.dual._need_assemble_B_mixed = False
            if self.dual.U_basis is not None and self.U_basis is not None:
                self._B_mixed_private = self.dual.U_basis.T @ self.fom.B @ self.U_basis
                self.dual._B_mixed_private = self._B_mixed_private.T
            else:
                self._B_mixed_private = None
                self.dual._B_mixed_private = None
                
    def _mark_for_assembly(self, U: bool = False, V: bool = False):
        super()._mark_for_assembly(U, V)
        if U: 
            self._need_assemble_B_mixed = True
            self.dual._need_assemble_B_mixed = True
        
    def assemble(self):
        super().assemble()
        super(PrimalDualROM, self.dual).assemble()
        self._assemble_B_mixed()

    def output(self: PrimalDualROM[Mu], mu: Mu, u: Vector | None = None, z: Vector | None = None) -> Vector:
        if self.l is None:
            raise ValueError("No output functional defined for this model.")
        if u is None: u = self.solve(mu)
        if z is None: z = self.dual.solve(mu)
        return (self.l(mu) @ u # Classical primal output
                + super(PrimalDualROM, self.dual).output(mu, z) + z.T @ self._B_mixed(mu) @ u) # Primal dual correction (primal residual evaluated at dual solution)
    
    def output_error_bound(self: PrimalDualROM[Mu], mu: Mu, u: Vector = None, z: Vector = None) -> float:
        if u is None: u = self.solve(mu)
        if z is None: z = self.dual.solve(mu)
        sigma = self._stability_estimator.lower_bound(mu)
        r_primal = self._residual_norm(mu, u)
        r_dual = self.dual._residual_norm(mu, z)
        return r_primal * r_dual / sigma
        
        
class PrimalDualGalerkinROM(GalerkinROM[Mu], PrimalDualROM[Mu]):
    r"""Primal-dual reduced-order Galerkin model given, see `GalerkinROM` and `PrimalDualGalerkinFOM`.
    """

    dual: PrimalDualGalerkinROM[Mu]
    """Dual model."""
    
    def __init__(self, 
                 fom: PrimalDualGalerkinFOM[Mu],
                 stability: StabilityEstimator[Mu],
                 continuity: ContinuityEstimator[Mu] | None = None,
                 solver: list[Solver | Callable[[Matrix, Vector, Vector|None], Vector]] | Solver | Callable[[Matrix, Vector, Vector|None], Vector] = None,
                 residual: list[None | str] | None | str = None,
                 _dual: PrimalDualGalerkinROM[Mu] = None):
        r"""
        Args:
            fom:
                Full-order model to reduce.
            stability:
                Estimator for the primal and dual full-order stability constant (they coincide). See `GalerkinROM` and `PrimalDualGalerkinFOM` for details.
            continuity:
                Estimator for the primal and dual full-order continuity constant (they coincide). See `GalerkinROM` and `PrimalDualGalerkinFOM` for details.
            solver:
                List of two solvers for the primal and dual model, respectively. Alternatively, a single solver which is used for both models. See also `GalerkinROM` and `PrimalDualGalerkinFOM`.
            residual:
                List of two residual evaluation methods for the primal and dual model, respectively. Alternatively, a single method which is used for both models. See `GalerkinROM` and `PrimalDualGalerkinFOM`.
        """
        
        solver   = _primal_dual_pair(solver,   "Solver must be a list of two solvers for primal and dual.")
        residual = _primal_dual_pair(residual, "Residual must be a list of two residual evaluation methods for primal and dual.")

        super().__init__(fom, stability, continuity, solver=solver[0], residual=residual[0])
        
        if _dual is None:
            dual = PrimalDualGalerkinROM(fom.dual, None, None, solver[1], residual[1], _dual=self)
            dual._stability_estimator  = self._stability_estimator
            dual._continuity_estimator = self._continuity_estimator
        else:
            dual = _dual
            
        self.dual = dual