r"""
Error estimators for reduced-order models, and the estimators of constants and bounds they are based on.

Error Estimators
----------------
A-posteriori bounds of the error between a reduced-order model and its full-order model. An estimator is passed to the constructor of the model and linked to it, see `ROM`; the model provides the bounds by `ROM.error_bound` and `ROM.output_error_bound`.

Interface
~~~~~~~~~
.. autosummary::
    :toctree: generated/
    
    ErrorEstimator
    TwoSidedErrorEstimator
    StateEstimator
    OutputEstimator
    PrimalDualOutputEstimator
    TimeSteppingStateEstimator

State Estimators
~~~~~~~~~~~~~~~~
Bounds of the state error :math:`\|u(\mu) - U_N u_N(\mu)\|_U`.

.. autosummary::
    :toctree: generated/
    
    ResidualStateEstimator

Output Estimators
~~~~~~~~~~~~~~~~~
Bounds of the output error :math:`|s(\mu) - s_N(\mu)|`.

.. autosummary::
    :toctree: generated/
    
    ResidualOutputEstimator
    OrthogonalResidualOutputEstimator

Primal-Dual Output Estimators
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Bounds of the error of the primal-dual output of `PrimalDualROM` and `PrimalDualGalerkinROM`.

.. autosummary::
    :toctree: generated/
    
    PrimalDualResidualOutputEstimator

Time-Stepping State Estimators
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Bounds of the state errors at all time points of `StationaryTimeSteppingGalerkinROM`.

.. autosummary::
    :toctree: generated/
    
    TimeSteppingResidualStateEstimator

Rules of Thumb
~~~~~~~~~~~~~~
- State error: `ResidualStateEstimator`. Its lower bound (and the relative lower bound) requires an additional continuity estimator.
- Output error: `ResidualOutputEstimator` is cheap, but the bound only decays like the residual. `OrthogonalResidualOutputEstimator` is never worse and decays faster if the test basis also approximates the dual solution :math:`B(\mu)^{-*} l(\mu)`, but is more expensive for a parameter-dependent test basis. For accurate output bounds, use a primal-dual model with `PrimalDualResidualOutputEstimator`, whose bound decays like the product of primal and dual residual, at the cost of an additional dual reduced basis.

Building Blocks of Error Estimators
-----------------------------------
The error estimators are based on

- **stability estimators**: lower bounds of the stability constant, for `ResidualStateEstimator`, `StabilityDualError` and (of the implicit operator) `TimeSteppingResidualStateEstimator`,
- **continuity estimators**: upper bounds of the continuity constant, for the lower bound of `ResidualStateEstimator` and (of the explicit operator) `TimeSteppingResidualStateEstimator`,
- **dual error estimators**: upper bounds of :math:`\|B(\mu)^{-*} l(\mu) - W v\|_V`, for `ResidualOutputEstimator`, `OrthogonalResidualOutputEstimator` and `PrimalDualResidualOutputEstimator`.

Estimators of constants can be shared by several error estimators, e.g. by the state and the output estimator, and are then enriched only once.

Interface
~~~~~~~~~
.. autosummary::
    :toctree: generated/
     
    ConstantEstimator
    TwoSidedConstantEstimator
    StabilityEstimator
    ContinuityEstimator
    DualErrorEstimator

Stability Estimators
~~~~~~~~~~~~~~~~~~~~
.. autosummary::
    :toctree: generated/
    
    ExactStability
    MinThetaStability
    SCMStability

Rules of thumb:

- `ExactStability`: not online-efficient (unless the constant is known analytically), mainly a reference.
- `MinThetaStability`: the cheapest bound, but only for coercive Galerkin operators with positive coefficients :math:`\theta_q(\mu)` and positive semi-definite affine terms.
- `SCMStability`: coercive Galerkin operators in general. For inf-sup constants, the classical SCM works with :math:`Q(Q+1)/2` affine terms and is mostly only practical for few terms.

Continuity Estimators
~~~~~~~~~~~~~~~~~~~~~
.. autosummary::
    :toctree: generated/
    
    ExactContinuity
    MaxThetaContinuity
    SCMContinuity

Rules of thumb: as for the stability estimators.

Dual Error Estimators
~~~~~~~~~~~~~~~~~~~~~
.. autosummary::
    :toctree: generated/
    
    StabilityDualError
    ExactDualError

Rules of thumb:

- `StabilityDualError`: online-efficient for a parameter-independent trial space inner product, as sharp as the stability estimator it is based on.
- `ExactDualError`: the exact value with a full-order solve in each evaluation, mainly a reference.

Algorithms
~~~~~~~~~~
Setting up any `TwoSidedConstantEstimator`.

.. autosummary::
    :toctree: generated/
    
    greedy_constant_estimator
"""

from ._interface import *
from ._residual import *
from ._dual_errors import *
from ._constants import *

__all__ = [s for s in dir() if not s.startswith('_')]
