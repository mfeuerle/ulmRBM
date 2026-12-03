"""
Reduced-Order Model (ROM) classes.

Reduced-Order Models
--------------------
.. autosummary::
    :toctree: generated/
    
    ROM
    GalerkinROM
    PrimalDualROM
    PrimalDualGalerkinROM
    
Time-Stepping Reduced-Order Models
----------------------------------
.. autosummary::
    :toctree: generated/
    
    StationaryTimeSteppingGalerkinROM

Constant Estimators
-------------------

Rules of thumb for choosing an estimator:

- `ExactStability`, `ExactContinuity`, `ExactOutput`: the exact constants. Not online-efficient (unless the constants are known analytically), mainly a reference.
- `ThetaStability`, `ThetaContinuity`: the cheapest bounds, but only for coercive Galerkin operators with positive coefficients :math:`\theta_q(\mu)` and positive semi-definite affine terms.
- `SCMStability`, `SCMContinuity`: coercive Galerkin operators in general. For inf-sup constants, the classical SCM works with :math:`Q(Q+1)/2` affine terms and is mostly only practical for few terms.
- `NaturalNormSCMStability`: inf-sup constants of Petrov-Galerkin and of non-coercive (or symmetric) Galerkin operators.
- If only the output error is of interest: `NaturalNormSCMOutput` (no stability constant needed, independent of the trial space norm), `StabilityOutput` with any of the stability estimators above, or a primal-dual model (`PrimalDualROM`, `PrimalDualGalerkinROM`) with an additional dual reduced basis.

Interface
~~~~~~~~~
.. autosummary::
    :toctree: generated/
     
    ConstantEstimator
    StabilityEstimator
    ContinuityEstimator
    EfficientConstantEstimator
    OutputConstantEstimator
    
Algorithms
~~~~~~~~~~
Setting up any `EfficientConstantEstimator`

.. autosummary::
    :toctree: generated/
    
    greedy_constant_estimator

     
Exact Estimators
~~~~~~~~~~~~~~~~
In general not online-efficient but useful as reference, or if the exact constants of the `ParametricOperator` can be evaluated fast via custom functions (e.g. if the constants are known analytically).

.. autosummary::
    :toctree: generated/
    
    ExactStability
    ExactContinuity
    
Min/Max-Theta Estimators
~~~~~~~~~~~~~~~~~~~~~~~~
Online-efficient estimators, under additional assumptions on the system matrices.

.. autosummary::
    :toctree: generated/
    
    ThetaStability
    ThetaContinuity
    
Successive Constraint Method (SCM)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Online-efficient estimators.

.. autosummary::
    :toctree: generated/
    
    SCMStability
    SCMContinuity

Natural-Norm SCM
~~~~~~~~~~~~~~~~
Online-efficient estimators based on local natural norms around anchor parameters, which can share one `NaturalNormSCM`.

.. autosummary::
    :toctree: generated/
    
    NaturalNormSCM
    NaturalNormSCMStability
    NaturalNormSCMOutput

Output Estimators
~~~~~~~~~~~~~~~~~
Estimators for the residual-to-output constant used by `ROM.output_error_bound`, see also `NaturalNormSCMOutput`.

.. autosummary::
    :toctree: generated/
    
    ExactOutput
    StabilityOutput
"""

from ._constants import *
from ._models import *
from ._timestepping import *

_submodules = [
]

import importlib as _importlib
for _submodule in _submodules:
    _importlib.import_module(f".{_submodule}", __package__)

__all__ = [s for s in dir() if not s.startswith('_')]
