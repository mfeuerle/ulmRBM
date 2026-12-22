r"""
Error estimators for reduced-order models, and the estimators of constants and bounds they are based on.

Error Estimators
----------------
A-posteriori bounds of the error between a reduced-order model and its full-order model. An estimator is passed to the constructor of the model and linked to it, see `ROM`; the model provides the bounds by `ROM.error_bound` and `ROM.output_error_bound`.

Common Interface
~~~~~~~~~~~~~~~~
All estimators, also the building blocks below, are evaluated by ``estimator(mu, ...)``; the arguments after :math:`\mu` are fixed by the family, e.g. the reduced solution of a `StateEstimator`. Each estimator has only the capabilities it needs:

- ``bounds(mu, ..., lower=..., upper=...)`` and ``error_bounds(mu, ..., abs=..., rel=...)``: guaranteed lower and upper bound and the bounds of the estimation error, for estimators with both bounds,
- ``indicator(mu)``: quality of the estimator, larger is worse,
- ``enrich(mu)``: improve the estimator by an offline sample.

`greedy_estimator` trains every estimator with ``indicator`` and ``enrich``. Estimators built from others, e.g. `ResidualOutputEstimator` from a `DualErrorEstimator`, take ``indicator`` and ``enrich`` from these.

Algorithms
~~~~~~~~~~~~~~~~
.. autosummary::
    :toctree: generated/
    
    greedy_estimator
    natural_norm_scm_greedy
    certified_natural_norm_scm_greedy
    joint_natural_norm_scm_greedy

`natural_norm_scm_greedy` and `certified_natural_norm_scm_greedy` implement Algorithms 1 and 2 of Chen (2016), the natural-norm SCM and its certified variant; `joint_natural_norm_scm_greedy` trains several estimators on one core.

Interface
~~~~~~~~~
.. autosummary::
    :toctree: generated/
    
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
    
**Rules of thumb:**

The `OrthogonalResidualOutputEstimator` is always sharper than the `ResidualOutputEstimator`, but might be a little slower. If possible, a `PrimalDualOutputEstimator` is recommended for an sharp output bound. Note, however, that this requires a dual reduced basis, which is more expensive to compute and store.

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

Building Blocks of Error Estimators
-----------------------------------
The error estimators are based on

- **stability estimators**: lower bounds of the stability constant, for `ResidualStateEstimator` and (of the implicit operator) `TimeSteppingResidualStateEstimator`,
- **continuity estimators**: upper bounds of the continuity constant, for the lower bound of `ResidualStateEstimator` and (of the explicit operator) `TimeSteppingResidualStateEstimator`,
- **dual error estimators**: upper bounds of :math:`\|B(\mu)^{-*} l(\mu) - W v\|_V`, for `ResidualOutputEstimator`, `OrthogonalResidualOutputEstimator` and `PrimalDualResidualOutputEstimator`.

Estimators of constants can be shared by several error estimators, e.g. by the state and the output estimator.

Interface
~~~~~~~~~
.. autosummary::
    :toctree: generated/
     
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
    NaturalNormSCMStability

**Rules of thumb:**

- `ExactStability`: not online-efficient (unless the constant is known analytically).
- `MinThetaStability`: the cheapest bound, but only for coercive Galerkin operators with positive coefficients :math:`\theta_q(\mu)` and positive semi-definite affine terms.
- `SCMStability`: coercive Galerkin operators in general. For inf-sup constants, the still applicable but with more computational effort.
- `NaturalNormSCMStability`: generally the sharpest online efficient bound, for general inf-sup stable problems. For coercive Galerkin operators, `SCMStability` might be cheaper and simmilar sharp.

Continuity Estimators
~~~~~~~~~~~~~~~~~~~~~
.. autosummary::
    :toctree: generated/
    
    ExactContinuity
    MaxThetaContinuity
    SCMContinuity

**Rules of thumb:** as for the stability estimators.

Dual Error Estimators
~~~~~~~~~~~~~~~~~~~~~
.. autosummary::
    :toctree: generated/
    
    ExactDualError
    StabilityDualError
    NaturalNormDualError

**Rules of thumb:**

- `ExactDualError`: the exact value, not online efficient.
- `StabilityDualError`: online efficient.
- `NaturalNormDualError`: online efficient and usually sharper than `StabilityDualError`.


Natural-Norm SCM
~~~~~~~~~~~~~~~~
Anchors and their offline samples of `NaturalNormSCMStability` and `NaturalNormDualError`, shared by both.

.. autosummary::
    :toctree: generated/
    
    NaturalNormSCMCore

"""

from ._base import *
from ._algorithms import *
from ._residual import *
from ._dual_errors import *
from ._exact import *
from ._theta import *
from ._scm import *
from ._natural_norm_scm import *

__all__ = [s for s in dir() if not s.startswith('_')]
