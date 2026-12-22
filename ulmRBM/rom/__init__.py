r"""
Reduced-Order Model (ROM) classes. Their error estimators are collected in `ulmRBM.rom.estimators`.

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

Subpackages
-----------
.. autosummary::
    :toctree: generated/
    
    estimators

Warnings
--------
.. autosummary::
    :toctree: generated/
    
    OnlineEfficiencyWarning
"""

from ._stationary import *
from ._timestepping import *
from ._utils import *

_submodules = [
    'estimators',
]

import importlib as _importlib
for _submodule in _submodules:
    _importlib.import_module(f".{_submodule}", __package__)

__all__ = [s for s in dir() if not s.startswith('_')]
