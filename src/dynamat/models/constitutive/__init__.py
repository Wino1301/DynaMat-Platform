"""Constitutive-model registry: the model-agnostic calibration interface.

Role
----
A small, torch-free package that lets the calibration pipeline treat a
flow-stress model as a registered descriptor (:class:`ConstitutiveModel`)
rather than a hard-coded equation.  Today it holds the single-source
Johnson-Cook equation (numpy + torch backends) and a one-entry registry;
it is the seam through which Zerilli-Armstrong (and any future model)
plugs in without touching every call site.

Both calibration paths delegate their equation here:

- :mod:`dynamat.models.JC_fit.core.jc_model` → :func:`jc_stress_np`
- :mod:`dynamat.models.JC_PINN.core.jc_layer` → :func:`jc_stress_torch`

Ontology Terms
--------------
None at this layer.

Related Modules
---------------
- :mod:`.base` — :class:`ConstitutiveModel` descriptor.
- :mod:`.johnson_cook` — single-source JC equation + :data:`JOHNSON_COOK`.
- :mod:`.registry` — key → model lookup.

Public API
----------
- :class:`ConstitutiveModel`
- :data:`JOHNSON_COOK`, :data:`JC_PARAM_NAMES`
- :func:`jc_stress_np`, :func:`jc_stress_torch`
- :func:`get_model`, :func:`available_models`, :func:`register_model`

Notes
-----
Importing this package never requires PyTorch — :func:`jc_stress_torch`
imports torch lazily on call.  This keeps the JC_fit numpy-only path
torch-free.
"""

from .base import ConstitutiveModel
from .johnson_cook import (
    JC_PARAM_NAMES,
    JOHNSON_COOK,
    jc_stress_np,
    jc_stress_torch,
)
from .registry import available_models, get_model, register_model

__all__ = [
    "ConstitutiveModel",
    "JOHNSON_COOK",
    "JC_PARAM_NAMES",
    "jc_stress_np",
    "jc_stress_torch",
    "available_models",
    "get_model",
    "register_model",
]
