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

- :mod:`dynamat.models.calibration.fit.core.jc_model` → :func:`jc_stress_np`
- :mod:`dynamat.models.calibration.pinn.core.parameter_layer` → :func:`jc_stress_torch`

Ontology Terms
--------------
None at this layer.

Related Modules
---------------
- :mod:`.base` — :class:`ConstitutiveModel` descriptor + :class:`ParameterBounds`.
- :mod:`.johnson_cook` — single-source JC equation + :data:`JOHNSON_COOK`.
- :mod:`.zerilli_armstrong` — ZA FCC/BCC descriptors (bounds metadata; P4 stress).
- :mod:`.registry` — key → model lookup.
- :mod:`.stress_source` — what a forward solver asks for flow stress.
- :mod:`.power_law` — the stress source for a material without a card.

Public API
----------
- :class:`ConstitutiveModel`, :class:`ParameterBounds`, :class:`ModelContext`
- :data:`DEFAULT_CONTEXT`, :func:`context_from_dataset`
- :data:`JOHNSON_COOK`, :data:`JC_PARAM_NAMES`
- :data:`ZERILLI_ARMSTRONG_FCC`, :data:`ZERILLI_ARMSTRONG_BCC`
- :func:`jc_stress_np`, :func:`jc_stress_torch`
- :func:`get_model`, :func:`available_models`, :func:`register_model`,
  :func:`models_for_family`
- :class:`StressSource`, :class:`FlowLaw`, :class:`PowerLaw`

Notes
-----
Importing this package never requires PyTorch — :func:`jc_stress_torch`
imports torch lazily on call.  This keeps the Fit numpy-only path
torch-free.
"""

from .base import (
    DEFAULT_CONTEXT,
    ConstitutiveModel,
    ModelContext,
    ParameterBounds,
    context_from_dataset,
)
from .johnson_cook import (
    JC_PARAM_NAMES,
    JOHNSON_COOK,
    jc_stress_np,
    jc_stress_torch,
)
from .zerilli_armstrong import (
    ZERILLI_ARMSTRONG_BCC,
    ZERILLI_ARMSTRONG_FCC,
    za_stress_bcc_np,
    za_stress_bcc_torch,
    za_stress_fcc_np,
    za_stress_fcc_torch,
)
from .registry import (
    available_models,
    get_model,
    models_for_family,
    register_model,
)
from .power_law import PowerLaw
from .stress_source import FlowLaw, StressSource

__all__ = [
    "ConstitutiveModel",
    "ParameterBounds",
    "ModelContext",
    "DEFAULT_CONTEXT",
    "context_from_dataset",
    "JOHNSON_COOK",
    "JC_PARAM_NAMES",
    "ZERILLI_ARMSTRONG_FCC",
    "ZERILLI_ARMSTRONG_BCC",
    "jc_stress_np",
    "jc_stress_torch",
    "za_stress_fcc_np",
    "za_stress_fcc_torch",
    "za_stress_bcc_np",
    "za_stress_bcc_torch",
    "available_models",
    "get_model",
    "register_model",
    "models_for_family",
    "StressSource",
    "FlowLaw",
    "PowerLaw",
]
