"""Constitutive-model registry — key → :class:`ConstitutiveModel` lookup.

Role
----
The single table of available flow-stress models.  Calibration code
resolves a :class:`ConstitutiveModel` by key instead of importing a
specific equation module, so adding a model is a registration, not a
new branch at every call site.  Johnson-Cook is the sole entry today;
Zerilli-Armstrong (FCC/BCC) registers two more in a later phase.

Ontology Terms
--------------
None.  Model keys correspond to ``dyn:ConstitutiveModel`` individuals
in later ontology phases, but this module holds only the Python objects.

Related Modules
---------------
- :mod:`.base` — :class:`ConstitutiveModel`, the registered value type.
- :mod:`.johnson_cook` — defines :data:`JOHNSON_COOK`, registered here at
  import time.

Public API
----------
- :func:`register_model`
- :func:`get_model`
- :func:`available_models`
"""

from __future__ import annotations

from .base import ConstitutiveModel
from .johnson_cook import JOHNSON_COOK

_REGISTRY: dict[str, ConstitutiveModel] = {}


def register_model(model: ConstitutiveModel) -> None:
    """Register a constitutive model under its :attr:`~ConstitutiveModel.key`.

    Parameters
    ----------
    model : ConstitutiveModel
        The model descriptor to register.

    Raises
    ------
    ValueError
        If a model with the same key is already registered (keys are
        unique; re-registration is a programming error, not an update).
    """
    if model.key in _REGISTRY:
        raise ValueError(
            f"constitutive model {model.key!r} already registered"
        )
    _REGISTRY[model.key] = model


def get_model(key: str) -> ConstitutiveModel:
    """Resolve a registered model by key.

    Parameters
    ----------
    key : str
        Registry key (e.g. ``"johnson_cook"``).

    Returns
    -------
    ConstitutiveModel
        The registered descriptor.

    Raises
    ------
    KeyError
        If no model is registered under ``key``; the message lists the
        currently registered keys.
    """
    try:
        return _REGISTRY[key]
    except KeyError:
        raise KeyError(
            f"unknown constitutive model {key!r}; "
            f"registered: {available_models()}"
        ) from None


def available_models() -> tuple[str, ...]:
    """Return the registered model keys, sorted.

    Returns
    -------
    tuple[str, ...]
        Sorted registry keys.
    """
    return tuple(sorted(_REGISTRY))


register_model(JOHNSON_COOK)
