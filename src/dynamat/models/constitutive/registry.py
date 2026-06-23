"""Constitutive-model registry — key → :class:`ConstitutiveModel` lookup.

Role
----
The single table of available flow-stress models.  Calibration code
resolves a :class:`ConstitutiveModel` by key instead of importing a
specific equation module, so adding a model is a registration, not a
new branch at every call site.  Johnson-Cook plus the two
Zerilli-Armstrong variants (FCC/BCC) are registered at import time.

Ontology Terms
--------------
None.  Model keys correspond to ``dyn:ConstitutiveModel`` individuals
in later ontology phases, but this module holds only the Python objects.

Related Modules
---------------
- :mod:`.base` — :class:`ConstitutiveModel`, the registered value type.
- :mod:`.johnson_cook` — defines :data:`JOHNSON_COOK`, registered here at
  import time.
- :mod:`.zerilli_armstrong` — defines the FCC/BCC variants, registered
  here at import time.

Public API
----------
- :func:`register_model`
- :func:`get_model`
- :func:`available_models`
- :func:`models_for_family`
"""

from __future__ import annotations

from .base import ConstitutiveModel
from .johnson_cook import JOHNSON_COOK
from .zerilli_armstrong import ZERILLI_ARMSTRONG_BCC, ZERILLI_ARMSTRONG_FCC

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


def models_for_family(family: str) -> tuple[ConstitutiveModel, ...]:
    """Return every registered model whose :attr:`~ConstitutiveModel.family` matches.

    Parameters
    ----------
    family : str
        Model family (e.g. ``"johnson_cook"``, ``"zerilli_armstrong"``).

    Returns
    -------
    tuple[ConstitutiveModel, ...]
        The variants for that family, ordered by key.  Empty when the
        family is unknown.  A single-variant family (Johnson-Cook) returns
        one entry whose key equals the family; a selector-driven family
        (Zerilli-Armstrong) returns one entry per material descriptor.
    """
    return tuple(
        m for _, m in sorted(_REGISTRY.items()) if m.family == family
    )


register_model(JOHNSON_COOK)
register_model(ZERILLI_ARMSTRONG_FCC)
register_model(ZERILLI_ARMSTRONG_BCC)
