"""Model-agnostic constitutive-model interface (the registry's value type).

Role
----
Defines :class:`ConstitutiveModel` — the frozen descriptor that lets the
calibration pipeline treat a flow-stress model as data rather than as
hard-coded equation calls.  One instance describes one model: its
parameter names, its two stress backends (numpy + torch, kept in parity),
and the presentation label.  The Johnson-Cook instance lives in
:mod:`.johnson_cook`; future models (Zerilli-Armstrong FCC/BCC, …) add
their own instances and register them in :mod:`.registry`.

The two stress callables are the **only** place that knows a model's
parameter shape — every other consumer iterates :attr:`param_names` or
passes a name-keyed ``theta`` mapping, so adding a model with a different
parameter count needs no change at the call sites.

Ontology Terms
--------------
None.  The ontology coupling (bounds predicates, parameter-card maps,
FEA card builders) attaches to model instances in later phases; this
base type is pure Python with no rdflib dependency.

Related Modules
---------------
- :mod:`.johnson_cook` — the first :class:`ConstitutiveModel` instance
  (``JOHNSON_COOK``) plus its numpy/torch stress backends.
- :mod:`.registry` — key → :class:`ConstitutiveModel` lookup.

Public API
----------
- :class:`ConstitutiveModel`
- :data:`StressFn`

Notes
-----
A model's two stress functions share the signature
``f(theta, eps, edot, Tstar, edot_ref=1.0)`` where ``theta`` is a
``Mapping[str, value]`` keyed by :attr:`param_names`.  ``stress_np``
takes/returns numpy arrays; ``stress_torch`` takes/returns torch
tensors (and imports torch lazily, so referencing the field never
requires torch — only calling it does).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

# A stress backend: (theta_mapping, eps, edot, Tstar, edot_ref) -> stress.
# Left intentionally loose (numpy ndarray for stress_np, torch.Tensor for
# stress_torch) so this module carries no numpy/torch import.
StressFn = Callable[..., object]


@dataclass(frozen=True)
class ConstitutiveModel:
    """One flow-stress model, described as data for the registry.

    Parameters
    ----------
    key : str
        Unique registry key (e.g. ``"johnson_cook"``).  For variant
        models the key carries the variant (e.g. ``"zerilli_armstrong_fcc"``).
    family : str
        Model family shared across variants (e.g. ``"johnson_cook"``,
        ``"zerilli_armstrong"``).  A user selects a *family*; a material
        descriptor resolves the *variant* (and hence the ``key``).
    param_names : tuple[str, ...]
        Ordered calibration-parameter names.  The canonical ordering used
        everywhere downstream (writers, assessors, bounds, Hessian SE).
    display_name : str
        Human-facing label for GUI selectors and plot legends.
    stress_np : StressFn
        Pure-numpy flow-stress backend.
    stress_torch : StressFn
        Differentiable torch flow-stress backend (imports torch lazily).
    """

    key: str
    family: str
    param_names: tuple[str, ...]
    display_name: str
    stress_np: StressFn
    stress_torch: StressFn
