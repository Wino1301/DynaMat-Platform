"""Zerilli-Armstrong (MAT_065) registry descriptors — FCC + BCC variants.

Role
----
The two :class:`ConstitutiveModel` descriptors for the modified
Zerilli-Armstrong flow-stress law (LS-DYNA ``*MAT_MODIFIED_ZERILLI_ARMSTRONG``,
MAT_065).  FCC and BCC are **separate registry entries**, not a flagged
plugin: their flow-stress equations differ structurally (the FCC branch
couples plastic strain inside the thermal exponential; the BCC branch keeps
hardening athermal), and their calibration-parameter sets differ
(FCC ``{C1,C2,C3,C4,C5,m}``; BCC ``{C1,C2,C3,C4,C5,C6,n}``).  The variant
is resolved from the calibrated material's ``dyn:hasCrystalStructure``
descriptor — both descriptors declare ``selector="crystal_structure"``.

Scope (P3b)
-----------
This module currently carries only the **bounds/selector metadata** the
calibration loader needs to resolve a :class:`ParameterBounds` corridor
for a ZA material: :attr:`~ConstitutiveModel.param_names`,
:attr:`~ConstitutiveModel.bounds_props`,
:attr:`~ConstitutiveModel.bounds_class`, and
:attr:`~ConstitutiveModel.selector`.  The ``stress_np`` / ``stress_torch``
backends are ``None`` — the MAT_065 flow-stress equation (pinned from
``docs/mat_065_ref.pdf``) and its numpy/torch parity test land in P4.

Ontology Terms
--------------
The descriptors reference (as opaque prefixed strings, resolved by the
loader):

- ``dyn:ZAParameterBounds`` — the bounds-card RDF class.
- ``dyn:hasZAYieldStrength`` (C1, gray-zone child of
  ``dyn:hasYieldStrength``).
- ``dyn:hasZA_C2`` / ``dyn:hasZA_C3`` / ``dyn:hasZA_C4`` / ``dyn:hasZA_C5``
  / ``dyn:hasZA_C6`` — private ZA kinetics predicates.
- ``dyn:hasZAHardeningExponent`` (m for FCC, n for BCC; gray-zone child of
  ``dyn:hasHardeningExponent``).

Related Modules
---------------
- :mod:`.base` — :class:`ConstitutiveModel`, the descriptor type.
- :mod:`.registry` — registers both variants at import time.
- :mod:`.johnson_cook` — the peer single-variant model.

Public API
----------
- :data:`ZA_FCC_PARAM_NAMES`, :data:`ZA_BCC_PARAM_NAMES`
- :data:`ZERILLI_ARMSTRONG_FCC`, :data:`ZERILLI_ARMSTRONG_BCC`

Notes
-----
The FCC exponent is ``m`` and the BCC exponent is ``n`` (MAT_065 card
semantics: ``N = 0`` selects FCC and uses ``m``; ``N > 0`` selects BCC).
Both map to the same gray-zone child predicate
``dyn:hasZAHardeningExponent`` on the bounds card, so the FCC fallback
card (``dyn:FCCMetalZABounds``, which omits ``C6``) round-trips through
the FCC descriptor's six-name set.
"""

from __future__ import annotations

from .base import ConstitutiveModel

#: MAT_065 FCC branch calibration parameters {C1, C2, C3, C4, C5, m}.
ZA_FCC_PARAM_NAMES: tuple[str, ...] = ("C1", "C2", "C3", "C4", "C5", "m")

#: MAT_065 BCC branch calibration parameters {C1..C6, n}.
ZA_BCC_PARAM_NAMES: tuple[str, ...] = ("C1", "C2", "C3", "C4", "C5", "C6", "n")

#: Bounds-card predicate per ZA-FCC parameter (loader side).  C1 and the
#: exponent reuse the gray-zone children of the shared material predicates;
#: C2..C5 are private ZA kinetics predicates.
ZA_FCC_BOUNDS_PROPS: dict[str, str] = {
    "C1": "dyn:hasZAYieldStrength",
    "C2": "dyn:hasZA_C2",
    "C3": "dyn:hasZA_C3",
    "C4": "dyn:hasZA_C4",
    "C5": "dyn:hasZA_C5",
    "m": "dyn:hasZAHardeningExponent",
}

#: Bounds-card predicate per ZA-BCC parameter (loader side).  Adds C6 and
#: uses ``n`` as the (gray-zone) hardening exponent.
ZA_BCC_BOUNDS_PROPS: dict[str, str] = {
    "C1": "dyn:hasZAYieldStrength",
    "C2": "dyn:hasZA_C2",
    "C3": "dyn:hasZA_C3",
    "C4": "dyn:hasZA_C4",
    "C5": "dyn:hasZA_C5",
    "C6": "dyn:hasZA_C6",
    "n": "dyn:hasZAHardeningExponent",
}

#: Zerilli-Armstrong FCC branch — registry descriptor (stress backends P4).
ZERILLI_ARMSTRONG_FCC = ConstitutiveModel(
    key="zerilli_armstrong_fcc",
    family="zerilli_armstrong",
    param_names=ZA_FCC_PARAM_NAMES,
    display_name="Zerilli-Armstrong (FCC)",
    bounds_props=ZA_FCC_BOUNDS_PROPS,
    bounds_class="dyn:ZAParameterBounds",
    stress_np=None,
    stress_torch=None,
    selector="crystal_structure",
)

#: Zerilli-Armstrong BCC branch — registry descriptor (stress backends P4).
ZERILLI_ARMSTRONG_BCC = ConstitutiveModel(
    key="zerilli_armstrong_bcc",
    family="zerilli_armstrong",
    param_names=ZA_BCC_PARAM_NAMES,
    display_name="Zerilli-Armstrong (BCC)",
    bounds_props=ZA_BCC_BOUNDS_PROPS,
    bounds_class="dyn:ZAParameterBounds",
    stress_np=None,
    stress_torch=None,
    selector="crystal_structure",
)
