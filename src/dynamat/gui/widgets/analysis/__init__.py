"""
Analysis-pathway widgets — wizards for SHPB and strength-model calibration.

Role
----
Top-level namespace for analysis wizards and their shared
infrastructure. Each subpackage (``shpb/``,
``strength_model_calibration/``) implements a distinct analysis
pathway; ``shared/`` provides cross-pathway primitives (state, wizard
page base, SHACL input contract).

Phase 0 populated ``shared/`` with the foundation infrastructure.
Phase 5a relocated the SHPB wizard from ``widgets/shpb/`` to
``widgets/analysis/shpb/``; subsequent Phase 5 sub-phases migrated the
SHPB pages onto the new state-aware base, split the heavy results /
export pages, and wired the SHACL gate. Phase 6 relocated the
calibration wizard from ``widgets/calibration/`` to
``widgets/analysis/strength_model_calibration/``.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.shared` — foundation primitives
  (state, page base, SHACL input contract; shared pages, components,
  gates)
- :mod:`dynamat.gui.widgets.analysis.shpb` — SHPB analysis wizard
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration` —
  JC-PINN strength-model calibration wizard
- :mod:`dynamat.ontology.shapes` — SHACL shapes consumed at write time
"""

from . import shared, shpb, strength_model_calibration

__all__ = [
    "shared",
    "shpb",
    "strength_model_calibration",
]
