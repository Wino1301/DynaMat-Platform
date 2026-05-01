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
``widgets/analysis/shpb/``; subsequent Phase 5 sub-phases migrate the
SHPB pages onto the new state-aware base, split the heavy results /
export pages, and wire the SHACL gate. Phase 6 will repeat for the
calibration wizard.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.shared` — foundation primitives
  (state, page base, SHACL input contract)
- :mod:`dynamat.gui.widgets.analysis.shpb` — SHPB analysis wizard
- :mod:`dynamat.ontology.shapes` — SHACL shapes consumed at write time
"""

from . import shared, shpb

__all__ = [
    "shared",
    "shpb",
]
