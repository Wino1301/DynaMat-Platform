"""
Analysis-pathway widgets — wizards for SHPB experimental, SHPB elastic, and strength-model calibration.

Role
----
Top-level namespace for analysis wizards and their shared infrastructure.
Each subpackage (``shpb/``, ``strength_model_calibration/``) implements a
distinct analysis pathway; ``shared/`` provides cross-pathway primitives
(state, wizard pages, SHACL input contract).

Phase 0 of the widgets refactor populates ``shared/`` only; ``shpb/`` and
``strength_model_calibration/`` migrate from their current top-level
locations during Phases 5 and 6 respectively.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.shared` — foundation infrastructure
- :mod:`dynamat.ontology.shapes` — SHACL shapes consumed by the input contract
"""
