"""
Lattice / monolithic geometry-design GUI surface.

Role
----
PyQt6 widgets that drive the lattice-generation pipeline through the
GUI:

- :class:`LatticeDesignFormWidget` — design management
  (:class:`dyn:LatticeDesign` / :class:`dyn:MonolithicDesign`): an
  :class:`OntologyFormBuilder` form saved through
  :func:`dynamat.services.designs.save_design`.
- :class:`ManufacturingFormWidget` — batch-level manufacturing-model
  authoring (configure runtime params, pick a design, fire
  :class:`ManufacturingModelWriter`).  Hosted as Tab 1 of
  :class:`ModelDesignerWidget`.
- :class:`SpecimenFEAModelWidget` — per-specimen FEA-model authoring
  with chain-walk autofill + staged Run + Save.  Hosted as Tab 2 of
  :class:`ModelDesignerWidget`.  Replaces the legacy modal
  ``FEAModelDialog`` that previously fired from the Specimen form
  toolbar (removed 2026-05-26).

The :class:`LatticeDesignFormWidget` is registered as a new "Lattice
Designs" activity in the main window; see ``main_window.py`` for
the activity wiring (added alongside Phase 7A).

Ontology Terms
--------------
- :class:`dyn:LatticeDesign`, :class:`dyn:MonolithicDesign`,
  :class:`dyn:PhaseDescription` — target classes for the design forms
- :class:`dyn:Material` — populated into the phase / monolithic
  material entity selectors

Related Modules
---------------
- :mod:`dynamat.gui.parsers.geometry_design_writer` — backing writer
- :mod:`dynamat.gui.builders.ontology_form_builder` — form rendering
- :mod:`dynamat.gui.widgets.forms.specimen_form` — pattern reference
"""
from __future__ import annotations

from .design_form_widget import LatticeDesignFormWidget
from .generation_worker import GenerationWorker
from .manufacturing_form_widget import ManufacturingFormWidget
from .model_designer_widget import ModelDesignerWidget
from .specimen_fea_model_widget import SpecimenFEAModelWidget

__all__ = [
    "GenerationWorker",
    "LatticeDesignFormWidget",
    "ManufacturingFormWidget",
    "ModelDesignerWidget",
    "SpecimenFEAModelWidget",
]
