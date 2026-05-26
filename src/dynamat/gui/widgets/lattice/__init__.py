"""
Lattice / monolithic geometry-design GUI surface.

Role
----
PyQt6 widgets that drive the lattice-generation pipeline through the
GUI:

- :class:`LatticeDesignFormWidget` — design management
  (:class:`dyn:LatticeDesign` / :class:`dyn:MonolithicDesign`) backed
  by :class:`OntologyFormBuilder` + :class:`GeometryDesignWriter`.
- (Phase 7B) Manufacturing run widget — configure runtime params,
  pick a design, fire :class:`ManufacturingModelWriter`.
- (Phase 7C) FEA-from-Specimen integration into the specimen form
  toolbar.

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
from .fea_model_dialog import FEAModelDialog
from .generation_worker import GenerationWorker
from .manufacturing_form_widget import ManufacturingFormWidget
from .model_designer_widget import ModelDesignerWidget
from .specimen_fea_model_widget import SpecimenFEAModelWidget

__all__ = [
    "FEAModelDialog",
    "GenerationWorker",
    "LatticeDesignFormWidget",
    "ManufacturingFormWidget",
    "ModelDesignerWidget",
    "SpecimenFEAModelWidget",
]
