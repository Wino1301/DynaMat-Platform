"""
``ModelDesignerWidget`` — top-level Model Designer activity container.

Role
----
Outer scaffold for the Model Designer activity in the main window.
Hosts two workflow tabs:

1. **Batch Manufacturing** — wraps the existing
   :class:`ManufacturingFormWidget` (lattice + monolithic batches).
2. **Specimen FEA Model** — picker-then-config flow for attaching
   FEA models to specimens.  Picks a specimen, walks the
   Specimen → SpecimenBatchID → ManufacturingInstance → LatticeDesign
   chain to autofill design / phases / geometry, then lets the user
   fill the per-realisation gaps (porosity, voxel pitch, seed, …).

Both workflows write through the same
:class:`dynamat.gui.parsers.ManufacturingModelWriter` /
:class:`FEAModelWriter` staging primitives (Run → temp, Save →
SHACL + write).

Ontology Terms
--------------
Aggregated; see the wrapped sub-widgets for the per-class details.

- :class:`dyn:LatticeManufacturingInstance` / ``dyn:MonolithicManufacturingInstance``
  (Batch tab — via :class:`ManufacturingFormWidget`)
- :class:`dyn:ModelInstance`
  (Specimen tab — via :class:`SpecimenFEAModelWidget`, family-agnostic;
  the design's class carries lattice vs monolithic)
- :class:`dyn:Specimen` — picker target on the Specimen tab.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.lattice.manufacturing_form_widget` —
  Batch tab body.
- :mod:`dynamat.gui.widgets.lattice.specimen_fea_model_widget` —
  Specimen tab body (Phase 3 — not yet implemented; a placeholder
  fills the tab until then).
- :mod:`dynamat.gui.main_window` — registers this widget as the
  ``"model_designer"`` activity.
"""
from __future__ import annotations

import logging

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QLabel, QTabWidget, QVBoxLayout, QWidget

from ....ontology import OntologyManager
from .manufacturing_form_widget import ManufacturingFormWidget
from .specimen_fea_model_widget import SpecimenFEAModelWidget

logger = logging.getLogger(__name__)


class ModelDesignerWidget(QWidget):
    """
    Top-level container for the Model Designer activity.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology singleton; forwarded to every sub-widget.
    main_window : QMainWindow, optional
        Parent main window — sub-widgets occasionally call back into
        it (e.g. for refreshing combos after catalog edits).
    parent : QWidget, optional

    Signals
    -------
    run_completed : pyqtSignal[dict]
        Forwarded from the active sub-widget when a save succeeds;
        carries the writer's artifact dict.  The batch tab fires it
        on Save-to-Batch; the FEA tab fires it on Save-to-Specimen
        (Phase 3).
    """

    run_completed = pyqtSignal(dict)

    def __init__(
        self,
        ontology_manager: OntologyManager,
        main_window=None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.main_window = main_window
        self.logger = logging.getLogger(__name__)

        self.tabs: QTabWidget | None = None
        self.batch_widget: ManufacturingFormWidget | None = None
        self.specimen_fea_widget: SpecimenFEAModelWidget | None = None

        self._build_ui()
        self.logger.info("ModelDesignerWidget initialized")

    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.tabs = QTabWidget()

        # Tab 1 — Batch Manufacturing.  Unchanged ManufacturingFormWidget
        # (which itself has Lattice / Monolithic inner tabs).
        self.batch_widget = ManufacturingFormWidget(
            self.ontology_manager,
            main_window=self.main_window,
            parent=self,
        )
        self.batch_widget.run_completed.connect(self.run_completed)
        self.tabs.addTab(self.batch_widget, "Batch Model Designer")

        # Tab 2 — Specimen FEA Model: two-step picker → config flow.
        self.specimen_fea_widget = SpecimenFEAModelWidget(
            self.ontology_manager,
            main_window=self.main_window,
            parent=self,
        )
        self.tabs.addTab(self.specimen_fea_widget, "Specimen Model Designer")

        layout.addWidget(self.tabs, stretch=1)

    # ------------------------------------------------------------------
    # Refresh forwarding
    # ------------------------------------------------------------------

    def refresh(self) -> None:
        """Refresh the active workflow tab.

        Forwards to whichever sub-widget is currently visible — the
        Batch tab's ``_refresh_active`` (design + batch combos) or the
        Specimen FEA tab's ``refresh`` (specimen index).
        """
        if self.tabs is None:
            return
        current = self.tabs.currentWidget()
        if current is self.batch_widget and self.batch_widget is not None:
            try:
                self.batch_widget._refresh_active()
            except Exception as exc:
                self.logger.warning("Failed to refresh batch tab: %s", exc)
        elif current is self.specimen_fea_widget and self.specimen_fea_widget is not None:
            try:
                self.specimen_fea_widget.refresh()
            except Exception as exc:
                self.logger.warning("Failed to refresh specimen FEA tab: %s", exc)

    # Back-compat alias for callers that grew up with the previous
    # ManufacturingFormWidget API.  Treated identically to :meth:`refresh`.
    def _refresh_active(self) -> None:
        self.refresh()
