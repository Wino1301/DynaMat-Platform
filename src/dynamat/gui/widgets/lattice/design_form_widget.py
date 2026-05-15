"""
``LatticeDesignFormWidget`` — design management activity (Lattice + Monolithic).

Role
----
Top-level widget for creating and editing reusable :class:`dyn:LatticeDesign`
and :class:`dyn:MonolithicDesign` instances. Mirrors the pattern of
:class:`SpecimenFormWidget`: a toolbar (New / Save) drives an
:class:`OntologyFormBuilder`-rendered form for the chosen class, plus an
auxiliary panel for the design-name field and (for lattice designs) the
two phase materials that live on the sibling :class:`PhasePair` instance.

Save routes through :class:`GeometryDesignWriter`, which writes a TTL to
``user_data/lattice_designs/{name}.ttl`` containing the design + (for
lattice) its PhasePair. The writer runs SHACL against the platform shapes
before saving and raises on blocking violations.

The widget composes a :class:`QTabWidget` with one tab per design class
(Lattice / Monolithic) so the user picks the family by selecting the tab
rather than via a combo box. Each tab is a self-contained sub-form.

Ontology Terms
--------------
- :class:`dyn:LatticeDesign`, :class:`dyn:MonolithicDesign` — primary
  classes
- :class:`dyn:PhasePair` — sibling for lattice designs; created
  in-band by the writer
- :class:`dyn:Material` — range of phase / design material pickers
- :class:`dyn:hasPhase1Material`, :class:`dyn:hasPhase2Material` —
  read off the auxiliary selectors and passed to the writer

Related Modules
---------------
- :mod:`dynamat.gui.parsers.geometry_design_writer` — backing writer
- :mod:`dynamat.gui.builders.ontology_form_builder` — form rendering
- :mod:`dynamat.gui.widgets.lattice.manufacturing_form_widget` —
  downstream consumer (designs saved here are picked up by the
  manufacturing widget's design combo on F5 / re-entry)
- :mod:`dynamat.gui.widgets.lattice.fea_model_dialog` — second
  downstream consumer (FEA dialog scans the same folder)
- :mod:`dynamat.gui.widgets.forms.specimen_form` — pattern reference

Notes
-----
"Load Existing" is not yet wired — needs an :class:`InstanceQueryBuilder`
index over ``user_data/lattice_designs/`` similar to the specimens
index. Tracked as a follow-up in the lattice-ontology audit.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from ....config import config as app_config
from ....ontology import OntologyManager
from ....ontology.core.namespace_manager import NamespaceManager
from ...builders import OntologyFormBuilder
from ...parsers import GeometryDesignWriter

logger = logging.getLogger(__name__)


_LATTICE_DESIGN_CLASS_URI = "https://dynamat.utep.edu/ontology#LatticeDesign"
_MONOLITHIC_DESIGN_CLASS_URI = "https://dynamat.utep.edu/ontology#MonolithicDesign"
_MATERIAL_CLASS_URI = "https://dynamat.utep.edu/ontology#Material"


class _DesignSubForm(QWidget):
    """
    One sub-form for a single design class (Lattice or Monolithic).

    Renders the class's ontology-driven form plus an auxiliary panel
    for design name (always) and phase 1 / phase 2 material pickers
    (lattice only). Exposes :meth:`get_form_data` and :meth:`get_auxiliary_fields`
    for the parent widget's save handler.

    Parameters
    ----------
    class_uri : str
        Full URI of the design class (LatticeDesign or
        MonolithicDesign).
    ontology_manager : OntologyManager
        Loaded ontology singleton.
    include_phase_pair : bool
        ``True`` for lattice designs — adds the two material pickers
        for the sibling PhasePair.
    """

    def __init__(
        self,
        *,
        class_uri: str,
        ontology_manager: OntologyManager,
        include_phase_pair: bool,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.class_uri = class_uri
        self.ontology_manager = ontology_manager
        self.include_phase_pair = include_phase_pair

        self.form_builder = OntologyFormBuilder(ontology_manager)
        self.form_widget: QWidget | None = None
        self.name_edit: QLineEdit | None = None
        self.phase1_combo: QComboBox | None = None
        self.phase2_combo: QComboBox | None = None

        self._build_ui()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        # Auxiliary panel — design name + (optional) phase materials.
        layout.addWidget(self._build_aux_panel())

        # Ontology-driven form for the rest of the design properties.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        try:
            self.form_widget = self.form_builder.build_form(self.class_uri, scroll)
            scroll.setWidget(self.form_widget)
        except Exception as exc:
            logger.error("Failed to build %s form: %s", self.class_uri, exc, exc_info=True)
            err = QLabel(f"Failed to build form for {self.class_uri}:\n{exc}")
            err.setStyleSheet("color: red; padding: 12px;")
            err.setWordWrap(True)
            scroll.setWidget(err)
        layout.addWidget(scroll, stretch=1)

    def _build_aux_panel(self) -> QGroupBox:
        """Build the design-name + (optional) phase-material auxiliary panel."""
        box = QGroupBox("Design Identification")
        form = QFormLayout(box)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText(
            "e.g. SS316_A356_Gyroid_Standard (no spaces)"
        )
        self.name_edit.setToolTip(
            "Design name. Also used as the filename and as the design's "
            "local URI in the dyn: namespace. Use letters / digits / underscores."
        )
        form.addRow("Design Name:", self.name_edit)

        if self.include_phase_pair:
            self.phase1_combo = self._make_material_combo("Phase 1 Material")
            self.phase2_combo = self._make_material_combo("Phase 2 Material")
            form.addRow("Phase 1 Material:", self.phase1_combo)
            form.addRow("Phase 2 Material:", self.phase2_combo)

        return box

    def _make_material_combo(self, label: str) -> QComboBox:
        """
        Build a QComboBox populated with every :class:`dyn:Material` individual.

        Matches the pattern in :class:`ActionPanelWidget` for the
        user selector — instances loaded via ``domain_queries``, URI
        carried as item data.
        """
        combo = QComboBox()
        combo.addItem("Select Material...", None)
        combo.setToolTip(f"Select a dyn:Material individual for {label}.")
        try:
            materials = (
                self.ontology_manager.domain_queries.get_instances_of_class(
                    _MATERIAL_CLASS_URI
                )
            )
            for mat in materials or ():
                mat_uri = mat["uri"]
                mat_label = mat.get(
                    "name",
                    mat.get("label", NamespaceManager.extract_local_name(mat_uri)),
                )
                combo.addItem(mat_label, mat_uri)
        except Exception as exc:
            logger.warning("Failed to populate material combo: %s", exc)
        return combo

    # ------------------------------------------------------------------
    # Public accessors used by the parent's save handler
    # ------------------------------------------------------------------

    def get_design_name(self) -> str:
        """Return the trimmed contents of the Design Name input."""
        if self.name_edit is None:
            return ""
        return self.name_edit.text().strip()

    def get_phase1_material_uri(self) -> str | None:
        """Return the selected Phase 1 Material URI (lattice only)."""
        if self.phase1_combo is None:
            return None
        return self.phase1_combo.currentData()

    def get_phase2_material_uri(self) -> str | None:
        """Return the selected Phase 2 Material URI (lattice only)."""
        if self.phase2_combo is None:
            return None
        return self.phase2_combo.currentData()

    def get_form_data(self) -> dict[str, Any]:
        """Return the OntologyFormBuilder's form-data dict."""
        if self.form_widget is None:
            return {}
        return self.form_builder.get_form_data(self.form_widget)

    def clear(self) -> None:
        """Reset the design name + form fields to empty defaults."""
        if self.name_edit is not None:
            self.name_edit.clear()
        if self.form_widget is not None:
            self.form_builder.clear_form(self.form_widget)
        if self.phase1_combo is not None:
            self.phase1_combo.setCurrentIndex(0)
        if self.phase2_combo is not None:
            self.phase2_combo.setCurrentIndex(0)


class LatticeDesignFormWidget(QWidget):
    """
    Top-level activity widget for managing geometry designs.

    Hosts a :class:`QTabWidget` with one tab per design class
    (Lattice / Monolithic). Each tab renders an
    :class:`OntologyFormBuilder` form for that class plus an
    auxiliary panel (design name + phase material pickers for
    lattice). The toolbar's "Save" action reads from the active tab
    and routes through :class:`GeometryDesignWriter`.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology singleton.
    main_window : QMainWindow, optional
        Parent main window. Currently unused but kept for parity with
        :class:`SpecimenFormWidget`.

    Signals
    -------
    design_saved : pyqtSignal[str]
        Emitted with the saved design's local URI name after a
        successful save.

    See Also
    --------
    SpecimenFormWidget : pattern reference.
    GeometryDesignWriter : backing writer.

    Notes
    -----
    The "Load Existing" toolbar action is reserved for a follow-up —
    needs an :class:`InstanceQueryBuilder` index over
    ``user_data/lattice_designs/`` similar to the specimens index.
    """

    design_saved = pyqtSignal(str)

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

        self.writer = GeometryDesignWriter(ontology_manager)

        self.lattice_form: _DesignSubForm | None = None
        self.monolithic_form: _DesignSubForm | None = None
        self.tabs: QTabWidget | None = None
        self.status_label: QLabel | None = None

        self._build_ui()
        self.logger.info("LatticeDesignFormWidget initialized")

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._build_toolbar(layout)

        self.tabs = QTabWidget()
        self.lattice_form = _DesignSubForm(
            class_uri=_LATTICE_DESIGN_CLASS_URI,
            ontology_manager=self.ontology_manager,
            include_phase_pair=True,
            parent=self,
        )
        self.monolithic_form = _DesignSubForm(
            class_uri=_MONOLITHIC_DESIGN_CLASS_URI,
            ontology_manager=self.ontology_manager,
            include_phase_pair=False,
            parent=self,
        )
        self.tabs.addTab(self.lattice_form, "Lattice Design")
        self.tabs.addTab(self.monolithic_form, "Monolithic Design")
        layout.addWidget(self.tabs, stretch=1)

        self._build_status_bar(layout)

    def _build_toolbar(self, parent_layout: QVBoxLayout) -> None:
        toolbar = QToolBar()
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)

        new_action = QAction("New", self)
        new_action.setShortcut("Ctrl+N")
        new_action.triggered.connect(self._on_new)
        toolbar.addAction(new_action)

        toolbar.addSeparator()

        save_action = QAction("Save", self)
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self._on_save)
        toolbar.addAction(save_action)

        parent_layout.addWidget(toolbar)

    def _build_status_bar(self, parent_layout: QVBoxLayout) -> None:
        bar = QFrame()
        bar.setFrameStyle(QFrame.Shape.StyledPanel)
        bar.setMaximumHeight(28)
        bar_layout = QHBoxLayout(bar)
        bar_layout.setContentsMargins(8, 2, 8, 2)
        self.status_label = QLabel("Ready")
        bar_layout.addWidget(self.status_label)
        bar_layout.addStretch()
        parent_layout.addWidget(bar)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _active_form(self) -> _DesignSubForm:
        """Return the sub-form for the currently selected tab."""
        idx = self.tabs.currentIndex() if self.tabs else 0
        return self.lattice_form if idx == 0 else self.monolithic_form  # type: ignore[return-value]

    def _on_new(self) -> None:
        """Clear the currently-active sub-form."""
        self._active_form().clear()
        if self.status_label is not None:
            self.status_label.setText("New design")

    def _on_save(self) -> None:
        """Validate inputs, then route through the GeometryDesignWriter."""
        try:
            sub = self._active_form()
            name = sub.get_design_name()
            if not name:
                QMessageBox.warning(self, "Missing Name", "Please enter a design name.")
                return

            output_dir = app_config.USER_DATA_DIR / "lattice_designs"
            output_dir.mkdir(parents=True, exist_ok=True)

            # Confirm overwrite of an existing design so an accidental
            # name clash doesn't silently clobber prior work.
            target_path = output_dir / f"{name}.ttl"
            if target_path.exists():
                reply = QMessageBox.question(
                    self, "Overwrite Design?",
                    f"A design named '{name}.ttl' already exists at:\n\n"
                    f"{target_path}\n\nOverwrite it?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if reply != QMessageBox.StandardButton.Yes:
                    if self.status_label is not None:
                        self.status_label.setText("Save cancelled — would overwrite existing design")
                    return

            if sub is self.lattice_form:
                self._save_lattice(sub, name, output_dir)
            else:
                self._save_monolithic(sub, name, output_dir)

        except Exception as exc:
            self.logger.error("Save failed: %s", exc, exc_info=True)
            QMessageBox.critical(self, "Save Failed", str(exc))
            if self.status_label is not None:
                self.status_label.setText(f"Save failed: {exc}")

    def _save_lattice(
        self, sub: _DesignSubForm, name: str, output_dir: Path,
    ) -> None:
        """Branch for lattice designs — pulls phase materials + form data."""
        phase1 = sub.get_phase1_material_uri()
        phase2 = sub.get_phase2_material_uri()
        if not phase1 or not phase2:
            QMessageBox.warning(
                self, "Missing Phase Materials",
                "Lattice designs require Phase 1 and Phase 2 materials.",
            )
            return
        if phase1 == phase2:
            QMessageBox.warning(
                self, "Identical Phases",
                "Phase 1 and Phase 2 must be different materials.",
            )
            return

        form_data = sub.get_form_data()
        # Validate that topology is set.
        topo_uri_key = "https://dynamat.utep.edu/ontology#hasLatticeType"
        if topo_uri_key not in form_data or not form_data[topo_uri_key]:
            QMessageBox.warning(
                self, "Missing Topology",
                "Lattice designs require a topology type.",
            )
            return

        path = self.writer.write_lattice_design_from_form_data(
            form_data=form_data,
            name=name,
            phase1_material_uri=phase1,
            phase2_material_uri=phase2,
            output_dir=output_dir,
        )
        if self.status_label is not None:
            self.status_label.setText(f"Saved: {path.name}")
        self.design_saved.emit(name)
        QMessageBox.information(
            self, "Saved", f"Lattice design saved to:\n{path}",
        )

    def _save_monolithic(
        self, sub: _DesignSubForm, name: str, output_dir: Path,
    ) -> None:
        """Branch for monolithic designs — pulls the single material URI."""
        form_data = sub.get_form_data()
        material_key = "https://dynamat.utep.edu/ontology#hasDesignMaterial"
        material_uri = form_data.get(material_key)
        if not material_uri:
            QMessageBox.warning(
                self, "Missing Material",
                "Monolithic designs require a design material.",
            )
            return

        path = self.writer.write_monolithic_design(
            name=name,
            material_uri=str(material_uri),
            output_dir=output_dir,
        )
        if self.status_label is not None:
            self.status_label.setText(f"Saved: {path.name}")
        self.design_saved.emit(name)
        QMessageBox.information(
            self, "Saved", f"Monolithic design saved to:\n{path}",
        )
