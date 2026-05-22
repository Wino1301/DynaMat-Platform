"""
``LatticeDesignFormWidget`` — design management activity (Lattice + Monolithic).

Role
----
Top-level widget for creating and editing reusable :class:`dyn:LatticeDesign`
and :class:`dyn:MonolithicDesign` instances. Mirrors the pattern of
:class:`SpecimenFormWidget`: a toolbar (New / Save) drives an
:class:`OntologyFormBuilder`-rendered form for the chosen class, plus a
one-line auxiliary panel for the design name. Phase 1 / Phase 2 material
selection is delegated to the ontology form builder via the
``dyn:hasPhaseDescription`` selector — picking a PhaseDescription fires
``gui:design_c005`` and the phase 1 / 2 material + volume-fraction fields
are populated read-only (so the saved PhaseDescription individual is
never accidentally mutated through the lattice form).

Save routes through :class:`GeometryDesignWriter`, which writes a TTL to
``user_data/lattice_designs/{name}.ttl`` containing the design with its
``dyn:hasPhaseDescription`` link to the selected catalog individual. The
writer runs SHACL against the platform shapes before saving and raises
on blocking violations.

The widget composes a :class:`QTabWidget` with one tab per design class
(Lattice / Monolithic) so the user picks the family by selecting the tab
rather than via a combo box. Each tab is a self-contained sub-form.

Ontology Terms
--------------
- :class:`dyn:LatticeDesign`, :class:`dyn:MonolithicDesign` — primary
  classes
- :class:`dyn:PhaseDescription` — selected by the user from the catalog
  via the ``dyn:hasPhaseDescription`` form selector
- :class:`dyn:hasPhaseDescription` — drives auto-population of phase
  1 / 2 read-only fields via :data:`gui:design_c005`
- :class:`dyn:Material` — range of monolithic design material picker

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
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QScrollArea,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from ....config import config as app_config
from ....ontology import OntologyManager
from ...builders import OntologyFormBuilder
from ...parsers import GeometryDesignWriter

logger = logging.getLogger(__name__)


_LATTICE_DESIGN_CLASS_URI = "https://dynamat.utep.edu/ontology#LatticeDesign"
_MONOLITHIC_DESIGN_CLASS_URI = "https://dynamat.utep.edu/ontology#MonolithicDesign"


class _DesignSubForm(QWidget):
    """
    One sub-form for a single design class (Lattice or Monolithic).

    Renders the class's ontology-driven form plus a one-line auxiliary
    panel for the design name. Phase 1 / Phase 2 material selection is
    now handled entirely by the ontology form builder via the
    ``dyn:hasPhaseDescription`` selector — picking a PhaseDescription
    fires the ``gui:design_c005`` populate constraint that fills the
    phase 1 / 2 material + volume-fraction fields read-only (see the
    2026-05-22 PhasePair → PhaseDescription unification).

    Parameters
    ----------
    class_uri : str
        Full URI of the design class (LatticeDesign or
        MonolithicDesign).
    ontology_manager : OntologyManager
        Loaded ontology singleton.
    """

    def __init__(
        self,
        *,
        class_uri: str,
        ontology_manager: OntologyManager,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.class_uri = class_uri
        self.ontology_manager = ontology_manager

        self.form_builder = OntologyFormBuilder(ontology_manager)
        self.form_widget: QWidget | None = None
        self.name_edit: QLineEdit | None = None

        self._build_ui()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        # One-line auxiliary panel — just the design name.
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
        """Build the design-name auxiliary panel (one line)."""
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

        return box

    # ------------------------------------------------------------------
    # Public accessors used by the parent's save handler
    # ------------------------------------------------------------------

    def get_design_name(self) -> str:
        """Return the trimmed contents of the Design Name input."""
        if self.name_edit is None:
            return ""
        return self.name_edit.text().strip()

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


class LatticeDesignFormWidget(QWidget):
    """
    Top-level activity widget for managing geometry designs.

    Hosts a :class:`QTabWidget` with one tab per design class
    (Lattice / Monolithic). Each tab renders an
    :class:`OntologyFormBuilder` form for that class plus a one-line
    auxiliary panel for the design name. The toolbar's "Save" action
    reads from the active tab and routes through
    :class:`GeometryDesignWriter`.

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
            parent=self,
        )
        self.monolithic_form = _DesignSubForm(
            class_uri=_MONOLITHIC_DESIGN_CLASS_URI,
            ontology_manager=self.ontology_manager,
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

            # Provenance — require a current user before any write. Mirrors
            # the SpecimenFormWidget save guard: hasCreatedBy is mandatory
            # for FAIR data, and blocking here keeps unattributed designs
            # off disk.
            metadata = self._build_creation_metadata()
            if metadata is None:
                return  # Helper already showed a warning popup.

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
                self._save_lattice(sub, name, output_dir, metadata)
            else:
                self._save_monolithic(sub, name, output_dir, metadata)

        except Exception as exc:
            self.logger.error("Save failed: %s", exc, exc_info=True)
            QMessageBox.critical(self, "Save Failed", str(exc))
            if self.status_label is not None:
                self.status_label.setText(f"Save failed: {exc}")

    def _build_creation_metadata(self) -> dict[str, str] | None:
        """
        Build the ``hasCreatedBy / hasCreatedDate / hasAppVersion`` triple set.

        Reads the active user via ``main_window.get_current_user()``
        (same surface SpecimenFormWidget uses), and returns ``None``
        plus a blocking warning popup if no user is selected — designs
        are FAIR-tracked artefacts, an unattributed save should not hit
        disk. ``Load Existing`` is not yet wired on this widget, so only
        the creation-metadata branch is implemented; when Load Existing
        lands, mirror the SpecimenFormWidget pattern and add a
        modification-metadata branch that preserves the original
        hasCreatedBy / hasCreatedDate.
        """
        from datetime import datetime

        current_user = None
        if self.main_window is not None and hasattr(self.main_window, "get_current_user"):
            current_user = self.main_window.get_current_user()
        if not current_user:
            QMessageBox.warning(
                self, "No User Selected",
                "Please select a user in the action panel before saving a "
                "design. Designs are FAIR-tracked artefacts and require a "
                "creator (dyn:hasCreatedBy) on save.",
            )
            return None

        return {
            "dyn:hasCreatedBy": str(current_user),
            "dyn:hasCreatedDate": datetime.now().isoformat(),
            "dyn:hasAppVersion": app_config.VERSION,
        }

    def _save_lattice(
        self, sub: _DesignSubForm, name: str, output_dir: Path,
        metadata: dict[str, str],
    ) -> None:
        """Branch for lattice designs — pulls the selected PhaseDescription and form data."""
        form_data = sub.get_form_data()
        topo_uri_key = "https://dynamat.utep.edu/ontology#hasLatticeType"
        if topo_uri_key not in form_data or not form_data[topo_uri_key]:
            QMessageBox.warning(
                self, "Missing Topology",
                "Lattice designs require a topology type.",
            )
            return

        pd_uri_key = "https://dynamat.utep.edu/ontology#hasPhaseDescription"
        phase_description_uri = form_data.get(pd_uri_key)
        if not phase_description_uri:
            QMessageBox.warning(
                self, "Missing Phase Description",
                "Lattice designs require a PhaseDescription — pick one from the "
                "dropdown. If none of the catalog entries match the material "
                "combination you need, create a new PhaseDescription via the "
                "Individuals editor first.",
            )
            return

        # Inject creation metadata; the writer's form_data loop stamps each.
        form_data.update(metadata)

        path = self.writer.write_lattice_design_from_form_data(
            form_data=form_data,
            name=name,
            phase_description_uri=str(phase_description_uri),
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
        metadata: dict[str, str],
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
            extra_metadata=metadata,
        )
        if self.status_label is not None:
            self.status_label.setText(f"Saved: {path.name}")
        self.design_saved.emit(name)
        QMessageBox.information(
            self, "Saved", f"Monolithic design saved to:\n{path}",
        )
