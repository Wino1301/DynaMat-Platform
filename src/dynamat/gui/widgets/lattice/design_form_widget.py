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
rather than via a combo box. Each tab is a self-contained sub-form. The
tabs sit inside a horizontal :class:`QSplitter` whose right pane shows
a live TTL preview rendered via the writer's ``build_*_graph`` methods —
clicking "Preview TTL" (Ctrl+P) renders whichever tab is active without
persisting or running SHACL, so partial designs surface as-is.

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
- :mod:`dynamat.gui.widgets.lattice.specimen_fea_model_widget` —
  second downstream consumer (per-specimen FEA tab scans the same
  folder)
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
from PyQt6.QtGui import QAction, QFont
from PyQt6.QtWidgets import (
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from ....config import config as app_config
from ....ontology import OntologyManager
from ....ontology.core.namespace_manager import NamespaceManager
from ....ontology.query import InstanceQueryBuilder
from ...builders import OntologyFormBuilder
from ...parsers import GeometryDesignWriter
from ...sync_ui import push_saved_paths
from ..base.entity_selector import EntitySelectorConfig, EntitySelectorDialog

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

        # Tracks the URI of the design loaded via Load Existing (if any).
        # Set by load_existing(), cleared by clear(). Drives the Save-time
        # "you are overwriting a saved design" warning on the parent
        # widget.
        self._loaded_design_uri: str | None = None

        # Shared index over user_data/lattice_designs/ — fetched lazily
        # from the OntologyManager registry on the first Load Existing
        # click so cold app startup doesn't pay the parse cost.  The
        # registry handles re-scan after writer-side bumps.
        self.instance_query_builder: InstanceQueryBuilder | None = None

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
        # Drop the loaded-design tracker — a New action means the next
        # Save is a fresh design, not an edit of a previously loaded one.
        self._loaded_design_uri = None

    def loaded_design_uri(self) -> str | None:
        """Return the URI of the design last loaded via :meth:`load_existing`, or ``None``."""
        return self._loaded_design_uri

    def _ensure_index(self) -> int:
        """
        Fetch the shared design index lazily.

        Delegates to :meth:`OntologyManager.get_instance_index`, which
        caches the builder across activities and re-scans on
        ``disk_reload_count`` bumps from the lattice writers.  Returns
        the indexed-instance count for the design class, or ``0`` when
        the directory does not exist or the call raises.
        """
        try:
            self.instance_query_builder = self.ontology_manager.get_instance_index(
                app_config.lattice_designs_roots(), self.class_uri, "*.ttl",
            )
            stats = self.instance_query_builder.indexed_classes.get(self.class_uri)
            return stats["count"] if stats else 0
        except Exception as exc:
            logger.warning(
                "Could not build design index for %s: %s", self.class_uri, exc,
            )
            return 0

    def load_existing(self) -> bool:
        """
        Open the entity selector and populate the form from the picked design.

        Mirrors :meth:`SpecimenFormWidget.load_existing_specimen`:
        scopes the picker to this sub-form's design class, reads the
        full TTL via :meth:`InstanceQueryBuilder.load_full_instance_data`,
        and replays the data through :meth:`OntologyFormBuilder.set_form_data`.
        On success the design's URI is stashed on
        :attr:`_loaded_design_uri` so the parent widget can warn before
        overwriting at save time.

        Returns
        -------
        bool
            ``True`` when a design was loaded into the form; ``False``
            when the user cancelled or no designs exist for this family.
        """
        self._ensure_index()

        try:
            selector_config = EntitySelectorConfig.from_ontology(
                class_uri=self.class_uri,
                ontology_manager=self.ontology_manager,
                show_details_panel=True,
            )
        except Exception as exc:
            logger.error("Could not build selector config: %s", exc, exc_info=True)
            QMessageBox.warning(
                self, "Load Failed",
                f"Could not configure the design selector: {exc}",
            )
            return False

        data = EntitySelectorDialog.select_entity(
            config=selector_config,
            query_builder=self.instance_query_builder,
            ontology_manager=self.ontology_manager,
            title=f"Load Existing {self.class_uri.rsplit('#', 1)[-1]}",
            parent=self,
        )
        if not data:
            return False

        design_uri = data.get("uri")
        if not design_uri:
            logger.warning("Selector returned data without a uri: %r", data)
            return False

        # Reset the form before set_form_data — clears any prior values
        # and resets visibility state. Don't call clear() because it
        # also drops _loaded_design_uri (which we are about to set).
        if self.form_widget is not None:
            self.form_builder.clear_form(self.form_widget)
        if self.name_edit is not None:
            self.name_edit.setText(NamespaceManager.extract_local_name(design_uri))

        # Replay every persisted property through the form builder. The
        # builder ignores keys it doesn't recognise so the 'uri' /
        # 'name' / 'label' helper fields from the selector pass through
        # harmlessly.
        if self.form_widget is not None:
            try:
                self.form_builder.set_form_data(self.form_widget, data)
            except Exception as exc:
                logger.error(
                    "Failed to populate form for %s: %s", design_uri, exc,
                    exc_info=True,
                )
                QMessageBox.warning(
                    self, "Partial Load",
                    f"Loaded design {design_uri} but some fields could not "
                    f"be populated:\n\n{exc}",
                )

        self._loaded_design_uri = str(design_uri)
        return True

    def refresh_index(self) -> None:
        """
        Force a rescan of the designs folder on the next Load Existing.

        Bumps :attr:`OntologyManager.disk_reload_count` so every shared
        :class:`InstanceQueryBuilder` cache entry — not just this
        sub-form's — invalidates on the next read.  Used for the
        manual-refresh path; writer-side saves bump the counter
        themselves, so callers don't need to invoke this after a normal
        save flow.
        """
        self.ontology_manager.bump_disk_reload_count()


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
        self.content_splitter: QSplitter | None = None
        self.preview_edit: QPlainTextEdit | None = None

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

        # Tabs on the left, TTL preview pane on the right inside a
        # collapsible horizontal splitter — same shape as
        # IndividualManager so the preview surfaces feel uniform across
        # the catalog editor and the design editor.
        self.content_splitter = QSplitter(Qt.Orientation.Horizontal)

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
        self.content_splitter.addWidget(self.tabs)

        self.content_splitter.addWidget(self._build_preview_pane())

        # Preview pane visible at launch with a 60/40 form/preview
        # split. Left side (form) cannot be collapsed; right side
        # (preview) is collapsible by drag.
        self.content_splitter.setSizes([600, 400])
        self.content_splitter.setCollapsible(0, False)
        self.content_splitter.setCollapsible(1, True)
        layout.addWidget(self.content_splitter, stretch=1)

        self._build_status_bar(layout)

    def _build_preview_pane(self) -> QFrame:
        """Build the right-side TTL preview frame (label + read-only editor)."""
        frame = QFrame()
        pv_layout = QVBoxLayout(frame)
        pv_layout.setContentsMargins(8, 8, 8, 8)
        pv_layout.addWidget(QLabel("TTL Preview"))

        self.preview_edit = QPlainTextEdit()
        self.preview_edit.setReadOnly(True)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        self.preview_edit.setFont(mono)
        self.preview_edit.setPlaceholderText(
            "Click 'Preview TTL' on the toolbar to render the current form "
            "state. No validation is run — partial forms render as-is."
        )
        pv_layout.addWidget(self.preview_edit)
        return frame

    def _build_toolbar(self, parent_layout: QVBoxLayout) -> None:
        toolbar = QToolBar()
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)

        new_action = QAction("New", self)
        new_action.setShortcut("Ctrl+N")
        new_action.triggered.connect(self._on_new)
        toolbar.addAction(new_action)

        load_action = QAction("Load Existing", self)
        load_action.setShortcut("Ctrl+O")
        load_action.setToolTip(
            "Load a previously saved design ttl. Save will warn before "
            "overwriting the loaded design."
        )
        load_action.triggered.connect(self._on_load_existing)
        toolbar.addAction(load_action)

        toolbar.addSeparator()

        preview_action = QAction("Preview TTL", self)
        preview_action.setShortcut("Ctrl+P")
        preview_action.triggered.connect(self._on_preview)
        toolbar.addAction(preview_action)

        save_action = QAction("Save", self)
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self._on_save)
        toolbar.addAction(save_action)

        toolbar.addSeparator()

        delete_action = QAction("Delete", self)
        delete_action.setToolTip(
            "Permanently delete the loaded design's TTL. Blocked when a "
            "manufacturing or FEA model was built from it."
        )
        delete_action.triggered.connect(self._on_delete)
        toolbar.addAction(delete_action)

        parent_layout.addWidget(toolbar)

    def _on_load_existing(self) -> None:
        """Delegate to the active sub-form's :meth:`_DesignSubForm.load_existing`."""
        sub = self._active_form()
        try:
            loaded = sub.load_existing()
        except Exception as exc:
            self.logger.error("Load Existing failed: %s", exc, exc_info=True)
            QMessageBox.critical(self, "Load Failed", str(exc))
            return
        if loaded and self.status_label is not None:
            self.status_label.setText(
                f"Loaded design: {sub.loaded_design_uri()}"
            )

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
        if self.preview_edit is not None:
            self.preview_edit.clear()

    def _on_delete(self) -> None:
        """Permanently delete the loaded design's TTL.

        Acts on the design loaded via Load Existing on the active tab.
        Blocked — with the dependent model named — when any manufacturing
        or FEA model still lists the design via ``dyn:usedDesign``;
        deleting the design out from under a model would dangle that
        link.  The design TTL is located across both
        ``lattice_designs`` roots (syncable + restricted).
        """
        from ...parsers import rdf_core
        from ....ontology.query import models_using_design

        sub = self._active_form()
        design_uri = sub.loaded_design_uri()
        if not design_uri:
            QMessageBox.information(
                self, "No Design Loaded",
                "Load an existing design (Load Existing) before deleting.",
            )
            return

        name = NamespaceManager.extract_local_name(design_uri)
        ttl_path = next(
            (
                root / f"{name}.ttl"
                for root in app_config.lattice_designs_roots()
                if (root / f"{name}.ttl").exists()
            ),
            None,
        )
        if ttl_path is None:
            QMessageBox.warning(
                self, "Not On Disk",
                f"No design file found for '{name}'. Nothing to delete.",
            )
            return

        blockers = models_using_design(self.ontology_manager, design_uri)
        if blockers:
            ns = self.ontology_manager.namespace_manager
            names = "\n".join(
                f"  • {ns.extract_local_name(b.referrer_uri)}" for b in blockers
            )
            QMessageBox.warning(
                self, "Delete Blocked — Models Depend On This Design",
                "This design cannot be deleted because one or more models "
                f"were built from it:\n\n{names}\n\n"
                "Delete the dependent model(s) first, then retry.",
            )
            return

        reply = QMessageBox.question(
            self, "Confirm Delete Design",
            f"Permanently delete design '{name}'?\n\n"
            f"File: {ttl_path}\n\nThis cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        try:
            rdf_core.safe_delete_path(ttl_path)
        except Exception as exc:
            self.logger.error("Failed to delete design %s: %s", name, exc, exc_info=True)
            QMessageBox.critical(self, "Delete Failed", str(exc))
            return

        self.ontology_manager.bump_disk_reload_count()
        sub.clear()
        if self.preview_edit is not None:
            self.preview_edit.clear()
        if self.status_label is not None:
            self.status_label.setText(f"Deleted design '{name}'")
        QMessageBox.information(
            self, "Deleted", f"Design '{name}' was permanently deleted.",
        )

    def _on_preview(self) -> None:
        """Render the active tab's current form state as TTL in the right pane.

        Builds a candidate graph via the writer's ``build_*_graph``
        methods so the preview matches what would be written. **No SHACL
        validation** is run — the user can preview a partially-filled
        form to inspect serialisation. A blank design name is the only
        hard gate (the design URI requires it).
        """
        if self.preview_edit is None:
            return
        try:
            sub = self._active_form()
            name = sub.get_design_name() or "UnnamedDesign"
            form_data = sub.get_form_data()
            metadata = self._build_creation_metadata_silent()

            if sub is self.lattice_form:
                pd_uri = form_data.get(
                    "https://dynamat.utep.edu/ontology#hasPhaseDescription"
                )
                merged = dict(form_data)
                if metadata:
                    merged.update(metadata)
                graph = self.writer.build_lattice_design_graph_from_form_data(
                    form_data=merged,
                    name=name,
                    phase_description_uri=str(pd_uri) if pd_uri else None,
                )
            else:
                material_uri = form_data.get(
                    "https://dynamat.utep.edu/ontology#hasDesignMaterial"
                )
                graph = self.writer.build_monolithic_design_graph(
                    name=name,
                    material_uri=str(material_uri) if material_uri else None,
                    extra_metadata=metadata,
                )

            ttl = graph.serialize(format="turtle")
            self.preview_edit.setPlainText(ttl)

            # Un-collapse the preview pane if the user had hidden it.
            if self.content_splitter is not None:
                sizes = self.content_splitter.sizes()
                if sizes[-1] == 0:
                    total = sum(sizes) or self.content_splitter.width()
                    self.content_splitter.setSizes([total * 3 // 5, total * 2 // 5])

            if self.status_label is not None:
                self.status_label.setText(f"Preview rendered: {name}")
        except Exception as exc:
            self.logger.error("Preview failed: %s", exc, exc_info=True)
            QMessageBox.critical(self, "Preview Failed", str(exc))
            if self.status_label is not None:
                self.status_label.setText(f"Preview failed: {exc}")

    def _build_creation_metadata_silent(self) -> dict[str, str] | None:
        """Same shape as :meth:`_build_creation_metadata` but never prompts.

        Returns ``None`` when no user is selected so the preview path
        can render the design without a popup; the save path still
        guards on a real user via :meth:`_build_creation_metadata`.
        """
        from datetime import datetime

        current_user = None
        if self.main_window is not None and hasattr(self.main_window, "get_current_user"):
            current_user = self.main_window.get_current_user()
        if not current_user:
            return None
        return {
            "dyn:hasCreatedBy": str(current_user),
            "dyn:hasCreatedDate": datetime.now().isoformat(),
            "dyn:hasAppVersion": app_config.VERSION,
        }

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

            # Route by the design's material anchor: a monolithic
            # design's hasDesignMaterial or a lattice design's
            # hasPhaseDescription (whose phase materials are checked one
            # hop away).  Controlled → restricted design root, never
            # synced.
            from dynamat.ontology.query import lattice_designs_root_for_materials
            sub_data = sub.get_form_data()
            routing_uris = [
                sub_data.get("https://dynamat.utep.edu/ontology#hasPhaseDescription"),
                sub_data.get("https://dynamat.utep.edu/ontology#hasDesignMaterial"),
            ]
            output_dir = lattice_designs_root_for_materials(
                self.ontology_manager,
                [str(u) if u else None for u in routing_uris],
            )
            output_dir.mkdir(parents=True, exist_ok=True)

            # Two distinct save-time gates:
            # 1. Loaded-design overwrite warning — when the form was
            #    populated via Load Existing, surface the specific
            #    "you are editing a saved design" prompt regardless of
            #    whether the design name was changed (a name change is
            #    effectively Save As but the user may not realise it).
            # 2. Generic name-collision check — fires when a fresh design
            #    happens to clash with an existing filename. Cheap
            #    insurance against accidental clobber from typos.
            # Loaded-design overwrite gate fires only when the name is
            # unchanged from the loaded URI's local-name. If the user
            # renamed (Save As), fall through to the generic name-
            # collision check so the prompt matches what will actually
            # happen on disk.
            loaded_uri = sub.loaded_design_uri()
            is_overwrite_of_loaded = False
            if loaded_uri is not None:
                loaded_name = NamespaceManager.extract_local_name(loaded_uri)
                is_overwrite_of_loaded = (name == loaded_name)

            if is_overwrite_of_loaded:
                reply = QMessageBox.question(
                    self, "Overwrite Loaded Design?",
                    f"This form was populated from saved design "
                    f"'{loaded_name}'.\n\nSaving now will modify the on-disk "
                    f"ttl. Continue?",
                    QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Yes,
                    QMessageBox.StandardButton.Cancel,
                )
                if reply != QMessageBox.StandardButton.Yes:
                    if self.status_label is not None:
                        self.status_label.setText(
                            "Save cancelled — loaded design left untouched"
                        )
                    return

            # Confirm overwrite of an existing design so an accidental
            # name clash doesn't silently clobber prior work. Skipped
            # when the loaded-design gate already fired above.  The
            # clash check covers BOTH design roots — a name that exists
            # in the other (restricted vs syncable) root would produce
            # two same-named designs with different URIs in the union
            # index.
            target_path = output_dir / f"{name}.ttl"
            clashing = next(
                (
                    root / f"{name}.ttl"
                    for root in app_config.lattice_designs_roots()
                    if (root / f"{name}.ttl").exists()
                ),
                None,
            )
            if clashing is not None and clashing != target_path and not is_overwrite_of_loaded:
                QMessageBox.warning(
                    self, "Name In Use",
                    f"A design named '{name}.ttl' already exists in the "
                    f"{'restricted' if 'restricted' in str(clashing.parent).lower() else 'shared'} "
                    f"design tree:\n\n{clashing}\n\nPick a different name — "
                    f"designs must be uniquely named across both trees.",
                )
                if self.status_label is not None:
                    self.status_label.setText("Save cancelled — name in use in the other design tree")
                return
            if target_path.exists() and not is_overwrite_of_loaded:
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

            # Push the written design to the hub immediately (fail-soft,
            # background). push_saved_paths drops it when it routed to the
            # restricted design tree, which is never synced.
            push_saved_paths(self.main_window, f"design: save {name}", [target_path])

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
