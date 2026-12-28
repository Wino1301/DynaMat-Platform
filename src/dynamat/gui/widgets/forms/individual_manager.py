"""
Generic catalog-individual editor — Materials, Users, Equipment, etc.

Role
----
The application's "create or edit a catalog individual" surface for
any ontology class that has individuals (anything returned by
:meth:`OntologyManager.get_classes_with_individuals`).  Class selector
populates dynamically; the form regenerates per selected class via
:class:`OntologyFormBuilder`.  Saves go through the headless catalog
service (:func:`dynamat.services.catalog.save_individual`, the same
call ``dynamat catalog`` makes) to ``Config.USER_INDIVIDUALS_DIR /
{class_name}_individuals.ttl``; the editor then reloads the ontology so
the new individual appears in dropdowns elsewhere immediately, and
pushes the touched file to the hub.  Entries
carrying a truthy ``dyn:isExportControlled`` (materials only, per the
ontology) route to ``Config.RESTRICTED_INDIVIDUALS_DIR`` instead — the
local-only tree excluded from lab-hub sync; toggling the flag on edit
moves the entry between the two files (delete + fresh write).

Layout is a horizontal :class:`QSplitter` with the generated form on
the left and a read-only TTL preview pane on the right.  The preview
starts collapsed; the toolbar **Preview TTL** action renders the
current form state through
:meth:`IndividualWriter.build_individual_graph` and un-collapses the
pane.  What the user previews is byte-for-byte what gets written.

Save flow is form-validate → collect the form's values (the
widget-state strip of untouched provenanced rows) → ``save_individual``
(rules, provenance, URI, guards, routing, the SHACL gate, the write) →
reload + push.  Service errors and blocking SHACL violations are shown
before anything is written.

Load-existing flow opens :class:`LoadIndividualDialog` (scoped to the
current class), reads the chosen individual's properties via
:meth:`IndividualWriter.read_individual_data`, and populates the form
through :meth:`OntologyFormBuilder.set_form_data`.

The save rules that need no widget live in :mod:`dynamat.ontology.catalog`
(URI generation, export-control routing and the stored-entry lookup, the
bounds guard, the provenance strip and source check, the label / comment
triples, the stamps) and :mod:`dynamat.services.catalog` (the save
itself); the TTL preview uses the first.  What stays here is widget
state: reading the form, the widget-state strip pass, the dialogs, the
reload after a save and the hub push.

Ontology Terms
--------------
- ``dyn:User`` / ``dyn:Material`` / ``dyn:IncidentBar`` (and any
  catalog class) — typical targets
- ``dyn:hasName`` / ``dyn:hasMaterialCode`` / ``rdfs:label`` —
  primary URI-generation inputs
- ``dyn:hasFirstName`` / ``dyn:hasLastName`` — User-specific fallback

Related Modules
---------------
- :mod:`dynamat.gui.builders.ontology_form_builder` — supplies
  :class:`OntologyFormBuilder`
- :mod:`dynamat.gui.parsers.individual_writer` — supplies
  :class:`IndividualWriter` (build / read / validate / append / update
  / delete)
- :mod:`dynamat.ontology.manager` — supplies
  :meth:`get_classes_with_individuals` for the dropdown population
  and :meth:`reload_ontology` triggered after each save
- :mod:`dynamat.ontology.catalog` — the Qt-free save rules (URI, routing)
- :mod:`dynamat.services.catalog` — :func:`save_individual`, the save
"""

import logging
from pathlib import Path
from typing import Any, Dict

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction, QFont
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QSplitter,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from rdflib import Literal, URIRef
from rdflib.namespace import RDFS

from ...parsers import rdf_core
from ...sync_ui import push_saved_paths

from ....ontology import OntologyManager
from ....ontology import catalog
from ....services.catalog import save_individual as save_catalog_individual
from ...builders import OntologyFormBuilder
from ...parsers import IndividualWriter
from ..base.provenanced_quantity_value_widget import ProvenancedQuantityValueWidget

logger = logging.getLogger(__name__)


# Hardcoded RDF metadata language options.  Deliberate exception to the
# ontology-driven form pattern: rdfs:label / rdfs:comment are foreign-
# vocabulary properties that would crash the system if annotated on every
# class, so the widget owns this metadata band directly.  Ordering matches
# rough usage frequency for the lab.
RDF_METADATA_LANGUAGES: list[tuple[str, str | None]] = [
    ("English (en)", "en"),
    ("Spanish (es)", "es"),
    ("French (fr)", "fr"),
    ("German (de)", "de"),
    ("Chinese (zh)", "zh"),
    ("Japanese (ja)", "ja"),
    ("Portuguese (pt)", "pt"),
    ("No tag — xsd:string", None),
]

class IndividualManagerWidget(QWidget):
    """
    Generic catalog-individual editor for any ontology class with individuals.

    Composes a class-selector toolbar with toolbar actions for New /
    Load Existing / Save / Delete. The form body is regenerated by
    :class:`OntologyFormBuilder` whenever the user picks a different
    class. Save flows route through :class:`IndividualWriter` and
    trigger :meth:`OntologyManager.reload_ontology` so the new
    individual surfaces in dropdowns elsewhere immediately.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Active manager; supplies the class list, form metadata, and
        the reload hook.
    main_window : QMainWindow or None, optional
        Parent main window. Reserved for future provenance hookups
        (analogous to :class:`SpecimenFormWidget`); not currently used.
    parent : QWidget or None, optional
        Standard Qt parent.

    Attributes
    ----------
    ontology_manager : OntologyManager
        The active manager.
    form_builder : OntologyFormBuilder
        Per-class form builder (cached metadata).
    individual_writer : IndividualWriter
        TTL writer for catalog individuals.
    current_class_uri : str or None
        URI of the class the form is currently displaying, or ``None``.
    current_form_widget : QWidget or None
        The currently-rendered form, replaced on each class change.
    current_individual_uri : str or None
        URI of the loaded individual when in edit mode.
    is_edit_mode : bool
        ``True`` when editing an existing individual (Delete action
        becomes visible).
    individual_saved : pyqtSignal[str, str]
        Emitted as ``(class_uri, individual_uri)`` after a successful
        save.
    individual_loaded : pyqtSignal[str, dict]
        Emitted as ``(class_uri, data)`` when an existing individual
        is loaded for editing.
    ontology_reloaded : pyqtSignal
        Emitted after :meth:`OntologyManager.reload_ontology` succeeds.

    See Also
    --------
    SpecimenFormWidget : Sibling form for the dedicated specimen
        editing surface.
    """

    # Signals
    individual_saved = pyqtSignal(str, str)  # (class_uri, individual_uri)
    individual_loaded = pyqtSignal(str, dict)  # (class_uri, data)
    ontology_reloaded = pyqtSignal()

    def __init__(self, ontology_manager: OntologyManager, main_window=None, parent=None):
        super().__init__(parent)

        self.ontology_manager = ontology_manager
        self.main_window = main_window
        self.logger = logging.getLogger(__name__)

        # Initialize form builder.  IndividualManagerWidget is the only
        # caller that opts in to the cousin ProvenancedQuantityValueWidget
        # for QV properties annotated gui:requiresProvenance true --
        # everywhere else those properties render as plain QV (the
        # catalog editor authors values; other forms reference them).
        self.form_builder = OntologyFormBuilder(
            ontology_manager, provenance_enabled=True,
        )

        # Initialize individual writer
        self.individual_writer = IndividualWriter(ontology_manager)

        # State
        self.current_class_uri = None
        self.current_form_widget = None
        self.current_individual_uri = None  # Set when loading existing
        self.is_edit_mode = False

        # Hardcoded RDF metadata band — populated by _generate_form_for_class.
        self.metadata_group: QGroupBox | None = None
        self.label_edit: QLineEdit | None = None
        self.label_lang_combo: QComboBox | None = None
        self.comment_edit: QLineEdit | None = None
        self.comment_lang_combo: QComboBox | None = None

        # Hardcoded "Class Type" band — appears only when the selected class
        # has concrete subclasses (currently Material).  Combo selection
        # overrides the rdf:type written; output path / form layout still
        # follow the parent class.
        self.class_type_group: QGroupBox | None = None
        self.class_type_combo: QComboBox | None = None

        self._setup_ui()
        self._populate_class_selector()

        self.logger.info("Individual Manager initialized")

    def _setup_ui(self):
        """Setup the widget UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Create toolbar
        self._create_toolbar(layout)

        # Main content: form (left) | TTL preview (right), via collapsible splitter
        self.content_splitter = QSplitter(Qt.Orientation.Horizontal)

        self.content_frame = QFrame()
        self.content_layout = QVBoxLayout(self.content_frame)
        self.content_layout.setContentsMargins(10, 10, 10, 10)
        self.content_splitter.addWidget(self.content_frame)

        self.preview_frame = QFrame()
        preview_layout = QVBoxLayout(self.preview_frame)
        preview_layout.setContentsMargins(10, 10, 10, 10)
        preview_layout.addWidget(QLabel("TTL Preview"))
        self.preview_edit = QPlainTextEdit()
        self.preview_edit.setReadOnly(True)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        self.preview_edit.setFont(mono)
        self.preview_edit.setPlaceholderText(
            "Click 'Preview TTL' on the toolbar to render the current form state."
        )
        preview_layout.addWidget(self.preview_edit)
        self.content_splitter.addWidget(self.preview_frame)

        # Preview pane visible at launch with a 60/40 form/preview split so
        # the user sees it waiting on the Preview TTL trigger.  Right side
        # is collapsible by drag; left is not.
        self.content_splitter.setSizes([600, 400])
        self.content_splitter.setCollapsible(0, False)
        self.content_splitter.setCollapsible(1, True)
        layout.addWidget(self.content_splitter, 1)

        # Create status bar
        self._create_status_bar(layout)

    def _create_toolbar(self, parent_layout):
        """Create toolbar with class selector and actions"""
        toolbar = QToolBar()
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)

        # Class selector label
        class_label = QLabel("  Select Class: ")
        toolbar.addWidget(class_label)

        # Class selector dropdown
        self.class_combo = QComboBox()
        self.class_combo.setMinimumWidth(200)
        self.class_combo.currentIndexChanged.connect(self.on_class_selected)
        toolbar.addWidget(self.class_combo)

        toolbar.addSeparator()

        # New action
        new_action = QAction("New", self)
        new_action.setShortcut("Ctrl+N")
        new_action.triggered.connect(self.new_individual)
        toolbar.addAction(new_action)

        # Load existing action
        load_action = QAction("Load Existing", self)
        load_action.setShortcut("Ctrl+O")
        load_action.triggered.connect(self.load_existing_individual)
        toolbar.addAction(load_action)

        toolbar.addSeparator()

        # Preview TTL action
        preview_action = QAction("Preview TTL", self)
        preview_action.setShortcut("Ctrl+P")
        preview_action.triggered.connect(self.preview_ttl)
        toolbar.addAction(preview_action)

        # Save action
        save_action = QAction("Save", self)
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self.save_individual)
        toolbar.addAction(save_action)

        # Delete action (only visible in edit mode)
        self.delete_action = QAction("Delete", self)
        self.delete_action.triggered.connect(self.delete_individual)
        self.delete_action.setVisible(False)
        toolbar.addAction(self.delete_action)

        parent_layout.addWidget(toolbar)

    def _create_status_bar(self, parent_layout):
        """Create status bar"""
        self.status_bar = QFrame()
        self.status_bar.setFrameStyle(QFrame.Shape.StyledPanel)
        self.status_bar.setMaximumHeight(30)

        status_layout = QHBoxLayout(self.status_bar)
        status_layout.setContentsMargins(5, 2, 5, 2)

        # Status label
        self.status_label = QLabel("Select a class to begin")
        status_layout.addWidget(self.status_label)

        status_layout.addStretch()

        parent_layout.addWidget(self.status_bar)

    def _populate_class_selector(self):
        """Populate class selector from ontology"""
        try:
            self.class_combo.clear()
            self.class_combo.addItem("Select a class...", None)

            # Query ontology for classes with individuals
            classes = self.ontology_manager.get_classes_with_individuals()

            for class_info in classes:
                display_name = class_info['label']
                class_uri = class_info['uri']
                self.class_combo.addItem(display_name, class_uri)

            self.logger.info(f"Populated class selector with {len(classes)} classes")

        except Exception as e:
            self.logger.error(f"Failed to populate class selector: {e}", exc_info=True)
            QMessageBox.critical(
                self, "Error",
                f"Failed to load class list:\n\n{str(e)}"
            )

    def on_class_selected(self, index):
        """Handle class selection"""
        class_uri = self.class_combo.currentData()

        if not class_uri:
            self._clear_form_area()
            self.status_label.setText("Select a class to begin")
            return

        try:
            self.current_class_uri = class_uri
            self._generate_form_for_class(class_uri)

        except Exception as e:
            self.logger.error(f"Failed to handle class selection: {e}", exc_info=True)
            QMessageBox.critical(
                self, "Error",
                f"Failed to generate form:\n\n{str(e)}"
            )

    def _generate_form_for_class(self, class_uri: str):
        """Generate form for selected class"""
        try:
            self.logger.info(f"Generating form for class: {class_uri}")

            # Clear previous form
            self._clear_form_area()

            # Hardcoded "Class Type" band — only renders for parent classes
            # with concrete subclasses (e.g. Material).  Other classes leave
            # ``self.class_type_group`` as None and the rdf:type written is
            # the class_uri itself.
            self.class_type_group = self._build_class_type_group(class_uri)
            if self.class_type_group is not None:
                self.content_layout.addWidget(self.class_type_group)

            # Hardcoded "RDF Metadata" group at the top — see RDF_METADATA_LANGUAGES.
            self.metadata_group = self._build_rdf_metadata_group()
            self.content_layout.addWidget(self.metadata_group)

            # Build form using ontology form builder
            self.current_form_widget = self.form_builder.build_form(
                class_uri,
                parent=self.content_frame
            )

            self.content_layout.addWidget(self.current_form_widget)

            # Update status
            class_name = self._get_class_name(class_uri)
            self.status_label.setText(f"Ready to create {class_name}")

            # Reset state
            self.current_individual_uri = None
            self.is_edit_mode = False
            self.delete_action.setVisible(False)

            self.logger.info(f"Form generated successfully for {class_name}")

        except Exception as e:
            self.logger.error(f"Failed to generate form: {e}", exc_info=True)
            raise

    def _clear_form_area(self):
        """Clear the form area"""
        while self.content_layout.count():
            child = self.content_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        self.current_form_widget = None
        # Drop references to the hardcoded metadata sub-widgets so save /
        # preview don't reach into deleted Qt objects.
        self.metadata_group = None
        self.label_edit = None
        self.label_lang_combo = None
        self.comment_edit = None
        self.comment_lang_combo = None
        self.class_type_group = None
        self.class_type_combo = None

    def _build_rdf_metadata_group(self) -> QGroupBox:
        """Build the hardcoded 'RDF Metadata' group containing label + comment.

        Lives outside the ontology-driven form by design — see the
        module-level :data:`RDF_METADATA_LANGUAGES` comment for why.
        Each field carries its own language dropdown so label and
        comment can differ in locale.
        """
        group = QGroupBox("RDF Metadata")
        grid = QGridLayout(group)
        grid.setColumnStretch(1, 1)  # middle column (inputs) expands
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)

        # Row 0: Label (rdfs:label) — single-line edit + combo, all on one row.
        label_lbl = QLabel("Label (rdfs:label):")
        grid.addWidget(
            label_lbl, 0, 0,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
        )
        self.label_edit = QLineEdit()
        self.label_edit.setPlaceholderText("Human-readable display name")
        grid.addWidget(self.label_edit, 0, 1)
        self.label_lang_combo = self._make_language_combo()
        grid.addWidget(self.label_lang_combo, 0, 2)

        # Row 1: Comment (rdfs:comment) — same shape as the label row,
        # single-line QLineEdit + combo.  Multi-line comments are rare for
        # catalog entries; symmetry beats the extra rows.
        comment_lbl = QLabel("Comment (rdfs:comment):")
        grid.addWidget(
            comment_lbl, 1, 0,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
        )
        self.comment_edit = QLineEdit()
        self.comment_edit.setPlaceholderText("Optional short description")
        grid.addWidget(self.comment_edit, 1, 1)
        self.comment_lang_combo = self._make_language_combo()
        grid.addWidget(self.comment_lang_combo, 1, 2)

        return group

    def _build_class_type_group(self, class_uri: str) -> "QGroupBox | None":
        """Build the "Class Type" subclass-picker band, or ``None``.

        Returns ``None`` when *class_uri* has no concrete subclasses, in
        which case the band stays hidden and the rdf:type written by the
        save path is *class_uri* itself.  When subclasses exist (Material
        → AluminiumAlloy, SteelAlloy, Composite, Metal, Polymer), they are
        listed alphabetically by ``rdfs:label`` and the combo's selection
        becomes the rdf:type written.  The form layout and output path
        still follow the parent class.
        """
        subclasses = self._collect_concrete_subclasses(class_uri)
        if not subclasses:
            return None

        group = QGroupBox("Class Type")
        grid = QGridLayout(group)
        grid.setColumnStretch(1, 1)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)

        label = QLabel("Subclass (rdf:type):")
        grid.addWidget(
            label, 0, 0,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
        )
        combo = QComboBox()
        for sub_label, sub_uri in subclasses:
            combo.addItem(sub_label, sub_uri)
        combo.setCurrentIndex(0)
        grid.addWidget(combo, 0, 1)

        self.class_type_combo = combo
        return group

    def _collect_concrete_subclasses(self, class_uri: str) -> list[tuple[str, str]]:
        """List concrete subclasses of *class_uri* as ``(label, prefixed_uri)``.

        See Also
        --------
        dynamat.ontology.catalog.concrete_subclasses : The implementation.
        """
        return catalog.concrete_subclasses(self.ontology_manager, class_uri)

    def _resolve_actual_class_uri(self) -> str:
        """Return the rdf:type URI to write — combo selection if active.

        Falls back to :attr:`current_class_uri` when the class-type band is
        not present (i.e. for classes without concrete subclasses).
        """
        if self.class_type_combo is not None:
            data = self.class_type_combo.currentData()
            if data:
                return str(data)
        return self.current_class_uri

    def _clear_class_type_band(self) -> None:
        """Reset the class-type combo to its first item."""
        if self.class_type_combo is not None:
            self.class_type_combo.setCurrentIndex(0)

    def _provenanced_uris(self) -> list[str]:
        """Property URIs of the form's provenanced measurement widgets, in form order."""
        if not self.current_form_widget:
            return []
        return [
            w.property_uri
            for w in self.current_form_widget.findChildren(ProvenancedQuantityValueWidget)
            if w.property_uri
        ]

    def _strip_empty_provenanced_qvs(self, data: dict) -> dict:
        """Drop form-data entries the writer should not persist.

        Two passes, so the source check and the writer see only
        deliberate input:

        - **Pass A (widget state):** drop the keys whose cousin widget
          passes :meth:`ProvenancedQuantityValueWidget.is_empty` (value,
          uncertainty, source and citation all at their defaults).
        - **Pass B (data shape):** drop any provenanced measurement with
          ``value == 0.0`` and no ``source``
          (:func:`dynamat.ontology.catalog.strip_unfilled_provenanced`),
          whatever widget state is left; persisting it would claim, say,
          a zero wave speed.
        """
        if not self.current_form_widget or not data:
            return data
        empty_uris = {
            w.property_uri
            for w in self.current_form_widget.findChildren(ProvenancedQuantityValueWidget)
            if w.is_empty() and w.property_uri
        }
        if empty_uris:
            data = {k: v for k, v in data.items() if k not in empty_uris}
        return catalog.strip_unfilled_provenanced(data, self._provenanced_uris())

    def _populate_class_type(self, individual_uri: str) -> None:
        """Select the combo entry matching the individual's most-specific rdf:type.

        Skips when the band is absent.  When the individual has multiple
        ``rdf:type`` triples, prefers the most-specific subclass that
        appears in the combo.  Falls back to the first item when no match
        is found.
        """
        if self.class_type_combo is None:
            return

        from rdflib.namespace import RDF

        ns = self.ontology_manager.namespace_manager
        full_uri = ns.resolve_prefixed_uri(individual_uri)
        if full_uri is None:
            return

        ind_ref = URIRef(str(full_uri))
        types = {
            str(o) for o in self.ontology_manager.graph.objects(ind_ref, RDF.type)
        }

        for i in range(self.class_type_combo.count()):
            data = self.class_type_combo.itemData(i)
            if not data:
                continue
            resolved = ns.resolve_prefixed_uri(str(data))
            if resolved is not None and str(resolved) in types:
                self.class_type_combo.setCurrentIndex(i)
                return

    def _make_language_combo(self) -> QComboBox:
        """Build a language-tag QComboBox preloaded from RDF_METADATA_LANGUAGES."""
        combo = QComboBox()
        for label, code in RDF_METADATA_LANGUAGES:
            combo.addItem(label, code)
        combo.setCurrentIndex(0)  # Default to English.
        return combo

    def _rdf_metadata_triples(self, individual_uri: str) -> list[tuple]:
        """Compute ``rdfs:label`` / ``rdfs:comment`` triples from the metadata band.

        Blank fields are skipped; each field's language combo gives its
        tag (``None`` writes a plain ``xsd:string`` literal).

        See Also
        --------
        dynamat.ontology.catalog.rdf_metadata_triples : The implementation.
        """
        if not self.label_edit or not self.comment_edit:
            return []
        return catalog.rdf_metadata_triples(
            self.ontology_manager, individual_uri,
            label=self.label_edit.text(), label_lang=self.label_lang_combo.currentData(),
            comment=self.comment_edit.text(), comment_lang=self.comment_lang_combo.currentData(),
        )

    def _inject_rdf_metadata(self, graph, individual_uri: str) -> None:
        """Merge RDF metadata triples into *graph* in place.

        Thin wrapper over :meth:`_rdf_metadata_triples` used by the
        preview and SHACL-validation paths.
        """
        for triple in self._rdf_metadata_triples(individual_uri):
            graph.add(triple)

    def _clear_rdf_metadata_band(self) -> None:
        """Reset the hardcoded metadata band to its empty / default-language state."""
        if self.label_edit:
            self.label_edit.clear()
            self.label_lang_combo.setCurrentIndex(0)
        if self.comment_edit:
            self.comment_edit.clear()
            self.comment_lang_combo.setCurrentIndex(0)

    def _populate_rdf_metadata(self, individual_uri: str) -> None:
        """Populate the metadata band from existing rdfs:label / rdfs:comment triples.

        Walks ``ontology_manager.graph`` directly — symmetric with
        :meth:`IndividualWriter.read_individual_data`.  Picks the first
        literal of each predicate (catalog individuals are not expected
        to carry multiple labels / comments).
        """
        if not self.label_edit or not self.comment_edit:
            return

        individual_ref = rdf_core.resolve_uri(
            individual_uri, self.ontology_manager.namespace_manager,
        )
        graph = self.ontology_manager.graph

        for pred, target_edit, target_combo in (
            (RDFS.label, self.label_edit, self.label_lang_combo),
            (RDFS.comment, self.comment_edit, self.comment_lang_combo),
        ):
            for obj in graph.objects(individual_ref, pred):
                if isinstance(obj, Literal):
                    text = str(obj)
                    lang = obj.language  # None for xsd:string literals.
                    target_edit.setText(text)
                    # Match the lang to a combo entry; fall back to "no tag".
                    match_index = 0
                    for i, (_label, code) in enumerate(RDF_METADATA_LANGUAGES):
                        if code == lang:
                            match_index = i
                            break
                    target_combo.setCurrentIndex(match_index)
                    break  # only first literal per predicate

    def _get_class_name(self, class_uri: str) -> str:
        """Extract class name from URI (:func:`dynamat.ontology.catalog.class_local_name`)."""
        return catalog.class_local_name(class_uri)

    def new_individual(self):
        """Clear form for new individual"""
        if not self.current_form_widget:
            QMessageBox.warning(
                self, "No Form",
                "Please select a class first."
            )
            return

        try:
            self.form_builder.clear_form(self.current_form_widget)
            self._clear_rdf_metadata_band()
            self._clear_class_type_band()
            self.current_individual_uri = None
            self.is_edit_mode = False
            self.delete_action.setVisible(False)

            class_name = self._get_class_name(self.current_class_uri)
            self.status_label.setText(f"New {class_name}")

            self.logger.info("Form cleared for new individual")

        except Exception as e:
            self.logger.error(f"Failed to clear form: {e}", exc_info=True)
            QMessageBox.critical(self, "Error", f"Failed to clear form: {str(e)}")

    def load_existing_individual(self):
        """Load existing individual for editing.

        Opens :class:`LoadIndividualDialog` scoped to the current class,
        reads the chosen individual's properties via
        :meth:`IndividualWriter.read_individual_data`, populates the
        form through :meth:`OntologyFormBuilder.set_form_data`, and
        flips the widget into edit mode (Delete action becomes visible,
        Save will call ``update_individual``).
        """
        if not self.current_class_uri or not self.current_form_widget:
            QMessageBox.warning(
                self, "No Class Selected",
                "Please select a class first."
            )
            return

        dialog = LoadIndividualDialog(
            class_uri=self.current_class_uri,
            ontology_manager=self.ontology_manager,
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted or not dialog.selected_uri:
            return

        individual_uri = dialog.selected_uri
        try:
            data = self.individual_writer.read_individual_data(individual_uri)
            if not data:
                QMessageBox.warning(
                    self, "No Data",
                    f"No properties found for {individual_uri}."
                )
                return

            self.form_builder.clear_form(self.current_form_widget)
            self._clear_rdf_metadata_band()
            self._clear_class_type_band()
            # Hand the ontology-driven form only the properties it knows
            # about; the hardcoded metadata band (rdfs:label / rdfs:comment)
            # is populated separately from the graph below.
            form_data = {
                k: v for k, v in data.items()
                if k not in (str(RDFS.label), str(RDFS.comment))
            }
            ok = self.form_builder.set_form_data(self.current_form_widget, form_data)
            if not ok:
                self.logger.warning(
                    f"set_form_data reported partial population for {individual_uri}"
                )
            self._populate_rdf_metadata(individual_uri)
            self._populate_class_type(individual_uri)

            self.current_individual_uri = individual_uri
            self.is_edit_mode = True
            self.delete_action.setVisible(True)

            local = individual_uri.split("#")[-1]
            self.status_label.setText(f"Editing {local}")
            self.individual_loaded.emit(self.current_class_uri, data)
            self.logger.info(f"Loaded individual {individual_uri} for editing")

        except Exception as e:
            self.logger.error(f"Failed to load individual: {e}", exc_info=True)
            QMessageBox.critical(
                self, "Load Error",
                f"Failed to load individual:\n\n{str(e)}"
            )

    def preview_ttl(self):
        """Render the current form state as TTL in the right-side pane.

        Builds a candidate graph via
        :meth:`IndividualWriter.build_individual_graph` so the preview
        matches byte-for-byte what would be written.  Uses the same URI
        the save path would generate.  No validation is run — the user
        can preview a partially-filled form to inspect serialisation.
        """
        if not self.current_class_uri or not self.current_form_widget:
            QMessageBox.warning(
                self, "No Form",
                "Please select a class first."
            )
            return

        try:
            data = self.form_builder.get_form_data(self.current_form_widget)
            individual_uri = (
                self.current_individual_uri
                if self.is_edit_mode and self.current_individual_uri
                else self._generate_individual_uri(self.current_class_uri, data)
            )

            graph = self.individual_writer.build_individual_graph(
                class_uri=self._resolve_actual_class_uri(),
                individual_uri=individual_uri,
                form_data=data,
            )
            self._inject_rdf_metadata(graph, individual_uri)
            ttl = graph.serialize(format="turtle")
            self.preview_edit.setPlainText(ttl)

            # Un-collapse the preview pane if it was hidden.
            sizes = self.content_splitter.sizes()
            if sizes[1] == 0:
                total = sum(sizes) or self.content_splitter.width()
                self.content_splitter.setSizes([total * 3 // 5, total * 2 // 5])

            self.logger.info(f"Rendered TTL preview for {individual_uri}")

        except Exception as e:
            self.logger.error(f"Failed to render preview: {e}", exc_info=True)
            QMessageBox.critical(
                self, "Preview Error",
                f"Failed to render TTL preview:\n\n{str(e)}"
            )

    def save_individual(self):
        """
        Save the form through the headless catalog save service.

        The editor validates its widgets, collects their values (the
        widget-state strip drops untouched provenanced rows), adds the
        Class Type selection and the RDF Metadata band, and calls
        :func:`dynamat.services.catalog.save_individual` (``dry_run=False``),
        so the GUI writes exactly the entry ``dynamat catalog`` writes
        from the same values: rules re-derived, the source-required check
        and the measurement provenance stamps, the URI and the duplicate /
        bounds guards, export-control routing (and the move when the flag
        flips), the record stamps, a bounds card's value checksum (not a
        form field), the SHACL gate.  A loaded entry is an
        update (``current_individual_uri``), anything else a create.  With
        no active user the save is refused before the service runs,
        except for ``dyn:User`` / ``dyn:Laboratory`` (bootstrap).  After a
        write the editor reloads the ontology and pushes the touched
        file(s) to the hub; the service does neither.
        """
        if not self.current_class_uri or not self.current_form_widget:
            QMessageBox.warning(
                self, "No Form",
                "Please select a class first."
            )
            return

        try:
            errors = self.form_builder.validate_form(self.current_form_widget)
            if errors:
                self._show_validation_errors(errors)
                return

            current_user = self._current_user()
            class_name = self._get_class_name(self.current_class_uri)
            if not current_user and class_name not in catalog.USER_INDEPENDENT_CLASSES:
                QMessageBox.warning(
                    self, "No Active User",
                    "Please select an active user before saving.\n\n"
                    "Every catalog entry records who authored it "
                    "(dyn:hasCreatedBy / dyn:hasModifiedBy).  The active "
                    "user is set from the action panel in the main window."
                )
                self.status_label.setText("Active user required")
                return

            mode = "update" if self.is_edit_mode and self.current_individual_uri else "create"
            self.status_label.setText("Saving...")
            result = save_catalog_individual(
                self.current_class_uri, self._service_values(), current_user,
                mode=mode, dry_run=False, ontology_manager=self.ontology_manager,
            )
            for note in result.warnings:
                self.logger.info(f"Save note: {note}")
            if result.errors:
                QMessageBox.warning(
                    self, "Cannot Save",
                    "The entry was not saved:\n\n"
                    + "\n".join(f"- {error}" for error in result.errors),
                )
                self.status_label.setText("Save blocked")
                return
            if not result.written:
                self._show_shacl_violations(result.gate)
                self.status_label.setText("SHACL validation failed")
                return

            individual_uri = result.individual_uri
            mode_text = "created" if mode == "create" else "updated"

            # Reload ontology (CRITICAL for making new individual available)
            self.logger.info("Reloading ontology to include new individual...")
            self.ontology_manager.reload_ontology()

            self.individual_saved.emit(self.current_class_uri, individual_uri)
            self.ontology_reloaded.emit()
            self.status_label.setText(f"{class_name} {mode_text} successfully")
            QMessageBox.information(
                self, "Success",
                f"{class_name} {mode_text} successfully!\n\n"
                f"URI: {individual_uri}\n"
                f"File: {result.ttl_path}\n\n"
                f"The new individual is now available in dropdowns."
            )

            self.current_individual_uri = individual_uri
            self.is_edit_mode = True
            self.delete_action.setVisible(True)
            self.logger.info(f"Individual {mode_text}: {individual_uri}")

            # Push the touched catalog file(s) to the hub now, fail-soft and
            # in the background (restricted-tree paths are dropped by the
            # helper); an export-control move touched two files.
            self._push_catalog_change(
                mode_text, class_name, individual_uri,
                [p for p in (result.ttl_path, result.moved_from) if p is not None],
            )

        except Exception as e:
            self.logger.error(f"Failed to save individual: {e}", exc_info=True)
            self.status_label.setText("Save failed")
            QMessageBox.critical(
                self, "Save Error",
                f"Failed to save individual:\n\n{str(e)}\n\n"
                f"See log for details."
            )

    def _current_user(self) -> str | None:
        """The active user from ``main_window.get_current_user()``, or ``None``."""
        if self.main_window is None or not hasattr(self.main_window, "get_current_user"):
            return None
        try:
            return self.main_window.get_current_user() or None
        except Exception as exc:
            self.logger.warning(f"Failed to read active user: {exc}")
            return None

    def _service_values(self) -> dict[str, Any]:
        """
        The form as :func:`dynamat.services.catalog.save_individual` input.

        The widgets' values after the widget-state strip, without the
        measurement stamps (``contributor`` / ``created``: the service
        stamps them), plus the Class Type selection (``"rdf:type"``), the
        RDF Metadata band (``"rdfs:label"`` / ``"rdfs:comment"`` with
        their language tags) and, for a loaded entry, its ``"uri"``.
        """
        data = self.form_builder.get_form_data(self.current_form_widget)
        data = self._strip_empty_provenanced_qvs(data)
        values: dict[str, Any] = {
            prop: ({k: v for k, v in value.items() if k not in ("contributor", "created")}
                   if isinstance(value, dict) else value)
            for prop, value in data.items()
        }
        values["rdf:type"] = self._resolve_actual_class_uri()
        if self.label_edit is not None and self.label_edit.text().strip():
            values["rdfs:label"] = {"text": self.label_edit.text(),
                                    "lang": self.label_lang_combo.currentData()}
        if self.comment_edit is not None and self.comment_edit.text().strip():
            values["rdfs:comment"] = {"text": self.comment_edit.text(),
                                      "lang": self.comment_lang_combo.currentData()}
        if self.is_edit_mode and self.current_individual_uri:
            values["uri"] = self.current_individual_uri
        return values

    def _push_catalog_change(
        self, mode_text: str, class_name: str, individual_uri: str,
        paths: list[Path],
    ) -> None:
        """
        Hand a saved/deleted catalog file to the hub-sync helper.

        Soft-skips when there is no main window or the window has no
        ``push_data_change`` (sync disabled / not wired) — the change
        still lands locally and the launch/exit retry will carry it.  The
        actual commit + push runs in the background, fail-soft; this only
        builds the commit message and delegates.
        """
        if not paths:
            return
        local = self.ontology_manager.namespace_manager.extract_local_name(
            str(individual_uri)
        )
        push_saved_paths(
            self.main_window, f"catalog: {mode_text} {class_name} {local}", paths
        )

    def delete_individual(self):
        """Delete current individual"""
        if not self.current_individual_uri:
            return

        reply = QMessageBox.question(
            self, "Confirm Delete",
            f"Are you sure you want to delete this individual?\n\n"
            f"URI: {self.current_individual_uri}\n\n"
            f"This action cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )

        if reply != QMessageBox.StandardButton.Yes:
            return

        try:
            deleted_uri = self.current_individual_uri
            # Find the file that actually holds the individual — it may
            # live in the restricted tree if its export-control flag was
            # set at last save.
            output_path = self._locate_individual_file(
                self.current_class_uri, self.current_individual_uri
            ) or self._get_output_path(self.current_class_uri)

            self.individual_writer.delete_individual(
                individual_uri=self.current_individual_uri,
                output_path=output_path
            )

            # Reload ontology
            self.ontology_manager.reload_ontology()
            self.ontology_reloaded.emit()

            class_name = self._get_class_name(self.current_class_uri)
            QMessageBox.information(
                self, "Deleted",
                f"{class_name} deleted successfully."
            )

            # Clear form
            self.new_individual()

            self.logger.info(f"Individual deleted: {deleted_uri}")

            # Push the catalog-file edit (the removed triples) to the hub;
            # fail-soft and background, restricted paths dropped.
            self._push_catalog_change("deleted", class_name, deleted_uri, [output_path])

        except Exception as e:
            self.logger.error(f"Failed to delete individual: {e}", exc_info=True)
            QMessageBox.critical(
                self, "Delete Error",
                f"Failed to delete individual:\n\n{str(e)}"
            )

    def _generate_individual_uri(self, class_uri: str, form_data: Dict[str, Any]) -> str:
        """Generate the URI for a new individual of *class_uri*.

        The bar class comes from the Class Type combo
        (:meth:`_resolve_actual_class_uri`) and the label strategy reads
        the RDF Metadata band.

        See Also
        --------
        dynamat.ontology.catalog.generate_individual_uri : The strategy chain.
        """
        return catalog.generate_individual_uri(
            self.ontology_manager, class_uri, form_data,
            actual_class_uri=self._resolve_actual_class_uri(),
            label=self.label_edit.text() if self.label_edit else None,
        )

    def _get_output_path(
        self, class_uri: str, form_data: Dict[str, Any] | None = None
    ) -> Path:
        """Determine output file path for class, routing by export-control flag.

        See Also
        --------
        dynamat.ontology.catalog.individual_output_path : The routing.
        """
        return catalog.individual_output_path(self.ontology_manager, class_uri, form_data)

    def _locate_individual_file(self, class_uri: str, individual_uri: str) -> Path | None:
        """Return the individuals file that actually contains *individual_uri*.

        See Also
        --------
        dynamat.ontology.catalog.locate_individual_file : The lookup.
        """
        return catalog.locate_individual_file(self.ontology_manager, class_uri, individual_uri)

    def _show_shacl_violations(self, result):
        """Surface SHACL violations from a ValidationResult to the user."""
        lines = ["SHACL validation found issues that block save:\n"]
        for issue in result.violations[:20]:
            lines.append(f"• {issue.get_display_message()}")
        if len(result.violations) > 20:
            lines.append(f"... and {len(result.violations) - 20} more")
        QMessageBox.warning(self, "SHACL Validation Failed", "\n".join(lines))

    def _show_validation_errors(self, errors: Dict[str, list]):
        """Show validation errors to user"""
        error_msg = "Please fix the following errors:\n\n"

        for field_uri, field_errors in errors.items():
            # Extract field name from URI
            if "#" in field_uri:
                field_name = field_uri.split("#")[-1]
            elif ":" in field_uri:
                field_name = field_uri.split(":")[-1]
            else:
                field_name = field_uri

            error_msg += f"• {field_name}:\n"
            for error in field_errors:
                error_msg += f"  - {error}\n"
            error_msg += "\n"

        QMessageBox.warning(self, "Validation Errors", error_msg)
        self.status_label.setText("Validation failed")


class LoadIndividualDialog(QDialog):
    """
    Modal picker listing every existing individual of one ontology class.

    Populated from
    :meth:`OntologyManager.domain_queries.get_instances_of_class` using
    the full class URI; rows show ``label (local-name)`` and store the
    full individual URI as item data.  The accepted URI is exposed via
    :attr:`selected_uri`.

    Parameters
    ----------
    class_uri : str
        Prefixed or full URI of the class to list instances of.
    ontology_manager : OntologyManager
        Active manager; provides namespace resolution and the SPARQL
        domain-query surface.
    parent : QWidget or None, optional
        Standard Qt parent.

    Attributes
    ----------
    selected_uri : str or None
        Full URI of the chosen individual after :meth:`accept`; ``None``
        until the user accepts.
    """

    def __init__(self, class_uri: str, ontology_manager: OntologyManager, parent=None):
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.class_uri = class_uri
        self.selected_uri: str | None = None

        class_local = class_uri.split("#")[-1].split(":")[-1]
        self.setWindowTitle(f"Load Existing {class_local}")
        self.resize(420, 360)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"Select a {class_local} to load:"))

        self.list_widget = QListWidget()
        self.list_widget.itemDoubleClicked.connect(self._on_double_click)
        layout.addWidget(self.list_widget, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._populate()

    def _populate(self):
        full_class_uri = str(
            self.ontology_manager.namespace_manager.resolve_prefixed_uri(self.class_uri)
        )
        instances = self.ontology_manager.domain_queries.get_instances_of_class(
            full_class_uri
        )
        for inst in instances:
            uri = inst["uri"]
            local = uri.split("#")[-1]
            display = f"{inst['name']}  ({local})" if inst.get("name") else local
            item = QListWidgetItem(display)
            item.setData(Qt.ItemDataRole.UserRole, uri)
            self.list_widget.addItem(item)

        if self.list_widget.count() > 0:
            self.list_widget.setCurrentRow(0)

    def _on_double_click(self, _item):
        self.accept()

    def accept(self):
        item = self.list_widget.currentItem()
        if item is not None:
            self.selected_uri = item.data(Qt.ItemDataRole.UserRole)
        super().accept()
