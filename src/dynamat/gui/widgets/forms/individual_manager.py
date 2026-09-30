"""
Generic catalog-individual editor — Materials, Users, Equipment, etc.

Role
----
The application's "create or edit a catalog individual" surface for
any ontology class that has individuals (anything returned by
:meth:`OntologyManager.get_classes_with_individuals`).  Class selector
populates dynamically; the form regenerates per selected class via
:class:`OntologyFormBuilder`.  Saves route through
:class:`IndividualWriter` to ``Config.USER_INDIVIDUALS_DIR /
{class_name}_individuals.ttl`` and trigger an ontology reload so the
new individual appears in dropdowns elsewhere immediately.  Entries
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

Save flow is form-validate → ``build_individual_graph`` →
:meth:`IndividualWriter.validate_individual_graph` (SHACL) → write +
reload.  Blocking SHACL violations are surfaced through
:meth:`_show_shacl_violations` before any file write.

Load-existing flow opens :class:`LoadIndividualDialog` (scoped to the
current class), reads the chosen individual's properties via
:meth:`IndividualWriter.read_individual_data`, and populates the form
through :meth:`OntologyFormBuilder.set_form_data`.

URI generation for new individuals follows a small priority chain:
``dyn:hasName`` if present, then class-specific patterns (User: first
+ last name, Material: ``dyn:hasMaterialCode``), then ``rdfs:label``,
then the first non-empty string field, then a timestamp fallback.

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

from ....config import config
from ....ontology import OntologyManager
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

# Class names whose individuals omit the class prefix in the generated URI.
# Matches the established convention for materials (dyn:Al6061_T6,
# dyn:SS316) over the strain-gauge convention (dyn:StrainGauge_SG_001).
# When the form's selector points at one of these classes, Strategy 0/1/3/4/5
# in :meth:`IndividualManagerWidget._generate_individual_uri` drop the
# "{ClassName}_" prefix.
NO_CLASS_PREFIX_CLASSES = {"Material", "SpecimenBatchID", "JCParameterBounds"}

# Class names exempt from the active-user-required check at save time.
# These are bootstrap classes that may need to be authored before any
# User individual exists — on first run with empty user_individuals.ttl,
# the user cannot pre-select themselves to author either a User or the
# Laboratory they belong to.  Any class outside this set blocks save
# when main_window.get_current_user() returns None.
USER_INDEPENDENT_CLASSES = {"User", "Laboratory"}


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

        Walks ``rdfs:subClassOf+`` transitively, then sorts by label.
        Concrete here means "any class in the chain except *class_uri*
        itself" — the parent is excluded so the combo never offers the
        abstract parent as a save target (matching the user-confirmed
        decision that Material entries must be subclass-typed).
        """
        from rdflib.namespace import RDFS

        ns = self.ontology_manager.namespace_manager
        full_uri = ns.resolve_prefixed_uri(class_uri)
        if full_uri is None:
            return []

        parent_ref = URIRef(str(full_uri))
        graph = self.ontology_manager.graph

        seen: set[URIRef] = set()

        def walk(current: URIRef) -> None:
            for s, _, _ in graph.triples((None, RDFS.subClassOf, current)):
                if isinstance(s, URIRef) and s not in seen:
                    seen.add(s)
                    walk(s)

        walk(parent_ref)

        items: list[tuple[str, str]] = []
        dyn_ns = str(ns.DYN)
        for sub in seen:
            labels = list(graph.objects(sub, RDFS.label))
            display = str(labels[0]) if labels else str(sub).split("#")[-1]
            sub_str = str(sub)
            prefixed = (
                f"dyn:{sub_str[len(dyn_ns):]}"
                if sub_str.startswith(dyn_ns)
                else sub_str
            )
            items.append((display, prefixed))

        items.sort(key=lambda x: x[0].lower())
        return items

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

    def _stamp_provenance_widgets(self) -> None:
        """Stamp contributor + created on every ProvenancedQuantityValueWidget.

        Walks the current form for cousin-widget instances and applies
        the active user URI from ``main_window.get_current_user()`` as
        ``dc:contributor`` and ``date.today()`` as ``dc:created``.
        Missing main_window or no-selected-user yields a soft skip:
        contributor stays empty, save proceeds.  Called from
        :meth:`save_individual` just before form data extraction.
        """
        if not self.current_form_widget:
            return

        from datetime import date

        contributor_uri = None
        if self.main_window is not None and hasattr(self.main_window, "get_current_user"):
            try:
                contributor_uri = self.main_window.get_current_user()
            except Exception as exc:
                self.logger.warning(f"Failed to read active user: {exc}")

        today = date.today()
        for widget in self.current_form_widget.findChildren(
            ProvenancedQuantityValueWidget
        ):
            if contributor_uri:
                widget.setContributor(contributor_uri)
            # Only stamp created when the widget has no prior date (load
            # path populates _created via setData); preserves the
            # original creation date on edit-save.
            if widget._created is None:
                widget._created = today

    def _collect_missing_source_fields(self, data: dict) -> list[str]:
        """Return display labels of provenanced QVs in *data* lacking ``source``.

        Source category is required for every catalog measurement that
        survives :meth:`_strip_empty_provenanced_qvs` — by that point
        the writer is committed to emitting a ``qudt:QuantityValue``
        BNode for the property, so it needs a ``dc:source`` to anchor.

        Walks the form for every
        :class:`ProvenancedQuantityValueWidget`, restricts attention to
        widgets whose ``property_uri`` is still a key in *data*, and
        collects the URI local-name of those whose payload has no
        ``source`` field.  Driving the predicate from the post-strip
        dict (rather than the widget tree) guarantees the validator and
        the eventual writer never disagree on which properties need
        provenance.

        Empty list ⇒ form is OK to save.
        """
        if not self.current_form_widget or not data:
            return []

        missing: list[str] = []
        for widget in self.current_form_widget.findChildren(
            ProvenancedQuantityValueWidget
        ):
            if not widget.property_uri:
                continue
            entry = data.get(widget.property_uri)
            if entry is None:
                continue
            # `entry` is the QV-shaped dict produced by getData().  When
            # the user selected a source category, getData() puts it
            # under the "source" key (omitted otherwise).
            if isinstance(entry, dict) and entry.get("source"):
                continue
            label = widget.property_uri.split("#")[-1]
            missing.append(label)
        return missing

    def _strip_empty_provenanced_qvs(self, data: dict) -> dict:
        """Drop form-data entries the writer should not persist.

        Two-pass strip so the validator and writer can rely on the
        resulting dict carrying only deliberate user input:

        - **Pass A (widget-state):** remove keys whose cousin widget
          passes :meth:`ProvenancedQuantityValueWidget.is_empty` —
          every editable surface at its default (value/uncertainty 0,
          no source, no citation).  Cheap fast-path for the common
          "user never touched this row" case.
        - **Pass B (data-shape):** belt-and-suspenders for whatever
          Pass A missed.  Drop any provenanced-QV entry whose payload
          has ``value == 0.0`` AND no ``source`` key.  Even with
          residual widget state, a zero-value QV without a source
          carries no user-meaningful information and would land as a
          falsely-zero BNode (e.g. claiming a material has zero wave
          speed) — strip rather than persist.

        Without these passes a newly authored Material with only
        density + modulus filled in would persist as having e.g. zero
        specific heat, zero JC coefficients, all flagged as
        deliberate-zero to downstream readers.
        """
        if not self.current_form_widget or not data:
            return data

        # Pass A: widget-state strip.  Match by property_uri (both the
        # form-data keys and widget.property_uri carry the full URI).
        empty_uris = {
            w.property_uri
            for w in self.current_form_widget.findChildren(
                ProvenancedQuantityValueWidget
            )
            if w.is_empty() and w.property_uri
        }
        if empty_uris:
            data = {k: v for k, v in data.items() if k not in empty_uris}

        # Pass B: data-shape strip.  Restrict to URIs that belong to a
        # provenanced cousin on the form so plain QV / literal entries
        # are left untouched.
        provenanced_uris = {
            w.property_uri
            for w in self.current_form_widget.findChildren(
                ProvenancedQuantityValueWidget
            )
            if w.property_uri
        }
        stripped: dict = {}
        for key, value in data.items():
            if key not in provenanced_uris:
                stripped[key] = value
                continue
            if isinstance(value, dict) and value.get("value") == 0.0 and "source" not in value:
                # Zero value with no source — user did not fill this row
                # in a way that warrants a persistent QV BNode.
                continue
            stripped[key] = value
        return stripped

    def _stamp_entity_metadata(self, data: dict, individual_uri: str) -> bool:
        """Stamp ``dyn:hasCreatedBy`` / ``hasCreatedDate`` / ``hasAppVersion``
        on first save; ``dyn:hasModifiedBy`` / ``hasModifiedDate`` on update
        while preserving the original creation triples.

        Mirrors the pattern established by
        :class:`SpecimenFormWidget.save_specimen` so every dyn:Entity
        instance the GUI authors carries consistent provenance metadata.
        Mutates *data* in place — catalog writers consume the dict
        directly via :func:`rdf_core.add_value_to_graph`.

        Behaviour:
        - Active user is read from ``main_window.get_current_user()``.
        - When no user is selected and the current class is **not** in
          :data:`USER_INDEPENDENT_CLASSES` (currently ``dyn:User`` and
          ``dyn:Laboratory``), returns ``False`` — the caller
          (save_individual) surfaces a blocking dialog and aborts the
          save.  Those classes are the bootstrap exceptions: on a fresh
          install the first User and the Lab they belong to have to be
          authored before any User exists to attribute to.
        - When the current class **is** in :data:`USER_INDEPENDENT_CLASSES`
          and no active user is selected, the stamp is skipped silently
          (bootstrap-safe); returns ``True``.
        - New individuals get ``hasCreatedBy`` / ``hasCreatedDate`` /
          ``hasAppVersion``.
        - Edits read the existing creation triples back via
          :meth:`IndividualWriter.read_individual_data` and re-inject
          them so the create-author / create-date are preserved through
          the update-individual rewrite cycle (which removes every
          non-type triple before re-writing).  ``hasModifiedBy`` /
          ``hasModifiedDate`` are added; ``hasAppVersion`` is refreshed
          to the current build.

        Returns
        -------
        bool
            ``True`` when metadata was stamped or skipped per the User
            bootstrap exception; ``False`` when the save should abort
            because no active user is selected.
        """
        from datetime import datetime

        current_user = None
        if self.main_window is not None and hasattr(self.main_window, "get_current_user"):
            try:
                current_user = self.main_window.get_current_user()
            except Exception as exc:
                self.logger.warning(f"Failed to read active user for metadata stamp: {exc}")

        # Bootstrap exception: on a fresh install the first User and the
        # Lab they belong to must be authored before any active user is
        # selectable.  USER_INDEPENDENT_CLASSES lists the catalog classes
        # that may bypass the stamp; any other class blocks the save.
        class_local = self._get_class_name(self.current_class_uri or "")
        is_bootstrap_class = class_local in USER_INDEPENDENT_CLASSES

        if not current_user:
            if is_bootstrap_class:
                self.logger.info(
                    f"Authoring dyn:{class_local} without active-user stamp — "
                    "bootstrap exception applied."
                )
                return True
            self.logger.warning(
                f"No active user selected — save blocked for dyn:{class_local}."
            )
            return False

        now_iso = datetime.now().isoformat()
        app_version = getattr(config, "VERSION", "unknown")

        if self.is_edit_mode and self.current_individual_uri:
            # Preserve original creation metadata.  Re-read from disk
            # (via the in-memory graph) rather than relying on form
            # state, since the cousin / plain widgets do not surface
            # these properties on the form.
            try:
                existing = self.individual_writer.read_individual_data(
                    self.current_individual_uri,
                )
            except Exception as exc:
                self.logger.warning(
                    f"Failed to re-read existing entity metadata: {exc}"
                )
                existing = {}

            DYN = str(self.ontology_manager.namespace_manager.DYN)
            for prop_local in ("hasCreatedBy", "hasCreatedDate", "hasAppVersion"):
                key = f"{DYN}{prop_local}"
                if key in existing and existing[key]:
                    data[key] = existing[key]
            # An individual authored before the stamps were required may
            # have none to preserve; dyn:ProvenanceStampRequiredShape requires
            # them, so credit this edit as its creation.
            data.setdefault(f"{DYN}hasCreatedBy", current_user)
            data.setdefault(f"{DYN}hasCreatedDate", now_iso)

            data[f"{DYN}hasModifiedBy"] = current_user
            data[f"{DYN}hasModifiedDate"] = now_iso
            # Refresh app version on every edit so the modification
            # records the build that performed it.
            data[f"{DYN}hasAppVersion"] = app_version
            self.logger.info(
                f"Stamped modification metadata (user={current_user})"
            )
        else:
            DYN = str(self.ontology_manager.namespace_manager.DYN)
            data[f"{DYN}hasCreatedBy"] = current_user
            data[f"{DYN}hasCreatedDate"] = now_iso
            data[f"{DYN}hasAppVersion"] = app_version
            self.logger.info(
                f"Stamped creation metadata (user={current_user})"
            )

        return True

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

        Blank fields are skipped per the append-mode convention.
        Language codes pulled from each field's combo (``None`` selects
        the plain ``xsd:string`` literal form).  Returns a list of
        ``(subject, predicate, object)`` tuples ready to merge into a
        graph or pass through ``IndividualWriter.write_individual``'s
        ``extra_triples`` parameter.
        """
        if not self.label_edit or not self.comment_edit:
            return []

        individual_ref = rdf_core.resolve_uri(
            individual_uri, self.ontology_manager.namespace_manager,
        )
        triples: list[tuple] = []

        label_text = self.label_edit.text().strip()
        if label_text:
            label_lang = self.label_lang_combo.currentData()
            triples.append(
                (individual_ref, RDFS.label, Literal(label_text, lang=label_lang))
            )

        comment_text = self.comment_edit.text().strip()
        if comment_text:
            comment_lang = self.comment_lang_combo.currentData()
            triples.append(
                (individual_ref, RDFS.comment, Literal(comment_text, lang=comment_lang))
            )

        return triples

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
        """Extract class name from URI"""
        if "#" in class_uri:
            return class_uri.split("#")[-1]
        elif ":" in class_uri:
            return class_uri.split(":")[-1]
        else:
            return class_uri

    def _qv_value_in_unit(self, entry: Any, to_unit_uri: str) -> float | None:
        """Return the numeric value from a QV dict converted to *to_unit_uri*.

        Used by the URI generators that compose imperial / metric segments
        from form-data dicts.  The form widget's ``value`` field is in
        whatever unit the user picked on the unit combo (could be inches,
        mm, cm, ...).  Without converting first, a user who selects
        inches and types ``0.375`` would have the URI generator treat
        ``0.375`` as if it were millimetres — emitting nonsense URIs
        like ``dyn:StrikerBar_SC350_0in_0015in`` for what should be a
        9.525 mm diameter.

        Parameters
        ----------
        entry : Any
            A QV dict (``{'value': float, 'unit': str, ...}``) or a bare
            scalar.  Bare scalars are returned unchanged (no unit
            information available; programmatic callers / tests pass
            them already in the target unit).
        to_unit_uri : str
            Target unit URI (e.g. ``unit:MilliM`` full form).

        Returns
        -------
        float or None
            Converted value, or ``None`` when the entry is missing /
            non-numeric / has an unknown unit.
        """
        if isinstance(entry, dict):
            raw = entry.get("value")
            if raw is None:
                return None
            try:
                raw = float(raw)
            except (TypeError, ValueError):
                return None
            source_unit = entry.get("unit", "")
            if not source_unit or source_unit == to_unit_uri:
                return raw
            try:
                from dynamat.ontology.qudt import QUDTConverter
                converter = QUDTConverter(self.ontology_manager.qudt_manager)
                return converter.convert(raw, source_unit, to_unit_uri)
            except Exception:
                self.logger.warning(
                    "Unit conversion failed for URI generator: "
                    f"{raw} {source_unit} -> {to_unit_uri}; "
                    "falling back to raw value"
                )
                return raw
        try:
            return float(entry) if entry is not None else None
        except (TypeError, ValueError):
            return None

    def _material_code_for_uri(self, material_uri: str) -> str | None:
        """Look up ``dyn:hasMaterialCode`` for a Material individual.

        Used by the PhaseDescription URI generator (Strategy 2C) to
        compose deterministic class-prefixed URIs from the selected
        phase materials.  Returns the lang-stripped code on hit, the
        Material's URI local-name as a fallback when the lookup misses
        (every shipped Material has a code, but the fallback keeps the
        URI generator robust against partially-annotated test data),
        or ``None`` when the input does not resolve to anything in the
        ontology graph.
        """
        if not material_uri or not self.ontology_manager:
            return None
        try:
            DYN = "https://dynamat.utep.edu/ontology#"
            subj = URIRef(material_uri)
            code = self.ontology_manager.graph.value(
                subj, URIRef(f"{DYN}hasMaterialCode")
            )
            if code is not None:
                return str(code)
            # Fallback: URI local-name (every Material gets a code in
            # practice, but unannotated test individuals should still
            # produce a usable URI rather than abort the save).
            if "#" in material_uri:
                return material_uri.split("#")[-1]
            return material_uri.split("/")[-1] or None
        except Exception as exc:
            self.logger.warning(
                f"Failed to resolve hasMaterialCode for {material_uri}: {exc}"
            )
            return None

    def _conflicting_bounds_card(self, form_data: Dict[str, Any]) -> str | None:
        """Return an existing JCParameterBounds card targeting the same material.

        Enforces one Level-2 (target-material) bounds set per material:
        the JC optimisation corridor is a single curated artefact per
        material, so a second card for the same ``dyn:hasTargetMaterial``
        is rejected at save time.  The Level-1 class fallback
        (``dyn:MetalJCBounds``, keyed on ``dyn:hasMaterialClass`` with no
        target) is the deliberate exception and is never flagged.

        Excludes only the card actually being edited
        (:attr:`current_individual_uri`, which is ``None`` on a new save).
        That distinction matters because the derived URI for a target is
        deterministic (``dyn:A356_JCBounds`` for A356): a *new* card for a
        material that already has one must be caught here rather than
        silently overwriting the existing card at the same URI, while
        re-saving the loaded card is allowed.

        Parameters
        ----------
        form_data : dict
            Extracted form data; read for ``dyn:hasTargetMaterial``.

        Returns
        -------
        str or None
            Full URI of the conflicting card, or ``None`` when the class
            is not ``JCParameterBounds``, no target is set, or the target
            is unclaimed by any other card.
        """
        if self._get_class_name(self.current_class_uri) != "JCParameterBounds":
            return None

        DYN = "https://dynamat.utep.edu/ontology#"
        target = form_data.get(
            "dyn:hasTargetMaterial", form_data.get(f"{DYN}hasTargetMaterial")
        )
        if not target:
            return None

        ns = self.ontology_manager.namespace_manager
        target_ref = rdf_core.resolve_uri(str(target), ns)
        self_ref = (
            rdf_core.resolve_uri(str(self.current_individual_uri), ns)
            if self.current_individual_uri
            else None
        )
        pred = URIRef(f"{DYN}hasTargetMaterial")

        for subj in self.ontology_manager.graph.subjects(pred, target_ref):
            if subj != self_ref:
                return str(subj)
        return None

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
        """Save individual to TTL file"""
        if not self.current_class_uri or not self.current_form_widget:
            QMessageBox.warning(
                self, "No Form",
                "Please select a class first."
            )
            return

        try:
            # Validate form
            errors = self.form_builder.validate_form(self.current_form_widget)
            if errors:
                self._show_validation_errors(errors)
                return

            # Provenance: stamp contributor (from active user) + created
            # date on every cousin widget before extracting form data so
            # the dict that flows into the writer carries the provenance
            # metadata.  Soft-stamp: missing user yields empty contributor;
            # save still proceeds.
            self._stamp_provenance_widgets()

            # Get form data, then strip empty provenanced-QV entries so
            # we don't persist zero-everything BNodes for measurements
            # the user did not fill.  Strip must run before the
            # source-required check so the validator and the writer
            # agree on which properties get persisted — otherwise a
            # widget that will be stripped can still block save by
            # demanding a source the writer would never have asked for.
            data = self.form_builder.get_form_data(self.current_form_widget)
            data = self._strip_empty_provenanced_qvs(data)

            # Source-category required check.  Every provenanced-QV
            # property that survived the strip must carry a non-empty
            # dc:source.  Walks the post-strip dict (not the widget
            # tree) so the predicate matches the writer's emission
            # rule exactly.
            missing_sources = self._collect_missing_source_fields(data)
            if missing_sources:
                QMessageBox.warning(
                    self, "Missing Provenance",
                    "Source category is required for every catalog measurement you filled in.\n\n"
                    "Please select a source (Literature / User / Experimental) "
                    "on the following field(s):\n\n"
                    + "\n".join(f"  • {name}" for name in missing_sources)
                )
                self.status_label.setText("Provenance source required")
                return

            if not data:
                QMessageBox.warning(
                    self, "Empty Form",
                    "Please fill in at least one field before saving."
                )
                return

            # Generate URI
            if self.is_edit_mode and self.current_individual_uri:
                individual_uri = self.current_individual_uri
            else:
                individual_uri = self._generate_individual_uri(self.current_class_uri, data)

            # One Level-2 bounds set per material: block a save that would
            # create a second JCParameterBounds card for a target material
            # that already has one.  The optimisation corridor is a single
            # curated artefact per material; a duplicate would shadow it
            # (and, since the URI derives from the target, silently
            # overwrite it).  The Level-1 class fallback (dyn:MetalJCBounds)
            # is the deliberate exception and is never flagged.
            conflict = self._conflicting_bounds_card(data)
            if conflict:
                ns_mgr = self.ontology_manager.namespace_manager
                conflict_local = ns_mgr.extract_local_name(conflict)
                target_local = ns_mgr.extract_local_name(
                    str(data.get("dyn:hasTargetMaterial")
                        or data.get(f"{self.ontology_manager.DYN}hasTargetMaterial"))
                )
                QMessageBox.warning(
                    self, "Bounds Already Exist",
                    f"A JC parameter bounds set already exists for "
                    f"{target_local} ({conflict_local}).\n\n"
                    "Keep one corridor per material — load and edit the "
                    "existing entry instead of creating a second."
                )
                self.status_label.setText("Duplicate bounds target")
                return

            # Determine output path — routes to the restricted
            # (local-only) individuals tree when the form carries a
            # truthy dyn:isExportControlled.
            output_path = self._get_output_path(self.current_class_uri, form_data=data)

            # Entity provenance stamp (dyn:hasCreatedBy / hasCreatedDate /
            # hasAppVersion on new, hasModifiedBy / hasModifiedDate on
            # edit while preserving the original creation triples).
            # Runs after the edit-mode branch above so the read-existing
            # path sees the correct individual URI.  Returns False when
            # no active user is selected for a class outside the
            # USER_INDEPENDENT_CLASSES bootstrap allowlist — block the
            # save with a friendly message.
            if not self._stamp_entity_metadata(data, individual_uri):
                QMessageBox.warning(
                    self, "No Active User",
                    "Please select an active user before saving.\n\n"
                    "Every catalog entry records who authored it "
                    "(dyn:hasCreatedBy / dyn:hasModifiedBy).  The active "
                    "user is set from the action panel in the main window."
                )
                self.status_label.setText("Active user required")
                return

            # SHACL validation against the candidate graph (including the
            # hardcoded RDF metadata band so violations on label/comment
            # surface here rather than after the file write).
            actual_class_uri = self._resolve_actual_class_uri()
            candidate_graph = self.individual_writer.build_individual_graph(
                class_uri=actual_class_uri,
                individual_uri=individual_uri,
                form_data=data,
            )
            self._inject_rdf_metadata(candidate_graph, individual_uri)
            shacl_result = self.individual_writer.validate_individual_graph(candidate_graph)
            if shacl_result.has_blocking_issues():
                self._show_shacl_violations(shacl_result)
                self.status_label.setText("SHACL validation failed")
                return

            # Save individual
            self.status_label.setText("Saving...")

            rdf_metadata_triples = self._rdf_metadata_triples(individual_uri)

            # Track a prior on-disk location when an export-control toggle
            # moves the individual between the syncable and restricted
            # trees, so the syncable-side deletion is committed too.
            moved_from: Path | None = None

            if self.is_edit_mode and self.current_individual_uri:
                # The on-disk file follows the export-control flag at
                # LAST save; if the flag was toggled in this edit the
                # individual must move between the syncable and the
                # restricted individuals file (delete + fresh write),
                # not be updated in place.
                previous_path = self._locate_individual_file(
                    self.current_class_uri, self.current_individual_uri
                )
                if previous_path is not None and previous_path != output_path:
                    moved_from = previous_path
                    self.individual_writer.delete_individual(
                        individual_uri=self.current_individual_uri,
                        output_path=previous_path,
                    )
                    self.individual_writer.write_individual(
                        class_uri=actual_class_uri,
                        individual_uri=individual_uri,
                        form_data=data,
                        output_path=output_path,
                        extra_triples=rdf_metadata_triples,
                    )
                else:
                    # Update existing — pass the resolved class so a combo
                    # change (e.g. Metal → AluminiumAlloy) is reflected on disk.
                    self.individual_writer.update_individual(
                        individual_uri=self.current_individual_uri,
                        form_data=data,
                        output_path=output_path,
                        extra_triples=rdf_metadata_triples,
                        class_uri=actual_class_uri,
                    )
                mode_text = "updated"
            else:
                # Create new
                self.individual_writer.write_individual(
                    class_uri=actual_class_uri,
                    individual_uri=individual_uri,
                    form_data=data,
                    output_path=output_path,
                    extra_triples=rdf_metadata_triples,
                )
                mode_text = "created"

            # Reload ontology (CRITICAL for making new individual available)
            self.logger.info("Reloading ontology to include new individual...")
            self.ontology_manager.reload_ontology()

            # Signal success
            self.individual_saved.emit(self.current_class_uri, individual_uri)
            self.ontology_reloaded.emit()

            class_name = self._get_class_name(self.current_class_uri)
            self.status_label.setText(f"{class_name} {mode_text} successfully")

            QMessageBox.information(
                self, "Success",
                f"{class_name} {mode_text} successfully!\n\n"
                f"URI: {individual_uri}\n"
                f"File: {output_path}\n\n"
                f"The new individual is now available in dropdowns."
            )

            # Update state
            self.current_individual_uri = individual_uri
            self.is_edit_mode = True
            self.delete_action.setVisible(True)

            self.logger.info(f"Individual {mode_text}: {individual_uri}")

            # Push the touched catalog file(s) to the hub immediately so
            # the edit does not sit unsynced until app exit.  Fail-soft
            # and background; restricted-tree paths are dropped by the
            # helper.  Both the new location and any prior location (on an
            # export-control move) are staged.
            self._push_catalog_change(
                mode_text, class_name, individual_uri,
                [p for p in (output_path, moved_from) if p is not None],
            )

        except ValueError as e:
            # Duplicate URI or other validation error
            self.logger.warning(f"Validation error: {e}")
            self.status_label.setText("Save failed")
            QMessageBox.warning(
                self, "Validation Error",
                str(e)
            )

        except Exception as e:
            self.logger.error(f"Failed to save individual: {e}", exc_info=True)
            self.status_label.setText("Save failed")
            QMessageBox.critical(
                self, "Save Error",
                f"Failed to save individual:\n\n{str(e)}\n\n"
                f"See log for details."
            )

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
        """Generate URI for individual based on class and data.

        Strategy chain (first match wins):

        2. **Class-specific patterns** — tried FIRST so the composed
           URI is canonical for classes whose identity is the field
           combination (User: hasFirstName+hasLastName; Material:
           hasMaterialCode; PhaseDescription: composed from the two
           phase materials' hasMaterialCode + volume-fraction
           percentages, e.g. ``dyn:PhaseDescription_SS316_33_A356_66``;
           PulseShaper: material code + integer mm diameter + integer
           µm thickness, e.g. ``dyn:PulseShaper_CU101_3mm_381um``;
           IncidentBar / StrikerBar / TransmissionBar: material code +
           imperial length (ft when integer-feet, else in) + 4-digit
           thousandths-of-inch diameter, e.g.
           ``dyn:IncidentBar_SC350_8ft_0375in`` — preserves the lab's
           existing bar-stock cataloguing convention).
           SpecimenBatchID has no class-specific pattern — it relies on
           Strategies 0 / 3 (rdfs:label sanitised) since the URI IS the
           batch identifier; an earlier hasBatchID-driven Strategy 2D
           was removed as a third source-of-truth that could drift from
           URI / label.  Any class-specific branch that cannot compose
           (missing field, lookup failure, value coercion error) falls
           through to the label-driven strategies below.
        0. rdfs:label from the hardcoded RDF Metadata band.  Fallback
           for classes without a class-specific pattern, and for
           class-specific classes when the canonical fields are
           incomplete.  Sanitised to keep only alphanumerics +
           underscore so the URI stays well-formed.
        1. dyn:hasName from form_data (legacy — rarely seen now that
           catalog individuals drop hasName per the StrainGauge
           precedent).
        3. rdfs:label in form_data (legacy — the metadata-band path
           in Strategy 0 makes this rarely reachable, but harmless
           to keep for programmatic callers).
        4. First non-empty string field.
        5. Timestamp fallback.

        Ordering rationale: the class-specific URI is the canonical
        identity that every other instance references (e.g.
        ``dyn:hasPulseShaper dyn:PulseShaper_CU101_3mm_381um``).
        rdfs:label is a human-readable display.  Letting a free-text
        label override the canonical pattern caused real URIs like
        ``dyn:PulseShaper_testing_pulse_shaper_indv_manager`` —
        unrecoverable without an explicit migration.  Reordered
        2026-05-26 after the first PulseShaper authored through the
        editor surfaced the regression.

        Classes listed in :data:`NO_CLASS_PREFIX_CLASSES` (Material) omit
        the ``{ClassName}_`` URI prefix so the URI matches the existing
        material convention (``dyn:Al6061_T6``, not
        ``dyn:Material_Al6061_T6``).
        """
        import re
        class_name = self._get_class_name(class_uri)
        # Strip the class prefix entirely for classes whose individuals
        # are conventionally named after the label / code only.
        prefix = "" if class_name in NO_CLASS_PREFIX_CLASSES else f"{class_name}_"

        # Strategy 2: Class-specific patterns.  Try these FIRST so the
        # composed URI is canonical for classes whose identity is the
        # field combination (User: first+last; Material: hasMaterialCode;
        # PhaseDescription: phase materials + fractions; PulseShaper:
        # material + diameter + thickness).  Any class-specific branch
        # that cannot compose (missing field, lookup failure, value
        # coercion error) falls through to the label-driven strategies
        # below — that keeps the new-instance flow forgiving while
        # ensuring the canonical pattern wins when the user has filled
        # the required fields.
        if class_name == "User":
            first = form_data.get("dyn:hasFirstName", form_data.get("https://dynamat.utep.edu/ontology#hasFirstName", ""))
            last = form_data.get("dyn:hasLastName", form_data.get("https://dynamat.utep.edu/ontology#hasLastName", ""))
            if first and last:
                return f"dyn:User_{first}{last}".replace(" ", "")

        elif class_name == "Material":
            code_keys = [
                "dyn:hasMaterialCode",
                "https://dynamat.utep.edu/ontology#hasMaterialCode"
            ]
            for key in code_keys:
                if key in form_data and form_data[key]:
                    code = str(form_data[key]).replace(" ", "_")
                    return f"dyn:{code}"

        elif class_name == "PulseShaper":
            # Compose URI from material code + integer mm diameter + integer
            # um thickness so the user-facing convention stays clean:
            # dyn:PulseShaper_CU101_3mm_381um.  Reads hasMaterial ->
            # hasMaterialCode, hasOriginalDiameter (-> mm), hasThickness
            # (-> mm).  Values are normalised to mm via
            # :meth:`_qv_value_in_unit` so the URI is unit-stable even
            # when the user picks a non-default unit on the spinbox.
            # Falls through to Strategy 3 (rdfs:label) if any field is
            # missing, the material lookup fails, or value coercion fails.
            DYN = "https://dynamat.utep.edu/ontology#"
            MM = "http://qudt.org/vocab/unit/MilliM"

            def _kv(local: str):
                return form_data.get(
                    f"dyn:{local}", form_data.get(f"{DYN}{local}")
                )

            mat = _kv("hasMaterial")
            diam = self._qv_value_in_unit(_kv("hasOriginalDiameter"), MM)
            thick = self._qv_value_in_unit(_kv("hasThickness"), MM)

            if mat and diam is not None and thick is not None:
                mat_code = self._material_code_for_uri(str(mat))
                if mat_code:
                    try:
                        diam_mm = int(round(diam))
                        thick_um = int(round(thick * 1000))
                    except (TypeError, ValueError):
                        diam_mm = thick_um = None
                    if diam_mm is not None and thick_um is not None:
                        return (
                            f"dyn:PulseShaper_"
                            f"{mat_code}_{diam_mm}mm_{thick_um}um"
                        )

        elif class_name in ("Bar", "IncidentBar", "StrikerBar", "TransmissionBar"):
            # Compose URI from material code + imperial length + imperial
            # diameter so new bar individuals match the lab's existing
            # cataloguing convention (dyn:IncidentBar_SC350_8ft_0375in).
            # Length: integer-feet when divisible by 12, else integer-
            # inches (8ft, 12in, 18in, 6ft).  Diameter: 4-digit
            # zero-padded thousandths-of-inch ("0375in" for 0.375").
            #
            # Subclass dispatch: the class selector shows only dyn:Bar;
            # the user picks the concrete subclass via the Class Type
            # combo (same pattern as Material -> AluminiumAlloy/...).
            # When invoked with the parent ``"Bar"`` we resolve the
            # combo selection via _resolve_actual_class_uri to pick
            # the {ClassName} segment of the URI.  When invoked
            # directly with a subclass name (test path, programmatic
            # callers) we use it as-is.
            #
            # Reads hasMaterial -> hasMaterialCode, hasOriginalDiameter
            # (mm), hasOriginalLength (mm).  Falls through to label
            # strategies if any field is missing or value coercion fails.
            DYN = "https://dynamat.utep.edu/ontology#"
            MM = "http://qudt.org/vocab/unit/MilliM"

            def _kv(local: str):
                return form_data.get(
                    f"dyn:{local}", form_data.get(f"{DYN}{local}")
                )

            def _length_to_imperial(mm: float) -> str:
                """Render a length in mm as the lab's imperial segment.

                The lab orders bar stock in inches.  Long bars (>= 2ft
                AND divisible by 12 inches) get the feet abbreviation;
                everything else stays in inches.  The 2ft threshold
                matches the pre-catalog-editor convention: striker
                bars at 12in / 18in stayed in inches, while incident /
                transmission bars at 72in / 96in (and longer) switched
                to ft.  Examples (post-mm-to-inch conversion via
                25.4 mm/in):
                    304.8 -> 12in,  457.2 -> 18in,
                    1828.8 -> 6ft,  2438.4 -> 8ft.
                """
                inches = mm / 25.4
                int_in = int(round(inches))
                if int_in >= 24 and int_in % 12 == 0:
                    return f"{int_in // 12}ft"
                return f"{int_in}in"

            def _diameter_to_imperial(mm: float) -> str:
                """Render a diameter in mm as 4-digit zero-padded
                thousandths-of-inch (URI-safe form of the lab's
                fractional-inch stock spec).  9.525 -> '0375in'."""
                inches = mm / 25.4
                thousandths = int(round(inches * 1000))
                return f"{thousandths:04d}in"

            # Resolve subclass when invoked with the parent dyn:Bar.
            if class_name == "Bar":
                resolved_uri = self._resolve_actual_class_uri()
                resolved = (
                    self._get_class_name(resolved_uri) if resolved_uri else None
                )
                uri_class_name = (
                    resolved
                    if resolved in ("IncidentBar", "StrikerBar", "TransmissionBar")
                    else None
                )
            else:
                uri_class_name = class_name

            mat = _kv("hasMaterial")
            diam = self._qv_value_in_unit(_kv("hasOriginalDiameter"), MM)
            length = self._qv_value_in_unit(_kv("hasOriginalLength"), MM)

            if uri_class_name and mat and diam is not None and length is not None:
                mat_code = self._material_code_for_uri(str(mat))
                if mat_code:
                    try:
                        length_seg = _length_to_imperial(length)
                        diam_seg = _diameter_to_imperial(diam)
                    except (TypeError, ValueError):
                        length_seg = diam_seg = None
                    if length_seg and diam_seg:
                        return (
                            f"dyn:{uri_class_name}_"
                            f"{mat_code}_{length_seg}_{diam_seg}"
                        )

        elif class_name == "PhaseDescription":
            # Compose URI from the two phase materials' hasMaterialCode +
            # volume-fraction percentages so new PhaseDescriptions match
            # the existing fixture convention
            # (dyn:PhaseDescription_SS316_33_A356_66).  Falls through to
            # Strategy 3 (rdfs:label) if any of the four fields is missing
            # or a material lookup fails — gives the user a sensible
            # escape hatch.
            DYN = "https://dynamat.utep.edu/ontology#"

            def _kv(local: str):
                return form_data.get(
                    f"dyn:{local}", form_data.get(f"{DYN}{local}")
                )

            p1_mat = _kv("hasPhase1Material")
            p2_mat = _kv("hasPhase2Material")
            p1_frac = _kv("hasPhase1VolumeFraction")
            p2_frac = _kv("hasPhase2VolumeFraction")

            if p1_mat and p2_mat and p1_frac is not None and p2_frac is not None:
                p1_code = self._material_code_for_uri(str(p1_mat))
                p2_code = self._material_code_for_uri(str(p2_mat))
                if p1_code and p2_code:
                    try:
                        p1_pct = int(round(float(p1_frac) * 100))
                        p2_pct = int(round(float(p2_frac) * 100))
                    except (TypeError, ValueError):
                        p1_pct = p2_pct = None
                    if p1_pct is not None and p2_pct is not None:
                        return (
                            f"dyn:PhaseDescription_"
                            f"{p1_code}_{p1_pct}_{p2_code}_{p2_pct}"
                        )

        elif class_name == "JCParameterBounds":
            # Compose URI from the bounds identity, matching the existing
            # fixture convention exactly:
            #   Level 2 (hasTargetMaterial set) -> dyn:{TargetLocalName}_JCBounds
            #       (dyn:A356_JCBounds, dyn:SS316_JCBounds, dyn:Al6061_T6_JCBounds)
            #   Level 1 (hasMaterialClass only)  -> dyn:{ClassLocalName}JCBounds
            #       (dyn:MetalJCBounds)
            # NOTE: keyed on the material's URI *local-name*, NOT
            # hasMaterialCode — Al6061_T6's code is "AL6061T6" but the
            # shipped card is dyn:Al6061_T6_JCBounds; the local name
            # reproduces all three existing Level-2 URIs.  Class is in
            # NO_CLASS_PREFIX_CLASSES so the prefix is empty.  Falls
            # through to the label strategies when neither identity field
            # is set.
            DYN = "https://dynamat.utep.edu/ontology#"

            def _kv(local: str):
                return form_data.get(
                    f"dyn:{local}", form_data.get(f"{DYN}{local}")
                )

            def _local_name(uri: str) -> str:
                return str(uri).split("#")[-1].split("/")[-1]

            target = _kv("hasTargetMaterial")
            mat_class = _kv("hasMaterialClass")

            if target:
                seg = _local_name(target)
                if seg:
                    return f"dyn:{seg}_JCBounds"
            if mat_class:
                seg = _local_name(mat_class)
                if seg:
                    return f"dyn:{seg}JCBounds"

        # Strategy 0: rdfs:label from the hardcoded RDF Metadata band.
        # Runs AFTER class-specific composition so Strategy 2 wins when
        # the user has filled the canonical-identity fields; runs HERE
        # (before Strategy 3 / 4) so a typed label still drives the URI
        # for classes that lack a class-specific pattern.
        if self.label_edit and self.label_edit.text().strip():
            raw = self.label_edit.text().strip()
            # Sanitise: spaces -> _, hyphens -> _, drop anything else
            # that isn't alphanumeric or underscore so the URI stays
            # well-formed.
            sanitised = re.sub(r"[^A-Za-z0-9_]", "_", raw.replace(" ", "_").replace("-", "_"))
            sanitised = re.sub(r"_+", "_", sanitised).strip("_")
            if sanitised:
                return f"dyn:{prefix}{sanitised}"

        # Strategy 1: Use dyn:hasName if available (legacy — rarely seen
        # now that hasName is dropped from catalog individuals per the
        # StrainGauge precedent).
        name_keys = [
            "dyn:hasName",
            "https://dynamat.utep.edu/ontology#hasName"
        ]

        for key in name_keys:
            if key in form_data and form_data[key]:
                name = str(form_data[key]).replace(" ", "_").replace("-", "_")
                return f"dyn:{prefix}{name}"

        # Strategy 3: Use rdfs:label
        label_keys = ["rdfs:label", "http://www.w3.org/2000/01/rdf-schema#label"]
        for key in label_keys:
            if key in form_data and form_data[key]:
                label = str(form_data[key]).replace(" ", "_").replace("-", "_")
                return f"dyn:{prefix}{label}"

        # Strategy 4: Generic fallback (use first non-empty field)
        for key, value in form_data.items():
            if value and isinstance(value, str) and value.strip():
                clean_value = value.strip()[:20].replace(" ", "_").replace("-", "_")
                return f"dyn:{prefix}{clean_value}"

        # Last resort: use timestamp
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"dyn:{prefix}{timestamp}"

    def _individuals_filename(self, class_uri: str) -> str:
        """Return the snake_case individuals filename for *class_uri*.

        Filenames follow the platform's snake_case convention so
        ``dyn:StrainGauge`` lands in ``strain_gauge_individuals.ttl``
        rather than ``straingauge_individuals.ttl``.  The legacy
        ``class_name.lower()`` shape was producing single-word names
        for multi-word classes; this regex inserts an underscore
        before each internal uppercase letter before lowercasing.
        """
        import re
        class_name = self._get_class_name(class_uri)
        # Two-pass CamelCase -> snake_case so acronym runs survive:
        # "DAQChannelConfig" -> "daq_channel_config".  Pass 1 splits
        # acronym/word boundaries (DAQChannel -> DAQ_Channel); pass 2
        # splits lower-to-upper transitions.
        step1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", class_name)
        snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", step1).lower()
        return f"{snake}_individuals.ttl"

    @staticmethod
    def _form_export_flag(form_data: Dict[str, Any]) -> bool:
        """Read the ``dyn:isExportControlled`` checkbox state from form data.

        Form-data keys appear in prefixed or full-URI form depending on
        the builder path, so both spellings are checked.  Values may be
        ``bool`` (checkbox) or a string literal after a load round-trip.
        """
        for key in (
            "dyn:isExportControlled",
            "https://dynamat.utep.edu/ontology#isExportControlled",
        ):
            value = form_data.get(key)
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                return value.strip().lower() == "true"
        return False

    def _form_references_controlled_material(self, form_data: Dict[str, Any]) -> bool:
        """Return ``True`` when any URI-valued field links to a controlled material.

        The derived-individual closure rule: a ``dyn:SpecimenBatchID``
        carrying ``dyn:hasMaterial`` → controlled material, or a
        ``dyn:PhaseDescription`` whose ``hasPhase1/2Material`` is
        flagged, must itself live in the restricted individuals file —
        its triples reference the controlled URI.  Predicate-agnostic:
        every URI-shaped string value (scalar or list element) is
        flag-checked, so future material-link properties are covered
        without touching this method.
        """
        from dynamat.ontology.query import is_material_export_controlled
        from dynamat.ontology import NamespaceManager

        candidates: list[str] = []
        for value in form_data.values():
            items = value if isinstance(value, list) else [value]
            for item in items:
                if isinstance(item, str) and (
                    NamespaceManager.looks_like_uri(item) or item.startswith("dyn:")
                ):
                    candidates.append(item)
        return any(
            is_material_export_controlled(self.ontology_manager, uri)
            for uri in candidates
        )

    def _get_output_path(
        self, class_uri: str, form_data: Dict[str, Any] | None = None
    ) -> Path:
        """Determine output file path for class, routing by export-control flag.

        A truthy ``dyn:isExportControlled`` in *form_data* — or any
        URI-valued field referencing a controlled material (batches,
        phase descriptions) — routes the file into
        ``Config.RESTRICTED_INDIVIDUALS_DIR``, the local-only tree
        excluded from lab-hub sync, so a controlled material's catalog
        entry and everything that links to it never share a file with
        syncable individuals.
        """
        filename = self._individuals_filename(class_uri)
        if form_data is not None and (
            self._form_export_flag(form_data)
            or self._form_references_controlled_material(form_data)
        ):
            return config.RESTRICTED_INDIVIDUALS_DIR / filename
        return config.USER_INDIVIDUALS_DIR / filename

    def _locate_individual_file(self, class_uri: str, individual_uri: str) -> Path | None:
        """Return the individuals file that actually contains *individual_uri*.

        Searches the open (syncable) root first, then the restricted
        root.  Needed for edit and delete: the on-disk location follows
        the flag value at last save, which the current form state does
        not necessarily reflect.  Returns ``None`` when neither file
        holds the URI (e.g. catalog individuals shipped in the package's
        ``class_individuals/`` tree, which this editor never rewrites).
        """
        from rdflib import Graph

        filename = self._individuals_filename(class_uri)
        full_uri = URIRef(
            str(self.ontology_manager.namespace_manager.resolve_prefixed_uri(individual_uri))
        )
        for root in config.individuals_roots():
            candidate = root / filename
            if not candidate.exists():
                continue
            try:
                g = Graph()
                g.parse(candidate, format="turtle")
            except Exception as e:
                self.logger.warning(f"Could not parse {candidate} while locating individual: {e}")
                continue
            if (full_uri, None, None) in g:
                return candidate
        return None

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
