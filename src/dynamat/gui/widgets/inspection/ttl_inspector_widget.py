"""
Top-level "Inspect" activity widget: explore saved TTL metadata as a graph.

Role
----
The metadata twin of the numeric Visualize tab.  The user picks one *or more*
specimens / TTL files from the saved tree on the left; the right panel renders
their merged RDF.  Three views are offered:

- **Activity** (default) — a specimen-rooted, collapsible tree: the specimen's
  mechanical tests, models and simulations nest as activity branches following
  the ``dyn:`` / ``prov:`` links, so a simulation reads as ``SimRun ->
  SimResult -> artifacts`` and you explore each activity by expanding it.
- **Subject** — the flat subject-grouped tree (every named subject as a
  top-level node), useful when you want the raw triple structure.
- **Raw Turtle** — the faithful serialized Turtle of the merged selection.

Each URI object is resolved against the in-memory ontology (``rdfs:label`` +
``rdf:type``) and is click-to-navigate.  Navigation walks to the referent's
definition even when it lives in another data tree — a calibration card under
``calibration/`` or a lattice design under ``lattice_designs/`` — by resolving
the URI through a cross-tree subject index and loading its file on demand.

Exploration affordances
------------------------
- **Filter** — live substring filter over the tree (predicate or value).
- **Click-to-navigate** — double-click a URI object jumps to its subject; if
  the subject is outside the loaded files it is built on demand from the
  ontology backdrop or, failing that, from the file the cross-tree index maps
  it to, and shown as an ``(ontology)`` / ``(external)`` node.
- **Backlinks** — selecting a subject lists what references it (within the
  loaded files); double-click a backlink jumps to the referrer.
- **Copy** — right-click any node to copy its prefixed URI or literal value.
- **Expand / Collapse all**.

This widget is orchestration only; the graph -> tree transformation lives in
:mod:`dynamat.gui.widgets.inspection.ttl_model`, discovery / load / indexing in
:mod:`dynamat.gui.widgets.inspection.ttl_source`.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.inspection.ttl_model` — node model + activity tree
- :mod:`dynamat.gui.widgets.inspection.ttl_source` — discovery + merge load + index
- :mod:`dynamat.gui.widgets.visualization.visualization_widget` — numeric twin
- :mod:`dynamat.gui.main_window` — constructs this for the ``inspect`` activity
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QFont, QGuiApplication
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
from rdflib import BNode, Graph, URIRef
from rdflib.term import Node

from . import ttl_source as ts
from .ttl_model import (
    KIND_BNODE,
    KIND_LITERAL,
    KIND_URI,
    EntityNode,
    ObjectRef,
    PropertyNode,
    SubjectNode,
    build_activity_tree,
    build_backlinks,
    build_subject_tree,
)

if TYPE_CHECKING:
    from ....ontology import OntologyManager
    from ...main_window import MainWindow

logger = logging.getLogger(__name__)

# UserRole payload keys on tree items.
_ROLE = Qt.ItemDataRole.UserRole
# View stack indices.
_VIEW_TREE = 0
_VIEW_RAW = 1
# Right-panel view modes (combo entries).
_MODE_ACTIVITY = "Activity"
_MODE_SUBJECT = "Subject"
_MODE_RAW = "Raw Turtle"
# Placeholder shown in the value column for an inline blank node.
_BNODE_GLYPH = "{ }"


class TtlInspectorWidget(QWidget):
    """
    Browse-and-explore activity for saved TTL metadata.

    See the module docstring for the overall flow.  Construction discovers
    the available specimens immediately and populates the left tree; selecting
    files loads and renders their merged graph.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Shared manager; ``ontology_manager.graph`` is the backdrop used to
        resolve and walk URI references, and ``ontology_manager.namespace_manager``
        supplies the prefix map.
    main_window : MainWindow, optional
        Back-reference, kept for parity with sibling activities.
    parent : QWidget, optional
    """

    def __init__(
        self,
        ontology_manager: OntologyManager,
        main_window: "MainWindow | None" = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.namespace_manager = ontology_manager.namespace_manager
        self.backdrop: Graph = ontology_manager.graph
        self.main_window = main_window

        self._specimens: list[ts.SpecimenTtls] = []
        self._graph: Graph = Graph()
        self._backlinks: dict[str, list[tuple[str, str]]] = {}
        # subject-URI -> top-level QTreeWidgetItem, for navigation jumps.
        self._subject_items: dict[str, QTreeWidgetItem] = {}
        # Lazily built on first cross-tree navigation: subject-URI -> file.
        self._index_cache: dict[str, Path] | None = None
        self._view_mode = _MODE_ACTIVITY

        self._build_ui()
        self._populate_specimens()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(splitter)

        source_panel = self._build_source_panel()
        source_panel.setMaximumWidth(360)
        splitter.addWidget(source_panel)
        splitter.addWidget(self._build_view_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([320, 880])

    def _build_source_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)

        layout.addWidget(QLabel("Specimens / files (Ctrl/Shift-click for several)"))
        self.file_tree = QTreeWidget()
        self.file_tree.setHeaderHidden(True)
        self.file_tree.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.file_tree.itemSelectionChanged.connect(self._on_selection_changed)
        layout.addWidget(self.file_tree, stretch=1)

        return panel

    def _build_view_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)

        # Controls row: view selector, expand/collapse, filter.
        controls = QHBoxLayout()
        controls.addWidget(QLabel("View:"))
        self.view_combo = QComboBox()
        self.view_combo.addItems([_MODE_ACTIVITY, _MODE_SUBJECT, _MODE_RAW])
        self.view_combo.setToolTip(
            "Activity: specimen-rooted activity tree.  "
            "Subject: flat subject list.  Raw Turtle: serialized .ttl text."
        )
        self.view_combo.currentTextChanged.connect(self._on_view_changed)
        controls.addWidget(self.view_combo)

        self.expand_btn = QPushButton("Expand All")
        self.expand_btn.clicked.connect(lambda: self.subject_tree.expandAll())
        self.collapse_btn = QPushButton("Collapse All")
        self.collapse_btn.clicked.connect(lambda: self.subject_tree.collapseAll())
        controls.addWidget(self.expand_btn)
        controls.addWidget(self.collapse_btn)

        controls.addStretch(1)
        controls.addWidget(QLabel("Filter:"))
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("predicate or value…")
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.textChanged.connect(self._apply_filter)
        self.filter_edit.setMaximumWidth(260)
        controls.addWidget(self.filter_edit)
        layout.addLayout(controls)

        # Stacked view: subject/activity tree (0) or raw Turtle (1).
        self.view_stack = QStackedWidget()

        self.subject_tree = QTreeWidget()
        self.subject_tree.setHeaderLabels(["Property", "Value"])
        self.subject_tree.setColumnWidth(0, 320)
        self.subject_tree.setAlternatingRowColors(True)
        self.subject_tree.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.subject_tree.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.subject_tree.currentItemChanged.connect(self._on_current_subject_changed)
        self.subject_tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.subject_tree.customContextMenuRequested.connect(self._on_context_menu)
        self.view_stack.addWidget(self.subject_tree)

        self.raw_view = QPlainTextEdit()
        self.raw_view.setReadOnly(True)
        self.raw_view.setFont(QFont("Consolas", 10))
        self.raw_view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.view_stack.addWidget(self.raw_view)

        layout.addWidget(self.view_stack, stretch=1)

        # Backlinks panel.
        back_box = QGroupBox("Referenced by (in loaded files)")
        back_layout = QVBoxLayout(back_box)
        self.backlinks_tree = QTreeWidget()
        self.backlinks_tree.setHeaderHidden(True)
        self.backlinks_tree.setMaximumHeight(140)
        self.backlinks_tree.itemDoubleClicked.connect(self._on_backlink_double_clicked)
        back_layout.addWidget(self.backlinks_tree)
        layout.addWidget(back_box)

        return panel

    # ----------------------------------------------------------- discovery
    def _populate_specimens(self) -> None:
        self._specimens = ts.discover_ttls()
        self.file_tree.clear()
        for spec in self._specimens:
            parent = QTreeWidgetItem([spec.short_id])
            parent.setData(0, _ROLE, [str(p) for p in spec.ttl_files])
            for category, paths in spec.by_category():
                cat_item = QTreeWidgetItem([category])
                cat_item.setData(0, _ROLE, [str(p) for p in paths])
                for path in paths:
                    leaf = QTreeWidgetItem([path.name])
                    leaf.setData(0, _ROLE, [str(path)])
                    cat_item.addChild(leaf)
                parent.addChild(cat_item)
            self.file_tree.addTopLevelItem(parent)
        if not self._specimens:
            self.subject_tree.clear()
            self.subject_tree.addTopLevelItem(
                QTreeWidgetItem(["No saved TTL metadata found in the data tree.", ""])
            )

    # ------------------------------------------------------------- loading
    def _selected_paths(self) -> list[str]:
        """Distinct file paths contributed by the current left-tree selection.

        A selected specimen (parent) contributes all its files; a selected
        category contributes its group; a selected file contributes itself.
        Order follows the tree; duplicates removed.
        """
        seen: dict[str, None] = {}
        for item in self.file_tree.selectedItems():
            for path in item.data(0, _ROLE) or []:
                seen.setdefault(path, None)
        return list(seen)

    def _on_selection_changed(self) -> None:
        paths = [Path(p) for p in self._selected_paths()]
        if not paths:
            self._graph = Graph()
            self._rebuild()
            return
        self._graph = ts.load_graph(paths)
        self._rebuild()

    # ------------------------------------------------------------ rendering
    def _rebuild(self) -> None:
        """Rebuild the main view, raw view, and backlink index from ``_graph``."""
        self._backlinks = build_backlinks(self._graph, self.namespace_manager)
        self._render_main_view()
        self._populate_raw()
        self._apply_filter(self.filter_edit.text())

    def _render_main_view(self) -> None:
        """Populate ``subject_tree`` for the current view mode (Activity/Subject)."""
        self.subject_tree.clear()
        self._subject_items = {}
        self.backlinks_tree.clear()
        if self._view_mode == _MODE_SUBJECT:
            for node in build_subject_tree(self._graph, self.backdrop, self.namespace_manager):
                self.subject_tree.addTopLevelItem(self._subject_item(node))
        else:  # Activity (also the underlying tree shown beneath Raw)
            for entity in build_activity_tree(self._graph, self.backdrop, self.namespace_manager):
                self.subject_tree.addTopLevelItem(self._entity_item(entity))
        self.subject_tree.expandToDepth(1)

    def _entity_item(self, entity: EntityNode, *, external: bool = False) -> QTreeWidgetItem:
        """Build a tree item for an activity-tree entity: header, own props, sections."""
        node = entity.subject
        item = self._subject_header_item(node, external=external)
        for prop in node.properties:
            self._add_property_item(item, prop)
        for section in entity.sections:
            sec_item = QTreeWidgetItem([section.title, ""])
            sec_font = sec_item.font(0)
            sec_font.setItalic(True)
            sec_item.setFont(0, sec_font)
            for member in section.members:
                sec_item.addChild(self._entity_item(member))
            item.addChild(sec_item)
        return item

    def _subject_item(self, node: SubjectNode, *, external: bool = False) -> QTreeWidgetItem:
        item = self._subject_header_item(node, external=external)
        for prop in node.properties:
            self._add_property_item(item, prop)
        return item

    def _subject_header_item(self, node: SubjectNode, *, external: bool) -> QTreeWidgetItem:
        suffix = f"  ({node.type_label})" if node.type_label else ""
        tag = "  (external)" if external else ""
        item = QTreeWidgetItem([f"{node.subject_display}{suffix}{tag}", ""])
        bold = item.font(0)
        bold.setBold(True)
        item.setFont(0, bold)
        item.setData(0, _ROLE, {"subject": node.subject_uri, "copy": node.subject_display})
        self._subject_items[node.subject_uri] = item
        return item

    def _add_property_item(self, parent: QTreeWidgetItem, prop: PropertyNode) -> None:
        if len(prop.objects) == 1:
            obj = prop.objects[0]
            item = QTreeWidgetItem([prop.predicate_display, self._object_text(obj)])
            self._tag_object(item, obj)
            if obj.kind == KIND_BNODE:
                for child in obj.children:
                    self._add_property_item(item, child)
            parent.addChild(item)
            return
        # Multiple objects: a grouping row, one child per object.
        group = QTreeWidgetItem([prop.predicate_display, f"[{len(prop.objects)} values]"])
        for obj in prop.objects:
            child = QTreeWidgetItem(["", self._object_text(obj)])
            self._tag_object(child, obj)
            if obj.kind == KIND_BNODE:
                for grand in obj.children:
                    self._add_property_item(child, grand)
            group.addChild(child)
        parent.addChild(group)

    @staticmethod
    def _object_text(obj: ObjectRef) -> str:
        """Value-column text for an object: URI + label/type hint, literal, or bnode glyph."""
        if obj.kind == KIND_URI:
            text = obj.display
            if obj.label:
                text += f"   '{obj.label}'"
            if obj.type_label:
                text += f" ({obj.type_label})"
            return text
        if obj.kind == KIND_BNODE:
            return _BNODE_GLYPH
        return obj.display

    def _tag_object(self, item: QTreeWidgetItem, obj: ObjectRef) -> None:
        """Attach navigation / copy payload + a tooltip to an object item."""
        # _ROLE payload is a small all-optional str map: "copy" (clipboard text),
        # "nav" (navigation target URI), and "subject" (set on header items).
        payload: dict[str, str] = {"copy": obj.display}
        if obj.kind == KIND_URI and obj.uri:
            payload["nav"] = obj.uri
            payload["copy"] = obj.display
            # White keeps navigable URIs legible on the dark theme; underline
            # preserves the hyperlink affordance the colour used to carry.
            item.setForeground(1, Qt.GlobalColor.white)
            link_font = item.font(1)
            link_font.setUnderline(True)
            item.setFont(1, link_font)
            item.setToolTip(1, f"Double-click to navigate to {obj.display}")
        elif obj.kind == KIND_LITERAL and obj.datatype:
            item.setToolTip(1, f"xsd:{obj.datatype}")
        item.setData(0, _ROLE, payload)

    def _populate_raw(self) -> None:
        if len(self._graph) == 0:
            self.raw_view.setPlainText("")
            return
        try:
            turtle = self._graph.serialize(format="turtle")
        except Exception:  # noqa: BLE001 - raw view is best-effort
            logger.exception("Turtle serialization failed")
            turtle = "(could not serialize selection to Turtle)"
        self.raw_view.setPlainText(turtle)

    # --------------------------------------------------------------- views
    def _on_view_changed(self, mode: str) -> None:
        self._view_mode = mode
        if mode == _MODE_RAW:
            self.view_stack.setCurrentIndex(_VIEW_RAW)
            for btn in (self.expand_btn, self.collapse_btn):
                btn.setEnabled(False)
            return
        self.view_stack.setCurrentIndex(_VIEW_TREE)
        for btn in (self.expand_btn, self.collapse_btn):
            btn.setEnabled(True)
        # Activity and Subject differ structurally — re-render the tree.
        self._render_main_view()
        self._apply_filter(self.filter_edit.text())

    # ---------------------------------------------------------- navigation
    def _on_item_double_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        payload = item.data(0, _ROLE) or {}
        target = payload.get("nav")
        if target:
            self._navigate_to(target)

    def _navigate_to(self, uri: str) -> None:
        """Select the subject *uri*; build it from the backdrop or its file if unloaded."""
        item = self._subject_items.get(uri)
        if item is None:
            item = self._build_external_subject(uri)
        if item is None:
            item = self._build_indexed_subject(uri)
        if item is None:
            logger.debug("Navigation target %s has no resolvable triples", uri)
            return
        self.subject_tree.setCurrentItem(item)
        self.subject_tree.scrollToItem(item, QAbstractItemView.ScrollHint.PositionAtTop)
        item.setExpanded(True)

    def _build_external_subject(self, uri: str) -> QTreeWidgetItem | None:
        """Build + append a top-level node for *uri* from the ontology backdrop."""
        return self._build_subject_from(uri, self.backdrop)

    def _build_indexed_subject(self, uri: str) -> QTreeWidgetItem | None:
        """Build + append a node for *uri* from the file the cross-tree index maps it to."""
        path = self._subject_index().get(uri)
        if path is None:
            return None
        try:
            graph = ts.load_graph([path])
        except Exception:  # noqa: BLE001 - navigation is best-effort
            logger.exception("Failed to load indexed file %s for %s", path, uri)
            return None
        return self._append_external_node(uri, graph)

    def _build_subject_from(self, uri: str, source: Graph) -> QTreeWidgetItem | None:
        """Collect *uri*'s closure out of *source* and append it as an external node."""
        subgraph = Graph()
        self._collect_closure(URIRef(uri), source, subgraph, set())
        if len(subgraph) == 0:
            return None
        return self._append_external_node(uri, subgraph)

    def _append_external_node(self, uri: str, graph: Graph) -> QTreeWidgetItem | None:
        """Render *uri* from *graph* (resolved against backdrop) as a top-level node."""
        nodes = build_subject_tree(graph, self.backdrop, self.namespace_manager)
        match = next((n for n in nodes if n.subject_uri == uri), None)
        if match is None:
            return None
        item = self._subject_item(match, external=True)
        self.subject_tree.addTopLevelItem(item)
        return item

    def _subject_index(self) -> dict[str, Path]:
        """Lazily build + cache the cross-tree subject -> file index."""
        if self._index_cache is None:
            logger.info("Building cross-tree subject index for navigation")
            self._index_cache = ts.build_subject_index()
        return self._index_cache

    def _collect_closure(
        self, node: Node, source: Graph, dest: Graph, seen: set[BNode]
    ) -> None:
        """Copy *node*'s triples from *source* to *dest*, following blank nodes."""
        for pred, obj in source.predicate_objects(node):
            dest.add((node, pred, obj))
            if isinstance(obj, BNode) and obj not in seen:
                seen.add(obj)
                self._collect_closure(obj, source, dest, seen)

    # ---------------------------------------------------------- backlinks
    def _on_current_subject_changed(
        self, current: QTreeWidgetItem | None, _prev: QTreeWidgetItem | None
    ) -> None:
        self.backlinks_tree.clear()
        if current is None:
            return
        payload = current.data(0, _ROLE) or {}
        uri = payload.get("subject")
        if not uri:
            return
        for subj_display, pred_display in self._backlinks.get(uri, []):
            row = QTreeWidgetItem([f"{subj_display}  —  {pred_display}"])
            row.setData(0, _ROLE, {"nav": subj_display})
            self.backlinks_tree.addTopLevelItem(row)

    def _on_backlink_double_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        payload = item.data(0, _ROLE) or {}
        display = payload.get("nav")
        if not display:
            return
        uri = str(self.namespace_manager.resolve_prefixed_uri(display))
        self._navigate_to(uri)

    # ------------------------------------------------------------- filter
    def _apply_filter(self, text: str) -> None:
        needle = text.strip().lower()
        for i in range(self.subject_tree.topLevelItemCount()):
            self._filter_item(self.subject_tree.topLevelItem(i), needle)

    def _filter_item(self, item: QTreeWidgetItem, needle: str) -> bool:
        """Hide *item* unless it or a descendant matches *needle*; return visibility."""
        self_match = not needle or any(
            needle in (item.text(c) or "").lower() for c in range(item.columnCount())
        )
        child_match = False
        for i in range(item.childCount()):
            if self._filter_item(item.child(i), needle):
                child_match = True
        visible = self_match or child_match
        item.setHidden(not visible)
        return visible

    # --------------------------------------------------------------- copy
    def _on_context_menu(self, pos: Any) -> None:
        item = self.subject_tree.itemAt(pos)
        if item is None:
            return
        payload = item.data(0, _ROLE) or {}
        copy_text = payload.get("copy") or item.text(1) or item.text(0)
        menu = QMenu(self)
        action = QAction(f"Copy  {self._elide(copy_text)}", self)
        action.triggered.connect(lambda: self._copy(copy_text))
        menu.addAction(action)
        menu.exec(self.subject_tree.viewport().mapToGlobal(pos))

    @staticmethod
    def _elide(text: str, limit: int = 40) -> str:
        return text if len(text) <= limit else text[: limit - 1] + "…"

    @staticmethod
    def _copy(text: str) -> None:
        QGuiApplication.clipboard().setText(text)
