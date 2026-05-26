"""
Composable filter dropdown panel for :class:`EntitySelectorWidget`.

Role
----
Builds one filter dropdown per ``filter_property`` plus an optional
search box and refresh button. Dropdown options are populated from
the ontology by walking ``rdfs:range`` of each filter property and
listing instances of that range class (with subclasses).

Ontology Terms
--------------
Properties:
- ``rdfs:range`` — walked to discover the class whose instances
  populate each filter dropdown
- ``rdfs:label`` — surfaced as the human-readable text for each
  dropdown option
- ``dyn:hasMaterial`` — canonical example of a filter property
  whose range (``dyn:Material``) drives a dropdown of individuals
  like ``dyn:SS316``

Related Modules
---------------
- :mod:`dynamat.gui.widgets.base.entity_selector.entity_selector_widget`
  — primary embedder; handles the panel's signals
- :mod:`dynamat.ontology.query.domain_queries` — supplies
  :meth:`get_instances_of_class` used to populate dropdowns
- :mod:`dynamat.ontology.query.binding_helpers` — clause + binding
  builders consumed by :meth:`_get_individual_label`

SPARQL Bindings
---------------
:meth:`_get_individual_label` binds the caller-supplied individual
URI as ``URIRef`` via :func:`binding_helpers.bind_uri` and passes
the result to :meth:`SPARQLExecutor.execute_query` as the
``bindings`` keyword (forwarded to
:func:`rdflib.plugins.sparql.prepareQuery` ``initBindings``).
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

from .....ontology.core.namespace_manager import NamespaceManager
from .....ontology.query.binding_helpers import bind_uri, finalize
from .entity_selector_config import EntitySelectorConfig

logger = logging.getLogger(__name__)


class FilterPanel(QWidget):
    """
    Filter dropdowns + search box + refresh button.

    Dropdowns are dynamically built from ``config.filter_properties``;
    options are populated from the ontology when an
    :class:`OntologyManager` is supplied. The widget emits high-level
    signals — :attr:`filters_changed`, :attr:`search_changed`,
    :attr:`refresh_requested` — which the embedding selector wires to
    its data-load pipeline.

    Parameters
    ----------
    config : EntitySelectorConfig
        Drives which filter properties get dropdowns and whether the
        search box / refresh button are shown.
    ontology_manager : OntologyManager or None, optional
        Source for dropdown options. When ``None``, dropdowns must be
        populated manually via :meth:`populate_filter_options`.
    parent : QWidget or None, optional
        Standard Qt parent.

    Attributes
    ----------
    filters_changed : pyqtSignal[dict]
        Emitted with ``{property_uri: selected_value}`` whenever any
        filter dropdown changes.
    search_changed : pyqtSignal[str]
        Emitted with the new query string whenever the search box
        text changes.
    refresh_requested : pyqtSignal
        Emitted when the user clicks the refresh button.

    Examples
    --------
    >>> panel = FilterPanel(config, ontology_manager)              # doctest: +SKIP
    >>> panel.filters_changed.connect(self._on_filters_changed)    # doctest: +SKIP
    >>> panel.set_filter_values({"dyn:hasMaterial": "dyn:SS316"})  # doctest: +SKIP
    """

    filters_changed = pyqtSignal(dict)
    search_changed = pyqtSignal(str)
    refresh_requested = pyqtSignal()

    def __init__(
        self,
        config: EntitySelectorConfig,
        ontology_manager=None,
        parent: Optional[QWidget] = None
    ):
        """
        Initialize the filter panel.

        Args:
            config: EntitySelectorConfig with filter configuration
            ontology_manager: OntologyManager for loading individuals
            parent: Parent widget
        """
        super().__init__(parent)

        self.config = config
        self.ontology_manager = ontology_manager
        self.logger = logging.getLogger(__name__)

        # Filter dropdowns keyed by property URI
        self._filter_combos: Dict[str, QComboBox] = {}
        self._search_box: Optional[QLineEdit] = None
        self._refresh_button: Optional[QPushButton] = None

        self._setup_ui()

    def _setup_ui(self):
        """Setup the filter panel UI."""
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        # Create filter dropdowns
        if self.config.filter_properties:
            for prop_uri in self.config.filter_properties:
                self._create_filter_dropdown(layout, prop_uri)

        # Search box
        if self.config.show_search_box:
            layout.addWidget(QLabel("Search:"))
            self._search_box = QLineEdit()
            self._search_box.setPlaceholderText("Filter by text...")
            self._search_box.setMinimumWidth(150)
            self._search_box.textChanged.connect(self._on_search_changed)
            layout.addWidget(self._search_box)

        layout.addStretch()

        # Refresh button
        if self.config.show_refresh_button:
            self._refresh_button = QPushButton("Refresh")
            self._refresh_button.clicked.connect(self.refresh_requested.emit)
            layout.addWidget(self._refresh_button)

    def _create_filter_dropdown(self, layout: QHBoxLayout, prop_uri: str):
        """
        Create a filter dropdown for a property.

        Args:
            layout: Parent layout to add widgets to
            prop_uri: Property URI for the filter
        """
        # Get label
        normalized_uri = self.config.normalize_property_uri(prop_uri)
        label = self.config.get_filter_label(prop_uri)

        # Create label widget
        label_widget = QLabel(f"{label}:")
        layout.addWidget(label_widget)

        # Create combo box
        combo = QComboBox()
        combo.setMinimumWidth(150)

        # Add "All" option
        combo.addItem(f"All {label}s", None)

        # Store reference
        self._filter_combos[normalized_uri] = combo

        # Connect signal
        combo.currentIndexChanged.connect(
            lambda idx, uri=normalized_uri: self._on_filter_changed(uri)
        )

        layout.addWidget(combo)

    def populate_filter_options(self, prop_uri: str, options: List[Tuple[str, str]]):
        """
        Populate a filter dropdown with options.

        Args:
            prop_uri: Property URI of the filter
            options: List of (value_uri, display_label) tuples
        """
        normalized_uri = self.config.normalize_property_uri(prop_uri)

        if normalized_uri not in self._filter_combos:
            self.logger.warning(f"No filter combo for property: {prop_uri}")
            return

        combo = self._filter_combos[normalized_uri]

        # Store current value to restore after repopulating
        current_data = combo.currentData()

        # Block signals during update
        combo.blockSignals(True)

        # Clear existing items except "All" option
        while combo.count() > 1:
            combo.removeItem(1)

        # Add options
        for value_uri, display_label in options:
            combo.addItem(display_label, value_uri)

        # Restore previous selection if still valid
        if current_data:
            idx = combo.findData(current_data)
            if idx >= 0:
                combo.setCurrentIndex(idx)

        combo.blockSignals(False)

        self.logger.debug(f"Populated filter {prop_uri} with {len(options)} options")

    def load_filter_options_from_index(self, query_builder) -> None:
        """
        Override filter options with values actually present in indexed instances.

        Queries the :class:`InstanceQueryBuilder` index graph for every
        distinct object of each filter predicate across the indexed
        rows and re-populates the combos.  More relevant than the
        ontology catalog for selectors over user-data folders
        (``user_data/lattice_designs/``, ``user_data/batches/``, …)
        whose entries don't live in the main ontology graph.

        Falls back silently to whatever
        :meth:`load_filter_options_from_ontology` produced when the
        index has no values for a property — callers can invoke this
        method *after* the ontology loader so each combo gets the
        most-relevant non-empty set.

        Parameters
        ----------
        query_builder : InstanceQueryBuilder
            The same builder backing the selector's table; its
            ``index_graph`` is queried directly.
        """
        if query_builder is None or not getattr(query_builder, "index_graph", None):
            return
        from rdflib import URIRef
        index_graph = query_builder.index_graph

        for prop_uri in (self.config.filter_properties or []):
            normalized_uri = self.config.normalize_property_uri(prop_uri)
            try:
                pred = URIRef(normalized_uri)
                # Distinct object values used for this predicate across the
                # indexed instances. URIRef objects sort lexicographically;
                # final ordering is by label after we resolve them.
                distinct_objects = sorted({
                    o for o in index_graph.objects(predicate=pred)
                    if isinstance(o, URIRef)
                })
                if not distinct_objects:
                    continue

                options: List[Tuple[str, str]] = []
                for obj in distinct_objects:
                    uri = str(obj)
                    label = self._get_individual_label(uri) or NamespaceManager.extract_local_name(uri)
                    options.append((uri, label))
                options.sort(key=lambda x: x[1])
                self.populate_filter_options(prop_uri, options)
                self.logger.info(
                    f"Populated filter {prop_uri} from index: {len(options)} options"
                )
            except Exception as exc:
                self.logger.warning(
                    f"Failed to populate filter {prop_uri} from index: {exc}",
                    exc_info=True,
                )

    def load_filter_options_from_ontology(self):
        """
        Load filter options from ontology individuals.

        Requires ontology_manager to be set.
        Uses the same approach as widget_factory to properly query
        subclasses and get display names.
        """
        if not self.ontology_manager:
            self.logger.warning("No ontology manager available for loading filter options")
            return

        for prop_uri in (self.config.filter_properties or []):
            normalized_uri = self.config.normalize_property_uri(prop_uri)

            # Determine the class of individuals to load.  Prefer the
            # declared ``rdfs:range`` (e.g. ``dyn:usedDesign`` →
            # ``dyn:GeometryDesign``); fall back to the legacy
            # ``hasX → X`` inference for properties without a range
            # triple so old filter declarations keep working.
            range_class = (
                self._lookup_range_class(normalized_uri)
                or self._infer_range_class(normalized_uri)
            )

            if range_class:
                try:
                    # Use domain_queries.get_instances_of_class directly
                    # This returns dicts with 'uri' and 'name' already extracted
                    # and properly handles subclass hierarchy with include_subclasses=True
                    instances = self.ontology_manager.domain_queries.get_instances_of_class(
                        range_class,
                        include_subclasses=True
                    )

                    self.logger.info(f"Found {len(instances)} individuals for filter {prop_uri} (class: {range_class})")

                    # Convert to (uri, label) tuples
                    options = []
                    for instance in instances:
                        uri = instance['uri']
                        # Use 'name' from the query result (already has fallback logic)
                        label = instance.get('name', NamespaceManager.extract_local_name(uri))
                        options.append((uri, label))

                    # Sort by label for user-friendly display
                    options.sort(key=lambda x: x[1])

                    self.populate_filter_options(prop_uri, options)

                except Exception as e:
                    self.logger.error(f"Failed to load individuals for {prop_uri}: {e}", exc_info=True)

    def _get_individual_label(self, uri: str) -> str:
        """
        Get a display label for an individual URI.

        Tries to get rdfs:label from ontology, falls back to local name.

        Args:
            uri: Individual URI

        Returns:
            Display label
        """
        # Try to get label from ontology
        if self.ontology_manager:
            try:
                # Query for rdfs:label.
                #
                # SPARQL Bindings (local):
                #   - uri → URIRef in subject position.
                bindings: dict = {}
                subj_ref = bind_uri(bindings, uri)
                query = f"""
                    SELECT ?label WHERE {{
                        {subj_ref} rdfs:label ?label .
                    }}
                    LIMIT 1
                """
                results = self.ontology_manager.sparql_executor.execute_query(
                    query, bindings=finalize(bindings)
                )
                for row in results:
                    return str(row['label'])
            except Exception as e:
                self.logger.debug(f"rdfs:label lookup failed for {uri}: {e}")

        # Fall back to extracting local name from URI
        return NamespaceManager.extract_local_name(uri)

    def _lookup_range_class(self, prop_uri: str) -> Optional[str]:
        """
        Read ``rdfs:range`` for *prop_uri* from the ontology graph.

        Returns the first range URI declared on the property, or
        ``None`` when the property has no range triple or the lookup
        fails.  Authoritative for declarations such as ::

            dyn:usedDesign rdfs:range dyn:GeometryDesign ;
            dyn:hasModelBatch rdfs:range dyn:SpecimenBatchID ;

        which the legacy ``hasX → X`` heuristic gets wrong.
        """
        if not self.ontology_manager:
            return None
        try:
            bindings: dict = {}
            subj_ref = bind_uri(bindings, prop_uri)
            query = f"""
                SELECT ?range WHERE {{
                    {subj_ref} rdfs:range ?range .
                    FILTER(isIRI(?range))
                }}
                LIMIT 1
            """
            results = self.ontology_manager.sparql_executor.execute_query(
                query, bindings=finalize(bindings)
            )
            for row in results:
                return str(row['range'])
        except Exception as e:
            self.logger.debug(f"rdfs:range lookup failed for {prop_uri}: {e}")
        return None

    def _infer_range_class(self, prop_uri: str) -> Optional[str]:
        """
        Infer the range class from a property URI as a last resort.

        For properties like "hasX", infers class "X".  Kept as a
        fallback for properties without an explicit ``rdfs:range``
        triple; :meth:`_lookup_range_class` is the authoritative path.

        Args:
            prop_uri: Property URI

        Returns:
            Inferred class URI or None
        """
        # Extract property name
        if '#' in prop_uri:
            prop_name = NamespaceManager.extract_local_name(prop_uri)
            namespace = prop_uri.rsplit('#', 1)[0] + '#'
        else:
            return None

        # Common patterns: hasX -> X
        if prop_name.startswith('has'):
            class_name = prop_name[3:]
            return f"{namespace}{class_name}"

        return None

    def _on_filter_changed(self, prop_uri: str):
        """Handle filter dropdown value change."""
        self.filters_changed.emit(self.get_filter_values())

    def _on_search_changed(self, text: str):
        """Handle search text change."""
        self.search_changed.emit(text)

    # ============================================================================
    # PUBLIC METHODS
    # ============================================================================

    def get_filter_values(self) -> Dict[str, Any]:
        """
        Get current filter values.

        Returns:
            Dictionary of property_uri -> selected_value.
            Values are None if "All" is selected.
        """
        filters = {}
        for prop_uri, combo in self._filter_combos.items():
            value = combo.currentData()
            if value is not None:
                filters[prop_uri] = value
        return filters

    def set_filter_values(self, filters: Dict[str, Any]):
        """
        Set filter values programmatically.

        Args:
            filters: Dictionary of property_uri -> value
        """
        for prop_uri, value in filters.items():
            normalized_uri = self.config.normalize_property_uri(prop_uri)

            if normalized_uri in self._filter_combos:
                combo = self._filter_combos[normalized_uri]
                idx = combo.findData(value)
                if idx >= 0:
                    combo.setCurrentIndex(idx)

    def clear_filters(self):
        """Reset all filters to "All" (index 0)."""
        for combo in self._filter_combos.values():
            combo.setCurrentIndex(0)

        if self._search_box:
            self._search_box.clear()

    def get_search_text(self) -> str:
        """Get current search text."""
        if self._search_box:
            return self._search_box.text()
        return ""

    def set_search_text(self, text: str):
        """Set search text."""
        if self._search_box:
            self._search_box.setText(text)

    def set_ontology_manager(self, ontology_manager):
        """
        Set or update the ontology manager.

        Args:
            ontology_manager: OntologyManager instance
        """
        self.ontology_manager = ontology_manager
        self.load_filter_options_from_ontology()
