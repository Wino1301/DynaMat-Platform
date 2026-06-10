"""
Reusable specimen-selection wizard page.

Role
----
Pathway-agnostic wizard page that wraps an
:class:`EntitySelectorWidget` configured against ``dyn:Specimen`` and
maintains ``state.specimen_uri`` / ``state.specimen_id`` /
``state.specimen_data``. Handles the universal flow: filter / table /
details panel, refresh, search, and reset-on-change. Pathway-specific
extensions (elastic-test injection for SHPB, "load previous test"
prompts, etc.) plug in through documented hook methods, so each
analysis wizard subclasses this page rather than duplicating the
selector wiring.

Ontology Terms
--------------
- ``dyn:Specimen`` — class targeted by the entity selector
- ``dyn:hasSpecimenID`` — primary identifier surfaced from selection
- ``dyn:performedOn`` — slot URI provided by this page (the chosen
  specimen reference)
- ``gui:hasSelectorRole`` — drives the selector's column / filter /
  detail split via :meth:`EntitySelectorConfig.from_ontology`

Related Modules
---------------
- :mod:`dynamat.gui.widgets.base.entity_selector` — supplies the
  embedded selector widget
- :mod:`dynamat.ontology.query` — supplies
  :class:`InstanceQueryBuilder` used to scan and index the specimens
  directory
- :mod:`dynamat.gui.widgets.base.base_wizard_page` — supplies the
  domain-agnostic page foundation
"""

import logging
from typing import Any, Dict, Optional

from PyQt6.QtWidgets import QVBoxLayout

from ....base.base_wizard_page import BaseWizardPage
from ....base.entity_selector import EntitySelectorConfig, EntitySelectorWidget
from ......config import config
from ......ontology.query import InstanceQueryBuilder

logger = logging.getLogger(__name__)

# Default specimen class URI — subclasses can override via ``_specimen_class_uri``.
_DEFAULT_DYN_NS = "https://dynamat.utep.edu/ontology#"


class SpecimenSelectionPageBase(BaseWizardPage):
    """Reusable specimen-selection page.

    Sets up an :class:`EntitySelectorWidget` over ``dyn:Specimen`` and
    keeps ``state.specimen_uri`` / ``state.specimen_id`` /
    ``state.specimen_data`` synchronised with the user's pick. Pathway
    subclasses extend it through hook methods (no method calls into the
    base machinery should be needed).

    State Contract
    --------------
    The ``state`` object must carry:

    - ``specimen_uri: str | None``
    - ``specimen_id: str | None``
    - ``specimen_data: dict | None``

    All three are written by this base when selection changes. Pathway
    subclasses are free to attach additional attributes (e.g.
    ``is_elastic``) and reset them in :meth:`_reset_pathway_state`.

    Hook Methods
    ------------
    Subclasses override these to inject pathway-specific behaviour:

    - :meth:`_setup_extra_ui` — append widgets after the selector
      (elastic toggle, calibration button, …)
    - :meth:`_reset_pathway_state` — clear pathway-specific state on
      page entry (e.g. ``state.is_elastic = False``)
    - :meth:`_inject_extra_rows` — append non-specimen rows into the
      selector table after specimens load
    - :meth:`_handle_special_selection` — intercept selections of
      injected rows; return ``True`` if handled (skips
      ``_load_specimen_details``)
    - :meth:`_post_validate` — run after standard validation passes;
      typical use is offering to load a previous test TTL
    """

    REQUIRES: tuple[str, ...] = ()
    PROVIDES: tuple[str, ...] = ("dyn:performedOn",)

    # Subclasses can override the ontology namespace / specimen class URI.
    _dyn_ns: str = _DEFAULT_DYN_NS

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Select Specimen")
        self.setSubTitle("Choose a specimen from the database.")

        self.query_builder: Optional[InstanceQueryBuilder] = None
        self._entity_selector: Optional[EntitySelectorWidget] = None
        self._forwarded_specimen_uri: Optional[str] = None

    # ------------------------------------------------------------------
    # UI setup
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Compose the page UI."""
        layout = self._create_base_layout()

        selector_config = EntitySelectorConfig.from_ontology(
            class_uri=f"{self._dyn_ns}Specimen",
            ontology_manager=self.ontology_manager,
            show_details_panel=True,
            show_search_box=True,
            show_refresh_button=True,
        )

        selector_group = self._create_group_box("Select Specimen")
        selector_layout = QVBoxLayout(selector_group)

        self._entity_selector = EntitySelectorWidget(
            config=selector_config,
            ontology_manager=self.ontology_manager,
            parent=self,
        )

        self._entity_selector.selection_changed.connect(self._on_selection_changed)
        self._entity_selector.entity_selected.connect(self._on_entity_selected)
        self._entity_selector.loading_started.connect(self._on_loading_started)
        self._entity_selector.loading_finished.connect(self._on_loading_finished)
        self._entity_selector.error_occurred.connect(self._on_error)

        selector_layout.addWidget(self._entity_selector)
        layout.addWidget(selector_group)

        self._setup_extra_ui(layout)

        self._add_status_area()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initializePage(self) -> None:
        """Reset transient state and (re)bind the query builder."""
        super().initializePage()

        self.state.specimen_uri = None
        self.state.specimen_id = None
        self.state.specimen_data = None
        self._forwarded_specimen_uri = None
        self._reset_pathway_state()

        if self.query_builder is None:
            self._initialize_query_builder()

        if self._entity_selector and self.query_builder:
            self._entity_selector.set_query_builder(self.query_builder)

            if self._entity_selector._filter_panel:
                self._entity_selector._filter_panel.load_filter_options_from_ontology()

            self._entity_selector.clear_selection()

    def validatePage(self) -> bool:
        """Default validation: a specimen must be selected.

        Subclasses extend this by overriding :meth:`_post_validate`.
        """
        if not self.state.specimen_uri:
            self.show_warning(
                "Selection Required",
                "Please select a specimen before continuing.",
            )
            return False

        if not self.state.specimen_data:
            self.show_warning(
                "Data Error",
                "Failed to load specimen data. Please try selecting again.",
            )
            return False

        if not self._post_validate():
            return False

        self._forwarded_specimen_uri = self.state.specimen_uri
        return True

    # ------------------------------------------------------------------
    # Hooks for subclasses
    # ------------------------------------------------------------------

    def _setup_extra_ui(self, layout) -> None:
        """Append pathway-specific widgets after the entity selector.

        Default: no-op.
        """
        return None

    def _reset_pathway_state(self) -> None:
        """Clear pathway-specific state on page entry.

        Default: no-op.
        """
        return None

    def _inject_extra_rows(self, specimen_count: int) -> None:
        """Append non-specimen rows after the selector loads.

        Called from ``_on_loading_finished`` once specimens have
        populated the table. Subclasses use this to inject e.g.
        previously recorded elastic tests.

        Default: no-op.
        """
        return None

    def _handle_special_selection(self, data: Dict[str, Any]) -> bool:
        """Intercept selection of an injected row.

        Returns ``True`` if the subclass handled the selection (in
        which case ``_load_specimen_details`` is skipped); ``False``
        otherwise.

        Default: never handles.
        """
        return False

    def _post_validate(self) -> bool:
        """Run after standard validation passes.

        Returns ``True`` to allow navigation, ``False`` to block. Use
        this for follow-up dialogs (e.g. "Load previous test?"). The
        default implementation always allows navigation.
        """
        return True

    # ------------------------------------------------------------------
    # Selector signal handling
    # ------------------------------------------------------------------

    def _on_selection_changed(self, data: Dict[str, Any]) -> None:
        """Route a selection change through the pathway hook first."""
        if self._handle_special_selection(data):
            return
        self._load_specimen_details(data)

    def _on_entity_selected(self, data: Dict[str, Any]) -> None:
        """Route a double-click selection through the pathway hook first."""
        if self._handle_special_selection(data):
            return
        self._load_specimen_details(data)

    def _on_loading_started(self) -> None:
        """Show progress bar while the selector loads."""
        self.show_progress()

    def _on_loading_finished(self, specimen_count: int) -> None:
        """Hide progress bar and let subclasses inject extra rows."""
        self.hide_progress()
        self._inject_extra_rows(specimen_count)
        self.set_status(f"Found {specimen_count} specimen(s)")

    def _on_error(self, error: str) -> None:
        """Surface a selector-side error in the status bar."""
        self.set_status(f"Error: {error}", is_error=True)

    # ------------------------------------------------------------------
    # Specimen details loading
    # ------------------------------------------------------------------

    def _load_specimen_details(self, specimen_metadata: Dict[str, Any]) -> None:
        """Pull full specimen metadata (if needed) and update state.

        When the specimen URI changes, calls :meth:`_on_specimen_changed`
        so subclasses can reset downstream state before this method
        overwrites ``specimen_uri`` / ``specimen_id`` / ``specimen_data``.
        """
        try:
            specimen_uri = specimen_metadata.get("uri")
            if not specimen_uri:
                self.logger.warning("No URI in specimen metadata")
                return

            if specimen_uri != self.state.specimen_uri:
                self._on_specimen_changed(specimen_uri)

            if "file_path" not in specimen_metadata or len(specimen_metadata) < 10:
                if self.query_builder:
                    full_data = self.query_builder.load_full_instance_data(specimen_uri)
                    if full_data:
                        full_data["uri"] = specimen_uri
                        full_data["file_path"] = specimen_metadata.get("file_path", "")
                        specimen_metadata = full_data

            self.state.specimen_uri = specimen_uri
            self.state.specimen_data = specimen_metadata
            self.state.specimen_id = specimen_metadata.get(
                f"{self._dyn_ns}hasSpecimenID",
                specimen_uri.split("#")[-1] if "#" in specimen_uri else specimen_uri,
            )

            self.set_status(f"Selected: {self.state.specimen_id}")
            self.logger.info(f"Selected specimen: {self.state.specimen_id}")

        except Exception as e:
            self.logger.error(f"Failed to load specimen details: {e}")
            self.set_status(f"Error: {e}", is_error=True)

    def _on_specimen_changed(self, new_specimen_uri: str) -> None:
        """Hook called when the user picks a different specimen.

        Subclasses use this to clear any cached downstream state tied
        to the previous specimen. Default: no-op.
        """
        return None

    # ------------------------------------------------------------------
    # Query builder
    # ------------------------------------------------------------------

    def _initialize_query_builder(self) -> None:
        """
        Bind to the shared specimen index from the OntologyManager.

        Replaces the per-page ``InstanceQueryBuilder(om)`` +
        ``scan_and_index`` boilerplate.  The registry-side cache means
        a specimen saved in :class:`SpecimenFormWidget` is visible here
        on the next page-enter without an explicit refresh — the
        :class:`InstanceWriter` bumped ``disk_reload_count``, which
        triggers a re-scan on the next read.
        """
        try:
            if not config.SPECIMENS_DIR.exists():
                self.logger.warning("Specimens directory not found")
            self.query_builder = self.ontology_manager.get_instance_index(
                config.specimen_roots(),
                f"{self._dyn_ns}Specimen",
                "*_specimen.ttl",
            )
            stats = self.query_builder.indexed_classes.get(
                f"{self._dyn_ns}Specimen",
            )
            count = stats["count"] if stats else 0
            self.logger.info(f"Bound to specimen index ({count} indexed)")
        except Exception as e:
            self.logger.error(f"Failed to initialize query builder: {e}")
            self.set_status(f"Error: {e}", is_error=True)
