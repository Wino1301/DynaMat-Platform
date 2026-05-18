"""
Configuration dataclass for :class:`EntitySelectorWidget`.

Role
----
Holds every parameter that customises the selector: target class URI,
which properties show as columns / filters / details, label overrides,
selection mode, and visibility toggles. Includes URI normalisation
helpers and a :meth:`from_ontology` factory that builds the config
from ``gui:hasSelectorRole`` annotations on the target class.

Ontology Terms
--------------
- ``gui:hasSelectorRole`` — annotation on properties that picks
  whether each property appears as ``"column"``, ``"filter"``, or
  ``"detail"`` in the selector
- ``gui:hasDisplayName`` — supplies user-visible labels

Related Modules
---------------
- :mod:`dynamat.gui.widgets.base.entity_selector.entity_selector_widget`
  — primary consumer
- :mod:`dynamat.ontology.manager` — supplies
  :meth:`get_selector_roles` used by :meth:`from_ontology`
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

from .....ontology.core.namespace_manager import NamespaceManager

if TYPE_CHECKING:
    from .....ontology import OntologyManager

logger = logging.getLogger(__name__)


class SelectionMode(Enum):
    """How many rows the selector lets the user pick at once."""

    SINGLE = "single"
    MULTIPLE = "multiple"


@dataclass
class EntitySelectorConfig:
    """
    Configuration for :class:`EntitySelectorWidget`.

    Parameters
    ----------
    class_uri : str
        Full URI of the ontology class to select from (required).
    display_properties : list of str, optional
        Property URIs shown as table columns. Each may be a full URI,
        ``dyn:`` prefixed, or a bare local name; normalised to full
        URI by :meth:`normalize_property_uri`.
    property_labels : dict of str → str, optional
        Override labels for column headers. Otherwise auto-generated
        from the URI local name (CamelCase split, ``has`` prefix
        stripped).
    filter_properties : list of str or None, optional
        Property URIs that get filter dropdowns above the table.
    filter_labels : dict of str → str, optional
        Override labels for filter dropdowns.
    details_properties : list of str or None, optional
        Property URIs displayed in the bottom details panel.
    details_labels : dict of str → str, optional
        Override labels for details rows.
    selection_mode : SelectionMode, optional
        Single (default) or multiple selection.
    show_details_panel : bool, optional
        Toggle for the details panel below the table. Default ``True``.
    show_search_box : bool, optional
        Toggle for the text search box in the filter row. Default ``True``.
    show_refresh_button : bool, optional
        Toggle for the refresh button. Default ``True``.
    data_directory : Path or None, optional
        Optional override for the directory the query builder scans.
    file_pattern : str, optional
        Glob pattern used by the query builder's file scan. Default
        ``"*.ttl"``.
    id_property : str or None, optional
        Property URI to treat as the primary identifier for the row
        (used in error messages and selection bookkeeping).

    Examples
    --------
    Ontology-driven (preferred):

    >>> config = EntitySelectorConfig.from_ontology(   # doctest: +SKIP
    ...     class_uri="https://dynamat.utep.edu/ontology#Specimen",
    ...     ontology_manager=om,
    ...     show_details_panel=True,
    ... )

    Manual (for non-ontology contexts):

    >>> config = EntitySelectorConfig(                  # doctest: +SKIP
    ...     class_uri="https://dynamat.utep.edu/ontology#Specimen",
    ...     display_properties=["dyn:hasSpecimenID", "dyn:hasMaterial"],
    ...     filter_properties=["dyn:hasMaterial"],
    ... )
    """

    class_uri: str

    display_properties: list[str] = field(default_factory=list)
    property_labels: dict[str, str] | None = None

    filter_properties: list[str] | None = None
    filter_labels: dict[str, str] | None = None

    details_properties: list[str] | None = None
    details_labels: dict[str, str] | None = None

    selection_mode: SelectionMode = SelectionMode.SINGLE
    show_details_panel: bool = True
    show_search_box: bool = True
    show_refresh_button: bool = True

    data_directory: Path | None = None
    file_pattern: str = "*.ttl"

    id_property: str | None = None

    def __post_init__(self) -> None:
        """Validate ``class_uri`` and normalise mutable defaults."""
        if not self.class_uri:
            raise ValueError("class_uri is required")

        if isinstance(self.data_directory, str):
            self.data_directory = Path(self.data_directory)

        if self.property_labels is None:
            self.property_labels = {}
        if self.filter_labels is None:
            self.filter_labels = {}
        if self.details_labels is None:
            self.details_labels = {}

    # ------------------------------------------------------------------
    # Label resolution
    # ------------------------------------------------------------------

    def get_property_label(self, prop_uri: str) -> str:
        """
        Resolve a column header label for ``prop_uri``.

        Checks ``property_labels`` first; falls back to a
        Title-Case-formatted local name (CamelCase split, leading
        ``has`` stripped).

        Parameters
        ----------
        prop_uri : str
            Full or prefixed property URI.

        Returns
        -------
        str
            User-visible label.
        """
        if self.property_labels and prop_uri in self.property_labels:
            return self.property_labels[prop_uri]

        # Centralised local-name extraction — handles ``#`` fragment,
        # path-style ``/``, prefixed ``prefix:Local``, and bare-name
        # input shapes uniformly.  Replaces a hand-rolled ``#``/``/``
        # ladder that silently malformed prefixed inputs as
        # "dyn:has Foo" (the ``:`` case fell through to the whole-string
        # branch).  Latent because every in-tree caller pre-normalises
        # through :meth:`get_normalized_display_properties` first;
        # surfaced 2026-05-18.  Per the project rule (MEMORY.md):
        # local-name extraction always goes through this staticmethod.
        name = NamespaceManager.extract_local_name(prop_uri)

        if name.startswith("has"):
            name = name[3:]

        return re.sub(r"([a-z])([A-Z])", r"\1 \2", name)

    def get_filter_label(self, prop_uri: str) -> str:
        """Filter-dropdown label for ``prop_uri`` (falls back to property label)."""
        if self.filter_labels and prop_uri in self.filter_labels:
            return self.filter_labels[prop_uri]
        return self.get_property_label(prop_uri)

    def get_details_label(self, prop_uri: str) -> str:
        """Details-row label for ``prop_uri`` (falls back to property label)."""
        if self.details_labels and prop_uri in self.details_labels:
            return self.details_labels[prop_uri]
        return self.get_property_label(prop_uri)

    # ------------------------------------------------------------------
    # URI normalisation
    # ------------------------------------------------------------------

    def normalize_property_uri(
        self,
        prop: str,
        default_namespace: str = "https://dynamat.utep.edu/ontology#",
    ) -> str:
        """
        Resolve a property reference to full URI form.

        Accepts a full URI (passed through), a ``dyn:`` prefixed name,
        or a bare local name (prepends ``default_namespace``).
        """
        if prop.startswith("http://") or prop.startswith("https://"):
            return prop

        if ":" in prop:
            prefix, local = prop.split(":", 1)
            if prefix == "dyn":
                return f"{default_namespace}{local}"

        return f"{default_namespace}{prop}"

    def get_normalized_display_properties(self) -> list[str]:
        """Return ``display_properties`` as full URIs."""
        return [self.normalize_property_uri(p) for p in self.display_properties]

    def get_normalized_filter_properties(self) -> list[str]:
        """Return ``filter_properties`` as full URIs (empty list when unset)."""
        if not self.filter_properties:
            return []
        return [self.normalize_property_uri(p) for p in self.filter_properties]

    def get_normalized_details_properties(self) -> list[str]:
        """Return ``details_properties`` as full URIs (empty list when unset)."""
        if not self.details_properties:
            return []
        return [self.normalize_property_uri(p) for p in self.details_properties]

    # ------------------------------------------------------------------
    # Construction from ontology annotations
    # ------------------------------------------------------------------

    @classmethod
    def from_ontology(
        cls,
        class_uri: str,
        ontology_manager: "OntologyManager",
        **kwargs,
    ) -> "EntitySelectorConfig":
        """
        Build a config from ``gui:hasSelectorRole`` annotations.

        Queries the ontology for every property annotated with
        ``gui:hasSelectorRole`` on ``class_uri``. Properties with role
        ``"column"`` populate ``display_properties``, ``"filter"``
        populates ``filter_properties``, and ``"detail"`` populates
        ``details_properties``. Labels come from ``gui:hasDisplayName``.

        Parameters
        ----------
        class_uri : str
            Full OWL class URI.
        ontology_manager : OntologyManager
            Loaded manager exposing :meth:`get_selector_roles`.
        **kwargs
            Forwarded to the dataclass constructor (e.g.
            ``show_details_panel``, ``selection_mode``).

        Returns
        -------
        EntitySelectorConfig
            Populated config; logs a warning when no ``"column"``
            properties are found (selector table would be empty).
        """
        roles = ontology_manager.get_selector_roles(class_uri)

        def _extract(role: str) -> tuple[list[str], dict[str, str]]:
            entries = roles.get(role, [])
            uris = [e["uri"] for e in entries]
            labels = {
                e["uri"]: e["display_name"]
                for e in entries
                if e["display_name"]
            }
            return uris, labels

        display_props, prop_labels = _extract("column")
        details_props, details_labels = _extract("detail")
        filter_props, filter_labels = _extract("filter")

        if not display_props:
            logger.warning(
                f"No gui:hasSelectorRole 'column' annotations found for {class_uri}; "
                "selector table will have no columns."
            )

        return cls(
            class_uri=class_uri,
            display_properties=display_props,
            property_labels=prop_labels,
            details_properties=details_props or None,
            details_labels=details_labels or None,
            filter_properties=filter_props or None,
            filter_labels=filter_labels or None,
            **kwargs,
        )
