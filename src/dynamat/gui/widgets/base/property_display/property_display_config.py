"""
Configuration dataclass for :class:`PropertyDisplayWidget`.

Role
----
Holds the parameters that drive the property display: group-box title,
which properties to show, label overrides, and an optional follow-link
mapping for transitive property lookups (e.g. show a bar's material
properties by following ``dyn:hasMaterial``).

Ontology Terms
--------------
- ``gui:hasDisplayName`` — drives label resolution in
  :meth:`from_ontology`
- ``gui:hasDisplayOrder`` — drives row order in :meth:`from_ontology`
- ``dyn:hasMaterial`` — typical follow-link key

Related Modules
---------------
- :mod:`dynamat.gui.widgets.base.property_display.property_display_widget`
  — primary consumer
- :mod:`dynamat.ontology.manager` — supplies
  :meth:`get_display_properties` used by :meth:`from_ontology`
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .....ontology import OntologyManager

logger = logging.getLogger(__name__)


@dataclass
class PropertyDisplayConfig:
    """
    Configuration for :class:`PropertyDisplayWidget`.

    Parameters
    ----------
    title : str
        Group-box title shown above the property rows.
    properties : list of str
        Property URIs to display, in render order. Each may be full,
        ``dyn:`` prefixed, or a bare local name.
    property_labels : dict of str → str, optional
        Custom label overrides keyed by property URI. When ``None`` or
        the URI is absent, the widget falls back to the ontology's
        ``gui:hasDisplayName`` (ontology mode) or a Title-Case-formatted
        local name (legacy mode).
    follow_links : dict of str → list of str, optional
        Mapping for nested-property lookups. Example:
        ``{"dyn:hasMaterial": ["dyn:hasElasticModulus"]}`` means "follow
        ``dyn:hasMaterial`` from the displayed individual and read
        ``dyn:hasElasticModulus`` from the linked target."
    show_empty : bool, optional
        When ``True``, display rows for properties that have no value
        (rendered as "N/A"). Default ``False``.

    Examples
    --------
    >>> config = PropertyDisplayConfig(                 # doctest: +SKIP
    ...     title="Bar Material Properties",
    ...     properties=["dyn:hasWaveSpeed", "dyn:hasElasticModulus"],
    ...     follow_links={
    ...         "dyn:hasMaterial": [
    ...             "dyn:hasWaveSpeed",
    ...             "dyn:hasElasticModulus",
    ...         ]
    ...     },
    ... )
    >>> widget = PropertyDisplayWidget(config=config, ontology_manager=om)  # doctest: +SKIP
    >>> widget.setIndividual("dyn:IncidentBar_C350")    # doctest: +SKIP
    """

    title: str
    properties: list[str]

    property_labels: dict[str, str] | None = None
    follow_links: dict[str, list[str]] | None = None
    show_empty: bool = False

    def get_label(self, property_uri: str, default: str | None = None) -> str | None:
        """
        Resolve the display label for a property.

        Checks ``property_labels`` first under both the original URI and
        its normalised prefixed form. Falls back to ``default``.

        Parameters
        ----------
        property_uri : str
            Property URI in any form.
        default : str or None, optional
            Returned when no override is present.

        Returns
        -------
        str or None
            Override label if found, otherwise ``default``.
        """
        if self.property_labels:
            normalized = self.normalize_uri(property_uri)
            if property_uri in self.property_labels:
                return self.property_labels[property_uri]
            if normalized in self.property_labels:
                return self.property_labels[normalized]
        return default

    def normalize_uri(self, uri: str) -> str:
        """
        Return a URI in ``dyn:`` prefixed form.

        Strips any namespace and rewrites to ``dyn:<localName>``. Pass-
        through for URIs with no ``#`` separator.
        """
        if uri.startswith("https://dynamat.utep.edu/ontology#"):
            return f"dyn:{uri.split('#')[-1]}"
        if "#" in uri:
            local_name = uri.split("#")[-1]
            return f"dyn:{local_name}"
        return uri

    def get_normalized_properties(self) -> list[str]:
        """Return :attr:`properties` rewritten to ``dyn:`` prefixed form."""
        return [self.normalize_uri(p) for p in self.properties]

    @classmethod
    def from_ontology(
        cls,
        class_uri: str,
        ontology_manager: "OntologyManager",
        title: str | None = None,
        **kwargs,
    ) -> "PropertyDisplayConfig":
        """
        Build a config from ``gui:hasDisplayName`` annotations.

        Queries the ontology for every property on ``class_uri`` that
        carries a ``gui:hasDisplayName`` annotation. Properties are
        ordered by ``gui:hasDisplayOrder``; labels come from the
        display name. The auto-generated ``title`` (when not supplied)
        is the Title-Case class local name suffixed with " Properties".

        Parameters
        ----------
        class_uri : str
            Full OWL class URI or a ``dyn:`` prefixed name.
        ontology_manager : OntologyManager
            Loaded manager exposing :meth:`get_display_properties`.
        title : str or None, optional
            Override for the group-box title.
        **kwargs
            Forwarded to the dataclass constructor (e.g.
            ``follow_links``, ``show_empty``).

        Returns
        -------
        PropertyDisplayConfig
            Populated config; logs a warning when no display annotations
            are found (resulting widget would be empty).
        """
        full_uri = class_uri
        if not class_uri.startswith("http"):
            ns = "https://dynamat.utep.edu/ontology#"
            if ":" in class_uri:
                full_uri = ns + class_uri.split(":", 1)[1]
            else:
                full_uri = ns + class_uri

        entries = ontology_manager.get_display_properties(full_uri)

        properties = [e["uri"] for e in entries]
        labels = {
            e["uri"]: e["display_name"]
            for e in entries
            if e["display_name"]
        }

        if not properties:
            logger.warning(
                f"No gui:hasDisplayName annotations found for {class_uri}; "
                "property display will be empty."
            )

        if title is None:
            local = (
                full_uri.split("#")[-1]
                if "#" in full_uri
                else full_uri.split("/")[-1]
            )
            title = re.sub(r"([a-z])([A-Z])", r"\1 \2", local) + " Properties"

        return cls(
            title=title,
            properties=properties,
            property_labels=labels,
            **kwargs,
        )
