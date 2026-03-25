"""
DynaMat Platform - Property Display Configuration
Configuration dataclass for PropertyDisplayWidget.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .....ontology import OntologyManager

logger = logging.getLogger(__name__)


@dataclass
class PropertyDisplayConfig:
    """
    Configuration for PropertyDisplayWidget.

    Defines which properties to display, how to label them, and how to
    resolve nested properties via object property links.

    Attributes:
        title: Title for the property display group box
        properties: List of property URIs to display (e.g., ['dyn:hasWaveSpeed', 'dyn:hasElasticModulus'])
        property_labels: Optional custom label overrides {property_uri: custom_label}
        follow_links: Optional mapping for nested property resolution
                      e.g., {'dyn:hasMaterial': ['dyn:hasWaveSpeed']} means
                      "follow the hasMaterial link to get hasWaveSpeed"
        show_empty: If True, show properties even when they have no value (as N/A)

    Example:
        >>> config = PropertyDisplayConfig(
        ...     title="Bar Material Properties",
        ...     properties=["dyn:hasWaveSpeed", "dyn:hasElasticModulus", "dyn:hasDensity"],
        ...     follow_links={"dyn:hasMaterial": ["dyn:hasWaveSpeed", "dyn:hasElasticModulus", "dyn:hasDensity"]}
        ... )
        >>> widget = PropertyDisplayWidget(config=config, ontology_manager=manager)
        >>> widget.setIndividual("dyn:IncidentBar_C350")
    """

    # Required
    title: str
    properties: List[str]

    # Optional
    property_labels: Optional[Dict[str, str]] = None
    follow_links: Optional[Dict[str, List[str]]] = None
    show_empty: bool = False

    def get_label(self, property_uri: str, default: Optional[str] = None) -> Optional[str]:
        """
        Get the display label for a property.

        Checks custom labels first, falls back to default if provided.

        Args:
            property_uri: URI of the property
            default: Default label if no custom label defined

        Returns:
            Custom label if defined, otherwise the default
        """
        if self.property_labels:
            # Check both prefixed and non-prefixed forms
            normalized = self.normalize_uri(property_uri)
            if property_uri in self.property_labels:
                return self.property_labels[property_uri]
            if normalized in self.property_labels:
                return self.property_labels[normalized]
        return default

    def normalize_uri(self, uri: str) -> str:
        """
        Normalize a URI to prefixed form (dyn:propertyName).

        Args:
            uri: Full or prefixed URI

        Returns:
            Prefixed URI (e.g., 'dyn:hasWaveSpeed')
        """
        if uri.startswith('https://dynamat.utep.edu/ontology#'):
            return f"dyn:{uri.split('#')[-1]}"
        elif '#' in uri:
            local_name = uri.split('#')[-1]
            return f"dyn:{local_name}"
        return uri

    def get_normalized_properties(self) -> List[str]:
        """
        Get the list of properties with normalized URIs.

        Returns:
            List of property URIs in dyn: prefixed form
        """
        return [self.normalize_uri(p) for p in self.properties]

    @classmethod
    def from_ontology(
        cls,
        class_uri: str,
        ontology_manager: "OntologyManager",
        title: Optional[str] = None,
        **kwargs,
    ) -> "PropertyDisplayConfig":
        """Build config from gui:hasDisplayName ontology annotations.

        Queries the ontology for all properties on *class_uri* that have
        a ``gui:hasDisplayName`` annotation.  Properties are ordered by
        ``gui:hasDisplayOrder`` and labels are taken from the display name.

        Args:
            class_uri: Full OWL class URI (e.g. ``dyn:StrainGauge``).
            ontology_manager: OntologyManager instance.
            title: Display title.  Defaults to the class local name
                (e.g. ``"StrainGauge"`` → ``"Strain Gauge Properties"``).
            **kwargs: Additional PropertyDisplayConfig fields
                (e.g. ``follow_links``, ``show_empty``).

        Returns:
            Populated PropertyDisplayConfig.
        """
        # Resolve prefixed URIs to full URIs
        full_uri = class_uri
        if not class_uri.startswith("http"):
            ns = "https://dynamat.utep.edu/ontology#"
            if ":" in class_uri:
                full_uri = ns + class_uri.split(":", 1)[1]
            else:
                full_uri = ns + class_uri

        entries = ontology_manager.get_display_properties(full_uri)

        properties = [e['uri'] for e in entries]
        labels = {e['uri']: e['display_name'] for e in entries if e['display_name']}

        if not properties:
            logger.warning(
                f"No gui:hasDisplayName annotations found for {class_uri}; "
                "property display will be empty."
            )

        # Auto-generate title from class local name if not provided
        if title is None:
            import re
            local = full_uri.split("#")[-1] if "#" in full_uri else full_uri.split("/")[-1]
            title = re.sub(r"([a-z])([A-Z])", r"\1 \2", local) + " Properties"

        return cls(
            title=title,
            properties=properties,
            property_labels=labels,
            **kwargs,
        )
