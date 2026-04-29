"""
Render template-based values declared on form constraints.

Role
----
Backs ``gui:generationTemplate`` operations on
:class:`gui:Constraint` instances.  Renders ``{placeholder}``
templates against an inputs dict, with type-specific transforms for
material URIs (resolved through ``dyn:hasMaterialCode``), sequence
numbers (zero-padded), and dates (compact ISO).  Sole consumer is
:class:`DependencyManager`'s generation action.

Ontology Terms
--------------
- ``gui:generationTemplate`` — string with ``{placeholder}`` tokens.
- ``gui:generationTarget`` — target property URI (resolved by the
  caller; this engine never sees the URI).
- ``gui:generationInputs`` — flat URIs whose resolved values land in
  the inputs dict received here.
- ``dyn:hasMaterialCode`` — looked up against the ontology graph in
  :meth:`_extract_material_code`.
- ``dyn:hasSpecimenID`` — typical generation target (specimen-ID
  templates carry a ``{sequence}`` placeholder).

Related Modules
---------------
- :mod:`dynamat.gui.dependencies.dependency_manager` — sole consumer
  (calls :meth:`generate` plus the two private helpers
  :meth:`_extract_material_code` and
  :meth:`_get_next_specimen_sequence` directly during the
  generation-action orchestration).
- :mod:`dynamat.config` — supplies ``Config.SPECIMENS_DIR`` for
  filesystem-driven sequence numbering.
- :mod:`dynamat.ontology.core` — :class:`NamespaceManager` for
  bare-local-name fallbacks on material URI extraction.

Notes
-----
- **Template-placeholder contract.**  The constants ``_MATERIAL_KEY``,
  ``_SEQUENCE_KEY``, and ``_DATE_KEY`` name the keys recognised by
  :meth:`_process_inputs` for type-specific transforms.  They map
  directly to the placeholders used in constraint TTL templates
  (``{materialCode}``, ``{sequence}``, ``{date}``); changing them
  here requires matching changes to the rules TTL.
- **URI detection delegates to NamespaceManager.**  Material-code
  extraction works uniformly on full URIs, prefixed short forms, and
  pre-extracted bare codes — :class:`NamespaceManager.extract_local_name`
  is the round-trip-safe fallback when a SPARQL lookup yields no
  ``dyn:hasMaterialCode``.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import TYPE_CHECKING, Any

from rdflib import URIRef

from dynamat.config import Config
from dynamat.ontology import NamespaceManager

if TYPE_CHECKING:
    from dynamat.ontology import OntologyManager


# Template-placeholder keys recognised by :meth:`_process_inputs`.
# Match the placeholder names used in `gui:generationTemplate` strings;
# changing them here requires matching changes to the rules TTL.
_MATERIAL_KEY = "materialCode"
_SEQUENCE_KEY = "sequence"
_DATE_KEY = "date"

# Format strings for type-specific transforms.
_SEQUENCE_FORMAT = "{:04d}"
_DATE_FORMAT = "%Y%m%d"


class GenerationEngine:
    """
    Render templates and supply specimen-ID building blocks.

    Renders ``{placeholder}`` templates via Python's ``str.format`` plus
    two private helpers that :class:`DependencyManager` calls during
    generation-action orchestration: material-code extraction (URI →
    code) and next-sequence discovery (filesystem scan).

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology used by :meth:`_extract_material_code` to look
        up ``dyn:hasMaterialCode`` against material URIs.

    Attributes
    ----------
    logger : logging.Logger
        Module logger; generation failures land here.
    ontology_manager : OntologyManager
        The injected ontology manager.
    """

    def __init__(self, ontology_manager: "OntologyManager"):
        self.logger = logging.getLogger(__name__)
        self.ontology_manager = ontology_manager
        self.logger.info("GenerationEngine initialized")

    # ============================================================================
    # PUBLIC API
    # ============================================================================

    def generate(self, template: str, inputs: dict[str, Any]) -> str:
        """
        Render *template* with *inputs* after type-specific transforms.

        Material URIs are resolved to their ``dyn:hasMaterialCode``
        value, integer sequences are zero-padded, and ``datetime``
        values are formatted as ``YYYYMMDD``.  Other inputs pass
        through verbatim.

        Parameters
        ----------
        template : str
            Template string containing ``{placeholder}`` tokens.
        inputs : dict[str, Any]
            Placeholder-name → value mapping.

        Returns
        -------
        str
            Rendered template, or the empty string when a placeholder
            is missing from *inputs* or formatting raises (the error
            is logged).

        Examples
        --------
        >>> engine = GenerationEngine(ontology_manager)
        >>> engine.generate(
        ...     "DYNML-{materialCode}-{sequence}",
        ...     {"materialCode": "https://dynamat.utep.edu/ontology#A356",
        ...      "sequence": 5},
        ... )
        'DYNML-A356-0005'
        """
        try:
            processed_inputs = self._process_inputs(inputs)
            result = template.format(**processed_inputs)
            self.logger.debug(f"Generated value: {result}")
            return result

        except KeyError as e:
            self.logger.error(f"Missing required input for template: {e}")
            return ""
        except Exception as e:
            self.logger.error(f"Generation failed: {e}")
            return ""

    # ============================================================================
    # INPUT PROCESSING
    # ============================================================================

    def _process_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Apply type-specific transforms to *inputs* before formatting.

        Recognised keys:

        - ``_MATERIAL_KEY`` (str) — resolved through
          :meth:`_extract_material_code` to a ``dyn:hasMaterialCode``
          value (or :class:`NamespaceManager` fallback).  Bare
          pre-extracted codes round-trip unchanged.
        - ``_SEQUENCE_KEY`` (int) — zero-padded via ``_SEQUENCE_FORMAT``.
        - ``_DATE_KEY`` (datetime) — formatted via ``_DATE_FORMAT``.

        Other keys pass through verbatim.
        """
        processed = {}

        for key, value in inputs.items():
            if key == _MATERIAL_KEY and isinstance(value, str):
                # _extract_material_code is round-trip-safe for both URIs
                # and bare codes — NamespaceManager handles either shape.
                processed[key] = self._extract_material_code(value)
            elif key == _SEQUENCE_KEY and isinstance(value, int):
                processed[key] = _SEQUENCE_FORMAT.format(value)
            elif key == _DATE_KEY and isinstance(value, datetime):
                processed[key] = value.strftime(_DATE_FORMAT)
            else:
                processed[key] = value

        return processed

    def _extract_material_code(self, material_uri: str | None = None, **kwargs) -> str:
        """
        Extract the material code for *material_uri*.

        Two call patterns are supported:

        - Direct: ``_extract_material_code(material_uri)`` — pass the
          URI positionally; used by :meth:`_process_inputs`.
        - Kwargs scan: ``_extract_material_code(**inputs)`` — search
          the input mapping for any key whose name contains
          ``Material`` (case-insensitive) and treat its value as the
          URI.  Used by :class:`DependencyManager` when assembling
          generation inputs straight from form-field URIs.

        Parameters
        ----------
        material_uri : str or None, optional
            Material URI, prefixed short form, or bare local name.
            ``None`` triggers the kwargs-scan path.
        **kwargs
            Inputs mapping when *material_uri* is ``None``.

        Returns
        -------
        str
            The ``dyn:hasMaterialCode`` literal if present, the URI's
            local name as fallback (via
            :meth:`NamespaceManager.extract_local_name`), or
            ``"UNKNOWN"`` on lookup failure.
        """
        if material_uri is None:
            for key, value in kwargs.items():
                if 'material' in key.lower():
                    material_uri = value
                    break

        if material_uri is None:
            self.logger.error("No material URI provided in inputs")
            return "UNKNOWN"

        try:
            query = """
            PREFIX dyn: <https://dynamat.utep.edu/ontology#>
            SELECT ?code WHERE {
                ?material dyn:hasMaterialCode ?code .
            }
            """
            material_ref = URIRef(material_uri)

            for row in self.ontology_manager.graph.query(
                query, initBindings={"material": material_ref}
            ):
                code_value = str(row.code)
                self.logger.info(
                    f"Extracted material code '{code_value}' for URI '{material_uri}'"
                )
                return code_value

            # Fallback: extract local name — round-trip-safe for bare codes.
            fallback = NamespaceManager.extract_local_name(material_uri)
            self.logger.warning(
                f"No dyn:hasMaterialCode for '{material_uri}', using local name '{fallback}'"
            )
            return fallback

        except Exception as e:
            self.logger.error(
                f"Failed to extract material code from '{material_uri}': {e}",
                exc_info=True,
            )
            return "UNKNOWN"

    def _get_next_specimen_sequence(self, material_code: str) -> int:
        """
        Return the next sequence number for *material_code*.

        Scans ``Config.SPECIMENS_DIR`` for ``DYNML-{code}-{N}`` folders
        and returns ``max(N) + 1``.  A missing directory or no
        matching folders both return ``1`` (legitimate first-specimen
        case).

        Parameters
        ----------
        material_code : str
            Material code matched against folder names, case-insensitively.

        Returns
        -------
        int
            ``max(found) + 1``, or ``1`` when no folders match or the
            directory does not yet exist.
        """
        try:
            specimens_dir = Config.SPECIMENS_DIR
            self.logger.debug(f"Looking for specimens in: {specimens_dir}")

            if not specimens_dir.exists():
                self.logger.info(
                    f"Specimens directory not found at {specimens_dir}, starting sequence at 1"
                )
                return 1

            pattern = re.compile(
                rf"DYNML-{re.escape(material_code)}-(\d+)",
                re.IGNORECASE,
            )

            max_sequence = 0
            found_count = 0
            for folder in specimens_dir.iterdir():
                if not folder.is_dir():
                    continue
                match = pattern.match(folder.name)
                if not match:
                    continue
                # `\d+` guarantees match.group(1) parses as int — no try/except needed.
                sequence_num = int(match.group(1))
                max_sequence = max(max_sequence, sequence_num)
                found_count += 1

            next_sequence = max_sequence + 1
            self.logger.info(
                f"Found {found_count} existing specimens for material '{material_code}'. "
                f"Next sequence: {next_sequence}"
            )
            return next_sequence

        except Exception as e:
            self.logger.error(
                f"Failed to get next sequence for material '{material_code}': {e}",
                exc_info=True,
            )
            return 1
