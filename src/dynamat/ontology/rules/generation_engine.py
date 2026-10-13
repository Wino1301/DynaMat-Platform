"""
Render template-based values declared on form constraints.

Role
----
Backs ``gui:generationTemplate`` operations on
:class:`gui:Constraint` instances.  Renders ``{placeholder}``
templates against an inputs dict, with type-specific transforms for
material URIs (resolved through ``dyn:hasMaterialCode``), sequence
numbers (zero-padded), and dates (compact ISO).  Consumers are
:class:`DependencyManager`'s generation action and
:class:`RuleEvaluator` (:meth:`GenerationEngine.template_pattern`).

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
  templates carry a ``{sequence}`` placeholder; use
  :meth:`generate_with_material_code` for those).

Related Modules
---------------
- :mod:`dynamat.gui.dependencies.dependency_manager` — live-form
  consumer.  Calls :meth:`generate_with_material_code` for
  specimen-ID templates and :meth:`generate` for plain templates.
- :mod:`dynamat.ontology.rules.rule_evaluator` — save-gate
  consumer.  Calls :meth:`template_pattern` to check a stored ID
  against the template it was rendered from.
- :mod:`dynamat.config` — supplies ``config.specimen_roots()`` for
  filesystem-driven sequence numbering.
- :mod:`dynamat.ontology.core` — :class:`NamespaceManager` for
  bare-local-name fallbacks on material URI extraction.

Notes
-----
- **Failure sentinel is ``None``.**  Both :meth:`generate` and
  :meth:`_extract_material_code` return ``None`` on failure (was
  ``""``/``"UNKNOWN"`` literals through commit 7586474).  Consumers
  branch on ``is None`` to distinguish "generation produced an empty
  string" from "generation failed".
- **Template-placeholder contract.**  The constants ``_MATERIAL_KEY``,
  ``_SEQUENCE_KEY``, and ``_DATE_KEY`` name the keys recognised by
  :meth:`_process_inputs` for type-specific transforms.  They map
  directly to the placeholders used in constraint TTL templates
  (``{materialCode}``, ``{sequence}``, ``{date}``); changing them
  here requires matching changes to the rules TTL.  ``_SEQUENCE_PATTERN``
  is the regex twin of ``_SEQUENCE_FORMAT`` used by
  :meth:`template_pattern`; the two change together.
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

from dynamat.config import config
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

# Regex matching every _SEQUENCE_FORMAT rendering (zero-padded to four
# digits, wider once the sequence passes 9999).  Change both together.
_SEQUENCE_PATTERN = r"\d{4,}"

# Stand-in rendered in place of {sequence} by template_pattern; split
# on afterwards, so it never reaches the regex.
_SEQUENCE_SENTINEL = "\x00"


class GenerationEngine:
    """
    Render templates and orchestrate specimen-ID generation.

    Renders ``{placeholder}`` templates via Python's ``str.format``
    plus a public orchestration method for the specimen-ID flow
    (material-URI → ``dyn:hasMaterialCode`` lookup → next-sequence
    discovery → template render).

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

    def generate(self, template: str, inputs: dict[str, Any]) -> str | None:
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
        str or None
            Rendered template, or ``None`` when a placeholder is
            missing from *inputs* or formatting raises (the error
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
            return None
        except Exception as e:
            self.logger.error(f"Generation failed: {e}")
            return None

    def generate_with_material_code(
        self, template: str, material_uri: str | None,
    ) -> str | None:
        """
        Orchestrate specimen-ID generation: code → sequence → render.

        Extracts the material code from *material_uri*, auto-injects a
        zero-padded sequence number when the template contains
        ``{sequence}``, and renders the template.  Replaces the inline
        orchestration that used to live in
        :meth:`DependencyManager._action_generate`.

        Parameters
        ----------
        template : str
            Template string with at minimum a ``{materialCode}``
            placeholder; may also contain ``{sequence}``.
        material_uri : str or None
            Material URI, prefixed short form, or bare code.  ``None``
            short-circuits to ``None`` return.

        Returns
        -------
        str or None
            Rendered template, or ``None`` when *material_uri* is
            ``None``, code extraction fails, or template rendering
            fails.
        """
        if material_uri is None:
            self.logger.warning("generate_with_material_code: material_uri is None")
            return None

        material_code = self._extract_material_code(material_uri)
        if material_code is None:
            self.logger.warning(
                f"Could not resolve material code for '{material_uri}' — generation aborted"
            )
            return None

        template_inputs: dict[str, Any] = {_MATERIAL_KEY: material_code}

        if "{" + _SEQUENCE_KEY + "}" in template:
            template_inputs[_SEQUENCE_KEY] = self._get_next_specimen_sequence(material_code)
            self.logger.debug(
                f"Sequence {template_inputs[_SEQUENCE_KEY]} assigned for '{material_code}'"
            )

        return self.generate(template, template_inputs)

    def template_pattern(
        self, template: str, material_uri: str | None,
    ) -> re.Pattern[str] | None:
        """
        Compile a regex matching every value the template renders for a material.

        The checking counterpart of :meth:`generate_with_material_code`:
        the material code is resolved and the template rendered by the
        same code path, with the ``{sequence}`` slot left open (any
        :data:`_SEQUENCE_FORMAT` rendering, i.e. ``\\d{4,}``), since the
        sequence depends on which folders existed at save time.  The
        save gate (:class:`RuleEvaluator`) uses it to check a stored ID
        without re-deriving the template rules.

        Parameters
        ----------
        template : str
            Template string, e.g. ``"DYNML-{materialCode}-{sequence}"``.
        material_uri : str or None
            Material URI, prefixed short form, or bare code.

        Returns
        -------
        re.Pattern or None
            Pattern for :meth:`re.Pattern.fullmatch`, or ``None`` when
            *material_uri* is ``None``, the code cannot be resolved, or
            the template has a placeholder this engine cannot fill.

        Examples
        --------
        >>> pattern = engine.template_pattern(
        ...     "DYNML-{materialCode}-{sequence}",
        ...     "https://dynamat.utep.edu/ontology#A356",
        ... )
        >>> bool(pattern.fullmatch("DYNML-A356-0012"))
        True
        """
        if material_uri is None:
            return None
        # generate() resolves the material code itself (_process_inputs).
        inputs: dict[str, Any] = {_MATERIAL_KEY: material_uri}
        if "{" + _SEQUENCE_KEY + "}" in template:
            inputs[_SEQUENCE_KEY] = _SEQUENCE_SENTINEL   # a str passes through verbatim
        rendered = self.generate(template, inputs)
        if rendered is None:
            return None
        return re.compile(
            _SEQUENCE_PATTERN.join(re.escape(part) for part in rendered.split(_SEQUENCE_SENTINEL))
        )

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

        Other keys pass through verbatim.  When
        :meth:`_extract_material_code` returns ``None``, the
        ``{materialCode}`` placeholder is dropped — the subsequent
        ``str.format`` will raise ``KeyError`` and
        :meth:`generate` will return ``None``.
        """
        processed = {}

        for key, value in inputs.items():
            if key == _MATERIAL_KEY and isinstance(value, str):
                # Round-trip-safe for both URIs and bare codes via
                # NamespaceManager.extract_local_name fallback.
                code = self._extract_material_code(value)
                if code is not None:
                    processed[key] = code
                # On None, the placeholder is dropped; format() raises KeyError.
            elif key == _SEQUENCE_KEY and isinstance(value, int):
                processed[key] = _SEQUENCE_FORMAT.format(value)
            elif key == _DATE_KEY and isinstance(value, datetime):
                processed[key] = value.strftime(_DATE_FORMAT)
            else:
                processed[key] = value

        return processed

    def _extract_material_code(self, material_uri: str) -> str | None:
        """
        Extract the material code for *material_uri*.

        Single-arg form — kwargs-scanning paths moved to the caller.
        :class:`DependencyManager` uses
        :func:`_kwarg_helpers._extract_kwarg` to find the material URI
        in a generic generation-inputs dict before calling here.

        Parameters
        ----------
        material_uri : str
            Material URI, prefixed short form, or bare local name.

        Returns
        -------
        str or None
            The ``dyn:hasMaterialCode`` literal if present, the URI's
            local name as fallback (via
            :meth:`NamespaceManager.extract_local_name`), or ``None``
            when the SPARQL query raises.
        """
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
            return None

    def _get_next_specimen_sequence(self, material_code: str) -> int:
        """
        Return the next sequence number for *material_code*.

        Scans both specimen roots (``config.specimen_roots()`` — the
        syncable tree and the restricted export-controlled twin) for
        ``DYNML-{code}-{N}`` folders and returns ``max(N) + 1`` over
        the union.  Missing directories or no matching folders return
        ``1`` (legitimate first-specimen case).  Unexpected I/O errors
        are *not* swallowed — they propagate to the caller so silent
        corruption of sequence numbering surfaces loudly.

        Parameters
        ----------
        material_code : str
            Material code matched against folder names, case-insensitively.

        Returns
        -------
        int
            ``max(found) + 1``, or ``1`` when no folders match or
            neither directory exists yet.

        Raises
        ------
        OSError
            Re-raised when iterating a specimen root fails for reasons
            other than the directory simply not existing (permission
            denied, network share unreachable, etc.).
        """
        pattern = re.compile(
            rf"DYNML-{re.escape(material_code)}-(\d+)",
            re.IGNORECASE,
        )

        max_sequence = 0
        found_count = 0
        for specimens_dir in config.specimen_roots():
            self.logger.debug(f"Looking for specimens in: {specimens_dir}")
            if not specimens_dir.exists():
                continue
            # Let OSError propagate — silent fallback to 1 on permission/network
            # errors would corrupt sequence numbering invisibly.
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
