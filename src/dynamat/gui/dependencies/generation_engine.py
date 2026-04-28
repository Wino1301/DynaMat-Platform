"""
DynaMat Platform - Generation Engine

Template-based value generation for form fields. Generates formatted values
such as specimen IDs from templates with placeholders.

Supports automatic sequence numbering by scanning existing specimens in the
user_data directory, and material code extraction from ontology individuals.

Example:
    >>> from dynamat.gui.dependencies import GenerationEngine
    >>> engine = GenerationEngine(ontology_manager)
    >>> specimen_id = engine.generate(
    ...     template="DYNML-{materialCode}-{sequence}",
    ...     inputs={"materialCode": "AL6061", "sequence": 42}
    ... )
    >>> print(specimen_id)  # "DYNML-AL6061-0042"
"""

import logging
import re
from datetime import datetime
from typing import Dict, Any

from rdflib import URIRef

from dynamat.config import Config

logger = logging.getLogger(__name__)


class GenerationEngine:
    """
    Handles template-based value generation for form fields.

    Provides templated value generation plus the two private helpers
    consumed directly by :class:`DependencyManager`'s generation action:
    material-code extraction from a material URI, and next-sequence
    discovery for specimen IDs.
    """

    def __init__(self, ontology_manager):
        """
        Initialize the generation engine.

        Args:
            ontology_manager: Reference to ontology manager for queries
        """
        self.logger = logging.getLogger(__name__)
        self.ontology_manager = ontology_manager
        self.logger.info("GenerationEngine initialized")

    # ============================================================================
    # PUBLIC API
    # ============================================================================

    def generate(self, template: str, inputs: Dict[str, Any]) -> str:
        """
        Generate a value from a template and inputs.

        Args:
            template: Template string with {placeholders}
            inputs: Dictionary of input values

        Returns:
            Generated string

        Example:
            template = "DYNML-{materialCode}-{sequence}"
            inputs = {"materialCode": "AL001", "sequence": 5}
            result = "DYNML-AL001-0005"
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

    def _process_inputs(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process inputs before template formatting.

        Handles special processing like:
        - URI extraction (materialCode from material URI)
        - Sequence number formatting (4-digit zero-pad)
        - Date formatting (YYYYMMDD)
        """
        processed = {}

        for key, value in inputs.items():
            if key == "materialCode" and isinstance(value, str) and "#" in value:
                processed[key] = self._extract_material_code(value)
            elif key == "sequence" and isinstance(value, int):
                processed[key] = f"{value:04d}"
            elif key == "date" and isinstance(value, datetime):
                processed[key] = value.strftime("%Y%m%d")
            else:
                processed[key] = value

        return processed

    def _extract_material_code(self, material_uri: str = None, **kwargs) -> str:
        """
        Extract material code from a material URI.

        Two call patterns are supported:

        - Direct: ``_extract_material_code(material_uri)`` — pass the URI
          positionally; used by :meth:`_process_inputs`.
        - Kwargs scan: ``_extract_material_code(**inputs)`` — search the
          input mapping for any key whose name contains ``Material``
          (case-insensitive) and treat its value as the URI.  Used by
          :class:`DependencyManager` when assembling generation inputs
          straight from form-field URIs.

        Returns:
            The ``dyn:hasMaterialCode`` literal if present in the
            ontology, the URI's local name as fallback, or ``"UNKNOWN"``
            on lookup failure.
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

            # Fallback: extract local name from URI via NamespaceManager
            from dynamat.ontology import NamespaceManager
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
        Get the next sequence number for a specimen with given material code.

        Scans the specimens/ directory for existing specimen folders and extracts
        the maximum sequence number for the given material code.

        Args:
            material_code: Material code to check

        Returns:
            Next sequence number (max found + 1, or 1 if none).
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
                try:
                    sequence_num = int(match.group(1))
                    max_sequence = max(max_sequence, sequence_num)
                    found_count += 1
                except ValueError:
                    self.logger.warning(
                        f"Could not parse sequence number from folder: {folder.name}"
                    )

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
