"""
SHACL validation of RDF instance data.

Role
----
Home of :class:`ValidationResult` / :class:`ValidationIssue` /
:class:`ValidationSeverity`, the severity-bucketed result shape the GUI
form save gate returns and the results dialog renders, and of
:class:`SHACLValidator`, a single-graph validator no save gate uses any
more (the GUI form gate moved to
:class:`~dynamat.ontology.input_contract.InputContract` with the H8
change; the old gate's one-hop class inlining missed shapes on ancestor
classes).  :class:`SHACLValidator` loads every SHACL shape graph from
``ontology/shapes/`` on construction, then runs ``pyshacl`` against a
caller-supplied data graph and returns a
:class:`ValidationResult` whose issues are pre-sorted into
violations / warnings / infos so the GUI can colour-code them and the
persistence layer can decide whether to block the save.

This module used to live at ``dynamat.gui.core.form_validator``, which
inverted the platform's layering: ``ontology/__init__`` re-exported
these four names, so importing anything from :mod:`dynamat.ontology`
executed the GUI package and dragged in PyQt6.  Nothing here needs Qt —
the shapes live under ``ontology/shapes/`` and the only project
dependency is :class:`~dynamat.ontology.core.NamespaceManager` — so the
code moved to the layer that owns it and the GUI now imports *down*
into the ontology instead of the ontology importing *up* into the GUI.

Ontology Terms
--------------
- ``sh:ValidationResult`` — per-issue node emitted by pyshacl; queried
  via SPARQL in :meth:`SHACLValidator._parse_validation_results`.
- ``sh:resultSeverity``, ``sh:resultMessage``, ``sh:focusNode``,
  ``sh:resultPath``, ``sh:value``, ``sh:sourceShape`` — properties
  extracted from each validation result.
- ``sh:Violation``, ``sh:Warning``, ``sh:Info`` — severity URIs mapped
  to :class:`ValidationSeverity` members.

Related Modules
---------------
- :mod:`dynamat.ontology.core.NamespaceManager` — used to extract
  display-friendly local names from result URIs.  The only project
  dependency, and the reason this module sits beside it.
- :mod:`dynamat.ontology.input_contract` — the engine every save gate
  uses; :meth:`ValidationReport.to_validation_result` converts its
  report into this module's :class:`ValidationResult`.
- :mod:`dynamat.gui.parsers.rdf_core` — ``validate_graph`` (the GUI
  form save gate, also behind ``tools/validate_ttl.py``) returns a
  :class:`ValidationResult` built that way; it no longer calls
  :class:`SHACLValidator`.
- :func:`dynamat.ontology.create_validator` — the remaining
  :class:`SHACLValidator` caller outside the tests.
- :mod:`dynamat.gui.widgets.validation_results_dialog` — renders
  :class:`ValidationResult` to the user.

References
----------
- SHACL specification: https://www.w3.org/TR/shacl/
- pySHACL: https://github.com/RDFLib/pySHACL
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass, field
from enum import Enum

from rdflib import Graph
from rdflib.namespace import SH

try:
    from pyshacl import validate
    PYSHACL_AVAILABLE = True
except ImportError:
    PYSHACL_AVAILABLE = False
    logging.warning("pyshacl not available - SHACL validation will be skipped")

from .core import NamespaceManager

logger = logging.getLogger(__name__)


# Map SHACL severity URIs -> enum members.  Populated after the enum is
# declared below (rdflib requires the URIRefs and the enum to exist).
_SEVERITY_BY_URI: dict = {}


class ValidationSeverity(Enum):
    """
    SHACL validation severity levels.

    Attributes
    ----------
    VIOLATION : str
        Critical errors that block save operations.
    WARNING : str
        Contextual issues that allow save with user confirmation.
    INFO : str
        Informational suggestions that don't block operations.
    """

    VIOLATION = "Violation"
    WARNING = "Warning"
    INFO = "Info"


_SEVERITY_BY_URI.update({
    SH.Violation: ValidationSeverity.VIOLATION,
    SH.Warning: ValidationSeverity.WARNING,
    SH.Info: ValidationSeverity.INFO,
})


@dataclass
class ValidationIssue:
    """
    One SHACL validation result, enriched for display.

    Attributes
    ----------
    severity : ValidationSeverity
        Severity level extracted from ``sh:resultSeverity``.
    message : str
        Human-readable message from ``sh:resultMessage``.
    focus_node : str, optional
        Subject / instance URI that failed validation
        (``sh:focusNode``).
    result_path : str, optional
        Property URI that failed (``sh:resultPath``).
    value : str, optional
        Offending value (``sh:value``) as a string, if present.
    source_shape : str, optional
        URI of the SHACL shape that generated this issue
        (``sh:sourceShape``).
    """

    severity: ValidationSeverity
    message: str
    focus_node: Optional[str] = None
    result_path: Optional[str] = None
    value: Optional[str] = None
    source_shape: Optional[str] = None

    def get_display_message(self) -> str:
        """
        Render the issue as a single-line string for the results dialog.

        Returns
        -------
        str
            Format ``'[<property-local-name>] <message> (value: <value>)'``.
            Bracketed property prefix and trailing value are omitted
            when the underlying fields are missing.
        """
        parts = []

        if self.result_path:
            prop_name = NamespaceManager.extract_local_name(self.result_path)
            parts.append(f"[{prop_name}]")

        parts.append(self.message)

        if self.value:
            parts.append(f"(value: {self.value})")

        return " ".join(parts)


@dataclass
class ValidationResult:
    """
    Categorised outcome of a SHACL validation run.

    Issues are pre-split by severity so the UI can colour-code them and
    the save path can short-circuit on violations without re-scanning
    the result graph.

    Attributes
    ----------
    conforms : bool
        True when no violations exist.  Warnings and infos do **not**
        clear this flag.
    violations : list of ValidationIssue
        Critical errors; presence blocks save.
    warnings : list of ValidationIssue
        Contextual issues; save is allowed with user confirmation.
    infos : list of ValidationIssue
        Informational suggestions; never block.
    raw_report : str, optional
        Raw pyshacl text report; retained for debugging / logging.
    """

    conforms: bool
    violations: List[ValidationIssue] = field(default_factory=list)
    warnings: List[ValidationIssue] = field(default_factory=list)
    infos: List[ValidationIssue] = field(default_factory=list)
    raw_report: Optional[str] = None

    def has_blocking_issues(self) -> bool:
        """Return True when at least one violation was recorded."""
        return len(self.violations) > 0

    def has_any_issues(self) -> bool:
        """Return True when any issue of any severity was recorded."""
        return bool(self.violations or self.warnings or self.infos)

    def get_all_issues(self) -> List[ValidationIssue]:
        """
        Return every issue, ordered by severity (violations first).

        Returns
        -------
        list of ValidationIssue
            Concatenation of ``violations + warnings + infos``.
        """
        return self.violations + self.warnings + self.infos

    def get_summary(self) -> str:
        """
        Build a short human-readable count string for logs and tooltips.

        Returns
        -------
        str
            e.g. ``'2 violation(s), 1 warning(s)'`` or
            ``'No issues found'`` when the result is clean.
        """
        parts = []
        if self.violations:
            parts.append(f"{len(self.violations)} violation(s)")
        if self.warnings:
            parts.append(f"{len(self.warnings)} warning(s)")
        if self.infos:
            parts.append(f"{len(self.infos)} info")

        if not parts:
            return "No issues found"

        return ", ".join(parts)


class SHACLValidator:
    """
    Validate an RDF data graph against the platform's SHACL shapes.

    Loads every ``*.ttl`` under ``ontology/shapes/`` into a single
    shapes graph at construction time, then runs ``pyshacl`` on each
    call to :meth:`validate` and splits the results by severity.

    Parameters
    ----------
    ontology_manager : OntologyManager, optional
        When provided, shapes are loaded from
        ``ontology_manager.ontology_dir / 'shapes'``.  When ``None``,
        a relative fallback path is resolved from this module's
        location — only intended for ad-hoc scripts and notebooks.

    Attributes
    ----------
    ontology_manager : OntologyManager or None
        The manager passed at construction (used for path resolution).
    shapes_graph : rdflib.Graph or None
        Merged SHACL shapes graph.  ``None`` when loading failed or
        the directory was missing.

    Notes
    -----
    Requires :mod:`pyshacl`.  When missing, :meth:`validate` short-
    circuits with ``conforms=True`` and a note in ``raw_report`` so
    installs without the dependency do not block saving.  Log an error
    on startup and install via ``pip install pyshacl`` to re-enable.

    Examples
    --------
    ::

        validator = SHACLValidator(ontology_manager)
        result = validator.validate(data_graph)
        if result.has_blocking_issues():
            for issue in result.violations:
                print(issue.get_display_message())
    """

    def __init__(self, ontology_manager=None):
        self.ontology_manager = ontology_manager
        self.shapes_graph: Optional[Graph] = None

        if not PYSHACL_AVAILABLE:
            logger.error("pyshacl is not installed - validation will not work")
            logger.error("Install with: pip install pyshacl")

        self._load_shapes()

    def _load_shapes(self) -> None:
        """Discover and parse every SHACL shape TTL under the shapes directory."""
        try:
            if self.ontology_manager:
                shapes_dir = Path(self.ontology_manager.ontology_dir) / "shapes"
            else:
                # Fallback for scripts/notebooks constructed without an
                # OntologyManager.  This module lives in the ontology
                # package, so the shapes are a direct sibling — no
                # walking up and back down, which is what made the old
                # ``gui/core`` location's three-parent hop fragile.
                shapes_dir = Path(__file__).parent / "shapes"

            if not shapes_dir.exists():
                logger.error(f"Shapes directory not found: {shapes_dir}")
                return

            self.shapes_graph = Graph()
            shapes_loaded = 0

            for shapes_file in shapes_dir.glob("*.ttl"):
                logger.info(f"Loading SHACL shapes from: {shapes_file.name}")
                self.shapes_graph.parse(str(shapes_file), format="turtle")
                shapes_loaded += 1

            if shapes_loaded > 0:
                logger.info(f"Loaded {shapes_loaded} SHACL shape files")
            else:
                logger.warning(f"No SHACL shape files found in {shapes_dir}")

        except Exception as e:
            logger.error(f"Failed to load SHACL shapes: {e}", exc_info=True)
            self.shapes_graph = None

    def validate(self, data_graph: Graph) -> ValidationResult:
        """
        Run SHACL validation against the pre-loaded shapes graph.

        Parameters
        ----------
        data_graph : rdflib.Graph
            Instance data to validate (already serialised into RDF).

        Returns
        -------
        ValidationResult
            Issues categorised by severity.  When ``pyshacl`` is
            unavailable or shapes failed to load the result is
            ``conforms=True`` with an explanatory ``raw_report`` so
            callers fall through to save.

        Notes
        -----
        Uses ``pyshacl.validate`` with ``inference='rdfs'``,
        ``abort_on_first=False``, and both ``allow_infos`` /
        ``allow_warnings`` enabled so warnings and infos bubble up to
        the UI alongside violations.

        Cross-file ``sh:class`` resolution is **not** handled here, and
        RDFS inference sees only the ``rdfs:subClassOf`` triples present
        in *data_graph*, so a shape targeting an ancestor class misses
        instances whose class chain is not in the graph.  The save
        gates (GUI form save, calibration export, SHPB analysis
        export) and the ``dynamat --validate`` data-tree pass use
        :class:`dynamat.ontology.input_contract.InputContract`
        instead, which performs the merge-and-scope dance with
        ``inference='none'`` + manual subclass closure (the
        ``'rdfs'`` inference here would explode on a graph that
        includes both data and the full ontology).
        """
        if not PYSHACL_AVAILABLE:
            logger.error("pyshacl not available - skipping validation")
            return ValidationResult(
                conforms=True,
                raw_report="SHACL validation skipped - pyshacl not installed"
            )

        if not self.shapes_graph or len(self.shapes_graph) == 0:
            logger.warning("No SHACL shapes loaded - skipping validation")
            return ValidationResult(
                conforms=True,
                raw_report="SHACL validation skipped - no shapes loaded"
            )

        try:
            logger.info("Running SHACL validation...")

            conforms, results_graph, results_text = validate(
                data_graph=data_graph,
                shacl_graph=self.shapes_graph,
                ont_graph=None,
                inference='rdfs',
                abort_on_first=False,
                allow_infos=True,
                allow_warnings=True,
                meta_shacl=False,
                advanced=True,
                js=False,
                debug=False
            )

            logger.info(f"SHACL validation complete: conforms={conforms}")

            validation_result = self._parse_validation_results(
                conforms=conforms,
                results_graph=results_graph,
                results_text=results_text
            )

            logger.info(f"Validation summary: {validation_result.get_summary()}")

            return validation_result

        except Exception as e:
            logger.error(f"SHACL validation failed: {e}", exc_info=True)
            return ValidationResult(
                conforms=False,
                violations=[ValidationIssue(
                    severity=ValidationSeverity.VIOLATION,
                    message=f"Validation system error: {str(e)}"
                )],
                raw_report=str(e)
            )

    def _parse_validation_results(
        self,
        conforms: bool,
        results_graph: Graph,
        results_text: str,
    ) -> ValidationResult:
        """
        Parse the pyshacl results graph into a :class:`ValidationResult`.

        Parameters
        ----------
        conforms : bool
            ``conforms`` flag returned by ``pyshacl.validate``.
        results_graph : rdflib.Graph
            Graph of ``sh:ValidationResult`` nodes produced by pyshacl.
        results_text : str
            Raw text report for display.

        Returns
        -------
        ValidationResult
            Issues sorted into violations / warnings / infos.  The
            result's ``conforms`` is forced False if any violations
            were collected, even when pyshacl's own flag was True.
        """
        violations: List[ValidationIssue] = []
        warnings: List[ValidationIssue] = []
        infos: List[ValidationIssue] = []

        # Static query (no user interpolation) — safe; listed as an
        # exemplar in memory:project_sparql_fstring_hardening.md.
        query = """
        PREFIX sh: <http://www.w3.org/ns/shacl#>

        SELECT ?severity ?message ?focusNode ?resultPath ?value ?sourceShape
        WHERE {
            ?result a sh:ValidationResult ;
                    sh:resultSeverity ?severity ;
                    sh:resultMessage ?message .

            OPTIONAL { ?result sh:focusNode ?focusNode }
            OPTIONAL { ?result sh:resultPath ?resultPath }
            OPTIONAL { ?result sh:value ?value }
            OPTIONAL { ?result sh:sourceShape ?sourceShape }
        }
        ORDER BY ?severity ?resultPath
        """

        try:
            results = results_graph.query(query)

            for row in results:
                severity = _SEVERITY_BY_URI.get(row.severity)
                if severity is None:
                    logger.warning(
                        f"Unknown SHACL severity: {row.severity}, treating as Violation"
                    )
                    severity = ValidationSeverity.VIOLATION

                issue = ValidationIssue(
                    severity=severity,
                    message=str(row.message) if row.message else "Validation failed",
                    focus_node=str(row.focusNode) if row.focusNode else None,
                    result_path=str(row.resultPath) if row.resultPath else None,
                    value=str(row.value) if row.value else None,
                    source_shape=str(row.sourceShape) if row.sourceShape else None,
                )

                if severity is ValidationSeverity.VIOLATION:
                    violations.append(issue)
                elif severity is ValidationSeverity.WARNING:
                    warnings.append(issue)
                else:
                    infos.append(issue)

            logger.info(
                f"Parsed {len(violations)} violations, "
                f"{len(warnings)} warnings, {len(infos)} infos"
            )

        except Exception as e:
            logger.error(f"Failed to parse validation results: {e}", exc_info=True)

        return ValidationResult(
            conforms=conforms and len(violations) == 0,
            violations=violations,
            warnings=warnings,
            infos=infos,
            raw_report=results_text,
        )
