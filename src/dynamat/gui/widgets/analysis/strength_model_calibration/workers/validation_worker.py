"""Background worker for per-file SHACL validation (calibration export gate).

Role
----
Wraps the calibration export's SHACL gate in a :class:`QThread` so the
wizard stays responsive during the validation pass that gates every
export.  The pipeline is merge-then-validate on the partial graph:
every staged TTL is merged into one graph (so cross-file references
resolve to fully-populated subjects — the fix for the ensemble
phantom-violation storm, fcf7adbd), then validated once with the
``merge_ontology=False`` + ``scope_subjects`` fast path (so SHACL never
walks the loaded ontology's catalog individuals as focus nodes — the
same fix the SHPB export got in ac25b7f1; without it a 2-file export
took 587 s).  Even sub-second pyshacl calls should not run on the GUI
thread, hence the worker.

The worker operates on the staged destination directory produced by
:func:`prepare_calibration_artefacts`, before
:func:`finalize_calibration_export` promotes the tree to the user-facing
path.  It emits one of three signals:

- ``finished_ok`` — validation completed; carries the per-file result
  dict in the same shape :meth:`ExportPage._run_shacl_validation`
  returns.
- ``finished_error`` — an unhandled exception was raised; carries a
  formatted traceback string for display and logging.
- ``progress`` — emitted once per file validated, carrying
  ``(completed: int, total: int)`` for a progress indicator.

Ontology Terms
--------------
None directly — SHACL shapes are loaded via
:mod:`dynamat.gui.widgets.analysis.shared.input_contract`.

Related Modules
---------------
- :mod:`..pages.export_page` — consumer; wires signals to the Export
  page's validation UI.
- :mod:`...shared.input_contract` — :func:`get_cached_contract` +
  :func:`augment_with_external_types` used by :meth:`ValidationWorker._validate`.

Public API
----------
- :class:`ValidationWorker`
"""

from __future__ import annotations

import logging
import time
import traceback
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QThread, pyqtSignal

from rdflib import Graph

from ...shared.input_contract import (
    augment_with_external_types,
    get_cached_contract,
)

logger = logging.getLogger(__name__)


class ValidationWorker(QThread):
    """Run per-file SHACL validation in a background thread.

    The worker replicates the logic of
    :meth:`ExportPage._run_shacl_validation` without holding the Qt
    lock, so the wizard remains interactive while pyshacl processes
    each TTL.

    Signals
    -------
    finished_ok : dict[Path, Any]
        Per-file :class:`ValidationResult` dict; same shape as
        :meth:`ExportPage._run_shacl_validation`'s return value.
    finished_error : str
        Formatted traceback on any unhandled exception.
    progress : (int, int)
        ``(completed_count, total_count)`` emitted after each file is
        validated.  Useful for a progress bar on the Export page.
    """

    finished_ok = pyqtSignal(dict)
    finished_error = pyqtSignal(str)
    progress = pyqtSignal(int, int)

    def __init__(
        self,
        destination: Path,
        ontology_manager: Any,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._destination = Path(destination)
        self._ontology_manager = ontology_manager

    def run(self) -> None:
        try:
            results = self._validate(self._destination, self._ontology_manager)
            self.finished_ok.emit(results)
        except Exception:
            msg = traceback.format_exc()
            logger.error("ValidationWorker failed: %s", msg)
            self.finished_error.emit(msg)

    def _validate(
        self,
        destination: Path,
        ontology_manager: Any,
    ) -> dict[Path, Any]:
        """Merge every staged TTL into one graph, validate once, attribute back.

        Earlier per-file validation with type-only cross-reference
        augmentation produced phantom-target violations on ensemble
        exports: the type index injected ``rdf:type`` stubs for
        cross-file references (e.g. ``dyn:_seed_1_CalibCard`` referenced
        from the ensemble activity), which made the placeholder URIs
        into SHACL targets without their actual property triples —
        every ``sh:minCount 1`` check on those types then fired,
        producing hundreds of spurious violations and pushing a 3-seed
        export from ~3 minutes to 30 minutes.

        Merging all staged TTLs into one graph fixes both correctness
        (cross-references resolve to fully-populated subjects) and
        speed (one pyshacl pass amortises shape-graph build over all
        files); it's also the only path that gives a correct verdict
        on ensemble cross-references at all.

        The merged graph is then validated via the **partial-graph
        fast path** (``augment_with_external_types`` +
        ``merge_ontology=False`` + ``scope_subjects``), mirroring the
        SHPB export page: catalog URIs referenced from the staged
        TTLs get type-only stubs instead of merging the whole
        ontology into the validation target.  With the default
        merge path, SHACL walked every catalog individual in the
        loaded ontology as a focus node — 587 s wall time on a
        2-file single-seed export against a loaded data catalog
        (2026-08-03) — before the scope filter threw their
        violations away.

        Per-file attribution is done by lookup: each file's URI
        subjects + BNodes are captured at parse time, then violations
        whose focus_node matches a file's subject set are attributed
        there.  Unattributable violations (catalog individuals from
        the ontology graph) are dropped — the
        :meth:`InputContract.validate_graph` ``scope_to_data`` filter
        already drops most of those, but the safety net catches the
        rest.
        """
        from rdflib import BNode, URIRef

        from dynamat.ontology import ValidationIssue, ValidationResult
        from dynamat.ontology import ValidationSeverity

        t_parse = time.perf_counter()
        per_file_subjects: dict[Path, set[URIRef]] = {}
        per_file_bnodes: dict[Path, set[str]] = {}
        merged = Graph()
        file_order: list[Path] = []

        for ttl in sorted(destination.rglob("*.ttl")):
            try:
                g = Graph()
                g.parse(str(ttl), format="turtle")
            except Exception as e:
                logger.warning("Could not parse %s: %s", ttl, e)
                continue
            per_file_subjects[ttl] = {
                s for s in g.subjects() if isinstance(s, URIRef)
            }
            # BNodes captured as strings so focus_node string compares
            # work without ambiguity (pyshacl returns focus_node as str).
            per_file_bnodes[ttl] = (
                {str(s) for s in g.subjects() if isinstance(s, BNode)}
                | {str(o) for o in g.objects() if isinstance(o, BNode)}
            )
            merged += g
            file_order.append(ttl)
        logger.info(
            "ValidationWorker: parsed + merged %d files in %.2fs (%d triples)",
            len(file_order), time.perf_counter() - t_parse, len(merged),
        )

        if not file_order:
            return {}

        contract = get_cached_contract(ontology_manager)
        # Emit a start-of-pass progress so the status bar updates
        # before the blocking validate call.  Per-file progress isn't
        # meaningful with merged validation, so we only signal
        # start (0/N) and end (N/N).
        self.progress.emit(0, len(file_order))

        # Partial-graph fast path (mirrors the SHPB export page,
        # ac25b7f1): inject only the rdf:type stubs needed for
        # sh:class resolution of catalog references, then skip the
        # full ontology merge.  The default merge_ontology=True path
        # turns every catalog individual in the loaded ontology into
        # a SHACL focus node — measured 587 s on a 2-file single-seed
        # export (2026-08-03) — even though scope filtering discards
        # their violations afterwards.  Cross-file references between
        # staged TTLs still resolve to fully-populated subjects
        # because all staged files are merged above; only *catalog*
        # URIs get type-only stubs, and scope_subjects keeps them out
        # of the report.
        t_val = time.perf_counter()
        scope_subjects = {str(s) for s in merged.subjects()}
        augmented = augment_with_external_types(
            merged, contract.ontology_graph,
        )
        report = contract.validate_graph(
            augmented,
            merge_ontology=False,
            scope_subjects=scope_subjects,
        )
        logger.info(
            "ValidationWorker: validate_graph (merged, partial-graph) in %.2fs "
            "(%d violations, %d warnings, %d infos)",
            time.perf_counter() - t_val,
            len(report.errors), len(report.warnings), len(report.infos),
        )

        results: dict[Path, ValidationResult] = {
            p: ValidationResult(
                conforms=True, violations=[], warnings=[], infos=[],
            )
            for p in file_order
        }

        def attribute(focus_str: str) -> Path | None:
            """Find which file owns ``focus_str`` as a subject."""
            if not focus_str:
                return None
            try:
                focus_uri = URIRef(focus_str)
            except Exception:
                focus_uri = None
            for p in file_order:
                if focus_uri is not None and focus_uri in per_file_subjects[p]:
                    return p
                if focus_str in per_file_bnodes[p]:
                    return p
            return None

        def _as_issue(v, severity):
            return ValidationIssue(
                severity=severity,
                message=v.message,
                focus_node=v.focus_node or None,
                result_path=v.path,
                source_shape=v.source_shape,
            )

        for v in report.errors:
            owner = attribute(v.focus_node)
            if owner is None:
                continue
            results[owner].violations.append(
                _as_issue(v, ValidationSeverity.VIOLATION),
            )
            results[owner].conforms = False
        for v in report.warnings:
            owner = attribute(v.focus_node)
            if owner is None:
                continue
            results[owner].warnings.append(
                _as_issue(v, ValidationSeverity.WARNING),
            )
        for v in report.infos:
            owner = attribute(v.focus_node)
            if owner is None:
                continue
            results[owner].infos.append(
                _as_issue(v, ValidationSeverity.INFO),
            )

        self.progress.emit(len(file_order), len(file_order))
        return results
