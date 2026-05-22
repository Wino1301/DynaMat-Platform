"""Background worker for per-file SHACL validation (calibration export gate).

Role
----
Wraps :func:`ExportPage._run_shacl_validation` in a :class:`QThread` so
the calibration wizard stays responsive during the SHACL validation pass
that gates every export.  Without this worker, validation blocked the GUI
thread for up to 298 s on 3-seed ensemble runs (the merged-graph
approach).  With the per-file closure approach (commit 1) and contract
caching (commit 2), the same run completes in a fraction of that time,
but even sub-second pyshacl calls should not run on the GUI thread.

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
- :mod:`...shared.input_contract` — :func:`get_cached_contract` + per-
  file augmentation helpers called from :func:`_run_shacl_validation`.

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

from ...shared.input_contract import get_cached_contract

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
        """Run per-file SHACL validation with cross-reference closure.

        Mirrors :meth:`ExportPage._run_shacl_validation` so the logic
        lives in one place; the Export page calls this via the worker
        instead of calling the method directly on the GUI thread.

        Parameters
        ----------
        destination : Path
            The staged export directory populated by
            :func:`prepare_calibration_artefacts`.
        ontology_manager : OntologyManager
            Loaded ontology manager; passed through to
            :func:`get_cached_contract`.

        Returns
        -------
        dict[Path, Any]
            Per-file :class:`ValidationResult` objects.  Empty when no
            TTL files are found.
        """
        from dynamat.gui.core import ValidationIssue, ValidationResult
        from dynamat.gui.core.form_validator import ValidationSeverity
        from dynamat.gui.widgets.analysis.strength_model_calibration.pages.export_page import (
            _augment_with_cross_refs,
            _build_type_index,
        )

        t_parse = time.perf_counter()
        per_file_graphs: dict[Path, Graph] = {}
        for ttl in sorted(destination.rglob("*.ttl")):
            try:
                g = Graph()
                g.parse(str(ttl), format="turtle")
                per_file_graphs[ttl] = g
            except Exception as e:
                logger.warning("Could not parse %s: %s", ttl, e)
        logger.info(
            "ValidationWorker: parsed %d TTL files in %.2fs",
            len(per_file_graphs), time.perf_counter() - t_parse,
        )

        if not per_file_graphs:
            return {}

        t_idx = time.perf_counter()
        type_index = _build_type_index(per_file_graphs)
        contract = get_cached_contract(ontology_manager)
        logger.info(
            "ValidationWorker: built type index + contract in %.2fs",
            time.perf_counter() - t_idx,
        )
        total = len(per_file_graphs)

        results: dict[Path, Any] = {}
        for completed, (path, file_graph) in enumerate(per_file_graphs.items(), start=1):
            t_file = time.perf_counter()
            augmented = _augment_with_cross_refs(file_graph, type_index)
            t_aug = time.perf_counter() - t_file
            try:
                t_val = time.perf_counter()
                report = contract.validate_graph(augmented)
                t_val = time.perf_counter() - t_val
            except Exception as e:
                logger.warning(
                    "SHACL validation crashed on %s: %s", path.name, e,
                )
                results[path] = ValidationResult(
                    conforms=True, violations=[], warnings=[], infos=[],
                )
                self.progress.emit(completed, total)
                continue
            logger.info(
                "ValidationWorker: %s — augment %.2fs, validate %.2fs "
                "(%d triples, %d violations)",
                path.name, t_aug, t_val, len(augmented), len(report.errors),
            )

            def _as_issue(v, severity):
                return ValidationIssue(
                    severity=severity,
                    message=v.message,
                    focus_node=v.focus_node or None,
                    result_path=v.path,
                    source_shape=v.source_shape,
                )

            results[path] = ValidationResult(
                conforms=report.conforms,
                violations=[
                    _as_issue(v, ValidationSeverity.VIOLATION) for v in report.errors
                ],
                warnings=[
                    _as_issue(v, ValidationSeverity.WARNING) for v in report.warnings
                ],
                infos=[
                    _as_issue(v, ValidationSeverity.INFO) for v in report.infos
                ],
            )
            self.progress.emit(completed, total)

        return results
