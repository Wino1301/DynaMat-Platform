"""Unit tests for dynamat.gui.widgets.analysis.strength_model_calibration.workers.validation_worker.

``ValidationWorker`` is a :class:`QThread` that runs per-file SHACL
validation in the background so the Export page stays responsive during
the validation pass.  Tests invoke ``run()`` synchronously and patch
:func:`get_cached_contract` so no real pyshacl execution occurs.

Validates that:
- Construction wires ``_destination`` (as :class:`Path`) and
  ``_ontology_manager`` to the documented private attributes.
- The three documented signals (``finished_ok``, ``finished_error``,
  ``progress``) are exposed.
- ``run()`` happy path emits ``finished_ok`` with the per-file result
  dict returned by ``_validate``.
- ``run()`` failure path catches any exception, formats the traceback,
  and emits ``finished_error`` — the worker never raises into the Qt
  event loop.
- ``progress`` signal is emitted once per TTL file with
  ``(completed, total)`` counts.
- The returned dict contains one entry per TTL file found in the
  destination directory.
- Cross-reference type stubs: augmented graphs carry ``rdf:type``
  triples for objects referenced from sibling files.
- Partial-graph fast path: ``validate_graph`` is called exactly once
  with ``merge_ontology=False`` and staged-subject scoping (the
  default merge path cost ~600 s against a loaded catalog).
"""

from __future__ import annotations

import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF

from dynamat.ontology.input_contract import ValidationReport
from dynamat.gui.widgets.analysis.strength_model_calibration.workers.validation_worker import (
    ValidationWorker,
)

EX = Namespace("http://example.org/test#")


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def mock_om():
    """Minimal OntologyManager stub for worker construction."""
    om = MagicMock()
    om.reload_count = 0
    return om


@pytest.fixture
def worker(qtbot, tmp_path, mock_om):
    w = ValidationWorker(
        destination=tmp_path,
        ontology_manager=mock_om,
    )
    yield w
    if w.isRunning():
        w.quit()
        w.wait()


@pytest.fixture
def two_ttl_dir(tmp_path):
    """Write two minimal TTL files into tmp_path — no cross-references."""
    f1 = tmp_path / "activity.ttl"
    f1.write_text(
        "@prefix ex: <http://example.org/test#> .\n"
        "ex:Act1 a ex:Activity .\n",
        encoding="utf-8",
    )
    f2 = tmp_path / "card.ttl"
    f2.write_text(
        "@prefix ex: <http://example.org/test#> .\n"
        "ex:Card1 a ex:Card .\n",
        encoding="utf-8",
    )
    return tmp_path


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_destination_coerced_to_path(self, qtbot, mock_om, tmp_path):
        w = ValidationWorker(
            destination=str(tmp_path),
            ontology_manager=mock_om,
        )
        assert isinstance(w._destination, Path)
        assert w._destination == tmp_path

    def test_ontology_manager_stored(self, worker, mock_om):
        assert worker._ontology_manager is mock_om

    def test_signals_exposed(self, worker):
        assert hasattr(worker, "finished_ok")
        assert hasattr(worker, "finished_error")
        assert hasattr(worker, "progress")


# ============================================================================
# run() — happy path
# ============================================================================

class TestRunHappyPath:

    def test_finished_ok_emitted_with_result_dict(
        self, qtbot, tmp_path, mock_om,
    ):
        """A directory with two TTL files produces a two-entry result dict."""
        (tmp_path / "a.ttl").write_text(
            "@prefix ex: <http://example.org/test#> .\n"
            "ex:A a ex:Thing .\n",
            encoding="utf-8",
        )
        (tmp_path / "b.ttl").write_text(
            "@prefix ex: <http://example.org/test#> .\n"
            "ex:B a ex:Thing .\n",
            encoding="utf-8",
        )

        # Patch get_cached_contract to return a stub that always conforms.
        from dynamat.ontology import ValidationResult

        # A real (empty) report: the per-file attribution converts it
        # with ValidationReport.to_validation_result().
        stub_report = ValidationReport(conforms=True, violations=[])

        with patch(
            "dynamat.ontology.input_contract.get_cached_contract"
        ) as mock_contract_factory:
            stub_contract = MagicMock()
            stub_contract.ontology_graph = Graph()
            stub_contract.validate_graph.return_value = stub_report
            mock_contract_factory.return_value = stub_contract

            w = ValidationWorker(
                destination=tmp_path,
                ontology_manager=mock_om,
            )
            try:
                with qtbot.waitSignal(w.finished_ok, timeout=5000) as blocker:
                    w.run()
                result = blocker.args[0]
                assert isinstance(result, dict)
                assert len(result) == 2
                for p, vr in result.items():
                    assert isinstance(p, Path)
                    assert hasattr(vr, "conforms")
            finally:
                if w.isRunning():
                    w.quit()
                    w.wait()

    def test_empty_directory_emits_empty_dict(
        self, qtbot, tmp_path, mock_om,
    ):
        """No TTL files → finished_ok with empty dict."""
        w = ValidationWorker(destination=tmp_path, ontology_manager=mock_om)
        try:
            with qtbot.waitSignal(w.finished_ok, timeout=2000) as blocker:
                w.run()
            assert blocker.args[0] == {}
        finally:
            if w.isRunning():
                w.quit()
                w.wait()

    def test_progress_emitted_per_file(
        self, qtbot, tmp_path, mock_om,
    ):
        """``progress`` fires once per TTL with (completed, total)."""
        for i in range(3):
            (tmp_path / f"file{i}.ttl").write_text(
                f"@prefix ex: <http://example.org/test#> .\n"
                f"ex:N{i} a ex:Thing .\n",
                encoding="utf-8",
            )

        # A real (empty) report: the per-file attribution converts it
        # with ValidationReport.to_validation_result().
        stub_report = ValidationReport(conforms=True, violations=[])

        received_progress: list[tuple[int, int]] = []

        with patch(
            "dynamat.ontology.input_contract.get_cached_contract"
        ) as mock_factory:
            stub = MagicMock()
            stub.ontology_graph = Graph()
            stub.validate_graph.return_value = stub_report
            mock_factory.return_value = stub

            w = ValidationWorker(destination=tmp_path, ontology_manager=mock_om)
            w.progress.connect(lambda c, t: received_progress.append((c, t)))
            try:
                with qtbot.waitSignal(w.finished_ok, timeout=5000):
                    w.run()
                # Merged validation emits start (0/N) and end (N/N) only —
                # per-file progress isn't meaningful when all files are
                # validated in one pyshacl pass.
                assert received_progress == [(0, 3), (3, 3)]
            finally:
                if w.isRunning():
                    w.quit()
                    w.wait()

    def test_partial_graph_fast_path(self, qtbot, tmp_path, mock_om):
        """validate_graph runs once with merge_ontology=False + scoped subjects.

        Pins the partial-graph fast path (mirrors the SHPB export page,
        ac25b7f1): the default ``merge_ontology=True`` path merges the
        entire loaded ontology into the validation target and SHACL
        walks every catalog individual as a focus node — measured
        587 s on a 2-file single-seed export (2026-08-03).  The fast
        path injects type-only stubs for catalog references via
        ``augment_with_external_types`` and keeps them out of scope,
        so a regression to the default kwargs is a ~600 s perf bug.
        """
        (tmp_path / "a.ttl").write_text(
            "@prefix ex: <http://example.org/test#> .\n"
            "ex:A a ex:Thing ;\n"
            "     ex:usesCatalogItem ex:CatalogItem .\n",
            encoding="utf-8",
        )

        # A real (empty) report: the per-file attribution converts it
        # with ValidationReport.to_validation_result().
        stub_report = ValidationReport(conforms=True, violations=[])
        # Catalog graph types the referenced individual so the
        # augmentation has a stub to inject.
        catalog = Graph()
        catalog.add((EX.CatalogItem, RDF.type, EX.CatalogClass))

        with patch(
            "dynamat.ontology.input_contract.get_cached_contract"
        ) as mock_factory:
            stub = MagicMock()
            stub.ontology_graph = catalog
            stub.validate_graph.return_value = stub_report
            mock_factory.return_value = stub

            w = ValidationWorker(destination=tmp_path, ontology_manager=mock_om)
            try:
                with qtbot.waitSignal(w.finished_ok, timeout=5000):
                    w.run()
            finally:
                if w.isRunning():
                    w.quit()
                    w.wait()

            assert stub.validate_graph.call_count == 1
            call = stub.validate_graph.call_args
            assert call.kwargs["merge_ontology"] is False
            # Scope holds the staged subjects only — the catalog URI
            # stays out even though its type stub was injected.
            assert str(EX.A) in call.kwargs["scope_subjects"]
            assert str(EX.CatalogItem) not in call.kwargs["scope_subjects"]
            # The graph actually validated carries the injected stub.
            validated = call.args[0]
            assert (EX.CatalogItem, RDF.type, EX.CatalogClass) in validated


# ============================================================================
# run() — failure path
# ============================================================================

class TestRunFailure:

    def test_exception_emits_finished_error(self, qtbot, tmp_path, mock_om):
        """Any exception inside run() is caught and emitted via finished_error."""
        (tmp_path / "bad.ttl").write_text(
            "@prefix ex: <http://example.org/test#> .\n"
            "ex:X a ex:Y .\n",
            encoding="utf-8",
        )

        with patch(
            "dynamat.ontology.input_contract.get_cached_contract"
        ) as mock_factory:
            mock_factory.side_effect = RuntimeError("contract build crashed")

            w = ValidationWorker(destination=tmp_path, ontology_manager=mock_om)
            try:
                with qtbot.waitSignal(w.finished_error, timeout=2000) as blocker:
                    w.run()
                tb = blocker.args[0]
                assert "RuntimeError" in tb
                assert "contract build crashed" in tb
            finally:
                if w.isRunning():
                    w.quit()
                    w.wait()
