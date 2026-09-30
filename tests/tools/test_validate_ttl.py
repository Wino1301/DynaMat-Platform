"""Tests for ``tools/validate_ttl.py``.

The tool validates one TTL file through the GUI form save gate
(:func:`dynamat.gui.parsers.rdf_core.validate_graph`), so these tests pin
the three behaviours that differ from the ``SHACLValidator`` engine it
used before review finding H8:

- a conforming record passes (exit status ``True``, JSON ``conforms``);
- a record missing a provenance stamp is reported, which needs the
  ``rdfs:subClassOf`` closure: ``dyn:ProvenanceStampRequiredShape``
  selects ``dyn:Entity`` descendants, and the old engine, which saw only
  the subclass links inside the file, never fired it;
- a reference to an individual defined outside the file but loaded in
  the ontology graph (here ``dyn:User_Test``, typed ``dyn:User`` by the
  ``catalog_test_users`` fixture, as a data tree's
  ``individuals/user_individuals.ttl`` does in production) resolves
  instead of raising a false ``sh:class`` violation.

The record is a bare ``dyn:Activity``: its shapes require only the three
stamps and ``dyn:hasUser``, so every result a test sees is the one it
provoked. ``OntologyManager`` inside the tool is replaced by the session
fixture, so no test builds a second manager.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools import validate_ttl

_STAMPED_ACTIVITY = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

dyn:ValidateTTL_Activity a dyn:Activity ;
    dyn:hasCreatedBy dyn:User_Test ;
    dyn:hasCreatedDate "2026-09-30"^^xsd:date ;
    dyn:hasAppVersion "0.1.0"^^xsd:string ;
    dyn:hasUser dyn:User_Test .
"""

_CREATOR_LINE = "    dyn:hasCreatedBy dyn:User_Test ;\n"


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def run_tool(ontology_manager, catalog_test_users, monkeypatch, capsys):
    """Run ``validate_ttl_file`` in JSON mode; return ``(passed, report)``."""
    monkeypatch.setattr(validate_ttl, "OntologyManager", lambda: ontology_manager)

    def _run(path: Path) -> tuple[bool, dict]:
        passed = validate_ttl.validate_ttl_file(path, json_output=True)
        return passed, json.loads(capsys.readouterr().out)

    return _run


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "record.ttl"
    path.write_text(text, encoding="utf-8")
    return path


# ============================================================================
# Save-gate engine
# ============================================================================


class TestValidateTtlFile:
    """One file through the save gate: pass, missing stamp, catalog reference."""

    def test_conforming_file_passes(self, run_tool, tmp_path):
        passed, report = run_tool(_write(tmp_path, _STAMPED_ACTIVITY))

        assert passed is True
        assert report["conforms"] is True
        assert report["summary"]["violations"] == 0

    def test_missing_creator_stamp_is_reported(self, run_tool, tmp_path):
        text = _STAMPED_ACTIVITY.replace(_CREATOR_LINE, "")
        assert text != _STAMPED_ACTIVITY

        passed, report = run_tool(_write(tmp_path, text))

        assert passed is False
        messages = [i["message"] for i in report["issues"] if i["severity"] == "violation"]
        assert any(m.startswith("Created By is missing") for m in messages), messages
        assert all(
            i["focus_node"] == "https://dynamat.utep.edu/ontology#ValidateTTL_Activity"
            for i in report["issues"]
        )

    def test_reference_to_loaded_individual_resolves(self, run_tool, tmp_path):
        passed, report = run_tool(_write(tmp_path, _STAMPED_ACTIVITY))

        class_failures = [
            i for i in report["issues"] if "does not have class" in i["message"]
        ]
        assert class_failures == []
        assert passed is True

    def test_human_readable_report(self, ontology_manager, catalog_test_users,
                                   monkeypatch, capsys, tmp_path):
        monkeypatch.setattr(validate_ttl, "OntologyManager", lambda: ontology_manager)

        passed = validate_ttl.validate_ttl_file(_write(tmp_path, _STAMPED_ACTIVITY))

        out = capsys.readouterr().out
        assert passed is True
        assert "[+] PASS: Validation PASSED - No issues found" in out
        assert "Violations (blocking): 0" in out


class TestValidateTtlFileErrors:
    """Unusable inputs fail without validating."""

    def test_missing_file_fails(self, capsys, tmp_path):
        passed = validate_ttl.validate_ttl_file(tmp_path / "absent.ttl", json_output=True)

        assert passed is False
        assert "File not found" in json.loads(capsys.readouterr().out)["error"]

    def test_unparseable_file_fails(self, capsys, tmp_path):
        path = _write(tmp_path, "this is not turtle .")

        passed = validate_ttl.validate_ttl_file(path, json_output=True)

        report = json.loads(capsys.readouterr().out)
        assert passed is False
        assert report["conforms"] is False
        assert report["error"]
