"""
Tests for :func:`validate_export_tree`'s failure modes: the export gate fails closed.

Every calibration export (the Export page, its worker, the seed
campaign) blocks on any per-file violation.  These pin that the gate
itself never waves a tree through unchecked:

- a clean tree conforms (the validator runs once over the merged tree);
- a validator crash gives every file one violation naming the error
  (until 2026-10-19 it returned all-conforming results);
- a TTL that does not parse gets a violation of its own, and the rest
  of the tree is still validated (it used to be left out of the results);
- a tree of only unparseable files is blocked without running the
  validator; an empty tree returns no results.

The contract is a stand-in (``get_cached_contract`` patched), so no
ontology loads; ``augment_with_external_types`` runs for real.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from rdflib import Graph

from dynamat.gui.widgets.analysis.strength_model_calibration.state._export_validation import (
    validate_export_tree,
)
from dynamat.ontology import ValidationResult

GOOD = ("@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        "dyn:A dyn:linksTo dyn:B .\n")
BAD = "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\ndyn:A dyn:linksTo .\n"


@pytest.fixture
def contract(monkeypatch):
    """A stand-in InputContract: conforming report, or a crash when ``raise_with`` is set."""
    import dynamat.ontology.input_contract as input_contract

    state = SimpleNamespace(raise_with=None, calls=0)

    def validate_graph(graph, **kwargs):
        state.calls += 1
        if state.raise_with is not None:
            raise state.raise_with
        return SimpleNamespace(
            errors=[], warnings=[], infos=[],
            to_validation_result=lambda: ValidationResult(conforms=True),
        )

    fake = SimpleNamespace(ontology_graph=Graph(), validate_graph=validate_graph)
    monkeypatch.setattr(input_contract, "get_cached_contract", lambda om: fake)
    return state


def _tree(tmp_path, **files):
    for name, text in files.items():
        (tmp_path / f"{name}.ttl").write_text(text, encoding="utf-8")
    return tmp_path


def test_clean_tree_conforms(tmp_path, contract):
    results = validate_export_tree(_tree(tmp_path, card=GOOD, activity=GOOD), None)
    assert {p.name for p in results} == {"card.ttl", "activity.ttl"}
    assert all(r.conforms and not r.violations for r in results.values())
    assert contract.calls == 1


def test_validator_crash_fails_closed(tmp_path, contract):
    contract.raise_with = RuntimeError("pyshacl exploded")
    results = validate_export_tree(_tree(tmp_path, card=GOOD, activity=GOOD), None)
    assert len(results) == 2
    for result in results.values():
        assert not result.conforms
        (issue,) = result.violations
        assert "could not run" in issue.message and "pyshacl exploded" in issue.message


def test_unparseable_file_is_a_violation(tmp_path, contract):
    results = validate_export_tree(_tree(tmp_path, card=GOOD, broken=BAD), None)
    by_name = {p.name: r for p, r in results.items()}
    assert by_name["card.ttl"].conforms
    assert not by_name["broken.ttl"].conforms
    assert "cannot be parsed" in by_name["broken.ttl"].violations[0].message
    assert contract.calls == 1                     # the parseable rest is validated


def test_unparseable_file_survives_a_crash(tmp_path, contract):
    contract.raise_with = RuntimeError("boom")
    results = validate_export_tree(_tree(tmp_path, card=GOOD, broken=BAD), None)
    by_name = {p.name: r for p, r in results.items()}
    assert "cannot be parsed" in by_name["broken.ttl"].violations[0].message
    assert "could not run" in by_name["card.ttl"].violations[0].message


def test_only_unparseable_files(tmp_path, contract):
    results = validate_export_tree(_tree(tmp_path, broken=BAD), None)
    (result,) = results.values()
    assert not result.conforms
    assert contract.calls == 0


def test_empty_tree(tmp_path, contract):
    assert validate_export_tree(tmp_path, None) == {}
