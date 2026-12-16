"""Tests for ``tools/migrations/backfill_value_roles.py``.

Pins the contract of the value-role backfill over a synthetic data tree
shaped like the real one, with a small T-Box of role annotations:

- each of the eleven rules gives its role: a "Computed" source Determined; a
  value on a ``dyn:ShiftSearchRun`` Determined; an "Experimental" gauge
  distance Determined; a citation opening "Derived" Determined, opening
  "Measured" Measured (the word later in a citation does not count),
  naming a specification / the RelPulse handbook Specified, opening with
  a web search Measured; an "Experimental" process value Measured; a
  corridor Specified where the property holds it; else the entry role;
- several values under one predicate, a labelled node two subjects
  reference and the writers' layouts each get their own role, appended
  to the node's ``a`` list (``a qudt:QuantityValue, dyn:MeasuredValue``);
- a role the property does not hold is a conflict, left untyped and
  listed; bare numbers are counted, not typed; already-typed values are
  left alone and a second run plans nothing;
- the report flags the roles that differ from today's read (the source
  word, else the entry role);
- a missing ``@prefix dyn:`` is added; untouched bytes (CRLF included)
  survive; the dry run writes nothing; a failed graph check, or a node
  split over two statements, leaves the file alone and exits 1;
- the role table read from the platform ontology covers every annotated
  property, each entry role inside its order.
"""

from __future__ import annotations

import difflib
import importlib.util
import sys
from collections import Counter
from pathlib import Path

import pytest
from rdflib import Graph, Literal, Namespace
from rdflib.namespace import XSD

from dynamat.ontology.value_roles import role_of_node

_SCRIPT = Path(__file__).resolve().parents[3] / "tools" / "migrations" / "backfill_value_roles.py"

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")

_TBOX = """
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
dyn:hasStrikerVelocity dyn:hasValueRole dyn:MeasuredValue ;
    dyn:hasValueRoleOrder ( dyn:DeterminedValue dyn:MeasuredValue dyn:SpecifiedValue ) .
dyn:hasPulseDuration dyn:hasValueRole dyn:DeterminedValue .
dyn:hasTransmittedShift dyn:hasValueRole dyn:SpecifiedValue ;
    dyn:hasValueRoleOrder ( dyn:SpecifiedValue dyn:DeterminedValue ) .
dyn:hasDistanceFromSpecimen dyn:hasValueRole dyn:MeasuredValue ;
    dyn:hasValueRoleOrder ( dyn:MeasuredValue dyn:DeterminedValue ) .
dyn:hasCalibrationVoltage dyn:hasValueRole dyn:SpecifiedValue ;
    dyn:hasValueRoleOrder ( dyn:MeasuredValue dyn:SpecifiedValue ) .
dyn:hasCalibrationResistance dyn:hasValueRole dyn:SpecifiedValue .
dyn:hasGaugeFactor dyn:hasValueRole dyn:SpecifiedValue .
dyn:hasWaveSpeed dyn:hasValueRole dyn:MeasuredValue ;
    dyn:hasValueRoleOrder ( dyn:DeterminedValue dyn:MeasuredValue dyn:SpecifiedValue ) .
dyn:hasElasticModulus dyn:hasValueRole dyn:MeasuredValue ;
    dyn:hasValueRoleOrder ( dyn:MeasuredValue dyn:DeterminedValue dyn:SpecifiedValue ) .
dyn:hasOriginalDiameter dyn:hasValueRole dyn:MeasuredValue ;
    dyn:hasLiteratureValueRole dyn:SpecifiedValue ;
    dyn:hasValueRoleOrder ( dyn:MeasuredValue dyn:SpecifiedValue ) .
dyn:hasMoldTemperature dyn:hasValueRole dyn:SpecifiedValue ;
    dyn:hasValueRoleOrder ( dyn:MeasuredValue dyn:SpecifiedValue ) .
dyn:hasJCYieldStrength dyn:hasValueRole dyn:DeterminedValue ;
    dyn:hasValueRoleOrder ( dyn:DeterminedValue dyn:SpecifiedValue ) .
"""

_PREFIXES = (
    "@prefix dc: <http://purl.org/dc/terms/> .\n"
    "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
    "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
    "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
    "@prefix unit: <http://qudt.org/vocab/unit/> .\n"
    "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
    "\n"
)

# A test record in the SHPB writer's layout: the computed shift is a
# labelled node (the operator's shift beside it derives from it), the
# chosen run and the search box sit on their own subjects.
_TEST = _PREFIXES + """_:N1 a qudt:QuantityValue ;
    dc:source "Computed"^^xsd:string ;
    qudt:numericValue "-12345.5"^^xsd:double ;
    qudt:unit unit:UNITLESS ;
    prov:wasGeneratedBy dyn:T1_shift_search .

dyn:T1 a dyn:SHPBCompression ;
    dyn:hasPulseDuration [ a qudt:QuantityValue ;
            dc:source "Computed"^^xsd:string ;
            qudt:numericValue "0.15"^^xsd:double ;
            qudt:unit unit:MilliSEC ] ;
    dyn:hasStrikerVelocity [ a qudt:QuantityValue ;
            qudt:numericValue "17.2"^^xsd:double ;
            qudt:unit unit:M-PER-SEC ] ;
    dyn:hasTransmittedShift _:N1,
        [ a qudt:QuantityValue ;
            dc:source "User"^^xsd:string ;
            qudt:numericValue "-12000.5"^^xsd:double ;
            qudt:unit unit:UNITLESS ;
            prov:wasDerivedFrom _:N1 ] .

dyn:T1_run a dyn:ShiftSearchRun ;
    dyn:hasTransmittedShift [ a qudt:QuantityValue ;
            qudt:numericValue "-12345.25"^^xsd:double ;
            qudt:unit unit:UNITLESS ] .

dyn:T1_alignment a dyn:AlignmentParams ;
    dyn:hasTransmittedShift [ a dyn:BoundsQuantityValue ;
            qudt:lowerBound "-12500.0"^^xsd:double ;
            qudt:upperBound "4000.0"^^xsd:double ] .

dyn:T2 a dyn:SHPBCompression ;
    dyn:hasStrikerVelocity "15.0"^^xsd:double .
"""

# Catalog entries: a bracket that opens on its own line, one-line blocks,
# two values under one predicate.
_CATALOG = _PREFIXES + """dyn:Gauge_A a dyn:StrainGauge ;
    dyn:hasCalibrationResistance [ a qudt:QuantityValue ;
            dc:bibliographicCitation "Vishay 2310B factory shunt; consistent with measured CAL A/B step ratio" ;
            dc:source "Literature" ;
            qudt:numericValue "59.88"^^xsd:double ] ;
    dyn:hasCalibrationVoltage [ a qudt:QuantityValue ;
            dc:bibliographicCitation "RelPulse reference" ;
            dc:source "Literature" ;
            qudt:numericValue "2.0"^^xsd:double ],
        [ a qudt:QuantityValue ;
            dc:bibliographicCitation "Measured CAL A + step, 2026-11-19" ;
            dc:source "User" ;
            qudt:numericValue "2.004"^^xsd:double ] ;
    dyn:hasDistanceFromSpecimen [
            a qudt:QuantityValue ;
            dc:bibliographicCitation "Far-end reflection of the transmitted wave at the C350 Consensus" ;
            dc:source "Experimental" ;
            qudt:numericValue "1222.5"^^xsd:double
        ] ;
    dyn:hasGaugeFactor [ a qudt:QuantityValue ; dc:bibliographicCitation "Spec-Sheet" ; dc:source "Literature" ; qudt:numericValue "2.1"^^xsd:double ] .

dyn:Mat_A a dyn:Material ;
    dyn:hasWaveSpeed [ a qudt:QuantityValue ; dc:bibliographicCitation "Derived: sqrt(E/rho) from E and density entries" ; dc:source "User" ; qudt:numericValue "3700.0"^^xsd:double ] ;
    dyn:hasElasticModulus [ a qudt:QuantityValue ; dc:bibliographicCitation "Web search (Google), entered by the operator" ; dc:source "Literature" ; qudt:numericValue "114000.0"^^xsd:double ] .

dyn:Bar_A a dyn:IncidentBar ;
    dyn:hasOriginalDiameter [ a qudt:QuantityValue ; dc:source "Literature" ; qudt:numericValue "9.525"^^xsd:double ] .

dyn:Shaper_A a dyn:PulseShaperDisc ;
    dyn:hasOriginalDiameter [ a qudt:QuantityValue ; dc:bibliographicCitation "Lab log 2026-11-04" ; dc:source "User" ; qudt:numericValue "6.35"^^xsd:double ] .

dyn:Batch_A a dyn:Batch ;
    dyn:hasMoldTemperature [ a qudt:QuantityValue ; dc:bibliographicCitation "Program Spec" ; dc:source "User" ; qudt:numericValue "700.0"^^xsd:double ],
        [ a qudt:QuantityValue ; dc:source "Experimental" ; qudt:numericValue "690.0"^^xsd:double ] .

dyn:Bounds_A a dyn:JCParameterBounds ;
    dyn:hasJCYieldStrength [ a dyn:BoundsQuantityValue ; qudt:lowerBound "100.0"^^xsd:double ; qudt:upperBound "900.0"^^xsd:double ] .
"""

_TREE = {
    "specimens/T1/T1_SHPBTest.ttl": _TEST,
    "individuals/catalog_individuals.ttl": _CATALOG,
}

# numericValue (or lowerBound) -> (role, rule number) of every value in _TREE.
_EXPECTED = {
    -12345.5: ("Determined", "1"),     # Computed shift, labelled node
    0.15: ("Determined", "1"),         # Computed pulse value
    17.2: ("Measured", "11"),          # gate velocity: the entry role
    -12000.5: ("Specified", "11"),     # the operator's shift
    -12345.25: ("Determined", "2"),    # the chosen run's shift
    -12500.0: ("Specified", "9"),      # the search box
    59.88: ("Specified", "11"),        # "measured" further in: not rule 5
    2.0: ("Specified", "6"),           # RelPulse handbook
    2.004: ("Measured", "5"),          # measured CAL step
    1222.5: ("Determined", "3"),       # gauge distance from pulse lags
    2.1: ("Specified", "6"),           # spec sheet
    3700.0: ("Determined", "4"),       # sqrt(E/rho)
    114000.0: ("Measured", "7"),       # web search
    700.0: ("Specified", "6"),         # Program Spec
    690.0: ("Measured", "8"),          # Experimental reading
    9.525: ("Specified", "10"),        # a bar's size from a document: nominal
    6.35: ("Measured", "11"),          # the same property read in the lab
    100.0: ("Specified", "9"),         # bounds corridor
}


@pytest.fixture(scope="module")
def mig():
    spec = importlib.util.spec_from_file_location("backfill_value_roles", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolve annotations through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tbox():
    graph = Graph()
    graph.parse(data=_TBOX, format="turtle")
    return graph


def _write(root: Path, rel: str, text: str, nl: str = "\n") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.replace("\n", nl).encode("utf-8"))
    return path


def _tree(root: Path, nl: str = "\n", files: dict[str, str] | None = None) -> dict[str, Path]:
    return {rel: _write(root, rel, text, nl) for rel, text in (files or _TREE).items()}


def _run(mig, tbox, root: Path, *, apply: bool, **kw):
    return mig.run([root], apply=apply, ontology_graph=tbox, **kw)


def _typed(outcome):
    return [d for r in outcome.results for d in r.typed]


def _graph(path: Path) -> Graph:
    graph = Graph()
    graph.parse(data=path.read_bytes().decode("utf-8"), format="turtle")
    return graph


def _roles_by_value(paths) -> dict[float, str | None]:
    """numericValue / lowerBound -> stored role of every value node in *paths*."""
    found = {}
    for path in paths:
        graph = _graph(path)
        for pred in (QUDT.numericValue, QUDT.lowerBound):
            for node, value in graph.subject_objects(pred):
                found[float(value)] = role_of_node(graph, node)
    return found


# ---------------------------------------------------------------------------
# The rules
# ---------------------------------------------------------------------------


def test_each_rule_gives_its_role(mig, tbox, tmp_path):
    paths = _tree(tmp_path)
    outcome = _run(mig, tbox, tmp_path, apply=True)
    assert not [r.problems for r in outcome.results if r.problems]
    assert _roles_by_value(paths.values()) == {v: role for v, (role, _) in _EXPECTED.items()}
    rules = Counter(d.rule.split()[0] for d in _typed(outcome))
    assert rules == Counter(rule for _, rule in _EXPECTED.values())


def test_a_role_the_property_does_not_hold_is_a_conflict(mig, tbox, tmp_path, capsys):
    text = _PREFIXES + (
        "dyn:Gauge_B a dyn:StrainGauge ;\n"
        "    dyn:hasGaugeFactor [ a qudt:QuantityValue ;\n"
        "            dc:bibliographicCitation \"Measured on the bench\" ;\n"
        "            dc:source \"User\" ;\n"
        "            qudt:numericValue \"2.05\"^^xsd:double ] .\n")
    path = _write(tmp_path, "individuals/gauges.ttl", text)
    outcome = _run(mig, tbox, tmp_path, apply=True)
    (result,) = outcome.results
    assert not result.typed and [(d.role, d.rule.split()[0]) for d in result.conflicts] == [("Measured", "5")]
    assert path.read_bytes() == text.encode("utf-8")
    assert mig.print_report(outcome, [tmp_path], apply=True) == 0
    assert "Conflicts" in capsys.readouterr().out


def test_bare_numbers_are_counted_not_typed(mig, tbox, tmp_path):
    _tree(tmp_path)
    outcome = _run(mig, tbox, tmp_path, apply=False)
    literals = Counter()
    for r in outcome.results:
        literals.update(r.literals)
    assert literals == {DYN.hasStrikerVelocity: 1}


def test_changes_from_todays_read_are_flagged(mig, tbox, tmp_path, capsys):
    _tree(tmp_path)
    outcome = _run(mig, tbox, tmp_path, apply=False)
    changed = sorted((d.legacy, d.role, d.rule.split()[0]) for d in _typed(outcome) if d.changes_read)
    # Today: the source word (Computed -> Determined), else the entry role.
    assert changed == sorted([
        ("Specified", "Determined", "2"),    # chosen run
        ("Measured", "Determined", "3"),     # gauge distance
        ("Measured", "Determined", "4"),     # sqrt(E/rho)
        ("Specified", "Measured", "5"),      # CAL step reading
        ("Specified", "Measured", "8"),      # Experimental mold temperature
        ("Determined", "Specified", "9"),    # bounds corridor
        ("Measured", "Specified", "10"),     # nominal size from a document
    ])
    mig.print_report(outcome, [tmp_path], apply=False, list_corrections=True)
    out = capsys.readouterr().out
    assert "Roles that differ from today's read" in out
    assert "individuals/catalog_individuals.ttl  Bounds_A hasJCYieldStrength: Determined -> Specified" in out


# ---------------------------------------------------------------------------
# The text edit
# ---------------------------------------------------------------------------


def test_the_role_joins_the_type_list(mig, tbox, tmp_path):
    paths = _tree(tmp_path)
    _run(mig, tbox, tmp_path, apply=True)
    test_text = paths["specimens/T1/T1_SHPBTest.ttl"].read_text(encoding="utf-8")
    assert "_:N1 a qudt:QuantityValue, dyn:DeterminedValue ;\n" in test_text
    assert "dyn:hasStrikerVelocity [ a qudt:QuantityValue, dyn:MeasuredValue ;\n" in test_text
    assert "[ a dyn:BoundsQuantityValue, dyn:SpecifiedValue ;\n" in test_text
    catalog = paths["individuals/catalog_individuals.ttl"].read_text(encoding="utf-8")
    # a bracket opening on its own line: rdflib's continuation layout
    assert "            a qudt:QuantityValue,\n                dyn:DeterminedValue ;\n" in catalog
    assert "[ a qudt:QuantityValue, dyn:SpecifiedValue ; dc:bibliographicCitation \"Spec-Sheet\"" in catalog


@pytest.mark.parametrize("nl", ["\n", "\r\n"])
def test_line_endings_and_untouched_bytes_preserved(mig, tbox, tmp_path, nl):
    paths = _tree(tmp_path, nl=nl)
    before = {rel: p.read_bytes().decode("utf-8") for rel, p in paths.items()}
    _run(mig, tbox, tmp_path, apply=True)
    for rel, path in paths.items():
        after = path.read_bytes().decode("utf-8")
        assert after.count("\r\n") == (after.count("\n") if nl == "\r\n" else 0)
        removed = [ln for ln in difflib.ndiff(before[rel].splitlines(), after.splitlines()) if ln.startswith("- ")]
        added = [ln for ln in difflib.ndiff(before[rel].splitlines(), after.splitlines()) if ln.startswith("+ ")]
        # every changed line is a type list that gained a role class
        assert len(removed) <= len(added)
        assert all("Value" in ln for ln in added)


def test_missing_dyn_prefix_is_added(mig, tbox, tmp_path):
    text = (
        "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
        "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
        "\n"
        "<https://dynamat.utep.edu/ontology#T3> "
        "<https://dynamat.utep.edu/ontology#hasStrikerVelocity> [ a qudt:QuantityValue ;\n"
        "            qudt:numericValue \"16.4\"^^xsd:double ] .\n")
    path = _write(tmp_path, "specimens/T3/T3_SHPBTest.ttl", text)
    outcome = _run(mig, tbox, tmp_path, apply=True)
    assert outcome.results[0].prefixes_added == ["dyn"]
    after = path.read_text(encoding="utf-8")
    assert "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n" in after
    assert _roles_by_value([path]) == {16.4: "Measured"}


def test_the_graph_gains_one_type_triple_per_value(mig, tbox, tmp_path):
    paths = _tree(tmp_path)
    before = {rel: len(_graph(p)) for rel, p in paths.items()}
    outcome = _run(mig, tbox, tmp_path, apply=True)
    per_file = {r.path: len(r.typed) for r in outcome.results}
    for rel, path in paths.items():
        assert len(_graph(path)) == before[rel] + per_file[path]


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------


def test_dry_run_writes_nothing(mig, tbox, tmp_path, capsys):
    paths = _tree(tmp_path)
    before = {rel: p.read_bytes() for rel, p in paths.items()}
    outcome = _run(mig, tbox, tmp_path, apply=False)
    assert len(_typed(outcome)) == len(_EXPECTED)
    assert {rel: p.read_bytes() for rel, p in paths.items()} == before
    assert mig.print_report(outcome, [tmp_path], apply=False) == 0
    assert "Dry run complete" in capsys.readouterr().out


def test_second_run_plans_nothing(mig, tbox, tmp_path):
    paths = _tree(tmp_path)
    _run(mig, tbox, tmp_path, apply=True)
    after = {rel: p.read_bytes() for rel, p in paths.items()}
    again = _run(mig, tbox, tmp_path, apply=True)
    assert not _typed(again)
    assert sum(sum(r.already.values()) for r in again.results) == len(_EXPECTED)
    assert {rel: p.read_bytes() for rel, p in paths.items()} == after


def test_failed_graph_check_leaves_file_untouched(mig, tbox, tmp_path, monkeypatch, capsys):
    paths = _tree(tmp_path)
    before = {rel: p.read_bytes() for rel, p in paths.items()}
    monkeypatch.setattr(mig, "_check_graphs", lambda marked, after, result: ["graph check: forced"])
    outcome = _run(mig, tbox, tmp_path, apply=True)
    assert {rel: p.read_bytes() for rel, p in paths.items()} == before
    assert mig.print_report(outcome, [tmp_path], apply=True) == 1
    assert "graph check: forced" in capsys.readouterr().out


def test_a_node_split_over_two_statements_is_an_unhandled_layout(mig, tbox, tmp_path):
    text = _PREFIXES + (
        "_:b1 qudt:numericValue \"18.1\"^^xsd:double .\n"
        "_:b1 a qudt:QuantityValue .\n"
        "dyn:T4 dyn:hasStrikerVelocity _:b1 .\n")
    path = _write(tmp_path, "specimens/T4/T4_SHPBTest.ttl", text)
    outcome = _run(mig, tbox, tmp_path, apply=True)
    (result,) = outcome.results
    assert result.problems and "marked twice" in result.problems[0]
    assert path.read_bytes() == text.encode("utf-8")


def test_exclude_prefix_is_honoured(mig, tbox, tmp_path):
    paths = _tree(tmp_path)
    outcome = _run(mig, tbox, tmp_path, apply=False, excludes=["individuals"])
    assert {r.path for r in outcome.results} == {paths["specimens/T1/T1_SHPBTest.ttl"]}
    assert outcome.scanned[tmp_path]["excluded"] == 1


# ---------------------------------------------------------------------------
# The platform ontology
# ---------------------------------------------------------------------------


def test_role_table_of_the_platform_ontology(mig, ontology_manager):
    table = mig.role_table(ontology_manager.graph)
    assert len(table) >= 100
    assert all(roles.entry in roles.order for roles in table.values())
    shift = table[DYN.hasTransmittedShift]
    # the chosen run's rule (Determined) is a role the shift holds
    assert shift.entry == "Specified" and "Determined" in shift.order


def test_decide_reads_the_typed_literal_source(mig, tbox):
    graph = Graph()
    node = DYN.v
    graph.add((node, Namespace("http://purl.org/dc/terms/").source, Literal("Computed", datatype=XSD.string)))
    roles = mig.role_table(tbox)[DYN.hasStrikerVelocity]
    assert mig.decide(graph, DYN.T, DYN.hasStrikerVelocity, node, roles) == ("Determined", mig.RULE_SOURCE)
