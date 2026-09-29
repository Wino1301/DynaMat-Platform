"""Tests for ``tools/migrations/migrate_type_bounds_nodes.py``.

Pins the contract of the H5 migration: every untyped bounds corridor
(a blank node with ``qudt:lowerBound``) gains exactly one
``a dyn:BoundsQuantityValue`` triple through a text insertion that keeps
every other byte (CRLF and LF alike); already-typed corridors, corridors
with another type, named subjects and point values are left alone; the
dry run writes nothing; ``--exclude`` is honoured; and the three layouts
the tool meets in the real data tree (calibration card, crash-recovery
card, bounds catalogue) are pinned by trimmed copies of real files.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from rdflib import RDF, BNode, Graph, Namespace, URIRef
from rdflib.compare import graph_diff, isomorphic, to_isomorphic

_SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "tools" / "migrations" / "migrate_type_bounds_nodes.py"
)

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
BOUNDS = DYN.BoundsQuantityValue

_PREFIXES = (
    "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
    "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
    "@prefix qkdv: <http://qudt.org/vocab/quantitykind/> .\n"
    "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
    "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
    "@prefix unit: <http://qudt.org/vocab/unit/> .\n"
    "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
    "\n"
)

# Corridor with unit + kind, a dimensionless corridor, and a point value,
# laid out the way rdflib's serialiser writes them.
_BODY = (
    "dyn:X_Bounds a owl:NamedIndividual ;\n"
    "    dyn:hasHardeningConstant [ qudt:hasQuantityKind qkdv:ForcePerArea ;\n"
    "            qudt:lowerBound 1e+02 ;\n"
    "            qudt:unit unit:MegaPA ;\n"
    "            qudt:upperBound 8e+02 ] ;\n"
    "    dyn:hasJCHardeningExponent [ qudt:lowerBound 5e-02 ;\n"
    "            qudt:upperBound 5e-01 ] ;\n"
    "    dyn:hasReferenceStrainRate [ a qudt:QuantityValue ;\n"
    "            qudt:hasQuantityKind qkdv:StrainRate ;\n"
    "            qudt:numericValue 3e+03 ;\n"
    "            qudt:unit unit:PER-SEC ] .\n"
)
_BODY_TYPED = (
    "dyn:X_Bounds a owl:NamedIndividual ;\n"
    "    dyn:hasHardeningConstant [ a dyn:BoundsQuantityValue ;\n"
    "            qudt:hasQuantityKind qkdv:ForcePerArea ;\n"
    "            qudt:lowerBound 1e+02 ;\n"
    "            qudt:unit unit:MegaPA ;\n"
    "            qudt:upperBound 8e+02 ] ;\n"
    "    dyn:hasJCHardeningExponent [ a dyn:BoundsQuantityValue ;\n"
    "            qudt:lowerBound 5e-02 ;\n"
    "            qudt:upperBound 5e-01 ] ;\n"
    "    dyn:hasReferenceStrainRate [ a qudt:QuantityValue ;\n"
    "            qudt:hasQuantityKind qkdv:StrainRate ;\n"
    "            qudt:numericValue 3e+03 ;\n"
    "            qudt:unit unit:PER-SEC ] .\n"
)


@pytest.fixture(scope="module")
def mig():
    spec = importlib.util.spec_from_file_location("migrate_type_bounds_nodes", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolve annotations through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


def _write(root: Path, rel: str, text: str, nl: str = "\n") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.replace("\n", nl).encode("utf-8"))
    return path


def _graph(data: bytes) -> Graph:
    return Graph().parse(data=data.decode("utf-8"), format="turtle")


def _untyped_corridors(graph: Graph) -> list:
    return [
        s for s in set(graph.subjects(QUDT.lowerBound, None))
        if isinstance(s, BNode) and not list(graph.objects(s, RDF.type))
    ]


def _assert_only_types_added(old: bytes, new: bytes, count: int) -> None:
    """New graph == old graph + one BoundsQuantityValue type per corridor."""
    before, after = _graph(old), _graph(new)
    targets = _untyped_corridors(before)
    assert len(targets) == count
    expected = Graph()
    for triple in before:
        expected.add(triple)
    for node in targets:
        expected.add((node, RDF.type, BOUNDS))
    assert isomorphic(expected, after)
    _, only_old, only_new = graph_diff(to_isomorphic(before), to_isomorphic(after))
    types = [t for t in only_new if t[1] == RDF.type and t[2] == BOUNDS]
    assert len(types) == count
    assert len(only_new) - len(only_old) == count


# ---------------------------------------------------------------------------
# Layout and line endings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nl", ["\n", "\r\n"], ids=["LF", "CRLF"])
def test_corridors_typed_bytes_preserved(mig, tmp_path: Path, nl: str):
    path = _write(tmp_path, "individuals/x.ttl", _PREFIXES + _BODY, nl)
    original = path.read_bytes()

    _, [result] = mig.run([tmp_path], apply=True)

    expected = (_PREFIXES + _BODY_TYPED).replace("\n", nl).encode("utf-8")
    assert result.problems == []
    assert result.written is True
    assert result.targets == 2
    assert path.read_bytes() == expected
    if nl == "\r\n":
        assert b"\n" not in path.read_bytes().replace(b"\r\n", b"")
    _assert_only_types_added(original, expected, 2)


def test_point_value_untouched(mig, tmp_path: Path):
    path = _write(tmp_path, "a/b.ttl", _PREFIXES + _BODY)

    mig.run([tmp_path], apply=True)

    graph = _graph(path.read_bytes())
    [point] = list(graph.subjects(QUDT.numericValue, None))
    assert set(graph.objects(point, RDF.type)) == {QUDT.QuantityValue}


def test_single_line_corridor_typed_inline(mig, tmp_path: Path):
    text = _PREFIXES + "dyn:X dyn:hasRange [ qudt:lowerBound 1 ; qudt:upperBound 2 ] .\n"
    path = _write(tmp_path, "a/b.ttl", text)

    mig.run([tmp_path], apply=True)

    assert path.read_text(encoding="utf-8") == _PREFIXES + (
        "dyn:X dyn:hasRange [ a dyn:BoundsQuantityValue ; "
        "qudt:lowerBound 1 ; qudt:upperBound 2 ] .\n"
    )


def test_bracket_on_its_own_line_gets_an_indented_line(mig, tmp_path: Path):
    text = _PREFIXES + (
        "dyn:X dyn:hasRange [\n"
        "        qudt:lowerBound 1 ;\n"
        "        qudt:upperBound 2\n"
        "    ] .\n"
    )
    path = _write(tmp_path, "a/b.ttl", text)

    mig.run([tmp_path], apply=True)

    assert path.read_text(encoding="utf-8") == _PREFIXES + (
        "dyn:X dyn:hasRange [\n"
        "        a dyn:BoundsQuantityValue ;\n"
        "        qudt:lowerBound 1 ;\n"
        "        qudt:upperBound 2\n"
        "    ] .\n"
    )


def test_labelled_blank_node_typed_and_reported(mig, tmp_path: Path):
    text = _PREFIXES + (
        "dyn:X dyn:hasRange _:b0 .\n"
        "\n"
        "_:b0 qudt:lowerBound 1 ;\n"
        "    qudt:upperBound 2 .\n"
    )
    path = _write(tmp_path, "a/b.ttl", text)
    original = path.read_bytes()

    _, [result] = mig.run([tmp_path], apply=True)

    assert result.problems == []
    assert result.labelled == 1
    assert path.read_text(encoding="utf-8") == _PREFIXES + (
        "dyn:X dyn:hasRange _:b0 .\n"
        "\n"
        "_:b0 a dyn:BoundsQuantityValue ;\n"
        "    qudt:lowerBound 1 ;\n"
        "    qudt:upperBound 2 .\n"
    )
    _assert_only_types_added(original, path.read_bytes(), 1)


def test_brackets_inside_a_string_are_not_nodes(mig, tmp_path: Path):
    # The real A356 bounds comment contains "[1.0, 1.5]".
    text = _PREFIXES + (
        'dyn:X rdfs:comment "m pinned to [1.0, 1.5]; see [ref] ]"@en ;\n'
        "    dyn:hasRange [ qudt:lowerBound 1 ;\n"
        "            qudt:upperBound 2 ] .\n"
    )
    path = _write(tmp_path, "a/b.ttl", text)

    _, [result] = mig.run([tmp_path], apply=True)

    assert result.problems == []
    assert result.written is True
    assert "[ a dyn:BoundsQuantityValue ;\n            qudt:lowerBound 1" in (
        path.read_text(encoding="utf-8")
    )


# ---------------------------------------------------------------------------
# Prefix handling
# ---------------------------------------------------------------------------


def test_missing_dyn_prefix_is_added_in_order(mig, tmp_path: Path):
    prefixes = (
        "@prefix ex: <http://example.org/> .\n"
        "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
        "\n"
    )
    body = "ex:X ex:range [ qudt:lowerBound 1 ;\n        qudt:upperBound 2 ] .\n"
    path = _write(tmp_path, "a/b.ttl", prefixes + body, "\r\n")

    _, [result] = mig.run([tmp_path], apply=True)

    assert result.prefix_added is True
    assert result.written is True
    assert path.read_bytes() == (
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        "@prefix ex: <http://example.org/> .\n"
        "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
        "\n"
        "ex:X ex:range [ a dyn:BoundsQuantityValue ;\n"
        "        qudt:lowerBound 1 ;\n"
        "        qudt:upperBound 2 ] .\n"
    ).replace("\n", "\r\n").encode("utf-8")


def test_dyn_label_bound_elsewhere_uses_full_iri(mig, tmp_path: Path):
    text = (
        "@prefix dyn: <http://example.org/other#> .\n"
        "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
        "\n"
        "dyn:X dyn:range [ qudt:lowerBound 1 ; qudt:upperBound 2 ] .\n"
    )
    path = _write(tmp_path, "a/b.ttl", text)

    _, [result] = mig.run([tmp_path], apply=True)

    assert result.full_iri is True
    assert result.prefix_added is False
    assert result.written is True
    assert (
        "[ a <https://dynamat.utep.edu/ontology#BoundsQuantityValue> ; qudt:lowerBound"
        in path.read_text(encoding="utf-8")
    )


# ---------------------------------------------------------------------------
# Skips
# ---------------------------------------------------------------------------


def test_already_typed_corridor_is_idempotent(mig, tmp_path: Path):
    path = _write(tmp_path, "a/b.ttl", _PREFIXES + _BODY_TYPED)
    original = path.read_bytes()

    _, [result] = mig.run([tmp_path], apply=True)

    assert result.problems == []
    assert result.targets == 0
    assert result.already_typed == 2
    assert result.written is False
    assert path.read_bytes() == original


def test_second_run_is_a_no_op(mig, tmp_path: Path):
    path = _write(tmp_path, "a/b.ttl", _PREFIXES + _BODY)
    mig.run([tmp_path], apply=True)
    once = path.read_bytes()

    _, [result] = mig.run([tmp_path], apply=True)

    assert result.targets == 0 and result.already_typed == 2
    assert path.read_bytes() == once


def test_other_type_and_named_subject_are_skipped_and_reported(
    mig, tmp_path: Path, capsys
):
    text = _PREFIXES + (
        "dyn:X dyn:hasA [ a qudt:QuantityValue ;\n"
        "            qudt:lowerBound 1 ;\n"
        "            qudt:upperBound 2 ] ;\n"
        "    dyn:hasB [ qudt:lowerBound 3 ;\n"
        "            qudt:upperBound 4 ] .\n"
        "\n"
        "dyn:NamedRange qudt:lowerBound 5 ;\n"
        "    qudt:upperBound 6 .\n"
    )
    path = _write(tmp_path, "a/b.ttl", text)
    original = path.read_bytes()

    exit_code = mig.main([str(tmp_path), "--apply"])

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "SKIP a/b.ttl: corridor is a blank node typed " + str(QUDT.QuantityValue) in out
    assert f"SKIP a/b.ttl: named subject {DYN.NamedRange}" in out
    after = _graph(path.read_bytes())
    # The other-typed corridor keeps only its own type; the named subject
    # gains nothing; the untyped one is typed.
    typed = set(after.subjects(RDF.type, BOUNDS))
    assert len(typed) == 1
    assert (URIRef(DYN.NamedRange), RDF.type, BOUNDS) not in after
    _assert_only_types_added(original, path.read_bytes(), 1)


# ---------------------------------------------------------------------------
# Modes and options
# ---------------------------------------------------------------------------


def test_dry_run_writes_nothing(mig, tmp_path: Path, capsys):
    path = _write(tmp_path, "calibration/M/run/card.ttl", _PREFIXES + _BODY, "\r\n")
    original = path.read_bytes()

    exit_code = mig.main([str(tmp_path)])

    out = capsys.readouterr().out
    assert exit_code == 0
    assert path.read_bytes() == original
    assert "calibration/M/run/card.ttl: type 2 corridor(s) [ok]" in out
    assert "calibration/M" in out and "Dry run complete" in out


def test_apply_diff_is_exactly_the_type_triples(mig, tmp_path: Path):
    path = _write(tmp_path, "a/b.ttl", _PREFIXES + _BODY)
    original = path.read_bytes()

    _, [result] = mig.run([tmp_path], apply=True)

    assert result.written is True
    assert result.added_types == 2
    _assert_only_types_added(original, path.read_bytes(), 2)


def test_exclude_prefix_is_honoured(mig, tmp_path: Path):
    kept = _write(tmp_path, "calibration/M/card.ttl", _PREFIXES + _BODY)
    skipped = _write(tmp_path, ".crash_recovery/run/card.ttl", _PREFIXES + _BODY)
    skipped_bytes = skipped.read_bytes()

    scanned, results = mig.run(
        [tmp_path], apply=True, excludes=[".crash_recovery/"]
    )

    assert [r.path for r in results] == [kept]
    assert skipped.read_bytes() == skipped_bytes
    assert scanned[tmp_path]["<excluded>"] == 1


def test_unparsable_file_fails_and_is_untouched(mig, tmp_path: Path):
    path = _write(tmp_path, "a/b.ttl", _PREFIXES + "dyn:X qudt:lowerBound [ .\n")
    original = path.read_bytes()

    exit_code = mig.main([str(tmp_path), "--apply"])

    assert exit_code == 1
    assert path.read_bytes() == original


# ---------------------------------------------------------------------------
# Real-shaped fixtures (trimmed copies of D:/dynamat-data/data, 2026-09-29)
# ---------------------------------------------------------------------------

# calibration/SS316/single_seed/JCFIT_SS316_001/JCFIT_SS316_001_parameter_card.ttl
# (LF): applicability conditions as an object list of corridors, beside
# DQV measurement blank nodes and a typed point value.
_REAL_CARD = (
    "@prefix dqv: <http://www.w3.org/ns/dqv#> .\n"
    "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
    "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
    "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
    "@prefix qkdv: <http://qudt.org/vocab/quantitykind/> .\n"
    "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
    "@prefix unit: <http://qudt.org/vocab/unit/> .\n"
    "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
    "\n"
    "dyn:JCFIT_SS316_001_CalibCard a owl:NamedIndividual,\n"
    "        dyn:JCParameterCard ;\n"
    "    dqv:hasQualityMeasurement [ dqv:isMeasurementOf dyn:ResidualAutocorrDataMetric ;\n"
    "            dqv:value 9.997498e-01 ],\n"
    "        [ dqv:isMeasurementOf dyn:NRMSEMetric ;\n"
    "            dqv:value 8.34587e-02 ] ;\n"
    "    prov:wasGeneratedBy dyn:JCFIT_SS316_001_CalibActivity ;\n"
    "    dyn:forMaterial dyn:SS316 ;\n"
    "    dyn:hasAppVersion \"0.1.0\"^^xsd:string ;\n"
    "    dyn:hasApplicabilityCondition [ qudt:hasQuantityKind qkdv:DimensionlessRatio ;\n"
    "            qudt:lowerBound 6.368474e-05 ;\n"
    "            qudt:unit unit:UNITLESS ;\n"
    "            qudt:upperBound 7.99448e-02 ],\n"
    "        [ qudt:hasQuantityKind qkdv:DimensionlessRatio ;\n"
    "            qudt:lowerBound 2.000786e-03 ;\n"
    "            qudt:unit unit:UNITLESS ;\n"
    "            qudt:upperBound 4.096731e-01 ],\n"
    "        [ qudt:hasQuantityKind qkdv:StrainRate ;\n"
    "            qudt:lowerBound 2.183141e+02 ;\n"
    "            qudt:unit unit:PER-SEC ;\n"
    "            qudt:upperBound 4.743475e+03 ] ;\n"
    "    dyn:hasCreatedBy dyn:User_ErwinCazares ;\n"
    "    dyn:hasHardeningConstant [ a qudt:QuantityValue ;\n"
    "            qudt:hasQuantityKind qkdv:ForcePerArea ;\n"
    "            qudt:numericValue 1.643582e+03 ;\n"
    "            qudt:standardUncertainty 1.101789e+02 ;\n"
    "            qudt:unit unit:MegaPA ] .\n"
)

# .crash_recovery/C3free_e88bhtl0/parameter_card.ttl (CRLF): ensemble
# card, same corridor layout, relative-looking dyn:_ names.
_REAL_CRASH = (
    "@prefix dqv: <http://www.w3.org/ns/dqv#> .\n"
    "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
    "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
    "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
    "@prefix qkdv: <http://qudt.org/vocab/quantitykind/> .\n"
    "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
    "@prefix unit: <http://qudt.org/vocab/unit/> .\n"
    "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
    "\n"
    "dyn:_ensemble_CalibCard a owl:NamedIndividual,\n"
    "        dyn:ZAEnsembleParameterCard ;\n"
    "    dqv:hasQualityMeasurement [ dqv:isMeasurementOf dyn:MeanBiasMetric ;\n"
    "            dqv:value 4.625605e+00 ] ;\n"
    "    prov:hadMember dyn:_seed_1_CalibCard,\n"
    "        dyn:_seed_2_CalibCard ;\n"
    "    dyn:forMaterial dyn:SS316 ;\n"
    "    dyn:hasAppVersion \"0.1.0\"^^xsd:string ;\n"
    "    dyn:hasApplicabilityCondition [ qudt:hasQuantityKind qkdv:StrainRate ;\n"
    "            qudt:lowerBound 2.183141e+02 ;\n"
    "            qudt:unit unit:PER-SEC ;\n"
    "            qudt:upperBound 4.743475e+03 ],\n"
    "        [ qudt:hasQuantityKind qkdv:DimensionlessRatio ;\n"
    "            qudt:lowerBound 2.000786e-03 ;\n"
    "            qudt:unit unit:UNITLESS ;\n"
    "            qudt:upperBound 4.096731e-01 ] ;\n"
    "    dyn:hasCreatedBy dyn:User_ErwinCazares .\n"
)

# individuals/jc_parameter_bounds_individuals.ttl (CRLF): parameter
# bounds with and without unit, a comment holding "[1.0, 1.5]", and a
# typed reference-strain-rate point value.
_REAL_BOUNDS = (
    "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
    "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
    "@prefix qkdv: <http://qudt.org/vocab/quantitykind/> .\n"
    "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
    "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
    "@prefix unit: <http://qudt.org/vocab/unit/> .\n"
    "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
    "\n"
    "dyn:A356_JCBounds a owl:NamedIndividual,\n"
    "        dyn:JCParameterBounds ;\n"
    "    rdfs:label \"A356 JC Bounds\"@en ;\n"
    "    rdfs:comment \"m pinned to the A356-T6 literature band [1.0, 1.5]: the "
    "room-temperature adiabatic T* range tops out at ~0.13.\"@en ;\n"
    "    dyn:hasHardeningConstant [ qudt:hasQuantityKind qkdv:ForcePerArea ;\n"
    "            qudt:lowerBound 1e+02 ;\n"
    "            qudt:unit unit:MegaPA ;\n"
    "            qudt:upperBound 8e+02 ] ;\n"
    "    dyn:hasJCHardeningExponent [ qudt:lowerBound 5e-02 ;\n"
    "            qudt:upperBound 5e-01 ] ;\n"
    "    dyn:hasReferenceStrainRate [ a qudt:QuantityValue ;\n"
    "            qudt:hasQuantityKind qkdv:StrainRate ;\n"
    "            qudt:numericValue 3e+03 ;\n"
    "            qudt:unit unit:PER-SEC ] ;\n"
    "    dyn:hasTargetMaterial dyn:A356 ;\n"
    "    dyn:hasThermalSofteningCoefficient [ qudt:lowerBound 1e+00 ;\n"
    "            qudt:upperBound 1.5e+00 ] .\n"
)


def _typed_version(text: str) -> str:
    """Expected rewrite: every ``[ qudt:(hasQuantityKind|lowerBound)`` head
    gains ``a dyn:BoundsQuantityValue ;`` and the old first predicate moves
    to a continuation line at the 12-space indent the serialiser uses."""
    out = []
    for line in text.split("\n"):
        for head in ("[ qudt:hasQuantityKind", "[ qudt:lowerBound"):
            if line.rstrip().endswith(";") and head in line:
                before, after = line.split("[ ", 1)
                line = f"{before}[ a dyn:BoundsQuantityValue ;\n            {after}"
                break
        out.append(line)
    return "\n".join(out)


@pytest.mark.parametrize(
    ("rel", "text", "nl", "corridors"),
    [
        ("calibration/SS316/single_seed/JCFIT_SS316_001/card.ttl", _REAL_CARD, "\n", 3),
        (".crash_recovery/C3free_e88bhtl0/parameter_card.ttl", _REAL_CRASH, "\r\n", 2),
        ("individuals/jc_parameter_bounds_individuals.ttl", _REAL_BOUNDS, "\r\n", 3),
    ],
    ids=["calibration-card", "crash-recovery", "bounds-catalogue"],
)
def test_real_shaped_files(mig, tmp_path: Path, rel, text, nl, corridors):
    path = _write(tmp_path, rel, text, nl)
    original = path.read_bytes()

    _, [result] = mig.run([tmp_path], apply=True)

    assert result.problems == []
    assert result.targets == corridors
    assert result.prefix_added is False
    assert result.written is True
    assert path.read_bytes() == _typed_version(text).replace("\n", nl).encode("utf-8")
    _assert_only_types_added(original, path.read_bytes(), corridors)
