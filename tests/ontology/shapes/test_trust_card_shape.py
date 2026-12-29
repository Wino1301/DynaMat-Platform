"""The trust card without its verdict: ``dyn:ScienceTrustCardShape`` and the retired terms.

An SHPB record held quality labels (``dqv:hasQualityAnnotation``) and flags
(``dyn:hasCriticalFailure``, ``dyn:isAssessmentOverridden``) until
2026-12-28.  Archived records still name them.

Validates that:
- a card without a label or flag conforms, and so does an archived one
  that holds them (deprecated terms are not checked);
- the card's own fields are still required;
- the 31 labels, the three flags and the label gate's three properties are
  declared ``owl:deprecated``, and none of them can reach a form;
- a measurement states both indices of its samples or neither, the start
  a sample position below the end (H49, 2026-12-28); ``dyn:windowSpec``,
  which the indices replace, is deprecated.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import OWL, RDF, Graph, Literal, Namespace
from rdflib.namespace import SH, SKOS

_ROOT = Path(__file__).resolve().parents[3] / "src" / "dynamat" / "ontology"
DYN = Namespace("https://dynamat.utep.edu/ontology#")
_RETIRED = ("hasCriticalFailure", "isAssessmentOverridden", "hasOverrideReason",
            "hasAssessmentCriterion", "hasAnnotation", "hasRequired")
_CARD = """
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix dqv: <http://www.w3.org/ns/dqv#> .
@prefix oa: <http://www.w3.org/ns/oa#> .
dyn:Metric_CCC a dqv:Metric .
dyn:Card a dyn:ScienceTrustCard ;
    %s
    dqv:hasQualityMeasurement [ a dqv:QualityMeasurement ; dqv:computedOn dyn:T1 ;
        dqv:isMeasurementOf dyn:Metric_CCC ; dqv:value 9.5e-01 ] .
"""
_OLD = """dyn:hasCriticalFailure false ;
    dqv:hasQualityAnnotation [ a dqv:QualityCertificate ; oa:hasBody dyn:ValidForPlasticFlow ;
        oa:hasTarget dyn:T1 ; oa:motivatedBy dqv:qualityAssessment ] ;"""


@pytest.fixture(scope="module")
def shapes_graph():
    """The DQV shapes with the metric classes."""
    graph = Graph().parse(_ROOT / "shapes" / "dqv_shapes.ttl", format="turtle")
    return graph.parse(_ROOT / "class_properties" / "shpb_metrics_class.ttl", format="turtle")


@pytest.fixture(scope="module")
def terms():
    """Every declaration of the class and individual files."""
    graph = Graph()
    for folder in ("class_properties", "class_individuals"):
        for path in sorted((_ROOT / folder).glob("*.ttl")):
            graph.parse(path, format="turtle")
    return graph


def _violated(shapes_graph, body):
    from pyshacl import validate

    _, report, _ = validate(
        data_graph=Graph().parse(data=_CARD % body, format="turtle"),
        shacl_graph=shapes_graph, ont_graph=shapes_graph, inference=None, advanced=True)
    return {str(path).rpartition("#")[2] for path in report.objects(None, SH.resultPath)}


@pytest.mark.parametrize("old", ["", _OLD])
def test_card_conforms_with_and_without_the_retired_terms(shapes_graph, old):
    assert _violated(shapes_graph, f"dyn:hasStagesCompleted 8 ; {old}") == set()


def test_the_stage_count_is_still_required(shapes_graph):
    assert "hasStagesCompleted" in _violated(shapes_graph, "")


_MEASURED = """
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix dqv: <http://www.w3.org/ns/dqv#> .
dyn:Metric_E_bal a dqv:Metric .
dyn:Card a dyn:ScienceTrustCard ; dyn:hasStagesCompleted 8 ;
    dqv:hasQualityMeasurement [ a dqv:QualityMeasurement ; dqv:computedOn dyn:T1 ;
        dqv:isMeasurementOf dyn:Metric_E_bal ; dqv:value 1.125671e0 ; %s ] .
"""


def _conforms(shapes_graph, indices):
    from pyshacl import validate

    conforms, _, _ = validate(
        data_graph=Graph().parse(data=_MEASURED % indices, format="turtle"),
        shacl_graph=shapes_graph, ont_graph=shapes_graph, inference=None, advanced=True)
    return conforms


@pytest.mark.parametrize("indices, ok", [
    ("dyn:hasStartIndex 4802 ; dyn:hasEndIndex 19002", True),
    ("dyn:hasStartIndex 0 ; dyn:hasEndIndex 1", True),
    ("dqv:computedOn dyn:T1", True),                    # neither index: a metric of no signal, an older record
    ("dyn:hasStartIndex 4802", False),                  # one without the other
    ("dyn:hasEndIndex 19002", False),
    ("dyn:hasStartIndex 19002 ; dyn:hasEndIndex 4802", False),   # start not below the end
    ("dyn:hasStartIndex 4802 ; dyn:hasEndIndex 4802", False),
    ("dyn:hasStartIndex -1 ; dyn:hasEndIndex 10", False),
    ('dyn:hasStartIndex "4802" ; dyn:hasEndIndex 19002', False),  # not an integer
])
def test_a_measurement_states_both_indices_or_neither(shapes_graph, indices, ok):
    assert _conforms(shapes_graph, indices) is ok


def test_window_label_is_deprecated(terms):
    assert (DYN.windowSpec, OWL.deprecated, Literal(True)) in terms


def test_retired_terms_are_deprecated_and_in_no_form(terms):
    labels = [s for s in terms.subjects(RDF.type, SKOS.Concept) if s.startswith(DYN)
              and (s, OWL.deprecated, None) in terms]
    assert len(labels) == 31 and DYN.ValidForPlasticFlow in labels
    for term in (*labels, *(DYN[name] for name in _RETIRED)):
        assert (term, OWL.deprecated, Literal(True)) in terms, term
        assert not [p for p in terms.predicates(term) if "/gui#" in p], term
