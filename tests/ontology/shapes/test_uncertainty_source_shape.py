"""SHACL + vocabulary tests for ``dyn:hasUncertaintySource``.

The predicate records which estimator produced a parameter card's
``qudt:standardUncertainty`` values.  It matters because the five
estimators in the vocabulary are not interchangeable and a bare standard
error cannot be interpreted without knowing which one it is: on the
SS316 campaign the Fit method's cluster bootstrap runs 15-59x its
analytic Jacobian SE, and the PINN's cluster-robust sandwich runs 50-80x
its own Gauss-Newton curvature SE.  A card read under the wrong estimator
is off by an order of magnitude with nothing to warn on.

Two things are pinned here:

- The enum accepts every value the writers emit and rejects anything
  else.  ``cluster_robust`` (PINN, from 2026-08-25) and ``ensemble_iqr``
  (ensemble cards) are the two newest.
- The ``sh:in`` list is the *only* declaration of the vocabulary.  It used
  to be mirrored by a ``gui:hasValidValues`` string on the property, and
  this module pinned the two in step, because two hand-maintained lists in
  two files drift silently -- the form would offer a value that fails
  validation on save, or omit one that is legal.  The annotation was
  removed 2026-09-22 (nothing read it; the form builder now reads ``sh:in``
  directly), so there is one list and nothing left to keep in step.

Also covers the domain: the predicate is deliberately domain-free (the
``dyn:hasSeed`` precedent), because ``dyn:ZAParameterCard`` is not a
subclass of ``dyn:JCParameterCard`` and carries it too.  An
``rdfs:domain dyn:JCParameterCard`` made every ZA fit card assert, by
OWL inference, that it was a Johnson-Cook card.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

DYN = Namespace("https://dynamat.utep.edu/ontology#")
GUI = Namespace("https://dynamat.utep.edu/ontology/gui#")
QUDT = Namespace("http://qudt.org/schema/qudt/")

_ROOT = Path(__file__).resolve().parents[3] / "src" / "dynamat" / "ontology"
_SHAPES_DIR = _ROOT / "shapes"
_CLASS_DIR = _ROOT / "class_properties"

#: Every value a writer emits today, with the emitter.
EMITTED_VALUES = {
    "jacobian": "fit/io/writer.py -- analytic least-squares form",
    "bootstrap": "fit/ensemble/runner.py -- cluster bootstrap",
    "hessian": "PINN Gauss-Newton curvature (pre-2026-08-25 cards)",
    "cluster_robust": "calibration_writer._BASIS_TO_SOURCE -- the sandwich",
    "ensemble_iqr": "ensemble_writer.SOURCE_ENSEMBLE_IQR -- across-seed IQR",
}


@pytest.fixture(scope="module")
def shapes_graph():
    g = Graph()
    g.parse(str(_SHAPES_DIR / "jc_calibration_shapes.ttl"), format="turtle")
    g.parse(str(_SHAPES_DIR / "qudt_shapes.ttl"), format="turtle")
    g.parse(str(_CLASS_DIR / "jc_calibration_class.ttl"), format="turtle")
    return g


@pytest.fixture(scope="module")
def class_graph():
    g = Graph()
    g.parse(str(_CLASS_DIR / "jc_calibration_class.ttl"), format="turtle")
    return g


def _card_graph(source: str | None) -> Graph:
    """Minimal ``dyn:JCParameterCard`` carrying only what the enum needs."""
    g = Graph()
    card = DYN["TestCard"]
    g.add((card, RDF.type, DYN.JCParameterCard))
    g.add((card, RDF.type, OWL.NamedIndividual))
    if source is not None:
        g.add((card, DYN.hasUncertaintySource,
               Literal(source, datatype=XSD.string)))
    return g


def _source_violations(data_graph: Graph, shapes_graph: Graph) -> list[str]:
    """Validation messages that name ``hasUncertaintySource``.

    A minimal card fails the shape's other property constraints (the five
    JC parameters are ``sh:minCount 1``), so conformance alone cannot
    isolate the enum -- filter the report to this predicate.
    """
    from pyshacl import validate

    _conforms, results_graph, _text = validate(
        data_graph=data_graph, shacl_graph=shapes_graph,
        inference=None, advanced=True,
    )
    SH = Namespace("http://www.w3.org/ns/shacl#")
    return [
        str(node) for node in results_graph.objects(None, SH.resultPath)
        if str(node) == str(DYN.hasUncertaintySource)
    ]


class TestVocabularyAccepted:
    """Every value a writer emits must validate."""

    @pytest.mark.parametrize("value", sorted(EMITTED_VALUES))
    def test_emitted_value_is_legal(self, value, shapes_graph):
        assert not _source_violations(_card_graph(value), shapes_graph), (
            f"{value!r} is emitted by {EMITTED_VALUES[value]} but the "
            f"SHACL sh:in list rejects it"
        )

    def test_absent_is_legal(self, shapes_graph):
        """Cards predating the selector carry no stamp; that is not an error."""
        assert not _source_violations(_card_graph(None), shapes_graph)


class TestVocabularyClosed:
    """The enum is a closed list, not a free string."""

    def test_unknown_estimator_is_rejected(self, shapes_graph):
        assert _source_violations(_card_graph("profile_likelihood"), shapes_graph)

    def test_near_miss_spelling_is_rejected(self, shapes_graph):
        """``sandwich`` is what the estimator is called in the literature."""
        assert _source_violations(_card_graph("sandwich"), shapes_graph)


def _shacl_enum(shapes_graph, predicate):
    """The ``sh:in`` members constraining ``predicate``, as a set of strings."""
    from rdflib.collection import Collection

    SH = Namespace("http://www.w3.org/ns/shacl#")
    values: set[str] = set()
    for shape in shapes_graph.subjects(SH.path, predicate):
        for collection in shapes_graph.objects(shape, SH["in"]):
            values |= {str(v) for v in Collection(shapes_graph, collection)}
    return values


class TestOneListOnly:
    """``sh:in`` is the single declaration of this vocabulary."""

    def test_shacl_enum_covers_every_emitted_value(self, shapes_graph):
        """The list a writer can emit into and the list SHACL accepts agree.

        This is the assertion that used to be split across ``sh:in`` and
        ``gui:hasValidValues``.  With one list it is a single comparison.
        """
        assert _shacl_enum(shapes_graph, DYN.hasUncertaintySource) == set(
            EMITTED_VALUES
        )

    def test_property_declares_no_gui_valid_values(self, class_graph):
        """The retired annotation must not come back.

        ``gui:hasValidValues`` was a second, unvalidated copy of this list.
        Re-adding it would reintroduce exactly the drift the enum above
        exists to prevent, and silently: nothing reads it, so a wrong list
        would never surface in the GUI.
        """
        assert (
            class_graph.value(DYN.hasUncertaintySource, GUI.hasValidValues)
            is None
        )
        assert class_graph.value(
            DYN.hasUncertaintySource, GUI.hasDisplayName
        ) is not None, "property lost its GUI annotation"

    def test_form_builder_would_offer_exactly_the_legal_values(
        self, shapes_graph,
    ):
        """The dropdown is built from the same list SHACL validates against.

        Pins the mechanism, not just the data: ``GUISchemaBuilder`` walks
        ``sh:path`` -> ``sh:in`` -> ``rdf:rest*/rdf:first`` for a string
        property whose range yields no individuals.  Reproduced here over
        the shapes graph so a change to the traversal is caught.
        """
        rows = shapes_graph.query(
            """
            SELECT ?value WHERE {
                ?propertyShape sh:path dyn:hasUncertaintySource ;
                               sh:in/rdf:rest*/rdf:first ?value .
            }
            """,
            initNs={"sh": Namespace("http://www.w3.org/ns/shacl#"), "dyn": DYN},
        )
        assert {str(row["value"]) for row in rows} == set(EMITTED_VALUES)


class TestDomainFree:
    """A ZA card carries this predicate; an rdfs:domain would mistype it."""

    def test_no_rdfs_domain_declared(self, class_graph):
        domains = list(
            class_graph.objects(DYN.hasUncertaintySource, RDFS.domain)
        )
        assert domains == [], (
            "rdfs:domain dyn:JCParameterCard makes every ZA card carrying "
            "this predicate infer as a Johnson-Cook card; dyn:ZAParameterCard "
            "is not a subclass of it.  Follow the dyn:hasSeed precedent -- "
            "domain-free, enforced per class by SHACL."
        )

    def test_still_a_functional_datatype_property(self, class_graph):
        types = set(class_graph.objects(DYN.hasUncertaintySource, RDF.type))
        assert OWL.DatatypeProperty in types
        assert OWL.FunctionalProperty in types
        assert class_graph.value(
            DYN.hasUncertaintySource, RDFS.range,
        ) == XSD.string


class TestEnsembleCardInheritsTheEnum:
    """``dyn:EnsembleParameterCard`` is a JC card subclass.

    SHACL ``sh:targetClass`` selects subclass instances too, so the JC
    card's enum already governs an ensemble card -- no second shape.  If
    that subClassOf ever goes, ``ensemble_iqr`` silently stops being
    validated anywhere.
    """

    def test_subclass_axiom_present(self, class_graph):
        assert (
            DYN.EnsembleParameterCard, RDFS.subClassOf, DYN.JCParameterCard,
        ) in class_graph

    def test_ensemble_iqr_validates_on_an_ensemble_card(self, shapes_graph):
        g = Graph()
        card = DYN["EnsCard"]
        g.add((card, RDF.type, DYN.EnsembleParameterCard))
        g.add((card, DYN.hasUncertaintySource,
               Literal("ensemble_iqr", datatype=XSD.string)))
        assert not _source_violations(g, shapes_graph)
