"""The mappings to external ontologies in ``ontology/alignment/``.

Pinned here, for every file in the folder:

- it parses, and every ``dyn:`` subject is a term of the ontology;
- it only maps: SKOS relations on ``dyn:`` terms, no OWL or RDFS axiom that
  ties them to an external class, no ``owl:imports``;
- it carries a label for every term it maps to;
- the platform does not load it.

For the class alignment also that ``class_alignment_table.md``, the table
people read, states the same mappings as the graph.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, SKOS

import dynamat.ontology as ontology_pkg

DYN = Namespace("https://dynamat.utep.edu/ontology#")
_FOLDER = Path(ontology_pkg.__file__).parent / "alignment"
_FILES = sorted(_FOLDER.glob("*.ttl"))
_CLASSES = _FOLDER / "class_alignment.ttl"
_TABLE = _FOLDER / "class_alignment_table.md"

_MAPPING = {SKOS.exactMatch, SKOS.closeMatch, SKOS.narrowMatch,
            SKOS.broadMatch, SKOS.relatedMatch}
_TERM_TYPES = {OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty}

# | `dyn:Term` | release | <IRI> | label | `skos:relation` | note |
_ROW = re.compile(
    r"^\| `dyn:(\w+)` \| [^|]+ \| <([^>]+)> \| ([^|]+) \| `skos:(\w+)` \|", re.M)


def _parse(path: Path) -> Graph:
    g = Graph()
    g.parse(path, format="turtle")
    return g


def _dyn_triples(g: Graph) -> list[tuple]:
    return [t for t in g if str(t[0]).startswith(str(DYN))]


@pytest.mark.parametrize("path", _FILES, ids=lambda p: p.stem)
class TestEveryAlignment:

    def test_subjects_are_terms_of_the_ontology(self, path, ontology_manager):
        subjects = {s for s, _, _ in _dyn_triples(_parse(path))}
        assert subjects
        unknown = {s for s in subjects
                   if not _TERM_TYPES & set(ontology_manager.graph.objects(s, RDF.type))}
        assert not unknown

    def test_only_skos_mappings(self, path):
        g = _parse(path)
        assert {p for _, p, _ in _dyn_triples(g)} <= _MAPPING
        assert not {OWL.imports, OWL.equivalentClass, OWL.equivalentProperty,
                    RDFS.subClassOf, RDFS.subPropertyOf} & set(g.predicates())

    def test_mapped_terms_are_external_and_labelled(self, path):
        g = _parse(path)
        targets = {o for _, _, o in _dyn_triples(g)}
        assert not {o for o in targets if str(o).startswith(str(DYN))}
        assert not {o for o in targets if g.value(o, RDFS.label) is None}

    def test_platform_does_not_load_it(self, path, ontology_manager):
        loaded = ontology_manager.graph
        header = _parse(path).value(predicate=RDF.type, object=OWL.Ontology)
        assert (header, None, None) not in loaded
        assert not _MAPPING & set(loaded.predicates())


class TestClassAlignmentTable:

    def test_table_states_the_mappings_of_the_graph(self):
        g = _parse(_CLASSES)
        rows = _ROW.findall(_TABLE.read_text(encoding="utf-8"))
        in_table = [(DYN[term], SKOS[rel], URIRef(iri)) for term, iri, _, rel in rows]
        assert len(in_table) == len(set(in_table))
        assert set(in_table) == set(_dyn_triples(g))
        assert all(str(g.value(URIRef(iri), RDFS.label)) == label
                   for _, iri, label, _ in rows)
