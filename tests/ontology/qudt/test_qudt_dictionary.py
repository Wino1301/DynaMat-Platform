"""Tests for the curated QUDT unit dictionary (``qudt_units.ttl``).

The dictionary is the complete, project-controlled unit set behind every
form, converter and calculation.  These tests parse the packaged TTL
directly (no ``QUDTManager``, no network) and pin its invariants and its
provenance.  Drift of the QUDT-sourced entries against QUDT online is a
maintainer check (``tools/check_qudt_dictionary.py``), not a test.

Validates that:
- Every kind has a multiplier-1.0 ratio-scale unit (its SI unit), and
  units sharing a multiplier within a kind are only the documented
  alias groups, so the SI lookup and the compositional multiplier
  search cannot pick an unrelated unit.
- Symbols are unique within a kind.
- Every unit states its factor explicitly (nothing falls back to the
  loader's 1.0 default).
- Every ``dyn:hasUnit`` in the ontology tree names a dictionary unit, and
  every kind declared next to a ``dyn:hasUnit`` has dictionary units.
- Every ``dyn:hasUnit`` is a member of the ``qudt:hasQuantityKind``
  declared on the same property or individual, so the unit combo built
  from that kind always contains the default.
- Project-defined units (not in QUDT at all) are minted in the project
  namespace and every other unit is a QUDT URI.
- Every unit and every kind carries exactly one ``dc:source``: QUDT's
  vocabulary IRI or ``dyn:DynaMatDefined``; each project-defined entry
  has a comment saying what is ours and why.
- Every kind membership QUDT does not declare is restated as a reified
  ``rdf:Statement`` matching a real membership triple.
- The project-defined entries equal a literal allow-list, so a new
  project-made unit, factor, kind or membership fails until it is listed
  here with its reason.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import pytest
from rdflib import RDF, Graph, Literal, Namespace, URIRef
from rdflib.namespace import DCTERMS, RDFS, XSD

from dynamat.config import Config
from dynamat.ontology.qudt.qudt_manager import DICTIONARY_PATH

QUDT = Namespace("http://qudt.org/schema/qudt/")
UNIT = Namespace("http://qudt.org/vocab/unit/")
QKDV = Namespace("http://qudt.org/vocab/quantitykind/")
DYN = Namespace("https://dynamat.utep.edu/ontology#")

_QUDT_UNIT_SOURCE = URIRef("https://qudt.org/2.1/vocab/unit")
_QUDT_KIND_SOURCE = URIRef("https://qudt.org/2.1/vocab/quantitykind")
_PROJECT_SOURCE = DYN.DynaMatDefined

# Groups of units allowed to share a conversion multiplier within one kind:
# they name the same quantity, so either answer converts identically.
_ALLOWED_MULTIPLIER_TIES: tuple[frozenset[str], ...] = (
    frozenset({"UNITLESS", "NUM", "FRACTION"}),   # the number one
    frozenset({"K-PER-SEC", "DEG_C-PER-SEC"}),    # temperature difference rate
    frozenset({"CentiM3", "MilliL"}),             # 1e-6 m^3
)

# Every project-defined entry: (entry, what is project-defined).
# Adding one to the TTL without listing it here fails the enumeration test.
_PROJECT_DEFINED: frozenset[tuple[str, str]] = frozenset({
    # Units QUDT 2.1 lacks, minted in the project namespace.
    ("dyn:MicroSTRAIN", "unit"),     # SHPB strain in microstrain
    ("dyn:MegaPA-PER-SEC", "unit"),  # SHPB stress / loading rate
    ("dyn:KiloJ-PER-M3", "unit"),    # strain energy density, kilo step
    # Factors QUDT omits or that are rebased.
    ("unit:DeciB", "factor"),       # logarithmic, QUDT has no factor
    ("unit:BYTE", "factor"),        # rebased from nats to bytes
    ("unit:KiloBYTE", "factor"),
    ("unit:MegaBYTE", "factor"),
    ("unit:GigaBYTE", "factor"),
    # Kinds absent from the QUDT 2.1 quantity-kind vocabulary.
    ("qkdv:Information", "kind"),
    ("qkdv:PressurePerTime", "kind"),
    ("qkdv:StrainRate", "kind"),
    ("qkdv:VolumeRatio", "kind"),
    # Memberships QUDT does not declare.
    *{(f"unit:{u} qkdv:{k}", "membership")
      for u in ("PA", "MilliPA", "KiloPA", "MegaPA", "GigaPA", "PSI",
                "KIP_F-PER-IN2", "BAR")
      for k in ("Pressure", "Stress")},
    ("unit:BAR qkdv:ModulusOfElasticity", "membership"),
    ("unit:UNITLESS qkdv:Strain", "membership"),
    ("unit:UNITLESS qkdv:VolumeRatio", "membership"),
    ("unit:PERCENT qkdv:Strain", "membership"),
    ("unit:PERCENT qkdv:VolumeRatio", "membership"),
    ("unit:PER-SEC qkdv:StrainRate", "membership"),
    ("unit:PER-MilliSEC qkdv:StrainRate", "membership"),
    ("unit:DEG_C qkdv:ThermodynamicTemperature", "membership"),
    ("unit:DEG_F qkdv:ThermodynamicTemperature", "membership"),
    ("unit:PA-PER-SEC qkdv:PressurePerTime", "membership"),
    ("unit:BYTE qkdv:Information", "membership"),
    ("unit:KiloBYTE qkdv:Information", "membership"),
    ("unit:MegaBYTE qkdv:Information", "membership"),
    ("unit:GigaBYTE qkdv:Information", "membership"),
})

# "Project-defined <aspect>: <reason>" on every project-defined entry.
_COMMENT_PATTERN = re.compile(r"^Project-defined (unit|factor|kind|membership): \S")


def _curie(uri: URIRef) -> str:
    """Shorten a unit / quantity-kind URI to its ``unit:`` / ``qkdv:`` / ``dyn:`` form."""
    text = str(uri)
    for prefix, ns in (("unit", UNIT), ("qkdv", QKDV), ("dyn", DYN)):
        if text.startswith(str(ns)):
            return f"{prefix}:{text[len(str(ns)):]}"
    return text


@pytest.fixture(scope="module")
def dictionary() -> Graph:
    graph = Graph()
    graph.parse(DICTIONARY_PATH, format="turtle")
    return graph


@pytest.fixture(scope="module")
def units(dictionary) -> list[URIRef]:
    return sorted(dictionary.subjects(RDF.type, QUDT.Unit))


@pytest.fixture(scope="module")
def units_by_kind(dictionary, units) -> dict[URIRef, list[URIRef]]:
    by_kind: dict[URIRef, list[URIRef]] = defaultdict(list)
    for unit in units:
        for kind in dictionary.objects(unit, QUDT.hasQuantityKind):
            by_kind[kind].append(unit)
    return by_kind


@pytest.fixture(scope="module")
def ontology_graph() -> Graph:
    """Every ontology TTL except the dictionary itself."""
    graph = Graph()
    for ttl in sorted(Config.ONTOLOGY_DIR.rglob("*.ttl")):
        if ttl.resolve() != DICTIONARY_PATH.resolve():
            graph.parse(ttl, format="turtle")
    return graph


def _factor(graph: Graph, unit: URIRef) -> float:
    return float(graph.value(unit, QUDT.conversionMultiplier))


def _offset(graph: Graph, unit: URIRef) -> float:
    value = graph.value(unit, QUDT.conversionOffset)
    return float(value) if value is not None else 0.0


def _local(unit: URIRef) -> str:
    return str(unit).rsplit("/", 1)[-1].rsplit("#", 1)[-1]


def _as_unit_uri(value) -> str:
    """Expand a ``dyn:hasUnit`` value (URIRef or ``"unit:X"`` literal) to a full URI."""
    text = str(value).strip().strip("\"'")
    for prefix, ns in (("unit:", UNIT), ("dyn:", DYN)):
        if text.startswith(prefix):
            return str(ns) + text[len(prefix):]
    return text


# ============================================================================
# Shape
# ============================================================================

class TestShape:

    def test_dictionary_is_not_empty(self, units, units_by_kind):
        assert len(units) > 50
        assert len(units_by_kind) > 30

    def test_every_unit_states_its_factor(self, dictionary, units):
        """Exactly one xsd:double multiplier per unit; nothing relies on
        the loader's 1.0 fallback."""
        for unit in units:
            factors = list(dictionary.objects(unit, QUDT.conversionMultiplier))
            assert len(factors) == 1, unit
            assert isinstance(factors[0], Literal) and factors[0].datatype == XSD.double, unit

    def test_every_unit_has_symbol_and_english_label(self, dictionary, units):
        for unit in units:
            assert len(list(dictionary.objects(unit, QUDT.symbol))) == 1, unit
            labels = list(dictionary.objects(unit, RDFS.label))
            assert len(labels) == 1 and labels[0].language == "en", unit

    def test_offsets_only_on_interval_scales(self, dictionary, units):
        """Only non-zero offsets are written, and only the temperatures have one."""
        with_offset = {
            _local(u) for u in units if dictionary.value(u, QUDT.conversionOffset) is not None
        }
        assert with_offset == {"DEG_C", "DEG_F"}
        assert all(_offset(dictionary, UNIT[u]) != 0.0 for u in with_offset)


# ============================================================================
# SI invariants
# ============================================================================

class TestSIInvariants:

    def test_every_kind_has_an_si_unit(self, dictionary, units_by_kind):
        for kind, members in units_by_kind.items():
            si = [u for u in members
                  if _factor(dictionary, u) == 1.0 and _offset(dictionary, u) == 0.0]
            assert si, f"{_curie(kind)} has no multiplier-1.0 ratio-scale unit"

    def test_multiplier_ties_are_only_documented_aliases(self, dictionary, units_by_kind):
        """Two ratio-scale units of one kind with the same factor must be
        a documented alias group; anything else would let the SI lookup
        or the compositional multiplier search pick an unrelated unit
        (the old cache resolved cubic metres to BBL this way)."""
        for kind, members in units_by_kind.items():
            by_factor: dict[float, set[str]] = defaultdict(set)
            for u in members:
                if _offset(dictionary, u) == 0.0:
                    by_factor[_factor(dictionary, u)].add(_local(u))
            for factor, tied in by_factor.items():
                if len(tied) > 1:
                    assert any(tied <= group for group in _ALLOWED_MULTIPLIER_TIES), (
                        f"{_curie(kind)}: {sorted(tied)} share multiplier {factor}"
                    )

    def test_symbols_unique_per_kind(self, dictionary, units_by_kind):
        for kind, members in units_by_kind.items():
            symbols = [str(dictionary.value(u, QUDT.symbol)) for u in members]
            assert len(symbols) == len(set(symbols)), _curie(kind)


# ============================================================================
# Coverage of the ontology
# ============================================================================

class TestOntologyCoverage:

    def test_every_ontology_default_unit_resolves(self, ontology_graph, units):
        known = {str(u) for u in units}
        missing = set()
        for value in ontology_graph.objects(None, DYN.hasUnit):
            if _as_unit_uri(value) not in known:
                missing.add(str(value))
        assert not missing, f"dyn:hasUnit values not in the dictionary: {sorted(missing)}"

    def test_every_default_unit_is_a_member_of_its_kind(self, ontology_graph, dictionary):
        """A property or individual declaring both qudt:hasQuantityKind and
        dyn:hasUnit must name a unit of that kind; otherwise the unit combo
        (built from the kind) has no default, as dyn:StrainEnergyDensity
        had with unit:MegaPA under qkdv:EnergyDensity."""
        violations = set()
        for subject in set(ontology_graph.subjects(DYN.hasUnit, None)):
            kinds = set(ontology_graph.objects(subject, QUDT.hasQuantityKind))
            for value in ontology_graph.objects(subject, DYN.hasUnit):
                unit = URIRef(_as_unit_uri(value))
                for kind in kinds:
                    if (unit, QUDT.hasQuantityKind, kind) not in dictionary:
                        violations.add((_curie(subject), _curie(unit), _curie(kind)))
        assert not violations, (
            f"dyn:hasUnit not a member of the declared kind (subject, unit, kind): "
            f"{sorted(violations)}"
        )

    def test_every_unit_bearing_kind_has_units(self, ontology_graph, units_by_kind):
        missing = set()
        for subject in set(ontology_graph.subjects(DYN.hasUnit, None)):
            for kind in ontology_graph.objects(subject, QUDT.hasQuantityKind):
                if kind not in units_by_kind:
                    missing.add(_curie(kind))
        assert not missing, f"kinds without dictionary units: {sorted(missing)}"


# ============================================================================
# Provenance
# ============================================================================

class TestProvenance:

    def test_project_defined_units_are_minted_outside_qudt(self, dictionary, units):
        """A unit QUDT lacks lives in the project namespace (never under
        http://qudt.org/vocab/unit/); every other unit is a QUDT URI."""
        for unit in units:
            comment = str(dictionary.value(unit, RDFS.comment) or "")
            if comment.startswith("Project-defined unit:"):
                assert str(unit).startswith(str(DYN)), unit
            else:
                assert str(unit).startswith(str(UNIT)), unit

    def test_every_unit_has_one_source(self, dictionary, units):
        for unit in units:
            sources = list(dictionary.objects(unit, DCTERMS.source))
            assert len(sources) == 1, unit
            assert sources[0] in (_QUDT_UNIT_SOURCE, _PROJECT_SOURCE), unit

    def test_every_kind_is_declared_with_one_source(self, dictionary, units_by_kind):
        declared = set(dictionary.subjects(RDF.type, QUDT.QuantityKind))
        assert declared == set(units_by_kind)
        for kind in declared:
            sources = list(dictionary.objects(kind, DCTERMS.source))
            assert len(sources) == 1, kind
            assert sources[0] in (_QUDT_KIND_SOURCE, _PROJECT_SOURCE), kind

    def test_project_defined_entries_carry_a_reason(self, dictionary):
        for node in dictionary.subjects(DCTERMS.source, _PROJECT_SOURCE):
            comments = [str(c) for c in dictionary.objects(node, RDFS.comment)]
            assert len(comments) == 1 and _COMMENT_PATTERN.match(comments[0]), node

    def test_reified_memberships_restate_real_triples(self, dictionary):
        statements = list(dictionary.subjects(RDF.type, RDF.Statement))
        assert statements
        for st in statements:
            subject = dictionary.value(st, RDF.subject)
            obj = dictionary.value(st, RDF.object)
            assert dictionary.value(st, RDF.predicate) == QUDT.hasQuantityKind
            assert (subject, QUDT.hasQuantityKind, obj) in dictionary, (subject, obj)
            assert dictionary.value(st, DCTERMS.source) == _PROJECT_SOURCE

    def test_project_defined_entries_are_enumerated(self, dictionary):
        found: set[tuple[str, str]] = set()
        for node in dictionary.subjects(DCTERMS.source, _PROJECT_SOURCE):
            aspect = _COMMENT_PATTERN.match(str(dictionary.value(node, RDFS.comment))).group(1)
            if aspect == "membership":
                entry = (f"{_curie(dictionary.value(node, RDF.subject))} "
                         f"{_curie(dictionary.value(node, RDF.object))}")
            else:
                entry = _curie(node)
            found.add((entry, aspect))
        assert found == _PROJECT_DEFINED, (
            f"unlisted: {sorted(found - _PROJECT_DEFINED)}; "
            f"listed but absent: {sorted(_PROJECT_DEFINED - found)}"
        )
