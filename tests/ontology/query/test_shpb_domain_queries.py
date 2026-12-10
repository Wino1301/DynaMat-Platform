"""Unit tests for dynamat.ontology.query.shpb_domain_queries.

SHPBDomainQueries wraps SPARQLExecutor with SHPB-specific batch queries
(bar / specimen / material / gauge properties + test equipment links).
Tests build small in-memory graphs against a stub OntologyManager
wiring (real NamespaceManager + SPARQLExecutor + real session-scoped
QUDTManager from conftest, but a fresh per-test Graph).

Validates that:
- Property reads handle both flat literals and ``qudt:QuantityValue``
  BNodes via the inline ``COALESCE`` pattern.
- Uncertainties are extracted from BNodes via
  ``qudt:standardUncertainty`` and filtered to ``> 0``.
- ``get_property_with_metadata`` falls back to T-Box annotations
  (``dyn:hasUnit`` / ``qudt:hasQuantityKind`` on the property
  definition) when the QV BNode itself doesn't carry them.
- Missing properties / triples consistently return ``None`` (or the
  full-keyed dict with ``None`` values for the test-equipment query).
- ``get_bar_properties`` follows ``dyn:hasMaterial`` to the linked
  material and merges its elastic properties.
- ``get_test_equipment_uris`` always returns the six expected keys,
  even when none of the OPTIONAL links match.
- A property holding several values is read by its role order before
  its source (a determined striker velocity over the laser gate's; a
  legacy "Computed" value counts as determined), value, uncertainty
  and metadata from one node.
"""

from __future__ import annotations

from typing import Optional

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import RDF, XSD

from dynamat.ontology.core import NamespaceManager
from dynamat.ontology.query.shpb_domain_queries import SHPBDomainQueries
from dynamat.ontology.query.sparql_executor import SPARQLExecutor


# ============================================================================
# Stub OntologyManager — wires the three attributes SHPBDomainQueries reads
# ============================================================================

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
QKDV = Namespace("http://qudt.org/vocab/quantitykind/")
UNIT = Namespace("http://qudt.org/vocab/unit/")


class StubOM:
    def __init__(self, graph: Graph, ns: NamespaceManager, qudt_manager):
        self.graph = graph
        self.namespace_manager = ns
        self.qudt_manager = qudt_manager
        self.sparql_executor = SPARQLExecutor(graph, ns)


# ============================================================================
# Graph builders
# ============================================================================

def add_flat(g: Graph, subj: URIRef, pred: URIRef, value) -> None:
    """Add a flat literal property — no QV BNode."""
    g.add((subj, pred, Literal(value, datatype=XSD.double)
           if isinstance(value, (int, float)) else Literal(value)))


def add_qv(
    g: Graph,
    subj: URIRef,
    pred: URIRef,
    value: float,
    uncertainty: Optional[float] = None,
    unit_uri: Optional[URIRef] = None,
    qkdv_uri: Optional[URIRef] = None,
) -> BNode:
    """Add a qudt:QuantityValue BNode under (subj, pred)."""
    bn = BNode()
    g.add((subj, pred, bn))
    g.add((bn, RDF.type, QUDT.QuantityValue))
    g.add((bn, QUDT.numericValue, Literal(value, datatype=XSD.double)))
    if uncertainty is not None:
        g.add((bn, QUDT.standardUncertainty,
               Literal(uncertainty, datatype=XSD.double)))
    if unit_uri is not None:
        g.add((bn, QUDT.unit, unit_uri))
    if qkdv_uri is not None:
        g.add((bn, QUDT.hasQuantityKind, qkdv_uri))
    return bn


def add_tbox_annotations(
    g: Graph,
    prop: URIRef,
    unit_uri: Optional[URIRef] = None,
    qkdv_uri: Optional[URIRef] = None,
) -> None:
    """Add T-Box ``dyn:hasUnit`` / ``qudt:hasQuantityKind`` to the property
    definition — the fallback path for get_property_with_metadata."""
    if unit_uri is not None:
        g.add((prop, DYN.hasUnit, unit_uri))
    if qkdv_uri is not None:
        g.add((prop, QUDT.hasQuantityKind, qkdv_uri))


# ============================================================================
# Common URIs
# ============================================================================

BAR = URIRef(DYN.Bar_C350)
SPECIMEN = URIRef(DYN.SPN_TEST_001)
MATERIAL = URIRef(DYN.Al6061_T6)
BAR_MATERIAL = URIRef(DYN.Maraging_C350)
GAUGE = URIRef(DYN.Gauge_Incident)
TEST = URIRef(DYN.Test_001)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def graph() -> Graph:
    return Graph()


@pytest.fixture
def shpb(graph, qudt_manager) -> SHPBDomainQueries:
    """SHPBDomainQueries wired against a per-test in-memory graph and the
    real session-scoped QUDTManager (held for parity but not consumed)."""
    ns = NamespaceManager(graph=graph)
    ns.setup_graph_namespaces(graph)
    om = StubOM(graph, ns, qudt_manager)
    return SHPBDomainQueries(om)


# ============================================================================
# Construction & class constants
# ============================================================================

class TestConstruction:

    def test_stores_ontology_manager(self, shpb):
        assert shpb.ontology is not None

    def test_wires_sparql_executor(self, shpb):
        assert isinstance(shpb.sparql, SPARQLExecutor)

    def test_wires_namespace_manager(self, shpb):
        assert isinstance(shpb.ns, NamespaceManager)

    def test_wires_qudt_manager(self, shpb, qudt_manager):
        assert shpb.qudt is qudt_manager


class TestClassConstants:
    """Property-name tuples are platform contracts — consumers iterate them
    when constructing follow-up queries (unit conversion, etc.). Pinning
    them prevents silent renames / removals."""

    def test_bar_geometry_props_exact(self, shpb):
        assert shpb.BAR_GEOMETRY_PROPS == (
            "hasOriginalLength",
            "hasOriginalDiameter",
            "hasOriginalCrossSection",
        )

    def test_bar_material_props_exact(self, shpb):
        assert shpb.BAR_MATERIAL_PROPS == (
            "hasDensity", "hasWaveSpeed", "hasElasticModulus",
        )

    def test_specimen_geometry_props_exact(self, shpb):
        assert shpb.SPECIMEN_GEOMETRY_PROPS == (
            "hasOriginalHeight",
            "hasOriginalDiameter",
            "hasOriginalCrossSection",
            "hasFinalHeight",
            "hasFinalDiameter",
        )

    def test_specimen_material_props_exact(self, shpb):
        assert shpb.SPECIMEN_MATERIAL_PROPS == (
            "hasDensity", "hasWaveSpeed", "hasElasticModulus",
            "hasPoissonsRatio", "hasSpecificHeat",
        )

    def test_gauge_props_exact(self, shpb):
        assert shpb.GAUGE_PROPS == (
            "hasGaugeFactor", "hasGaugeResistance",
            "hasCalibrationVoltage", "hasCalibrationResistance",
            "hasDistanceFromSpecimen",
        )


# ============================================================================
# get_property_value
# ============================================================================

class TestGetPropertyValue:

    def test_flat_literal_returns_float(self, graph, shpb):
        """A property stored as a flat xsd:double literal (no QV BNode)
        unwraps to float via the COALESCE-on-?raw fallback path."""
        add_flat(graph, BAR, DYN.hasOriginalLength, 1500.0)
        assert shpb.get_property_value(str(BAR), "hasOriginalLength") == pytest.approx(1500.0)

    def test_qv_bnode_returns_numeric_value(self, graph, shpb):
        """A QV BNode is unwrapped via SPARQL COALESCE — returns the
        qudt:numericValue, not the BNode id."""
        add_qv(graph, BAR, DYN.hasOriginalLength, 1500.0,
               unit_uri=UNIT.MilliM)
        assert shpb.get_property_value(str(BAR), "hasOriginalLength") == pytest.approx(1500.0)

    def test_missing_property_returns_none(self, shpb):
        assert shpb.get_property_value(str(BAR), "hasOriginalLength") is None

    def test_uriref_value_returns_string(self, graph, shpb):
        """A property pointing to a URIRef (e.g. hasMaterial) returns the
        URI as str — the numeric coercion path returns None, then the
        str(raw) fallback fires."""
        graph.add((BAR, DYN.hasMaterial, BAR_MATERIAL))
        result = shpb.get_property_value(str(BAR), "hasMaterial")
        assert isinstance(result, str)
        assert result == str(BAR_MATERIAL)

    def test_prefixed_uri_input(self, graph, shpb):
        """Caller can pass prefixed-short-form URIs; they resolve via NM."""
        add_flat(graph, BAR, DYN.hasOriginalLength, 1500.0)
        # 'Bar_C350' is bare → defaults to dyn:; 'hasOriginalLength' likewise
        assert shpb.get_property_value("Bar_C350", "hasOriginalLength") == pytest.approx(1500.0)

    def test_full_uri_input(self, graph, shpb):
        add_flat(graph, BAR, DYN.hasOriginalLength, 1500.0)
        assert shpb.get_property_value(str(BAR), str(DYN.hasOriginalLength)) == pytest.approx(1500.0)


# ============================================================================
# get_property_with_metadata
# ============================================================================

class TestGetPropertyWithMetadata:

    def test_qv_bnode_with_inline_metadata(self, graph, shpb):
        """QV BNode carrying unit + quantity_kind directly — both are
        extracted as local-name strings."""
        add_qv(graph, BAR, DYN.hasOriginalLength, 1500.0,
               unit_uri=UNIT.MilliM, qkdv_uri=QKDV.Length)
        result = shpb.get_property_with_metadata(str(BAR), "hasOriginalLength")
        assert result is not None
        assert result["value"] == pytest.approx(1500.0)
        assert result["unit"] == "MilliM"
        assert result["quantity_kind"] == "Length"
        assert result["raw_value"] is not None

    def test_tbox_fallback_for_unit_and_qkdv(self, graph, shpb):
        """QV BNode without inline unit/qkdv falls back to the property's
        T-Box annotations (the typical pattern for catalog data where
        the unit is on the property definition, not the QV)."""
        add_qv(graph, BAR, DYN.hasOriginalLength, 1500.0)  # no unit/qkdv
        add_tbox_annotations(graph, DYN.hasOriginalLength,
                             unit_uri=UNIT.MilliM, qkdv_uri=QKDV.Length)
        result = shpb.get_property_with_metadata(str(BAR), "hasOriginalLength")
        assert result is not None
        assert result["value"] == pytest.approx(1500.0)
        assert result["unit"] == "MilliM"
        assert result["quantity_kind"] == "Length"

    def test_inline_metadata_wins_over_tbox(self, graph, shpb):
        """When the QV has its own unit, the COALESCE prefers it over the
        T-Box fallback (qvUnit listed first in COALESCE)."""
        add_qv(graph, BAR, DYN.hasOriginalLength, 1500.0,
               unit_uri=UNIT.MilliM)
        add_tbox_annotations(graph, DYN.hasOriginalLength,
                             unit_uri=UNIT.M)  # would-be fallback
        result = shpb.get_property_with_metadata(str(BAR), "hasOriginalLength")
        assert result is not None
        assert result["unit"] == "MilliM"

    def test_missing_property_returns_none(self, shpb):
        assert shpb.get_property_with_metadata(str(BAR), "hasOriginalLength") is None

    def test_property_with_no_unit_or_qkdv_anywhere(self, graph, shpb):
        """A flat literal value with no T-Box annotations either — value
        present, unit/qkdv are None."""
        add_flat(graph, BAR, DYN.hasOriginalLength, 1500.0)
        result = shpb.get_property_with_metadata(str(BAR), "hasOriginalLength")
        assert result is not None
        assert result["value"] == pytest.approx(1500.0)
        assert result["unit"] is None
        assert result["quantity_kind"] is None

    def test_dict_keys_exact(self, graph, shpb):
        """Pin the dict shape — consumers index by name."""
        add_flat(graph, BAR, DYN.hasOriginalLength, 1500.0)
        result = shpb.get_property_with_metadata(str(BAR), "hasOriginalLength")
        assert set(result.keys()) == {"value", "unit", "quantity_kind", "raw_value"}


# ============================================================================
# get_property_uncertainty
# ============================================================================

class TestGetPropertyUncertainty:

    def test_positive_uncertainty(self, graph, shpb):
        add_qv(graph, SPECIMEN, DYN.hasOriginalHeight, 6.35,
               uncertainty=0.01)
        assert shpb.get_property_uncertainty(str(SPECIMEN), "hasOriginalHeight") == pytest.approx(0.01)

    def test_zero_uncertainty_returns_none(self, graph, shpb):
        """Strictly-positive filter — zero is filtered as if absent."""
        add_qv(graph, SPECIMEN, DYN.hasOriginalHeight, 6.35,
               uncertainty=0.0)
        assert shpb.get_property_uncertainty(str(SPECIMEN), "hasOriginalHeight") is None

    def test_negative_uncertainty_returns_none(self, graph, shpb):
        add_qv(graph, SPECIMEN, DYN.hasOriginalHeight, 6.35,
               uncertainty=-0.01)
        assert shpb.get_property_uncertainty(str(SPECIMEN), "hasOriginalHeight") is None

    def test_qv_without_uncertainty_returns_none(self, graph, shpb):
        add_qv(graph, SPECIMEN, DYN.hasOriginalHeight, 6.35)
        assert shpb.get_property_uncertainty(str(SPECIMEN), "hasOriginalHeight") is None

    def test_property_missing_returns_none(self, shpb):
        assert shpb.get_property_uncertainty(str(SPECIMEN), "hasOriginalHeight") is None


# ============================================================================
# Several values on one property: the dc:source rule (2026-10-28)
# ============================================================================

DCT = Namespace("http://purl.org/dc/terms/")


def add_sourced_qv(g: Graph, subj: URIRef, pred: URIRef, value: float,
                   uncertainty: float, source: str) -> BNode:
    bn = add_qv(g, subj, pred, value, uncertainty=uncertainty,
                unit_uri=UNIT["M-PER-SEC"], qkdv_uri=QKDV.Velocity)
    g.add((bn, DCT.source, Literal(source, datatype=XSD.string)))
    return bn


class TestSeveralValuesBySource:
    """A catalog entry with a Literature value beside its Consensus one:
    the value, its uncertainty and its metadata come from one node, the
    Consensus one while ``config.PREFER_CONSENSUS_VALUES`` is on."""

    @pytest.fixture
    def two_values(self, graph):
        add_sourced_qv(graph, BAR_MATERIAL, DYN.hasWaveSpeed, 4953.321, 49.53321, "Literature")
        add_sourced_qv(graph, BAR_MATERIAL, DYN.hasWaveSpeed, 4941.5, 15.5, "Consensus")

    def test_consensus_value_and_its_own_uncertainty(self, two_values, shpb, monkeypatch):
        from dynamat.config import config
        monkeypatch.setattr(config, "PREFER_CONSENSUS_VALUES", True)
        assert shpb.get_property_value(str(BAR_MATERIAL), "hasWaveSpeed") == pytest.approx(4941.5)
        assert shpb.get_property_uncertainty(str(BAR_MATERIAL), "hasWaveSpeed") == pytest.approx(15.5)
        meta = shpb.get_property_with_metadata(str(BAR_MATERIAL), "hasWaveSpeed")
        assert meta["value"] == pytest.approx(4941.5)

    def test_flag_off_reads_the_literature_pair(self, two_values, shpb, monkeypatch):
        from dynamat.config import config
        monkeypatch.setattr(config, "PREFER_CONSENSUS_VALUES", False)
        assert shpb.get_property_value(str(BAR_MATERIAL), "hasWaveSpeed") == pytest.approx(4953.321)
        assert shpb.get_property_uncertainty(str(BAR_MATERIAL), "hasWaveSpeed") == pytest.approx(49.53321)

    def test_uncertainty_never_borrowed_from_another_value(self, graph, shpb, monkeypatch):
        """The chosen (Consensus) node has no uncertainty: None, not the
        Literature node's (each used to be its own LIMIT 1 query)."""
        from dynamat.config import config
        monkeypatch.setattr(config, "PREFER_CONSENSUS_VALUES", True)
        add_sourced_qv(graph, BAR_MATERIAL, DYN.hasWaveSpeed, 4953.321, 49.53321, "Literature")
        bn = add_qv(graph, BAR_MATERIAL, DYN.hasWaveSpeed, 4941.5)
        graph.add((bn, DCT.source, Literal("Consensus")))
        assert shpb.get_property_value(str(BAR_MATERIAL), "hasWaveSpeed") == pytest.approx(4941.5)
        assert shpb.get_property_uncertainty(str(BAR_MATERIAL), "hasWaveSpeed") is None

    def test_user_value_beats_literature(self, graph, shpb):
        add_sourced_qv(graph, GAUGE, DYN.hasDistanceFromSpecimen, 1219.2, 1.0, "Literature")
        add_sourced_qv(graph, GAUGE, DYN.hasDistanceFromSpecimen, 1165.225, 3.175, "User")
        assert shpb.get_property_value(str(GAUGE), "hasDistanceFromSpecimen") == pytest.approx(1165.225)
        assert shpb.get_property_uncertainty(str(GAUGE), "hasDistanceFromSpecimen") == pytest.approx(3.175)


class TestSeveralValuesByRole:
    """Several values of a property with a role order: the role decides
    before the source, the same node as ``preferred_measurement``."""

    STRIKER = URIRef(DYN.Striker_Test)

    @pytest.fixture
    def velocities(self, graph):
        prop = DYN.hasStrikerVelocity
        graph.add((prop, DYN.hasValueRole, DYN.MeasuredValue))
        order = BNode()
        Collection(graph, order, [DYN.DeterminedValue, DYN.MeasuredValue, DYN.SpecifiedValue])
        graph.add((prop, DYN.hasValueRoleOrder, order))
        gate = add_sourced_qv(graph, self.STRIKER, prop, 12.0, 0.1, "User")
        pulse = add_sourced_qv(graph, self.STRIKER, prop, 13.8, 0.2, "User")
        graph.add((pulse, RDF.type, DYN.DeterminedValue))
        return gate, pulse

    def test_determined_before_measured(self, velocities, shpb):
        assert shpb.get_property_value(str(self.STRIKER), "hasStrikerVelocity") == pytest.approx(13.8)
        assert shpb.get_property_uncertainty(str(self.STRIKER), "hasStrikerVelocity") == pytest.approx(0.2)
        meta = shpb.get_property_with_metadata(str(self.STRIKER), "hasStrikerVelocity")
        assert meta["value"] == pytest.approx(13.8)

    def test_legacy_computed_is_determined(self, graph, velocities, shpb):
        gate, pulse = velocities
        graph.remove((pulse, RDF.type, DYN.DeterminedValue))
        graph.set((pulse, DCT.source, Literal("Computed", datatype=XSD.string)))
        assert shpb.get_property_value(str(self.STRIKER), "hasStrikerVelocity") == pytest.approx(13.8)


# ============================================================================
# get_multiple_properties (N+1 batch)
# ============================================================================

class TestGetMultipleProperties:

    def test_empty_tuple(self, shpb):
        assert shpb.get_multiple_properties(str(BAR), ()) == {}

    def test_all_present(self, graph, shpb):
        add_flat(graph, BAR, DYN.hasOriginalLength, 1500.0)
        add_flat(graph, BAR, DYN.hasOriginalDiameter, 19.05)
        result = shpb.get_multiple_properties(
            str(BAR), ("hasOriginalLength", "hasOriginalDiameter")
        )
        assert result["hasOriginalLength"] == pytest.approx(1500.0)
        assert result["hasOriginalDiameter"] == pytest.approx(19.05)

    def test_mixed_present_missing(self, graph, shpb):
        add_flat(graph, BAR, DYN.hasOriginalLength, 1500.0)
        # hasOriginalDiameter missing
        result = shpb.get_multiple_properties(
            str(BAR), ("hasOriginalLength", "hasOriginalDiameter")
        )
        assert result["hasOriginalLength"] == pytest.approx(1500.0)
        assert result["hasOriginalDiameter"] is None

    def test_returns_dict_with_input_keys(self, graph, shpb):
        """Result dict keys must mirror the input tuple — even for missing
        properties — so callers don't have to KeyError-guard."""
        result = shpb.get_multiple_properties(
            str(BAR), ("hasOriginalLength", "hasOriginalDiameter")
        )
        assert set(result.keys()) == {"hasOriginalLength", "hasOriginalDiameter"}


# ============================================================================
# get_bar_properties (geometry + follows hasMaterial)
# ============================================================================

class TestGetBarProperties:

    def test_full_chain(self, graph, shpb):
        """Bar with geometry + hasMaterial link → result has all 7 expected
        keys (3 geometry, hasMaterial, 3 material elastic properties)."""
        add_flat(graph, BAR, DYN.hasOriginalLength, 1500.0)
        add_flat(graph, BAR, DYN.hasOriginalDiameter, 19.05)
        add_flat(graph, BAR, DYN.hasOriginalCrossSection, 285.0)
        graph.add((BAR, DYN.hasMaterial, BAR_MATERIAL))
        add_flat(graph, BAR_MATERIAL, DYN.hasDensity, 8083.0)
        add_flat(graph, BAR_MATERIAL, DYN.hasWaveSpeed, 4953.0)
        add_flat(graph, BAR_MATERIAL, DYN.hasElasticModulus, 200e9)
        result = shpb.get_bar_properties(str(BAR))
        assert result["hasOriginalLength"] == pytest.approx(1500.0)
        assert result["hasOriginalDiameter"] == pytest.approx(19.05)
        assert result["hasOriginalCrossSection"] == pytest.approx(285.0)
        assert result["hasMaterial"] == str(BAR_MATERIAL)
        assert result["hasDensity"] == pytest.approx(8083.0)
        assert result["hasWaveSpeed"] == pytest.approx(4953.0)
        assert result["hasElasticModulus"] == pytest.approx(200e9)

    def test_bar_without_material_link(self, graph, shpb):
        """No hasMaterial → geometry still present, material keys absent
        from dict (the method's update() never runs)."""
        add_flat(graph, BAR, DYN.hasOriginalLength, 1500.0)
        result = shpb.get_bar_properties(str(BAR))
        assert result["hasOriginalLength"] == pytest.approx(1500.0)
        assert result["hasMaterial"] is None
        # Material props not added (no chain to follow)
        assert "hasDensity" not in result
        assert "hasWaveSpeed" not in result
        assert "hasElasticModulus" not in result

    def test_bar_with_no_data_at_all(self, shpb):
        """Empty graph — every geometry key is None, hasMaterial is None,
        material chain not followed."""
        result = shpb.get_bar_properties(str(BAR))
        assert result["hasOriginalLength"] is None
        assert result["hasOriginalDiameter"] is None
        assert result["hasOriginalCrossSection"] is None
        assert result["hasMaterial"] is None


# ============================================================================
# get_bar_density (replaces silent 8.0825 fallback)
# ============================================================================

class TestGetBarDensity:

    def test_returns_density_when_present(self, graph, shpb):
        add_flat(graph, BAR_MATERIAL, DYN.hasDensity, 8083.0)
        assert shpb.get_bar_density(str(BAR_MATERIAL)) == pytest.approx(8083.0)

    def test_returns_none_when_missing(self, shpb):
        """No silent fallback to 8.0825 — caller must handle None."""
        assert shpb.get_bar_density(str(BAR_MATERIAL)) is None

    def test_qv_bnode_density(self, graph, shpb):
        """Density stored as QV BNode — COALESCE unwraps the value."""
        add_qv(graph, BAR_MATERIAL, DYN.hasDensity, 8083.0,
               unit_uri=URIRef("http://qudt.org/vocab/unit/KiloGM-PER-M3"))
        assert shpb.get_bar_density(str(BAR_MATERIAL)) == pytest.approx(8083.0)


# ============================================================================
# get_specimen_material_properties
# ============================================================================

class TestGetSpecimenMaterialProperties:

    def test_all_five_props(self, graph, shpb):
        add_flat(graph, MATERIAL, DYN.hasDensity, 2700.0)
        add_flat(graph, MATERIAL, DYN.hasWaveSpeed, 5100.0)
        add_flat(graph, MATERIAL, DYN.hasElasticModulus, 70e9)
        add_flat(graph, MATERIAL, DYN.hasPoissonsRatio, 0.33)
        add_flat(graph, MATERIAL, DYN.hasSpecificHeat, 896.0)
        result = shpb.get_specimen_material_properties(str(MATERIAL))
        assert result["hasDensity"] == pytest.approx(2700.0)
        assert result["hasWaveSpeed"] == pytest.approx(5100.0)
        assert result["hasElasticModulus"] == pytest.approx(70e9)
        assert result["hasPoissonsRatio"] == pytest.approx(0.33)
        assert result["hasSpecificHeat"] == pytest.approx(896.0)

    def test_missing_props_are_none(self, graph, shpb):
        add_flat(graph, MATERIAL, DYN.hasDensity, 2700.0)
        result = shpb.get_specimen_material_properties(str(MATERIAL))
        assert result["hasDensity"] == pytest.approx(2700.0)
        assert result["hasWaveSpeed"] is None
        assert result["hasSpecificHeat"] is None


# ============================================================================
# get_specimen_geometry (geometry + matching <prop>_unc keys)
# ============================================================================

class TestGetSpecimenGeometry:

    def test_geometry_with_uncertainties(self, graph, shpb):
        """Each QV BNode carries standardUncertainty → matching <prop>_unc
        key is populated."""
        add_qv(graph, SPECIMEN, DYN.hasOriginalHeight, 6.35,
               uncertainty=0.01)
        add_qv(graph, SPECIMEN, DYN.hasOriginalDiameter, 6.35,
               uncertainty=0.01)
        add_qv(graph, SPECIMEN, DYN.hasOriginalCrossSection, 31.65,
               uncertainty=0.1)
        add_qv(graph, SPECIMEN, DYN.hasFinalHeight, 5.20,
               uncertainty=0.02)
        add_qv(graph, SPECIMEN, DYN.hasFinalDiameter, 7.10,
               uncertainty=0.02)
        result = shpb.get_specimen_geometry(str(SPECIMEN))
        assert result["hasOriginalHeight"] == pytest.approx(6.35)
        assert result["hasOriginalHeight_unc"] == pytest.approx(0.01)
        assert result["hasFinalHeight_unc"] == pytest.approx(0.02)

    def test_geometry_without_uncertainties(self, graph, shpb):
        """Flat literals (no QV) → values present, all *_unc keys None."""
        add_flat(graph, SPECIMEN, DYN.hasOriginalHeight, 6.35)
        result = shpb.get_specimen_geometry(str(SPECIMEN))
        assert result["hasOriginalHeight"] == pytest.approx(6.35)
        assert result["hasOriginalHeight_unc"] is None

    def test_dict_includes_all_prop_and_unc_keys(self, shpb):
        """Even on empty graph, result must have all 10 expected keys
        (5 properties + 5 uncertainties) all set to None."""
        result = shpb.get_specimen_geometry(str(SPECIMEN))
        expected_keys = set(shpb.SPECIMEN_GEOMETRY_PROPS) | {
            f"{p}_unc" for p in shpb.SPECIMEN_GEOMETRY_PROPS
        }
        assert set(result.keys()) == expected_keys

    def test_mixed_geometry_and_uncertainty_presence(self, graph, shpb):
        """One QV with uncertainty + one without + one flat — pins that
        uncertainty extraction is per-property, not all-or-nothing."""
        add_qv(graph, SPECIMEN, DYN.hasOriginalHeight, 6.35,
               uncertainty=0.01)
        add_qv(graph, SPECIMEN, DYN.hasOriginalDiameter, 6.35)  # no unc
        add_flat(graph, SPECIMEN, DYN.hasFinalHeight, 5.20)
        result = shpb.get_specimen_geometry(str(SPECIMEN))
        assert result["hasOriginalHeight_unc"] == pytest.approx(0.01)
        assert result["hasOriginalDiameter_unc"] is None
        assert result["hasFinalHeight_unc"] is None


# ============================================================================
# get_gauge_properties
# ============================================================================

class TestGetGaugeProperties:

    def test_all_props_present(self, graph, shpb):
        add_flat(graph, GAUGE, DYN.hasGaugeFactor, 2.06)
        add_flat(graph, GAUGE, DYN.hasGaugeResistance, 120.0)
        add_flat(graph, GAUGE, DYN.hasCalibrationVoltage, 2.0)
        add_flat(graph, GAUGE, DYN.hasCalibrationResistance, 59950.0)
        add_flat(graph, GAUGE, DYN.hasDistanceFromSpecimen, 100.0)
        result = shpb.get_gauge_properties(str(GAUGE))
        assert result["hasGaugeFactor"] == pytest.approx(2.06)
        assert result["hasGaugeResistance"] == pytest.approx(120.0)
        assert result["hasCalibrationVoltage"] == pytest.approx(2.0)
        assert result["hasCalibrationResistance"] == pytest.approx(59950.0)
        assert result["hasDistanceFromSpecimen"] == pytest.approx(100.0)

    def test_missing_returns_none(self, shpb):
        result = shpb.get_gauge_properties(str(GAUGE))
        assert all(v is None for v in result.values())
        assert set(result.keys()) == set(shpb.GAUGE_PROPS)


# ============================================================================
# get_test_equipment_uris
# ============================================================================

EXPECTED_EQUIPMENT_KEYS = {
    "striker_bar", "incident_bar", "transmission_bar",
    "incident_gauge", "transmission_gauge", "specimen",
}


class TestGetTestEquipmentUris:

    def test_all_links_present(self, graph, shpb):
        """Test with every equipment link — all 6 keys are URI strings."""
        graph.add((TEST, DYN.hasStrikerBar, URIRef(DYN.Striker_19mm)))
        graph.add((TEST, DYN.hasIncidentBar, URIRef(DYN.Bar_Incident)))
        graph.add((TEST, DYN.hasTransmissionBar, URIRef(DYN.Bar_Transmission)))
        graph.add((TEST, DYN.hasIncidentStrainGauge, URIRef(DYN.Gauge_Inc)))
        graph.add((TEST, DYN.hasTransmissionStrainGauge, URIRef(DYN.Gauge_Trs)))
        graph.add((TEST, DYN.performedOn, SPECIMEN))
        result = shpb.get_test_equipment_uris(str(TEST))
        assert result["striker_bar"] == str(DYN.Striker_19mm)
        assert result["incident_bar"] == str(DYN.Bar_Incident)
        assert result["transmission_bar"] == str(DYN.Bar_Transmission)
        assert result["incident_gauge"] == str(DYN.Gauge_Inc)
        assert result["transmission_gauge"] == str(DYN.Gauge_Trs)
        assert result["specimen"] == str(SPECIMEN)

    def test_no_links_returns_all_six_none(self, shpb):
        """Test URI not in graph — query returns no rows; method falls
        back to the all-None default dict (still six keys)."""
        result = shpb.get_test_equipment_uris(str(TEST))
        assert set(result.keys()) == EXPECTED_EQUIPMENT_KEYS
        assert all(v is None for v in result.values())

    def test_partial_links_other_keys_none(self, graph, shpb):
        """Only striker_bar bound — other 5 keys present as None.
        Critical: the dict shape stays stable across the partial case
        (callers don't need to KeyError-guard)."""
        graph.add((TEST, DYN.hasStrikerBar, URIRef(DYN.Striker_19mm)))
        # Add a triple so the test row exists; nothing else
        graph.add((TEST, RDF.type, DYN.SHPBCompression))
        result = shpb.get_test_equipment_uris(str(TEST))
        assert set(result.keys()) == EXPECTED_EQUIPMENT_KEYS
        assert result["striker_bar"] == str(DYN.Striker_19mm)
        assert result["incident_bar"] is None
        assert result["transmission_bar"] is None
        assert result["incident_gauge"] is None
        assert result["transmission_gauge"] is None
        assert result["specimen"] is None

    def test_keys_always_exactly_six(self, graph, shpb):
        """Pin the contract: the result dict always has exactly the
        six documented keys, regardless of which / how many links bound.
        Consumers (e.g. SHPBReanalyzer) rely on this shape stability."""
        result = shpb.get_test_equipment_uris(str(TEST))
        assert set(result.keys()) == EXPECTED_EQUIPMENT_KEYS
