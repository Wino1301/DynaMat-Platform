"""Unit tests for dynamat.gui.parsers.rdf_core.

rdf_core is the shared RDF plumbing every writer (instance, individual,
geometry, model) routes through: URI resolution, scalar -> RDF
coercion, QuantityValue BNode construction, quality-measurement /
quality-certificate BNodes, BNode tree removal, validation-graph
assembly, and the SHACL save gate.

Validates that:
- URI resolution handles every documented input shape (full http,
  prefixed, bare local name, unknown prefix) with and without an
  injected NamespaceManager.
- Scalar -> RDF coercion produces the right datatype for str / int /
  float / bool / datetime / date / Literal-passthrough.
- Dict-type predicates discriminate measurement, bounds, quality
  measurement, and quality annotation shapes cleanly.
- QuantityValue BNode creation normalises to the property's
  dyn:hasUnit when the ontology graph is supplied (also from a
  project-defined ``dyn:`` unit); raises on missing
  unit; carries uncertainty / source / activity provenance; is typed
  with its value role ("Computed" -> Determined, else explicit, else
  the property's entry role; a corridor Specified where allowed).  The
  uncertainty is stored to 6 significant figures (also a tiny one, and
  after the storage-unit rescale); the value is not rounded.
- Bounds QV creation types the node ``dyn:BoundsQuantityValue`` (never
  ``qudt:QuantityValue``) and rejects invalid bounds; with the ontology
  it stores the corridor in the property's dyn:hasUnit and kind, like a
  point value: both bounds converted, no unit read as the storage unit
  (``unit:UNITLESS`` on a dimensionless one), an unconvertible unit
  refused.
- Quality measurement + certificate BNodes carry every documented
  predicate; a measurement's uncertainty is stored to 6 significant
  figures.
- BNode tree removal handles flat / nested / absent / sibling cases.
- save_graph round-trips with typed-decimal serialisation.
- validate_graph honours the skip flag and returns a stub; scopes its
  report to caller-owned URIs / BNodes (catalog stubs never reported);
  lets a shape on an ancestor class reach a class two or more levels
  down (H8); reuses the cached InputContract; keeps the pyshacl-missing
  and validator-crash fallbacks.
- add_value_to_graph dispatches per value type (scalar / list /
  measurement dict / bounds dict / None / empty).
"""

import pytest
from datetime import datetime, date
from pathlib import Path
from tempfile import NamedTemporaryFile

from rdflib import Graph, URIRef, Literal, BNode
from rdflib.namespace import RDF, RDFS, XSD

from dynamat.gui.parsers import rdf_core


# ── Namespace helpers ─────────────────────────────────────────

DYN = rdf_core._FALLBACK_NS['dyn']
UNIT = rdf_core._FALLBACK_NS['unit']
QKDV = rdf_core._FALLBACK_NS['qkdv']
QUDT = rdf_core._FALLBACK_NS['qudt']
DQV = rdf_core._FALLBACK_NS['dqv']


# ── resolve_uri ───────────────────────────────────────────────

class TestResolveUri:
    def test_full_http(self):
        uri = "http://example.org/foo"
        assert rdf_core.resolve_uri(uri) == URIRef(uri)

    def test_dyn_prefix(self):
        assert rdf_core.resolve_uri("dyn:Specimen") == URIRef(DYN["Specimen"])

    def test_unit_prefix(self):
        assert rdf_core.resolve_uri("unit:MilliM") == URIRef(UNIT["MilliM"])

    def test_qkdv_prefix(self):
        assert rdf_core.resolve_uri("qkdv:Length") == URIRef(QKDV["Length"])

    def test_dqv_prefix(self):
        assert rdf_core.resolve_uri("dqv:Metric") == URIRef(DQV["Metric"])

    def test_skos_prefix(self):
        expected = URIRef("http://www.w3.org/2004/02/skos/core#prefLabel")
        assert rdf_core.resolve_uri("skos:prefLabel") == expected

    def test_bare_local_name(self):
        assert rdf_core.resolve_uri("Specimen") == URIRef(DYN["Specimen"])

    def test_unknown_prefix_passthrough(self):
        result = rdf_core.resolve_uri("foo:bar")
        assert result == URIRef("foo:bar")

    def test_with_namespace_manager(self):
        from dynamat.ontology import NamespaceManager
        ns_mgr = NamespaceManager()
        result = rdf_core.resolve_uri("dyn:Test", ns_mgr)
        assert result == URIRef(ns_mgr.DYN["Test"])


# ── convert_to_rdf_value ─────────────────────────────────────

class TestConvertToRdfValue:
    def test_string(self):
        result = rdf_core.convert_to_rdf_value("hello")
        assert result == Literal("hello", datatype=XSD.string)

    def test_uri_string(self):
        result = rdf_core.convert_to_rdf_value("dyn:Specimen")
        assert isinstance(result, URIRef)
        assert result == URIRef(DYN["Specimen"])

    def test_http_uri(self):
        result = rdf_core.convert_to_rdf_value("http://example.org")
        assert isinstance(result, URIRef)

    def test_float(self):
        result = rdf_core.convert_to_rdf_value(3.14)
        assert result == Literal(3.14, datatype=XSD.double)

    def test_int(self):
        result = rdf_core.convert_to_rdf_value(42)
        assert result == Literal(42, datatype=XSD.integer)

    def test_bool(self):
        result = rdf_core.convert_to_rdf_value(True)
        assert result == Literal(True, datatype=XSD.boolean)

    def test_datetime_string(self):
        result = rdf_core.convert_to_rdf_value("2024-01-15T10:30:00")
        assert result.datatype == XSD.dateTime

    def test_date_string(self):
        result = rdf_core.convert_to_rdf_value("2024-01-15")
        assert result.datatype == XSD.date

    def test_datetime_object(self):
        dt = datetime(2024, 1, 15, 10, 30)
        result = rdf_core.convert_to_rdf_value(dt)
        assert result.datatype == XSD.dateTime

    def test_literal_passthrough(self):
        lit = Literal("pre-typed", datatype=XSD.string)
        assert rdf_core.convert_to_rdf_value(lit) is lit


# ── Dict type checks ─────────────────────────────────────────

class TestDictTypeChecks:
    def test_is_measurement_dict(self):
        assert rdf_core.is_measurement_dict({'value': 10.0, 'unit': 'unit:M'})
        assert not rdf_core.is_measurement_dict({'lower_bound': 1.0})
        assert not rdf_core.is_measurement_dict("not a dict")

    def test_is_measurement_dict_excludes_quality(self):
        d = {'value': 1.0, 'pattern': 'quality_measurement', 'metric': 'dyn:X'}
        assert not rdf_core.is_measurement_dict(d)

    def test_is_bounds_dict(self):
        assert rdf_core.is_bounds_dict({'lower_bound': 1.0, 'upper_bound': 2.0})
        assert not rdf_core.is_bounds_dict({'value': 10.0})

    def test_is_quality_measurement_dict(self):
        d = {'pattern': 'quality_measurement', 'metric': 'dyn:M', 'value': 1.0}
        assert rdf_core.is_quality_measurement_dict(d)
        assert not rdf_core.is_quality_measurement_dict({'value': 1.0})

    def test_is_quality_annotation_dict(self):
        d = {'pattern': 'quality_annotation', 'target': 'dyn:T', 'body': 'dyn:B'}
        assert rdf_core.is_quality_annotation_dict(d)


# ── create_quantity_value ─────────────────────────────────────

class TestCreateQuantityValue:
    def test_basic(self):
        g = Graph()
        bnode = rdf_core.create_quantity_value(
            g, {'value': 10.0, 'unit': 'unit:MilliM', 'quantity_kind': 'qkdv:Length'})

        assert (bnode, RDF.type, QUDT.QuantityValue) in g
        assert (bnode, QUDT.numericValue, Literal(10.0, datatype=XSD.double)) in g
        assert (bnode, QUDT.unit, URIRef(UNIT["MilliM"])) in g
        assert (bnode, QUDT.hasQuantityKind, URIRef(QKDV["Length"])) in g

    def test_missing_unit_raises(self):
        g = Graph()
        with pytest.raises(ValueError, match="no unit"):
            rdf_core.create_quantity_value(g, {'value': 10.0}, 'dyn:hasFoo')

    def test_missing_value_raises(self):
        g = Graph()
        with pytest.raises((ValueError, TypeError)):
            rdf_core.create_quantity_value(
                g, {'value': None, 'unit': 'unit:M'}, 'dyn:hasFoo')

    def test_with_uncertainty(self):
        g = Graph()
        bnode = rdf_core.create_quantity_value(
            g, {'value': 5.0, 'unit': 'unit:M', 'uncertainty': 0.01})
        assert (bnode, QUDT.standardUncertainty,
                Literal(0.01, datatype=XSD.double)) in g

    def test_with_provenance(self):
        g = Graph()
        bnode = rdf_core.create_quantity_value(
            g, {'value': 5.0, 'unit': 'unit:M',
                'source': 'manual', 'activity': 'dyn:TestActivity'})
        prov = rdf_core._FALLBACK_NS['prov']
        # Provenance source is written under DC Terms (http://purl.org/dc/terms/),
        # matching the platform `dc` binding — not DC Elements 1.1 (`dce`).
        # See the namespace note in rdf_core.create_quantity_value.
        dc = rdf_core._FALLBACK_NS['dc']
        assert (bnode, dc.source, Literal("manual", datatype=XSD.string)) in g
        assert (bnode, prov.wasGeneratedBy,
                URIRef(DYN["TestActivity"])) in g

    def test_normalizes_to_default_unit(self, ontology_manager):
        """Value entered in inches is normalized to mm (dyn:hasUnit for length)."""
        g = Graph()
        bnode = rdf_core.create_quantity_value(
            g,
            {'value': 1.0, 'unit': 'unit:IN', 'quantity_kind': 'qkdv:Length'},
            property_uri='dyn:hasOriginalLength',
            ontology_graph=ontology_manager.graph,
        )
        # Should be stored as 25.4 mm, not 1.0 inches
        stored_value = float(list(g.objects(bnode, QUDT.numericValue))[0])
        stored_unit = str(list(g.objects(bnode, QUDT.unit))[0])
        assert pytest.approx(stored_value, rel=1e-6) == 25.4
        assert 'MilliM' in stored_unit

    def test_normalizes_from_project_defined_unit(self, ontology_manager):
        """A project-defined unit (dyn:MegaPA-PER-SEC, not in QUDT) is
        normalised to the property's QUDT default like any other unit."""
        g = Graph()
        bnode = rdf_core.create_quantity_value(
            g,
            {'value': 2.0, 'unit': 'dyn:MegaPA-PER-SEC',
             'quantity_kind': 'qkdv:PressurePerTime'},
            property_uri='dyn:hasLoadingRate',
            ontology_graph=ontology_manager.graph,
        )
        stored_value = float(list(g.objects(bnode, QUDT.numericValue))[0])
        stored_unit = str(list(g.objects(bnode, QUDT.unit))[0])
        assert pytest.approx(stored_value, rel=1e-9) == 2e6
        assert stored_unit == str(UNIT["PA-PER-SEC"])

    def test_normalization_skipped_when_already_default(self):
        """No conversion when user already selected the default unit."""
        g = Graph()
        bnode = rdf_core.create_quantity_value(
            g, {'value': 10.0, 'unit': 'unit:MilliM', 'quantity_kind': 'qkdv:Length'})
        stored_value = float(list(g.objects(bnode, QUDT.numericValue))[0])
        assert stored_value == 10.0

    def test_normalization_skipped_without_ontology(self):
        """Without ontology graph, value is stored as-is."""
        g = Graph()
        bnode = rdf_core.create_quantity_value(
            g, {'value': 1.0, 'unit': 'unit:IN', 'quantity_kind': 'qkdv:Length'})
        stored_value = float(list(g.objects(bnode, QUDT.numericValue))[0])
        assert stored_value == 1.0  # no conversion without ontology graph

    def test_unconvertible_unit_is_refused(self, ontology_manager):
        """dyn:hasUnit is the storage unit: a value that cannot be converted
        to it is refused, never written in its display unit."""
        g = Graph()
        with pytest.raises(ValueError, match="storage unit"):
            rdf_core.create_quantity_value(
                g,
                {'value': 1.0, 'unit': 'unit:KiloGM', 'quantity_kind': 'qkdv:Mass'},
                property_uri='dyn:hasOriginalLength',
                ontology_graph=ontology_manager.graph,
            )
        assert len(g) == 0

    def test_prefixed_storage_unit_needs_no_conversion(self, ontology_manager):
        """'unit:MilliM' and its full IRI are the same unit."""
        g = Graph()
        bnode = rdf_core.create_quantity_value(
            g,
            {'value': 6.35, 'unit': str(UNIT['MilliM']), 'uncertainty': 0.01},
            property_uri='dyn:hasOriginalLength',
            ontology_graph=ontology_manager.graph,
        )
        assert float(g.value(bnode, QUDT.numericValue)) == 6.35
        assert float(g.value(bnode, QUDT.standardUncertainty)) == 0.01
        assert g.value(bnode, QUDT.unit) == URIRef(UNIT['MilliM'])

    def test_interval_scale_uncertainty_scales_without_offset(self, ontology_manager):
        """212 +/- 9 degF stored as 100 +/- 5 degC: the offset never touches
        an uncertainty (it used to be left at 9, in the wrong unit)."""
        g = Graph()
        bnode = rdf_core.create_quantity_value(
            g,
            {'value': 212.0, 'unit': 'unit:DEG_F', 'uncertainty': 9.0},
            property_uri='dyn:hasHeatTreatmentTemperature',
            ontology_graph=ontology_manager.graph,
        )
        assert float(g.value(bnode, QUDT.numericValue)) == pytest.approx(100.0)
        assert float(g.value(bnode, QUDT.standardUncertainty)) == pytest.approx(5.0)
        assert g.value(bnode, QUDT.unit) == URIRef(UNIT['DEG_C'])


    def test_uncertainty_stored_to_six_significant_figures(self):
        """E2 (2026-10-12): an uncertainty is meaningful to 6 significant
        figures; the value itself is not rounded."""
        g = Graph()
        bnode = rdf_core.create_quantity_value(
            g, {'value': 10.123456789, 'unit': 'unit:MilliM', 'uncertainty': 0.0123456789})
        assert float(g.value(bnode, QUDT.standardUncertainty)) == 0.0123457
        assert float(g.value(bnode, QUDT.numericValue)) == 10.123456789

    def test_tiny_uncertainty_keeps_six_figures(self):
        g = Graph()
        bnode = rdf_core.create_quantity_value(
            g, {'value': 1.016e-5, 'unit': 'unit:M2', 'uncertainty': 7.184200342e-8})
        assert float(g.value(bnode, QUDT.standardUncertainty)) == 7.1842e-8

    def test_uncertainty_rounded_after_the_storage_unit_rescale(self, ontology_manager):
        """1 in +/- 0.0012345678 in is stored in mm: rescale first (to
        0.0313580...), then round, not the other way round."""
        g = Graph()
        bnode = rdf_core.create_quantity_value(
            g,
            {'value': 1.0, 'unit': 'unit:IN', 'uncertainty': 0.0012345678},
            property_uri='dyn:hasOriginalLength',
            ontology_graph=ontology_manager.graph,
        )
        assert float(g.value(bnode, QUDT.standardUncertainty)) == 0.0313580
        assert float(g.value(bnode, QUDT.numericValue)) == pytest.approx(25.4, rel=1e-12)


class TestValueRole:
    """``create_quantity_value`` types the node with its value role."""

    _TBOX = """
    @prefix dyn: <https://dynamat.utep.edu/ontology#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    dyn:hasGate a owl:ObjectProperty ; dyn:hasValueRole dyn:MeasuredValue ;
        dyn:hasValueRoleOrder ( dyn:DeterminedValue dyn:MeasuredValue dyn:SpecifiedValue ) .
    dyn:hasFit a owl:ObjectProperty ; dyn:hasValueRole dyn:DeterminedValue ;
        dyn:hasValueRoleOrder ( dyn:DeterminedValue dyn:SpecifiedValue ) .
    dyn:hasSpan a owl:ObjectProperty ; dyn:hasValueRole dyn:DeterminedValue .
    """

    @pytest.fixture
    def tbox(self):
        g = Graph()
        g.parse(data=self._TBOX, format="turtle")
        return g

    def _roles(self, g, bnode):
        return set(g.objects(bnode, RDF.type)) - {QUDT.QuantityValue, DYN.BoundsQuantityValue}

    def test_entry_role_of_the_property(self, tbox):
        g = Graph()
        bnode = rdf_core.create_quantity_value(
            g, {'value': 12.0, 'unit': 'unit:M-PER-SEC'}, 'dyn:hasGate', tbox)
        assert self._roles(g, bnode) == {DYN.MeasuredValue}

    def test_explicit_role_wins(self, tbox):
        g = Graph()
        bnode = rdf_core.create_quantity_value(
            g, {'value': 13.8, 'unit': 'unit:M-PER-SEC', 'role': 'Determined', 'source': 'User'},
            'dyn:hasGate', tbox)
        assert self._roles(g, bnode) == {DYN.DeterminedValue}

    def test_computed_source_is_determined(self, tbox):
        g = Graph()
        bnode = rdf_core.create_quantity_value(
            g, {'value': 13.8, 'unit': 'unit:M-PER-SEC', 'source': 'Computed'}, 'dyn:hasGate', tbox)
        assert self._roles(g, bnode) == {DYN.DeterminedValue}

    def test_unknown_role_is_refused(self, tbox):
        with pytest.raises(ValueError, match="Unknown value role"):
            rdf_core.create_quantity_value(
                Graph(), {'value': 1.0, 'unit': 'unit:M', 'role': 'Derived'}, 'dyn:hasGate', tbox)

    def test_nothing_decides_writes_no_role(self):
        g = Graph()
        bnode = rdf_core.create_quantity_value(g, {'value': 1.0, 'unit': 'unit:M'}, 'dyn:hasGate')
        assert self._roles(g, bnode) == set()

    def test_shipped_ontology(self, ontology_manager):
        g = Graph()
        bnode = rdf_core.create_quantity_value(
            g, {'value': 6.35, 'unit': 'unit:MilliM'}, 'dyn:hasOriginalHeight',
            ontology_manager.graph)
        assert self._roles(g, bnode) == {DYN.MeasuredValue}

    def test_corridor_is_specified_where_allowed(self, tbox):
        g = Graph()
        bnode = rdf_core.create_bounds_quantity_value(
            g, {'lower_bound': 1.0, 'upper_bound': 5.0}, 'dyn:hasFit', tbox)
        assert self._roles(g, bnode) == {DYN.SpecifiedValue}

    def test_corridor_takes_the_entry_role_otherwise(self, tbox):
        g = Graph()
        bnode = rdf_core.create_bounds_quantity_value(
            g, {'lower_bound': 1.0, 'upper_bound': 5.0}, 'dyn:hasSpan', tbox)
        assert self._roles(g, bnode) == {DYN.DeterminedValue}


# ── create_bounds_quantity_value ──────────────────────────────

class TestCreateBoundsQuantityValue:
    def test_basic(self):
        g = Graph()
        bnode = rdf_core.create_bounds_quantity_value(
            g, {'lower_bound': 1.0, 'upper_bound': 5.0, 'unit': 'unit:MegaPA'})
        assert (bnode, QUDT.lowerBound, Literal(1.0, datatype=XSD.double)) in g
        assert (bnode, QUDT.upperBound, Literal(5.0, datatype=XSD.double)) in g

    def test_typed_bounds_quantity_value_not_point_value(self):
        g = Graph()
        bnode = rdf_core.create_bounds_quantity_value(
            g, {'lower_bound': 1.0, 'upper_bound': 5.0})
        assert set(g.objects(bnode, RDF.type)) == {DYN.BoundsQuantityValue}

    def test_invalid_bounds_raises(self):
        g = Graph()
        with pytest.raises(ValueError, match="strictly less"):
            rdf_core.create_bounds_quantity_value(
                g, {'lower_bound': 5.0, 'upper_bound': 1.0})

    @staticmethod
    def _stored(g, bnode):
        return (float(g.value(bnode, QUDT.lowerBound)), float(g.value(bnode, QUDT.upperBound)),
                g.value(bnode, QUDT.unit), g.value(bnode, QUDT.hasQuantityKind))

    def test_converted_to_the_storage_unit(self, ontology_manager):
        """A corridor typed in GPa is stored in MPa, the property's dyn:hasUnit."""
        g = Graph()
        bnode = rdf_core.create_bounds_quantity_value(
            g, {'lower_bound': 0.1, 'upper_bound': 0.6, 'unit': 'unit:GigaPA'},
            property_uri='dyn:hasJCYieldStrength', ontology_graph=ontology_manager.graph)
        lower, upper, unit, kind = self._stored(g, bnode)
        assert (lower, upper) == (pytest.approx(100.0), pytest.approx(600.0))
        assert (unit, kind) == (UNIT.MegaPA, QKDV.ForcePerArea)

    def test_no_unit_is_the_storage_unit(self, ontology_manager):
        """A dimensionless corridor from a widget with no unit choice states
        unit:UNITLESS, as the generated unit shapes require."""
        g = Graph()
        bnode = rdf_core.create_bounds_quantity_value(
            g, {'lower_bound': 0.05, 'upper_bound': 0.5},
            property_uri='dyn:hasJCHardeningExponent', ontology_graph=ontology_manager.graph)
        assert self._stored(g, bnode) == (0.05, 0.5, UNIT.UNITLESS, QKDV.DimensionlessRatio)

    def test_unconvertible_unit_is_refused(self, ontology_manager):
        g = Graph()
        with pytest.raises(ValueError, match="storage unit"):
            rdf_core.create_bounds_quantity_value(
                g, {'lower_bound': 1.0, 'upper_bound': 5.0, 'unit': 'unit:KiloGM'},
                property_uri='dyn:hasJCYieldStrength', ontology_graph=ontology_manager.graph)
        assert len(g) == 0


# ── add_value_to_graph ────────────────────────────────────────

class TestAddValueToGraph:
    def _graph_with_instance(self):
        g = Graph()
        ref = URIRef(DYN["Test_001"])
        g.add((ref, RDF.type, URIRef(DYN["TestClass"])))
        return g, ref

    def test_scalar_string(self):
        g, ref = self._graph_with_instance()
        rdf_core.add_value_to_graph(
            g, ref, "dyn:hasName", "test_name")
        assert (ref, URIRef(DYN["hasName"]),
                Literal("test_name", datatype=XSD.string)) in g

    def test_scalar_float(self):
        g, ref = self._graph_with_instance()
        rdf_core.add_value_to_graph(g, ref, "dyn:hasValue", 3.14)
        assert (ref, URIRef(DYN["hasValue"]),
                Literal(3.14, datatype=XSD.double)) in g

    def test_measurement_dict(self):
        g, ref = self._graph_with_instance()
        rdf_core.add_value_to_graph(
            g, ref, "dyn:hasLength",
            {'value': 10.0, 'unit': 'unit:MilliM', 'quantity_kind': 'qkdv:Length'})
        # Should have a BNode linked via dyn:hasLength
        objects = list(g.objects(ref, URIRef(DYN["hasLength"])))
        assert len(objects) == 1
        assert isinstance(objects[0], BNode)

    def test_bounds_dict(self):
        g, ref = self._graph_with_instance()
        rdf_core.add_value_to_graph(
            g, ref, "dyn:hasBounds",
            {'lower_bound': 1.0, 'upper_bound': 5.0, 'unit': 'unit:MegaPA'})
        objects = list(g.objects(ref, URIRef(DYN["hasBounds"])))
        assert len(objects) == 1
        assert isinstance(objects[0], BNode)

    def test_list_of_scalars(self):
        g, ref = self._graph_with_instance()
        rdf_core.add_value_to_graph(
            g, ref, "dyn:hasTag", ["tag1", "tag2", "tag3"])
        objects = list(g.objects(ref, URIRef(DYN["hasTag"])))
        assert len(objects) == 3

    def test_none_skipped(self):
        g, ref = self._graph_with_instance()
        initial_len = len(g)
        rdf_core.add_value_to_graph(g, ref, "dyn:hasFoo", None)
        assert len(g) == initial_len

    def test_empty_string_skipped(self):
        g, ref = self._graph_with_instance()
        initial_len = len(g)
        rdf_core.add_value_to_graph(g, ref, "dyn:hasFoo", "")
        assert len(g) == initial_len


# ── setup_namespaces ──────────────────────────────────────────

class TestSetupNamespaces:
    def test_without_ns_manager(self):
        g = Graph()
        rdf_core.setup_namespaces(g)
        prefixes = dict(g.namespaces())
        assert 'dyn' in prefixes
        assert 'qudt' in prefixes
        assert 'unit' in prefixes

    def test_with_ns_manager(self):
        from dynamat.ontology import NamespaceManager
        ns_mgr = NamespaceManager()
        g = Graph()
        rdf_core.setup_namespaces(g, ns_mgr)
        prefixes = dict(g.namespaces())
        assert 'dyn' in prefixes
        assert 'skos' in prefixes


# ── save_graph ────────────────────────────────────────────────

class TestSaveGraph:
    def test_round_trip(self, tmp_path):
        g = Graph()
        rdf_core.setup_namespaces(g)
        subj = URIRef(DYN["Test_001"])
        g.add((subj, RDF.type, URIRef(DYN["TestClass"])))
        g.add((subj, URIRef(DYN["hasValue"]),
               Literal(1.23e-5, datatype=XSD.double)))

        out = tmp_path / "test.ttl"
        rdf_core.save_graph(g, out)

        assert out.exists()
        content = out.read_text()
        assert "xsd:double" in content

        # Re-parse
        g2 = Graph()
        g2.parse(out, format='turtle')
        assert (subj, RDF.type, URIRef(DYN["TestClass"])) in g2

    def test_exact_doubles_keep_every_digit(self, tmp_path):
        """rdflib writes 7 significant digits; only the doubles asked for keep the rest."""
        g = Graph()
        rdf_core.setup_namespaces(g)
        values = {name: Literal(v, datatype=XSD.double) for name, v in (
            ("Exact", 4923.970707188033), ("Small", 1.23456789012e-7), ("Other", 4947.171459570298))}
        for name, value in values.items():
            g.add((URIRef(DYN[name]), URIRef(DYN["hasValue"]), value))
        out = tmp_path / "exact.ttl"
        rdf_core.save_graph(g, out, exact=[values["Exact"], values["Small"]])
        g2 = Graph().parse(out, format="turtle")
        read = {name: g2.value(URIRef(DYN[name]), URIRef(DYN["hasValue"])).toPython() for name in values}
        assert read == {"Exact": 4923.970707188033, "Small": 1.23456789012e-7, "Other": 4947.171}

    def test_decimal_inside_string_literal_not_promoted(self, tmp_path):
        # Regression: the xsd:double promotion regexes run on the raw
        # serialized text and must NOT edit a decimal that lives inside a
        # quoted string (e.g. a "[1.0, 1.5]" range in an rdfs:comment).
        # Before the string-literal masking fix, " 1.5]" inside the comment
        # was rewritten to ' "1.5"^^xsd:double]', which closed the literal
        # early and produced an unparseable file.
        g = Graph()
        rdf_core.setup_namespaces(g)
        subj = URIRef(DYN["Test_002"])
        comment = "literature band [1.0, 1.5]: tops out at 0.13 here"
        g.add((subj, RDFS.comment, Literal(comment, lang="en")))
        # A real numeric value that SHOULD still be promoted to xsd:double.
        g.add((subj, URIRef(DYN["hasValue"]), Literal(2.5, datatype=XSD.double)))

        out = tmp_path / "comment.ttl"
        rdf_core.save_graph(g, out)
        content = out.read_text(encoding="utf-8")

        # The comment text survives verbatim; the numeric value is typed.
        assert "[1.0, 1.5]" in content
        assert '"1.5"^^xsd:double]' not in content
        assert '"2.5"^^xsd:double' in content

        # And the file round-trips with the comment intact.
        g2 = Graph()
        g2.parse(out, format="turtle")
        assert str(g2.value(subj, RDFS.comment)) == comment


# ── create_instance_uri ───────────────────────────────────────

class TestCreateInstanceUri:
    def test_replaces_hyphens_and_spaces(self):
        uri = rdf_core.create_instance_uri("DYNML-A356-00001")
        assert "DYNML_A356_00001" in uri
        assert "-" not in uri.split("#")[-1]

    def test_returns_uriref(self):
        uri = rdf_core.create_instance_uri("SPECIMEN_1")
        assert isinstance(uri, URIRef)


# ── remove_bnode_tree ─────────────────────────────────────────

class TestRemoveBnodeTree:
    def test_removes_flat_bnode(self):
        graph = Graph()
        subj = URIRef(DYN['Specimen_1'])
        prop = URIRef(DYN['hasOriginalLength'])
        bn = BNode()
        graph.add((subj, prop, bn))
        graph.add((bn, RDF.type, QUDT.QuantityValue))
        graph.add((bn, QUDT.numericValue, Literal(10.0, datatype=XSD.double)))
        graph.add((bn, QUDT.unit, UNIT.MilliM))

        rdf_core.remove_bnode_tree(graph, bn)

        # BNode's own triples are gone
        assert len(list(graph.triples((bn, None, None)))) == 0
        # Parent edge is NOT removed by remove_bnode_tree (caller's job)
        assert (subj, prop, bn) in graph

    def test_removes_nested_bnodes(self):
        graph = Graph()
        outer = BNode()
        inner = BNode()
        graph.add((outer, RDF.type, QUDT.QuantityValue))
        graph.add((outer, QUDT.unit, inner))
        graph.add((inner, RDF.type, URIRef(DYN['CustomUnit'])))
        graph.add((inner, URIRef(DYN['label']), Literal("mm")))

        rdf_core.remove_bnode_tree(graph, outer)

        assert len(list(graph.triples((outer, None, None)))) == 0
        assert len(list(graph.triples((inner, None, None)))) == 0

    def test_noop_when_bnode_absent(self):
        graph = Graph()
        graph.add((URIRef(DYN['A']), RDF.type, URIRef(DYN['Thing'])))
        ghost = BNode()

        rdf_core.remove_bnode_tree(graph, ghost)

        assert len(graph) == 1  # unrelated triple untouched

    def test_leaves_sibling_bnodes_alone(self):
        graph = Graph()
        subj = URIRef(DYN['Specimen_1'])
        prop = URIRef(DYN['hasOriginalLength'])
        target = BNode()
        sibling = BNode()
        graph.add((subj, prop, target))
        graph.add((subj, prop, sibling))
        graph.add((target, QUDT.numericValue, Literal(10.0, datatype=XSD.double)))
        graph.add((sibling, QUDT.numericValue, Literal(99.0, datatype=XSD.double)))

        rdf_core.remove_bnode_tree(graph, target)

        assert len(list(graph.triples((target, None, None)))) == 0
        assert len(list(graph.triples((sibling, None, None)))) == 1

    def test_is_the_ontology_layer_purge(self):
        """One purge for the writers and the consensus runner (H20): rdf_core re-exports the ontology layer's."""
        from dynamat.ontology.query.quantity_helpers import remove_bnode_tree
        assert rdf_core.remove_bnode_tree is remove_bnode_tree


# ── rewrite_uri_fragments_in_ttl ──

class TestRewriteUriFragmentsInTtl:
    """Generic URI-fragment rewrite for in-place TTL migration / rename flows."""

    _DYN_NS = "https://dynamat.utep.edu/ontology#"

    @staticmethod
    def _write_ttl(path: Path, body: str) -> None:
        path.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
            "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n"
            "\n" + body,
            encoding="utf-8",
        )

    def test_rewrites_single_fragment(self, tmp_path):
        ttl = tmp_path / "card.ttl"
        self._write_ttl(ttl,
            "dyn:_seed_1_Card rdf:type dyn:JCParameterCard ;\n"
            "    prov:wasGeneratedBy dyn:_seed_1_Activity .\n")
        rdf_core.rewrite_uri_fragments_in_ttl(
            ttl, self._DYN_NS, {"_seed_1_": "PINN_A356_001_"},
        )
        text = ttl.read_text(encoding="utf-8")
        assert "_seed_1_" not in text
        assert "PINN_A356_001_Card" in text
        assert "PINN_A356_001_Activity" in text

    def test_preserves_other_namespaces(self, tmp_path):
        ttl = tmp_path / "card.ttl"
        self._write_ttl(ttl,
            "dyn:_seed_1_Card prov:wasGeneratedBy dyn:_seed_1_Activity .\n")
        rdf_core.rewrite_uri_fragments_in_ttl(
            ttl, self._DYN_NS, {"_seed_1_": "PINN_A356_001_"},
        )
        text = ttl.read_text(encoding="utf-8")
        # prov:wasGeneratedBy survives (not in the DYN namespace).
        assert "prov:" in text or "http://www.w3.org/ns/prov#" in text

    def test_multiple_fragments_in_one_pass(self, tmp_path):
        ttl = tmp_path / "ensemble.ttl"
        self._write_ttl(ttl,
            "dyn:_ensemble_Card rdf:type dyn:EnsembleParameterCard .\n"
            "dyn:_seed_1_Card rdf:type dyn:JCParameterCard .\n"
            "dyn:_seed_2_Card rdf:type dyn:JCParameterCard .\n")
        rdf_core.rewrite_uri_fragments_in_ttl(ttl, self._DYN_NS, {
            "_ensemble_": "PINN_A356_Ensemble_001_",
            "_seed_1_":   "PINN_A356_001_",
            "_seed_2_":   "PINN_A356_002_",
        })
        text = ttl.read_text(encoding="utf-8")
        assert "_seed_" not in text
        assert "_ensemble_" not in text
        assert "PINN_A356_Ensemble_001_Card" in text
        assert "PINN_A356_001_Card" in text
        assert "PINN_A356_002_Card" in text

    def test_no_match_leaves_file_semantically_unchanged(self, tmp_path):
        ttl = tmp_path / "card.ttl"
        self._write_ttl(ttl, "dyn:Card_X rdf:type dyn:JCParameterCard .\n")
        rdf_core.rewrite_uri_fragments_in_ttl(
            ttl, self._DYN_NS, {"_other_": "Something_"},
        )
        text = ttl.read_text(encoding="utf-8")
        assert "Card_X" in text  # original URI preserved

    def test_preserves_prefix_bindings(self, tmp_path):
        """The rewriter must keep ``dyn:`` prefixed (not expand to full URI)."""
        ttl = tmp_path / "card.ttl"
        self._write_ttl(ttl, "dyn:_seed_1_Card rdf:type dyn:JCParameterCard .\n")
        rdf_core.rewrite_uri_fragments_in_ttl(
            ttl, self._DYN_NS, {"_seed_1_": "renamed_"},
        )
        text = ttl.read_text(encoding="utf-8")
        # dyn: prefix declaration retained.
        assert "@prefix dyn:" in text
        # Rewritten URI uses the short form, not the full URI.
        assert "dyn:renamed_Card" in text


# ── get_quantity_kind_for_property + get_default_unit_for_property ──

class TestPropertyAnnotationLookups:
    """T-Box lookups against the loaded ontology — these annotations
    live on the property definitions in src/dynamat/ontology/class_properties/
    and drive QV normalisation in create_quantity_value."""

    def test_get_quantity_kind_for_known_property(self, ontology_manager):
        qk = rdf_core.get_quantity_kind_for_property(
            "dyn:hasOriginalLength",
            ontology_manager.graph,
            ns_manager=ontology_manager.namespace_manager,
        )
        assert qk is not None
        assert "Length" in qk

    def test_get_quantity_kind_for_unannotated_returns_none(
        self, ontology_manager,
    ):
        """hasSpecimenID is a string property — no quantity kind."""
        qk = rdf_core.get_quantity_kind_for_property(
            "dyn:hasSpecimenID",
            ontology_manager.graph,
            ns_manager=ontology_manager.namespace_manager,
        )
        assert qk is None

    def test_get_default_unit_for_known_property(self, ontology_manager):
        unit = rdf_core.get_default_unit_for_property(
            "dyn:hasOriginalLength",
            ontology_manager.graph,
            ns_manager=ontology_manager.namespace_manager,
        )
        assert unit is not None
        assert "MilliM" in unit

    def test_get_default_unit_for_unannotated_returns_none(
        self, ontology_manager,
    ):
        unit = rdf_core.get_default_unit_for_property(
            "dyn:hasSpecimenID",
            ontology_manager.graph,
            ns_manager=ontology_manager.namespace_manager,
        )
        assert unit is None


# ── create_quality_measurement ─────────────────────────────────

class TestCreateQualityMeasurement:

    def test_minimal_required_fields(self):
        graph = Graph()
        bnode = rdf_core.create_quality_measurement(
            graph,
            {"metric": "dyn:Metric_FBC_Plateau", "value": 0.95},
        )
        assert isinstance(bnode, BNode)
        # rdf:type QualityMeasurement
        assert (bnode, RDF.type, DQV.QualityMeasurement) in graph
        # Metric link present
        metric = next(graph.objects(bnode, DQV.isMeasurementOf))
        assert metric == URIRef(DYN["Metric_FBC_Plateau"])
        # Metric is also typed as dqv:Metric (auto-tagged)
        assert (metric, RDF.type, DQV.Metric) in graph
        # Numeric value typed xsd:double
        value = next(graph.objects(bnode, DQV.value))
        assert value.datatype == XSD.double
        assert float(value) == pytest.approx(0.95)

    def test_with_computed_on_uri(self):
        graph = Graph()
        bnode = rdf_core.create_quality_measurement(
            graph,
            {
                "metric": "dyn:Metric_X",
                "value": 1.0,
                "computed_on": "dyn:Test_001",
            },
        )
        computed_on = next(graph.objects(bnode, DQV.computedOn))
        assert computed_on == URIRef(DYN["Test_001"])

    def test_with_unit_and_uncertainty(self):
        graph = Graph()
        bnode = rdf_core.create_quality_measurement(
            graph,
            {
                "metric": "dyn:Metric_X",
                "value": 1.0,
                "unit": "unit:MilliSEC",
                "uncertainty": 0.01,
            },
        )
        unit = next(graph.objects(bnode, QUDT.unit))
        assert unit == URIRef(UNIT["MilliSEC"])
        unc = next(graph.objects(bnode, QUDT.standardUncertainty))
        assert float(unc) == pytest.approx(0.01)
        assert unc.datatype == XSD.double

    def test_uncertainty_stored_to_six_significant_figures(self):
        graph = Graph()
        bnode = rdf_core.create_quality_measurement(
            graph, {"metric": "dyn:Metric_X", "value": 1.0, "uncertainty": 0.123456789},
        )
        assert float(next(graph.objects(bnode, QUDT.standardUncertainty))) == 0.123457

    def test_with_window_string(self):
        graph = Graph()
        bnode = rdf_core.create_quality_measurement(
            graph,
            {
                "metric": "dyn:Metric_X",
                "value": 1.0,
                "window": "[10us, 50us]",
            },
        )
        window = next(graph.objects(bnode, DYN.windowSpec))
        assert str(window) == "[10us, 50us]"
        assert window.datatype == XSD.string


# ── create_quality_certificate ─────────────────────────────────

class TestCreateQualityCertificate:

    OA = URIRef("http://www.w3.org/ns/oa#")

    def _oa(self, term: str) -> URIRef:
        return URIRef(f"http://www.w3.org/ns/oa#{term}")

    def test_minimal_required_fields(self):
        graph = Graph()
        bnode = rdf_core.create_quality_certificate(
            graph,
            {"target": "dyn:Test_001", "body": "dyn:ValidForPlasticFlow"},
        )
        assert isinstance(bnode, BNode)
        assert (bnode, RDF.type, DQV.QualityCertificate) in graph
        target = next(graph.objects(bnode, self._oa("hasTarget")))
        assert target == URIRef(DYN["Test_001"])
        body = next(graph.objects(bnode, self._oa("hasBody")))
        assert body == URIRef(DYN["ValidForPlasticFlow"])

    def test_default_motivation_is_quality_assessment(self):
        graph = Graph()
        bnode = rdf_core.create_quality_certificate(
            graph,
            {"target": "dyn:Test_001", "body": "dyn:ValidForPlasticFlow"},
        )
        motivation = next(graph.objects(bnode, self._oa("motivatedBy")))
        # Default value is 'dqv:qualityAssessment'
        assert "qualityAssessment" in str(motivation)

    def test_custom_motivation(self):
        graph = Graph()
        bnode = rdf_core.create_quality_certificate(
            graph,
            {
                "target": "dyn:Test_001",
                "body": "dyn:ValidForPlasticFlow",
                "motivation": "oa:tagging",
            },
        )
        motivation = next(graph.objects(bnode, self._oa("motivatedBy")))
        assert str(motivation).endswith("tagging")


# ── validate_graph (skip flag + integration) ──────────────────

class TestValidateGraph:

    def test_skip_validation_returns_conforming_stub(self, ontology_manager):
        """skip_validation=True must short-circuit pyshacl entirely and
        return a conforming ValidationResult. Pinned because the lattice
        + model writers use this flag in test/dev paths to bypass slow
        SHACL runs."""
        graph = Graph()
        result = rdf_core.validate_graph(
            graph, ontology_manager, skip_validation=True,
        )
        assert result.conforms is True

    def test_default_runs_validation(self, ontology_manager):
        """Default skip_validation=False — runs pyshacl and returns a
        real ValidationResult (conforming on an empty graph is fine,
        the point is the validator actually ran)."""
        graph = Graph()
        result = rdf_core.validate_graph(graph, ontology_manager)
        # Empty data graph trivially conforms — but the return is a
        # real ValidationResult, not the stub
        assert hasattr(result, "conforms")


# ── validate_graph: scope + engine contract (InputContract path) ──

class TestValidateGraphScope:
    """Pin which focus nodes the save gate reports.

    The gate validates through ``InputContract`` with type-only stubs for
    referenced catalog URIs and scopes the report to the subjects the
    record owns: its BNodes and the IRIs it types
    (``input_contract.record_subjects``, since 2026-12-10).  These tests replace the unit tests
    of the former ``_scope_result_to_subjects`` post-filter (removed with
    the H8 convergence): the same contract, pinned end to end through the
    real ontology instead of on a hand-built result.

    The former helper also let issues with no focus node through.  SHACL
    requires ``sh:focusNode`` on every validation result, so that branch
    had no reachable input and has no successor test.
    """

    def test_owned_uri_violation_reported(self, ontology_manager):
        g = Graph()
        x = URIRef(DYN["Probe_OwnedUri"])
        g.add((x, RDF.type, URIRef(DYN["Specimen"])))
        result = rdf_core.validate_graph(g, ontology_manager)
        assert result.conforms is False
        assert any(i.focus_node == str(x) for i in result.violations)

    def test_referenced_catalog_individual_out_of_scope(self, ontology_manager):
        """A catalog individual the record points at is typed by a stub
        (no properties), so its own shape fails on it; that issue belongs
        to the catalog, not this save, and must not be reported.  The
        ``scope_to_data=False`` arm proves the filter is what removes it."""
        g = Graph()
        x = URIRef(DYN["Probe_CatalogRef"])
        catalog = URIRef(DYN["Elastic_SS316L"])  # shipped dyn:MaterialModel
        assert (catalog, RDF.type, None) in ontology_manager.graph
        g.add((x, RDF.type, URIRef(DYN["Laboratory"])))
        g.add((x, RDFS.seeAlso, catalog))

        scoped = rdf_core.validate_graph(g, ontology_manager)
        unscoped = rdf_core.validate_graph(g, ontology_manager, scope_to_data=False)

        assert all(i.focus_node != str(catalog) for i in scoped.get_all_issues())
        assert scoped.conforms is True
        assert any(i.focus_node == str(catalog) for i in unscoped.violations)

    def test_catalog_individual_the_record_states_a_value_on_stays_out_of_scope(self, ontology_manager):
        """A test's echo speed is stated on its catalog transmission bar
        (``<bar> dyn:hasEchoSpeed [...]``): the record does not type the
        bar, so the bar's stub-typed shapes (its creation stamps) are not
        this save's.  The value node itself stays in scope."""
        g = Graph()
        x = URIRef(DYN["Probe_StatesOnCatalog"])
        catalog = URIRef(DYN["Elastic_SS316L"])  # shipped dyn:MaterialModel
        qv = BNode()
        g.add((x, RDF.type, URIRef(DYN["Laboratory"])))
        g.add((x, RDFS.seeAlso, catalog))
        g.add((catalog, URIRef(DYN["hasOriginalLength"]), qv))
        g.add((qv, RDF.type, QUDT["QuantityValue"]))

        scoped = rdf_core.validate_graph(g, ontology_manager)
        unscoped = rdf_core.validate_graph(g, ontology_manager, scope_to_data=False)

        assert all(i.focus_node != str(catalog) for i in scoped.get_all_issues())
        assert any(i.focus_node == str(qv) for i in scoped.violations)
        assert any(i.focus_node == str(catalog) for i in unscoped.violations)

    def test_owned_bnode_violation_reported(self, ontology_manager):
        """The record's own QuantityValue BNode is a data-graph subject, so
        its violations survive scoping (pyshacl keeps BNode identifiers)."""
        g = Graph()
        x = URIRef(DYN["Probe_OwnedBNode"])
        qv = BNode()
        g.add((x, RDF.type, URIRef(DYN["Specimen"])))
        g.add((x, URIRef(DYN["hasOriginalLength"]), qv))
        g.add((qv, RDF.type, QUDT["QuantityValue"]))
        result = rdf_core.validate_graph(g, ontology_manager)
        on_qv = [i for i in result.violations if i.focus_node == str(qv)]
        assert any(i.result_path == str(QUDT["numericValue"]) for i in on_qv)

    def test_does_not_mutate_data_graph(self, ontology_manager):
        g = Graph()
        g.add((URIRef(DYN["Probe_Mut"]), RDFS.seeAlso, URIRef(DYN["Elastic_SS316L"])))
        before = set(g)
        rdf_core.validate_graph(g, ontology_manager)
        assert set(g) == before


class TestValidateGraphAncestorReach:
    """H8: a shape targeting an ancestor class reaches every descendant.

    ``dyn:EntityShape`` (``sh:targetClass dyn:Entity``) caps
    ``dyn:hasCreatedBy`` at one value and requires it to be a
    ``dyn:User``.  The old gate inlined ``rdfs:subClassOf`` one hop only,
    so neither constraint fired for ``dyn:Specimen`` (depth 2) or
    ``dyn:SHPBCompression`` (depth 4) while ``InputContract`` (the export
    gates, ``dynamat --validate``) caught both.
    """

    @staticmethod
    def _depth_to_entity(graph, cls):
        """Shortest ``rdfs:subClassOf`` hop count from *cls* to dyn:Entity."""
        entity = URIRef(DYN["Entity"])
        frontier, seen, depth = {cls}, {cls}, 0
        while frontier:
            if entity in frontier:
                return depth
            nxt = set()
            for c in frontier:
                nxt |= {p for p in graph.objects(c, RDFS.subClassOf)
                        if isinstance(p, URIRef) and p not in seen}
            seen |= nxt
            frontier, depth = nxt, depth + 1
        return None

    @pytest.mark.parametrize("local", ["Specimen", "SHPBCompression"])
    def test_entity_shape_reaches_deep_descendant(self, ontology_manager, local):
        cls = URIRef(DYN[local])
        # Guard the premise: the class sits two or more levels below dyn:Entity.
        assert self._depth_to_entity(ontology_manager.graph, cls) >= 2

        g = Graph()
        x = URIRef(DYN[f"Probe_Reach_{local}"])
        g.add((x, RDF.type, cls))
        g.add((x, URIRef(DYN["hasCreatedBy"]), URIRef(DYN["User_ProbeOne"])))
        g.add((x, URIRef(DYN["hasCreatedBy"]), URIRef(DYN["User_ProbeTwo"])))

        result = rdf_core.validate_graph(g, ontology_manager)

        created_by = str(DYN["hasCreatedBy"])
        on_path = [i for i in result.violations
                   if i.focus_node == str(x) and i.result_path == created_by]
        # maxCount 1 fires once per focus node ...
        assert any("More than 1 values" in i.message for i in on_path)
        # ... and sh:class dyn:User once per untyped creator, value carried.
        wrong_class = [i for i in on_path if "dyn:User" in i.message]
        assert {i.value for i in wrong_class} == {
            str(DYN["User_ProbeOne"]), str(DYN["User_ProbeTwo"]),
        }
        assert result.conforms is False


class TestValidateGraphEngine:
    """Engine plumbing: contract reuse and the two preserved fallbacks."""

    def test_contract_built_once_per_manager(self, ontology_manager, monkeypatch):
        """The gate reuses the cached contract; it does not build one per save."""
        from dynamat.ontology import input_contract

        rdf_core.validate_graph(Graph(), ontology_manager)  # prime the cache

        def _no_rebuild(*_a, **_k):
            raise AssertionError("InputContract rebuilt for a save")

        monkeypatch.setattr(
            input_contract.InputContract, "from_ontology_manager",
            classmethod(_no_rebuild),
        )
        result = rdf_core.validate_graph(Graph(), ontology_manager)
        assert result.conforms is True

    def test_validator_crash_blocks_with_system_error(
        self, ontology_manager, monkeypatch,
    ):
        from dynamat.ontology import input_contract

        def _boom(self, *_a, **_k):
            raise RuntimeError("pyshacl exploded")

        monkeypatch.setattr(input_contract.InputContract, "validate_graph", _boom)
        result = rdf_core.validate_graph(Graph(), ontology_manager)
        assert result.conforms is False
        assert len(result.violations) == 1
        assert "Validation system error" in result.violations[0].message
        assert "pyshacl exploded" in result.violations[0].message

    def test_missing_pyshacl_returns_conforming_stub(
        self, ontology_manager, monkeypatch,
    ):
        from dynamat.ontology import validation

        monkeypatch.setattr(validation, "PYSHACL_AVAILABLE", False)
        result = rdf_core.validate_graph(Graph(), ontology_manager)
        assert result.conforms is True
        assert "pyshacl not installed" in result.raw_report
