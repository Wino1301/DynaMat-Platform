"""
Tests for :mod:`dynamat.mechanical.shpb.io.record_writer` and :mod:`.record_setup`.

The writer behind both the wizard's export and the headless SHPB
service.  The rename, scope, specimen-link and measured-property tests
moved here from ``tests/gui/widgets/analysis/shpb/pages/test_export_page.py``
when the export left the page (2026-10-13); the end-to-end GUI-vs-writer
comparison is ``tests/services/test_shpb_gui_equivalence.py``.

Validates that:
- ``rename_instance_ids`` maps every placeholder (test, alignment,
  trust card, segmentation, DAQ, detection: 3 pulses, 2 for elastic) and
  the recorded raw / windowed / processed series and files to
  production IDs, keeps blank nodes blank and other URIs unchanged, and
  rewrites a computed QV's ``prov:wasGeneratedBy dyn:_val_equipment``;
- ``validation_scope`` leaves bare ``rdf:type`` hints out;
- ``_gate_type_source`` types the ``dyn:performedOn`` specimen from its
  own record (no other node of it), leaves it untyped when the record is
  missing or unreadable, reads the ontology graph alone for an elastic
  test or a record without an untyped specimen, and never writes
  ``om.graph``;
- ``link_test_to_specimen`` warns and returns ``False`` without a
  specimen TTL;
- ``add_measured_pulse_properties`` stamps rise time and wave speed,
  replaces a prior value, and the stamped QVs pass the gate;
- ``apply_test_stamps`` gives a new test creation stamps, an edit the
  stored ones plus modification stamps (and a stored ``xsd:date`` stays a
  date), an unreadable stored TTL fresh creation stamps;
- ``export_graph`` links the raw CSV under the prefix the raw series
  were named with; ``detection_graph`` fills a missing
  ``dyn:appliedToSeries``;
- ``record_setup``: specimen / elastic test IDs, the computed stamp.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from dynamat.mechanical.shpb.io import record_writer as tr
from dynamat.mechanical.shpb.io.record_setup import (
    COMPUTED_PULSE_PROPERTIES,
    next_elastic_test_id,
    specimen_test_id,
    stamp_computed_pulse_values,
)

DYN_NS = "https://dynamat.utep.edu/ontology#"
DYN = Namespace(DYN_NS)
_DCT = Namespace("http://purl.org/dc/terms/")
_PROV = Namespace("http://www.w3.org/ns/prov#")
_COMPUTED = Literal("Computed", datatype=XSD.string)


def _state(**kw):
    base = dict(is_elastic=False, test_id="T0001", specimen_id=None, raw_series_uris={},
                windowed_series_uris={}, processed_series_uris={}, processed_file_uri=None,
                detection_form_data={}, segmentation_form_data=None, alignment_form_data=None,
                metrics_form_data=None, export_form_data=None, gauge_mapping={})
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.fixture(scope="module")
def writer(ontology_manager):
    from dynamat.gui.parsers import InstanceWriter

    return InstanceWriter(ontology_manager)


# ============================================================================
# rename_instance_ids
# ============================================================================

class TestRenameInstanceIds:

    def _subjects(self, graph, state, writer):
        return {str(s) for s in tr.rename_instance_ids(graph, state, writer.ns_manager).subjects()}

    def test_dashes_replaced_with_underscores(self, writer):
        g = Graph()
        g.add((DYN["_val_equipment"], RDF.type, DYN.SHPBCompression))
        subjects = self._subjects(g, _state(test_id="DYNML-A356-0001"), writer)
        assert str(DYN["DYNML_A356_0001"]) in subjects
        assert str(DYN["_val_equipment"]) not in subjects

    def test_placeholders_renamed(self, writer):
        g = Graph()
        ids = ("_val_equipment", "_val_alignment", "_val_trust_card", "_val_segmentation",
               "_val_incident_daq", "_val_transmitted_daq")
        for val_id in ids:
            g.add((DYN[val_id], RDF.type, DYN.X))
        subjects = self._subjects(g, _state(), writer)
        for new in ("T0001", "T0001_alignment", "T0001_trust_card", "T0001_segmentation",
                    "T0001_incident_daq", "T0001_transmitted_daq"):
            assert str(DYN[new]) in subjects
        assert not {str(DYN[v]) for v in ids} & subjects

    @pytest.mark.parametrize("elastic, renamed", [
        (False, ("incident", "transmitted", "reflected")),
        (True, ("incident", "transmitted")),
    ])
    def test_detection_placeholders(self, writer, elastic, renamed):
        g = Graph()
        for pulse in ("incident", "transmitted", "reflected"):
            g.add((DYN[f"_val_{pulse}_detection"], RDF.type, DYN.X))
        subjects = self._subjects(g, _state(is_elastic=elastic), writer)
        for pulse in renamed:
            assert str(DYN[f"T0001_{pulse}_detect"]) in subjects
        if elastic:
            assert str(DYN["_val_reflected_detection"]) in subjects

    def test_recorded_series_and_files_renamed(self, writer):
        state = _state(
            raw_series_uris={"time": str(DYN["_val_time"]), "incident": str(DYN["_val_incident"])},
            windowed_series_uris={"incident_windowed": str(DYN["_val_incident_windowed"])},
            processed_series_uris={"stress_1w": str(DYN["_val_stress_1w"])},
            processed_file_uri=str(DYN["_val_processed_csv"]),
        )
        g = Graph()
        for uri in (*state.raw_series_uris.values(), *state.windowed_series_uris.values(),
                    *state.processed_series_uris.values(), state.processed_file_uri,
                    str(DYN["_val_raw_csv"])):
            g.add((URIRef(uri), RDF.type, DYN.DataSeries))
        subjects = self._subjects(g, state, writer)
        for new in ("T0001_time", "T0001_incident", "T0001_incident_windowed", "T0001_stress_1w",
                    "T0001_processed_csv", "T0001_raw_csv"):
            assert str(DYN[new]) in subjects

    def test_bnodes_stay_blank_and_others_unchanged(self, writer):
        qv = BNode("qv")
        QUDT = Namespace("http://qudt.org/schema/qudt/")
        g = Graph()
        g.add((qv, QUDT.numericValue, Literal(12.5)))
        g.add((DYN["_val_equipment"], DYN.hasLength, qv))
        g.add((DYN.Other, RDF.type, DYN.Thing))
        out = tr.rename_instance_ids(g, _state(), writer.ns_manager)
        assert (DYN.T0001, DYN.hasLength, qv) in out
        assert (qv, QUDT.numericValue, Literal(12.5)) in out
        assert (DYN.Other, RDF.type, DYN.Thing) in out

    def test_computed_qv_activity_follows_the_test(self, writer, ontology_manager):
        from dynamat.gui.parsers import rdf_core

        ns = writer.ns_manager
        placeholder = rdf_core.create_instance_uri("_val_equipment", ns)
        g = Graph()
        rdf_core.add_value_to_graph(
            g, placeholder, f"{DYN_NS}hasPulseDuration",
            {"value": 0.123, "unit": "unit:MilliSEC", "source": "Computed", "activity": str(placeholder)},
            ontology_manager.graph, ns)
        qv = next(g.objects(placeholder, DYN.hasPulseDuration))
        out = tr.rename_instance_ids(g, _state(test_id="DYNML-A356-0001"), ns)
        assert list(out.objects(qv, _PROV.wasGeneratedBy)) == [DYN.DYNML_A356_0001]
        assert list(out.objects(qv, _DCT.source)) == [_COMPUTED]


# ============================================================================
# Scope, specimen link
# ============================================================================

class TestValidationScope:
    def test_type_hints_out_of_scope(self):
        g = Graph()
        qv = BNode()
        g.add((DYN.T_0001, RDF.type, DYN.SHPBCompression))
        g.add((DYN.T_0001, DYN.hasStrikerVelocity, qv))
        g.add((qv, URIRef("http://qudt.org/schema/qudt/numericValue"), Literal(10.0)))
        g.add((DYN.StrainGauge_SG1, RDF.type, DYN.StrainGauge))
        scope = tr.validation_scope(g)
        assert str(DYN.T_0001) in scope and str(qv) in scope
        assert str(DYN.StrainGauge_SG1) not in scope


class TestGateTypeSource:
    """The gate's type stubs: the ontology graph plus the ``dyn:performedOn`` specimen's own record.

    Replaced a whole-tree parse into ``om.graph`` (2026-10-15): the
    specimen is the record's only data-tree reference, so its record alone
    is read, into a side graph; ``om.graph`` is never written.
    """

    _SPECIMEN_ID = "DYNML-X-0001"
    _SPECIMEN = DYN["DYNML_X_0001"]

    def _record(self, folder, text=None):
        path = folder / f"{self._SPECIMEN_ID}_specimen.ttl"
        if text is not None:
            path.write_text(text, encoding="utf-8")
            return path
        g = Graph()
        g.add((self._SPECIMEN, RDF.type, DYN.Specimen))
        g.add((self._SPECIMEN, DYN.hasSpecimenID, Literal(self._SPECIMEN_ID)))
        g.add((DYN.DYNML_X_0002, RDF.type, DYN.Specimen))      # another node: not read
        g.serialize(destination=str(path), format="turtle")
        return path

    def _final(self):
        final = Graph()
        final.add((DYN.T_0001, RDF.type, DYN.SHPBCompression))
        final.add((DYN.T_0001, DYN.performedOn, self._SPECIMEN))
        return final

    def test_types_the_specimen_from_its_record_only(self, ontology_manager, tmp_path):
        from dynamat.ontology.input_contract import augment_with_external_types

        self._record(tmp_path)
        before = len(ontology_manager.graph)
        source = tr._gate_type_source(self._final(), _state(specimen_id=self._SPECIMEN_ID),
                                      ontology_manager, tmp_path)
        assert set(source.objects(self._SPECIMEN, RDF.type)) == {DYN.Specimen}
        assert not set(source.objects(DYN.DYNML_X_0002, RDF.type))
        augmented = augment_with_external_types(self._final(), source)
        assert (self._SPECIMEN, RDF.type, DYN.Specimen) in augmented
        assert len(ontology_manager.graph) == before

    @pytest.mark.parametrize("text", [None, "this is @@ not turtle"], ids=["missing", "unreadable"])
    def test_no_readable_record_leaves_the_specimen_untyped(self, ontology_manager, tmp_path, text):
        if text is not None:
            self._record(tmp_path, text)
        source = tr._gate_type_source(self._final(), _state(specimen_id=self._SPECIMEN_ID),
                                      ontology_manager, tmp_path)
        assert not set(source.objects(self._SPECIMEN, RDF.type))

    def test_elastic_or_typed_reads_the_ontology_graph_alone(self, ontology_manager, tmp_path):
        self._record(tmp_path)
        elastic = tr._gate_type_source(self._final(), _state(is_elastic=True), ontology_manager, tmp_path)
        assert elastic is ontology_manager.graph
        final = Graph()
        final.add((DYN.T_0001, DYN.hasStrikerBar, DYN.StrikerBar_SC350_18in_0375in))
        catalog_only = tr._gate_type_source(final, _state(specimen_id=self._SPECIMEN_ID),
                                            ontology_manager, tmp_path)
        assert catalog_only is ontology_manager.graph


class TestLinkTestToSpecimen:
    def test_missing_specimen_ttl(self, writer, tmp_path, caplog):
        import logging

        with caplog.at_level(logging.WARNING):
            assert tr.link_test_to_specimen(tmp_path, "DYNML-A356-00001", None, "T0001", writer=writer) is False
        assert any("Specimen TTL not found" in r.message for r in caplog.records)

    def test_link_is_written_into_the_specimen_text(self, writer, tmp_path):
        text = (
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\r\n"
            "\r\n"
            "# kept\r\n"
            "dyn:DYNML_A356_00001 a dyn:Specimen ;\r\n"
            '    dyn:hasSpecimenID "DYNML-A356-00001" .\r\n'
        )
        specimen_ttl = tmp_path / "DYNML-A356-00001_specimen.ttl"
        specimen_ttl.write_bytes(text.encode("utf-8"))
        before = writer.ontology.disk_reload_count
        linked = tr.link_test_to_specimen(
            tmp_path, "DYNML-A356-00001", None, "DYNML_A356_00001_SHPBTest", writer=writer,
        )
        assert linked is True
        assert specimen_ttl.read_bytes().decode("utf-8") == text.replace(
            '    dyn:hasSpecimenID',
            "    dyn:hasSHPBCompressionTest dyn:DYNML_A356_00001_SHPBTest ;\r\n    dyn:hasSpecimenID",
        )
        assert writer.ontology.disk_reload_count == before + 1
        # A second link of the same test is a success that writes nothing.
        assert tr.link_test_to_specimen(
            tmp_path, "DYNML-A356-00001", None, "DYNML_A356_00001_SHPBTest", writer=writer,
        ) is True


# ============================================================================
# Measured pulse properties (finding H9)
# ============================================================================

class TestMeasuredPulseProperties:

    @staticmethod
    def _state(monkeypatch):
        import numpy as np

        import dynamat.mechanical.shpb.core.pulse_characteristics as pc

        monkeypatch.setattr(pc, "calculate_measured_wave_speed", lambda *_a, **_kw: (4950.0, 12.0))
        return _state(
            is_elastic=True, sampling_interval=0.1, has_metrics=lambda: True,
            get_metric=lambda name: SimpleNamespace(skipped=False, context={"rise_time_s": 12.5e-6}),
            equipment_properties={"incident_gauge": {"distance_from_specimen": 900.0},
                                  "transmission_gauge": {"distance_from_specimen": 900.0}},
            segmented_pulses={"incident": np.zeros(64), "transmitted": np.zeros(64)},
            segment_raw_starts={"incident": 0, "transmitted": 100},
        )

    def test_stamped(self, writer, ontology_manager, monkeypatch):
        test = DYN.T_0001
        final = Graph()
        tr.add_measured_pulse_properties(final, test, self._state(monkeypatch),
                                         ontology_manager=ontology_manager, ns_manager=writer.ns_manager)
        for local in ("hasPulseRiseTime", "hasMeasuredWaveSpeed"):
            nodes = list(final.objects(test, DYN[local]))
            assert len(nodes) == 1, local
            assert list(final.objects(nodes[0], _PROV.wasGeneratedBy)) == [test]
            assert list(final.objects(nodes[0], _DCT.source)) == [_COMPUTED]

    @staticmethod
    def _gauge_state(monkeypatch, inc_unc, trs_unc, seen):
        import numpy as np

        import dynamat.mechanical.shpb.core.pulse_characteristics as pc

        def fake(*_a, **kw):
            seen.update(kw)
            return 4950.0, 12.0

        monkeypatch.setattr(pc, "calculate_measured_wave_speed", fake)
        unc = lambda u: {} if u is None else {"distance_unc": u}
        return _state(
            is_elastic=True, sampling_interval=0.1, has_metrics=lambda: False,
            equipment_properties={
                "incident_gauge": {"distance_from_specimen": 1165.0, "uncertainties": unc(inc_unc)},
                "transmission_gauge": {"distance_from_specimen": 813.0, "uncertainties": unc(trs_unc)}},
            segmented_pulses={"incident": np.zeros(64), "transmitted": np.zeros(64)},
            segment_raw_starts={"incident": 0, "transmitted": 100},
        )

    def test_distance_uncertainties_from_the_gauges(self, writer, ontology_manager, monkeypatch):
        """Each gauge's catalog distance uncertainty (mm) reaches the
        measurement in metres, and the speed keeps its uncertainty."""
        seen = {}
        final = Graph()
        tr.add_measured_pulse_properties(final, DYN.T_0001, self._gauge_state(monkeypatch, 3.175, 2.54, seen),
                                         ontology_manager=ontology_manager, ns_manager=writer.ns_manager)
        assert seen["d_incident_unc"] == pytest.approx(3.175e-3)
        assert seen["d_transmitted_unc"] == pytest.approx(2.54e-3)
        node = next(final.objects(DYN.T_0001, DYN.hasMeasuredWaveSpeed))
        assert float(final.value(node, URIRef("http://qudt.org/schema/qudt/standardUncertainty"))) == 12.0

    @pytest.mark.parametrize("inc_unc, trs_unc", [(None, 2.54), (3.175, None)], ids=["incident", "transmitted"])
    def test_a_gauge_without_one_leaves_the_speed_unquantified(self, writer, ontology_manager, monkeypatch,
                                                                inc_unc, trs_unc):
        """No fallback (ruled 2026-10-28): the speed is stored without an
        uncertainty, which keeps the test out of the wave-speed consensus."""
        final = Graph()
        tr.add_measured_pulse_properties(final, DYN.T_0001, self._gauge_state(monkeypatch, inc_unc, trs_unc, {}),
                                         ontology_manager=ontology_manager, ns_manager=writer.ns_manager)
        node = next(final.objects(DYN.T_0001, DYN.hasMeasuredWaveSpeed))
        assert float(final.value(node, URIRef("http://qudt.org/schema/qudt/numericValue"))) == 4950.0
        assert final.value(node, URIRef("http://qudt.org/schema/qudt/standardUncertainty")) is None

    def test_replaces_a_prior_value(self, writer, ontology_manager, monkeypatch):
        test = DYN.T_0001
        final = Graph()
        stale = BNode()
        final.add((test, DYN.hasMeasuredWaveSpeed, stale))
        tr.add_measured_pulse_properties(final, test, self._state(monkeypatch),
                                         ontology_manager=ontology_manager, ns_manager=writer.ns_manager)
        speeds = list(final.objects(test, DYN.hasMeasuredWaveSpeed))
        assert len(speeds) == 1 and speeds[0] != stale

    def test_stamped_qvs_pass_the_gate(self, writer, ontology_manager, monkeypatch):
        from dynamat.gui.parsers import rdf_core

        test = DYN.T_0001
        final = Graph()
        tr.add_measured_pulse_properties(final, test, self._state(monkeypatch),
                                         ontology_manager=ontology_manager, ns_manager=writer.ns_manager)
        stamped = set(final.subjects(_DCT.source, _COMPUTED))
        control = BNode()
        final.add((control, RDF.type, URIRef("http://qudt.org/schema/qudt/QuantityValue")))
        final.add((test, DYN.hasPulseLength, control))
        final.add((test, RDF.type, DYN.SHPBCompression))
        result = rdf_core.validate_graph(final, ontology_manager)
        issues = result.get_all_issues()
        assert any(i.focus_node == str(control) for i in result.violations)
        assert not [i for i in issues if i.focus_node in {str(n) for n in stamped}]


# ============================================================================
# Stamps
# ============================================================================

class TestApplyTestStamps:
    USER = DYN_NS + "User_Active"

    def _stored(self, tmp_path, date="2020-01-02T03:04:05", datatype=XSD.dateTime):
        g = Graph()
        g.add((DYN.T0001, DYN.hasCreatedBy, DYN.User_Old))
        g.add((DYN.T0001, DYN.hasCreatedDate, Literal(date, datatype=datatype)))
        path = tmp_path / "T0001.ttl"
        g.serialize(destination=str(path), format="turtle")
        return path

    def _stamps(self, g):
        return {p: {str(o) for o in g.objects(DYN.T0001, DYN[p])}
                for p in ("hasUser", "hasCreatedBy", "hasCreatedDate", "hasModifiedBy",
                          "hasModifiedDate", "hasAppVersion")}

    def test_new(self, tmp_path):
        g = Graph()
        g.add((DYN.T0001, DYN.hasUser, DYN.Someone))
        tr.apply_test_stamps(g, DYN.T0001, self.USER, is_new=True, target_ttl=self._stored(tmp_path))
        s = self._stamps(g)
        assert s["hasUser"] == {self.USER} and s["hasCreatedBy"] == {self.USER}
        assert len(s["hasCreatedDate"]) == 1 and "2020-01-02T03:04:05" not in s["hasCreatedDate"]
        assert not s["hasModifiedBy"] and s["hasAppVersion"]

    def test_edit_keeps_stored_creation(self, tmp_path):
        g = Graph()
        tr.apply_test_stamps(g, DYN.T0001, self.USER, is_new=False, target_ttl=self._stored(tmp_path))
        s = self._stamps(g)
        assert s["hasCreatedBy"] == {DYN_NS + "User_Old"}
        assert s["hasCreatedDate"] == {"2020-01-02T03:04:05"}
        assert s["hasModifiedBy"] == {self.USER} and len(s["hasModifiedDate"]) == 1

    def test_stored_date_stays_a_date(self, tmp_path):
        g = Graph()
        path = self._stored(tmp_path, date="2020-01-02", datatype=XSD.date)
        tr.apply_test_stamps(g, DYN.T0001, self.USER, is_new=False, target_ttl=path)
        (created,) = g.objects(DYN.T0001, DYN.hasCreatedDate)
        assert created.datatype == XSD.date

    def test_unreadable_stored_ttl(self, tmp_path):
        path = tmp_path / "T0001.ttl"
        path.write_text("not turtle @@", encoding="utf-8")
        g = Graph()
        tr.apply_test_stamps(g, DYN.T0001, self.USER, is_new=False, target_ttl=path)
        s = self._stamps(g)
        assert s["hasCreatedBy"] == {self.USER} and s["hasModifiedBy"] == {self.USER}


# ============================================================================
# Page graphs
# ============================================================================

class TestPageGraphs:
    def test_export_links_the_raw_csv_under_the_series_prefix(self, writer):
        state = _state(raw_series_uris={"time": str(DYN["_val_time"])})
        g = tr.export_graph(state, writer=writer, export_data={}, page_keys={"raw_data"})
        assert (DYN["_val_equipment"], DYN.hasAnalysisFile, DYN["_val_raw_csv"]) in g

    def test_detection_fills_applied_to_series(self, writer):
        state = _state(
            raw_series_uris={"incident": str(DYN.T0001_incident)},
            detection_form_data={"reflected": {f"{DYN_NS}hasStartIndex": 5, f"{DYN_NS}hasEndIndex": 9}},
        )
        g = tr.detection_graph(state, writer=writer)
        assert (DYN["_val_reflected_detection"], DYN.appliedToSeries, DYN.T0001_incident) in g


# ============================================================================
# record_setup
# ============================================================================

class TestRecordSetup:
    def test_specimen_test_id(self):
        assert specimen_test_id("DYNML-SS316-0040") == "DYNML_SS316_0040_SHPBTest"

    def test_next_elastic_test_id(self, tmp_path):
        assert next_elastic_test_id("20261013", tmp_path) == "ELASTIC_SHPB_20261013_0001"
        (tmp_path / "ELASTIC_SHPB_20261013_0004").mkdir()
        (tmp_path / "ELASTIC_SHPB_20261013_junk").mkdir()
        assert next_elastic_test_id("20261013", tmp_path) == "ELASTIC_SHPB_20261013_0005"

    def test_stamp_computed_pulse_values(self):
        form = {f"{DYN_NS}{p}": {"value": 1.0} for p in COMPUTED_PULSE_PROPERTIES}
        form[f"{DYN_NS}hasStrikerVelocity"] = {"value": 20.0}
        stamp_computed_pulse_values(form, DYN_NS + "_val_equipment")
        for p in COMPUTED_PULSE_PROPERTIES:
            assert form[f"{DYN_NS}{p}"]["source"] == "Computed"
            assert form[f"{DYN_NS}{p}"]["activity"] == DYN_NS + "_val_equipment"
        assert "source" not in form[f"{DYN_NS}hasStrikerVelocity"]

    def test_pulse_characteristics_without_a_sampling_interval(self, ontology_manager):
        """The headless setup stage has no raw data yet: everything but ``pulse_points``."""
        from dynamat.mechanical.shpb.io.record_setup import compute_pulse_characteristics

        equipment = {"striker_bar": {"length": 457.2, "length_unc": 0.5},
                     "incident_bar": {"wave_speed": 4953.3, "density": 8.0825}}
        form = {f"{DYN_NS}hasStrikerVelocity": {"value": 20.0, "uncertainty": 0.1}}
        with_dt = compute_pulse_characteristics(equipment, form, 0.0125, ontology_manager)
        without = compute_pulse_characteristics(equipment, form, None, ontology_manager)
        assert with_dt["pulse_points"] == int(with_dt["pulse_duration"] * 1e-3 / 12.5e-9)
        assert "pulse_points" not in without
        assert {k: v for k, v in with_dt.items() if k != "pulse_points"} == without
        assert without["pulse_strain_amplitude_unc"] > 0

    def test_pulse_characteristics_without_a_striker_velocity(self, ontology_manager):
        """An elastic shot with no recorded velocity (2026-10-06 shot 122): all but the amplitudes."""
        from dynamat.mechanical.shpb.io.record_setup import compute_pulse_characteristics

        equipment = {"striker_bar": {"length": 457.2, "length_unc": 0.5},
                     "incident_bar": {"wave_speed": 4953.3, "density": 8.0825}}
        form = {f"{DYN_NS}hasStrikerVelocity": {"value": 20.0, "uncertainty": 0.1}}
        full = compute_pulse_characteristics(equipment, form, 0.0125, ontology_manager)
        bare = compute_pulse_characteristics(equipment, {}, 0.0125, ontology_manager)
        amplitudes = {"pulse_strain_amplitude", "pulse_stress_amplitude",
                      "pulse_strain_amplitude_unc", "pulse_stress_amplitude_unc"}
        assert not amplitudes & set(bare)
        assert bare == {k: v for k, v in full.items() if k not in amplitudes}
        assert bare["pulse_points"] > 0
