"""Tests for dynamat.models.calibration.io.ensemble_writer.

``EnsembleTTLWriter`` is the ensemble-level sibling of
``CalibrationTTLWriter``.  It inherits all the per-seed plumbing
(``_uri``, ``_jc_param_qv``, ``_write_calibration_config``,
``_write_applicability_condition``, ``_write_dqv_measurement``,
``_write_analysis_files``) and adds the two ensemble-only writers
plus the ``dyn:hasEnsembleIQR`` triple on each JC parameter QV
BNode.

Validates that:
- ``EnsembleTTLWriter`` subclasses ``CalibrationTTLWriter`` (so it
  inherits ``__init__``, ``_uri``, ``_jc_param_qv``, etc.).
- ``write_ensemble_activity`` emits the documented
  ``EnsembleCalibrationActivity`` type triples + ``hasEnsembleSize``
  + ``prov:wasInformedBy`` per seed activity + ``prov:generated``
  on the ensemble card + ``prov:wasInformedBy`` per test URI.
- ``write_ensemble_parameter_card`` emits the documented
  ``EnsembleParameterCard`` type triples + ``forMaterial`` +
  ``isActive`` + ``prov:wasGeneratedBy`` + ``prov:hadMember`` for
  each seed card.
- Each JC parameter QV BNode on the ensemble card carries BOTH
  ``qudt:standardUncertainty`` (from the median seed) AND
  ``dyn:hasEnsembleIQR`` (across-seed inter-quartile range).
- NaN IQR values are filtered (mirrors the NaN-uncertainty filter
  in the parent's ``_jc_param_qv``).
- Both writers return the same ``path`` argument they were given.
- Both writers auto-populate ``prov:startedAtTime`` when absent
  (SHACL requirement).
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from rdflib import OWL, RDF, XSD, Graph, Literal, URIRef

from dynamat.models.calibration.io.ensemble_writer import EnsembleTTLWriter
from dynamat.models.calibration.io.ttl_writer import (
    JC_PARAM_MAP,
    CalibrationTTLWriter,
)


# ============================================================================
# Inheritance contract
# ============================================================================

class TestInheritance:

    def test_subclasses_calibration_ttl_writer(self):
        # Documented: "Inherits from CalibrationTTLWriter".
        assert issubclass(EnsembleTTLWriter, CalibrationTTLWriter)

    def test_constructor_identical_to_parent(self, ontology_manager):
        # Same construction shape as parent (requires OntologyManager).
        w = EnsembleTTLWriter(ontology_manager)
        assert w.om is ontology_manager
        assert w._ns is ontology_manager.namespace_manager

    def test_requires_ontology_manager(self):
        with pytest.raises(ValueError):
            EnsembleTTLWriter(None)


# Every calibration activity and card names its creator; the writer
# raises without one (review finding H8). ``dyn:User_Test`` is a
# placeholder URI: these tests read the TTL back, they do not validate it.
_CREATOR = "dyn:User_Test"


@pytest.fixture
def writer(ontology_manager):
    return EnsembleTTLWriter(ontology_manager)


# ============================================================================
# write_ensemble_activity
# ============================================================================

class TestWriteEnsembleActivity:

    def test_used_files(self, writer, tmp_path):
        from dynamat.ontology.payload_checksum import read_used_files

        files = {
            "https://dynamat.utep.edu/ontology#DYNML_A356_0001_SHPBTest_processed_csv": "a" * 64}
        out = tmp_path / "act.ttl"
        writer.write_ensemble_activity({"created_by": _CREATOR, "activity_id": "EnsembleAct_Files",
                                        "ensemble_size": 3, "used_files": files}, out)
        assert read_used_files(Graph().parse(out, format="turtle"), writer._ns.DYN["EnsembleAct_Files"]) == files

    @pytest.mark.parametrize("cards", [[], [""], ["Card_1"], ["Card_1", "Card_2"]])
    def test_bounds_links(self, writer, tmp_path, cards):
        # One card per distinct member card; a run without one states none.
        out = tmp_path / "act.ttl"
        writer.write_ensemble_activity(
            {"created_by": _CREATOR, "activity_id": "EnsembleAct_Bounds", "ensemble_size": 3,
             "bounds_uris": [c and f"dyn:{c}" for c in cards]}, out)
        DYN = writer._ns.DYN
        linked = set(Graph().parse(out, format="turtle").objects(
            DYN["EnsembleAct_Bounds"], DYN.usedJCBounds))
        assert linked == {DYN[c] for c in cards if c}

    def test_bounds_checksums(self, writer, tmp_path):
        # A merge names each members' card; only those with one agreed
        # checksum carry it.
        from dynamat.ontology.payload_checksum import read_used_values

        DYN = writer._ns.DYN
        out = tmp_path / "act.ttl"
        writer.write_ensemble_activity(
            {"created_by": _CREATOR, "activity_id": "EnsembleAct_Sums", "ensemble_size": 3,
             "bounds_uris": ["dyn:Card_1", "dyn:Card_2"],
             "bounds_digests": {str(DYN["Card_1"]): "ef" * 32}}, out)
        g = Graph().parse(out, format="turtle")
        act = DYN["EnsembleAct_Sums"]
        assert set(g.objects(act, DYN.usedJCBounds)) == {DYN["Card_1"], DYN["Card_2"]}
        assert read_used_values(g, act) == {str(DYN["Card_1"]): "ef" * 32}

    def test_bounds_link_is_the_models(self, writer, tmp_path):
        from dynamat.models.constitutive import get_model

        out = tmp_path / "act.ttl"
        writer.write_ensemble_activity(
            {"created_by": _CREATOR, "activity_id": "EnsembleAct_ZA", "ensemble_size": 3,
             "model": get_model("zerilli_armstrong_fcc"), "bounds_uris": ["dyn:Card_1"]}, out)
        DYN = writer._ns.DYN
        graph = Graph().parse(out, format="turtle")
        assert (DYN["EnsembleAct_ZA"], DYN.usedZABounds, DYN["Card_1"]) in graph
        assert not list(graph.subject_objects(DYN.usedJCBounds))

    def test_returns_same_path(self, writer, tmp_path):
        out = tmp_path / "ensemble_activity.ttl"
        data = {"created_by": _CREATOR,
            "activity_id": "EnsembleAct_1",
            "ensemble_size": 5,
            "timestamp": "2026-05-19T00:00:00",
        }
        result = writer.write_ensemble_activity(data, out)
        assert result is out
        assert out.exists()

    def test_activity_is_typed(self, writer, tmp_path):
        out = tmp_path / "act.ttl"
        data = {"created_by": _CREATOR, "activity_id": "EnsembleAct_2", "ensemble_size": 5}
        writer.write_ensemble_activity(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        act = DYN["EnsembleAct_2"]
        assert (act, RDF.type, DYN.EnsembleCalibrationActivity) in g
        assert (act, RDF.type, OWL.NamedIndividual) in g

    def test_ensemble_size_emitted(self, writer, tmp_path):
        out = tmp_path / "act.ttl"
        data = {"created_by": _CREATOR, "activity_id": "EnsembleAct_3", "ensemble_size": 7}
        writer.write_ensemble_activity(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        size = list(g.objects(DYN["EnsembleAct_3"], DYN.hasEnsembleSize))[0]
        assert int(size) == 7

    def test_was_informed_by_per_seed_activity(self, writer, tmp_path):
        out = tmp_path / "act.ttl"
        data = {"created_by": _CREATOR,
            "activity_id": "EnsembleAct_4",
            "ensemble_size": 3,
            "seed_activity_uris": [
                "dyn:Seed_Act_0",
                "dyn:Seed_Act_1",
                "dyn:Seed_Act_2",
            ],
        }
        writer.write_ensemble_activity(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        PROV = writer._ns.PROV
        informed = list(g.objects(DYN["EnsembleAct_4"], PROV.wasInformedBy))
        assert len(informed) == 3

    def test_generated_card_link_emitted(self, writer, tmp_path):
        out = tmp_path / "act.ttl"
        data = {"created_by": _CREATOR,
            "activity_id": "EnsembleAct_5",
            "ensemble_size": 3,
            "card_uri": "dyn:EnsembleCard_A356",
        }
        writer.write_ensemble_activity(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        PROV = writer._ns.PROV
        gen = list(g.objects(DYN["EnsembleAct_5"], PROV.generated))[0]
        assert str(gen).endswith("EnsembleCard_A356")

    def test_test_uris_emit_as_informed_by(self, writer, tmp_path):
        out = tmp_path / "act.ttl"
        data = {"created_by": _CREATOR,
            "activity_id": "EnsembleAct_6",
            "ensemble_size": 3,
            "test_uris": ["dyn:T1", "dyn:T2"],
        }
        writer.write_ensemble_activity(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        PROV = writer._ns.PROV
        act = DYN["EnsembleAct_6"]
        assert set(g.objects(act, PROV.wasInformedBy)) == {DYN.T1, DYN.T2}
        assert list(g.objects(act, PROV.used)) == []

    def test_start_time_required_auto_populated(self, writer, tmp_path):
        # SHACL requires prov:startedAtTime; auto-supplied when absent.
        out = tmp_path / "act.ttl"
        data = {"created_by": _CREATOR, "activity_id": "EnsembleAct_7", "ensemble_size": 3}
        writer.write_ensemble_activity(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        PROV = writer._ns.PROV
        starts = list(g.objects(DYN["EnsembleAct_7"], PROV.startedAtTime))
        assert len(starts) == 1

    def test_end_time_emitted_when_supplied(self, writer, tmp_path):
        out = tmp_path / "act.ttl"
        data = {"created_by": _CREATOR,
            "activity_id": "EnsembleAct_8",
            "ensemble_size": 3,
            "timestamp": "2026-05-19T00:00:00",
            "end_timestamp": "2026-05-19T02:00:00",
        }
        writer.write_ensemble_activity(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        PROV = writer._ns.PROV
        ends = list(g.objects(DYN["EnsembleAct_8"], PROV.endedAtTime))[0]
        assert str(ends) == "2026-05-19T02:00:00"

    def test_calibration_config_emitted_when_supplied(self, writer, tmp_path):
        # Documented: parent helper reused for calibration config block.
        out = tmp_path / "act.ttl"
        data = {"created_by": _CREATOR,
            "activity_id": "EnsembleAct_9",
            "ensemble_size": 3,
            "config": {
                "quality_measurement_criteria": {
                    "dyn:Metric_CCC": (">=", 0.93),
                },
            },
        }
        writer.write_ensemble_activity(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        cfg_bnodes = list(g.objects(
            DYN["EnsembleAct_9"], DYN.hasCalibrationConfig
        ))
        assert len(cfg_bnodes) == 1


# ============================================================================
# write_ensemble_parameter_card
# ============================================================================

class TestWriteEnsembleParameterCard:

    def test_card_carries_the_checksum_of_its_values(self, writer, tmp_path):
        from dynamat.ontology.card_digest import card_value_digest
        from dynamat.ontology.payload_checksum import VALUE_DIGEST, read_checksums

        out = tmp_path / "card.ttl"
        writer.write_ensemble_parameter_card(
            {"created_by": _CREATOR, "card_id": "EnsembleCard_Sum", "ensemble_size": 3,
             "material_uri": "dyn:A356",
             "jc_params": {"A": 250.0, "B": 100.0, "n": 0.3, "C": 0.014, "m": 1.0}}, out)
        g = Graph().parse(out, format="turtle")
        card = writer._ns.DYN["EnsembleCard_Sum"]
        assert read_checksums(g, card, VALUE_DIGEST) == {card_value_digest(g, card)}

    def test_parent_checksum_qualifies_the_derivation(self, writer, tmp_path):
        from dynamat.ontology.payload_checksum import read_derivations

        out = tmp_path / "card.ttl"
        writer.write_ensemble_parameter_card(
            {"created_by": _CREATOR, "card_id": "EnsembleCard_Fork", "ensemble_size": 3,
             "material_uri": "dyn:A356", "parent_card_uri": "dyn:Parent_Card",
             "parent_card_digest": "12" * 32}, out)
        g = Graph().parse(out, format="turtle")
        DYN = writer._ns.DYN
        assert read_derivations(g, DYN["EnsembleCard_Fork"]) == {str(DYN["Parent_Card"]): "12" * 32}

    def test_returns_same_path(self, writer, tmp_path):
        out = tmp_path / "ensemble_card.ttl"
        data = {"created_by": _CREATOR,
            "card_id": "EnsembleCard_1",
            "ensemble_size": 3,
            "material_uri": "dyn:A356",
        }
        result = writer.write_ensemble_parameter_card(data, out)
        assert result is out
        assert out.exists()

    def test_card_is_typed(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR, "card_id": "EnsembleCard_2", "ensemble_size": 3, "material_uri": "dyn:A356"}
        writer.write_ensemble_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        card = DYN["EnsembleCard_2"]
        assert (card, RDF.type, DYN.EnsembleParameterCard) in g
        assert (card, RDF.type, OWL.NamedIndividual) in g

    def test_for_material_link_emitted(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR, "card_id": "EnsembleCard_3", "ensemble_size": 3, "material_uri": "dyn:A356"}
        writer.write_ensemble_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        mat = list(g.objects(DYN["EnsembleCard_3"], DYN.forMaterial))[0]
        assert str(mat).endswith("A356")

    def test_is_active_defaults_to_true(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR, "card_id": "EnsembleCard_4", "ensemble_size": 3, "material_uri": "dyn:A356"}
        writer.write_ensemble_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        is_active = list(g.objects(DYN["EnsembleCard_4"], DYN.isActive))[0]
        assert bool(is_active) is True

    def test_prov_had_member_per_seed_card(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR,
            "card_id": "EnsembleCard_5",
            "ensemble_size": 2,
            "material_uri": "dyn:A356",
            "seed_card_uris": ["dyn:SeedCard_0", "dyn:SeedCard_1"],
        }
        writer.write_ensemble_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        PROV = writer._ns.PROV
        members = list(g.objects(DYN["EnsembleCard_5"], PROV.hadMember))
        assert len(members) == 2

    def test_jc_param_qv_carries_iqr(self, writer, tmp_path):
        # Documented: each JC parameter QV BNode carries
        # dyn:hasEnsembleIQR in addition to qudt:standardUncertainty.
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR,
            "card_id": "EnsembleCard_6",
            "ensemble_size": 3,
            "material_uri": "dyn:A356",
            "jc_params": {"A": 250.0, "B": 100.0, "n": 0.3, "C": 0.014, "m": 1.0},
            "standard_errors": {"A": 5.0, "B": 2.0, "n": 0.01, "C": 0.001, "m": 0.02},
            "ensemble_iqr": {"A": 8.0, "B": 3.0, "n": 0.02, "C": 0.002, "m": 0.05},
        }
        writer.write_ensemble_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        QUDT = writer._ns.QUDT
        card_uri = DYN["EnsembleCard_6"]
        for param_name, (ont_prop, _qk, _unit) in JC_PARAM_MAP.items():
            qvs = list(g.objects(card_uri, DYN[ont_prop]))
            assert len(qvs) == 1, f"Missing QV for {param_name}"
            qv = qvs[0]
            # Both triples must be present on the same BNode.
            unc = list(g.objects(qv, QUDT.standardUncertainty))
            iqr = list(g.objects(qv, DYN.hasEnsembleIQR))
            assert len(unc) == 1
            assert len(iqr) == 1

    def test_nan_iqr_is_filtered(self, writer, tmp_path):
        # NaN IQR would serialise as the literal "NaN"; the writer
        # mirrors the parent's NaN-uncertainty filter to drop it.
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR,
            "card_id": "EnsembleCard_7",
            "ensemble_size": 3,
            "material_uri": "dyn:A356",
            "jc_params": {"A": 250.0},
            "ensemble_iqr": {"A": math.nan},
        }
        writer.write_ensemble_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        card_uri = DYN["EnsembleCard_7"]
        qv = list(g.objects(card_uri, DYN.hasJCYieldStrength))[0]
        iqr = list(g.objects(qv, DYN.hasEnsembleIQR))
        assert iqr == []

    def test_missing_iqr_for_param_omits_triple(self, writer, tmp_path):
        # If ensemble_iqr dict lacks a key, no hasEnsembleIQR triple.
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR,
            "card_id": "EnsembleCard_8",
            "ensemble_size": 3,
            "material_uri": "dyn:A356",
            "jc_params": {"A": 250.0},
            "ensemble_iqr": {},
        }
        writer.write_ensemble_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        card_uri = DYN["EnsembleCard_8"]
        qv = list(g.objects(card_uri, DYN.hasJCYieldStrength))[0]
        iqr = list(g.objects(qv, DYN.hasEnsembleIQR))
        assert iqr == []

    def test_dqv_metrics_emitted(self, writer, tmp_path):
        # 3 ensemble DQV metrics: ParamSpread, SurfaceUncertainty,
        # AdequacyConcordance.
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR,
            "card_id": "EnsembleCard_9",
            "ensemble_size": 3,
            "material_uri": "dyn:A356",
            "dqv_metrics": [
                {"metric_uri": "dyn:ParamSpreadMetric", "value": 0.05},
                {"metric_uri": "dyn:SurfaceUncertaintyMetric", "value": 0.10},
                {"metric_uri": "dyn:AdequacyConcordanceMetric", "value": 0.95},
            ],
        }
        writer.write_ensemble_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        DQV = writer._ns.DQV
        card_uri = DYN["EnsembleCard_9"]
        measurements = list(g.objects(card_uri, DQV.hasQualityMeasurement))
        assert len(measurements) == 3

    def test_identifiability_flag_emitted_when_supplied(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR,
            "card_id": "EnsembleCard_10",
            "ensemble_size": 3,
            "material_uri": "dyn:A356",
            "identifiability_flag_m": "Medium",
        }
        writer.write_ensemble_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        card_uri = DYN["EnsembleCard_10"]
        flag = list(g.objects(card_uri, DYN.hasIdentifiabilityFlag_M))[0]
        assert str(flag) == "Medium"

    def test_was_generated_by_activity_link(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR,
            "card_id": "EnsembleCard_11",
            "ensemble_size": 3,
            "material_uri": "dyn:A356",
            "activity_uri": "dyn:EnsembleAct_X",
        }
        writer.write_ensemble_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        PROV = writer._ns.PROV
        card_uri = DYN["EnsembleCard_11"]
        act = list(g.objects(card_uri, PROV.wasGeneratedBy))[0]
        assert str(act).endswith("EnsembleAct_X")


class TestEnsembleModelDriven:
    """ZA ensemble runs serialise the ZA-sibling ensemble classes."""

    def test_za_ensemble_activity_typed(self, writer, tmp_path):
        from dynamat.models.constitutive import get_model

        out = tmp_path / "act.ttl"
        data = {"created_by": _CREATOR,
            "activity_id": "ZAEnsembleAct_1",
            "ensemble_size": 5,
            "model": get_model("zerilli_armstrong_fcc"),
        }
        writer.write_ensemble_activity(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        act = DYN["ZAEnsembleAct_1"]
        assert (act, RDF.type, DYN.ZAEnsembleCalibrationActivity) in g
        assert (act, RDF.type, DYN.EnsembleCalibrationActivity) not in g

    def test_za_ensemble_card_typed(self, writer, tmp_path):
        from dynamat.models.constitutive import get_model

        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR,
            "card_id": "ZAEnsembleCard_1",
            "ensemble_size": 3,
            "material_uri": "dyn:A356",
            "model": get_model("zerilli_armstrong_fcc"),
        }
        writer.write_ensemble_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        card = DYN["ZAEnsembleCard_1"]
        assert (card, RDF.type, DYN.ZAEnsembleParameterCard) in g
        assert (card, RDF.type, DYN.EnsembleParameterCard) not in g

    def test_default_model_is_johnson_cook(self, writer, tmp_path):
        out = tmp_path / "act.ttl"
        data = {"created_by": _CREATOR, "activity_id": "JCEnsembleAct_default", "ensemble_size": 4}
        writer.write_ensemble_activity(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        assert (DYN["JCEnsembleAct_default"], RDF.type,
                DYN.EnsembleCalibrationActivity) in g


# ============================================================================
# dyn:hasUncertaintySource
# ============================================================================

class TestEnsembleUncertaintySource:
    """The ensemble card names its own estimator, unconditionally.

    ``standard_errors`` on this writer IS the across-seed IQR -- a
    between-minima spread over optimiser restarts, not a within-minimum
    curvature.  It used to ship unlabelled, which was survivable only
    while the per-seed SE was orders of magnitude narrower and so
    obviously a different quantity.  Since the seeds went cluster-robust
    (2026-08-25) the two are within a factor of ~1.5 on SS316, and a
    reader can no longer tell them apart by magnitude.
    """

    def test_source_is_stamped(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR, "card_id": "EnsCard_Src", "ensemble_size": 3,
                "material_uri": "dyn:A356"}
        writer.write_ensemble_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        source = list(g.objects(DYN["EnsCard_Src"], DYN.hasUncertaintySource))
        assert [str(v) for v in source] == ["ensemble_iqr"]

    def test_caller_cannot_override_the_writer_policy(self, writer, tmp_path):
        """The policy belongs to the writer, not to the payload."""
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR, "card_id": "EnsCard_Override", "ensemble_size": 3,
                "material_uri": "dyn:A356",
                "uncertainty_source": "cluster_robust"}
        writer.write_ensemble_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        source = list(g.objects(DYN["EnsCard_Override"], DYN.hasUncertaintySource))
        assert [str(v) for v in source] == ["ensemble_iqr"]


class TestEnsembleOperator:
    """The ensemble activity names its operator; the card does not (H8)."""

    def test_activity_has_user_equal_to_creator(self, writer, tmp_path):
        out = tmp_path / "ens_act.ttl"
        writer.write_ensemble_activity(
            {"created_by": _CREATOR, "activity_id": "EnsOp_Act", "ensemble_size": 3},
            out,
        )
        g = Graph().parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        act = DYN["EnsOp_Act"]
        assert list(g.objects(act, DYN.hasUser)) == [DYN["User_Test"]]
        assert list(g.objects(act, DYN.hasCreatedBy)) == [DYN["User_Test"]]

    def test_card_has_no_user(self, writer, tmp_path):
        out = tmp_path / "ens_card.ttl"
        writer.write_ensemble_parameter_card(
            {"created_by": _CREATOR, "card_id": "EnsOp_Card", "ensemble_size": 3,
             "material_uri": "dyn:A356"},
            out,
        )
        g = Graph().parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        assert list(g.objects(DYN["EnsOp_Card"], DYN.hasUser)) == []
        assert len(list(g.objects(DYN["EnsOp_Card"], DYN.hasCreatedBy))) == 1

    def test_activity_without_creator_raises(self, writer, tmp_path):
        with pytest.raises(ValueError, match="created_by"):
            writer.write_ensemble_activity(
                {"activity_id": "EnsOp_NoUser", "ensemble_size": 3},
                tmp_path / "x.ttl",
            )
