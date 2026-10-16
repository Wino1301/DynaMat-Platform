"""
Tests for :mod:`dynamat.ontology.query.form_defaults`.

Pins the ontology as the source of the SHPB defaults the Qt pages used
to hard-code: the DAQ channel defaults (10 V / 16 bit / -300 mV, typed
as the widgets read them back) and the reflected pulse's tensile
polarity, a per-link override on ``dyn:hasReflectedDetectionParams``.

Ontology Terms
--------------
- ``gui:hasDefaultValue`` on ``dyn:hasADCFullScale`` / ``dyn:hasADCBits``
  / ``dyn:hasTriggerThreshold`` and on ``dyn:hasReflectedDetectionParams``
- ``dyn:hasDetectionPolarity`` -- ``dyn:CompressivePolarity`` (class) vs
  ``dyn:TensilePolarity`` (reflected link)
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from rdflib import BNode, Graph, Literal, URIRef

from dynamat.ontology.query.form_defaults import (
    class_defaults,
    link_defaults,
    sub_record_defaults,
    typed_default,
)

DYN = "https://dynamat.utep.edu/ontology#"
GUI_DEFAULT = URIRef("https://dynamat.utep.edu/ontology/gui#hasDefaultValue")


class TestShippedDefaults:
    """The defaults the SHPB pages and the headless service read."""

    def test_daq_defaults_typed_for_their_widgets(self, ontology_manager):
        defaults = class_defaults(ontology_manager, DYN + "DAQChannelConfig")

        full_scale = defaults[DYN + "hasADCFullScale"]
        assert full_scale["value"] == pytest.approx(10.0)
        assert full_scale["unit"].endswith("V") and "Milli" not in full_scale["unit"]
        assert full_scale["pattern"] == "quantity_value"
        assert defaults[DYN + "hasADCBits"] == 16
        trigger = defaults[DYN + "hasTriggerThreshold"]
        assert trigger["value"] == pytest.approx(-300.0)
        assert trigger["unit"].endswith("MilliV")

    def test_reflected_link_overrides_polarity(self, ontology_manager):
        overrides = link_defaults(ontology_manager.graph, DYN + "hasReflectedDetectionParams")
        assert overrides == {DYN + "hasDetectionPolarity": DYN + "TensilePolarity"}

    @pytest.mark.parametrize("link", ["hasIncidentDetectionParams", "hasTransmittedDetectionParams"])
    def test_other_links_keep_the_class_default(self, ontology_manager, link):
        assert link_defaults(ontology_manager.graph, DYN + link) == {}
        defaults = sub_record_defaults(ontology_manager, DYN + "PulseDetectionParams", DYN + link)
        assert defaults[DYN + "hasDetectionPolarity"] == DYN + "CompressivePolarity"

    def test_reflected_sub_record_is_tensile(self, ontology_manager):
        defaults = sub_record_defaults(
            ontology_manager, DYN + "PulseDetectionParams", DYN + "hasReflectedDetectionParams",
        )
        assert defaults[DYN + "hasDetectionPolarity"] == DYN + "TensilePolarity"
        assert defaults[DYN + "hasKTrials"] == "6000,4000,2000"   # class defaults kept

    def test_alignment_seed_is_not_a_form_field(self, ontology_manager):
        """The search seed left the alignment form (2026-10-16): the first seed is a code default."""
        from dynamat.mechanical.shpb.core.pulse_alignment import DEFAULT_SEARCH_SEED

        defaults = class_defaults(ontology_manager, DYN + "AlignmentParams")
        assert DYN + "hasAlignmentSeed" not in defaults
        assert not any(k.endswith(("SearchMin", "SearchMax", "ShiftValue")) for k in defaults)
        assert DEFAULT_SEARCH_SEED == 1

    def test_operator_criterion_weights_default_off(self, ontology_manager):
        # S2: the shape terms stay off (linearity would tie the shifts to t = 0).
        defaults = class_defaults(ontology_manager, DYN + "AlignmentParams")
        assert defaults[DYN + "hasRampMatchWeight"] == 0.0
        assert defaults[DYN + "hasInitialLinearityWeight"] == 0.0

    def test_alignment_weight_defaults_are_the_aligner_defaults(self, ontology_manager):
        # 2026-10-15: toe and timing decide, the four equilibrium terms break ties.
        from dynamat.mechanical.shpb.core.pulse_alignment import DEFAULT_WEIGHTS
        from dynamat.mechanical.shpb.pipeline import WEIGHT_PROPERTIES

        defaults = class_defaults(ontology_manager, DYN + "AlignmentParams")
        assert {k: defaults[DYN + prop] for k, prop in WEIGHT_PROPERTIES.items()} == DEFAULT_WEIGHTS


class TestTypedDefault:
    """``typed_default`` follows the widget family."""

    @staticmethod
    def _meta(**kw):
        base = dict(compatible_units=None, data_type="string", range_class=None,
                    is_functional=True, is_read_only=False, suggested_widget_type="line_edit",
                    default_unit=None, quantity_kind=None, is_bounds=False)
        base.update(kw)
        return SimpleNamespace(**base)

    def test_integer_from_text(self):
        assert typed_default(self._meta(data_type="integer", suggested_widget_type="spinbox"), "16") == 16

    def test_double_from_literal(self):
        meta = self._meta(data_type="double", suggested_widget_type="double_spinbox")
        assert typed_default(meta, Literal(0.08)) == pytest.approx(0.08)

    def test_measurement_is_a_quantity_value_dict(self):
        meta = self._meta(data_type="double", compatible_units=["x"], default_unit="unit:V")
        assert typed_default(meta, "10") == {
            "value": 10.0, "unit": "unit:V", "quantity_kind": None, "pattern": "quantity_value",
        }

    def test_bad_number_raises(self):
        with pytest.raises(ValueError):
            typed_default(self._meta(data_type="integer", suggested_widget_type="spinbox"), "abc")

    def test_none_stays_none(self):
        assert typed_default(self._meta(), None) is None


class TestLinkDefaults:
    def test_literal_and_iri_overrides(self):
        g = Graph()
        node = BNode()
        link = URIRef(DYN + "hasX")
        g.add((link, GUI_DEFAULT, node))
        g.add((node, URIRef(DYN + "hasA"), URIRef(DYN + "Ind")))
        g.add((node, URIRef(DYN + "hasB"), Literal(3)))
        assert link_defaults(g, DYN + "hasX") == {DYN + "hasA": DYN + "Ind", DYN + "hasB": 3}

    def test_literal_default_on_a_link_is_not_an_override(self):
        g = Graph()
        g.add((URIRef(DYN + "hasX"), GUI_DEFAULT, Literal(5)))
        assert link_defaults(g, DYN + "hasX") == {}
