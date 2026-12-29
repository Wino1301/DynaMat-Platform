"""Tests for dynamat.ontology.query.calibration_browse_queries.

Covers the P6b read-side model resolution: a parameter-card graph is
mapped to the constitutive model it was written with, so the browse query
(and the FEA resolver downstream) read the right parameter set.

Also covers the model-agnostic browse schema adopted 2026-08-10, where
the launcher table stopped carrying JC-specific parameter columns and
started carrying the six DQV fit metrics every card writes.

Validates that:
- ``resolve_card_model`` returns Johnson-Cook when the card carries the
  JC yield predicate (or no ZA predicate at all).
- A card carrying ``dyn:hasZAYieldStrength`` resolves to a Zerilli-Armstrong
  variant — FCC when ``dyn:hasZA_C6`` is absent, BCC when present (the
  card RDF class alone does not distinguish the variant).
- ``_read_dqv_metrics`` maps the six comparable ``dyn:*Metric`` URIs onto
  the browse-table keys and ignores the three ensemble-only metrics that
  share the DQV block (they have no single-seed counterpart).
- ``_model_label`` renders the short Model-column label, carrying the
  variant only when the registry key has one beyond the family.
- ``_unit_symbol`` resolves through the QUDT manager rather than any
  hard-coded unit string, and degrades to "" (em-dash at the widget)
  when the manager is absent or the unit is dimensionless.
- ``_read_reference_strain_rate`` reads the rate off any card class,
  including ``dyn:ZAEnsembleParameterCard`` -- the class whose omission
  from a downstream card-class list silently shipped FEA decks at the
  1.0 /s default.
- The summary carries the card's checksum and the ranges it applies over
  (``None`` when it states none).
"""

from __future__ import annotations

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from dynamat.gui.widgets.analysis.strength_model_calibration.widgets.calibration_browse_panel import (
    METRIC_COLUMNS,
)
from dynamat.models.constitutive import get_model
from dynamat.ontology.query.calibration_browse_queries import (
    _BROWSE_METRIC_MAP,
    _model_label,
    _read_dqv_metrics,
    _read_reference_strain_rate,
    _unit_symbol,
    resolve_card_model,
)

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
DQV = Namespace("http://www.w3.org/ns/dqv#")


def _card_with(predicates: list[str], card_type: str = "JCParameterCard") -> tuple[Graph, URIRef]:
    """Build a minimal card graph carrying a QV BNode under each predicate."""
    g = Graph()
    card = DYN["TestCard"]
    g.add((card, RDF.type, DYN[card_type]))
    for local in predicates:
        bnode = BNode()
        g.add((card, DYN[local], bnode))
        g.add((bnode, QUDT.numericValue, Literal(1.0, datatype=XSD.double)))
    return g, card


def _card_with_metrics(metrics: dict[str, float]) -> tuple[Graph, URIRef]:
    """Build a card graph carrying a DQV block of ``{metric local name: value}``."""
    g = Graph()
    card = DYN["TestCard"]
    g.add((card, RDF.type, DYN.JCParameterCard))
    for local, value in metrics.items():
        meas = BNode()
        g.add((card, DQV.hasQualityMeasurement, meas))
        g.add((meas, DQV.isMeasurementOf, DYN[local]))
        g.add((meas, DQV.value, Literal(value, datatype=XSD.double)))
    return g, card


class _StubUnit:
    def __init__(self, symbol):
        self.symbol = symbol


class _StubQUDT:
    """Minimal stand-in for ``QUDTManager.get_unit_by_uri``."""

    def __init__(self, table):
        self._table = table

    def get_unit_by_uri(self, uri):
        symbol = self._table.get(uri)
        return _StubUnit(symbol) if symbol is not None else None


class TestResolveCardModel:

    def test_jc_card_resolves_johnson_cook(self):
        g, card = _card_with(["hasJCYieldStrength", "hasHardeningConstant"])
        assert resolve_card_model(g, card).key == "johnson_cook"

    def test_no_param_predicates_defaults_johnson_cook(self):
        g, card = _card_with([])
        assert resolve_card_model(g, card).key == "johnson_cook"

    def test_za_card_without_c6_resolves_fcc(self):
        g, card = _card_with(
            ["hasZAYieldStrength", "hasZA_C2", "hasZA_C5", "hasZAHardeningExponent"],
            card_type="ZAParameterCard",
        )
        assert resolve_card_model(g, card).key == "zerilli_armstrong_fcc"

    def test_za_card_with_c6_resolves_bcc(self):
        g, card = _card_with(
            ["hasZAYieldStrength", "hasZA_C2", "hasZA_C5", "hasZA_C6",
             "hasZAHardeningExponent"],
            card_type="ZAParameterCard",
        )
        assert resolve_card_model(g, card).key == "zerilli_armstrong_bcc"

    def test_za_ensemble_card_detected_by_predicate_not_type(self):
        # An EnsembleParameterCard carrying ZA params still resolves to ZA
        # (detection is by predicate presence, not the card RDF class).
        g, card = _card_with(
            ["hasZAYieldStrength", "hasZA_C2", "hasZAHardeningExponent"],
            card_type="EnsembleParameterCard",
        )
        assert resolve_card_model(g, card).key == "zerilli_armstrong_fcc"


class TestReadReferenceStrainRate:
    """The rate must resolve off *any* card class, present or future.

    Regression cover for the ZA-ensemble defect: the FEA resolver carried
    its own list of card classes (JC / ZA / Ensemble) and had never heard
    of ``dyn:ZAEnsembleParameterCard``, so those cards resolved to ``None``
    and the deck fell back to ``epso = 1.0``. MAT_065 feeds
    ``ln(edot/e0)`` into the thermal exponent, so that default silently
    rescaled the flow stress. This reader is class-agnostic by design.
    """

    def _card(self, card_type: str, rate: float | None = 1700.0):
        g = Graph()
        card = DYN["TestCard"]
        g.add((card, RDF.type, DYN[card_type]))
        if rate is not None:
            qv = BNode()
            g.add((card, DYN.hasReferenceStrainRate, qv))
            g.add((qv, QUDT.numericValue, Literal(rate, datatype=XSD.double)))
        return g, card

    @pytest.mark.parametrize("card_type", [
        "JCParameterCard",
        "ZAParameterCard",
        "EnsembleParameterCard",
        "ZAEnsembleParameterCard",
        "SomeCardClassInventedNextYear",
    ])
    def test_rate_resolves_for_every_card_class(self, card_type):
        g, card = self._card(card_type)
        assert _read_reference_strain_rate(g, card) == pytest.approx(1700.0)

    def test_absent_rate_returns_none(self):
        g, card = self._card("ZAEnsembleParameterCard", rate=None)
        assert _read_reference_strain_rate(g, card) is None


class TestReadDQVMetrics:

    def test_reads_all_six_comparable_metrics(self):
        g, card = _card_with_metrics({
            "RMSEMetric": 40.3,
            "NRMSEMetric": 0.0931,
            "CCCMetric": 0.9481,
            "MeanBiasMetric": 27.98,
            "MaxAbsErrorMetric": 82.67,
            "ResidualAutocorrDataMetric": 0.9997,
        })
        metrics = _read_dqv_metrics(g, card)
        assert metrics == {
            "RMSE": 40.3, "NRMSE": 0.0931, "CCC": 0.9481,
            "mean_bias": 27.98, "max_abs_error": 82.67, "rho_e": 0.9997,
        }
        # Every key the browse table has a column for must be readable.
        # The map is a superset — it also carries metrics read for other
        # consumers (the surface-physicality gate) that have no column.
        assert {key for _h, key, _f in METRIC_COLUMNS} <= set(
            _BROWSE_METRIC_MAP.values()
        )

    def test_ensemble_only_metrics_are_skipped(self):
        """The three ensemble metrics share the DQV block but have no column.

        A single-seed card carries no counterpart, so surfacing them
        would produce a column that is empty on most rows — the exact
        failure the model-agnostic schema exists to remove.
        """
        g, card = _card_with_metrics({
            "CCCMetric": 0.9,
            "ParamSpreadMetric": 0.077,
            "SurfaceUncertaintyMetric": 11.6,
            "AdequacyConcordanceMetric": 1.0,
        })
        assert _read_dqv_metrics(g, card) == {"CCC": 0.9}

    def test_validation_values_are_skipped(self):
        """They share the fit's metric names; the columns are the fit's (H34)."""
        g, card = _card_with_metrics({"RMSEMetric": 40.3})
        meas = BNode()
        g.add((card, DQV.hasQualityMeasurement, meas))
        g.add((meas, DQV.isMeasurementOf, DYN.RMSEMetric))
        g.add((meas, DQV.value, Literal(99.0)))
        g.add((meas, DQV.computedOn, DYN["Run_ValidationSet"]))
        assert _read_dqv_metrics(g, card) == {"RMSE": 40.3}

    def test_card_without_dqv_block_returns_empty(self):
        g, card = _card_with(["hasJCYieldStrength"])
        assert _read_dqv_metrics(g, card) == {}

    def test_non_numeric_metric_value_is_dropped_not_raised(self):
        g = Graph()
        card = DYN["TestCard"]
        meas = BNode()
        g.add((card, DQV.hasQualityMeasurement, meas))
        g.add((meas, DQV.isMeasurementOf, DYN.CCCMetric))
        g.add((meas, DQV.value, Literal("not-a-number")))
        assert _read_dqv_metrics(g, card) == {}


class TestModelLabel:

    def test_single_variant_family_has_no_suffix(self):
        assert _model_label(get_model("johnson_cook")) == "JC"

    def test_variant_families_carry_the_variant(self):
        assert _model_label(get_model("zerilli_armstrong_fcc")) == "ZA (FCC)"
        assert _model_label(get_model("zerilli_armstrong_bcc")) == "ZA (BCC)"


class TestUnitSymbol:

    def test_symbol_comes_from_the_qudt_manager(self):
        qudt = _StubQUDT({"unit:MegaPA": "MPa"})
        assert _unit_symbol("unit:MegaPA", qudt) == "MPa"

    def test_dimensionless_unit_yields_empty_symbol(self):
        # QUDT really does ship UNITLESS with the CJK numeral one as its
        # symbol; it must never reach the Unit column.
        qudt = _StubQUDT({"unit:UNITLESS": "一"})
        assert _unit_symbol("unit:UNITLESS", qudt) == ""

    def test_unit_sharing_the_unitless_symbol_is_also_dropped(self):
        qudt = _StubQUDT({"unit:UNITLESS": "一", "unit:NUM": "一"})
        assert _unit_symbol("unit:NUM", qudt) == ""

    def test_real_units_survive_alongside_the_dimensionless_guard(self):
        qudt = _StubQUDT({"unit:UNITLESS": "一", "unit:MegaPA": "MPa"})
        assert _unit_symbol("unit:MegaPA", qudt) == "MPa"

    def test_no_manager_yields_empty_symbol(self):
        assert _unit_symbol("unit:MegaPA", None) == ""

    def test_unknown_unit_yields_empty_symbol(self):
        assert _unit_symbol("unit:NotAUnit", _StubQUDT({})) == ""

    def test_manager_failure_is_swallowed(self):
        class _Boom:
            def get_unit_by_uri(self, uri):
                raise RuntimeError("qudt cache unavailable")
        assert _unit_symbol("unit:MegaPA", _Boom()) == ""


class TestCardDigest:
    """The summary carries the checksum of its card's values (2026-12-22)."""

    def test_read_with_the_card(self, tmp_path):
        from dynamat.ontology.card_digest import card_value_digest
        from dynamat.ontology.query.calibration_browse_queries import _parse_run

        run_dir = tmp_path / "JCFIT_SS316_001"
        run_dir.mkdir()
        prefixes = (
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
            "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
        )
        (run_dir / "JCFIT_SS316_001_calibration_activity.ttl").write_text(
            prefixes + "dyn:JCFIT_SS316_001_CalibActivity a dyn:JCCalibrationActivity .\n",
            encoding="utf-8",
        )
        card = run_dir / "JCFIT_SS316_001_parameter_card.ttl"
        card.write_text(
            prefixes
            + "dyn:JCFIT_SS316_001_CalibCard a dyn:JCParameterCard ;\n"
            "    dyn:forMaterial dyn:SS316 ;\n"
            '    dyn:hasJCYieldStrength [ a qudt:QuantityValue ; qudt:numericValue "574.5"^^xsd:double ] ;\n'
            '    dyn:hasReferenceStrainRate [ a qudt:QuantityValue ; qudt:numericValue "1700.0"^^xsd:double ] .\n',
            encoding="utf-8",
        )
        summary = _parse_run(run_dir, str(DYN.SS316), is_ensemble=False)
        assert summary is not None
        expected = card_value_digest(Graph().parse(card), DYN.JCFIT_SS316_001_CalibCard)
        assert summary.card_digest == expected and len(expected) == 64

    def test_the_card_ranges_come_with_it(self, tmp_path):
        """``applicability`` holds the card's three ranges; ``None`` without them (2026-12-27)."""
        from dynamat.models.calibration.io.applicability import ApplicabilityRanges
        from dynamat.ontology.query.calibration_browse_queries import _parse_run

        run_dir = tmp_path / "JCFIT_SS316_002"
        run_dir.mkdir()
        prefixes = (
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
        )
        (run_dir / "JCFIT_SS316_002_calibration_activity.ttl").write_text(
            prefixes + "dyn:JCFIT_SS316_002_CalibActivity a dyn:JCCalibrationActivity .\n",
            encoding="utf-8",
        )
        card = run_dir / "JCFIT_SS316_002_parameter_card.ttl"
        body = (
            "dyn:JCFIT_SS316_002_CalibCard a dyn:JCParameterCard ;\n"
            "    dyn:forMaterial dyn:SS316 ;\n"
            "    dyn:hasApplicableStrainRange [ qudt:lowerBound 0.002 ; qudt:upperBound 0.41 ] ;\n"
            "    dyn:hasApplicableStrainRateRange [ qudt:lowerBound 218.3 ; qudt:upperBound 4743.5 ] ;\n"
            "    dyn:hasApplicableTstarRange [ qudt:lowerBound 0.0 ; qudt:upperBound 0.08 ] .\n"
        )
        card.write_text(prefixes + body, encoding="utf-8")
        summary = _parse_run(run_dir, str(DYN.SS316), is_ensemble=False)
        assert summary.applicability == ApplicabilityRanges(
            strain=(0.002, 0.41), strain_rate=(218.3, 4743.5), tstar=(0.0, 0.08))

        card.write_text(prefixes + body.split(" ;\n")[0] + " ;\n    dyn:forMaterial dyn:SS316 .\n",
                        encoding="utf-8")
        assert _parse_run(run_dir, str(DYN.SS316), is_ensemble=False).applicability is None
