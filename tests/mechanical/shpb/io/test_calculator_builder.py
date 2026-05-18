"""Unit tests for dynamat.mechanical.shpb.io.calculator_builder module.

Covers the two public symbols:

- ``_gauge_params`` — rename pass from wizard-state field names to the
  calculator's internal names; ``None`` when ``gauge_factor`` is
  missing / falsy.
- ``build_calculator`` — orchestrates extract → SI-convert → construct
  for :class:`StressStrainCalculator`.  Validates the dispatch matrix
  (elastic vs plastic, missing equipment, missing dimensions, missing
  pulses, gauge present vs absent), plus the SI round-trip on every
  numeric input.

Validates that:
- ``_gauge_params`` renames fields and short-circuits to None when
  gauge_factor is missing/falsy.
- Missing equipment / dimensions / aligned pulses raise ValueError
  with the right diagnostic.
- Elastic mode skips specimen + material lookups.
- Plastic mode requires reflected pulse + specimen geometry.
- Time vector is converted from time_unit (default MilliSEC) to SI
  via the QUDTConverter.
- All numeric inputs (bar properties, specimen geometry,
  density/specific heat, uncertainties) pass through
  domain_queries.convert_property_to_si.
"""

import numpy as np
import pytest

from dynamat.mechanical.shpb.io.calculator_builder import (
    _gauge_params,
    build_calculator,
)


# ============================================================================
# _gauge_params
# ============================================================================

class TestGaugeParams:
    def test_renames_fields_to_calculator_names(self):
        out = _gauge_params({
            "gauge_factor": 2.0,
            "gauge_resistance": 350.0,
            "calibration_voltage": 5.0,
            "calibration_resistance": 60000.0,
        })
        assert out == {
            "gauge_factor": 2.0,
            "gauge_res": 350.0,
            "cal_voltage": 5.0,
            "cal_resistance": 60000.0,
        }

    def test_returns_none_when_gauge_factor_missing(self):
        assert _gauge_params({}) is None

    def test_returns_none_when_gauge_factor_zero(self):
        assert _gauge_params({"gauge_factor": 0}) is None

    def test_returns_none_when_gauge_factor_falsy(self):
        assert _gauge_params({"gauge_factor": None}) is None

    def test_missing_resistance_passes_through_as_none(self):
        out = _gauge_params({"gauge_factor": 2.0})
        assert out["gauge_factor"] == 2.0
        assert out["gauge_res"] is None
        assert out["cal_voltage"] is None
        assert out["cal_resistance"] is None


# ============================================================================
# build_calculator — fixtures + stubs
# ============================================================================

class _StubDYN:
    """Stand-in for OntologyManager.namespace_manager.DYN that returns
    stable URI strings on attribute access."""
    def __getattr__(self, name):
        return f"https://dynamat.utep.edu/ontology#{name}"


class _StubNamespaceManager:
    DYN = _StubDYN()


class _StubDomainQueries:
    """``convert_property_to_si`` is the identity function — the
    builder's SI dispatch is exercised by call-recording rather than
    by actual conversion."""
    def __init__(self):
        self.conversions = []

    def convert_property_to_si(self, value, prop):
        self.conversions.append((float(value), prop))
        return float(value)


class _StubSHPBQueries:
    def __init__(self, material_props=None, uncertainties=None):
        self._material_props = material_props or {}
        self._uncertainties = uncertainties or {}

    def get_specimen_material_properties(self, material_uri):
        return dict(self._material_props)

    def get_property_uncertainty(self, material_uri, prop):
        return self._uncertainties.get(prop)


class _StubQUDTConverter:
    """Replacement for QUDTConverter that records ``array_to_si``
    invocations.  The builder calls ``converter.array_to_si(time,
    time_unit)``; we just multiply by 1e-3 to mimic MilliSEC→SEC."""
    def __init__(self, qudt_manager):
        self.qudt_manager = qudt_manager
        self.array_calls = []

    def array_to_si(self, arr, unit):
        self.array_calls.append((arr, unit))
        return np.asarray(arr) * 1e-3


class _StubOM:
    def __init__(self, material_props=None, uncertainties=None):
        self.namespace_manager = _StubNamespaceManager()
        self.domain_queries = _StubDomainQueries()
        self.shpb_queries = _StubSHPBQueries(material_props, uncertainties)
        self.qudt_manager = object()  # opaque


def _qv(value, unit="unit:Pa"):
    """Shape a QuantityValue-style dict."""
    return {"value": value, "unit": unit}


def _equipment_full():
    return {
        "incident_bar": {
            "cross_section": _qv(283.53),
            "wave_speed": _qv(4953.3),
            "elastic_modulus": _qv(199.99),
            "cross_section_unc": 0.1,
            "elastic_modulus_unc": 0.5,
            "wave_speed_unc": 1.0,
        },
        "incident_gauge": {
            "gauge_factor": 2.0,
            "gauge_resistance": 350.0,
            "calibration_voltage": 5.0,
            "calibration_resistance": 60000.0,
            "uncertainties": {"gauge_factor": 0.01},
        },
        "transmission_gauge": {
            "gauge_factor": 2.0,
            "gauge_resistance": 350.0,
            "calibration_voltage": 5.0,
            "calibration_resistance": 60000.0,
            "uncertainties": {"gauge_factor": 0.01},
        },
    }


@pytest.fixture
def patched_qudt(monkeypatch):
    """Replace QUDTConverter inside the builder so we don't need a
    real QUDT cache. The builder lazy-imports QUDTConverter, so we
    must patch where it's imported from."""
    import dynamat.ontology.qudt as qudt_mod
    monkeypatch.setattr(qudt_mod, "QUDTConverter", _StubQUDTConverter)
    return _StubQUDTConverter


@pytest.fixture
def patched_extract(monkeypatch):
    """Replace extract_numeric_value / extract_uncertainty_value with
    dict-aware accessors keyed on the canonical ``{value, unc}`` shape
    we use in the equipment / specimen stubs."""
    import dynamat.ontology.query as query_mod

    def _numeric(qv):
        if qv is None:
            return None
        if isinstance(qv, dict):
            return qv.get("value")
        return float(qv)

    def _unc(qv):
        if not isinstance(qv, dict):
            return None
        return qv.get("unc")

    monkeypatch.setattr(query_mod, "extract_numeric_value", _numeric)
    monkeypatch.setattr(query_mod, "extract_uncertainty_value", _unc)
    return _numeric, _unc


# ============================================================================
# build_calculator — raise paths
# ============================================================================

class TestBuildCalculatorRaises:

    def test_no_equipment_raises(self, patched_extract, patched_qudt):
        with pytest.raises(ValueError, match="Equipment properties"):
            build_calculator(
                equipment=None,
                specimen_data={},
                aligned_pulses={"incident": np.zeros(10), "transmitted": np.zeros(10)},
                time_vector=np.arange(10) * 1e-6,
                ontology_manager=_StubOM(),
                is_elastic=True,
            )

    def test_empty_equipment_raises(self, patched_extract, patched_qudt):
        with pytest.raises(ValueError, match="Equipment properties"):
            build_calculator(
                equipment={},
                specimen_data={},
                aligned_pulses={"incident": np.zeros(10), "transmitted": np.zeros(10)},
                time_vector=np.arange(10) * 1e-6,
                ontology_manager=_StubOM(),
                is_elastic=True,
            )

    def test_missing_bar_property_raises(self, patched_extract, patched_qudt):
        eq = _equipment_full()
        eq["incident_bar"]["cross_section"] = None
        with pytest.raises(ValueError, match="Missing bar properties"):
            build_calculator(
                equipment=eq,
                specimen_data={},
                aligned_pulses={"incident": np.zeros(10), "transmitted": np.zeros(10)},
                time_vector=np.arange(10) * 1e-6,
                ontology_manager=_StubOM(),
                is_elastic=True,
            )

    def test_missing_specimen_area_raises_for_plastic(
        self, patched_extract, patched_qudt
    ):
        DYN = _StubDYN()
        with pytest.raises(ValueError, match="Missing specimen dimensions"):
            build_calculator(
                equipment=_equipment_full(),
                specimen_data={str(DYN.hasOriginalHeight): _qv(5e-3)},  # no area
                aligned_pulses={
                    "incident": np.zeros(10),
                    "transmitted": np.zeros(10),
                    "reflected": np.zeros(10),
                },
                time_vector=np.arange(10) * 1e-6,
                ontology_manager=_StubOM(),
                is_elastic=False,
            )

    def test_missing_specimen_height_raises_for_plastic(
        self, patched_extract, patched_qudt
    ):
        DYN = _StubDYN()
        with pytest.raises(ValueError, match="Missing specimen dimensions"):
            build_calculator(
                equipment=_equipment_full(),
                specimen_data={str(DYN.hasOriginalCrossSection): _qv(1e-4)},
                aligned_pulses={
                    "incident": np.zeros(10),
                    "transmitted": np.zeros(10),
                    "reflected": np.zeros(10),
                },
                time_vector=np.arange(10) * 1e-6,
                ontology_manager=_StubOM(),
                is_elastic=False,
            )

    def test_missing_incident_pulse_raises(self, patched_extract, patched_qudt):
        with pytest.raises(ValueError, match="Aligned pulses"):
            build_calculator(
                equipment=_equipment_full(),
                specimen_data={},
                aligned_pulses={"incident": None, "transmitted": np.zeros(10)},
                time_vector=np.arange(10) * 1e-6,
                ontology_manager=_StubOM(),
                is_elastic=True,
            )

    def test_missing_transmitted_pulse_raises(self, patched_extract, patched_qudt):
        with pytest.raises(ValueError, match="Aligned pulses"):
            build_calculator(
                equipment=_equipment_full(),
                specimen_data={},
                aligned_pulses={"incident": np.zeros(10), "transmitted": None},
                time_vector=np.arange(10) * 1e-6,
                ontology_manager=_StubOM(),
                is_elastic=True,
            )

    def test_missing_reflected_pulse_raises_for_plastic(
        self, patched_extract, patched_qudt
    ):
        DYN = _StubDYN()
        with pytest.raises(ValueError, match="Reflected"):
            build_calculator(
                equipment=_equipment_full(),
                specimen_data={
                    str(DYN.hasOriginalCrossSection): _qv(1e-4),
                    str(DYN.hasOriginalHeight): _qv(5e-3),
                },
                aligned_pulses={
                    "incident": np.zeros(10),
                    "transmitted": np.zeros(10),
                    "reflected": None,
                },
                time_vector=np.arange(10) * 1e-6,
                ontology_manager=_StubOM(),
                is_elastic=False,
            )


# ============================================================================
# build_calculator — elastic happy path
# ============================================================================

class TestBuildCalculatorElastic:

    def test_returns_six_tuple(self, patched_extract, patched_qudt):
        result = build_calculator(
            equipment=_equipment_full(),
            specimen_data={},
            aligned_pulses={
                "incident": np.zeros(10), "transmitted": np.zeros(10)
            },
            time_vector=np.arange(10) * 1e-6,
            ontology_manager=_StubOM(),
            is_elastic=True,
        )
        assert len(result) == 6
        calc, inc, trs, ref, t_si, conv = result
        assert isinstance(t_si, np.ndarray)
        assert ref is None  # not present in aligned_pulses

    def test_specimen_lookup_skipped_for_elastic(
        self, patched_extract, patched_qudt
    ):
        om = _StubOM(material_props={"hasDensity": 7800.0})
        DYN = _StubDYN()
        # Even if specimen data is present, elastic must not consult it.
        build_calculator(
            equipment=_equipment_full(),
            specimen_data={
                str(DYN.hasOriginalCrossSection): _qv(1e-4),
                str(DYN.hasOriginalHeight): _qv(5e-3),
                str(DYN.hasMaterial): "dyn:SS316",
            },
            aligned_pulses={
                "incident": np.zeros(10), "transmitted": np.zeros(10)
            },
            time_vector=np.arange(10) * 1e-6,
            ontology_manager=om,
            is_elastic=True,
        )
        # No SI conversion for density / specific heat occurred
        props_converted = [p for _, p in om.domain_queries.conversions]
        assert "dyn:hasDensity" not in props_converted
        assert "dyn:hasSpecificHeat" not in props_converted

    def test_time_vector_converted_via_qudt(
        self, patched_extract, patched_qudt
    ):
        time_in = np.arange(10) * 1e-3
        _, _, _, _, t_si, converter = build_calculator(
            equipment=_equipment_full(),
            specimen_data={},
            aligned_pulses={
                "incident": np.zeros(10), "transmitted": np.zeros(10)
            },
            time_vector=time_in,
            ontology_manager=_StubOM(),
            is_elastic=True,
            time_unit="unit:MilliSEC",
        )
        # Stub multiplies by 1e-3
        np.testing.assert_allclose(t_si, time_in * 1e-3)
        assert converter.array_calls == [(time_in, "unit:MilliSEC")]

    def test_time_unit_override_propagates(self, patched_extract, patched_qudt):
        time_in = np.arange(5) * 1e-6
        _, _, _, _, _, converter = build_calculator(
            equipment=_equipment_full(),
            specimen_data={},
            aligned_pulses={
                "incident": np.zeros(5), "transmitted": np.zeros(5)
            },
            time_vector=time_in,
            ontology_manager=_StubOM(),
            is_elastic=True,
            time_unit="unit:MicroSEC",
        )
        assert converter.array_calls[0][1] == "unit:MicroSEC"

    def test_bar_props_routed_through_si_facade(
        self, patched_extract, patched_qudt
    ):
        om = _StubOM()
        build_calculator(
            equipment=_equipment_full(),
            specimen_data={},
            aligned_pulses={
                "incident": np.zeros(5), "transmitted": np.zeros(5)
            },
            time_vector=np.arange(5) * 1e-6,
            ontology_manager=om,
            is_elastic=True,
        )
        props = [p for _, p in om.domain_queries.conversions]
        # Bar area, wave speed, elastic modulus all converted to SI
        assert "dyn:hasOriginalCrossSection" in props
        assert "dyn:hasWaveSpeed" in props
        assert "dyn:hasElasticModulus" in props


# ============================================================================
# build_calculator — plastic happy path
# ============================================================================

class TestBuildCalculatorPlastic:

    def _make_specimen(self):
        DYN = _StubDYN()
        return {
            str(DYN.hasOriginalCrossSection): _qv(1.27e-4, "unit:M2"),
            str(DYN.hasOriginalHeight): _qv(6.5e-3, "unit:M"),
            str(DYN.hasMaterial): "dyn:SS316",
        }

    def test_specimen_dimensions_si_converted(
        self, patched_extract, patched_qudt
    ):
        om = _StubOM()
        build_calculator(
            equipment=_equipment_full(),
            specimen_data=self._make_specimen(),
            aligned_pulses={
                "incident": np.zeros(10),
                "transmitted": np.zeros(10),
                "reflected": np.zeros(10),
            },
            time_vector=np.arange(10) * 1e-6,
            ontology_manager=om,
            is_elastic=False,
        )
        props = [p for _, p in om.domain_queries.conversions]
        assert "dyn:hasOriginalCrossSection" in props
        assert "dyn:hasOriginalHeight" in props

    def test_material_density_and_cp_si_converted(
        self, patched_extract, patched_qudt
    ):
        om = _StubOM(material_props={
            "hasDensity": 7800.0, "hasSpecificHeat": 500.0,
        })
        build_calculator(
            equipment=_equipment_full(),
            specimen_data=self._make_specimen(),
            aligned_pulses={
                "incident": np.zeros(10),
                "transmitted": np.zeros(10),
                "reflected": np.zeros(10),
            },
            time_vector=np.arange(10) * 1e-6,
            ontology_manager=om,
            is_elastic=False,
        )
        props = [p for _, p in om.domain_queries.conversions]
        assert "dyn:hasDensity" in props
        assert "dyn:hasSpecificHeat" in props

    def test_material_props_missing_keeps_none(
        self, patched_extract, patched_qudt
    ):
        om = _StubOM(material_props={})  # no density / cp
        calc, *_ = build_calculator(
            equipment=_equipment_full(),
            specimen_data=self._make_specimen(),
            aligned_pulses={
                "incident": np.zeros(10),
                "transmitted": np.zeros(10),
                "reflected": np.zeros(10),
            },
            time_vector=np.arange(10) * 1e-6,
            ontology_manager=om,
            is_elastic=False,
        )
        # SI density / cp not converted when source values are None
        props = [p for _, p in om.domain_queries.conversions]
        assert "dyn:hasDensity" not in props
        assert "dyn:hasSpecificHeat" not in props

    def test_no_material_uri_skips_density_lookup(
        self, patched_extract, patched_qudt
    ):
        DYN = _StubDYN()
        specimen = {
            str(DYN.hasOriginalCrossSection): _qv(1.27e-4),
            str(DYN.hasOriginalHeight): _qv(6.5e-3),
            # no hasMaterial
        }
        om = _StubOM(material_props={"hasDensity": 7800.0})
        calc, *_ = build_calculator(
            equipment=_equipment_full(),
            specimen_data=specimen,
            aligned_pulses={
                "incident": np.zeros(10),
                "transmitted": np.zeros(10),
                "reflected": np.zeros(10),
            },
            time_vector=np.arange(10) * 1e-6,
            ontology_manager=om,
            is_elastic=False,
        )
        # Without material URI, shpb_queries.get_specimen_material_properties
        # should not have been called — density SI conversion absent.
        props = [p for _, p in om.domain_queries.conversions]
        assert "dyn:hasDensity" not in props
