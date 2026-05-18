"""Unit tests for dynamat.gui.widgets.plotting.data_series_widget.

``DataSeriesWidget`` is a URI-keyed numpy storage container that
subclasses :class:`QWidget` only to inherit Qt's signal mechanism —
it has no visible UI. Tests use the ``qtbot`` fixture for QApplication
lifecycle but do not exercise any rendering surface.

Validates that:
- ``DYN_NS`` class constant is the canonical DynaMat namespace.
- Construction starts empty; the widget hides itself.
- ``_normalize_uri`` expands ``dyn:`` prefix forms, returns
  ``URIRef``s as full strings, and strips whitespace.
- :meth:`add_series` registers a new URI (emits ``seriesAdded``),
  overwrites an existing one (emits ``dataChanged``), accepts
  list / tuple / array-like inputs (converted to ``np.ndarray``),
  defaults ``ref_unit`` to ``unit`` when the former is omitted,
  defaults ``metadata`` to an empty dict.
- :meth:`get_series` / :meth:`get_array` / :meth:`has_series` honour
  prefix-form lookups (``dyn:Stress`` resolves to the full URI key).
- :meth:`remove_series` deletes and emits ``seriesRemoved``;
  returns ``False`` for unknown URIs.
- :meth:`clear` empties the container and emits ``dataCleared``.
- :meth:`get_all_uris` / :meth:`get_series_count` reflect the
  internal state.
- :meth:`capture_from_results` skips columns missing from the
  metadata dict, skips columns whose metadata lacks a
  ``series_type``, populates the per-series metadata dict, and
  returns the count of successfully-added series.
- :meth:`capture_from_results_with_suffix` appends the suffix to
  the URI and records the original URI under
  ``metadata.original_uri``.
- :meth:`getData` / :meth:`setData` round-trip the container
  through a JSON-friendly dict (arrays serialised to lists,
  restored to ndarrays).
- :meth:`get_series_by_type` returns matching entries (including
  prefix-form lookups via ``_normalize_uri``).
- :meth:`get_series_by_analysis_method` keys by the
  ``analysis_method`` metadata field exactly.
"""

from __future__ import annotations

import numpy as np
import pytest
from rdflib import URIRef

from dynamat.gui.widgets.plotting.data_series_widget import DataSeriesWidget


_DYN = "https://dynamat.utep.edu/ontology#"


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def widget(qtbot):
    w = DataSeriesWidget()
    qtbot.addWidget(w)
    return w


# ============================================================================
# Module / class constants
# ============================================================================

class TestConstants:

    def test_dyn_namespace(self):
        assert DataSeriesWidget.DYN_NS == _DYN


# ============================================================================
# Construction & initial state
# ============================================================================

class TestConstruction:

    def test_starts_empty(self, widget):
        assert widget.get_series_count() == 0
        assert widget.get_all_uris() == []

    def test_widget_hidden(self, widget):
        assert widget.isHidden() is True


# ============================================================================
# URI normalisation
# ============================================================================

class TestNormalizeUri:

    def test_prefixed_form_expands(self, widget):
        assert widget._normalize_uri("dyn:Stress") == _DYN + "Stress"

    def test_full_uri_passes_through(self, widget):
        full = _DYN + "Stress"
        assert widget._normalize_uri(full) == full

    def test_uriref_returns_string(self, widget):
        u = URIRef(_DYN + "Stress")
        assert widget._normalize_uri(u) == _DYN + "Stress"

    def test_whitespace_stripped(self, widget):
        assert widget._normalize_uri("  dyn:Stress  ") == _DYN + "Stress"

    def test_non_prefixed_short_string_passes_through(self, widget):
        # Arbitrary string that lacks a 'dyn:' prefix is kept as-is.
        assert widget._normalize_uri("just_a_label") == "just_a_label"


# ============================================================================
# add_series
# ============================================================================

class TestAddSeries:

    def test_new_series_emits_series_added(self, widget, qtbot):
        with qtbot.waitSignal(widget.seriesAdded, timeout=1000) as blocker:
            widget.add_series("dyn:Stress", np.array([1.0, 2.0, 3.0]))
        assert blocker.args[0] == _DYN + "Stress"

    def test_existing_series_update_emits_data_changed(self, widget, qtbot):
        widget.add_series("dyn:Stress", np.array([1.0, 2.0]))
        with qtbot.waitSignal(widget.dataChanged, timeout=1000) as blocker:
            widget.add_series("dyn:Stress", np.array([10.0, 20.0, 30.0]))
        assert blocker.args[0] == _DYN + "Stress"

    def test_returns_true_on_success(self, widget):
        assert widget.add_series("dyn:Stress", np.array([1.0])) is True

    def test_list_input_converted_to_ndarray(self, widget):
        widget.add_series("dyn:X", [1, 2, 3])
        series = widget.get_series("dyn:X")
        assert isinstance(series["array"], np.ndarray)
        np.testing.assert_array_equal(series["array"], [1, 2, 3])

    def test_ref_unit_defaults_to_unit_when_omitted(self, widget):
        widget.add_series("dyn:X", np.array([1.0]), unit="unit:MegaPA")
        series = widget.get_series("dyn:X")
        assert series["ref_unit"] == "unit:MegaPA"

    def test_explicit_ref_unit_wins(self, widget):
        widget.add_series(
            "dyn:X", np.array([1.0]),
            unit="unit:MegaPA", ref_unit="unit:PA",
        )
        assert widget.get_series("dyn:X")["ref_unit"] == "unit:PA"

    def test_metadata_defaults_to_empty_dict(self, widget):
        widget.add_series("dyn:X", np.array([1.0]))
        assert widget.get_series("dyn:X")["metadata"] == {}

    def test_legend_defaults_to_empty_string(self, widget):
        widget.add_series("dyn:X", np.array([1.0]))
        assert widget.get_series("dyn:X")["legend"] == ""


# ============================================================================
# get_series / get_array / has_series
# ============================================================================

class TestAccessors:

    def test_get_series_unknown_uri_returns_none(self, widget):
        assert widget.get_series("dyn:DoesNotExist") is None

    def test_get_series_works_with_prefix_form(self, widget):
        widget.add_series(_DYN + "Stress", np.array([1.0]))
        # Stored by full URI but accessed via prefix form
        assert widget.get_series("dyn:Stress") is not None

    def test_get_array_returns_only_array(self, widget):
        widget.add_series("dyn:X", np.array([1.0, 2.0, 3.0]))
        arr = widget.get_array("dyn:X")
        np.testing.assert_array_equal(arr, [1.0, 2.0, 3.0])

    def test_get_array_unknown_returns_none(self, widget):
        assert widget.get_array("dyn:Missing") is None

    def test_has_series_true(self, widget):
        widget.add_series("dyn:X", np.array([1.0]))
        assert widget.has_series("dyn:X") is True

    def test_has_series_false(self, widget):
        assert widget.has_series("dyn:Missing") is False

    def test_has_series_works_with_uriref(self, widget):
        widget.add_series("dyn:Stress", np.array([1.0]))
        assert widget.has_series(URIRef(_DYN + "Stress")) is True


# ============================================================================
# remove_series / clear
# ============================================================================

class TestRemove:

    def test_remove_known_emits_signal(self, widget, qtbot):
        widget.add_series("dyn:Stress", np.array([1.0]))
        with qtbot.waitSignal(widget.seriesRemoved, timeout=1000) as blocker:
            removed = widget.remove_series("dyn:Stress")
        assert removed is True
        assert blocker.args[0] == _DYN + "Stress"
        assert widget.has_series("dyn:Stress") is False

    def test_remove_unknown_returns_false(self, widget):
        assert widget.remove_series("dyn:NotThere") is False

    def test_clear_empties_and_emits(self, widget, qtbot):
        widget.add_series("dyn:A", np.array([1.0]))
        widget.add_series("dyn:B", np.array([2.0]))
        with qtbot.waitSignal(widget.dataCleared, timeout=1000):
            widget.clear()
        assert widget.get_series_count() == 0


# ============================================================================
# get_all_uris / get_series_count
# ============================================================================

class TestInventory:

    def test_get_all_uris_returns_full_uris(self, widget):
        widget.add_series("dyn:A", np.array([1.0]))
        widget.add_series("dyn:B", np.array([2.0]))
        uris = widget.get_all_uris()
        assert set(uris) == {_DYN + "A", _DYN + "B"}

    def test_get_series_count(self, widget):
        widget.add_series("dyn:A", np.array([1.0]))
        widget.add_series("dyn:B", np.array([2.0]))
        widget.add_series("dyn:C", np.array([3.0]))
        assert widget.get_series_count() == 3


# ============================================================================
# capture_from_results
# ============================================================================

class TestCaptureFromResults:

    def _metadata(self):
        return {
            "stress": {
                "series_type": _DYN + "Stress",
                "quantity_kind": "http://qudt.org/vocab/quantitykind/ForcePerArea",
                "unit": "http://qudt.org/vocab/unit/MegaPA",
                "legend_name": "Engineering Stress",
                "analysis_method": "1-wave",
                "class_uri": _DYN + "DataSeries",
            },
            "strain": {
                "series_type": _DYN + "Strain",
                "quantity_kind": "http://qudt.org/vocab/quantitykind/Dimensionless",
                "unit": "http://qudt.org/vocab/unit/UNITLESS",
                "legend_name": "Engineering Strain",
                "analysis_method": "1-wave",
                "class_uri": _DYN + "DataSeries",
            },
        }

    def test_returns_added_count(self, widget):
        results = {
            "stress": np.array([1.0, 2.0]),
            "strain": np.array([0.01, 0.02]),
        }
        assert widget.capture_from_results(results, self._metadata()) == 2

    def test_skips_columns_missing_from_metadata(self, widget):
        results = {
            "stress": np.array([1.0]),
            "unknown_column": np.array([99.0]),
        }
        count = widget.capture_from_results(results, self._metadata())
        assert count == 1
        assert widget.has_series("dyn:Stress") is True

    def test_skips_metadata_without_series_type(self, widget):
        meta = {"stress": {"unit": "u", "legend_name": "x"}}  # no series_type
        count = widget.capture_from_results({"stress": np.array([1.0])}, meta)
        assert count == 0

    def test_metadata_dict_populated(self, widget):
        widget.capture_from_results(
            {"stress": np.array([1.0])},
            self._metadata(),
        )
        meta = widget.get_series("dyn:Stress")["metadata"]
        assert meta["analysis_method"] == "1-wave"
        assert meta["column_name"] == "stress"
        assert meta["series_type"] == _DYN + "Stress"


# ============================================================================
# capture_from_results_with_suffix
# ============================================================================

class TestCaptureFromResultsWithSuffix:

    def test_suffix_appended_to_uri(self, widget):
        meta = {
            "stress": {
                "series_type": _DYN + "Stress",
                "unit": "u",
                "legend_name": "x",
            }
        }
        widget.capture_from_results_with_suffix(
            {"stress": np.array([1.0])},
            meta,
            uri_suffix="_test1",
        )
        assert widget.has_series(_DYN + "Stress_test1")

    def test_original_uri_recorded_in_metadata(self, widget):
        meta = {
            "stress": {
                "series_type": _DYN + "Stress",
                "unit": "u",
                "legend_name": "x",
            }
        }
        widget.capture_from_results_with_suffix(
            {"stress": np.array([1.0])}, meta, uri_suffix="_run2",
        )
        m = widget.get_series(_DYN + "Stress_run2")["metadata"]
        assert m["original_uri"] == _DYN + "Stress"

    def test_returns_count(self, widget):
        meta = {
            "stress": {"series_type": _DYN + "Stress", "unit": "u", "legend_name": "x"},
            "strain": {"series_type": _DYN + "Strain", "unit": "u", "legend_name": "x"},
        }
        n = widget.capture_from_results_with_suffix(
            {"stress": np.array([1.0]), "strain": np.array([0.5])},
            meta,
            uri_suffix="_a",
        )
        assert n == 2


# ============================================================================
# getData / setData round-trip
# ============================================================================

class TestGetDataSetData:

    def test_get_data_shape(self, widget):
        widget.add_series(
            "dyn:Stress", np.array([1.0, 2.0]),
            unit="u", ref_unit="u", legend="L",
            metadata={"k": "v"},
        )
        data = widget.getData()
        assert "series" in data
        assert len(data["series"]) == 1
        entry = data["series"][0]
        assert entry["uri"] == _DYN + "Stress"
        assert entry["array"] == [1.0, 2.0]
        assert entry["legend"] == "L"
        assert entry["metadata"] == {"k": "v"}

    def test_set_data_clears_then_restores(self, widget):
        widget.add_series("dyn:OldOne", np.array([99.0]))
        widget.setData({
            "series": [
                {
                    "uri": _DYN + "Stress",
                    "array": [1.0, 2.0, 3.0],
                    "unit": "u",
                    "ref_unit": "u",
                    "legend": "L",
                    "metadata": {"k": "v"},
                }
            ]
        })
        assert widget.has_series("dyn:Stress")
        assert widget.has_series("dyn:OldOne") is False  # cleared first
        np.testing.assert_array_equal(
            widget.get_array("dyn:Stress"),
            [1.0, 2.0, 3.0],
        )

    def test_round_trip_preserves_values(self, widget, qtbot):
        widget.add_series("dyn:A", np.array([1.0, 2.0]), unit="u1")
        widget.add_series("dyn:B", np.array([3.0]), unit="u2")
        snapshot = widget.getData()

        # Fresh widget, restore from snapshot
        other = DataSeriesWidget()
        qtbot.addWidget(other)
        other.setData(snapshot)

        assert other.get_series_count() == 2
        assert other.get_array("dyn:A").tolist() == [1.0, 2.0]
        assert other.get_array("dyn:B").tolist() == [3.0]


# ============================================================================
# get_series_by_type / get_series_by_analysis_method
# ============================================================================

class TestSelectors:

    def test_by_type_matches_normalized_uri(self, widget):
        widget.add_series(
            "dyn:Stress_1w",
            np.array([1.0]),
            metadata={"series_type": _DYN + "Stress"},
        )
        widget.add_series(
            "dyn:Stress_3w",
            np.array([2.0]),
            metadata={"series_type": _DYN + "Stress"},
        )
        widget.add_series(
            "dyn:Strain_1w",
            np.array([0.01]),
            metadata={"series_type": _DYN + "Strain"},
        )
        matches = widget.get_series_by_type("dyn:Stress")
        assert len(matches) == 2

    def test_by_type_prefix_form_normalises(self, widget):
        widget.add_series(
            "dyn:Stress_1w", np.array([1.0]),
            metadata={"series_type": _DYN + "Stress"},
        )
        # Query with full URI form, container metadata is full URI — same key.
        matches = widget.get_series_by_type(_DYN + "Stress")
        assert len(matches) == 1

    def test_by_analysis_method_exact_match(self, widget):
        widget.add_series("dyn:Stress_1w", np.array([1.0]),
                          metadata={"analysis_method": "1-wave"})
        widget.add_series("dyn:Stress_3w", np.array([2.0]),
                          metadata={"analysis_method": "3-wave"})
        result = widget.get_series_by_analysis_method("1-wave")
        assert len(result) == 1
        assert _DYN + "Stress_1w" in result

    def test_by_analysis_method_empty_when_no_match(self, widget):
        widget.add_series("dyn:Stress_1w", np.array([1.0]),
                          metadata={"analysis_method": "1-wave"})
        assert widget.get_series_by_analysis_method("99-wave") == {}
