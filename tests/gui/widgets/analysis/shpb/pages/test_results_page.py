"""Tests for dynamat.gui.widgets.analysis.shpb.pages.results_page.

``ResultsPage`` is the heaviest SHPB wizard page (1045 L): runs
:class:`StressStrainCalculator`, enriches results with ontology
metadata, populates the DQV Science Trust Card, and renders 15
plot tabs.  Almost the entire surface is UI-coupled.

Pure-logic islands covered here:
- Class contracts.
- Constructor wiring + the lazy ontology queries for stage names
  and metric tooltips (run at ``__init__`` time).
- validatePage blocking + passing.
- _build_page_graph (empty / delegation / error paths).
- _build_series_graph delegation to the io helper.
- _build_calculator delegation to ``mechanical.shpb.io.build_calculator``.

UI methods (_setup_ui, _calculate_results, all 15 _update_*_plot
helpers, _update_characteristics, _build_trust_card,
_configure_for_test_mode, _clear_display) require ``_setup_ui``
to have built the 15 plot widgets + trust-card layout +
characteristics labels — deferred to a focused pass.

Validates that:
- Class contracts: REQUIRES is the 4-URI alignment / bar / specimen
  set; PROVIDES is (``dyn:hasDataSeries`` +
  ``dyn:hasScienceTrustCard``).
- Construction: title, subtitle, ``calculator`` and
  ``_trust_card_layout`` start as ``None``; ``_stage_names`` /
  ``_metric_tooltips`` populated from the real ontology
  (non-empty dicts).
- ``_load_stage_names`` falls back to ``{}`` on graph query failure
  (try/except contract).
- ``_load_metric_tooltips`` falls back to ``{}`` on graph query
  failure.
- ``_load_metric_tooltips`` strips the ``dyn:Metric_`` prefix
  from URIs when building tooltip keys.
- validatePage blocks (returns False + warns) when
  ``state.has_results()`` is False.
- validatePage returns True + records page graph with
  ``page_key='results'`` when results present.
- ``_build_page_graph`` returns None when
  ``state.metrics_form_data`` is empty.
- ``_build_page_graph`` builds the card graph + merges in the
  series graph when both present; returns the merged graph.
- ``_build_page_graph`` returns None on builder error.
- ``_build_series_graph`` returns None when no
  ``calculation_results``; delegates to ``build_series_graph()``
  with the documented kwargs; updates state URIs on success;
  returns None on builder error.
- ``_build_calculator`` is a thin pass-through to
  ``mechanical.shpb.io.build_calculator`` with the documented
  state kwargs.
- The characteristics box carries check 12's three rows (loading
  slope, E / reference, 0.2 % yield): an agreeing slope reads plain, a
  stiffer-than-the-material one bold orange with the rule in its
  tooltip, no curve dashes.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from rdflib import Graph

from dynamat.gui.widgets.analysis.shpb.pages.results_page import ResultsPage


@pytest.fixture
def fresh_state():
    return SimpleNamespace(
        is_elastic=False,
        specimen_id=None,
        test_id=None,
        calculation_results=None,
        calculation_results_si=None,
        metrics_form_data={},
        metrics_result=None,
        equipment_properties={},
        specimen_data={},
        aligned_pulses={},
        time_vector=None,
        gauge_mapping={},
        raw_series_uris={},
        processed_file_uri=None,
        windowed_series_uris={},
        processed_series_uris={},
    )


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = ResultsPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


# ============================================================================
# Class contracts
# ============================================================================

class TestClassContracts:

    def test_requires(self):
        assert set(ResultsPage.REQUIRES) == {
            "dyn:hasAlignmentParams",
            "dyn:hasIncidentBar",
            "dyn:hasTransmissionBar",
            "dyn:performedOn",
        }

    def test_provides(self):
        assert set(ResultsPage.PROVIDES) == {
            "dyn:hasDataSeries",
            "dyn:hasScienceTrustCard",
        }


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_title(self, page):
        assert page.title() == "Analysis Results"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_calculator_starts_none(self, page):
        assert page.calculator is None

    def test_trust_card_layout_starts_none(self, page):
        # _setup_ui builds the layout.
        assert page._trust_card_layout is None

    def test_stage_names_loaded(self, page):
        # Should be a dict[int, str] populated from the ontology gui
        # annotations on dqv:Metric individuals.
        assert isinstance(page._stage_names, dict)
        # The real ontology defines stage groupings — at least one
        # entry should exist.
        assert len(page._stage_names) > 0
        # Keys are integers, values are strings.
        for key, value in page._stage_names.items():
            assert isinstance(key, int)
            assert isinstance(value, str)

    def test_metric_tooltips_loaded(self, page):
        # dict[str, str] populated from skos:prefLabel + rdfs:comment.
        assert isinstance(page._metric_tooltips, dict)
        assert len(page._metric_tooltips) > 0


# ============================================================================
# _load_stage_names — fallback path
# ============================================================================

class TestLoadStageNamesFallback:

    def test_returns_empty_dict_on_graph_error(self, page, monkeypatch):
        # Stub graph.query to raise -> try/except -> return {}.
        class _BrokenGraph:
            def query(self, _sparql):
                raise RuntimeError("synthetic graph failure")

        # OntologyManager.graph is a property; swap the manager
        # reference on the page itself.
        page.ontology_manager = SimpleNamespace(graph=_BrokenGraph())
        result = page._load_stage_names()
        assert result == {}


# ============================================================================
# _load_metric_tooltips — fallback + prefix-strip
# ============================================================================

class TestLoadMetricTooltipsBehavior:

    def test_returns_empty_dict_on_graph_error(self, page, monkeypatch):
        class _BrokenGraph:
            def query(self, _sparql):
                raise RuntimeError("synthetic graph failure")

        page.ontology_manager = SimpleNamespace(graph=_BrokenGraph())
        result = page._load_metric_tooltips()
        assert result == {}

    def test_keys_have_metric_prefix_stripped(self, page):
        # All loaded tooltip keys should be bare metric names (no
        # 'dyn:Metric_' / 'https://...#Metric_' prefix).
        for key in page._metric_tooltips.keys():
            assert "Metric_" not in key
            assert "#" not in key
            assert "dyn:" not in key


# ============================================================================
# validatePage
# ============================================================================

class TestValidatePage:

    def test_blocks_when_no_results(self, page, fresh_state, monkeypatch):
        # has_results() returns False -> warn + return False.
        warned: list[tuple[str, str]] = []
        fresh_state.has_results = lambda: False
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warned.append((title, msg)),
        )
        assert page.validatePage() is False
        assert len(warned) == 1
        # Warning title mentions "Calculation".
        assert "Calculation" in warned[0][0]

    def test_passes_when_results_present(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state.has_results = lambda: True
        monkeypatch.setattr(page, "_build_page_graph", lambda: None)
        monkeypatch.setattr(page, "_record_page_graph",
                            lambda g, page_key: None)
        assert page.validatePage() is True

    def test_records_with_page_key_results(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state.has_results = lambda: True
        recorded: list[tuple[Any, str]] = []
        sentinel = Graph()
        monkeypatch.setattr(page, "_build_page_graph", lambda: sentinel)
        monkeypatch.setattr(
            page, "_record_page_graph",
            lambda g, page_key: recorded.append((g, page_key)),
        )
        page.validatePage()
        assert recorded == [(sentinel, "results")]

    def test_skips_record_when_graph_none(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state.has_results = lambda: True
        recorded: list = []
        monkeypatch.setattr(page, "_build_page_graph", lambda: None)
        monkeypatch.setattr(
            page, "_record_page_graph",
            lambda g, page_key: recorded.append((g, page_key)),
        )
        page.validatePage()
        assert recorded == []


# ============================================================================
# _build_page_graph
# ============================================================================

class TestBuildPageGraph:

    def test_returns_none_when_metrics_form_data_empty(
        self, page, fresh_state,
    ):
        fresh_state.metrics_form_data = {}
        assert page._build_page_graph() is None

    def test_merges_card_and_series_graphs(
        self, page, fresh_state, monkeypatch,
    ):
        from rdflib import URIRef as _URI

        fresh_state.metrics_form_data = {"x": "y"}

        # Stub the card graph + series graph; verify merge.
        card_graph = Graph()
        card_graph.add((
            _URI("https://example.org/Card"),
            _URI("https://example.org/p"),
            _URI("https://example.org/o"),
        ))
        series_graph = Graph()
        series_graph.add((
            _URI("https://example.org/Series"),
            _URI("https://example.org/q"),
            _URI("https://example.org/r"),
        ))
        monkeypatch.setattr(
            page, "_build_graph_from_form_data",
            lambda *a, **kw: card_graph,
        )
        monkeypatch.setattr(
            page, "_build_series_graph", lambda: series_graph,
        )

        result = page._build_page_graph()
        assert result is not None
        # Merged graph contains triples from both.
        assert len(result) == 2

    def test_returns_card_graph_when_series_graph_none(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state.metrics_form_data = {"x": "y"}
        card_graph = Graph()
        monkeypatch.setattr(
            page, "_build_graph_from_form_data",
            lambda *a, **kw: card_graph,
        )
        monkeypatch.setattr(page, "_build_series_graph", lambda: None)
        result = page._build_page_graph()
        assert result is card_graph

    def test_returns_none_on_builder_error(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state.metrics_form_data = {"x": "y"}

        def _raises(*_a, **_kw):
            raise RuntimeError("synthetic builder failure")

        monkeypatch.setattr(page, "_build_graph_from_form_data", _raises)
        assert page._build_page_graph() is None


# ============================================================================
# _build_series_graph
# ============================================================================

class TestBuildSeriesGraph:

    def test_returns_none_when_no_calculation_results(
        self, page, fresh_state,
    ):
        fresh_state.calculation_results = None
        assert page._build_series_graph() is None

    def test_delegates_to_io_helper(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state.calculation_results = {"stress_1w": [1.0, 2.0]}
        fresh_state.test_id = "TestID_001"

        captured_kwargs: dict = {}
        sentinel_graph = Graph()

        def _stub(**kwargs):
            captured_kwargs.update(kwargs)
            return (
                sentinel_graph,
                "dyn:processed_file_X",
                {"incident": "dyn:Incident_X"},
                {"stress_1w": "dyn:Stress_X"},
            )

        # build_series_graph is imported at top of results_page module.
        monkeypatch.setattr(
            "dynamat.gui.widgets.analysis.shpb.pages.results_page.build_series_graph",
            _stub,
        )

        result = page._build_series_graph()
        assert result is sentinel_graph
        # State URIs were updated from the helper return values.
        assert fresh_state.processed_file_uri == "dyn:processed_file_X"
        assert fresh_state.windowed_series_uris == {"incident": "dyn:Incident_X"}
        assert fresh_state.processed_series_uris == {"stress_1w": "dyn:Stress_X"}
        # Documented kwargs forwarded.
        assert captured_kwargs["test_id"] == "TestID_001"
        assert captured_kwargs["results"] == {"stress_1w": [1.0, 2.0]}
        assert captured_kwargs["is_elastic"] is False

    def test_uses_specimen_id_fallback_for_test_id(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state.calculation_results = {"stress_1w": [1.0]}
        fresh_state.test_id = None
        fresh_state.specimen_id = "DYNML-A356-00042"

        captured: dict = {}

        def _stub(**kwargs):
            captured.update(kwargs)
            return Graph(), None, {}, {}

        monkeypatch.setattr(
            "dynamat.gui.widgets.analysis.shpb.pages.results_page.build_series_graph",
            _stub,
        )
        page._build_series_graph()
        # Documented fallback: f"{specimen_id}_SHPBTest".
        assert captured["test_id"] == "DYNML-A356-00042_SHPBTest"

    def test_uses_underscore_val_fallback_when_both_ids_missing(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state.calculation_results = {"stress_1w": [1.0]}
        fresh_state.test_id = None
        fresh_state.specimen_id = None

        captured: dict = {}

        def _stub(**kwargs):
            captured.update(kwargs)
            return Graph(), None, {}, {}

        monkeypatch.setattr(
            "dynamat.gui.widgets.analysis.shpb.pages.results_page.build_series_graph",
            _stub,
        )
        page._build_series_graph()
        assert captured["test_id"] == "_val"

    def test_returns_none_on_builder_error(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state.calculation_results = {"stress_1w": [1.0]}

        def _raises(**_kw):
            raise RuntimeError("synthetic builder failure")

        monkeypatch.setattr(
            "dynamat.gui.widgets.analysis.shpb.pages.results_page.build_series_graph",
            _raises,
        )
        assert page._build_series_graph() is None


# ============================================================================
# _build_calculator
# ============================================================================

class TestBuildCalculator:

    def test_delegates_to_io_helper_with_state_kwargs(
        self, page, fresh_state, monkeypatch,
    ):
        # State is the source of every kwarg.
        fresh_state.equipment_properties = {"incident_bar": {"foo": "bar"}}
        fresh_state.specimen_data = {"L": 6.5}
        fresh_state.aligned_pulses = {"incident": [0.1, 0.2]}
        fresh_state.time_vector = [0.0, 1.0]
        fresh_state.is_elastic = False

        captured: dict = {}
        sentinel_return = (
            "calc", "inc", "trs", "ref", "t", "conv",
        )

        def _stub(**kwargs):
            captured.update(kwargs)
            return sentinel_return

        monkeypatch.setattr(
            "dynamat.gui.widgets.analysis.shpb.pages.results_page.build_calculator",
            _stub,
        )

        result = page._build_calculator()
        assert result == sentinel_return
        # Documented kwargs forwarded verbatim.
        assert captured["equipment"] is fresh_state.equipment_properties
        assert captured["specimen_data"] is fresh_state.specimen_data
        assert captured["aligned_pulses"] is fresh_state.aligned_pulses
        assert captured["time_vector"] is fresh_state.time_vector
        assert captured["ontology_manager"] is page.ontology_manager
        assert captured["is_elastic"] is False

    def test_propagates_elastic_flag(self, page, fresh_state, monkeypatch):
        fresh_state.is_elastic = True
        captured: dict = {}

        def _stub(**kwargs):
            captured.update(kwargs)
            return ("c", "i", "t", "r", "tt", "co")

        monkeypatch.setattr(
            "dynamat.gui.widgets.analysis.shpb.pages.results_page.build_calculator",
            _stub,
        )
        page._build_calculator()
        assert captured["is_elastic"] is True


# ============================================================================
# Loading slope vs E (check 12's numbers in the characteristics box)
# ============================================================================


class TestElasticSlopeRows:
    """The three rows show ``checks.elastic_slope``: slope, ratio to the reference, 0.2 % yield."""

    @staticmethod
    def _curve(fresh_state, e_pa):
        import numpy as np
        strain = np.linspace(0.0, 0.05, 5000)
        stress = np.where(strain < 0.007, e_pa * strain, e_pa * 0.007 + 2e9 * (strain - 0.007))
        fresh_state.calculation_results_si = {"strain_1w": strain, "stress_1w": stress}
        fresh_state.specimen_data = {"https://dynamat.utep.edu/ontology#hasMaterial":
                                     "https://dynamat.utep.edu/ontology#Al7075_T6"}

    @pytest.fixture
    def reference(self, monkeypatch):
        monkeypatch.setattr("dynamat.mechanical.shpb.report.reference_modulus_gpa", lambda m, om: 71.7)

    @pytest.fixture
    def page(self, page):
        page._setup_ui()      # built on the first page entry in the wizard
        return page

    def test_rows_exist(self, page):
        assert {"loading_modulus", "e_over_ref", "yield_offset"} <= set(page.char_labels)

    def test_agreeing_slope(self, page, fresh_state, reference):
        self._curve(fresh_state, 70e9)
        page._update_elastic_slope()
        assert page.char_labels["loading_modulus"].text() == "70.0 GPa"
        assert page.char_labels["e_over_ref"].text().startswith("0.98 x")
        assert "MPa" in page.char_labels["yield_offset"].text()
        assert "bold" not in page.char_labels["e_over_ref"].styleSheet()

    def test_stiff_slope_is_highlighted(self, page, fresh_state, reference):
        self._curve(fresh_state, 210e9)
        page._update_elastic_slope()
        assert page.char_labels["e_over_ref"].text().startswith("2.93 x")
        assert "bold" in page.char_labels["e_over_ref"].styleSheet()
        assert "stiffer" in page.char_labels["e_over_ref"].toolTip()

    def test_no_curve_shows_dashes(self, page, fresh_state, reference):
        page._update_elastic_slope()
        assert page.char_labels["e_over_ref"].text() == "--"
