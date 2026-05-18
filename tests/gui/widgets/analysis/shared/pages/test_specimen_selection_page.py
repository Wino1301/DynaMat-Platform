"""Unit tests for dynamat.gui.widgets.analysis.shared.pages.specimen_selection_page.

``SpecimenSelectionPageBase`` is the reusable specimen-selection wizard page
that wraps an :class:`EntitySelectorWidget` and keeps
``state.specimen_uri`` / ``state.specimen_id`` / ``state.specimen_data``
in sync with the user's pick. Pathway subclasses (SHPB, calibration)
extend it through documented hook methods.

Validates that:
- Class-level slot declarations match the contract: ``REQUIRES = ()``,
  ``PROVIDES = ("dyn:performedOn",)``.
- The constructor wires ``state`` / ``ontology_manager`` /
  ``qudt_manager`` / parent through to the page; ``_setup_ui`` is
  deferred to ``initializePage`` so direct construction is safe.
- Hook methods carry the documented defaults:
  ``_setup_extra_ui`` / ``_reset_pathway_state`` /
  ``_inject_extra_rows`` / ``_on_specimen_changed`` return ``None``;
  ``_handle_special_selection`` returns ``False``;
  ``_post_validate`` returns ``True``.
- :meth:`validatePage` blocks navigation when ``specimen_uri`` is
  missing, when ``specimen_data`` is missing, or when
  ``_post_validate`` returns ``False`` — and allows it when all
  three pass; the warning dialog is shown via :meth:`show_warning`.
- A passing :meth:`validatePage` forwards the active URI into
  ``self._forwarded_specimen_uri`` for downstream pages.
- :meth:`_load_specimen_details` writes ``specimen_uri`` /
  ``specimen_data`` and falls back to the URI fragment for
  ``specimen_id`` when ``dyn:hasSpecimenID`` is not present in the
  metadata; uses the value when present.
- A specimen URI change triggers :meth:`_on_specimen_changed`
  *before* state is overwritten (the documented "clear downstream
  state on switch" hook ordering).
- Missing-URI metadata short-circuits without raising and without
  touching state.
- :meth:`_on_loading_finished` forwards the count through
  :meth:`_inject_extra_rows` and surfaces a status line.
- :meth:`_on_selection_changed` / :meth:`_on_entity_selected`
  short-circuit on a truthy :meth:`_handle_special_selection`
  return — ``_load_specimen_details`` is *not* called.
"""

import logging
from types import SimpleNamespace
from typing import Any, Dict
from unittest.mock import MagicMock

import pytest

from dynamat.gui.widgets.analysis.shared.pages.specimen_selection_page import (
    SpecimenSelectionPageBase,
)


# ============================================================================
# Subclass that skips the heavy UI cascade
# ============================================================================

class _NoUIPage(SpecimenSelectionPageBase):
    """Subclass that overrides ``_setup_ui`` to a no-op so the test
    constructor doesn't pull in EntitySelectorWidget +
    InstanceQueryBuilder + the specimens directory scan."""

    def _setup_ui(self) -> None:  # noqa: D401
        # Skip the production UI construction entirely; tests that need
        # the status label / progress bar should set them up explicitly.
        return None


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def fresh_state():
    """Minimal duck-typed state — pages assign attributes freely."""
    return SimpleNamespace(
        specimen_uri=None,
        specimen_id=None,
        specimen_data=None,
    )


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    """Bare page instance with no UI built. Safe to test pure logic."""
    p = _NoUIPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


@pytest.fixture
def warning_spy(monkeypatch):
    """Replace :meth:`show_warning` so the modal QMessageBox.warning
    never blocks the test runner."""
    calls = []

    def _capture(self, title, message):
        calls.append((title, message))

    monkeypatch.setattr(SpecimenSelectionPageBase, "show_warning", _capture)
    return calls


# ============================================================================
# Class-level contract
# ============================================================================

class TestClassContract:

    def test_requires_is_empty_tuple(self):
        assert SpecimenSelectionPageBase.REQUIRES == ()

    def test_provides_contains_performed_on(self):
        assert SpecimenSelectionPageBase.PROVIDES == ("dyn:performedOn",)

    def test_default_namespace_is_dyn(self):
        assert SpecimenSelectionPageBase._dyn_ns == "https://dynamat.utep.edu/ontology#"


# ============================================================================
# Constructor wires references
# ============================================================================

class TestConstruction:

    def test_state_attached(self, page, fresh_state):
        assert page.state is fresh_state

    def test_ontology_manager_attached(self, page, ontology_manager):
        assert page.ontology_manager is ontology_manager

    def test_qudt_manager_defaults_to_none(self, page):
        assert page.qudt_manager is None

    def test_query_builder_lazy_none(self, page):
        # Query builder is not constructed until initializePage.
        assert page.query_builder is None

    def test_entity_selector_lazy_none_after_skipped_setup(self, page):
        assert page._entity_selector is None

    def test_forwarded_specimen_uri_lazy_none(self, page):
        assert page._forwarded_specimen_uri is None


# ============================================================================
# Hook defaults
# ============================================================================

class TestHookDefaults:

    def test_setup_extra_ui_is_noop(self, page):
        assert page._setup_extra_ui(layout=None) is None

    def test_reset_pathway_state_is_noop(self, page):
        assert page._reset_pathway_state() is None

    def test_inject_extra_rows_is_noop(self, page):
        assert page._inject_extra_rows(specimen_count=0) is None

    def test_on_specimen_changed_is_noop(self, page):
        assert page._on_specimen_changed("any-uri") is None

    def test_handle_special_selection_returns_false(self, page):
        assert page._handle_special_selection({"uri": "x"}) is False

    def test_post_validate_returns_true(self, page):
        assert page._post_validate() is True


# ============================================================================
# validatePage gating
# ============================================================================

class TestValidatePage:

    def test_blocks_when_specimen_uri_missing(self, page, warning_spy):
        assert page.validatePage() is False
        assert warning_spy and "Selection Required" in warning_spy[0][0]

    def test_blocks_when_specimen_data_missing(self, page, warning_spy):
        page.state.specimen_uri = "https://example/Sx"
        page.state.specimen_data = None
        assert page.validatePage() is False
        assert any("Data Error" in c[0] for c in warning_spy)

    def test_passes_when_uri_and_data_set(self, page, warning_spy):
        page.state.specimen_uri = "https://example/Sx"
        page.state.specimen_data = {"uri": "https://example/Sx"}
        assert page.validatePage() is True
        # No warning fired
        assert warning_spy == []

    def test_passing_validate_forwards_uri(self, page, warning_spy):
        page.state.specimen_uri = "https://example/Sx"
        page.state.specimen_data = {"uri": "https://example/Sx"}
        page.validatePage()
        assert page._forwarded_specimen_uri == "https://example/Sx"

    def test_post_validate_can_block(self, page, warning_spy, monkeypatch):
        page.state.specimen_uri = "https://example/Sx"
        page.state.specimen_data = {"uri": "https://example/Sx"}
        monkeypatch.setattr(_NoUIPage, "_post_validate", lambda self: False)
        assert page.validatePage() is False

    def test_post_validate_block_does_not_forward(self, page, warning_spy, monkeypatch):
        page.state.specimen_uri = "https://example/Sx"
        page.state.specimen_data = {"uri": "https://example/Sx"}
        monkeypatch.setattr(_NoUIPage, "_post_validate", lambda self: False)
        page.validatePage()
        assert page._forwarded_specimen_uri is None


# ============================================================================
# _load_specimen_details state writes
# ============================================================================

class TestLoadSpecimenDetails:

    def test_writes_uri_and_data(self, page):
        metadata = {
            "uri": "https://dynamat.utep.edu/ontology#DYNML_SS316_0001",
            "file_path": "/tmp/x.ttl",
            # Pad to 10 keys so the "needs full load" branch is skipped.
            "k1": 1, "k2": 2, "k3": 3, "k4": 4, "k5": 5, "k6": 6,
            "k7": 7, "k8": 8,
        }
        page._load_specimen_details(metadata)
        assert page.state.specimen_uri == metadata["uri"]
        assert page.state.specimen_data is metadata

    def test_specimen_id_uses_dyn_property_when_present(self, page):
        metadata = {
            "uri": "https://dynamat.utep.edu/ontology#DYNML_SS316_0001",
            "file_path": "/tmp/x.ttl",
            "https://dynamat.utep.edu/ontology#hasSpecimenID": "DYNML-SS316-0001",
            "k1": 1, "k2": 2, "k3": 3, "k4": 4, "k5": 5, "k6": 6,
            "k7": 7,
        }
        page._load_specimen_details(metadata)
        assert page.state.specimen_id == "DYNML-SS316-0001"

    def test_specimen_id_falls_back_to_uri_fragment(self, page):
        metadata = {
            "uri": "https://dynamat.utep.edu/ontology#DYNML_SS316_0001",
            "file_path": "/tmp/x.ttl",
            "k1": 1, "k2": 2, "k3": 3, "k4": 4, "k5": 5, "k6": 6,
            "k7": 7, "k8": 8,
        }
        page._load_specimen_details(metadata)
        assert page.state.specimen_id == "DYNML_SS316_0001"

    def test_missing_uri_metadata_is_safe(self, page):
        page._load_specimen_details({"file_path": "/tmp/x.ttl"})
        # Nothing was assigned
        assert page.state.specimen_uri is None
        assert page.state.specimen_data is None

    def test_uri_change_triggers_on_specimen_changed_before_state_write(
        self, page, monkeypatch
    ):
        order: list[tuple[str, Any]] = []

        def _hook(self_inner, new_uri):
            # When the hook fires, state.specimen_uri must still hold
            # the OLD value (None on first selection).
            order.append(("hook", self_inner.state.specimen_uri, new_uri))

        monkeypatch.setattr(_NoUIPage, "_on_specimen_changed", _hook)

        metadata = {
            "uri": "https://dynamat.utep.edu/ontology#DYNML_SS316_0001",
            "file_path": "/tmp/x.ttl",
            "k1": 1, "k2": 2, "k3": 3, "k4": 4, "k5": 5, "k6": 6,
            "k7": 7, "k8": 8,
        }
        page._load_specimen_details(metadata)

        assert len(order) == 1
        # Hook saw the OLD specimen_uri (None) at call time
        assert order[0][1] is None
        # And received the NEW uri
        assert order[0][2] == metadata["uri"]
        # State now reflects the new uri
        assert page.state.specimen_uri == metadata["uri"]

    def test_same_uri_reselection_does_not_fire_hook(self, page, monkeypatch):
        calls = []
        monkeypatch.setattr(
            _NoUIPage, "_on_specimen_changed",
            lambda self, uri: calls.append(uri),
        )
        page.state.specimen_uri = "https://example/Sx"
        page._load_specimen_details({
            "uri": "https://example/Sx",
            "file_path": "/x",
            "k1": 1, "k2": 2, "k3": 3, "k4": 4, "k5": 5, "k6": 6,
            "k7": 7, "k8": 8,
        })
        assert calls == []

    def test_thin_metadata_triggers_full_load(self, page):
        """When metadata has fewer than 10 keys (and no file_path),
        the query_builder is asked to load the full instance."""
        page.query_builder = MagicMock()
        page.query_builder.load_full_instance_data.return_value = {
            "https://dynamat.utep.edu/ontology#hasSpecimenID": "DYNML-X-0001",
            "extra": 1,
        }
        page._load_specimen_details({"uri": "https://example/S1"})
        page.query_builder.load_full_instance_data.assert_called_once_with(
            "https://example/S1"
        )
        assert page.state.specimen_id == "DYNML-X-0001"


# ============================================================================
# Loading-finished dispatch
# ============================================================================

class TestLoadingFinished:

    def test_inject_extra_rows_invoked_with_count(self, page, monkeypatch):
        calls = []
        monkeypatch.setattr(
            _NoUIPage, "_inject_extra_rows",
            lambda self, n: calls.append(n),
        )
        page._on_loading_finished(7)
        assert calls == [7]

    def test_status_message_emitted(self, page, qtbot):
        with qtbot.waitSignal(page.status_message, timeout=1000) as blocker:
            page._on_loading_finished(3)
        assert "3" in blocker.args[0]


# ============================================================================
# Selection short-circuit
# ============================================================================

class TestSelectionShortCircuit:

    def test_special_selection_short_circuits_load(self, page, monkeypatch):
        load_calls = []
        monkeypatch.setattr(
            _NoUIPage, "_load_specimen_details",
            lambda self, data: load_calls.append(data),
        )
        monkeypatch.setattr(
            _NoUIPage, "_handle_special_selection",
            lambda self, data: True,
        )
        page._on_selection_changed({"uri": "https://example/X"})
        page._on_entity_selected({"uri": "https://example/X"})
        assert load_calls == []

    def test_special_selection_false_falls_through_to_load(self, page, monkeypatch):
        load_calls = []
        monkeypatch.setattr(
            _NoUIPage, "_load_specimen_details",
            lambda self, data: load_calls.append(data),
        )
        # Default handle_special_selection returns False — no monkeypatch needed
        meta = {"uri": "https://example/Y"}
        page._on_selection_changed(meta)
        assert load_calls == [meta]


# ============================================================================
# Error surfacing
# ============================================================================

class TestErrorSurfacing:

    def test_on_error_emits_status_signal(self, page, qtbot):
        with qtbot.waitSignal(page.status_message, timeout=1000) as blocker:
            page._on_error("disk full")
        assert "disk full" in blocker.args[0]
