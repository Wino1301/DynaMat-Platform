"""Unit tests for dynamat.gui.widgets.forms.individual_manager.

``IndividualManagerWidget`` is the catalog-individual editor for any
ontology class with named individuals (User, Material, etc). Tests
exercise:

- The four URI-generation strategies of :meth:`_generate_individual_uri`
  in priority order (``dyn:hasName`` → class-specific patterns →
  ``rdfs:label`` → first non-empty field → timestamp fallback).
- :meth:`_get_class_name` URI-to-local-name extraction.
- :meth:`_get_output_path` ``config.USER_INDIVIDUALS_DIR`` join.
- Construction populates the class selector against the real
  session ontology.
- The various toolbar action no-form / no-class guards open the
  documented QMessageBox dialogs (patched here to no-ops).
- :meth:`_strip_empty_provenanced_qvs` two-pass strip (widget-state
  Pass A + data-shape Pass B) and
  :meth:`_collect_missing_source_fields` post-strip validator —
  added 2026-05-23 to fix a save-blocked-on-untouched-row regression.
- URI Strategy 2C (PhaseDescription): composes
  ``dyn:PhaseDescription_{P1code}_{p1%}_{P2code}_{p2%}`` from the
  two phase materials' ``hasMaterialCode`` + volume fractions.
- URI Strategy 2D (SpecimenBatchID): sanitises ``hasBatchID`` into
  the URI local-name (class is in ``NO_CLASS_PREFIX_CLASSES`` so
  the result is ``dyn:BATCH_SS316_2025_01`` rather than
  ``dyn:SpecimenBatchID_BATCH_SS316_2025_01``).

Validates that:
- ``_get_class_name`` extracts the local name for full URIs
  (``#`` fragment) and prefixed forms (``dyn:User`` → ``"User"``);
  bare names pass through.
- ``_generate_individual_uri`` strategy 1 (``dyn:hasName``):
  underscore-normalises spaces and hyphens; prefers the prefixed
  key over the full-URI key when both are present.
- Strategy 2A (User): combines ``hasFirstName`` + ``hasLastName``
  with no separator.
- Strategy 2B (Material): uses ``hasMaterialCode``.
- Strategy 3 (rdfs:label): underscore-normalises spaces / hyphens.
- Strategy 4 (first non-empty string field): clipped to 20 chars
  and underscore-normalised.
- Strategy 5 (timestamp fallback): returns a class-prefixed
  ``dyn:<Class>_YYYYMMDD_HHMMSS``-shaped URI when nothing else
  matches.
- ``_get_output_path`` lowercases the class name and lands under
  ``config.USER_INDIVIDUALS_DIR``.
- Construction populates the class selector and sets the initial
  status text.
- ``new_individual`` / ``load_existing_individual`` / ``save_individual``
  guard rails open the documented popup when no class / form is
  selected (popups patched).
"""

from __future__ import annotations

from datetime import datetime

import pytest
from PyQt6.QtWidgets import QMessageBox

from dynamat.config import config
from dynamat.gui.widgets.forms.individual_manager import (
    IndividualManagerWidget,
)


_DYN = "https://dynamat.utep.edu/ontology#"


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def silence_messagebox(monkeypatch):
    """Patch every modal popup so guard-rail tests never block."""
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **kw: None)


@pytest.fixture
def widget(qtbot, ontology_manager, silence_messagebox):
    w = IndividualManagerWidget(ontology_manager)
    qtbot.addWidget(w)
    return w


# ============================================================================
# _get_class_name
# ============================================================================

class TestGetClassName:

    def test_full_uri_with_fragment(self, widget):
        assert widget._get_class_name(_DYN + "User") == "User"

    def test_prefixed_form(self, widget):
        assert widget._get_class_name("dyn:User") == "User"

    def test_bare_name_passes_through(self, widget):
        assert widget._get_class_name("User") == "User"


# ============================================================================
# _generate_individual_uri — strategy 1: dyn:hasName
# ============================================================================

class TestUriStrategyHasName:

    def test_prefixed_has_name(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "User", {"dyn:hasName": "John Doe"},
        )
        assert out == "dyn:User_John_Doe"

    def test_full_uri_has_name(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "User",
            {"https://dynamat.utep.edu/ontology#hasName": "Jane Smith"},
        )
        assert out == "dyn:User_Jane_Smith"

    def test_hyphens_normalised_to_underscores(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "Material", {"dyn:hasName": "Al-6061-T6"},
        )
        assert out == "dyn:Material_Al_6061_T6"

    def test_prefixed_form_wins_over_full_uri(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "User",
            {
                "dyn:hasName": "Pref",
                "https://dynamat.utep.edu/ontology#hasName": "Full",
            },
        )
        assert out == "dyn:User_Pref"

    def test_empty_has_name_falls_through(self, widget):
        # Empty hasName → falls to strategy 4 (first non-empty field)
        out = widget._generate_individual_uri(
            _DYN + "User",
            {"dyn:hasName": "", "rdfs:label": "Real Label"},
        )
        # Strategy 3 wins (rdfs:label) — not strategy 4
        assert out == "dyn:User_Real_Label"


# ============================================================================
# _generate_individual_uri — strategy 2A: User-specific (first + last)
# ============================================================================

class TestUriStrategyUser:

    def test_first_last_concat_without_separator(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "User",
            {"dyn:hasFirstName": "Erwin", "dyn:hasLastName": "Cazares"},
        )
        assert out == "dyn:User_ErwinCazares"

    def test_full_uri_fallback_for_user_keys(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "User",
            {
                "https://dynamat.utep.edu/ontology#hasFirstName": "Erwin",
                "https://dynamat.utep.edu/ontology#hasLastName": "Cazares",
            },
        )
        assert out == "dyn:User_ErwinCazares"

    def test_user_strategy_only_when_class_is_user(self, widget):
        # Same form_data on a Material class → user strategy NOT used
        out = widget._generate_individual_uri(
            _DYN + "Material",
            {"dyn:hasFirstName": "Erwin", "dyn:hasLastName": "Cazares"},
        )
        # Falls through to strategy 4 (first non-empty)
        assert "User_" not in out
        assert out.startswith("dyn:Material_")

    def test_missing_lastname_falls_through(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "User",
            {"dyn:hasFirstName": "Erwin"},  # no lastname
        )
        # Falls to strategy 4 — first non-empty string field
        assert out == "dyn:User_Erwin"


# ============================================================================
# _generate_individual_uri — strategy 2B: Material-specific (hasMaterialCode)
# ============================================================================

class TestUriStrategyMaterial:

    def test_material_code_prefixed(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "Material", {"dyn:hasMaterialCode": "AL6061T6"},
        )
        assert out == "dyn:AL6061T6"

    def test_material_code_full_uri(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "Material",
            {"https://dynamat.utep.edu/ontology#hasMaterialCode": "SS316"},
        )
        assert out == "dyn:SS316"

    def test_material_code_spaces_underscored(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "Material", {"dyn:hasMaterialCode": "AL 6061 T6"},
        )
        assert out == "dyn:AL_6061_T6"


# ============================================================================
# _generate_individual_uri — strategy 2C: PhaseDescription compose
# ============================================================================

class TestUriStrategyPhaseDescription:
    """Compose URI from 2 phase materials' hasMaterialCode + percentages.

    Looks up ``hasMaterialCode`` for each material via the session
    ontology graph, so these tests implicitly verify the lookup wire
    against the canonical Material individuals (SS316, A356, etc.).
    """

    def test_compose_from_prefixed_keys(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "PhaseDescription",
            {
                "dyn:hasPhase1Material": _DYN + "SS316",
                "dyn:hasPhase1VolumeFraction": 0.33,
                "dyn:hasPhase2Material": _DYN + "A356",
                "dyn:hasPhase2VolumeFraction": 0.66,
            },
        )
        assert out == "dyn:PhaseDescription_SS316_33_A356_66"

    def test_compose_from_full_uri_keys(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "PhaseDescription",
            {
                _DYN + "hasPhase1Material": _DYN + "SS316",
                _DYN + "hasPhase1VolumeFraction": 0.66,
                _DYN + "hasPhase2Material": _DYN + "A356",
                _DYN + "hasPhase2VolumeFraction": 0.33,
            },
        )
        assert out == "dyn:PhaseDescription_SS316_66_A356_33"

    def test_fraction_rounded_to_percent(self, widget):
        # 0.5 → 50, 0.5 → 50 (standard rounding); also asserts the
        # int(round(...)) path does not produce floats in the URI.
        out = widget._generate_individual_uri(
            _DYN + "PhaseDescription",
            {
                "dyn:hasPhase1Material": _DYN + "SS316",
                "dyn:hasPhase1VolumeFraction": 0.5,
                "dyn:hasPhase2Material": _DYN + "A356",
                "dyn:hasPhase2VolumeFraction": 0.5,
            },
        )
        assert out == "dyn:PhaseDescription_SS316_50_A356_50"

    def test_three_decimal_fraction_rounds(self, widget):
        # 0.333 → 33 (rounds to nearest int).
        out = widget._generate_individual_uri(
            _DYN + "PhaseDescription",
            {
                "dyn:hasPhase1Material": _DYN + "SS316",
                "dyn:hasPhase1VolumeFraction": 0.333,
                "dyn:hasPhase2Material": _DYN + "A356",
                "dyn:hasPhase2VolumeFraction": 0.667,
            },
        )
        assert out == "dyn:PhaseDescription_SS316_33_A356_67"

    def test_missing_phase1_falls_through(self, widget):
        # No phase 1 material → cannot compose; falls through to
        # Strategy 4 (first non-empty string field), which here picks
        # up the URI string in hasPhase2Material and clips/sanitises it.
        out = widget._generate_individual_uri(
            _DYN + "PhaseDescription",
            {
                "dyn:hasPhase2Material": _DYN + "A356",
                "dyn:hasPhase2VolumeFraction": 0.5,
            },
        )
        # Whatever falls through, must NOT be the composed shape.
        assert "PhaseDescription_" in out  # class-prefixed
        assert "_SS316_" not in out and "_A356_" not in out

    def test_unknown_material_uri_falls_back_to_local_name(self, widget):
        # An unknown material URI has no hasMaterialCode in the graph;
        # _material_code_for_uri returns the URI local-name as a
        # fallback so the URI still composes (no save abort).
        fake_uri = _DYN + "Al_NotInOntology"
        out = widget._generate_individual_uri(
            _DYN + "PhaseDescription",
            {
                "dyn:hasPhase1Material": fake_uri,
                "dyn:hasPhase1VolumeFraction": 0.5,
                "dyn:hasPhase2Material": _DYN + "A356",
                "dyn:hasPhase2VolumeFraction": 0.5,
            },
        )
        assert out == "dyn:PhaseDescription_Al_NotInOntology_50_A356_50"


# ============================================================================
# _generate_individual_uri — strategy 2D: SpecimenBatchID (hasBatchID)
# ============================================================================

class TestUriStrategyBatchID:
    """Sanitise hasBatchID into the URI local-name; no class prefix."""

    def test_basic_batch_id_sanitised(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "SpecimenBatchID",
            {"dyn:hasBatchID": "BATCH-SS316-2025-01"},
        )
        assert out == "dyn:BATCH_SS316_2025_01"

    def test_full_uri_key(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "SpecimenBatchID",
            {_DYN + "hasBatchID": "BATCH-A356-2025-01"},
        )
        assert out == "dyn:BATCH_A356_2025_01"

    def test_underscores_collapse(self, widget):
        # Multiple punctuation runs collapse to a single underscore.
        out = widget._generate_individual_uri(
            _DYN + "SpecimenBatchID",
            {"dyn:hasBatchID": "BATCH--SS316  2025--01"},
        )
        assert out == "dyn:BATCH_SS316_2025_01"

    def test_no_class_prefix_applied(self, widget):
        # SpecimenBatchID lives in NO_CLASS_PREFIX_CLASSES so the
        # class name is never prepended to the URI.
        out = widget._generate_individual_uri(
            _DYN + "SpecimenBatchID",
            {"dyn:hasBatchID": "B1"},
        )
        assert out == "dyn:B1"
        assert not out.startswith("dyn:SpecimenBatchID_")

    def test_missing_batch_id_falls_through(self, widget):
        # No hasBatchID → falls through to Strategy 3 (rdfs:label) or
        # later.  Form has rdfs:label "Tagged" → URI sanitised from there.
        out = widget._generate_individual_uri(
            _DYN + "SpecimenBatchID",
            {"rdfs:label": "Tagged"},
        )
        # Whatever the fallback picks, it must NOT be the strategy-2D shape.
        assert "Tagged" in out
        assert out != "dyn:Tagged_"  # sanity — not a malformed shape


# ============================================================================
# _generate_individual_uri — strategy 3: rdfs:label
# ============================================================================

class TestUriStrategyLabel:

    def test_prefixed_rdfs_label(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "Equipment", {"rdfs:label": "Incident Bar C350"},
        )
        assert out == "dyn:Equipment_Incident_Bar_C350"

    def test_full_uri_rdfs_label(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "Equipment",
            {"http://www.w3.org/2000/01/rdf-schema#label": "Test Bar"},
        )
        assert out == "dyn:Equipment_Test_Bar"

    def test_label_hyphens_normalised(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "Equipment", {"rdfs:label": "Bar-A-1"},
        )
        assert out == "dyn:Equipment_Bar_A_1"


# ============================================================================
# _generate_individual_uri — strategy 4: first non-empty string field
# ============================================================================

class TestUriStrategyFirstField:

    def test_uses_first_non_empty_string(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "Misc",
            {"dyn:hasFoo": "some value"},
        )
        # Strategy 4: clip to 20 chars, underscore-normalise
        assert out == "dyn:Misc_some_value"

    def test_clips_to_20_chars(self, widget):
        long_value = "x" * 50
        out = widget._generate_individual_uri(
            _DYN + "Misc", {"dyn:hasFoo": long_value},
        )
        # 20 x's plus the "dyn:Misc_" prefix
        assert out == "dyn:Misc_" + "x" * 20

    def test_skips_empty_string_fields(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "Misc",
            {"dyn:hasA": "", "dyn:hasB": "real"},
        )
        assert out == "dyn:Misc_real"

    def test_skips_whitespace_only_fields(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "Misc",
            {"dyn:hasA": "   ", "dyn:hasB": "real"},
        )
        assert out == "dyn:Misc_real"

    def test_skips_non_string_fields(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "Misc",
            {"dyn:hasNumeric": 42, "dyn:hasStr": "actual"},
        )
        assert out == "dyn:Misc_actual"


# ============================================================================
# _generate_individual_uri — strategy 5: timestamp fallback
# ============================================================================

class TestUriStrategyTimestamp:

    def test_timestamp_when_no_other_strategy_matches(self, widget):
        # Form data has only non-string / empty fields
        out = widget._generate_individual_uri(
            _DYN + "Misc",
            {"dyn:hasNum": 42, "dyn:hasOther": ""},
        )
        assert out.startswith("dyn:Misc_")
        # Strip prefix, parse as timestamp
        suffix = out[len("dyn:Misc_"):]
        # YYYYMMDD_HHMMSS = 15 chars
        assert len(suffix) == 15
        # Roughly matches the current timestamp (allow drift in seconds)
        parsed = datetime.strptime(suffix, "%Y%m%d_%H%M%S")
        delta = abs((datetime.now() - parsed).total_seconds())
        assert delta < 10  # within 10 seconds

    def test_empty_form_data_timestamp(self, widget):
        out = widget._generate_individual_uri(_DYN + "Misc", {})
        assert out.startswith("dyn:Misc_")


# ============================================================================
# _get_output_path
# ============================================================================

class TestGetOutputPath:

    def test_returns_path_in_user_individuals_dir(self, widget):
        path = widget._get_output_path(_DYN + "Material")
        assert path.parent == config.USER_INDIVIDUALS_DIR

    def test_class_name_lowercased(self, widget):
        path = widget._get_output_path(_DYN + "Material")
        assert path.name == "material_individuals.ttl"

    def test_prefixed_form_input(self, widget):
        path = widget._get_output_path("dyn:User")
        assert path.name == "user_individuals.ttl"


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_class_combo_populated(self, widget):
        # Placeholder at index 0, real classes after
        assert widget.class_combo.count() > 1
        assert widget.class_combo.itemText(0) == "Select a class..."

    def test_initial_status_text(self, widget):
        assert "Select a class" in widget.status_label.text()

    def test_initial_state_flags(self, widget):
        assert widget.current_class_uri is None
        assert widget.current_form_widget is None
        assert widget.current_individual_uri is None
        assert widget.is_edit_mode is False
        assert widget.delete_action.isVisible() is False


# ============================================================================
# Guard rails
# ============================================================================

class TestGuardRails:

    def test_new_individual_without_form_warns(self, widget, monkeypatch):
        calls = []
        monkeypatch.setattr(
            QMessageBox, "warning",
            lambda *a, **kw: calls.append(a),
        )
        widget.new_individual()  # No form yet
        assert calls  # Warning fired

    def test_save_individual_without_form_warns(self, widget, monkeypatch):
        calls = []
        monkeypatch.setattr(
            QMessageBox, "warning",
            lambda *a, **kw: calls.append(a),
        )
        widget.save_individual()
        assert calls

    def test_load_existing_without_class_warns(self, widget, monkeypatch):
        calls = []
        monkeypatch.setattr(
            QMessageBox, "warning",
            lambda *a, **kw: calls.append(a),
        )
        widget.load_existing_individual()  # No class selected
        assert calls


# ============================================================================
# Strip empty provenanced QVs + missing-source validator
# ============================================================================

def _make_cousin(qtbot, property_uri, *, value=0.0, uncertainty=0.0,
                 source="", citation=""):
    """Build a :class:`ProvenancedQuantityValueWidget` at the given URI.

    Optional keyword args drive the widget into a non-default state on
    each editable axis the helpers care about — value, uncertainty,
    source category, citation.
    """
    from types import SimpleNamespace
    from dynamat.gui.widgets.base.provenanced_quantity_value_widget import (
        ProvenancedQuantityValueWidget,
    )

    units = [
        SimpleNamespace(
            symbol="mm",
            uri="http://qudt.org/vocab/unit/MilliM",
            name="millimeter",
        )
    ]
    w = ProvenancedQuantityValueWidget(
        default_unit="http://qudt.org/vocab/unit/MilliM",
        available_units=units,
        property_uri=property_uri,
        show_uncertainty=True,
    )
    qtbot.addWidget(w)

    if value != 0.0:
        w.value_spinbox.setValue(value)
    if uncertainty != 0.0:
        w.uncertainty_spinbox.setValue(uncertainty)
    if source:
        idx = w.source_combo.findData(source)
        if idx >= 0:
            w.source_combo.setCurrentIndex(idx)
    if citation:
        w.citation_edit.setText(citation)
    return w


def _make_form_container(qtbot, widget, cousins):
    """Attach *cousins* under a fresh container set as ``current_form_widget``.

    Replicates the shape the helpers expect: a QWidget whose
    ``findChildren(ProvenancedQuantityValueWidget)`` walk returns the
    cousin set under test, without standing up the full form-builder.
    """
    from PyQt6.QtWidgets import QWidget, QVBoxLayout

    container = QWidget()
    layout = QVBoxLayout()
    container.setLayout(layout)
    for c in cousins:
        layout.addWidget(c)
    qtbot.addWidget(container)
    widget.current_form_widget = container
    return container


def _qv(value=0.0, *, source=None, uncertainty=None):
    """Build a getData-shaped QV dict for direct strip / validator input."""
    entry = {
        "value": value,
        "unit": "http://qudt.org/vocab/unit/MilliM",
        "unit_symbol": "mm",
        "quantity_kind": None,
        "pattern": "quantity_value",
        "uncertainty": uncertainty,
    }
    if source is not None:
        entry["source"] = source
    return entry


class TestStripEmptyProvenancedQvs:
    """Pass A (widget-state) + Pass B (data-shape) drop the right keys."""

    def test_pass_a_drops_default_cousin(self, qtbot, widget):
        uri = _DYN + "hasDensity"
        cousin = _make_cousin(qtbot, uri)  # All defaults — is_empty() True
        _make_form_container(qtbot, widget, [cousin])

        data = {uri: _qv(value=0.0)}
        out = widget._strip_empty_provenanced_qvs(data)

        assert uri not in out

    def test_pass_b_drops_zero_no_source_when_widget_not_empty(
        self, qtbot, widget
    ):
        # Widget shows non-default citation so is_empty() returns False;
        # data entry still has value=0 + no source, so Pass B fires.
        uri = _DYN + "hasWaveSpeed"
        cousin = _make_cousin(qtbot, uri, citation="stale")
        _make_form_container(qtbot, widget, [cousin])
        assert cousin.is_empty() is False  # Sanity — Pass A would skip.

        data = {uri: _qv(value=0.0)}
        out = widget._strip_empty_provenanced_qvs(data)

        assert uri not in out

    def test_non_provenanced_key_passes_through(self, qtbot, widget):
        # A literal-string property (e.g. hasMaterialCode) has no cousin
        # widget on the form, so neither pass touches its key.
        cousins_uri = _DYN + "hasDensity"
        cousin = _make_cousin(qtbot, cousins_uri)
        _make_form_container(qtbot, widget, [cousin])

        literal_uri = _DYN + "hasMaterialCode"
        data = {literal_uri: "AL6061T6"}
        out = widget._strip_empty_provenanced_qvs(data)

        assert out[literal_uri] == "AL6061T6"

    def test_filled_entry_with_source_is_preserved(self, qtbot, widget):
        uri = _DYN + "hasDensity"
        cousin = _make_cousin(qtbot, uri, value=2.7, source="Literature")
        _make_form_container(qtbot, widget, [cousin])

        data = {uri: _qv(value=2.7, source="Literature", uncertainty=0.027)}
        out = widget._strip_empty_provenanced_qvs(data)

        assert uri in out
        assert out[uri]["value"] == pytest.approx(2.7)
        assert out[uri]["source"] == "Literature"

    def test_nonzero_value_without_source_kept_by_pass_b(
        self, qtbot, widget
    ):
        # Pass B targets value==0 AND no source.  A nonzero value with
        # no source is the validator's job to flag (kept here for
        # _collect_missing_source_fields to surface), so the strip
        # leaves it alone.
        uri = _DYN + "hasDensity"
        cousin = _make_cousin(qtbot, uri, value=2.7)
        _make_form_container(qtbot, widget, [cousin])

        data = {uri: _qv(value=2.7)}  # No source
        out = widget._strip_empty_provenanced_qvs(data)

        assert uri in out

    def test_empty_form_widget_returns_data_unchanged(self, widget):
        widget.current_form_widget = None
        data = {"x": 1, "y": 2}
        assert widget._strip_empty_provenanced_qvs(data) == data


class TestCollectMissingSourceFields:
    """Validator only fires on URIs that survived the strip."""

    def test_uri_absent_from_data_never_flagged(self, qtbot, widget):
        # Cousin exists on the form but its property was stripped out
        # of `data` already — no source required.
        uri = _DYN + "hasDensity"
        cousin = _make_cousin(qtbot, uri)
        _make_form_container(qtbot, widget, [cousin])

        missing = widget._collect_missing_source_fields(data={})
        assert missing == []

    def test_kept_entry_without_source_is_flagged(self, qtbot, widget):
        uri = _DYN + "hasDensity"
        cousin = _make_cousin(qtbot, uri, value=2.7)
        _make_form_container(qtbot, widget, [cousin])

        data = {uri: _qv(value=2.7)}  # No source
        missing = widget._collect_missing_source_fields(data)

        assert missing == ["hasDensity"]

    def test_kept_entry_with_source_is_not_flagged(self, qtbot, widget):
        uri = _DYN + "hasDensity"
        cousin = _make_cousin(qtbot, uri, value=2.7, source="Literature")
        _make_form_container(qtbot, widget, [cousin])

        data = {uri: _qv(value=2.7, source="Literature")}
        missing = widget._collect_missing_source_fields(data)

        assert missing == []

    def test_empty_data_returns_empty_list(self, qtbot, widget):
        uri = _DYN + "hasDensity"
        cousin = _make_cousin(qtbot, uri, value=2.7)
        _make_form_container(qtbot, widget, [cousin])

        assert widget._collect_missing_source_fields(data={}) == []

    def test_mixed_set_flags_only_unsourced_survivors(self, qtbot, widget):
        # Three cousins: one stripped (absent from data), one sourced
        # (kept, source set), one un-sourced (kept, no source).  Only
        # the last gets flagged.
        u_stripped = _DYN + "hasMeltingPoint"
        u_sourced = _DYN + "hasElasticModulus"
        u_unsourced = _DYN + "hasWaveSpeed"

        cousins = [
            _make_cousin(qtbot, u_stripped),  # default → not in data
            _make_cousin(qtbot, u_sourced, value=70000, source="Literature"),
            _make_cousin(qtbot, u_unsourced, value=5000),
        ]
        _make_form_container(qtbot, widget, cousins)

        data = {
            u_sourced: _qv(value=70000, source="Literature"),
            u_unsourced: _qv(value=5000),
        }
        missing = widget._collect_missing_source_fields(data)
        assert missing == ["hasWaveSpeed"]
