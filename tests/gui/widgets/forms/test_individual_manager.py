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
  Pass A + data-shape Pass B) and the post-strip source check over the
  form's provenanced widgets
  (:func:`dynamat.ontology.catalog.missing_source_fields`, which the
  catalog save service runs) — added 2026-05-23 to fix a
  save-blocked-on-untouched-row regression.
  An engine-filled cousin (``setSource("Computed")``, e.g. the Bar's
  read-only ``dyn:hasOriginalCrossSection``) survives the strip and is
  not flagged, read through its own ``getData`` (finding H9).
- URI Strategy 2C (PhaseDescription): composes
  ``dyn:PhaseDescription_{P1code}_{p1%}_{P2code}_{p2%}`` from the
  two phase materials' ``hasMaterialCode`` + volume fractions.
- URI Strategy 2 (PulseShaperDisc): composes
  ``dyn:PulseShaper_{MaterialCode}_{int(diameter_mm)}mm_{int(thickness_mm*1000)}um``
  from ``hasMaterial`` -> ``hasMaterialCode`` + diameter + thickness
  QV dicts.  Mixed-unit naming keeps both segments integer-clean.
- URI Strategy 2 (IncidentBar / StrikerBar / TransmissionBar):
  composes ``dyn:{ClassName}_{MaterialCode}_{length_imperial}_{diameter_imperial}``
  with length in ft when integer-feet else inches, and diameter as
  4-digit zero-padded thousandths-of-inch.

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
from dynamat.ontology import catalog


_DYN = "https://dynamat.utep.edu/ontology#"


# ============================================================================
# Fixtures
# ============================================================================

def _conflict(widget, form_data):
    """The save's bounds guard for the widget's class and loaded entry."""
    return catalog.conflicting_bounds_card(
        widget.ontology_manager, widget.current_class_uri, form_data,
        widget.current_individual_uri,
    )


def _missing(widget, data):
    """The save's source check over the form's provenanced widgets."""
    return catalog.missing_source_fields(data, widget._provenanced_uris())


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
        # Material is in NO_CLASS_PREFIX_CLASSES — no class prefix.
        out = widget._generate_individual_uri(
            _DYN + "Material", {"dyn:hasName": "Al-6061-T6"},
        )
        assert out == "dyn:Al_6061_T6"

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
        # Same form_data on a Material class → user strategy NOT used.
        # Material is in NO_CLASS_PREFIX_CLASSES, so the URI is the
        # bare sanitised first-non-empty field (Strategy 4): "Erwin".
        out = widget._generate_individual_uri(
            _DYN + "Material",
            {"dyn:hasFirstName": "Erwin", "dyn:hasLastName": "Cazares"},
        )
        assert "User_" not in out
        assert out == "dyn:Erwin"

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
# _generate_individual_uri — strategy 2: PulseShaperDisc compose
# ============================================================================

class TestUriStrategyPulseShaper:
    """Compose URI from hasMaterial → hasMaterialCode + integer mm
    diameter + integer µm thickness.

    Diameter is taken from a QV dict and rounded to integer mm;
    thickness is taken from a QV dict (form default unit MilliM) and
    multiplied by 1000 to integer µm.  The mixed-unit convention keeps
    both segments clean integers since pulse shapers are sub-mm thick
    and the existing label fixtures use inch-derived diameters that
    round cleanly to 3mm.
    """

    @pytest.fixture
    def _diameter_qv(self):
        return {
            "pattern": "quantity_value",
            "value": 3.0,
            "unit": "http://qudt.org/vocab/unit/MilliM",
            "quantity_kind": "http://qudt.org/vocab/quantitykind/Length",
        }

    def test_compose_from_prefixed_keys(self, widget, _diameter_qv):
        out = widget._generate_individual_uri(
            _DYN + "PulseShaperDisc",
            {
                "dyn:hasMaterial": _DYN + "CU101",
                "dyn:hasOriginalDiameter": _diameter_qv,
                "dyn:hasThickness": {
                    "pattern": "quantity_value",
                    "value": 0.381,
                    "unit": "http://qudt.org/vocab/unit/MilliM",
                    "quantity_kind": "http://qudt.org/vocab/quantitykind/Length",
                },
            },
        )
        assert out == "dyn:PulseShaper_CU101_3mm_381um"

    def test_compose_from_full_uri_keys(self, widget, _diameter_qv):
        out = widget._generate_individual_uri(
            _DYN + "PulseShaperDisc",
            {
                _DYN + "hasMaterial": _DYN + "CU101",
                _DYN + "hasOriginalDiameter": _diameter_qv,
                _DYN + "hasThickness": {
                    "pattern": "quantity_value",
                    "value": 0.508,
                    "unit": "http://qudt.org/vocab/unit/MilliM",
                    "quantity_kind": "http://qudt.org/vocab/quantitykind/Length",
                },
            },
        )
        assert out == "dyn:PulseShaper_CU101_3mm_508um"

    def test_thickness_micrometre_rounding(self, widget, _diameter_qv):
        # 0.635 mm -> 635 um exact.
        out = widget._generate_individual_uri(
            _DYN + "PulseShaperDisc",
            {
                "dyn:hasMaterial": _DYN + "CU101",
                "dyn:hasOriginalDiameter": _diameter_qv,
                "dyn:hasThickness": {
                    "pattern": "quantity_value",
                    "value": 0.635,
                    "unit": "http://qudt.org/vocab/unit/MilliM",
                    "quantity_kind": "http://qudt.org/vocab/quantitykind/Length",
                },
            },
        )
        assert out == "dyn:PulseShaper_CU101_3mm_635um"

    def test_scalar_value_also_accepted(self, widget):
        # Form-data dicts produced by programmatic callers may bypass
        # the QV dict shape and supply bare floats.  Accept both.
        out = widget._generate_individual_uri(
            _DYN + "PulseShaperDisc",
            {
                "dyn:hasMaterial": _DYN + "CU101",
                "dyn:hasOriginalDiameter": 3.0,
                "dyn:hasThickness": 0.381,
            },
        )
        assert out == "dyn:PulseShaper_CU101_3mm_381um"

    def test_missing_thickness_falls_through(self, widget, _diameter_qv):
        # No thickness → cannot compose; falls through to Strategy 4
        # (first non-empty string field), which picks the material URI.
        out = widget._generate_individual_uri(
            _DYN + "PulseShaperDisc",
            {
                "dyn:hasMaterial": _DYN + "CU101",
                "dyn:hasOriginalDiameter": _diameter_qv,
            },
        )
        assert "PulseShaper_" in out  # class-prefixed
        assert "_3mm_" not in out  # composed form NOT produced

    def test_missing_material_falls_through(self, widget, _diameter_qv):
        out = widget._generate_individual_uri(
            _DYN + "PulseShaperDisc",
            {
                "dyn:hasOriginalDiameter": _diameter_qv,
                "dyn:hasThickness": 0.381,
            },
        )
        assert "PulseShaper_" in out
        assert "_3mm_" not in out

    def test_non_numeric_diameter_falls_through(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "PulseShaperDisc",
            {
                "dyn:hasMaterial": _DYN + "CU101",
                "dyn:hasOriginalDiameter": "not-a-number",
                "dyn:hasThickness": 0.381,
            },
        )
        assert "PulseShaper_" in out
        assert "_3mm_" not in out

    def test_unknown_material_uri_falls_back_to_local_name(
        self, widget, _diameter_qv,
    ):
        # An unknown material URI has no hasMaterialCode in the graph;
        # _material_code_for_uri returns the URI local-name as a fallback
        # so the URI still composes (no save abort).
        fake_uri = _DYN + "ExoticAlloy_42"
        out = widget._generate_individual_uri(
            _DYN + "PulseShaperDisc",
            {
                "dyn:hasMaterial": fake_uri,
                "dyn:hasOriginalDiameter": _diameter_qv,
                "dyn:hasThickness": 0.381,
            },
        )
        assert out == "dyn:PulseShaper_ExoticAlloy_42_3mm_381um"

    def test_composed_uri_wins_over_typed_label(
        self, widget, _diameter_qv, qtbot,
    ):
        """Strategy 2 must beat Strategy 0 (the RDF Metadata label).
        Regression for 2026-05-26: the first PulseShaper authored
        through the editor got ``dyn:PulseShaper_testing_pulse_shaper_indv_manager``
        because Strategy 0 fired before Strategy 2.  Class-specific
        composition is canonical; the label is fallback only."""
        from PyQt6.QtWidgets import QLineEdit
        widget.label_edit = QLineEdit()
        qtbot.addWidget(widget.label_edit)
        widget.label_edit.setText("testing pulse shaper indv manager")
        out = widget._generate_individual_uri(
            _DYN + "PulseShaperDisc",
            {
                "dyn:hasMaterial": _DYN + "CU101",
                "dyn:hasOriginalDiameter": _diameter_qv,
                "dyn:hasThickness": 0.381,
            },
        )
        assert out == "dyn:PulseShaper_CU101_3mm_381um"

    def test_label_wins_when_class_specific_fields_incomplete(
        self, widget, _diameter_qv, qtbot,
    ):
        """Counterpart to the above: when Strategy 2 cannot compose
        (here: thickness missing), Strategy 0 takes over and produces
        a label-derived URI rather than falling all the way through
        to Strategy 4."""
        from PyQt6.QtWidgets import QLineEdit
        widget.label_edit = QLineEdit()
        qtbot.addWidget(widget.label_edit)
        widget.label_edit.setText("Prototype Shaper")
        out = widget._generate_individual_uri(
            _DYN + "PulseShaperDisc",
            {
                "dyn:hasMaterial": _DYN + "CU101",
                "dyn:hasOriginalDiameter": _diameter_qv,
                # No thickness — Strategy 2 falls through.
            },
        )
        assert out == "dyn:PulseShaper_Prototype_Shaper"


# ============================================================================
# _generate_individual_uri — strategy 2: JCParameterBounds
# ============================================================================

class TestUriStrategyJCBounds:
    """Compose URI from the bounds identity, keyed on the material's URI
    local-name (NOT hasMaterialCode).

    Level 2 (``hasTargetMaterial`` set) → ``dyn:{TargetLocalName}_JCBounds``;
    Level 1 (``hasMaterialClass`` only) → ``dyn:{ClassLocalName}JCBounds``.
    The local-name keying is deliberate: ``Al6061_T6``'s material code is
    ``AL6061T6`` but the shipped card is ``dyn:Al6061_T6_JCBounds``, so the
    local name reproduces all three Level-2 fixtures exactly while code
    would not.  Class is in ``NO_CLASS_PREFIX_CLASSES`` so no class prefix.
    """

    def test_level2_a356(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "JCParameterBounds",
            {_DYN + "hasTargetMaterial": _DYN + "A356"},
        )
        assert out == "dyn:A356_JCBounds"

    def test_level2_al6061_uses_local_name_not_code(self, widget):
        # hasMaterialCode for Al6061_T6 is "AL6061T6"; the URI must use
        # the local name so it matches the shipped dyn:Al6061_T6_JCBounds.
        out = widget._generate_individual_uri(
            _DYN + "JCParameterBounds",
            {_DYN + "hasTargetMaterial": _DYN + "Al6061_T6"},
        )
        assert out == "dyn:Al6061_T6_JCBounds"

    def test_target_wins_over_material_class(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "JCParameterBounds",
            {
                _DYN + "hasTargetMaterial": _DYN + "SS316",
                _DYN + "hasMaterialClass": _DYN + "SteelAlloy",
            },
        )
        assert out == "dyn:SS316_JCBounds"

    def test_level1_material_class_only(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "JCParameterBounds",
            {_DYN + "hasMaterialClass": _DYN + "Metal"},
        )
        assert out == "dyn:MetalJCBounds"

    def test_prefixed_key_composes(self, widget):
        # Object-combo values are always full URIs; only the form-data
        # *key* varies between prefixed and full forms (handled by _kv).
        out = widget._generate_individual_uri(
            _DYN + "JCParameterBounds",
            {"dyn:hasTargetMaterial": _DYN + "A356"},
        )
        assert out == "dyn:A356_JCBounds"

    def test_no_identity_falls_through(self, widget):
        # Neither identity field set → cannot compose; must not crash and
        # must not produce a *_JCBounds composed URI.
        out = widget._generate_individual_uri(
            _DYN + "JCParameterBounds",
            {_DYN + "hasJCYieldStrength": {"lower_bound": 100.0, "upper_bound": 500.0}},
        )
        assert "_JCBounds" not in out


# ============================================================================
# The bounds guard (catalog.conflicting_bounds_card) — one Level-2 set per material
# ============================================================================

# The A356 / SS316 bounds cards are user-contributed individuals: without
# the user-data tree the "blocks" tests fail and the "allowed" tests pass
# for the wrong reason (nothing exists to conflict with).
@pytest.mark.usefixtures("require_user_materials")
class TestDuplicateBoundsGuard:
    """Block a second JCParameterBounds card for an already-targeted material.

    Reads the session ontology graph for existing ``dyn:hasTargetMaterial``
    links, so these tests rely on the migrated Level-2 cards (A356, SS316,
    Al6061-T6) being present in the loaded user catalog.
    """

    def _set(self, widget, *, edit_uri):
        widget.current_class_uri = _DYN + "JCParameterBounds"
        widget.current_individual_uri = edit_uri  # None == new save
        widget.is_edit_mode = edit_uri is not None

    def test_new_save_for_existing_target_blocks(self, widget):
        # A new card for A356 must be caught even though its derived URI
        # equals the existing card's URI (would otherwise overwrite it).
        self._set(widget, edit_uri=None)
        conflict = _conflict(widget, 
            {_DYN + "hasTargetMaterial": _DYN + "A356"}
        )
        assert conflict == _DYN + "A356_JCBounds"

    def test_new_save_for_unclaimed_target_allowed(self, widget):
        self._set(widget, edit_uri=None)
        conflict = _conflict(widget, 
            {_DYN + "hasTargetMaterial": _DYN + "Ti6Al4V"}
        )
        assert conflict is None

    def test_editing_own_card_allowed(self, widget):
        # Re-saving the loaded A356 card keeps its own target — not a conflict.
        self._set(widget, edit_uri="dyn:A356_JCBounds")
        conflict = _conflict(widget, 
            {_DYN + "hasTargetMaterial": _DYN + "A356"}
        )
        assert conflict is None

    def test_retarget_to_claimed_material_blocks(self, widget):
        # Editing A356's card but pointing it at SS316 (owned by another
        # card) must block.
        self._set(widget, edit_uri="dyn:A356_JCBounds")
        conflict = _conflict(widget, 
            {_DYN + "hasTargetMaterial": _DYN + "SS316"}
        )
        assert conflict == _DYN + "SS316_JCBounds"

    def test_no_target_returns_none(self, widget):
        # A card with no target (e.g. a Level-1 fallback) is never flagged.
        self._set(widget, edit_uri=None)
        assert _conflict(widget, {}) is None

    def test_non_bounds_class_returns_none(self, widget):
        widget.current_class_uri = _DYN + "Material"
        widget.current_individual_uri = None
        assert _conflict(widget, 
            {_DYN + "hasTargetMaterial": _DYN + "A356"}
        ) is None


# ============================================================================
# _generate_individual_uri — strategy 2: Bar (Incident / Striker / Transmission)
# ============================================================================

class TestUriStrategyBar:
    """Compose URI from material code + imperial length + 4-digit
    thousandths-of-inch diameter for the three Bar subclasses.

    The lab catalogues bars by their order specs (length in feet or
    inches, diameter in fractional inches) and the imperial form
    keeps continuity with the pre-catalog-editor convention.  Length
    crosses over to feet when the inch count is divisible by 12 (8ft,
    6ft); otherwise it stays in inches (12in, 18in).  Diameter always
    renders as 4-digit zero-padded thousandths so ``0.375in`` becomes
    ``0375in`` regardless of input precision.
    """

    @pytest.fixture
    def _bar_diameter_qv(self):
        # 9.525 mm = 0.375 in = 375 thousandths -> "0375in"
        return {
            "pattern": "quantity_value",
            "value": 9.525,
            "unit": "http://qudt.org/vocab/unit/MilliM",
            "quantity_kind": "http://qudt.org/vocab/quantitykind/Length",
        }

    def _length_qv(self, mm: float):
        return {
            "pattern": "quantity_value",
            "value": mm,
            "unit": "http://qudt.org/vocab/unit/MilliM",
            "quantity_kind": "http://qudt.org/vocab/quantitykind/Length",
        }

    def test_incident_bar_8ft(self, widget, _bar_diameter_qv, require_user_materials):
        out = widget._generate_individual_uri(
            _DYN + "IncidentBar",
            {
                "dyn:hasMaterial": _DYN + "C350_Maraging",
                "dyn:hasOriginalDiameter": _bar_diameter_qv,
                "dyn:hasOriginalLength": self._length_qv(2438.4),  # 8ft
            },
        )
        assert out == "dyn:IncidentBar_SC350_8ft_0375in"

    def test_transmission_bar_6ft(self, widget, _bar_diameter_qv, require_user_materials):
        out = widget._generate_individual_uri(
            _DYN + "TransmissionBar",
            {
                "dyn:hasMaterial": _DYN + "C350_Maraging",
                "dyn:hasOriginalDiameter": _bar_diameter_qv,
                "dyn:hasOriginalLength": self._length_qv(1828.8),  # 6ft
            },
        )
        assert out == "dyn:TransmissionBar_SC350_6ft_0375in"

    def test_striker_bar_12in(self, widget, _bar_diameter_qv, require_user_materials):
        out = widget._generate_individual_uri(
            _DYN + "StrikerBar",
            {
                "dyn:hasMaterial": _DYN + "C350_Maraging",
                "dyn:hasOriginalDiameter": _bar_diameter_qv,
                "dyn:hasOriginalLength": self._length_qv(304.8),  # 12in
            },
        )
        assert out == "dyn:StrikerBar_SC350_12in_0375in"

    def test_striker_bar_18in_stays_in_inches(
        self, widget, _bar_diameter_qv, require_user_materials,
    ):
        # 18 in is NOT a multiple of 12 - stays in inches, not 1.5ft.
        out = widget._generate_individual_uri(
            _DYN + "StrikerBar",
            {
                "dyn:hasMaterial": _DYN + "C350_Maraging",
                "dyn:hasOriginalDiameter": _bar_diameter_qv,
                "dyn:hasOriginalLength": self._length_qv(457.2),  # 18in
            },
        )
        assert out == "dyn:StrikerBar_SC350_18in_0375in"

    def test_scalar_values_also_accepted(self, widget, require_user_materials):
        # Bare floats (programmatic callers) also work.
        out = widget._generate_individual_uri(
            _DYN + "IncidentBar",
            {
                "dyn:hasMaterial": _DYN + "C350_Maraging",
                "dyn:hasOriginalDiameter": 9.525,
                "dyn:hasOriginalLength": 2438.4,
            },
        )
        assert out == "dyn:IncidentBar_SC350_8ft_0375in"

    def test_composed_uri_wins_over_typed_label(
        self, widget, _bar_diameter_qv, qtbot, require_user_materials,
    ):
        """Strategy 2 must beat Strategy 0 (the RDF Metadata label).
        Same regression guard as TestUriStrategyPulseShaper —
        canonical pattern is the source of truth."""
        from PyQt6.QtWidgets import QLineEdit
        widget.label_edit = QLineEdit()
        qtbot.addWidget(widget.label_edit)
        widget.label_edit.setText("the long bar")
        out = widget._generate_individual_uri(
            _DYN + "IncidentBar",
            {
                "dyn:hasMaterial": _DYN + "C350_Maraging",
                "dyn:hasOriginalDiameter": _bar_diameter_qv,
                "dyn:hasOriginalLength": self._length_qv(2438.4),
            },
        )
        assert out == "dyn:IncidentBar_SC350_8ft_0375in"

    def test_missing_length_falls_through(self, widget, _bar_diameter_qv):
        out = widget._generate_individual_uri(
            _DYN + "IncidentBar",
            {
                "dyn:hasMaterial": _DYN + "C350_Maraging",
                "dyn:hasOriginalDiameter": _bar_diameter_qv,
            },
        )
        assert "_8ft_" not in out and "_0375in" not in out

    def test_missing_material_falls_through(self, widget, _bar_diameter_qv):
        out = widget._generate_individual_uri(
            _DYN + "IncidentBar",
            {
                "dyn:hasOriginalDiameter": _bar_diameter_qv,
                "dyn:hasOriginalLength": self._length_qv(2438.4),
            },
        )
        assert "_8ft_" not in out and "_0375in" not in out

    def test_non_numeric_diameter_falls_through(self, widget):
        out = widget._generate_individual_uri(
            _DYN + "IncidentBar",
            {
                "dyn:hasMaterial": _DYN + "C350_Maraging",
                "dyn:hasOriginalDiameter": "not-a-number",
                "dyn:hasOriginalLength": self._length_qv(2438.4),
            },
        )
        assert "_8ft_" not in out

    def test_unknown_material_uri_falls_back_to_local_name(
        self, widget, _bar_diameter_qv,
    ):
        fake_uri = _DYN + "ExoticAlloy_42"
        out = widget._generate_individual_uri(
            _DYN + "IncidentBar",
            {
                "dyn:hasMaterial": fake_uri,
                "dyn:hasOriginalDiameter": _bar_diameter_qv,
                "dyn:hasOriginalLength": self._length_qv(2438.4),
            },
        )
        assert out == "dyn:IncidentBar_ExoticAlloy_42_8ft_0375in"

    def test_form_path_resolves_subclass_from_combo(
        self, widget, _bar_diameter_qv, qtbot, require_user_materials,
    ):
        """When the URI generator is invoked with parent ``dyn:Bar``
        (the class-selector entry shows only Bar, not the three
        subclasses), the {ClassName} URI segment comes from the
        Class Type combo's selection via _resolve_actual_class_uri.
        Mirrors the Material -> AluminiumAlloy / SteelAlloy / ...
        dispatch pattern.
        """
        from PyQt6.QtWidgets import QComboBox
        widget.class_type_combo = QComboBox()
        qtbot.addWidget(widget.class_type_combo)
        widget.class_type_combo.addItem("Striker Bar", _DYN + "StrikerBar")
        widget.class_type_combo.setCurrentIndex(0)
        out = widget._generate_individual_uri(
            _DYN + "Bar",
            {
                "dyn:hasMaterial": _DYN + "C350_Maraging",
                "dyn:hasOriginalDiameter": _bar_diameter_qv,
                "dyn:hasOriginalLength": self._length_qv(304.8),
            },
        )
        assert out == "dyn:StrikerBar_SC350_12in_0375in"

    def test_qv_value_in_inches_converted_to_mm(
        self, widget, qtbot, require_user_materials,
    ):
        """The user can pick a non-default unit on the diameter / length
        spinbox.  The URI generator must normalise to mm before the
        imperial-segment helpers run — otherwise an inch-input would
        be treated as mm and produce a wrong URI.

        Regression for 2026-05-26: the first Bar authored via the
        editor used the inch unit on both spinboxes; URI came out
        ``dyn:StrikerBar_SC350_0in_0015in`` because the generator
        treated 0.375 inch as 0.375 mm.  After the fix the URI is
        composed from the mm-converted values regardless of the unit
        the user picked.
        """
        from PyQt6.QtWidgets import QComboBox
        widget.class_type_combo = QComboBox()
        qtbot.addWidget(widget.class_type_combo)
        widget.class_type_combo.addItem("Striker Bar", _DYN + "StrikerBar")
        widget.class_type_combo.setCurrentIndex(0)
        inch_diam = {
            "pattern": "quantity_value",
            "value": 0.375,
            "unit": "http://qudt.org/vocab/unit/IN",
            "quantity_kind": "http://qudt.org/vocab/quantitykind/Length",
        }
        inch_length = {
            "pattern": "quantity_value",
            "value": 9.0,
            "unit": "http://qudt.org/vocab/unit/IN",
            "quantity_kind": "http://qudt.org/vocab/quantitykind/Length",
        }
        out = widget._generate_individual_uri(
            _DYN + "Bar",
            {
                "dyn:hasMaterial": _DYN + "C350_Maraging",
                "dyn:hasOriginalDiameter": inch_diam,
                "dyn:hasOriginalLength": inch_length,
            },
        )
        assert out == "dyn:StrikerBar_SC350_9in_0375in"

    def test_form_path_falls_through_when_combo_not_set(
        self, widget, _bar_diameter_qv,
    ):
        """Parent ``dyn:Bar`` without a class-type combo means the URI
        composer cannot pick a subclass; should fall through to label
        / fallback strategies rather than emit ``dyn:Bar_...``."""
        out = widget._generate_individual_uri(
            _DYN + "Bar",
            {
                "dyn:hasMaterial": _DYN + "C350_Maraging",
                "dyn:hasOriginalDiameter": _bar_diameter_qv,
                "dyn:hasOriginalLength": self._length_qv(2438.4),
            },
        )
        # Composed bar form NOT produced.
        assert "_8ft_0375in" not in out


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

    def test_class_combo_populated(self, widget, require_user_materials):
        # Placeholder at index 0, real classes after. The class selector
        # lists classes that have individuals; without user-data individuals
        # (e.g. on CI) only the placeholder remains.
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
        # source check to surface), so the strip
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

        missing = _missing(widget, {})
        assert missing == []

    def test_kept_entry_without_source_is_flagged(self, qtbot, widget):
        uri = _DYN + "hasDensity"
        cousin = _make_cousin(qtbot, uri, value=2.7)
        _make_form_container(qtbot, widget, [cousin])

        data = {uri: _qv(value=2.7)}  # No source
        missing = _missing(widget, data)

        assert missing == ["hasDensity"]

    def test_kept_entry_with_source_is_not_flagged(self, qtbot, widget):
        uri = _DYN + "hasDensity"
        cousin = _make_cousin(qtbot, uri, value=2.7, source="Literature")
        _make_form_container(qtbot, widget, [cousin])

        data = {uri: _qv(value=2.7, source="Literature")}
        missing = _missing(widget, data)

        assert missing == []

    def test_empty_data_returns_empty_list(self, qtbot, widget):
        uri = _DYN + "hasDensity"
        cousin = _make_cousin(qtbot, uri, value=2.7)
        _make_form_container(qtbot, widget, [cousin])

        assert _missing(widget, {}) == []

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
        missing = _missing(widget, data)
        assert missing == ["hasWaveSpeed"]


class TestComputedSourcePassesGate:
    """An engine-filled cousin carries source "Computed" (finding H9).

    The data dict is read through the cousin's own ``getData`` so the
    test covers the widget -> gate path the save runs.
    """

    def test_computed_cousin_kept_and_not_flagged(self, qtbot, widget):
        from dynamat.ontology.types import COMPUTED_SOURCE

        uri = _DYN + "hasOriginalCrossSection"
        cousin = _make_cousin(qtbot, uri)
        cousin.setReadOnly(True)  # gui:isReadOnly true, as on the Bar form
        cousin.setValue(126.68)
        cousin.setSource(COMPUTED_SOURCE)
        _make_form_container(qtbot, widget, [cousin])

        data = widget._strip_empty_provenanced_qvs({uri: cousin.getData()})
        assert data[uri]["source"] == COMPUTED_SOURCE
        assert _missing(widget, data) == []

    def test_same_cousin_without_engine_fill_is_flagged(self, qtbot, widget):
        """Control: the read-only cousin cannot get a source by hand, so
        without the engine's mark the gate blocks the save."""
        uri = _DYN + "hasOriginalCrossSection"
        cousin = _make_cousin(qtbot, uri)
        cousin.setReadOnly(True)
        cousin.setValue(126.68)
        _make_form_container(qtbot, widget, [cousin])

        data = widget._strip_empty_provenanced_qvs({uri: cousin.getData()})
        assert _missing(widget, data) == [
            "hasOriginalCrossSection"
        ]
