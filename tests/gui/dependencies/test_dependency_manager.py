"""Unit tests for dynamat.gui.dependencies.dependency_manager.

DependencyManager is the orchestrator: wires constraints to widget
signals, evaluates conditions on trigger change, and dispatches the
matched operations (visibility / calculation / generation / population /
filtering) to the sub-engines. Tests cover construction, loading-mode
toggle, the bounded error buffer, the inverse-ops predicate, the
setup→evaluate flow against a real Specimen form, statistics shape,
and reload behavior.

Per-action testing (``_action_show_fields``, ``_action_calculate``, etc.)
is exercised indirectly through ``setup_dependencies`` rather than
direct method calls — the action methods read from + write to live
widgets in the active form, so isolated unit tests would need extensive
form-state fixtures.

Validates that:
- Construction wires the three sub-engines + zeroes every counter.
- ``set_loading_mode`` / ``is_loading_mode`` round-trip cleanly.
- ``_record_error`` enforces the bounded-buffer window (oldest dropped
  once the window is exceeded).
- ``_should_apply_inverse`` returns True only when the constraint
  manages exactly one of show / hide (XOR).
- ``setup_dependencies`` builds the ``constraints_by_trigger`` reverse
  index for a real Specimen form.
- The setup loop evaluates every constraint at least once (initial
  state settle).
- ``reload_constraints`` re-loads + re-wires without raising.
- ``reapply_filters`` re-runs only the filter rules: a held condition
  filters, a failed one clears; other rules and a deleted or absent
  form are left alone.  Every manager joins the live registry that
  ``reapply_filters_on_open_forms`` walks.
- ``get_statistics`` returns the five documented top-level sections
  with populated counters.
- A bounds corridor as a rule target: a population rule fills the
  corridor (lower / upper / unit) from the shipped ``dyn:MetalJCBounds``
  card through the real query (``get_individual_property_values`` ->
  ``extract_bounds_dict`` -> ``set_widget_value`` -> ``setData``), for a
  dimensioned and a dimensionless corridor, locks it under
  ``make_read_only`` and resets it to the default corridor when the
  trigger clears; the unit seams read and write the corridor's unit; a
  scalar (calculation-shaped) write is refused; uncertainty collection
  skips it; a calculation rule naming the corridor as a flat input is
  refused with a warning (the read-side mirror of the scalar-write
  refusal).  The form is a stub (no ontology class pairs a population
  rule with a bounds property today); the query side is not.
- The shipped calibration campaign rules (``gui:calibration_c001`` /
  ``c002``) on a real ``dyn:PINNHyperparameterConfig`` form: the
  checkbox toggles the campaign fields, and the "false" rule hides them
  on its own (a boolean ``False`` used to be dropped as falsy, so the
  rule only ever "worked" through ``c001``'s inverse).
- The SHPB pulse calculations re-run when a bar changes on a real
  ``dyn:SHPBCompression`` form: picking the incident bar after the
  velocity fills the pulse speed, and swapping the striker bar updates
  the pulse length and duration (they triggered on the velocity alone).
- ``_query_nested_properties`` reads fields the trigger individual lacks
  off its ``dyn:hasMaterial`` target (the follow used to bind the
  prefixed predicate verbatim and match nothing).
- ``_setup_property_display_widgets`` skips ``PropertyDisplayWidget``
  construction entirely when a display constraint's trigger isn't on
  the form, logging the existing warning instead.
- ``_derive_compositional_target_unit`` is kind-gated: on the real
  Specimen form, equal input units square (MilliM -> MilliM2, IN -> IN2),
  mixed units give SI (M2, also end to end through ``_action_calculate``),
  a stubbed Volume target cubes equal input units (MilliM -> MilliM3,
  M -> M3) and gives M3 for mixed ones, and a non-power kind pair, a
  unit-less input widget, or nested-only inputs fall back to the static
  unit (``None``).
  An ontology guard pins every shipped Area-target rule to Length-kind
  flat inputs.  A mixed-unit SI display keeps 6 significant figures
  via a widened target-widget decimal count (``_decimals_for``), which
  also restores to the default 6 decimals once a later calculation
  lands in equal input units.
- A calculation target reads ``dc:source "Computed"`` (finding H9),
  through the shipped rules.  On the real Specimen form (plain
  ``QuantityValueWidget`` targets): ``dyn:hasOriginalCrossSection``
  (``specimen_c005``) and ``dyn:hasFinalCrossSection`` (``specimen_c006``)
  carry it in ``getData``, a calculation skipped for a missing input
  marks nothing, and the typed input is never marked.  On a real
  ``dyn:IncidentBar`` form built with ``provenance_enabled=True`` (as
  the IndividualManager builds it), ``bar_c001`` fills the provenanced,
  ``gui:isReadOnly`` cross-section: the combo shows "Computed" and is
  disabled, the value spinbox stays read-only.  End to end, both write
  paths put ``dc:source "Computed"^^xsd:string`` on the cross-section
  blank node and nothing (no ``dc:source``, no
  ``prov:wasGeneratedBy``) on the typed diameter: the Specimen form dict
  (``FormDataHandler.extract_form_data``) through
  ``InstanceWriter.create_single_instance``, and the Bar form dict
  through ``IndividualWriter.build_individual_graph``.  The node read
  back with ``extract_measurement_dict`` (the reader behind
  ``InstanceQueryBuilder`` and ``IndividualWriter.read_individual_data``)
  restores the mark through ``setData`` on a fresh form and re-saves it
  unchanged.
- A calculated field clears when an input does (real, signal-wired
  Specimen form): setting the diameter to 0 empties
  ``dyn:hasOriginalCrossSection`` (value 0, uncertainty 0, no
  ``"Computed"`` mark) and drops it from ``extract_form_data``;
  retyping the diameter recomputes.  In loading mode nothing settles
  while values arrive (a complete record ends on its stored values
  whether the target loads before or after its inputs, and a stored
  target whose input is absent survives until the final pass).
- 2026-10-09 decisions: calculated fields settle after the change (a
  rule missing its input never clears a shared target another rule
  derived, in either pass order; a hidden input clears the target;
  ``gui:bar_c001``'s area clears with its diameter although the rule's
  ``gui:anyValue`` shortcut does not fire); ``run_full_pass`` (what
  ``OntologyFormBuilder.set_form_data`` ends with, only on the wired
  form) makes a stored area end equal to the recomputed one in either
  key order and clears one whose input is absent; the SHPB pulse rules
  do not fire on a fresh form's placeholders.
- E1 (2026-10-12): clearing the material clears the generated specimen
  ID; a locked ID (as the specimen form locks a loaded one) is neither
  cleared nor regenerated; a load keeps a stored ID with no material.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dynamat.ontology.rules.constraint_manager import Constraint, TriggerLogic
from dynamat.gui.dependencies.dependency_manager import (
    DependencyManager,
    _RECENT_ERRORS_WINDOW,
)
from dynamat.ontology.core.precision import decimals_for as _decimals_for


# Full URI form. setup_dependencies also accepts the prefixed shorthand
# ``"dyn:Specimen"`` since the post-pass fix landed (the URI is
# normalised via NamespaceManager before lookup) — see
# ``test_setup_accepts_prefixed_shorthand`` for the regression guard.
SPECIMEN_URI = "https://dynamat.utep.edu/ontology#Specimen"
SPECIMEN_URI_PREFIXED = "dyn:Specimen"


# ============================================================================
# Construction
# ============================================================================

@pytest.fixture
def dm(ontology_manager) -> DependencyManager:
    """Fresh DependencyManager bound to the session OntologyManager.

    Function-scoped because tests mutate counters + loading mode."""
    return DependencyManager(ontology_manager)


class TestConstruction:

    def test_stores_ontology_manager(self, ontology_manager):
        dm = DependencyManager(ontology_manager)
        assert dm.ontology_manager is ontology_manager

    def test_wires_constraint_manager(self, dm):
        assert dm.constraint_manager is not None

    def test_wires_calculation_engine(self, dm):
        assert dm.calculation_engine is not None

    def test_wires_generation_engine(self, dm):
        assert dm.generation_engine is not None

    def test_starts_with_no_active_form(self, dm):
        assert dm.active_form is None
        assert dm.active_class_uri is None
        assert dm.constraints_by_trigger == {}

    def test_starts_with_zero_counters(self, dm):
        assert len(dm._constraint_evaluation_counts) == 0
        assert len(dm._operation_execution_counts) == 0
        assert len(dm._trigger_fire_counts) == 0
        assert dm._recent_errors == []

    def test_loading_mode_off_by_default(self, dm):
        assert dm.is_loading_mode() is False


# ============================================================================
# Loading mode toggle
# ============================================================================

class TestLoadingMode:

    def test_enable_loading(self, dm):
        dm.set_loading_mode(True)
        assert dm.is_loading_mode() is True

    def test_disable_loading(self, dm):
        dm.set_loading_mode(True)
        dm.set_loading_mode(False)
        assert dm.is_loading_mode() is False

    def test_idempotent_enable(self, dm):
        dm.set_loading_mode(True)
        dm.set_loading_mode(True)
        assert dm.is_loading_mode() is True


# ============================================================================
# _record_error — bounded buffer
# ============================================================================

class TestRecordError:

    def test_single_error_recorded(self, dm):
        dm._record_error("src1", "msg1")
        assert dm._recent_errors == [("src1", "msg1")]

    def test_buffer_bounded_at_window(self, dm):
        """Once the buffer exceeds _RECENT_ERRORS_WINDOW entries, the
        oldest are dropped via .pop(0)."""
        for i in range(_RECENT_ERRORS_WINDOW + 5):
            dm._record_error(f"src{i}", f"msg{i}")
        # Buffer must not exceed the window
        assert len(dm._recent_errors) == _RECENT_ERRORS_WINDOW
        # Oldest 5 were dropped → first entry is src5
        assert dm._recent_errors[0] == ("src5", "msg5")
        # Last entry is the most recent
        assert dm._recent_errors[-1] == (
            f"src{_RECENT_ERRORS_WINDOW + 4}",
            f"msg{_RECENT_ERRORS_WINDOW + 4}",
        )

    def test_buffer_at_exactly_window_no_drop(self, dm):
        """Filling to exactly the window size doesn't drop anything."""
        for i in range(_RECENT_ERRORS_WINDOW):
            dm._record_error(f"src{i}", f"msg{i}")
        assert len(dm._recent_errors) == _RECENT_ERRORS_WINDOW
        assert dm._recent_errors[0] == ("src0", "msg0")


# ============================================================================
# _should_apply_inverse — pure-logic predicate
# ============================================================================

def _stub_constraint(
    show_fields=None, hide_fields=None, **overrides,
) -> Constraint:
    defaults = dict(
        uri="gui:test", label="test", comment="",
        for_class="dyn:Specimen",
        triggers=["dyn:hasFoo"],
        trigger_logic=None,
        when_values=["X"],
        priority=100,
        show_fields=show_fields,
        hide_fields=hide_fields,
    )
    defaults.update(overrides)
    return Constraint(**defaults)


class TestShouldApplyInverse:
    """Only constraints that manage ONE visibility direction get the
    inverse treatment — XOR(show, hide)."""

    def test_no_visibility_op_returns_false(self, dm):
        c = _stub_constraint()
        assert dm._should_apply_inverse(c) is False

    def test_show_only_returns_true(self, dm):
        c = _stub_constraint(show_fields=["dyn:hasA"])
        assert dm._should_apply_inverse(c) is True

    def test_hide_only_returns_true(self, dm):
        c = _stub_constraint(hide_fields=["dyn:hasA"])
        assert dm._should_apply_inverse(c) is True

    def test_both_show_and_hide_returns_false(self, dm):
        """Complete constraint — both branches defined explicitly. No
        inversion (avoids conflicts on mutually exclusive constraints
        like shape selection)."""
        c = _stub_constraint(
            show_fields=["dyn:hasA"], hide_fields=["dyn:hasB"],
        )
        assert dm._should_apply_inverse(c) is False

    def test_empty_show_list_treated_as_none(self, dm):
        """Empty list short-circuits the len-check the same as None."""
        c = _stub_constraint(show_fields=[], hide_fields=["dyn:hasB"])
        assert dm._should_apply_inverse(c) is True


# ============================================================================
# setup_dependencies — integration via a real Specimen form
# ============================================================================

@pytest.fixture
def form_widget(ontology_manager, qtbot):
    """Build a real Specimen form via the FormManager → use as the
    dispatch target for setup_dependencies."""
    from dynamat.gui.core.form_manager import FormManager
    fm = FormManager(ontology_manager)
    form = fm.create_form(SPECIMEN_URI)
    qtbot.addWidget(form)
    return form


class TestSetupDependencies:

    def test_setup_attaches_active_form(self, dm, form_widget):
        dm.setup_dependencies(form_widget, SPECIMEN_URI)
        assert dm.active_form is form_widget
        assert dm.active_class_uri == SPECIMEN_URI

    def test_constraints_by_trigger_populated(self, dm, form_widget):
        dm.setup_dependencies(form_widget, SPECIMEN_URI)
        # Specimen has constraints; the reverse index must hold entries
        assert len(dm.constraints_by_trigger) > 0

    def test_constraint_evaluation_counter_advances(self, dm, form_widget):
        """Setup runs an initial evaluation pass — each constraint
        increments its evaluation counter at least once."""
        dm.setup_dependencies(form_widget, SPECIMEN_URI)
        assert sum(dm._constraint_evaluation_counts.values()) > 0

    def test_setup_does_not_raise_on_empty_class_constraints(
        self, dm, form_widget,
    ):
        """A class with zero constraints loads cleanly — setup is a no-op."""
        # Use a fresh manager + a class that has no constraints declared
        # The real ontology may have a class with no rules; if not, this
        # test exercises only the "0 constraints" log path
        dm.setup_dependencies(form_widget, "dyn:NonexistentClassXYZ")
        # active_class_uri is the FULL-URI normalised form (post-fix)
        assert "NonexistentClassXYZ" in dm.active_class_uri
        # No constraints → no trigger index entries
        assert dm.constraints_by_trigger == {}

    def test_setup_accepts_prefixed_shorthand(self, dm, form_widget):
        """REGRESSION GUARD: ``setup_dependencies`` accepts the prefixed
        ``dyn:Specimen`` shorthand and resolves it to the full URI form
        before the ConstraintManager lookup. Pre-fix, passing the
        shorthand silently missed every constraint (lookup returned [],
        log read "Setting up 0 constraints"). The
        ``NamespaceManager.resolve_prefixed_uri`` call in
        setup_dependencies (commit fixing this) closes the gap."""
        dm.setup_dependencies(form_widget, SPECIMEN_URI_PREFIXED)
        # active_class_uri stored as full URI (post-normalisation)
        assert dm.active_class_uri == SPECIMEN_URI
        # And the lookup actually hit — non-empty trigger index
        assert len(dm.constraints_by_trigger) > 0

    def test_setup_accepts_bare_local_name(self, dm, form_widget):
        """Bare local names ("Specimen") also resolve via
        NamespaceManager — defaults to ``dyn:`` namespace."""
        dm.setup_dependencies(form_widget, "Specimen")
        assert dm.active_class_uri == SPECIMEN_URI
        assert len(dm.constraints_by_trigger) > 0


# ============================================================================
# reload_constraints
# ============================================================================

class TestReloadConstraints:

    def test_reload_without_active_form_does_not_raise(self, dm):
        """Reload is safe before setup_dependencies has been called."""
        dm.reload_constraints()
        # active_form / active_class_uri stay None
        assert dm.active_form is None

    def test_reload_with_active_form_re_wires(self, dm, form_widget):
        dm.setup_dependencies(form_widget, SPECIMEN_URI)
        before = len(dm.constraints_by_trigger)
        dm.reload_constraints()
        after = len(dm.constraints_by_trigger)
        # Same constraint files → same trigger count
        assert after == before


# ============================================================================
# get_statistics — five-section shape
# ============================================================================

class TestGetStatistics:

    def test_top_level_keys(self, dm):
        stats = dm.get_statistics()
        assert set(stats) == {
            "configuration", "execution", "health", "errors", "components",
        }

    def test_configuration_section(self, dm):
        cfg = dm.get_statistics()["configuration"]
        assert cfg["constraint_manager_loaded"] is True
        assert cfg["available_calculations"] >= 1

    def test_execution_section_keys(self, dm):
        ex = dm.get_statistics()["execution"]
        assert "total_evaluations" in ex
        assert "constraint_evaluations" in ex
        assert "operation_executions" in ex
        assert "trigger_fires" in ex
        assert "most_active_trigger" in ex

    def test_most_active_trigger_none_when_no_fires(self, dm):
        """Before any trigger has fired, most_active_trigger is None."""
        assert dm.get_statistics()["execution"]["most_active_trigger"] is None

    def test_health_active_state(self, dm):
        h = dm.get_statistics()["health"]["active_state"]
        assert h["has_active_form"] is False  # before setup
        assert h["active_class"] is None
        assert h["active_triggers"] == 0
        assert h["trigger_bindings"] == 0

    def test_health_after_setup(self, dm, form_widget):
        dm.setup_dependencies(form_widget, SPECIMEN_URI)
        h = dm.get_statistics()["health"]["active_state"]
        assert h["has_active_form"] is True
        assert h["active_class"] == SPECIMEN_URI
        assert h["active_triggers"] > 0
        assert h["trigger_bindings"] >= h["active_triggers"]

    def test_errors_section(self, dm):
        e = dm.get_statistics()["errors"]
        assert "total_errors" in e
        assert "recent_errors" in e
        assert e["total_errors"] == 0
        assert e["recent_errors"] == []

    def test_errors_populated_after_record(self, dm):
        dm._record_error("test", "an error")
        e = dm.get_statistics()["errors"]
        assert e["total_errors"] == 1
        assert e["recent_errors"][-1] == ("test", "an error")

    def test_components_carries_constraint_manager_stats(self, dm):
        comp = dm.get_statistics()["components"]
        assert "constraint_manager" in comp
        # Nested ConstraintManager stats have the four-section shape
        cm_stats = comp["constraint_manager"]
        assert set(cm_stats) == {"configuration", "execution", "health", "content"}


# ============================================================================
# Trigger-fire counter (exercised indirectly via setup's signal connections)
# ============================================================================

class TestTriggerFireCounter:

    def test_trigger_fires_recorded_on_widget_change(
        self, dm, form_widget, qtbot,
    ):
        """Setting up + then programmatically changing a trigger widget
        must increment the trigger_fire counter. This exercises the
        signal-wiring path end-to-end (constraint manager → reverse
        index → widget signal → callback → counter)."""
        from PyQt6.QtWidgets import (
            QCheckBox, QComboBox, QDoubleSpinBox, QLineEdit, QSpinBox,
        )
        dm.setup_dependencies(form_widget, SPECIMEN_URI)
        for trigger_uri in dm.constraints_by_trigger:
            if trigger_uri not in form_widget.form_fields:
                continue
            widget = form_widget.form_fields[trigger_uri].widget
            before = dm._trigger_fire_counts[trigger_uri]
            if isinstance(widget, QLineEdit):
                widget.setText("test-value")
            elif isinstance(widget, QSpinBox):
                widget.setValue(widget.value() + 1)
            elif isinstance(widget, QDoubleSpinBox):
                widget.setValue(widget.value() + 0.1)
            elif isinstance(widget, QCheckBox):
                widget.setChecked(not widget.isChecked())
            elif isinstance(widget, QComboBox) and widget.count() > 1:
                # Toggle to a different index to fire currentIndexChanged
                new_idx = 1 if widget.currentIndex() == 0 else 0
                widget.setCurrentIndex(new_idx)
            else:
                continue  # compound widget — skip, try next trigger
            after = dm._trigger_fire_counts[trigger_uri]
            assert after > before, (
                f"trigger_fire_counts[{trigger_uri}] did not advance "
                f"({before} → {after}) after widget mutation"
            )
            return
        pytest.skip(
            "No signal-bearing trigger widget found in Specimen form fields "
            "(all triggers use compound widgets); signal-wiring smoke "
            "test cannot run against this class — try a different form"
        )


# ============================================================================
# Bounds corridor as a rule target
# ============================================================================

_DYN = "https://dynamat.utep.edu/ontology#"
# Real JC bounds paths on the shipped dyn:MetalJCBounds card
# (class_individuals/jc_calibration_individuals.ttl): A carries
# unit:MegaPA, n is dimensionless (no qudt:unit on its BNode).
_BOUNDS_URI = _DYN + "hasJCYieldStrength"
_UNITLESS_BOUNDS_URI = _DYN + "hasJCHardeningExponent"
_BOUNDS_CARD = _DYN + "MetalJCBounds"
_TRIGGER_URI = _DYN + "hasBoundsSource"
_MEGA_PA = "http://qudt.org/vocab/unit/MegaPA"
_PA = "http://qudt.org/vocab/unit/PA"


class TestBoundsCorridorTarget:
    """The dependency engine treats a corridor as a measurement widget."""

    @pytest.fixture
    def corridor(self, qtbot):
        from types import SimpleNamespace

        from dynamat.gui.widgets.base.bounds_quantity_value_widget import (
            BoundsQuantityValueWidget,
        )
        w = BoundsQuantityValueWidget(
            default_unit=_MEGA_PA,
            available_units=[
                SimpleNamespace(symbol="MPa", uri=_MEGA_PA),
                SimpleNamespace(symbol="Pa", uri=_PA),
            ],
            property_uri=_BOUNDS_URI,
        )
        w.setMaximum(1e6)
        qtbot.addWidget(w)
        return w

    @pytest.fixture
    def unitless_corridor(self, qtbot):
        """Dimensionless corridor: no unit choices, combo hidden."""
        from dynamat.gui.widgets.base.bounds_quantity_value_widget import (
            BoundsQuantityValueWidget,
        )
        w = BoundsQuantityValueWidget(property_uri=_UNITLESS_BOUNDS_URI)
        qtbot.addWidget(w)
        return w

    @pytest.fixture
    def bound_dm(self, dm, corridor, unitless_corridor):
        """``dm`` whose active form holds only the two corridors."""
        from types import SimpleNamespace

        from dynamat.gui.core.form_field import FormField
        fields = {
            uri: FormField(
                widget=widget, property_uri=uri,
                property_metadata=None, group_name="Bounds",
            )
            for uri, widget in (
                (_BOUNDS_URI, corridor),
                (_UNITLESS_BOUNDS_URI, unitless_corridor),
            )
        }
        dm.active_form = SimpleNamespace(form_fields=fields)
        return dm

    @staticmethod
    def _populate_rule() -> Constraint:
        return _stub_constraint(
            triggers=[_TRIGGER_URI],
            populate_fields=[
                (_BOUNDS_URI, "Yield strength"),
                (_UNITLESS_BOUNDS_URI, "Hardening exponent"),
            ],
            make_read_only=True,
        )

    def test_population_rule_fills_corridor_from_real_card(
        self, bound_dm, corridor, unitless_corridor,
    ):
        """Real query path, nothing stubbed below ``_action_populate``.

        Before the query unwrapped bounds BNodes, the MPa corridor raised
        ``ValueError`` inside the query (aborting the whole population)
        and the dimensionless one came back as the BNode id string.
        """
        corridor.setUnit(_PA)  # the populated unit must replace it
        bound_dm._action_populate(
            self._populate_rule(), {_TRIGGER_URI: _BOUNDS_CARD},
        )
        assert bound_dm._recent_errors == []

        data = corridor.getData()
        assert (data["lower_bound"], data["upper_bound"]) == (30.0, 2000.0)
        assert data["unit"] == _MEGA_PA
        assert corridor.isEnabled() is False  # make_read_only

        unitless = unitless_corridor.getData()
        assert (unitless["lower_bound"], unitless["upper_bound"]) == (0.01, 1.0)
        assert "unit" not in unitless
        assert unitless_corridor.isEnabled() is False

    def test_cleared_trigger_resets_and_unlocks_corridor(
        self, bound_dm, corridor,
    ):
        corridor.setData({"lower_bound": 5.0, "upper_bound": 9.0, "unit": _PA})
        corridor.setEnabled(False)
        bound_dm._action_populate(self._populate_rule(), {_TRIGGER_URI: ""})
        data = corridor.getData()
        assert (data["lower_bound"], data["upper_bound"]) == (0.0, 1.0)
        assert data["unit"] == _MEGA_PA
        assert corridor.isEnabled() is True

    def test_unit_seams_read_and_write_corridor_unit(self, bound_dm, corridor):
        assert bound_dm._extract_widget_unit(_BOUNDS_URI) == _MEGA_PA
        bound_dm._set_widget_unit(_BOUNDS_URI, _PA)
        assert corridor.getUnit() == _PA
        assert bound_dm._extract_widget_unit(_BOUNDS_URI) == _PA

    def test_scalar_write_leaves_corridor_unchanged(
        self, bound_dm, corridor, caplog,
    ):
        """A calculation result is a scalar; writing it to a corridor
        target is a misconfigured rule, logged rather than applied."""
        before = corridor.getData()
        with caplog.at_level("WARNING"):
            bound_dm._set_widget_value(_BOUNDS_URI, 42.0)
        assert corridor.getData() == before
        assert "left unchanged" in caplog.text

    def test_uncertainty_collection_skips_corridor(self, bound_dm):
        assert bound_dm._resolve_input_uncertainties([_BOUNDS_URI]) == {}

    def test_flat_input_refuses_corridor(self, bound_dm, corridor, caplog):
        """A calculation rule naming a corridor property as a flat input
        cannot resolve to one number; refused with a warning naming the
        property, the read-side mirror of ``test_scalar_write_leaves_
        corridor_unchanged`` above."""
        with caplog.at_level("WARNING"):
            result = bound_dm._resolve_flat_input(_BOUNDS_URI)
        assert result is None
        assert any(
            record.levelname == "WARNING" and _BOUNDS_URI in record.getMessage()
            for record in caplog.records
        )


# ============================================================================
# _query_nested_properties — dyn:hasMaterial follow
# ============================================================================

_CALIB_CONFIG = _DYN + "PINNHyperparameterConfig"
_ENSEMBLE_ENABLED = _DYN + "hasEnsembleEnabled"
_CAMPAIGN_FIELDS = (
    _DYN + "hasEnsembleMemberCount", _DYN + "hasDiscardFailingMembers",
    _DYN + "hasStopAtPhase1Swap",
)
_FALSE_RULE = "https://dynamat.utep.edu/ontology/gui#calibration_c002"
_ALL_HIDDEN = [True] * len(_CAMPAIGN_FIELDS)
_ALL_SHOWN = [False] * len(_CAMPAIGN_FIELDS)


class TestCalibrationCampaignToggle:
    """``gui:whenValue ("false")`` fires on an unchecked box."""

    @pytest.fixture
    def calib(self, dm, ontology_manager, qtbot):
        from dynamat.gui.core.form_manager import FormManager
        form = FormManager(ontology_manager).create_form(_CALIB_CONFIG)
        qtbot.addWidget(form)
        dm.setup_dependencies(form, _CALIB_CONFIG)
        return dm, form

    @staticmethod
    def _hidden(form) -> list[bool]:
        return [form.form_fields[uri].widget.isHidden() for uri in _CAMPAIGN_FIELDS]

    def test_toggle_shows_then_hides_campaign_fields(self, calib):
        dm, form = calib
        box = form.form_fields[_ENSEMBLE_ENABLED].widget
        assert self._hidden(form) == _ALL_HIDDEN
        box.setChecked(True)
        assert self._hidden(form) == _ALL_SHOWN
        box.setChecked(False)
        assert self._hidden(form) == _ALL_HIDDEN

    def test_false_rule_hides_on_its_own(self, calib):
        """Evaluated alone, ``c002`` hides the fields.  Before the fix its
        condition never held, so on its own it ran the inverse (show) and
        the fields stayed visible."""
        dm, form = calib
        box = form.form_fields[_ENSEMBLE_ENABLED].widget
        box.setChecked(True)
        assert self._hidden(form) == _ALL_SHOWN

        box.blockSignals(True)
        box.setChecked(False)
        box.blockSignals(False)
        (rule,) = [
            c for c in dm.constraints_by_trigger[_ENSEMBLE_ENABLED]
            if c.uri == _FALSE_RULE
        ]
        dm._evaluate_constraint(rule)

        assert self._hidden(form) == _ALL_HIDDEN


_SHPB = _DYN + "SHPBCompression"
_STRIKER_12IN = _DYN + "SampleStriker_12in"
_STRIKER_18IN = _DYN + "SampleStriker_18in"
_INCIDENT_8FT = _DYN + "SampleIncident_8ft"


class TestShpbPulseRecalculatesOnBarChange:
    """Pulse characteristics follow the bars, not only the velocity.

    Uses the bars of the ``sample_catalog`` fixture (12 in and 18 in
    strikers, one 8 ft incident bar): real bars are lab data, not shipped.
    """

    @pytest.fixture
    def shpb(self, dm, ontology_manager, sample_catalog, qtbot):
        from dynamat.gui.core.form_manager import FormManager
        form = FormManager(ontology_manager).create_form(_SHPB)
        qtbot.addWidget(form)
        dm.setup_dependencies(form, _SHPB)
        return form

    @staticmethod
    def _pick(form, prop: str, individual_uri: str) -> None:
        combo = form.form_fields[_DYN + prop].widget
        index = combo.findData(individual_uri)
        assert index >= 0, individual_uri
        combo.setCurrentIndex(index)

    @staticmethod
    def _value(form, prop: str) -> float:
        return form.form_fields[_DYN + prop].widget.getData()["value"]

    def test_incident_bar_after_velocity_fills_pulse_speed(self, shpb):
        shpb.form_fields[_DYN + "hasStrikerVelocity"].widget.setValue(10.0)
        self._pick(shpb, "hasStrikerBar", _STRIKER_12IN)
        assert self._value(shpb, "hasPulseSpeed") == 0.0

        self._pick(shpb, "hasIncidentBar", _INCIDENT_8FT)

        assert self._value(shpb, "hasPulseSpeed") > 0.0
        assert self._value(shpb, "hasPulseStrainAmplitude") > 0.0

    def test_striker_swap_updates_length_and_duration(self, shpb):
        shpb.form_fields[_DYN + "hasStrikerVelocity"].widget.setValue(10.0)
        self._pick(shpb, "hasIncidentBar", _INCIDENT_8FT)
        self._pick(shpb, "hasStrikerBar", _STRIKER_12IN)
        length_12 = self._value(shpb, "hasPulseLength")
        duration_12 = self._value(shpb, "hasPulseDuration")
        assert length_12 > 0.0

        self._pick(shpb, "hasStrikerBar", _STRIKER_18IN)

        # Pulse length is 2L: 18 in over 12 in.
        assert self._value(shpb, "hasPulseLength") == pytest.approx(1.5 * length_12)
        assert self._value(shpb, "hasPulseDuration") == pytest.approx(
            1.5 * duration_12, rel=1e-3,
        )


class _FullUriOnlyOM:
    """Stand-in whose property lookup matches full URIs only.

    Mirrors the real query, which binds its URIs verbatim
    (``binding_helpers.bind_uri``), so a prefixed ``'dyn:hasMaterial'``
    matches no triple.  Carries the session namespace manager so the
    source under test resolves prefixes exactly as in production.
    """

    def __init__(self, namespace_manager, triples):
        self.namespace_manager = namespace_manager
        self._triples = triples
        self.calls: list[tuple[str, list[str]]] = []

    def get_individual_property_values(self, individual_uri, property_uris):
        self.calls.append((individual_uri, list(property_uris)))
        return {
            p: self._triples[(individual_uri, p)]
            for p in property_uris
            if (individual_uri, p) in self._triples
        }


class TestQueryNestedPropertiesMaterialFollow:
    """Fields the trigger individual lacks are read off its material."""

    _BAR = _DYN + "SomeBar"
    _MATERIAL = _DYN + "SomeMaterial"
    _WAVE_SPEED = _DYN + "hasWaveSpeed"
    _LENGTH = _DYN + "hasOriginalLength"

    @pytest.fixture
    def fake_om(self, ontology_manager):
        return _FullUriOnlyOM(ontology_manager.namespace_manager, {
            (self._BAR, _DYN + "hasMaterial"): self._MATERIAL,
            (self._BAR, self._LENGTH): {
                "value": 2438.4, "pattern": "quantity_value",
            },
            (self._MATERIAL, self._WAVE_SPEED): {
                "value": 4953.3, "pattern": "quantity_value",
            },
        })

    def test_missing_field_is_read_from_the_linked_material(self, dm, fake_om):
        """The follow used to query ``'dyn:hasMaterial'`` unresolved and
        so never reached the material."""
        dm.ontology_manager = fake_om
        values = dm._query_nested_properties(
            self._BAR,
            [(self._LENGTH, "Length"), (self._WAVE_SPEED, "Wave speed")],
        )
        assert values[self._LENGTH]["value"] == 2438.4
        assert values[self._WAVE_SPEED]["value"] == 4953.3
        assert (self._BAR, [_DYN + "hasMaterial"]) in fake_om.calls

    def test_no_follow_when_every_field_is_direct(self, dm, fake_om):
        dm.ontology_manager = fake_om
        dm._query_nested_properties(self._BAR, [(self._LENGTH, "Length")])
        assert len(fake_om.calls) == 1

    def test_real_bar_follows_to_material(self, dm, require_user_materials):
        """Real-data probe: a catalog bar carries no wave speed itself;
        it comes from its ``dyn:hasMaterial`` target."""
        from rdflib import URIRef

        graph = dm.ontology_manager.graph
        wave_speed = URIRef(self._WAVE_SPEED)
        bars = [
            s for s in graph.subjects(URIRef(_DYN + "hasMaterial"), None)
            if "Bar" in str(s) and (s, wave_speed, None) not in graph
        ]
        if not bars:
            pytest.skip("no bar individual with a dyn:hasMaterial link loaded")
        values = dm._query_nested_properties(
            str(bars[0]), [(self._WAVE_SPEED, "Wave speed")],
        )
        assert values[self._WAVE_SPEED]["pattern"] == "quantity_value"
        assert values[self._WAVE_SPEED]["value"] > 0


# ============================================================================
# _setup_property_display_widgets — trigger guards run before construction
# ============================================================================

class TestSetupPropertyDisplayWidgets:
    """Trigger-presence guards are checked before any widget is built."""

    def test_absent_trigger_skips_widget_construction(
        self, dm, form_widget, monkeypatch, caplog,
    ):
        """A display constraint whose first trigger isn't in
        ``active_form.form_fields`` must never reach
        ``PropertyDisplayWidget`` construction — the cheap trigger
        checks run first (see ``_setup_property_display_widgets``
        docstring)."""
        import dynamat.gui.widgets.base.property_display as property_display_pkg

        def _must_not_construct(*args, **kwargs):
            raise AssertionError("must not be constructed")

        # The widget class is imported locally inside the function under
        # test (`from ..widgets.base.property_display import
        # PropertyDisplayWidget`), so the name to patch is the attribute
        # on that package, not a dependency_manager module global.
        monkeypatch.setattr(
            property_display_pkg, "PropertyDisplayWidget", _must_not_construct,
        )

        dm.active_form = form_widget
        constraint = _stub_constraint(
            target_widget="TestProperties",
            triggers=["dyn:somethingAbsent"],
            populate_fields=[("dyn:someProp", "Some Label")],
        )

        with caplog.at_level("WARNING"):
            dm._setup_property_display_widgets([constraint])

        assert dm.property_display_widgets == {}
        assert any(
            record.levelname == "WARNING" and "not in form fields" in record.getMessage()
            for record in caplog.records
        )


# ============================================================================
# _derive_compositional_target_unit — kind-gated display unit
# ============================================================================

_UNIT = "http://qudt.org/vocab/unit/"
_QK = "http://qudt.org/vocab/quantitykind/"
_WIDTH = _DYN + "hasOriginalWidth"
_THICKNESS = _DYN + "hasOriginalThickness"
_DIAMETER = _DYN + "hasOriginalDiameter"
_LENGTH = _DYN + "hasOriginalLength"
_CROSS_SECTION = _DYN + "hasOriginalCrossSection"
# Shipped rules in constraints/gui_specimen_rules.ttl.
_CIRCULAR_RULE = "https://dynamat.utep.edu/ontology/gui#specimen_c005"
_RECTANGULAR_RULE = "https://dynamat.utep.edu/ontology/gui#specimen_c009"


class TestCompositionalTargetUnit:
    """A calculated area's display unit follows its length inputs.

    Driven through the real ``dyn:Specimen`` form and the shipped area
    rules; only the unit selections on the input widgets are set.
    """

    @pytest.fixture
    def calc_dm(self, dm, form_widget):
        dm.active_form = form_widget
        return dm

    @staticmethod
    def _rule(dm, uri) -> Constraint:
        rule = dm.constraint_manager.get_constraint(uri)
        assert rule is not None and rule.has_calculation_op()
        return rule

    @staticmethod
    def _select(dm, units: dict[str, str]) -> None:
        for prop, unit in units.items():
            dm._set_widget_unit(prop, _UNIT + unit)
            assert dm._extract_widget_unit(prop) == _UNIT + unit

    def test_equal_millimetre_inputs_give_square_millimetres(self, calc_dm):
        self._select(calc_dm, {_WIDTH: "MilliM", _THICKNESS: "MilliM"})
        rule = self._rule(calc_dm, _RECTANGULAR_RULE)
        assert calc_dm._derive_compositional_target_unit(rule) == _UNIT + "MilliM2"

    def test_equal_inch_inputs_give_square_inches(self, calc_dm):
        self._select(calc_dm, {_WIDTH: "IN", _THICKNESS: "IN"})
        rule = self._rule(calc_dm, _RECTANGULAR_RULE)
        assert calc_dm._derive_compositional_target_unit(rule) == _UNIT + "IN2"

    def test_mixed_inputs_give_si_area(self, calc_dm):
        """Width in inches and thickness in millimetres have no single
        composed unit; the SI result is shown in ``unit:M2``."""
        self._select(calc_dm, {_WIDTH: "IN", _THICKNESS: "MilliM"})
        rule = self._rule(calc_dm, _RECTANGULAR_RULE)
        assert calc_dm._derive_compositional_target_unit(rule) == _UNIT + "M2"

    def _calculate_mixed(self, dm, width_in: float, thickness_mm: float):
        """Run the shipped rectangular rule on a width in inches and a
        thickness in millimetres; return the target widget."""
        self._select(dm, {_WIDTH: "IN", _THICKNESS: "MilliM"})
        dm._set_widget_value(_WIDTH, width_in)
        dm._set_widget_value(_THICKNESS, thickness_mm)
        dm._action_calculate(self._rule(dm, _RECTANGULAR_RULE))
        return dm.active_form.form_fields[_CROSS_SECTION].widget

    def test_mixed_inputs_move_target_unit_to_si(self, calc_dm):
        """End to end through ``_action_calculate``: the target combo is
        moved to M2 and the (unconverted) SI result is written."""
        target = self._calculate_mixed(calc_dm, 1.0, 25.4)
        assert calc_dm._extract_widget_unit(_CROSS_SECTION) == _UNIT + "M2"
        assert calc_dm._extract_widget_value(target) == pytest.approx(6.45e-4, rel=1e-3)

    def test_mixed_inputs_keep_full_precision_in_si(self, calc_dm):
        """0.25 in x 4 mm = 2.54e-5 m^2, a realistic SHPB cross-section.

        ``_action_calculate`` widens the target widget's decimal count
        (``_decimals_for``) instead of leaving it at the fixed 6
        decimals a plain ``QuantityValueWidget`` ships with, so the
        m^2 display keeps 6 significant figures rather than ~2.
        """
        target = self._calculate_mixed(calc_dm, 0.25, 4.0)
        assert calc_dm._extract_widget_value(target) == pytest.approx(2.54e-5, rel=1e-6)

    def test_target_decimals_restore_after_equal_units(self, calc_dm):
        """Decimals widen on a mixed-unit result, then restore to the
        widget's default 6 once a later calculation lands in equal
        (millimetre) input units."""
        target = self._calculate_mixed(calc_dm, 0.25, 4.0)
        assert target.value_spinbox.decimals() > 6

        self._select(calc_dm, {_WIDTH: "MilliM", _THICKNESS: "MilliM"})
        calc_dm._set_widget_value(_WIDTH, 6.35)
        calc_dm._set_widget_value(_THICKNESS, 4.0)
        calc_dm._action_calculate(self._rule(calc_dm, _RECTANGULAR_RULE))

        assert target.value_spinbox.decimals() == 6

    @pytest.mark.parametrize("unit, expected", [
        ("MilliM", "MilliM2"), ("IN", "IN2"), ("CentiM", "CentiM2"),
    ])
    def test_single_input_rule_follows_its_input(
        self, calc_dm, unit, expected,
    ):
        """A one-input rule can never be mixed; it always squares its
        input's unit."""
        self._select(calc_dm, {_DIAMETER: unit})
        rule = self._rule(calc_dm, _CIRCULAR_RULE)
        assert calc_dm._derive_compositional_target_unit(rule) == _UNIT + expected

    def test_non_power_kind_pair_is_none(self, calc_dm):
        """Length -> Length is not a registered power composition."""
        self._select(calc_dm, {_DIAMETER: "IN"})
        rule = _stub_constraint(
            calculation_function="square_area",
            calculation_target=_LENGTH,
            calculation_inputs=[_DIAMETER],
        )
        assert calc_dm._derive_compositional_target_unit(rule) is None

    def test_input_widget_without_unit_is_none(self, calc_dm, qtbot, monkeypatch):
        """An input whose widget exposes no unit leaves the static
        ``dyn:hasUnit`` in charge, even if the other input has one."""
        from PyQt6.QtWidgets import QLineEdit

        from dynamat.gui.core.form_field import FormField
        plain = QLineEdit()
        qtbot.addWidget(plain)
        monkeypatch.setitem(
            calc_dm.active_form.form_fields, _THICKNESS,
            FormField(
                widget=plain, property_uri=_THICKNESS,
                property_metadata=None, group_name="Geometry",
            ),
        )
        self._select(calc_dm, {_WIDTH: "IN"})
        rule = self._rule(calc_dm, _RECTANGULAR_RULE)
        assert calc_dm._derive_compositional_target_unit(rule) is None

    def test_nested_only_inputs_are_none(self, calc_dm):
        """Nested-tuple inputs carry no widget, so there is no flat
        input whose unit could be followed."""
        rule = _stub_constraint(
            calculation_function="circular_area_from_diameter",
            calculation_target=_CROSS_SECTION,
            calculation_inputs=[(_DIAMETER, _DYN + "hasSomething", "diameter")],
        )
        assert calc_dm._derive_compositional_target_unit(rule) is None

    @staticmethod
    def _volume_rule(calc_dm, monkeypatch, inputs: list[str]) -> Constraint:
        """A cube-volume rule on a stub Volume-kind target (no shipped
        property has Volume kind, so the target's kind is stubbed)."""
        volume_target = _DYN + "hasStubVolume"
        dq = calc_dm.ontology_manager.domain_queries
        real_lookup = dq.get_property_quantity_kind
        monkeypatch.setattr(
            dq, "get_property_quantity_kind",
            lambda uri: _QK + "Volume" if uri == volume_target else real_lookup(uri),
        )
        return _stub_constraint(
            calculation_function="cube_volume",
            calculation_target=volume_target,
            calculation_inputs=inputs,
        )

    def test_volume_inputs_give_cubic_unit(self, calc_dm, monkeypatch):
        """Length -> Volume (power 3) is a registered composition now that
        the curated QUDT dictionary controls Volume units: millimetres
        cube to ``unit:MilliM3`` (the old vocabulary's defaulted 1.0
        factors would have resolved metres to ``unit:BBL``)."""
        from dynamat.gui.dependencies.dependency_manager import (
            _POWER_COMPOSITIONS,
        )
        assert _POWER_COMPOSITIONS[(_QK + "Length", _QK + "Volume")] == 3

        rule = self._volume_rule(calc_dm, monkeypatch, [_WIDTH, _THICKNESS])
        self._select(calc_dm, {_WIDTH: "MilliM", _THICKNESS: "MilliM"})
        assert calc_dm._derive_compositional_target_unit(rule) == _UNIT + "MilliM3"

        self._select(calc_dm, {_WIDTH: "M", _THICKNESS: "M"})
        assert calc_dm._derive_compositional_target_unit(rule) == _UNIT + "M3"

    def test_mixed_volume_inputs_give_si_volume(self, calc_dm, monkeypatch):
        """Inches and millimetres have no single cubed unit; the SI
        result is shown in ``unit:M3``."""
        rule = self._volume_rule(calc_dm, monkeypatch, [_WIDTH, _THICKNESS])
        self._select(calc_dm, {_WIDTH: "IN", _THICKNESS: "MilliM"})
        assert calc_dm._derive_compositional_target_unit(rule) == _UNIT + "M3"


class TestDecimalsFor:
    """``_decimals_for`` widens a target widget's decimal count only
    when the widget's default 6 decimals would drop below 6
    significant figures."""

    @pytest.mark.parametrize("value, expected_decimals", [
        (2.54e-5, 10),
        (50.24, 6),
        (0.0, 6),
        (1234.5, 6),
        (1e-12, 15),
    ])
    def test_decimals_for(self, value, expected_decimals):
        assert _decimals_for(value) == expected_decimals


class TestShippedPowerCompositionRules:
    """Ontology guard: every shipped calculation rule whose target is a
    power-composed kind has only flat inputs of the matching base kind.

    Lives here rather than in ``tests/ontology/schema/`` because that
    suite never loads the constraint TTL; the guard reads the rules the
    way ``DependencyManager`` does (``ConstraintManager``) and the kinds
    through the same ``get_property_quantity_kind`` pass-through, across
    every class (the Bar cross-section rule included), so the ontology
    cannot drift into a rule the derivation would misclassify.
    """

    def test_area_rules_have_only_length_inputs(self, dm):
        from dynamat.gui.dependencies.dependency_manager import (
            _POWER_COMPOSITIONS,
        )
        cm = dm.constraint_manager
        dq = dm.ontology_manager.domain_queries
        base_kind_for = {target: base for (base, target) in _POWER_COMPOSITIONS}

        checked: list[str] = []
        for class_uri in cm.constraints_by_class:
            for rule in cm.get_constraints_for_class(class_uri):
                if not rule.has_calculation_op():
                    continue
                target_kind = dq.get_property_quantity_kind(rule.calculation_target)
                if target_kind not in base_kind_for:
                    continue
                flat = [i for i in rule.calculation_inputs or [] if isinstance(i, str)]
                assert flat, f"{rule.uri}: no flat input to take a unit from"
                kinds = {uri: dq.get_property_quantity_kind(uri) for uri in flat}
                assert set(kinds.values()) == {base_kind_for[target_kind]}, (
                    f"{rule.uri}: inputs {kinds} for a {target_kind} target"
                )
                checked.append(rule.uri)

        # Six specimen cross-section rules + the Bar one; a drop to zero
        # would make this guard vacuous.
        assert len(checked) >= 7, checked


# ============================================================================
# Calculation targets carry dc:source "Computed" (finding H9)
# ============================================================================

_FINAL_DIAMETER = _DYN + "hasFinalDiameter"
_FINAL_CROSS_SECTION = _DYN + "hasFinalCrossSection"
_FINAL_CIRCULAR_RULE = "https://dynamat.utep.edu/ontology/gui#specimen_c006"
_BAR_RULE = "https://dynamat.utep.edu/ontology/gui#bar_c001"
_INCIDENT_BAR = _DYN + "IncidentBar"
_DCT_SOURCE = "http://purl.org/dc/terms/source"
_PROV_GENERATED_BY = "http://www.w3.org/ns/prov#wasGeneratedBy"


def _calculate(dm, rule_uri, input_uri, value):
    """Type *value* mm into *input_uri* and run the shipped *rule_uri*."""
    dm._set_widget_unit(input_uri, _UNIT + "MilliM")
    dm._set_widget_value(input_uri, value)
    dm._action_calculate(dm.constraint_manager.get_constraint(rule_uri))


def _only_node(graph, subject, prop):
    from rdflib import URIRef

    (bnode,) = graph.objects(subject, URIRef(prop))
    return bnode


def _provenance(graph, node) -> tuple[set, set]:
    from rdflib import URIRef

    return (
        set(graph.objects(node, URIRef(_DCT_SOURCE))),
        set(graph.objects(node, URIRef(_PROV_GENERATED_BY))),
    )


def _computed_literal():
    from rdflib import Literal
    from rdflib.namespace import XSD

    return Literal("Computed", datatype=XSD.string)


class TestCalculationMarksComputed:
    """Specimen form: plain point-value targets."""

    @pytest.fixture
    def calc_dm(self, dm, form_widget):
        dm.active_form = form_widget
        return dm

    @staticmethod
    def _widget(dm, uri):
        return dm.active_form.form_fields[uri].widget

    @pytest.mark.parametrize("rule, input_uri, target_uri", [
        (_CIRCULAR_RULE, _DIAMETER, _CROSS_SECTION),
        (_FINAL_CIRCULAR_RULE, _FINAL_DIAMETER, _FINAL_CROSS_SECTION),
    ])
    def test_target_reads_computed(self, calc_dm, rule, input_uri, target_uri):
        from dynamat.ontology.types import COMPUTED_SOURCE

        _calculate(calc_dm, rule, input_uri, 12.7)
        target = self._widget(calc_dm, target_uri)
        assert target.getValue() == pytest.approx(126.677, rel=1e-4)
        assert target.getData()["source"] == COMPUTED_SOURCE

    def test_inputs_are_not_marked(self, calc_dm):
        _calculate(calc_dm, _CIRCULAR_RULE, _DIAMETER, 12.7)
        assert "source" not in self._widget(calc_dm, _DIAMETER).getData()

    def test_skipped_calculation_marks_nothing(self, calc_dm):
        """No diameter: the inputs do not resolve and the target is untouched."""
        calc_dm._action_calculate(
            calc_dm.constraint_manager.get_constraint(_FINAL_CIRCULAR_RULE)
        )
        assert "source" not in self._widget(calc_dm, _FINAL_CROSS_SECTION).getData()

    def test_instance_writer_round_trip(self, calc_dm, ontology_manager, qtbot):
        from rdflib import Graph

        from dynamat.gui.core.data_handler import FormDataHandler
        from dynamat.gui.core.form_manager import FormManager
        from dynamat.gui.parsers.instance_writer import InstanceWriter
        from dynamat.ontology.query.quantity_helpers import extract_measurement_dict

        _calculate(calc_dm, _CIRCULAR_RULE, _DIAMETER, 12.7)
        form_data = FormDataHandler().extract_form_data(
            calc_dm.active_form, ignore_visibility=True,
        )
        data = {k: form_data[k] for k in (_DIAMETER, _CROSS_SECTION)}

        writer = InstanceWriter(ontology_manager)
        g = Graph()
        subject = writer.create_single_instance(g, data, SPECIMEN_URI, "H9_TEST")
        cs_node = _only_node(g, subject, _CROSS_SECTION)
        assert _provenance(g, cs_node) == ({_computed_literal()}, set())
        assert _provenance(g, _only_node(g, subject, _DIAMETER)) == (set(), set())

        # Load -> widget restore -> re-save on a fresh form.
        loaded = extract_measurement_dict(g, cs_node)
        assert loaded["source"] == "Computed"
        fresh = FormManager(ontology_manager).create_form(SPECIMEN_URI)
        qtbot.addWidget(fresh)
        fresh_widget = fresh.form_fields[_CROSS_SECTION].widget
        fresh_widget.setData(loaded)
        g2 = Graph()
        subject = writer.create_single_instance(
            g2, {_CROSS_SECTION: fresh_widget.getData()}, SPECIMEN_URI, "H9_TEST",
        )
        cs_node = _only_node(g2, subject, _CROSS_SECTION)
        assert _provenance(g2, cs_node) == ({_computed_literal()}, set())


class TestBarCrossSectionMarksComputed:
    """Bar form as the IndividualManager builds it: provenanced target."""

    @pytest.fixture
    def bar_form(self, ontology_manager, qtbot):
        from dynamat.gui.core.form_manager import FormManager

        form = FormManager(ontology_manager, provenance_enabled=True).create_form(
            _INCIDENT_BAR
        )
        qtbot.addWidget(form)
        return form

    @pytest.fixture
    def bar_dm(self, dm, bar_form):
        dm.active_form = bar_form
        return dm

    def test_provenanced_target_reads_computed_and_stays_read_only(self, bar_dm):
        from dynamat.gui.widgets.base.provenanced_quantity_value_widget import (
            ProvenancedQuantityValueWidget,
        )

        _calculate(bar_dm, _BAR_RULE, _DIAMETER, 19.05)
        target = bar_dm.active_form.form_fields[_CROSS_SECTION].widget
        assert isinstance(target, ProvenancedQuantityValueWidget)
        assert target.getData()["source"] == "Computed"
        assert target.source_combo.currentText() == "Computed"
        assert target.source_combo.isEnabled() is False
        # gui:isReadOnly survives the combo change the mark makes.
        assert target.value_spinbox.isReadOnly() is True

    def test_individual_writer_round_trip(
        self, bar_dm, ontology_manager, qtbot,
    ):
        from dynamat.gui.core.data_handler import FormDataHandler
        from dynamat.gui.core.form_manager import FormManager
        from dynamat.gui.parsers.individual_writer import IndividualWriter
        from dynamat.ontology.query.quantity_helpers import extract_measurement_dict
        from rdflib import URIRef

        _calculate(bar_dm, _BAR_RULE, _DIAMETER, 19.05)
        form_data = FormDataHandler().extract_form_data(
            bar_dm.active_form, ignore_visibility=True,
        )
        data = {k: form_data[k] for k in (_DIAMETER, _CROSS_SECTION)}

        writer = IndividualWriter(ontology_manager)
        individual = _DYN + "IncidentBar_H9_TEST"
        g = writer.build_individual_graph(_INCIDENT_BAR, individual, data)
        subject = URIRef(individual)
        cs_node = _only_node(g, subject, _CROSS_SECTION)
        assert _provenance(g, cs_node) == ({_computed_literal()}, set())
        assert _provenance(g, _only_node(g, subject, _DIAMETER)) == (set(), set())

        # Load into a fresh catalog form: still Computed, still locked.
        fresh = FormManager(ontology_manager, provenance_enabled=True).create_form(
            _INCIDENT_BAR
        )
        qtbot.addWidget(fresh)
        fresh_widget = fresh.form_fields[_CROSS_SECTION].widget
        fresh_widget.setData(extract_measurement_dict(g, cs_node))
        assert fresh_widget.getData()["source"] == "Computed"
        assert fresh_widget.source_combo.isEnabled() is False


# ============================================================================
# A calculated field clears when an input does
# ============================================================================

_SHAPE = _DYN + "hasShape"
_CYLINDRICAL = _DYN + "CylindricalShape"


def _wired_specimen_form(ontology_manager, qtbot):
    """A real Specimen form with a DependencyManager wired to its signals."""
    from dynamat.gui.core.form_manager import FormManager

    form = FormManager(ontology_manager).create_form(SPECIMEN_URI)
    qtbot.addWidget(form)
    manager = DependencyManager(ontology_manager)
    manager.setup_dependencies(form, SPECIMEN_URI)
    return manager, form


def _type_cylinder(form, diameter_mm: float, diameter_unc: float = 0.0) -> None:
    """Pick the cylindrical shape and type a diameter, as a user would."""
    combo = form.form_fields[_SHAPE].widget
    index = combo.findData(_CYLINDRICAL)
    assert index >= 0
    combo.setCurrentIndex(index)
    diameter = form.form_fields[_DIAMETER].widget
    diameter.setUnit(_UNIT + "MilliM")
    diameter.uncertainty_spinbox.setValue(diameter_unc)
    diameter.setValue(diameter_mm)


def _extract(form) -> dict:
    from dynamat.gui.core.data_handler import FormDataHandler

    return FormDataHandler().extract_form_data(form, ignore_visibility=True)


class TestCalculatedTargetClearsWithItsInputs:
    """A calculated target empties when an input goes missing.

    A derived value is a function of its inputs.  The calculation used to
    skip and leave the previous result: clearing the diameter kept the
    old cross-section on screen and in the saved form data.  While a
    record loads (loading mode, values arriving in key order) nothing is
    settled, so the raw load ends on the stored values; the full pass
    ``set_form_data`` ends with then settles them (``TestFullPassAfterLoad``).
    """

    def test_clearing_diameter_clears_cross_section(self, ontology_manager, qtbot):
        _, form = _wired_specimen_form(ontology_manager, qtbot)
        _type_cylinder(form, 12.7, diameter_unc=0.05)
        target = form.form_fields[_CROSS_SECTION].widget
        assert target.getValue() == pytest.approx(126.677, rel=1e-4)
        assert target.uncertainty_spinbox.value() > 0.0
        assert _CROSS_SECTION in _extract(form)

        form.form_fields[_DIAMETER].widget.setValue(0.0)

        assert target.getValue() == 0.0
        assert target.uncertainty_spinbox.value() == 0.0
        assert "source" not in target.getData()
        # The cleared target is unfilled, not a 0.0 measurement.
        assert _CROSS_SECTION not in _extract(form)

    def test_retyping_the_input_recomputes(self, ontology_manager, qtbot):
        _, form = _wired_specimen_form(ontology_manager, qtbot)
        _type_cylinder(form, 12.7)
        diameter = form.form_fields[_DIAMETER].widget
        diameter.setValue(0.0)

        diameter.setValue(10.0)

        target = form.form_fields[_CROSS_SECTION].widget
        assert target.getValue() == pytest.approx(78.5398, rel=1e-4)
        assert target.getData()["source"] == "Computed"

    @pytest.mark.parametrize("target_first", [True, False], ids=["target-first", "target-last"])
    def test_loading_a_complete_record_ends_on_the_stored_values(
        self, ontology_manager, qtbot, target_first,
    ):
        from dynamat.gui.core.data_handler import FormDataHandler

        _, source_form = _wired_specimen_form(ontology_manager, qtbot)
        _type_cylinder(source_form, 12.7, diameter_unc=0.05)
        stored = _extract(source_form)
        keys = [_SHAPE, _DIAMETER, _CROSS_SECTION]
        if target_first:
            keys = [_CROSS_SECTION, _SHAPE, _DIAMETER]
        record = {k: stored[k] for k in keys}

        manager, form = _wired_specimen_form(ontology_manager, qtbot)
        manager.set_loading_mode(True)
        try:
            FormDataHandler().populate_form_data(form, record)
        finally:
            manager.set_loading_mode(False)

        loaded = _extract(form)
        assert loaded[_CROSS_SECTION] == stored[_CROSS_SECTION]
        assert loaded[_DIAMETER] == stored[_DIAMETER]

    def test_loading_keeps_a_stored_target_whose_input_is_absent(
        self, ontology_manager, qtbot,
    ):
        """The shape loads after the target and fires the rule with no
        diameter; in loading mode the stored cross-section survives (until
        the final pass: ``test_loading_defers_the_settlement_to_the_full_pass``)."""
        from dynamat.gui.core.data_handler import FormDataHandler

        _, source_form = _wired_specimen_form(ontology_manager, qtbot)
        _type_cylinder(source_form, 12.7)
        stored = _extract(source_form)
        record = {k: stored[k] for k in (_CROSS_SECTION, _SHAPE)}

        manager, form = _wired_specimen_form(ontology_manager, qtbot)
        manager.set_loading_mode(True)
        try:
            FormDataHandler().populate_form_data(form, record)
        finally:
            manager.set_loading_mode(False)

        assert _extract(form)[_CROSS_SECTION] == stored[_CROSS_SECTION]


# ============================================================================
# 2026-10-09 decisions: calculations settle after the change (D1),
# hidden fields (D3), placeholder (D8)
# ============================================================================

_SURFACE_FINISH = _DYN + "hasSurfaceFinish"
_POLISHED = _DYN + "PolishedFinish"
_LAPPED = _DYN + "LappedFinish"


def _synthetic_specimen_form(ontology_manager, qtbot, rules_dir):
    """A real Specimen form wired to the synthetic rules in *rules_dir*."""
    from dynamat.gui.core.form_manager import FormManager

    form = FormManager(ontology_manager).create_form(SPECIMEN_URI)
    qtbot.addWidget(form)
    manager = DependencyManager(ontology_manager, rules_dir)
    manager.setup_dependencies(form, SPECIMEN_URI)
    return manager, form


def _pick(form, field_uri, value_uri):
    combo = form.form_fields[field_uri].widget
    index = combo.findData(value_uri)
    assert index >= 0, value_uri
    combo.setCurrentIndex(index)


class TestCalculationSettlement:
    """D1: a calculated field is settled once a change is done.

    Per target, the last applicable rule whose inputs resolve writes it;
    with none it is cleared.  ``shared_target_rules_dir`` (conftest)
    runs the two rules deriving ``dyn:hasFinalCrossSection`` in both
    pass orders.
    """

    def test_rule_missing_inputs_never_clears_a_shared_target(
        self, ontology_manager, qtbot, shared_target_rules_dir,
    ):
        """The diameter is typed first, so picking Polished runs both rules
        in one change; the inline calculation used to let whichever ran
        last win, i.e. the side rule clear the round area (round-first)."""
        manager, form = _synthetic_specimen_form(
            ontology_manager, qtbot, shared_target_rules_dir,
        )
        diameter = form.form_fields[_FINAL_DIAMETER].widget
        diameter.setUnit(_UNIT + "MilliM")
        diameter.setValue(10.0)
        _pick(form, _SURFACE_FINISH, _POLISHED)

        target = form.form_fields[_FINAL_CROSS_SECTION].widget
        assert target.getValue() == pytest.approx(78.5398, rel=1e-4)
        assert target.getData()["source"] == "Computed"
        assert manager._recent_errors == []

    def test_hidden_input_clears_the_target(
        self, ontology_manager, qtbot, shared_target_rules_dir,
    ):
        """D3: the Lapped finish hides the diameter its own area rule reads."""
        _, form = _synthetic_specimen_form(ontology_manager, qtbot, shared_target_rules_dir)
        _pick(form, _SURFACE_FINISH, _POLISHED)
        form.form_fields[_FINAL_DIAMETER].widget.setValue(10.0)
        target = form.form_fields[_FINAL_CROSS_SECTION].widget
        assert target.getValue() > 0.0

        _pick(form, _SURFACE_FINISH, _LAPPED)

        assert form.form_fields[_FINAL_DIAMETER].widget.isHidden()
        assert form.form_fields[_FINAL_DIAMETER].widget.getValue() == 10.0  # kept
        assert target.getValue() == 0.0
        assert "source" not in target.getData()

    def test_bar_area_clears_when_the_shortcut_rule_stops_applying(
        self, ontology_manager, qtbot,
    ):
        """Finding 2: gui:bar_c001 does not fire on a 0.0 diameter (its
        gui:anyValue shortcut), yet its target is cleared."""
        from dynamat.gui.core.form_manager import FormManager

        form = FormManager(ontology_manager).create_form(_INCIDENT_BAR)
        qtbot.addWidget(form)
        DependencyManager(ontology_manager).setup_dependencies(form, _INCIDENT_BAR)
        diameter = form.form_fields[_DIAMETER].widget
        diameter.setValue(19.05)
        target = form.form_fields[_CROSS_SECTION].widget
        assert target.getValue() == pytest.approx(285.023, rel=1e-4)

        diameter.setValue(0.0)

        assert target.getValue() == 0.0
        assert "source" not in target.getData()

    def test_loading_defers_the_settlement_to_the_full_pass(self, ontology_manager, qtbot):
        """Mid-load nothing settles; run_full_pass (what set_form_data ends
        with) clears a stored area whose input is absent."""
        from dynamat.gui.core.data_handler import FormDataHandler

        _, source_form = _wired_specimen_form(ontology_manager, qtbot)
        _type_cylinder(source_form, 12.7)
        stored = _extract(source_form)
        record = {k: stored[k] for k in (_CROSS_SECTION, _SHAPE)}

        manager, form = _wired_specimen_form(ontology_manager, qtbot)
        manager.set_loading_mode(True)
        try:
            FormDataHandler().populate_form_data(form, record)
            assert _extract(form)[_CROSS_SECTION] == stored[_CROSS_SECTION]
            manager.run_full_pass()
        finally:
            manager.set_loading_mode(False)

        assert _CROSS_SECTION not in _extract(form)


class TestFullPassAfterLoad:
    """D2: OntologyFormBuilder.set_form_data ends with one full pass."""

    @pytest.mark.parametrize("target_first", [True, False], ids=["target-first", "target-last"])
    def test_stored_area_ends_equal_to_the_recomputed_one(
        self, ontology_manager, qtbot, target_first,
    ):
        from dynamat.gui.builders.ontology_form_builder import OntologyFormBuilder

        builder = OntologyFormBuilder(ontology_manager)
        form = builder.build_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        stale = {"value": 77.0, "unit": _UNIT + "MilliM2", "pattern": "quantity_value"}
        record = {
            _SHAPE: _CYLINDRICAL,
            _DIAMETER: {"value": 10.0, "unit": _UNIT + "MilliM", "pattern": "quantity_value"},
        }
        record = ({_CROSS_SECTION: stale, **record} if target_first
                  else {**record, _CROSS_SECTION: stale})

        builder.set_form_data(form, record)

        data = form.form_fields[_CROSS_SECTION].widget.getData()
        assert data["value"] == pytest.approx(78.5398, rel=1e-4)
        assert data["source"] == "Computed"

    def test_pass_only_runs_on_the_wired_form(self, ontology_manager, qtbot, monkeypatch):
        """A builder that built several forms is wired to the last one;
        loading an older form must not run the pass on the wired one."""
        from dynamat.gui.builders.ontology_form_builder import OntologyFormBuilder

        builder = OntologyFormBuilder(ontology_manager)
        older = builder.build_form(SPECIMEN_URI)
        newer = builder.build_form(SPECIMEN_URI)
        qtbot.addWidget(older)
        qtbot.addWidget(newer)
        calls = []
        monkeypatch.setattr(builder.dependency_manager, "run_full_pass",
                            lambda: calls.append(True))

        builder.set_form_data(older, {_SHAPE: _CYLINDRICAL})
        assert calls == []
        builder.set_form_data(newer, {_SHAPE: _CYLINDRICAL})
        assert calls == [True]


class TestPlaceholderIsNotAValue:
    """D8 on the GUI path (shared condition_evaluator)."""

    def test_fresh_shpb_form_fires_no_pulse_rule(self, ontology_manager, qtbot):
        from dynamat.gui.core.form_manager import FormManager

        shpb = _DYN + "SHPBCompression"
        form = FormManager(ontology_manager).create_form(shpb)
        qtbot.addWidget(form)
        manager = DependencyManager(ontology_manager)
        manager.setup_dependencies(form, shpb)
        pulse_rules = [c for c in manager._active_constraints if c.has_calculation_op()]
        assert pulse_rules
        for rule in pulse_rules:
            assert not manager._evaluate_condition(
                manager._get_trigger_values(rule), rule.when_values, rule.trigger_logic,
            ), rule.uri


# ============================================================================
# E1 (2026-10-12): a generated ID follows its input
# ============================================================================

_MATERIAL = _DYN + "hasMaterial"
_SPECIMEN_ID = _DYN + "hasSpecimenID"


class TestGeneratedIdFollowsItsInput:
    """A generated value is tied to its inputs, as a calculated one is.

    Clearing the material clears the ID generated from it; a loaded
    record's stored ID is never cleared or regenerated while it loads;
    a locked ID (the specimen form locks a loaded or saved specimen's)
    is neither cleared nor regenerated.
    """

    @staticmethod
    def _pick_material(form) -> str:
        """Select the first catalog material that renders an ID; return its URI."""
        combo = form.form_fields[_MATERIAL].widget
        ids = form.form_fields[_SPECIMEN_ID].widget
        for index in range(combo.count()):
            if not combo.itemData(index):
                continue
            combo.setCurrentIndex(index)
            if ids.getData():
                return combo.itemData(index)
        pytest.skip("no catalog material with a material code")

    @staticmethod
    def _clear_material(form) -> None:
        combo = form.form_fields[_MATERIAL].widget
        combo.setCurrentIndex(combo.findData(""))

    def test_clearing_the_material_clears_the_id(
        self, ontology_manager, qtbot, require_user_materials,
    ):
        _, form = _wired_specimen_form(ontology_manager, qtbot)
        self._pick_material(form)
        assert form.form_fields[_SPECIMEN_ID].widget.getData()

        self._clear_material(form)

        assert form.form_fields[_SPECIMEN_ID].widget.getData() == ""

    def test_locked_id_is_neither_cleared_nor_regenerated(
        self, ontology_manager, qtbot, require_user_materials,
    ):
        _, form = _wired_specimen_form(ontology_manager, qtbot)
        self._pick_material(form)
        ids = form.form_fields[_SPECIMEN_ID].widget
        ids.set_specimen_id("DYNML-LOCKED-0042")
        ids.setReadOnly(True)                      # what SpecimenFormWidget does on load

        self._clear_material(form)
        assert ids.getData() == "DYNML-LOCKED-0042"
        combo = form.form_fields[_MATERIAL].widget
        combo.setCurrentIndex(next(i for i in range(combo.count()) if combo.itemData(i)))
        assert ids.getData() == "DYNML-LOCKED-0042"

    def test_load_keeps_a_stored_id_without_material(self, ontology_manager, qtbot):
        """The load's full pass finds no applicable generation rule but
        keeps the loaded ID (loading-mode exemption)."""
        from dynamat.gui.builders.ontology_form_builder import OntologyFormBuilder

        builder = OntologyFormBuilder(ontology_manager)
        form = builder.build_form(SPECIMEN_URI)
        qtbot.addWidget(form)

        builder.set_form_data(form, {_SPECIMEN_ID: "DYNML-KEEP-0007"})

        assert form.form_fields[_SPECIMEN_ID].widget.getData() == "DYNML-KEEP-0007"


# ============================================================================
# reapply_filters — after a mid-session catalog refill
# ============================================================================

class TestReapplyFilters:

    @pytest.fixture
    def spied(self, dm, qtbot, monkeypatch):
        """*dm* on a bare form, with the filter actions and condition stubbed."""
        from PyQt6.QtWidgets import QWidget

        form = QWidget()
        qtbot.addWidget(form)
        dm.active_form = form
        calls: list[tuple[str, str]] = []
        monkeypatch.setattr(dm, "_get_trigger_values", lambda c: {})
        monkeypatch.setattr(dm, "_action_filter", lambda c, tv: calls.append(("filter", c.uri)))
        monkeypatch.setattr(dm, "_action_clear_filter", lambda c: calls.append(("clear", c.uri)))
        return dm, form, calls

    def _filter_rule(self, uri):
        return _stub_constraint(uri=uri, apply_to_fields=["dyn:hasStructure"],
                                exclude_classes=["dyn:MonolithicStructure"])

    def test_held_condition_filters_failed_one_clears(self, spied, monkeypatch):
        dm, _form, calls = spied
        dm._active_constraints = [self._filter_rule("gui:held"), self._filter_rule("gui:failed")]
        monkeypatch.setattr(dm, "_evaluate_condition",
                            lambda tv, when, logic: when == ["held"])
        dm._active_constraints[0].when_values = ["held"]

        dm.reapply_filters()

        assert calls == [("filter", "gui:held"), ("clear", "gui:failed")]

    def test_other_rules_are_not_run(self, spied, monkeypatch):
        dm, _form, calls = spied
        dm._active_constraints = [_stub_constraint(uri="gui:visibility", show_fields=["dyn:hasA"])]
        monkeypatch.setattr(dm, "_evaluate_condition", lambda *a: True)
        dm.reapply_filters()
        assert calls == []

    def test_no_form_is_a_no_op(self, dm):
        assert dm.active_form is None
        dm.reapply_filters()  # nothing to touch, no raise

    def test_deleted_form_is_a_no_op(self, spied, monkeypatch):
        from PyQt6 import sip
        from PyQt6.QtWidgets import QWidget

        dm, _form, calls = spied
        dm._active_constraints = [self._filter_rule("gui:held")]
        monkeypatch.setattr(dm, "_evaluate_condition", lambda *a: True)
        # A page rebuilt by Refresh Catalog: its manager outlives the form.
        # Not handed to qtbot, which would try to close the deleted widget.
        gone = QWidget()
        dm.active_form = gone
        sip.delete(gone)
        dm.reapply_filters()
        assert calls == []

    def test_every_manager_is_registered(self, dm, monkeypatch):
        from dynamat.gui.dependencies import dependency_manager as dm_mod

        seen = []
        monkeypatch.setattr(DependencyManager, "reapply_filters", lambda self: seen.append(self))
        dm_mod.reapply_filters_on_open_forms()
        assert any(m is dm for m in seen)
