"""Unit tests for dynamat.ontology.rules.constraint_manager.

ConstraintManager loads constraint TTL files from
``Config.ONTOLOGY_DIR/constraints/`` and parses each ``gui:Constraint``
instance into a ``Constraint`` dataclass. Tests cover both the
dataclass contract (has_* helpers, default fields) and the live
loading path against the platform's real constraint files.

Validates that:
- ``TriggerLogic`` enum has the three documented values.
- ``Constraint`` defaults are per-instance and all the optional-op
  fields default to None / False / no list.
- ``has_visibility_ops`` / ``has_calculation_op`` / ``has_generation_op``
  / ``has_population_op`` / ``has_filter_op`` follow the documented
  truthiness contracts (``apply_to_fields`` alone doesn't count as a
  filter op).
- ``ConstraintManager`` loads the platform's constraint files and
  populates the by-uri + by-class caches.
- ``get_constraints_for_class`` sorts by priority descending.
- ``get_constraint`` looks up by URI; returns None on miss.
- ``reload`` clears caches and re-parses without raising.
- ``get_statistics`` returns the four-section TypedDict shape with
  populated operation counts and priority/trigger distributions.
- Every shipped calculation rule triggers on each form field its
  ``gui:calculationInputs`` read (a nested path's first element), so a
  changed input re-runs the calculation; the SHPB pulse rules trigger
  on the striker and incident bars they read through.
"""

from __future__ import annotations

import pytest

from dynamat.ontology.rules.constraint_manager import (
    Constraint,
    ConstraintManager,
    TriggerLogic,
)


# ============================================================================
# TriggerLogic enum
# ============================================================================

class TestTriggerLogic:

    def test_three_values_total(self):
        assert {t.value for t in TriggerLogic} == {"ANY", "ALL", "XOR"}


# ============================================================================
# Constraint dataclass contract
# ============================================================================

def _make_constraint(**overrides) -> Constraint:
    defaults = dict(
        uri="gui:test_c001", label="Test", comment="Test constraint",
        for_class="dyn:Specimen",
        triggers=["dyn:hasFoo"],
        trigger_logic=None,
        when_values=["X"],
        priority=100,
    )
    defaults.update(overrides)
    return Constraint(**defaults)


class TestConstraintDefaults:

    def test_required_fields(self):
        c = _make_constraint()
        assert c.uri == "gui:test_c001"
        assert c.for_class == "dyn:Specimen"
        assert c.triggers == ["dyn:hasFoo"]
        assert c.priority == 100

    def test_optional_op_fields_default_to_none_or_empty(self):
        c = _make_constraint()
        assert c.show_fields is None
        assert c.hide_fields is None
        assert c.calculation_function is None
        assert c.calculation_target is None
        assert c.calculation_inputs is None
        assert c.target_records_input is False
        assert c.generation_template is None
        assert c.generation_inputs is None
        assert c.populate_fields is None
        assert c.make_read_only is False
        assert c.target_widget is None
        assert c.apply_to_fields is None
        assert c.exclude_classes is None
        assert c.filter_by_classes is None


# ============================================================================
# Constraint.has_*_ops helpers
# ============================================================================

class TestHasVisibilityOps:

    def test_with_show_fields(self):
        c = _make_constraint(show_fields=["dyn:hasBar"])
        assert c.has_visibility_ops() is True

    def test_with_hide_fields(self):
        c = _make_constraint(hide_fields=["dyn:hasBar"])
        assert c.has_visibility_ops() is True

    def test_both_present(self):
        c = _make_constraint(show_fields=["a"], hide_fields=["b"])
        assert c.has_visibility_ops() is True

    def test_neither_present(self):
        c = _make_constraint()
        assert c.has_visibility_ops() is False

    def test_empty_list_is_falsy(self):
        c = _make_constraint(show_fields=[], hide_fields=[])
        assert c.has_visibility_ops() is False


class TestHasCalculationOp:

    def test_both_function_and_target(self):
        c = _make_constraint(
            calculation_function="circular_area_from_diameter",
            calculation_target="dyn:hasArea",
        )
        assert c.has_calculation_op() is True

    def test_function_only_returns_false(self):
        c = _make_constraint(calculation_function="circular_area")
        assert c.has_calculation_op() is False

    def test_target_only_returns_false(self):
        c = _make_constraint(calculation_target="dyn:hasArea")
        assert c.has_calculation_op() is False


class TestHasGenerationOp:

    def test_both_template_and_target(self):
        c = _make_constraint(
            generation_template="DYNML-{materialCode}",
            generation_target="dyn:hasSpecimenID",
        )
        assert c.has_generation_op() is True

    def test_template_only(self):
        c = _make_constraint(generation_template="DYNML-{x}")
        assert c.has_generation_op() is False


class TestHasPopulationOp:

    def test_with_populate_fields(self):
        c = _make_constraint(populate_fields=[("dyn:hasDensity", "Density")])
        assert c.has_population_op() is True

    def test_empty_populate_fields_falsy(self):
        c = _make_constraint(populate_fields=[])
        assert c.has_population_op() is False


class TestHasFilterOp:
    """Filter op requires a criterion — apply_to_fields alone doesn't count."""

    def test_apply_to_fields_alone_is_false(self):
        c = _make_constraint(apply_to_fields=["dyn:hasBar"])
        assert c.has_filter_op() is False

    def test_exclude_classes_triggers_filter_op(self):
        c = _make_constraint(exclude_classes=["dyn:DeprecatedClass"])
        assert c.has_filter_op() is True

    def test_filter_by_classes_triggers_filter_op(self):
        c = _make_constraint(filter_by_classes=["dyn:Material"])
        assert c.has_filter_op() is True

    def test_both_criteria_set(self):
        c = _make_constraint(
            filter_by_classes=["dyn:Material"],
            exclude_classes=["dyn:Deprecated"],
        )
        assert c.has_filter_op() is True


# ============================================================================
# ConstraintManager — live loading
# ============================================================================

@pytest.fixture(scope="module")
def manager() -> ConstraintManager:
    """Real ConstraintManager loaded against the platform's constraint
    files. Module-scoped because TTL parsing is non-trivial."""
    return ConstraintManager()


class TestConstraintManagerLoading:

    def test_loads_constraints_from_default_dir(self, manager):
        """Default constraint dir (Config.ONTOLOGY_DIR / "constraints")
        contains real rule files — the manager loads at least one."""
        assert len(manager.constraints_by_uri) > 0

    def test_constraints_indexed_by_uri(self, manager):
        for uri, constraint in manager.constraints_by_uri.items():
            assert constraint.uri == uri

    def test_constraints_indexed_by_class(self, manager):
        """Every constraint appears under its for_class bucket."""
        for constraint in manager.constraints_by_uri.values():
            class_constraints = manager.constraints_by_class.get(
                constraint.for_class, [],
            )
            assert constraint in class_constraints


class TestGetConstraintsForClass:

    def test_returns_sorted_by_priority_desc(self, manager):
        """High priority runs first; sorted descending."""
        # Pick a class with constraints
        for class_uri, constraints in manager.constraints_by_class.items():
            if len(constraints) >= 2:
                result = manager.get_constraints_for_class(class_uri)
                priorities = [c.priority for c in result]
                assert priorities == sorted(priorities, reverse=True)
                return
        pytest.skip("No class with multiple constraints in fixture data")

    def test_unknown_class_returns_empty_list(self, manager):
        assert manager.get_constraints_for_class("dyn:NonexistentClass") == []


class TestGetConstraint:

    def test_returns_constraint_for_known_uri(self, manager):
        any_uri = next(iter(manager.constraints_by_uri))
        result = manager.get_constraint(any_uri)
        assert result is not None
        assert result.uri == any_uri

    def test_unknown_uri_returns_none(self, manager):
        assert manager.get_constraint("gui:does_not_exist") is None


# ============================================================================
# reload + get_statistics
# ============================================================================

class TestReload:

    def test_reload_repopulates_caches(self, manager):
        """After reload, the constraint count is non-zero."""
        before_count = len(manager.constraints_by_uri)
        manager.reload()
        after_count = len(manager.constraints_by_uri)
        assert after_count == before_count


class TestGetStatistics:

    def test_top_level_keys(self, manager):
        stats = manager.get_statistics()
        assert set(stats) == {"configuration", "execution", "health", "content"}

    def test_configuration_carries_directory_and_counts(self, manager):
        cfg = manager.get_statistics()["configuration"]
        assert "constraint_directory" in cfg
        assert cfg["total_constraints"] == len(manager.constraints_by_uri)
        assert cfg["classes_with_constraints"] == len(manager.constraints_by_class)

    def test_health_reports_graph_populated(self, manager):
        h = manager.get_statistics()["health"]
        assert h["constraint_dir_exists"] is True
        assert h["graph_populated"] is True
        assert h["graph_triple_count"] > 0

    def test_content_operations_dict_shape(self, manager):
        ops = manager.get_statistics()["content"]["operations"]
        assert set(ops) == {
            "visibility", "calculation", "generation", "population",
            "filtering", "multi_operation",
        }
        for v in ops.values():
            assert isinstance(v, int) and v >= 0

    def test_content_priority_distribution_keys(self, manager):
        dist = manager.get_statistics()["content"]["priority_distribution"]
        assert set(dist) == {"low (1-100)", "medium (101-500)", "high (501+)"}

    def test_content_trigger_complexity_keys(self, manager):
        tc = manager.get_statistics()["content"]["trigger_complexity"]
        assert "single_trigger" in tc
        assert "multi_trigger" in tc
        assert "average_triggers_per_constraint" in tc


# ============================================================================
# Shipped calculation rules: inputs are triggers
# ============================================================================

_DYN = "https://dynamat.utep.edu/ontology#"
_GUI = "https://dynamat.utep.edu/ontology/gui#"


def _input_fields(constraint: Constraint) -> set[str]:
    """Form fields a calculation reads: flat inputs and nested-path heads."""
    return {
        inp[0] if isinstance(inp, tuple) else inp
        for inp in constraint.calculation_inputs or []
    }


class TestTargetRecordsInput:
    """``gui:targetRecordsInput``: the target is the record's copy of its catalog input."""

    _RULE = """
    @prefix gui: <https://dynamat.utep.edu/ontology/gui#> .
    @prefix dyn: <https://dynamat.utep.edu/ontology#> .
    gui:t_rec a gui:Constraint ; gui:forClass dyn:SHPBCompression ;
        gui:triggers dyn:hasIncidentBar ; gui:whenValue gui:anyValue ;
        gui:calculationFunction "pulse_speed" ; gui:calculationTarget dyn:hasPulseSpeed ;
        gui:calculationInputs (%s) ; gui:targetRecordsInput %s .
    """
    _NESTED = '(dyn:hasIncidentBar dyn:hasMaterial dyn:hasWaveSpeed "bar_wave_speed")'

    def test_only_the_pulse_speed_rule_declares_it(self, manager):
        assert [uri.rpartition("#")[2] for uri, c in manager.constraints_by_uri.items()
                if c.target_records_input] == ["shpb_calc_003"]

    @pytest.mark.parametrize("inputs, flag, expected", [
        (_NESTED, "true", True),
        (_NESTED, "false", False),
        (_NESTED, '"true"', False),                       # not an xsd:boolean
        ("dyn:hasStrikerVelocity", "true", False),        # a flat input is the record's already
        (_NESTED + " dyn:hasStrikerVelocity", "true", False),
    ])
    def test_needs_a_boolean_and_one_nested_input(self, tmp_path, inputs, flag, expected):
        (tmp_path / "gui_t_rules.ttl").write_text(self._RULE % (inputs, flag), encoding="utf-8")
        (rule,) = ConstraintManager(tmp_path).constraints_by_uri.values()
        assert rule.target_records_input is expected


class TestCalculationInputsAreTriggers:
    """A calculation re-runs only when one of its triggers changes.

    An input field that is not a trigger leaves the result stale when it
    changes.  The SHPB pulse rules triggered on ``dyn:hasStrikerVelocity``
    alone, so picking another striker or incident bar after the velocity
    was entered kept the old pulse length, duration, speed and
    amplitudes.
    """

    def test_every_calculation_input_field_is_a_trigger(self, manager):
        calc_rules = [
            c for c in manager.constraints_by_uri.values() if c.has_calculation_op()
        ]
        assert calc_rules
        missing = {
            c.uri: sorted(_input_fields(c) - set(c.triggers))
            for c in calc_rules
            if _input_fields(c) - set(c.triggers)
        }
        assert missing == {}

    @pytest.mark.parametrize("rule, bars", [
        ("shpb_calc_001", {"hasStrikerBar", "hasIncidentBar"}),
        ("shpb_calc_002", {"hasStrikerBar"}),
        ("shpb_calc_003", {"hasIncidentBar"}),
        ("shpb_calc_004", {"hasIncidentBar"}),
        ("shpb_calc_005", {"hasIncidentBar"}),
    ])
    def test_shpb_pulse_rules_trigger_on_their_bars(self, manager, rule, bars):
        c = manager.get_constraint(_GUI + rule)
        assert c is not None
        assert {_DYN + b for b in bars} <= set(c.triggers)
        assert _DYN + "hasStrikerVelocity" in c.triggers
        # ANY + gui:anyValue: one filled trigger is enough to fire; the
        # calculation itself skips while an input is unresolved.
        assert c.trigger_logic is TriggerLogic.ANY
