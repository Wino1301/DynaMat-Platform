"""Unit tests for dynamat.ontology.validation.

This module hosts the SHACL-based validation stack used by every GUI
save path: ``ValidationSeverity`` enum, ``ValidationIssue`` and
``ValidationResult`` dataclasses, and the ``SHACLValidator`` class
that wraps ``pyshacl``. SHPB-specific business-rule tests live in
``test_validation_shpb.py``.

Validates that:
- ``ValidationSeverity`` exposes the three SHACL severities by their
  canonical string values.
- ``ValidationIssue.get_display_message`` formats the issue as
  ``[<property>] <message> (value: <v>)`` with graceful omissions.
- ``ValidationResult.has_blocking_issues`` / ``has_any_issues`` /
  ``get_all_issues`` / ``get_summary`` follow the documented contracts.
- ``SHACLValidator.validate`` on a valid specimen returns ``conforms=True``.
- ``SHACLValidator.validate`` on a malformed specimen returns
  ``conforms=False`` with at least one violation; the violation list
  surfaces the expected SpecimenID-required message.
- Default-factory lists on ``ValidationResult`` are per-instance (no
  shared-mutable-default trap).
- A ``dyn:BoundsQuantityValue`` corridor written by
  ``rdf_core.create_bounds_quantity_value`` conforms, and the point-value
  ``dyn:QuantityValueShape`` never fires on it; ``dyn:BoundsQuantityValueShape``
  reaches a typed corridor through ``sh:targetClass`` (a typed node with
  no ``qudt:lowerBound`` is caught) and an untyped legacy corridor
  through ``sh:targetSubjectsOf qudt:lowerBound`` (an inverted legacy
  corridor is caught).
"""

import pytest
from rdflib import BNode, Graph, URIRef, Literal, RDF, RDFS, XSD

from dynamat.ontology import (
    SHACLValidator,
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
    create_validator,
)


# ============================================================================
# ValidationSeverity enum
# ============================================================================

class TestValidationSeverity:

    def test_violation_value(self):
        assert ValidationSeverity.VIOLATION.value == "Violation"

    def test_warning_value(self):
        assert ValidationSeverity.WARNING.value == "Warning"

    def test_info_value(self):
        assert ValidationSeverity.INFO.value == "Info"

    def test_three_severities_total(self):
        """Pin the exact set so a fourth severity addition is a deliberate
        decision (touches the SHACL severity mapping too)."""
        assert {s.value for s in ValidationSeverity} == {
            "Violation", "Warning", "Info",
        }


# ============================================================================
# ValidationIssue dataclass + get_display_message
# ============================================================================

class TestValidationIssue:

    def test_construction_required_fields(self):
        issue = ValidationIssue(
            severity=ValidationSeverity.VIOLATION,
            message="Required field missing",
        )
        assert issue.severity == ValidationSeverity.VIOLATION
        assert issue.message == "Required field missing"

    def test_optional_fields_default_none(self):
        issue = ValidationIssue(
            severity=ValidationSeverity.INFO, message="m",
        )
        assert issue.focus_node is None
        assert issue.result_path is None
        assert issue.value is None
        assert issue.source_shape is None


class TestGetDisplayMessage:
    """Format: ``[<property-local-name>] <message> (value: <v>)`` with
    bracket prefix + trailing value omitted when fields are missing."""

    def test_message_only(self):
        issue = ValidationIssue(
            severity=ValidationSeverity.VIOLATION,
            message="Required",
        )
        assert issue.get_display_message() == "Required"

    def test_with_property_path(self):
        issue = ValidationIssue(
            severity=ValidationSeverity.VIOLATION,
            message="Required",
            result_path="https://dynamat.utep.edu/ontology#hasSpecimenID",
        )
        assert issue.get_display_message() == "[hasSpecimenID] Required"

    def test_with_property_path_and_value(self):
        issue = ValidationIssue(
            severity=ValidationSeverity.VIOLATION,
            message="Too big",
            result_path="dyn:hasLength",
            value="999",
        )
        result = issue.get_display_message()
        assert "[hasLength]" in result
        assert "Too big" in result
        assert "(value: 999)" in result

    def test_value_without_path(self):
        """No path → no leading bracket, but the trailing value still
        appears."""
        issue = ValidationIssue(
            severity=ValidationSeverity.WARNING,
            message="Odd value",
            value="42",
        )
        assert issue.get_display_message() == "Odd value (value: 42)"


# ============================================================================
# ValidationResult dataclass + helpers
# ============================================================================

class TestValidationResultDefaults:

    def test_construction_with_only_conforms(self):
        r = ValidationResult(conforms=True)
        assert r.conforms is True
        assert r.violations == []
        assert r.warnings == []
        assert r.infos == []
        assert r.raw_report is None

    def test_default_lists_are_per_instance(self):
        """``field(default_factory=list)`` must produce a fresh list per
        instance — regression guard against shared-mutable-default."""
        r1 = ValidationResult(conforms=True)
        r2 = ValidationResult(conforms=True)
        assert r1.violations is not r2.violations
        assert r1.warnings is not r2.warnings
        assert r1.infos is not r2.infos


class TestHasBlockingIssues:

    def test_returns_false_when_no_violations(self):
        r = ValidationResult(conforms=True)
        assert r.has_blocking_issues() is False

    def test_returns_true_with_one_violation(self):
        r = ValidationResult(
            conforms=False,
            violations=[ValidationIssue(ValidationSeverity.VIOLATION, "x")],
        )
        assert r.has_blocking_issues() is True

    def test_warnings_alone_do_not_block(self):
        r = ValidationResult(
            conforms=True,
            warnings=[ValidationIssue(ValidationSeverity.WARNING, "w")],
        )
        assert r.has_blocking_issues() is False

    def test_infos_alone_do_not_block(self):
        r = ValidationResult(
            conforms=True,
            infos=[ValidationIssue(ValidationSeverity.INFO, "i")],
        )
        assert r.has_blocking_issues() is False


class TestHasAnyIssues:

    def test_empty(self):
        assert ValidationResult(conforms=True).has_any_issues() is False

    def test_with_violation(self):
        r = ValidationResult(
            conforms=False,
            violations=[ValidationIssue(ValidationSeverity.VIOLATION, "x")],
        )
        assert r.has_any_issues() is True

    def test_with_warning_only(self):
        r = ValidationResult(
            conforms=True,
            warnings=[ValidationIssue(ValidationSeverity.WARNING, "w")],
        )
        assert r.has_any_issues() is True

    def test_with_info_only(self):
        r = ValidationResult(
            conforms=True,
            infos=[ValidationIssue(ValidationSeverity.INFO, "i")],
        )
        assert r.has_any_issues() is True


class TestGetAllIssues:

    def test_empty_returns_empty(self):
        assert ValidationResult(conforms=True).get_all_issues() == []

    def test_order_is_violation_warning_info(self):
        v = ValidationIssue(ValidationSeverity.VIOLATION, "v")
        w = ValidationIssue(ValidationSeverity.WARNING, "w")
        i = ValidationIssue(ValidationSeverity.INFO, "i")
        r = ValidationResult(
            conforms=False, violations=[v], warnings=[w], infos=[i],
        )
        all_issues = r.get_all_issues()
        assert all_issues == [v, w, i]


class TestGetSummary:

    def test_no_issues(self):
        assert ValidationResult(conforms=True).get_summary() == "No issues found"

    def test_violations_only(self):
        r = ValidationResult(
            conforms=False,
            violations=[
                ValidationIssue(ValidationSeverity.VIOLATION, "v1"),
                ValidationIssue(ValidationSeverity.VIOLATION, "v2"),
            ],
        )
        assert r.get_summary() == "2 violation(s)"

    def test_violations_and_warnings(self):
        r = ValidationResult(
            conforms=False,
            violations=[ValidationIssue(ValidationSeverity.VIOLATION, "v")],
            warnings=[ValidationIssue(ValidationSeverity.WARNING, "w")],
        )
        assert r.get_summary() == "1 violation(s), 1 warning(s)"

    def test_all_three_categories(self):
        r = ValidationResult(
            conforms=False,
            violations=[ValidationIssue(ValidationSeverity.VIOLATION, "v")],
            warnings=[ValidationIssue(ValidationSeverity.WARNING, "w")],
            infos=[ValidationIssue(ValidationSeverity.INFO, "i")],
        )
        summary = r.get_summary()
        assert "1 violation(s)" in summary
        assert "1 warning(s)" in summary
        assert "1 info" in summary


# ============================================================================
# SHACLValidator construction + integration
# ============================================================================

class TestSHACLValidatorConstruction:

    def test_loads_shapes_from_ontology_manager(self, ontology_manager):
        v = SHACLValidator(ontology_manager)
        assert v.ontology_manager is ontology_manager
        assert v.shapes_graph is not None
        assert len(v.shapes_graph) > 0

    def test_works_without_ontology_manager(self):
        """Notebook/script fallback path — resolves shapes via __file__
        relative path."""
        v = SHACLValidator()
        assert v.ontology_manager is None
        # Falls back to src/dynamat/ontology/shapes/ — should load
        assert v.shapes_graph is not None


# ============================================================================
# SHACLValidator.validate — happy + error paths against real ontology
# ============================================================================

class TestValidateValidSpecimen:
    """A complete Specimen with every required field must conform."""

    def _build_valid_specimen(self, ontology_manager) -> Graph:
        g = Graph()
        dyn = ontology_manager.DYN
        g.bind("dyn", dyn)
        s = URIRef("https://dynamat.utep.edu/ontology#SPN-TEST-001")
        g.add((s, RDF.type, dyn.Specimen))
        g.add((s, dyn.hasSpecimenID, Literal("DYNML-TEST-0001")))
        g.add((s, dyn.hasMaterial, dyn.Al6061_T6))
        g.add((dyn.Al6061_T6, RDF.type, dyn.Material))
        g.add((dyn.Al6061_T6, RDFS.label, Literal("Aluminum 6061-T6")))
        g.add((dyn.Al6061_T6, dyn.hasMaterialName, Literal("Al6061-T6")))
        g.add((s, dyn.hasSpecimenRole, dyn.TestSpecimen))
        g.add((s, dyn.hasShape, dyn.Cylindrical))
        g.add((s, dyn.hasCreatedBy, dyn.User_ErwinCazares))
        g.add((s, dyn.hasCreatedDate,
               Literal("2025-01-01T12:00:00", datatype=XSD.dateTime)))
        g.add((s, dyn.hasAppVersion, Literal("1.0.0")))
        return g

    def test_valid_specimen_conforms(self, ontology_manager):
        validator = create_validator(ontology_manager)
        g = self._build_valid_specimen(ontology_manager)
        result = validator.validate(g)
        if not result.conforms:
            for issue in result.violations:
                print(f"VIOLATION: {issue.message} ({issue.focus_node})")
        assert result.conforms is True

    def test_valid_specimen_has_no_violations(self, ontology_manager):
        validator = create_validator(ontology_manager)
        g = self._build_valid_specimen(ontology_manager)
        result = validator.validate(g)
        assert len(result.violations) == 0


class TestValidateInvalidSpecimen:
    """A specimen with only an rdf:type triple must fail multiple
    required-field shapes — including SpecimenID."""

    def test_invalid_specimen_does_not_conform(self, ontology_manager):
        validator = create_validator(ontology_manager)
        g = Graph()
        dyn = ontology_manager.DYN
        s = URIRef("https://dynamat.utep.edu/ontology#SPN-INVALID-001")
        g.add((s, RDF.type, dyn.Specimen))
        result = validator.validate(g)
        assert result.conforms is False

    def test_invalid_specimen_lists_violations(self, ontology_manager):
        validator = create_validator(ontology_manager)
        g = Graph()
        dyn = ontology_manager.DYN
        s = URIRef("https://dynamat.utep.edu/ontology#SPN-INVALID-002")
        g.add((s, RDF.type, dyn.Specimen))
        result = validator.validate(g)
        assert len(result.violations) > 0

    def test_invalid_specimen_surfaces_specimen_id_rule(self, ontology_manager):
        """The missing-ID rule must be in the violation list — a
        specific message-fragment check, not a full conformance test."""
        validator = create_validator(ontology_manager)
        g = Graph()
        dyn = ontology_manager.DYN
        s = URIRef("https://dynamat.utep.edu/ontology#SPN-INVALID-003")
        g.add((s, RDF.type, dyn.Specimen))
        result = validator.validate(g)
        messages = [v.message for v in result.violations]
        assert any("Specimen ID" in m for m in messages), (
            f"Expected 'Specimen ID' violation; got: {messages}"
        )

    def test_has_blocking_issues_flips_on_invalid(self, ontology_manager):
        """``has_blocking_issues()`` is what InstanceWriter checks before
        saving. Validate that a real bad graph trips it."""
        validator = create_validator(ontology_manager)
        g = Graph()
        dyn = ontology_manager.DYN
        s = URIRef("https://dynamat.utep.edu/ontology#SPN-INVALID-004")
        g.add((s, RDF.type, dyn.Specimen))
        result = validator.validate(g)
        assert result.has_blocking_issues() is True


# ============================================================================
# SHACLValidator.validate — bounds corridors (dyn:BoundsQuantityValue)
# ============================================================================

_QUDT_NS = "http://qudt.org/schema/qudt/"
_POINT_SHAPE_MESSAGE = "numericValue"


class TestBoundsCorridorValidation:
    """``dyn:BoundsQuantityValueShape`` validates typed and legacy corridors,
    and the point-value shape stays off them."""

    @staticmethod
    def _messages(result) -> list[str]:
        return [issue.message for issue in result.violations]

    def test_writer_corridor_conforms(self, ontology_manager):
        from dynamat.gui.parsers.rdf_core import create_bounds_quantity_value

        g = Graph()
        create_bounds_quantity_value(g, {
            "lower_bound": 30.0, "upper_bound": 2000.0,
            "unit": "http://qudt.org/vocab/unit/MegaPA",
            "quantity_kind": "http://qudt.org/vocab/quantitykind/ForcePerArea",
        })
        result = create_validator(ontology_manager).validate(g)
        assert result.conforms is True, self._messages(result)
        assert not any(
            _POINT_SHAPE_MESSAGE in m for m in self._messages(result)
        )

    def test_typed_corridor_without_lower_bound_is_caught(self, ontology_manager):
        """Only sh:targetClass reaches this node: it has no
        qudt:lowerBound, so sh:targetSubjectsOf alone would miss it."""
        dyn = ontology_manager.DYN
        g, b = Graph(), BNode()
        g.add((b, RDF.type, dyn.BoundsQuantityValue))
        g.add((b, URIRef(_QUDT_NS + "upperBound"),
               Literal(1.0, datatype=XSD.double)))
        result = create_validator(ontology_manager).validate(g)
        assert result.conforms is False
        assert any("lowerBound" in m for m in self._messages(result))
        assert not any(
            _POINT_SHAPE_MESSAGE in m for m in self._messages(result)
        )

    def test_untyped_legacy_corridor_still_validated(self, ontology_manager):
        """sh:targetSubjectsOf qudt:lowerBound keeps legacy nodes in scope:
        an inverted untyped corridor fails the lower < upper rule."""
        g, b = Graph(), BNode()
        g.add((b, URIRef(_QUDT_NS + "lowerBound"),
               Literal(5.0, datatype=XSD.double)))
        g.add((b, URIRef(_QUDT_NS + "upperBound"),
               Literal(1.0, datatype=XSD.double)))
        result = create_validator(ontology_manager).validate(g)
        assert result.conforms is False
        assert any("strictly less" in m for m in self._messages(result))
