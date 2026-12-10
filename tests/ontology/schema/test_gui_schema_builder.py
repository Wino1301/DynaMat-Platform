"""Unit tests for dynamat.ontology.schema.gui_schema_builder.

GUISchemaBuilder produces the ``ClassMetadata`` payload that every form
builder in the GUI consumes. Tests exercise the public API against the
real session-scoped ``ontology_manager`` fixture so the data shapes
match what production code receives.

Validates that:
- ``get_class_metadata_for_form`` returns a fully populated
  ``ClassMetadata`` for known classes (Specimen, Material, SHPBCompression).
- Property metadata is inferred correctly (data_type, default_unit,
  measurement-property flag, widget hints).
- Form groups exist and the ordering helper returns them sorted.
- Inheritance is honoured — subclass metadata includes inherited
  properties from parent classes.
- ``get_selector_roles`` and ``get_display_properties`` return correctly
  structured lists for classes that carry the relevant annotations.
- ``get_statistics`` returns the full TypedDict shape with all four
  top-level sections; ``get_class_metadata_summary`` aggregates the
  flat summary.
- A form property (``gui:hasFormGroup``) without ``gui:hasGroupOrder``
  fails the class build with one ``MissingGroupOrderError`` naming
  every violator.  ``TestGroupOrderCoverage`` runs that check over
  every class of the real ontology.
"""

import logging

import pytest
from rdflib import OWL, RDF, Graph, URIRef

from dynamat.ontology import ClassMetadata, PropertyMetadata
from dynamat.ontology.schema import gui_schema_builder as gsb
from dynamat.ontology.schema import GUISchemaBuilder, MissingGroupOrderError


# ============================================================================
# get_class_metadata_for_form — core API
# ============================================================================

class TestGetClassMetadataForForm:
    """The headline API consumed by every form builder."""

    def test_specimen_metadata_basic_shape(self, ontology_manager):
        class_uri = str(ontology_manager.DYN.Specimen)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        assert isinstance(metadata, ClassMetadata)
        assert metadata.uri == class_uri
        assert metadata.label == "Specimen"
        assert len(metadata.properties) > 0
        assert len(metadata.form_groups) > 0

    def test_material_metadata_returns_class_metadata(self, ontology_manager):
        """A different class — same return type."""
        class_uri = str(ontology_manager.DYN.Material)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        assert isinstance(metadata, ClassMetadata)
        assert metadata.uri == class_uri

    def test_property_metadata_inference(self, ontology_manager):
        """OriginalLength: measurement, double, has default unit."""
        class_uri = str(ontology_manager.DYN.Specimen)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        length_prop = next(
            (p for p in metadata.properties if "OriginalLength" in p.name),
            None,
        )
        assert length_prop is not None
        assert isinstance(length_prop, PropertyMetadata)
        assert length_prop.data_type == "double"
        assert length_prop.is_measurement_property is True
        assert length_prop.default_unit is not None
        assert "unit:MilliM" in length_prop.default_unit

    def test_properties_have_form_group_assigned(self, ontology_manager):
        """Every property in the result must have a form_group — properties
        without one are filtered upstream before reaching ClassMetadata."""
        class_uri = str(ontology_manager.DYN.Specimen)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        for prop in metadata.properties:
            assert prop.form_group, (
                f"Property {prop.name} has no form_group — should have been "
                f"filtered upstream"
            )

    def test_form_groups_have_specimen_groups(self, ontology_manager):
        """Standard groups defined in specimen_class.ttl must be present."""
        class_uri = str(ontology_manager.DYN.Specimen)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        group_names = set(metadata.form_groups.keys())
        assert "Identification" in group_names
        assert "GeometryDimensions" in group_names

    def test_get_ordered_groups_returns_sorted(self, ontology_manager):
        """Identification should appear at or near the top of the order."""
        class_uri = str(ontology_manager.DYN.Specimen)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        groups = metadata.get_ordered_groups()
        assert "Identification" in groups[:2]

    def test_properties_carry_uri_and_display_name(self, ontology_manager):
        class_uri = str(ontology_manager.DYN.Specimen)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        for prop in metadata.properties:
            assert prop.uri.startswith("http"), f"{prop.name} has bad URI"
            assert prop.display_name, f"{prop.name} has no display_name"

    def test_subclass_inherits_properties(self, ontology_manager):
        """SHPBCompression inherits from MechanicalTest / Activity / Entity.
        Its metadata must include properties from those parent classes."""
        class_uri = str(ontology_manager.DYN.SHPBCompression)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        prop_names = [p.name for p in metadata.properties]
        # From Entity (via hasName/hasTestID)
        assert "hasTestID" in prop_names
        # From Activity
        assert "hasUser" in prop_names
        # From MechanicalTest
        assert "hasTestDate" in prop_names
        # SHPBCompression-specific
        assert "hasStrikerVelocity" in prop_names

    def test_property_set_is_unique(self, ontology_manager):
        """Inheritance must not produce duplicate property entries."""
        class_uri = str(ontology_manager.DYN.Specimen)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        names = [p.name for p in metadata.properties]
        assert len(names) == len(set(names)), (
            f"Duplicate properties detected: "
            f"{[n for n in names if names.count(n) > 1]}"
        )


# ============================================================================
# Form group ordering
# ============================================================================

class TestFormGroupOrdering:

    def test_groups_sorted_by_minimum_group_order(self, ontology_manager):
        """get_ordered_groups uses the min ``group_order`` per group."""
        class_uri = str(ontology_manager.DYN.Specimen)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        ordered = metadata.get_ordered_groups()
        # Compute expected order from the live data
        def group_order(group_name: str) -> int:
            props = metadata.form_groups.get(group_name, [])
            orders = [p.group_order for p in props if p.group_order is not None]
            return min(orders) if orders else 999
        expected = sorted(metadata.form_groups.keys(), key=group_order)
        assert ordered == expected

    def test_every_group_has_at_least_one_property(self, ontology_manager):
        class_uri = str(ontology_manager.DYN.Specimen)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        for group, props in metadata.form_groups.items():
            assert len(props) > 0, f"Group {group} is empty in form_groups"


# ============================================================================
# get_selector_roles
# ============================================================================

class TestGetSelectorRoles:
    """``gui:hasSelectorRole`` annotations group properties for selector
    dialogs (column / detail / filter). Only classes whose properties
    carry these annotations return non-empty maps."""

    def test_returns_dict(self, ontology_manager):
        class_uri = str(ontology_manager.DYN.Specimen)
        roles = ontology_manager.gui_schema_builder.get_selector_roles(class_uri)
        assert isinstance(roles, dict)

    def test_role_entries_have_required_keys(self, ontology_manager):
        """When the class carries selector-role annotations, every entry
        in every role list has the TypedDict shape."""
        class_uri = str(ontology_manager.DYN.Specimen)
        roles = ontology_manager.gui_schema_builder.get_selector_roles(class_uri)
        for role_name, entries in roles.items():
            for entry in entries:
                assert "uri" in entry
                assert "display_name" in entry
                assert "display_order" in entry
                assert isinstance(entry["display_order"], int)

    def test_each_role_list_sorted_by_display_order(self, ontology_manager):
        class_uri = str(ontology_manager.DYN.Specimen)
        roles = ontology_manager.gui_schema_builder.get_selector_roles(class_uri)
        for role_name, entries in roles.items():
            orders = [e["display_order"] for e in entries]
            assert orders == sorted(orders), (
                f"Role {role_name} entries not sorted by display_order"
            )


# ============================================================================
# get_display_properties
# ============================================================================

class TestGetDisplayProperties:
    """``gui:hasDisplayName`` annotations mark read-only display properties."""

    def test_returns_list(self, ontology_manager):
        class_uri = str(ontology_manager.DYN.Specimen)
        props = ontology_manager.gui_schema_builder.get_display_properties(class_uri)
        assert isinstance(props, list)

    def test_entries_have_required_keys(self, ontology_manager):
        class_uri = str(ontology_manager.DYN.Specimen)
        props = ontology_manager.gui_schema_builder.get_display_properties(class_uri)
        for entry in props:
            assert "uri" in entry
            assert "display_name" in entry
            assert "display_order" in entry

    def test_sorted_by_display_order(self, ontology_manager):
        class_uri = str(ontology_manager.DYN.Specimen)
        props = ontology_manager.gui_schema_builder.get_display_properties(class_uri)
        orders = [p["display_order"] for p in props]
        assert orders == sorted(orders)


# ============================================================================
# get_statistics — TypedDict shape pinning
# ============================================================================

class TestGetStatistics:
    """Statistics payload is consumed by health dashboards + the
    OntologyManager.get_statistics aggregator."""

    def test_top_level_keys_exact(self, ontology_manager):
        # Trigger at least one metadata build first
        ontology_manager.get_class_metadata_for_form(
            str(ontology_manager.DYN.Specimen)
        )
        stats = ontology_manager.gui_schema_builder.get_statistics()
        assert set(stats.keys()) == {
            "configuration", "execution", "health", "content"
        }

    def test_configuration_readiness_flags(self, ontology_manager):
        stats = ontology_manager.gui_schema_builder.get_statistics()
        cfg = stats["configuration"]
        assert cfg["sparql_executor_ready"] is True
        assert cfg["namespace_manager_ready"] is True
        assert cfg["cache_ready"] is True
        assert cfg["qudt_manager_ready"] is True
        assert isinstance(cfg["caching_enabled"], bool)

    def test_execution_section_after_builds(self, ontology_manager):
        # Build metadata for two distinct classes
        ontology_manager.get_class_metadata_for_form(
            str(ontology_manager.DYN.Specimen)
        )
        ontology_manager.get_class_metadata_for_form(
            str(ontology_manager.DYN.Material)
        )
        stats = ontology_manager.gui_schema_builder.get_statistics()
        ex = stats["execution"]
        # The build counters cover at least the two classes we triggered;
        # other tests in the session may have triggered more
        assert ex["metadata_builds"]["total_builds"] >= 2
        assert ex["metadata_builds"]["unique_classes"] >= 2
        assert isinstance(ex["property_extraction"]["by_class"], dict)
        assert isinstance(ex["property_extraction"]["average_properties_per_class"], float)
        assert isinstance(ex["form_groups"]["by_class"], dict)
        assert isinstance(ex["form_groups"]["average_groups_per_class"], float)

    def test_health_unit_lookup_success_rate_bounded(self, ontology_manager):
        ontology_manager.get_class_metadata_for_form(
            str(ontology_manager.DYN.Specimen)
        )
        stats = ontology_manager.gui_schema_builder.get_statistics()
        h = stats["health"]
        unit_lookups = h["unit_lookups"]
        assert "success" in unit_lookups
        assert "failed" in unit_lookups
        assert "no_quantity_kind" in unit_lookups
        # Success rate is a fraction in [0, 1]
        assert 0.0 <= h["unit_lookup_success_rate"] <= 1.0

    def test_content_widget_type_inferences_is_dict(self, ontology_manager):
        ontology_manager.get_class_metadata_for_form(
            str(ontology_manager.DYN.Specimen)
        )
        stats = ontology_manager.gui_schema_builder.get_statistics()
        wt = stats["content"]["widget_type_inferences"]
        assert isinstance(wt, dict)


# ============================================================================
# get_class_metadata_summary
# ============================================================================

class TestGetClassMetadataSummary:

    def test_summary_keys_exact(self, ontology_manager):
        ontology_manager.get_class_metadata_for_form(
            str(ontology_manager.DYN.Specimen)
        )
        summary = ontology_manager.gui_schema_builder.get_class_metadata_summary()
        assert set(summary.keys()) == {
            "classes_processed",
            "total_properties_extracted",
            "total_form_groups",
            "unit_lookup_success_rate",
        }

    def test_summary_classes_processed_is_list(self, ontology_manager):
        ontology_manager.get_class_metadata_for_form(
            str(ontology_manager.DYN.Specimen)
        )
        summary = ontology_manager.gui_schema_builder.get_class_metadata_summary()
        assert isinstance(summary["classes_processed"], list)
        # The specimen URI should be in the processed list
        assert any("Specimen" in c for c in summary["classes_processed"])

    def test_summary_totals_are_non_negative_ints(self, ontology_manager):
        ontology_manager.get_class_metadata_for_form(
            str(ontology_manager.DYN.Specimen)
        )
        summary = ontology_manager.gui_schema_builder.get_class_metadata_summary()
        assert summary["total_properties_extracted"] >= 0
        assert summary["total_form_groups"] >= 0

    def test_summary_success_rate_bounded(self, ontology_manager):
        summary = ontology_manager.gui_schema_builder.get_class_metadata_summary()
        assert 0.0 <= summary["unit_lookup_success_rate"] <= 1.0


# ============================================================================
# is_bounds — class-contextual bounds discrimination from the SHACL shape
# ============================================================================

class TestBoundsDiscrimination:
    """``PropertyMetadata.is_bounds`` is set per class from the SHACL shape.

    A :class:`dyn:JCParameterBounds` card constrains its five Johnson-Cook
    parameter paths with ``sh:node dyn:BoundsQuantityValueShape``; the same
    properties are point ``qudt:QuantityValue`` values on
    :class:`dyn:Material`.  The flag must therefore depend on the class
    being formed, not on a property-global annotation.
    """

    # On the JCParameterBounds form A/n are the gray-zone JC subproperties
    # (hasJC*), B/C/m the bare predicates.
    _BOUNDS_PARAMS = {
        "hasJCYieldStrength",
        "hasHardeningConstant",
        "hasJCHardeningExponent",
        "hasStrainRateCoefficient",
        "hasThermalSofteningCoefficient",
    }

    # On the Material form the abstract parents (hasYieldStrength /
    # hasHardeningExponent) appear instead of the JC children — point values,
    # never bounds.
    _MATERIAL_MECH_PARAMS = {
        "hasYieldStrength",
        "hasHardeningConstant",
        "hasHardeningExponent",
        "hasStrainRateCoefficient",
        "hasThermalSofteningCoefficient",
    }

    def test_jc_params_are_bounds_on_jcparameterbounds(self, ontology_manager):
        md = ontology_manager.get_class_metadata_for_form(
            str(ontology_manager.DYN.JCParameterBounds)
        )
        flagged = {p.name for p in md.properties if p.is_bounds}
        assert flagged == self._BOUNDS_PARAMS

    def test_reference_strain_rate_is_not_bounds(self, ontology_manager):
        # hasReferenceStrainRate is a point QuantityValue on the same form;
        # it must NOT be flagged as bounds.
        md = ontology_manager.get_class_metadata_for_form(
            str(ontology_manager.DYN.JCParameterBounds)
        )
        ref = next(p for p in md.properties if p.name == "hasReferenceStrainRate")
        assert ref.is_bounds is False

    def test_same_params_are_not_bounds_on_material(self, ontology_manager):
        # The class-contextual guarantee: hasYieldStrength is a point value
        # on Material even though hasJCYieldStrength is a bounds corridor on
        # JCParameterBounds.
        md = ontology_manager.get_class_metadata_for_form(
            str(ontology_manager.DYN.Material)
        )
        for p in md.properties:
            if p.name in self._MATERIAL_MECH_PARAMS:
                assert p.is_bounds is False

    def test_specimen_has_no_bounds_properties(self, ontology_manager):
        # A class with no bounds-shaped paths leaves every flag False.
        md = ontology_manager.get_class_metadata_for_form(
            str(ontology_manager.DYN.Specimen)
        )
        assert all(p.is_bounds is False for p in md.properties)

    def test_material_class_not_on_bounds_form(self, ontology_manager):
        # The catalog editor authors Level-2 (target-material) cards only;
        # hasMaterialClass is intentionally un-annotated (derivable from the
        # target, never read on a Level-2 card) so it must NOT surface on
        # the form, while hasTargetMaterial must.
        md = ontology_manager.get_class_metadata_for_form(
            str(ontology_manager.DYN.JCParameterBounds)
        )
        names = {p.name for p in md.properties}
        assert "hasMaterialClass" not in names
        assert "hasTargetMaterial" in names


# ============================================================================
# gui:hasGroupOrder producer check
# ============================================================================

_DYN = "https://dynamat.utep.edu/ontology#"
_SYNTH_CLASS = f"{_DYN}SynthClass"


def _row(name: str, *, group: str | None = "Main", order: int | None = 1) -> dict:
    """One SPARQL result row as ``_get_class_properties_for_class`` receives it.

    Unbound OPTIONAL variables are omitted, matching ``SPARQLExecutor``.
    """
    row = {"property": f"{_DYN}{name}", "propertyName": name, "range": "xsd:string"}
    if group is not None:
        row["formGroup"] = group
    if order is not None:
        row["groupOrder"] = order
    return row


class _FakeExecutor:
    def __init__(self, rows: list[dict]):
        self.rows = rows
        # The builder reads the value-role annotations (an RDF list) from
        # the executor's graph; the fake rows carry none.
        self.graph = Graph()

    def execute_query(self, query, bindings=None):
        return list(self.rows)


def _fresh_builder(ontology_manager) -> GUISchemaBuilder:
    """A builder sharing the session's components but not its statistics."""
    return GUISchemaBuilder(
        ontology_manager.sparql_executor,
        ontology_manager.namespace_manager,
        ontology_manager.cache,
        ontology_manager.qudt_manager,
    )


@pytest.fixture
def synth_builder(ontology_manager, monkeypatch):
    """A fresh builder whose property query returns ``synth_builder.rows``."""
    builder = _fresh_builder(ontology_manager)
    fake = _FakeExecutor([])
    monkeypatch.setattr(builder, "sparql", fake)
    monkeypatch.setattr(builder, "_is_functional_property", lambda uri: True)
    monkeypatch.setattr(builder, "_get_valid_values_for_property", lambda uri: [])
    builder.rows = fake.rows
    return builder


class TestMissingGroupOrderCheck:

    def test_raises_naming_class_and_every_violator(self, synth_builder):
        synth_builder.rows.extend([
            _row("hasOrdered", order=2),
            _row("hasFirstLoose", order=None),
            _row("hasFirstLoose", order=None),  # DISTINCT can still repeat a property
            _row("hasNotInForm", group=None, order=None),  # no form group: not a form property
            _row("hasSecondLoose", group="Other", order=None),
        ])
        with pytest.raises(MissingGroupOrderError) as excinfo:
            synth_builder._get_class_properties_for_class(_SYNTH_CLASS)
        error = excinfo.value
        assert isinstance(error, ValueError)
        assert error.class_uri == _SYNTH_CLASS
        assert error.property_uris == [f"{_DYN}hasFirstLoose", f"{_DYN}hasSecondLoose"]
        assert str(error) == (
            "SynthClass: 2 form properties have gui:hasFormGroup but no "
            "gui:hasGroupOrder: hasFirstLoose, hasSecondLoose"
        )

    def test_fully_ordered_class_reports_nothing(self, synth_builder, caplog):
        synth_builder.rows.extend([_row("hasA", order=1), _row("hasB", group="Other", order=2)])
        with caplog.at_level(logging.ERROR, logger=gsb.__name__):
            props = synth_builder._get_class_properties_for_class(_SYNTH_CLASS)
        assert [p.group_order for p in props] == [1, 2]
        assert not caplog.records


def _group_order_violations(ontology_manager) -> tuple[int, list[tuple[str, str]]]:
    """Run the producer's group-order check over every ``owl:Class``.

    Returns ``(classes_with_form_properties, [(class, property), ...])``
    with URIs shortened to local names.  Calls
    ``_get_class_properties_for_class`` on a fresh builder: that is where
    the check runs, and it bypasses the metadata cache.
    """
    builder = _fresh_builder(ontology_manager)
    classes = sorted({
        str(c) for c in ontology_manager.graph.subjects(RDF.type, OWL.Class)
        if isinstance(c, URIRef)
    })
    form_classes = 0
    violations: list[tuple[str, str]] = []
    for class_uri in classes:
        try:
            properties = builder._get_class_properties_for_class(class_uri)
        except MissingGroupOrderError as error:
            form_classes += 1
            violations.extend(
                (class_uri.split("#")[-1], uri.split("#")[-1]) for uri in error.property_uris
            )
        else:
            form_classes += bool(properties)
    return form_classes, violations


# 70 classes had at least one form property on 2026-09-23; the floor guards
# against the loop silently visiting nothing (e.g. after a namespace change).
_MIN_FORM_CLASSES = 60


class TestGroupOrderCoverage:

    def test_every_form_property_has_group_order(self, ontology_manager):
        """Every property with ``gui:hasFormGroup`` declares ``gui:hasGroupOrder``.

        Runs the producer's own check over every ``owl:Class`` in the
        real ontology.  The rule is always enforced (the 2026-09-23
        backfill annotated the last 62 properties, 252 class/property
        pairs across 30 classes), so a new form property without the
        annotation fails here and stops its class's form from building.
        """
        form_classes, violations = _group_order_violations(ontology_manager)
        assert form_classes >= _MIN_FORM_CLASSES, form_classes
        assert violations == [], (
            f"{len(violations)} (class, property) pairs lack gui:hasGroupOrder: {violations}"
        )


class TestResolvedGroupOrderTies:
    """Group orders chosen from the page that renders or fills the class.

    Each case was a tie on ``gui:hasGroupOrder`` settled by the
    alphabetical fallback until 2026-09-23; the value now carries the
    intent, so a tie-break change cannot move these groups.
    """

    @pytest.mark.parametrize("class_name, before, after", [
        # Pulse characteristics are read-only values computed from the
        # TestConditions striker velocity and the BarConfiguration striker
        # and incident bars (gui_shpb_rules.ttl shpb_calc_00x, re-run when
        # any of the three changes); the equipment page provides them
        # right after TestConditions.  The shared
        # HighTemperatureTesting group moved to 7, still last on every
        # other MechanicalTest class.
        ("SHPBCompression", "TestConditions", "PulseCharacteristics"),
        ("SHPBCompression", "PulseCharacteristics", "HighTemperatureTesting"),
        # The calibration wizard picks the method before the ensemble shape
        # (training page controls, export page "Run" block).  The group
        # reaches every model's ensemble through the model-agnostic
        # dyn:EnsembleAggregationActivity, so ZA sorts the same way.
        ("EnsembleCalibrationActivity", "Method", "EnsembleConfig"),
        ("ZAEnsembleCalibrationActivity", "Method", "EnsembleConfig"),
        # The catalog editor names a pulse-shaper disc from its material
        # and geometry, a stack from its layers; the consensus-sourced
        # rise time follows either.
        ("PulseShaperDisc", "MaterialProperties", "Performance"),
        ("PulseShaperStack", "StackLayers", "Performance"),
    ])
    def test_group_precedes(self, ontology_manager, class_name, before, after):
        metadata = ontology_manager.get_class_metadata_for_form(
            f"https://dynamat.utep.edu/ontology#{class_name}"
        )
        groups = metadata.get_ordered_groups()
        orders = {
            name: min(p.group_order for p in props)
            for name, props in metadata.form_groups.items()
        }
        assert orders[before] < orders[after], (orders, groups)
        assert groups.index(before) < groups.index(after), groups
