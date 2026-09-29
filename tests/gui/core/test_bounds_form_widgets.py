"""Guard test: parameter-bounds forms render every corridor as a bounds widget.

The JC and ZA parameter properties are shared between a parameter card
(a ``qudt:QuantityValue`` point value) and a parameter-bounds individual
(a ``dyn:BoundsQuantityValue`` corridor), so their ``rdfs:range`` is the
anonymous union ``[ owl:unionOf ( qudt:QuantityValue
dyn:BoundsQuantityValue ) ]``.  The schema builder copies ``rdfs:range``
into :attr:`PropertyMetadata.range_class` verbatim, which for these
properties is now a blank node.  Widget selection must not depend on it:
:func:`~dynamat.gui.core.widget_factory.resolve_widget_type` picks
``unit_value`` from ``compatible_units`` before it looks at
``range_class``, and the ``unit_value`` creator builds a
:class:`BoundsQuantityValueWidget` whenever the class's SHACL shape marks
the path as a corridor (:attr:`PropertyMetadata.is_bounds`).

Validates that:
- Every JC / ZA parameter property on ``dyn:JCParameterBounds`` /
  ``dyn:ZAParameterBounds`` is marked ``is_bounds`` and builds a
  :class:`BoundsQuantityValueWidget`, the dimensionless corridors
  (JC n / C / m, ZA n/m) included.
- The widget ledger records no mismatch for those forms.
- The union range yields no ``valid_values`` for the parameter
  properties (the range-individual query types nothing with a blank
  node), so no stray combo is offered.
"""

from __future__ import annotations

import pytest

from dynamat.gui.core.widget_factory import WidgetFactory
from dynamat.gui.widgets.base import BoundsQuantityValueWidget

_DYN = "https://dynamat.utep.edu/ontology#"

# Parameter properties shared between a card and a bounds individual,
# keyed by the bounds class.  Mirrors the ``owl:unionOf`` domains in
# material_class.ttl and za_calibration_class.ttl.
_BOUNDS_PARAMETERS: dict[str, set[str]] = {
    "JCParameterBounds": {
        "hasJCYieldStrength",
        "hasHardeningConstant",
        "hasJCHardeningExponent",
        "hasStrainRateCoefficient",
        "hasThermalSofteningCoefficient",
    },
    "ZAParameterBounds": {
        "hasZAYieldStrength",
        "hasZAHardeningExponent",
        "hasZA_C2",
        "hasZA_C3",
        "hasZA_C4",
        "hasZA_C5",
        "hasZA_C6",
    },
}


@pytest.mark.parametrize("bounds_class", sorted(_BOUNDS_PARAMETERS))
class TestBoundsFormWidgets:
    """Parameter corridors keep their bounds widget under the union range."""

    def _parameter_props(self, ontology_manager, bounds_class):
        metadata = ontology_manager.get_class_metadata_for_form(
            f"{_DYN}{bounds_class}"
        )
        expected = {f"{_DYN}{name}" for name in _BOUNDS_PARAMETERS[bounds_class]}
        props = [p for p in metadata.properties if p.uri in expected]
        assert {p.uri for p in props} == expected, (
            "parameter properties missing from the form metadata"
        )
        return props

    def test_parameters_marked_bounds(self, ontology_manager, bounds_class):
        props = self._parameter_props(ontology_manager, bounds_class)
        assert [p.name for p in props if not p.is_bounds] == []

    def test_union_range_offers_no_valid_values(self, ontology_manager, bounds_class):
        props = self._parameter_props(ontology_manager, bounds_class)
        assert {p.name: p.valid_values for p in props if p.valid_values} == {}

    def test_every_parameter_builds_bounds_widget(
        self, ontology_manager, qtbot, bounds_class
    ):
        props = self._parameter_props(ontology_manager, bounds_class)
        factory = WidgetFactory(ontology_manager)
        widgets = factory.create_widgets_for_properties(props)
        for widget in widgets.values():
            qtbot.addWidget(widget)

        wrong = {
            uri: type(widget).__name__
            for uri, widget in widgets.items()
            if not isinstance(widget, BoundsQuantityValueWidget)
        }
        assert wrong == {}

        report = factory.last_build
        assert report is not None
        assert len(report.records) == len(props)
        assert [
            (r.property_name, r.requested_type, r.created_type)
            for r in report.mismatches
        ] == []
