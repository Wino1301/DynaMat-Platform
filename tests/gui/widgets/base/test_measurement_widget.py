"""Unit tests for dynamat.gui.widgets.base.measurement_widget.

``MeasurementWidget`` is the shared base of the measurement widgets: the
point value (:class:`QuantityValueWidget`, and through it
:class:`ProvenancedQuantityValueWidget`) and the bounds corridor
(:class:`BoundsQuantityValueWidget`).  Form-layer seams that need "any
measurement widget" dispatch on the base, so a new measurement shape is
picked up there without a new branch.  The unit machinery is concrete
code on the base; the value side is a set of ``NotImplementedError``
stubs, not an ABC (PyQt6's ``sip.wrappertype`` metaclass conflicts with
``ABCMeta``), so this file is what holds each member to the split.

Validates that:
- Every concrete member subclasses the base and overrides every
  value-side public method the base declares (the value side is read
  from the base as "surface minus the shared unit methods", so a method
  added there is checked here automatically).
- No member redefines the shared unit machinery (``getUnit`` /
  ``getUnitSymbol`` / ``setUnit`` / ``setUnitBySymbol`` and the private
  ``_build_unit_combobox`` / ``_populate_units`` / ``_normalize_uri`` /
  ``_connect_unit_signals``): one copy, on the base.
- The base's value-side stubs raise ``NotImplementedError`` rather than
  silently inheriting ``QWidget`` behaviour; ``setEnabled`` passes
  through to ``QWidget`` (members reach it through ``super()``).
- The shared unit behaviour holds through every member: default-unit
  selection by exact URI, by normalised (prefixed) URI and by the
  ``is_default`` flag, fallback to the first unit, ``setUnit`` matching a
  ``unit:`` CURIE against a full stored URI, an unknown URI / symbol
  raising ``ValueError`` with the selection left alone (from ``setUnit``
  / ``setUnitBySymbol`` and from ``setData``, which then writes no
  value; a widget with no unit choices drops the unit instead),
  ``unitChanged`` carrying the symbol, and
  an empty unit list hiding an empty combo (``getUnit`` and
  ``getUnitSymbol`` both ``""``).  ``_normalize_uri`` is
  ``NamespaceManager.normalize_qudt_uri``.
- Each member's ``DATA_PATTERN`` is non-empty and equals the
  ``"pattern"`` tag its ``getData`` emits.
- ``unitChanged`` and ``dataChanged`` (declared once on the base) fire on
  a unit change for every member.
- ``setData(getData())`` round-trips, ``setReadOnly`` / ``isReadOnly``
  round-trip, and ``setUnit`` works while read-only, for every member.
- The corridor is deliberately not a ``QuantityValueWidget``.
- Dispatch-site inventory: every ``isinstance(..., QuantityValueWidget)``
  (or ``ProvenancedQuantityValueWidget``) call under ``src/dynamat/gui``
  sits in a function on :data:`_POINT_ONLY_SITES`, and every entry on
  that list still has such a call.  A new site that tests only the
  point value therefore fails here until it is classified: either it
  needs the scalar / uncertainty (add it to the list with the reason) or
  it should dispatch on ``MeasurementWidget`` so the corridor is
  covered.  No site dispatches on the concrete corridor class
  (:data:`_CORRIDOR_ONLY_SITES` is empty); corridor handling goes
  through the base.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest

import dynamat.gui
from dynamat.gui.widgets.base.bounds_quantity_value_widget import (
    BoundsQuantityValueWidget,
)
from dynamat.gui.widgets.base.measurement_widget import MeasurementWidget
from dynamat.gui.widgets.base.provenanced_quantity_value_widget import (
    ProvenancedQuantityValueWidget,
)
from dynamat.gui.widgets.base.quantity_value_widget import QuantityValueWidget
from dynamat.ontology.query.quantity_helpers import (
    BOUNDS_PATTERN,
    QUANTITY_VALUE_PATTERN,
)

_MEGA_PA = "http://qudt.org/vocab/unit/MegaPA"
_PA = "http://qudt.org/vocab/unit/PA"
_FORCE_PER_AREA = "http://qudt.org/vocab/quantitykind/ForcePerArea"

_MEMBERS = (
    QuantityValueWidget,
    ProvenancedQuantityValueWidget,
    BoundsQuantityValueWidget,
)


def _units():
    return [
        SimpleNamespace(symbol="MPa", uri=_MEGA_PA, name="megapascal"),
        SimpleNamespace(symbol="Pa", uri=_PA, name="pascal"),
    ]


_UNSET = object()


def _make(cls, qtbot, *, default_unit=_MEGA_PA, available_units=_UNSET):
    """Build *cls* through the constructor signature the factory uses."""
    w = cls(
        default_unit=default_unit,
        available_units=_units() if available_units is _UNSET else available_units,
        property_uri="dyn:hasYieldStrength",
        quantity_kind=_FORCE_PER_AREA,
    )
    qtbot.addWidget(w)
    return w


def _surface() -> list[str]:
    """Public methods the base declares — the family contract."""
    return sorted(
        name
        for name, attr in vars(MeasurementWidget).items()
        if inspect.isfunction(attr) and not name.startswith("_")
    )


# Concrete on the base and shared by every member; a member must not
# redefine any of them (that would be a private copy drifting again).
_SHARED_UNIT_PUBLIC = ("getUnit", "getUnitSymbol", "setUnit", "setUnitBySymbol")
_SHARED_UNIT_PRIVATE = (
    "_build_unit_combobox", "_populate_units", "_normalize_uri",
    "_connect_unit_signals", "_unit_error", "_unit_index",
    "_unit_symbol_index", "_resolve_data_unit",
)


# The value-role slot: concrete on the base and shared by every member.
_SHARED_ROLE_PUBLIC = ("role", "setRole")


def _value_surface() -> list[str]:
    """Public methods every member must implement itself."""
    return [m for m in _surface()
            if m not in _SHARED_UNIT_PUBLIC + _SHARED_ROLE_PUBLIC]


# ============================================================================
# Family contract
# ============================================================================

class TestSurface:
    """The base declares the surface; every member implements all of it."""

    def test_surface_is_what_the_form_layer_relies_on(self):
        """Pin the declared surface so a removal is a visible change."""
        assert _surface() == sorted([
            "getUnit", "getUnitSymbol", "setUnit", "setUnitBySymbol",
            "role", "setRole",
            "getData", "setData", "clear",
            "setMinimum", "setMaximum", "setRange", "setDecimals",
            "setSingleStep",
            "setReadOnly", "isReadOnly", "setEnabled",
        ])

    @pytest.mark.parametrize("cls", _MEMBERS, ids=lambda c: c.__name__)
    def test_member_subclasses_base(self, cls):
        assert issubclass(cls, MeasurementWidget)

    @pytest.mark.parametrize("cls", _MEMBERS, ids=lambda c: c.__name__)
    @pytest.mark.parametrize("method", _value_surface())
    def test_member_overrides_every_value_method(self, cls, method):
        assert getattr(cls, method) is not getattr(MeasurementWidget, method), (
            f"{cls.__name__} inherits MeasurementWidget.{method} "
            "instead of implementing it"
        )

    @pytest.mark.parametrize("cls", _MEMBERS, ids=lambda c: c.__name__)
    @pytest.mark.parametrize(
        "method", _SHARED_UNIT_PUBLIC + _SHARED_UNIT_PRIVATE,
    )
    def test_member_inherits_the_shared_unit_machinery(self, cls, method):
        assert getattr(cls, method) is getattr(MeasurementWidget, method), (
            f"{cls.__name__} redefines MeasurementWidget.{method}; the unit "
            "machinery has one copy, on the base"
        )

    @pytest.mark.parametrize(
        "cls", [c for c in _MEMBERS if c is not ProvenancedQuantityValueWidget],
        ids=lambda c: c.__name__)
    @pytest.mark.parametrize("method", _SHARED_ROLE_PUBLIC)
    def test_member_inherits_the_role_slot(self, cls, method):
        assert getattr(cls, method) is getattr(MeasurementWidget, method)

    @pytest.mark.parametrize("method", _SHARED_ROLE_PUBLIC)
    def test_provenanced_role_slot_is_its_combo(self, method):
        """The one exception: the catalog widget's role is its role combo."""
        assert (getattr(ProvenancedQuantityValueWidget, method)
                is not getattr(MeasurementWidget, method))

    def test_shared_unit_methods_are_concrete_on_the_base(self):
        for method in _SHARED_UNIT_PUBLIC + _SHARED_UNIT_PRIVATE:
            assert method in vars(MeasurementWidget), method

    @pytest.mark.parametrize(
        "method", [m for m in _value_surface() if m != "setEnabled"],
    )
    def test_base_value_stubs_raise(self, qtbot, method):
        base = MeasurementWidget()
        qtbot.addWidget(base)
        arity = len(inspect.signature(getattr(base, method)).parameters)
        with pytest.raises(NotImplementedError, match=method):
            getattr(base, method)(*([0] * arity))

    def test_base_setenabled_passes_through_to_qwidget(self, qtbot):
        """Members call ``super().setEnabled`` to toggle the wrapper, so
        the base must not raise; the override check above still requires
        each member to cascade explicitly."""
        base = MeasurementWidget()
        qtbot.addWidget(base)
        base.setEnabled(False)
        assert base.isEnabled() is False
        base.setEnabled(True)
        assert base.isEnabled() is True

    def test_corridor_is_not_a_point_value(self):
        """Design pin: point-only sites must not sweep the corridor in."""
        assert not issubclass(BoundsQuantityValueWidget, QuantityValueWidget)


class TestDataPattern:

    def test_base_pattern_empty(self):
        assert MeasurementWidget.DATA_PATTERN == ""

    @pytest.mark.parametrize("cls, constant", [
        (QuantityValueWidget, QUANTITY_VALUE_PATTERN),
        (ProvenancedQuantityValueWidget, QUANTITY_VALUE_PATTERN),
        (BoundsQuantityValueWidget, BOUNDS_PATTERN),
    ], ids=lambda v: getattr(v, "__name__", v))
    def test_pattern_is_the_shared_constant(self, cls, constant):
        """The widget tag is the reader's constant, not a parallel literal.

        Writers (``rdf_core``, ``lattice_writer_helpers``,
        ``simulation_writer``) and readers (``quantity_helpers``) key on
        the same object, so the wire spelling lives in one place.
        """
        assert cls.DATA_PATTERN is constant

    @pytest.mark.parametrize("cls, expected", [
        (QuantityValueWidget, "quantity_value"),
        (ProvenancedQuantityValueWidget, "quantity_value"),
        (BoundsQuantityValueWidget, "bounds"),
    ], ids=lambda v: getattr(v, "__name__", v))
    def test_getdata_pattern_matches_class_attribute(self, qtbot, cls, expected):
        w = _make(cls, qtbot)
        assert cls.DATA_PATTERN == expected
        assert w.getData()["pattern"] == cls.DATA_PATTERN


@pytest.mark.parametrize("cls", _MEMBERS, ids=lambda c: c.__name__)
class TestSharedBehaviour:
    """Behaviour every member must show through the base surface."""

    def test_unit_changed_fires(self, qtbot, cls):
        w = _make(cls, qtbot)
        with qtbot.waitSignal(w.unitChanged, timeout=500) as blocker:
            w.setUnit(_PA)
        assert blocker.args == ["Pa"]

    def test_data_changed_fires_on_unit_change(self, qtbot, cls):
        w = _make(cls, qtbot)
        with qtbot.waitSignal(w.dataChanged, timeout=500):
            w.setUnit(_PA)

    def test_signals_are_the_base_signals(self, cls):
        """Declared once on the base, not redeclared per member."""
        assert "unitChanged" not in vars(cls)
        assert "dataChanged" not in vars(cls)

    def test_unit_accessors(self, qtbot, cls):
        w = _make(cls, qtbot)
        assert w.getUnit() == _MEGA_PA
        assert w.getUnitSymbol() == "MPa"
        w.setUnitBySymbol("Pa")
        assert w.getUnit() == _PA

    def test_setdata_getdata_round_trip(self, qtbot, cls):
        source = _make(cls, qtbot)
        source.setUnit(_PA)
        source.setMaximum(1e6)
        source.setData({**source.getData(), **_distinct_values(cls)})
        target = _make(cls, qtbot)
        target.setMaximum(1e6)
        target.setData(source.getData())
        assert target.getData() == source.getData()

    def test_clear_restores_fresh_state(self, qtbot, cls):
        w = _make(cls, qtbot)
        w.setData(_distinct_values(cls))
        w.clear()
        fresh = _make(cls, qtbot)
        fresh.clear()
        assert w.getData() == fresh.getData()

    def test_read_only_round_trip(self, qtbot, cls):
        w = _make(cls, qtbot)
        assert w.isReadOnly() is False
        w.setReadOnly(True)
        assert w.isReadOnly() is True
        assert w.unit_combobox.isEnabled() is False
        w.setReadOnly(False)
        assert w.isReadOnly() is False
        assert w.unit_combobox.isEnabled() is True

    def test_set_unit_works_while_read_only(self, qtbot, cls):
        """The calculation engine moves a derived field's unit
        programmatically on ``gui:isReadOnly`` properties."""
        w = _make(cls, qtbot)
        w.setReadOnly(True)
        w.setUnit(_PA)
        assert w.getUnit() == _PA

    def test_set_enabled_re_enables_unit_combo(self, qtbot, cls):
        w = _make(cls, qtbot)
        w.setEnabled(False)
        assert w.unit_combobox.isEnabled() is False
        w.setEnabled(True)
        assert w.unit_combobox.isEnabled() is True

    def test_range_setters_accept_values(self, qtbot, cls):
        w = _make(cls, qtbot)
        w.setRange(0.0, 50.0)
        w.setDecimals(2)
        w.setSingleStep(0.5)
        w.setData(_distinct_values(cls, big=True))
        numbers = [v for k, v in w.getData().items()
                   if k in ("value", "lower_bound", "upper_bound")]
        assert numbers and all(n <= 50.0 for n in numbers)


@pytest.mark.parametrize("cls", _MEMBERS, ids=lambda c: c.__name__)
class TestSharedUnitMachinery:
    """The base's unit machinery, exercised once through each member."""

    def test_default_by_exact_uri(self, qtbot, cls):
        w = _make(cls, qtbot, default_unit=_PA)
        assert (w.getUnit(), w.getUnitSymbol()) == (_PA, "Pa")

    def test_default_by_normalised_prefixed_uri(self, qtbot, cls):
        w = _make(cls, qtbot, default_unit="unit:PA")
        assert w.getUnit() == _PA

    def test_default_by_is_default_flag(self, qtbot, cls):
        units = [
            SimpleNamespace(symbol="MPa", uri=_MEGA_PA),
            SimpleNamespace(symbol="Pa", uri=_PA, is_default=True),
        ]
        w = _make(cls, qtbot, default_unit=None, available_units=units)
        assert w.getUnit() == _PA

    def test_falls_back_to_first_unit(self, qtbot, cls):
        w = _make(cls, qtbot, default_unit="unit:KiloPA")
        assert w.getUnit() == _MEGA_PA

    def test_tooltip_from_unit_name(self, qtbot, cls):
        from PyQt6.QtCore import Qt

        w = _make(cls, qtbot)
        tip = w.unit_combobox.itemData(1, Qt.ItemDataRole.ToolTipRole)
        assert tip == "pascal"

    def test_unknown_uri_and_symbol_raise_and_keep_selection(self, qtbot, cls):
        w = _make(cls, qtbot)
        with pytest.raises(ValueError, match="KiloPA"):
            w.setUnit("http://qudt.org/vocab/unit/KiloPA")
        with pytest.raises(ValueError, match="kPa"):
            w.setUnitBySymbol("kPa")
        assert w.getUnit() == _MEGA_PA

    def test_set_unit_normalises_curie(self, qtbot, cls):
        """A ``unit:`` CURIE selects the item stored as a full URI."""
        w = _make(cls, qtbot)
        w.setUnit("unit:PA")
        assert w.getUnit() == _PA

    def test_set_unit_matches_a_prefixed_stored_uri(self, qtbot, cls):
        """A unit record that stored the CURIE matches the full URI."""
        units = [SimpleNamespace(symbol="MPa", uri="unit:MegaPA"),
                 SimpleNamespace(symbol="Pa", uri="unit:PA")]
        w = _make(cls, qtbot, available_units=units)
        w.setUnit(_PA)
        assert w.getUnitSymbol() == "Pa"

    def test_set_data_curie_and_full_uri_agree(self, qtbot, cls):
        """After ``clear`` (index 0, MPa) a CURIE still selects Pa."""
        states = []
        for unit in ("unit:PA", _PA):
            w = _make(cls, qtbot)
            w.setMaximum(1e6)
            w.clear()
            w.setData({**_distinct_values(cls), "unit": unit})
            states.append(w.getData())
        assert states[0] == states[1]
        assert states[0]["unit"] == _PA

    def test_set_data_unknown_unit_raises_and_writes_nothing(self, qtbot, cls):
        w = _make(cls, qtbot)
        w.setMaximum(1e6)
        before = w.getData()
        with pytest.raises(ValueError, match="not one of this widget's units"):
            w.setData({**_distinct_values(cls), "unit": "unit:KiloPA"})
        assert w.getData() == before

    def test_unit_changed_carries_symbol_not_uri(self, qtbot, cls):
        w = _make(cls, qtbot)
        with qtbot.waitSignal(w.unitChanged, timeout=500) as blocker:
            w.setUnitBySymbol("Pa")
        assert blocker.args == ["Pa"]

    def test_empty_units_hide_an_empty_combo(self, qtbot, cls):
        """The converged no-units behaviour: no placeholder entry."""
        w = _make(cls, qtbot, default_unit=None, available_units=[])
        assert w.unit_combobox.count() == 0
        assert w.unit_combobox.isHidden() is True
        assert (w.getUnit(), w.getUnitSymbol()) == ("", "")

    def test_empty_units_drop_a_named_unit_in_set_data(self, qtbot, cls):
        """No unit choices: the unit is dropped (warned), not raised.

        Nothing is misread: ``getData`` still reports ``unit`` ``""``,
        which ``rdf_core.create_quantity_value`` refuses.  A direct
        ``setUnit`` still raises.
        """
        w = _make(cls, qtbot, default_unit=None, available_units=[])
        w.setData({**_distinct_values(cls), "unit": _PA})
        assert w.getUnit() == ""
        with pytest.raises(ValueError):
            w.setUnit(_PA)

    def test_normalize_uri_is_the_namespace_manager_expansion(self, cls):
        from dynamat.ontology.core.namespace_manager import NamespaceManager

        assert cls._normalize_uri("unit:PA") == _PA
        assert cls._normalize_uri("unit:PA") == (
            NamespaceManager.normalize_qudt_uri("unit:PA")
        )


def _distinct_values(cls, *, big: bool = False) -> dict:
    """A non-default payload in *cls*'s getData shape."""
    scale = 1000.0 if big else 1.0
    if cls is BoundsQuantityValueWidget:
        return {"lower_bound": 12.5 * scale, "upper_bound": 40.25 * scale}
    return {"value": 12.5 * scale, "uncertainty": 0.5}


# ============================================================================
# Dispatch-site inventory
# ============================================================================

# Functions under src/dynamat/gui that dispatch on the point-value type,
# keyed (path relative to dynamat/gui, qualified function name), with the
# reason the corridor must not take that branch.  Everything else that
# handles measurement widgets dispatches on MeasurementWidget.
_POINT_ONLY_SITES: dict[tuple[str, str], str] = {
    ("core/data_handler.py", "FormDataHandler._is_quantity_value_widget"):
        "probe for the scalar write in set_widget_value; the family goes "
        "through _is_measurement_widget",
    ("dependencies/dependency_manager.py",
     "DependencyManager._resolve_input_uncertainties"):
        "reads the uncertainty spinbox",
    ("dependencies/widget_values.py", "extract_widget_value"):
        "returns the scalar; the family branch returns getData()",
    ("dependencies/widget_values.py", "set_widget_value"):
        "accepts a bare scalar; the family branch takes only a dict",
    ("dependencies/widget_values.py", "set_widget_uncertainty"):
        "writes the uncertainty spinbox",
    ("dependencies/widget_values.py", "set_widget_source"):
        "marks a calculation target Computed; a scalar result only lands "
        "on a point value",
    ("dependencies/widget_values.py", "reset_widget_to_default"):
        "zeroes the value only; the family branch calls clear()",
    ("dependencies/widget_values.py", "connect_trigger_signal"):
        "value-bearing signals exclude provenance edits; the family "
        "branch uses dataChanged",
}

# Functions that dispatch on the concrete corridor class.  Empty by
# design: corridor handling goes through MeasurementWidget, so a sibling
# shape (e.g. an image threshold corridor) needs no new branch.
_CORRIDOR_ONLY_SITES: dict[tuple[str, str], str] = {}

_POINT_CLASSES = frozenset({"QuantityValueWidget", "ProvenancedQuantityValueWidget"})
_CORRIDOR_CLASSES = frozenset({"BoundsQuantityValueWidget"})


def _class_names(node: ast.expr):
    """Yield the class names an ``isinstance`` second argument names."""
    if isinstance(node, ast.Tuple):
        for element in node.elts:
            yield from _class_names(element)
    elif isinstance(node, ast.Name):
        yield node.id
    elif isinstance(node, ast.Attribute):
        yield node.attr


def _isinstance_sites(class_names: frozenset[str]) -> set[tuple[str, str]]:
    """Return ``(relative path, qualname)`` of every isinstance site."""
    root = Path(dynamat.gui.__file__).parent
    sites: set[tuple[str, str]] = set()
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        scope: list[str] = []

        class _Visitor(ast.NodeVisitor):
            def _scoped(self, node):
                scope.append(node.name)
                self.generic_visit(node)
                scope.pop()

            visit_FunctionDef = _scoped
            visit_AsyncFunctionDef = _scoped
            visit_ClassDef = _scoped

            def visit_Call(self, node):
                if (
                    isinstance(node.func, ast.Name)
                    and node.func.id == "isinstance"
                    and len(node.args) == 2
                    and class_names.intersection(_class_names(node.args[1]))
                ):
                    sites.add((relative, ".".join(scope) or "<module>"))
                self.generic_visit(node)

        _Visitor().visit(tree)
    return sites


class TestDispatchSiteInventory:

    def test_every_point_value_site_is_classified(self):
        unclassified = _isinstance_sites(_POINT_CLASSES) - _POINT_ONLY_SITES.keys()
        assert not unclassified, (
            "isinstance(..., QuantityValueWidget) outside the point-only "
            "allow-list; dispatch on MeasurementWidget so the bounds corridor "
            "is covered, or add the site to _POINT_ONLY_SITES with the reason "
            f"it needs the point value: {sorted(unclassified)}"
        )

    def test_allow_list_has_no_stale_entries(self):
        stale = _POINT_ONLY_SITES.keys() - _isinstance_sites(_POINT_CLASSES)
        assert not stale, f"allow-listed sites no longer dispatch: {sorted(stale)}"

    def test_no_site_dispatches_on_the_concrete_corridor(self):
        assert _isinstance_sites(_CORRIDOR_CLASSES) == set(_CORRIDOR_ONLY_SITES), (
            "dispatch on MeasurementWidget instead of BoundsQuantityValueWidget"
        )

    def test_walker_finds_the_family_sites(self):
        """Guard against a walker that silently finds nothing."""
        family = _isinstance_sites(frozenset({"MeasurementWidget"}))
        assert ("dependencies/widget_values.py", "extract_widget_unit") in family
        assert (
            "widgets/base/base_wizard_page.py", "BaseWizardPage._lock_one_widget"
        ) in family
