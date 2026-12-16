"""
Dataclasses describing ontology classes, properties, and QUDT units for form building.

Role
----
Home for the public data model produced by
:class:`~dynamat.ontology.schema.gui_schema_builder.GUISchemaBuilder` and
consumed across the GUI layer — widget factory, form manager, layout
manager, and group builders. Keeping the data shapes separate from the
builder lets consumers import the types without pulling the SPARQL /
QUDT / cache dependencies that the builder needs. Also hosts
:func:`order_form_groups`, the one rule for ordering form groups by
``gui:hasGroupOrder``, so the metadata and GUI layers cannot drift.

Ontology Terms
--------------
- ``rdfs:label`` / ``rdfs:comment`` — labels and descriptions copied
  onto :class:`ClassMetadata` and :class:`PropertyMetadata`
- ``rdfs:domain`` / ``rdfs:range`` / ``rdfs:subClassOf`` — drive the
  ``domain_class`` / ``range_class`` / ``parent_classes`` fields
- ``gui:hasDisplayName`` / ``gui:hasFormGroup`` / ``gui:hasDisplayOrder``
  / ``gui:hasGroupOrder`` / ``gui:isReadOnly`` / ``gui:hasDefaultValue``
  — form-rendering hints mapped to :class:`PropertyMetadata` fields
- ``dyn:isRequired`` / ``dyn:hasMinValue`` / ``dyn:hasMaxValue`` /
  ``dyn:hasUnit`` / ``dyn:hasWidgetType`` — extra widget constraints
- ``qudt:hasQuantityKind`` — quantity kind URI stored on measurement
  properties
- ``owl:FunctionalProperty`` — reflected in ``is_functional``

Related Modules
---------------
- :mod:`dynamat.ontology.schema.gui_schema_builder` — producer that
  populates these dataclasses from SPARQL results
- :mod:`dynamat.gui.core.widget_factory` — consumes
  :class:`PropertyMetadata` to pick widgets
- :mod:`dynamat.gui.builders.group_builder` — consumes form groups
  from :class:`ClassMetadata`
- :mod:`dynamat.gui.builders.layout_manager` —
  ``get_group_display_order`` delegates to :func:`order_form_groups`
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List


def _extract_display_name(name: str) -> str:
    """
    Split a camelCase identifier into a title-cased human label.

    Strips a leading ``has`` prefix (when followed by more characters)
    and inserts a space before each uppercase transition. Returns the
    result title-cased. Shared by :class:`PropertyMetadata` and
    :class:`ClassMetadata` for their fallback ``display_name`` / ``label``
    derivation.

    Parameters
    ----------
    name : str
        camelCase local name (e.g. ``hasOriginalLength`` or ``Specimen``).

    Returns
    -------
    str
        Title-cased label (e.g. ``Original Length`` or ``Specimen``).
    """
    if name.startswith("has") and len(name) > 3:
        name = name[3:]
    result = ""
    for i, char in enumerate(name):
        if char.isupper() and i > 0:
            result += " "
        result += char
    return result.title()


@dataclass
class UnitInfo:
    """
    A QUDT measurement unit paired with its quantity kind.

    Populates the unit combo box for measurement widgets. The ``is_default``
    flag marks the unit the owning property declares via ``dyn:hasUnit``.

    Attributes
    ----------
    symbol : str
        Display symbol (e.g. ``mm``, ``kg``).
    uri : str
        QUDT unit URI (e.g. ``unit:MilliM``, ``unit:KiloGM``).
    name : str
        Full human-readable name (e.g. ``Millimeter``).
    quantity_kind : str
        Quantity-kind URI (e.g. ``qkdv:Length``).
    is_default : bool
        ``True`` if this is the unit flagged as default for the owning
        property.
    """
    symbol: str          # Display symbol (mm, kg, etc.)
    uri: str            # QUDT URI (unit:MilliM, unit:KiloGM)
    name: str           # Full name (Millimeter, Kilogram)
    quantity_kind: str  # Quantity kind URI (qkdv:Length, qkdv:Mass)
    is_default: bool = False


@dataclass
class PropertyMetadata:
    """
    Per-property metadata bundle consumed by the form builder.

    Carries everything a widget factory needs to render and validate a
    single property: its URI identity, display hints from ``gui:``
    annotations, the resolved XSD/object data type, and — for measurement
    properties — the QUDT quantity kind plus a pre-expanded list of
    compatible :class:`UnitInfo` entries.

    Attributes
    ----------
    uri : str
        Fully qualified property URI.
    name : str
        Local name (URI fragment), e.g. ``hasOriginalLength``.
    display_name : str
        Human-readable label shown next to the widget.
    form_group : str
        ``gui:hasFormGroup`` value — section of the form this widget
        belongs to. Properties without a form group are filtered out
        upstream; this field is therefore always present.
    display_order : int
        Ordering within the form group (``gui:hasDisplayOrder``).
    data_type : str
        Resolved primitive type — one of ``string``, ``integer``,
        ``double``, ``float``, ``boolean``, ``date``, ``uri``, ``object``.
    is_functional : bool
        ``True`` if the property is an ``owl:FunctionalProperty``.
    is_required : bool
        ``True`` if ``dyn:isRequired`` is asserted.
    valid_values : list of str
        Enumeration values for combo-box-style widgets, if any.
    default_unit : str or None
        Default ``qudt:unit`` URI for measurement properties.
    range_class : str or None
        ``rdfs:range`` URI when the property is an object property.
    domain_class : str or None
        The class whose metadata triggered this record's creation.
    description : str
        ``rdfs:comment`` content.
    widget_type : str or None
        Explicit override from ``dyn:hasWidgetType``.
    min_value, max_value : float or None
        Numeric bounds from ``dyn:hasMinValue`` / ``dyn:hasMaxValue``.
    max_length : int or None
        Maximum string length if constrained.
    pattern : str or None
        Regex pattern constraint.
    group_order : int or None
        ``gui:hasGroupOrder`` — ordering of the group the property sits in.
        Required for form properties (checked by
        :class:`~dynamat.ontology.schema.gui_schema_builder.GUISchemaBuilder`);
        ``None`` only on hand-built metadata, which
        :func:`order_form_groups` rejects with a :class:`TypeError`.
    is_read_only : bool
        ``True`` if ``gui:isReadOnly`` is asserted.
    requires_provenance : bool
        ``True`` if ``gui:requiresProvenance`` is asserted.  Dispatches
        the widget factory to :class:`ProvenancedQuantityValueWidget`
        instead of the plain :class:`QuantityValueWidget`.  Used on
        catalog-class measurement properties (Material, StrainGauge,
        future PhaseDescriptor) where the user authors values and must
        record source / citation / contributor up-front.
    is_bounds : bool
        ``True`` when the class being formed constrains this property
        with ``sh:node dyn:BoundsQuantityValueShape`` — i.e. the value
        is a lower/upper corridor, not a point measurement.  Class-
        contextual (the same property is a point ``qudt:QuantityValue``
        on ``dyn:Material`` but a bounds BNode on
        ``dyn:JCParameterBounds``), so it is resolved per class at
        metadata-build time from the SHACL shape, not from a property-
        global annotation.  Dispatches the widget factory to
        :class:`BoundsQuantityValueWidget` and takes priority over
        ``requires_provenance``.
    quantity_kind : str or None
        ``qudt:hasQuantityKind`` URI for measurement properties.
    compatible_units : list of UnitInfo or None
        Pre-expanded unit list for the quantity kind. Only populated for
        measurement properties.
    is_measurement_property : bool
        ``True`` when the property resolves to a numeric type with a
        ``dyn:hasUnit`` default.
    default_value : Any or None
        Initial widget value from ``gui:hasDefaultValue``.
    value_role : str or None
        ``dyn:hasValueRole`` of a measurement property as a role word
        (``"Specified"`` / ``"Measured"`` / ``"Determined"``,
        :mod:`dynamat.ontology.value_roles`): the role of a value
        entered in the field.
    value_role_order : tuple of str
        ``dyn:hasValueRoleOrder``: the roles the property can hold, in
        read order (the entry role alone when the property has no list;
        empty for a property that is not a measurement).  The catalog's
        :class:`ProvenancedQuantityValueWidget` offers these in its role
        combo.
    value_role_literature : str or None
        ``dyn:hasLiteratureValueRole``: the role of a value whose source
        is ``"Literature"``, where it is not :attr:`value_role`.
    """
    uri: str
    name: str
    display_name: str
    form_group: str
    display_order: int
    data_type: str
    is_functional: bool
    is_required: bool
    valid_values: List[str]
    default_unit: str | None
    range_class: str | None
    domain_class: str | None
    description: str

    # Enhanced fields for better GUI support
    widget_type: str | None = None
    min_value: float | None = None
    max_value: float | None = None
    max_length: int | None = None
    pattern: str | None = None
    group_order: int | None = None
    is_read_only: bool = False
    requires_provenance: bool = False
    is_bounds: bool = False

    # Unit-related fields
    quantity_kind: str | None = None
    compatible_units: List[UnitInfo] | None = field(default_factory=list)
    is_measurement_property: bool = False
    default_value: Any | None = None

    # Value roles (dyn:hasValueRole / hasValueRoleOrder / hasLiteratureValueRole)
    value_role: str | None = None
    value_role_order: tuple[str, ...] = ()
    value_role_literature: str | None = None

    def __post_init__(self):
        """Normalise the data type, back-fill ``display_name``, and trim enumeration values."""
        self.data_type = self.data_type.lower()
        if not self.display_name:
            self.display_name = _extract_display_name(self.name)
        # Note: properties without formGroup are filtered out upstream, not defaulted here.
        if self.valid_values:
            self.valid_values = [v.strip() for v in self.valid_values if v.strip()]

    @property
    def is_numeric(self) -> bool:
        """``True`` when the resolved data type is integer, double, or float."""
        return self.data_type in ["integer", "double", "float"]

    @property
    def is_text(self) -> bool:
        """``True`` when the resolved data type is string-like."""
        return self.data_type in ["string", "data"]

    @property
    def suggested_widget_type(self) -> str:
        """
        Pick the best-fit widget type for this property.

        Resolution order:

        1. Explicit ``widget_type`` (from ``dyn:hasWidgetType``).
        2. Object property — ``combo`` when enumeration values are known,
           else ``object_combo`` (populated from instances at runtime).
        3. Any property with ``valid_values`` — ``combo``.
        4. Primitive type fallbacks: ``checkbox`` / ``date`` / ``spinbox``
           / ``double_spinbox``.
        5. ``text_area`` when ``description`` mentions ``note``.
        6. Default: ``line_edit``.

        Returns
        -------
        str
            One of ``combo``, ``object_combo``, ``checkbox``, ``date``,
            ``spinbox``, ``double_spinbox``, ``text_area``, ``line_edit``,
            or any explicit override.
        """
        # 1. Explicit widget_type always wins
        if self.widget_type:
            return self.widget_type

        # 2. For object properties, check if we have valid_values (enumeration-like)
        if self.data_type == "object":
            if self.valid_values and len(self.valid_values) > 0:
                # Has enumeration values - use regular combo
                return "combo"
            else:
                # No enumeration - query for instances
                return "object_combo"

        # 3. Then check for valid_values on data properties
        if self.valid_values:
            return "combo"

        # 4. Rest of the checks...
        elif self.data_type == "boolean":
            return "checkbox"
        elif self.data_type == "date":
            return "date"
        elif self.data_type == "integer":
            return "spinbox"
        elif self.data_type in ["double", "float"]:
            return "double_spinbox"
        elif "note" in self.description.lower():
            return "text_area"
        else:
            return "line_edit"


# Sort key for a group with no properties: after every ontology-declared
# gui:hasGroupOrder, which are small integers in practice.
_EMPTY_GROUP_ORDER = 999


def order_form_groups(
    form_groups: dict[str, list[PropertyMetadata]],
) -> list[str]:
    """
    Order form group names by their minimum ``gui:hasGroupOrder``.

    The single implementation of form-group ordering.  A group's
    position is the smallest ``group_order`` among its properties, so
    moving one high-priority property into a group pulls the whole
    group forward.  Empty groups sort last (``_EMPTY_GROUP_ORDER``);
    ties break alphabetically, case-insensitively.
    :meth:`ClassMetadata.get_ordered_groups` applies it to a class's
    groups, and
    :func:`dynamat.gui.builders.layout_manager.get_group_display_order`
    delegates to it for the layout layer, which holds only the
    ``form_groups`` mapping (often a subset of a class's groups).

    Parameters
    ----------
    form_groups : dict of str to list of PropertyMetadata
        Mapping of ``gui:hasFormGroup`` name to the group's properties.

    Returns
    -------
    list of str
        Group names in display order.

    Raises
    ------
    TypeError
        If any property in a non-empty group has ``group_order=None``
        (no ``gui:hasGroupOrder``).  The message names the group and
        every property lacking the annotation.  ``gui:hasGroupOrder``
        is required on every form property and
        :class:`~dynamat.ontology.schema.gui_schema_builder.GUISchemaBuilder`
        checks it at the source, so reaching this error means a
        :class:`PropertyMetadata` was built by hand or bypassed that
        check.

    Examples
    --------
    >>> def prop(name, group_order):
    ...     return PropertyMetadata(
    ...         uri=f"dyn:{name}", name=name, display_name="", form_group="",
    ...         display_order=1, data_type="string", is_functional=True,
    ...         is_required=False, valid_values=[], default_unit=None,
    ...         range_class=None, domain_class=None, description="",
    ...         group_order=group_order,
    ...     )
    >>> order_form_groups({
    ...     "Geometry": [prop("hasLength", 3), prop("hasShape", 1)],
    ...     "Identification": [prop("hasName", 2)],
    ...     "Empty": [],
    ... })
    ['Geometry', 'Identification', 'Empty']
    """
    def group_order(group_name: str) -> int:
        props = form_groups[group_name]
        if not props:
            return _EMPTY_GROUP_ORDER
        unordered = [p.name for p in props if p.group_order is None]
        if unordered:
            raise TypeError(
                f"Cannot order form group {group_name!r}: "
                f"{len(unordered)} of its {len(props)} properties have no "
                f"gui:hasGroupOrder (group_order is None): {', '.join(unordered)}"
            )
        return min(p.group_order for p in props)

    return sorted(form_groups, key=lambda g: (group_order(g), g.lower()))


@dataclass
class ClassMetadata:
    """
    Per-class metadata bundle — the top-level payload consumed by form builders.

    Aggregates a class's identity (URI, label, parent chain) with its full
    property list already organised into form groups. One
    :class:`ClassMetadata` represents exactly what the form builder needs
    to render a ``dyn:`` class as a PyQt form.

    Attributes
    ----------
    uri : str
        Fully qualified class URI.
    name : str
        Local name (URI fragment), e.g. ``Specimen``.
    label : str
        Human-readable label (``rdfs:label`` or derived from ``name``).
    description : str
        ``rdfs:comment`` content.
    parent_classes : list of str
        URIs of all ``rdfs:subClassOf`` ancestors.
    properties : list of PropertyMetadata
        Every property in this class's domain (including inherited ones).
    form_groups : dict
        Mapping of ``gui:hasFormGroup`` name → ordered property list.
    is_abstract : bool
        ``True`` if the class is abstract and cannot be instantiated.
    validation_rules : dict
        Free-form validation rule bundle — populated by downstream
        SHACL/constraint loaders.
    creation_template : str or None
        Optional template name for pre-filled instance creation.
    """
    uri: str
    name: str
    label: str
    description: str
    parent_classes: List[str]
    properties: List[PropertyMetadata]
    form_groups: Dict[str, List[PropertyMetadata]]

    is_abstract: bool = False
    validation_rules: Dict[str, Any] = field(default_factory=dict)
    creation_template: str | None = None

    def __post_init__(self):
        """Back-fill ``label`` from the local name when not supplied."""
        if not self.label:
            self.label = _extract_display_name(self.name)

    def get_required_properties(self) -> List[PropertyMetadata]:
        """
        List the subset of properties flagged ``dyn:isRequired``.

        Returns
        -------
        list of PropertyMetadata
            Properties with ``is_required=True``, preserving the order of
            :attr:`properties`.
        """
        return [prop for prop in self.properties if prop.is_required]

    def get_ordered_groups(self) -> list[str]:
        """
        Return this class's form group names in display order.

        Applies :func:`order_form_groups` to :attr:`form_groups`: groups
        sort by their minimum ``gui:hasGroupOrder``, empty groups last,
        ties alphabetically.

        Returns
        -------
        list of str
            Form group names in display order.

        Raises
        ------
        TypeError
            If a property in a non-empty group has ``group_order=None``;
            see :func:`order_form_groups`.
        """
        return order_form_groups(self.form_groups)


__all__ = [
    "UnitInfo",
    "PropertyMetadata",
    "ClassMetadata",
    "order_form_groups",
]
