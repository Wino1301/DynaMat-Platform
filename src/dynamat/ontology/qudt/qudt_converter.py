"""
Ontology-driven unit conversion stack: scalar, array, property, and QV-dict.

Role
----
Central unit-conversion entry point for the platform.  Turns ontology
metadata (``dyn:hasUnit``, ``qudt:hasQuantityKind``) and runtime payloads
(widget ``QuantityValue`` dicts, numpy arrays) into SI values for
calculators and back again for display.  Structured in three
progressively higher-level layers so callers can drop in at whichever
abstraction matches their input shape.

Layers
------
- **Layer 1 — :class:`QUDTConverter`**: core math using
  :class:`~dynamat.ontology.qudt.qudt_manager.QUDTManager` data.
  Scalar + numpy-array conversion, SI auto-resolution, ratio-scale
  conversion-factor helper.
- **Layer 2 — :class:`PropertyUnitResolver`**: reads ``dyn:hasUnit`` and
  ``qudt:hasQuantityKind`` from the RDF graph for a property URI and
  runs Layer 1 conversions against those defaults.
- **Layer 3 — :class:`QVHelper`**: consumes the ``QuantityValue`` dict
  format emitted by widgets (``QuantityValueWidget.getData()``) and by
  the shared graph reader
  (:func:`dynamat.ontology.query.quantity_helpers.extract_quantity_value_dict`).

Typical flow (widget → calculator):
``widget.getData()`` → :meth:`QVHelper.qv_to_si` → calculator(SI inputs)
→ :meth:`QUDTConverter.from_si` → display.

Ontology Terms
--------------
- ``dyn:hasUnit`` — read on property definitions to get the canonical
  storage unit (what stored values use; display units are presentation only)
- ``qudt:hasQuantityKind`` — read on property definitions to get the quantity kind
- ``unit:`` — unit URIs passed through all conversion calls (e.g. ``unit:MilliM``, ``unit:M-PER-SEC``)
- ``qkdv:`` — quantity-kind URIs used to locate the SI base unit

Related Modules
---------------
- :mod:`dynamat.ontology.qudt.qudt_manager` — supplies
  :class:`QUDTManager` and :class:`QUDTUnit`; does the actual graph
  traversal and the raw conversion formula.
- :mod:`dynamat.ontology.types` — defines
  :class:`QuantityValueDict`, the payload shape consumed by
  :class:`QVHelper`.
- :mod:`dynamat.gui.widgets.quantity_value_widget` — source of the
  ``QuantityValue`` dicts that :class:`QVHelper` consumes.
- :mod:`dynamat.ontology.query.instance_query_builder` — another
  source of ``QuantityValue`` dicts (read path).
"""

from __future__ import annotations

import logging

import numpy as np
from rdflib import Graph

from ..core import NamespaceManager
from ..types import QuantityValueDict
from .qudt_manager import QUDTManager, QUDTUnit

logger = logging.getLogger(__name__)


# ============================================================================
# Layer 1 — Core Converter
# ============================================================================

class QUDTConverter:
    """
    Scalar and numpy-array unit conversion backed by QUDT ontology data.

    All conversions use the QUDT two-step formula:

    - ``SI = (value + offset) x multiplier``
    - ``target = (SI / to_multiplier) - to_offset``

    For **ratio-scale** units (``offset == 0``) the formula collapses to
    a single multiply, so :meth:`convert_array` hits a fast path.  For
    **interval-scale** units (``offset ≠ 0``, e.g. temperature) the full
    formula runs element-wise.

    SI base units are auto-resolved from QUDT data — no hardcoded map.
    For a given quantity kind, the SI unit is the one with
    ``conversion_multiplier == 1.0`` and ``conversion_offset == 0.0``.

    Parameters
    ----------
    qudt_manager : QUDTManager
        Loaded QUDT manager instance.  If not yet loaded, ``load()`` is
        called during construction.

    Attributes
    ----------
    _qm : QUDTManager
        The underlying data source.
    _si_unit_cache : dict[str, str]
        Unit URI → resolved SI unit URI, populated lazily by
        :meth:`resolve_si_unit_for`.

    Raises
    ------
    ValueError
        If ``qudt_manager`` is falsy.

    Notes
    -----
    Delegates URI normalisation to :meth:`QUDTManager.normalize_unit_uri`
    and the load-state check to :attr:`QUDTManager.is_loaded`, so
    conversion behaviour stays consistent with the underlying data
    source without any private-attribute reach-through.
    """

    def __init__(self, qudt_manager: QUDTManager):
        if not qudt_manager:
            raise ValueError("QUDTManager instance is required")
        self._qm = qudt_manager
        if not self._qm.is_loaded:
            self._qm.load()
        # Cache: unit URI → resolved SI unit URI
        self._si_unit_cache: dict[str, str] = {}

    # ---- Scalar conversion ------------------------------------------------

    def convert(self, value: float, from_unit: str, to_unit: str) -> float:
        """
        Convert a scalar between two QUDT units.

        Parameters
        ----------
        value : float
            Numeric value in ``from_unit``.
        from_unit : str
            Source unit URI (full or prefixed, e.g. ``'unit:MilliM'``).
        to_unit : str
            Target unit URI.

        Returns
        -------
        float
            The value expressed in ``to_unit``.

        Raises
        ------
        ValueError
            If either unit is unknown or the two are incompatible.
        """
        return self._qm.convert_value(value, from_unit, to_unit)

    def to_si(self, value: float, from_unit: str) -> float:
        """
        Convert a scalar to the SI base unit of its quantity kind.

        Resolves the SI base unit from ``from_unit``'s quantity kind and
        delegates to :meth:`convert`.  Returns ``value`` unchanged when
        ``from_unit`` is already SI.

        Parameters
        ----------
        value : float
            Numeric value in ``from_unit``.
        from_unit : str
            Source unit URI.

        Returns
        -------
        float
            The value in SI base unit.
        """
        si_unit = self.resolve_si_unit_for(from_unit)
        if si_unit == self._qm.normalize_unit_uri(from_unit):
            return value
        return self._qm.convert_value(value, from_unit, si_unit)

    def from_si(self, si_value: float, to_unit: str) -> float:
        """
        Convert a scalar from SI base unit to a target unit.

        Resolves the SI base unit from ``to_unit``'s quantity kind and
        delegates to :meth:`convert`.  Returns ``si_value`` unchanged
        when ``to_unit`` is the SI unit.

        Parameters
        ----------
        si_value : float
            Value in SI base unit.
        to_unit : str
            Target unit URI.

        Returns
        -------
        float
            The value expressed in ``to_unit``.
        """
        si_unit = self.resolve_si_unit_for(to_unit)
        if si_unit == self._qm.normalize_unit_uri(to_unit):
            return si_value
        return self._qm.convert_value(si_value, si_unit, to_unit)

    # ---- Array conversion -------------------------------------------------

    def convert_array(self, array: np.ndarray, from_unit: str, to_unit: str) -> np.ndarray:
        """
        Convert a numpy array between two QUDT units.

        Fast path for **ratio-scale** units: both offsets are zero, so
        the array is multiplied by a single scalar factor.  Interval
        scales (e.g. temperature) fall through to the full two-step
        formula applied element-wise.

        Parameters
        ----------
        array : numpy.ndarray
            Input array in ``from_unit``.
        from_unit : str
            Source unit URI.
        to_unit : str
            Target unit URI.

        Returns
        -------
        numpy.ndarray
            New array in ``to_unit``.  When ``from_unit == to_unit`` the
            returned array is ``array.copy()`` if available, otherwise
            the input is returned unchanged.
        """
        from_u = self._resolve_unit(from_unit)
        to_u = self._resolve_unit(to_unit)

        if from_u.uri == to_u.uri:
            return array.copy() if hasattr(array, 'copy') else array

        # Fast path: ratio scale (both offsets zero)
        if from_u.conversion_offset == 0.0 and to_u.conversion_offset == 0.0:
            factor = from_u.conversion_multiplier / to_u.conversion_multiplier
            return array * factor

        # Full formula path (interval scale, e.g. temperature)
        si = (array + from_u.conversion_offset) * from_u.conversion_multiplier
        return (si / to_u.conversion_multiplier) - to_u.conversion_offset

    def array_to_si(self, array: np.ndarray, from_unit: str) -> np.ndarray:
        """
        Convert a numpy array to SI base units.

        Parameters
        ----------
        array : numpy.ndarray
            Input array in ``from_unit``.
        from_unit : str
            Source unit URI.

        Returns
        -------
        numpy.ndarray
            Array in SI base units.
        """
        si_unit = self.resolve_si_unit_for(from_unit)
        return self.convert_array(array, from_unit, si_unit)

    def array_from_si(self, si_array: np.ndarray, to_unit: str) -> np.ndarray:
        """
        Convert a numpy array from SI base units to a target unit.

        Parameters
        ----------
        si_array : numpy.ndarray
            Input array in SI base unit.
        to_unit : str
            Target unit URI.

        Returns
        -------
        numpy.ndarray
            Array expressed in ``to_unit``.
        """
        si_unit = self.resolve_si_unit_for(to_unit)
        return self.convert_array(si_array, si_unit, to_unit)

    # ---- Conversion factor ------------------------------------------------

    def get_conversion_factor(self, from_unit: str, to_unit: str) -> float:
        """
        Return the multiplicative factor between two ratio-scale units.

        Valid only when both units have ``conversion_offset == 0``.
        Interval-scale units (temperature) have no well-defined scalar
        factor and raise instead.

        Parameters
        ----------
        from_unit : str
            Source unit URI.
        to_unit : str
            Target unit URI.

        Returns
        -------
        float
            Factor such that ``target_value = source_value * factor``.
            Returns ``1.0`` if the two unit URIs resolve to the same unit.

        Raises
        ------
        ValueError
            If either unit has a non-zero offset.
        """
        from_u = self._resolve_unit(from_unit)
        to_u = self._resolve_unit(to_unit)

        if from_u.conversion_offset != 0.0 or to_u.conversion_offset != 0.0:
            raise ValueError(
                f"get_conversion_factor() only valid for ratio-scale units "
                f"(offset=0). Got offsets: {from_u.symbol}={from_u.conversion_offset}, "
                f"{to_u.symbol}={to_u.conversion_offset}. "
                f"Use convert() or convert_array() instead."
            )

        if from_u.uri == to_u.uri:
            return 1.0

        return from_u.conversion_multiplier / to_u.conversion_multiplier

    # ---- SI resolution (from QUDT data, NOT hardcoded) --------------------

    def resolve_si_unit_for(self, unit_uri: str) -> str:
        """
        Find the SI base unit for a given unit's quantity kind.

        Looks up the unit's quantity kind(s) in :class:`QUDTManager`,
        then searches the units registered for each kind and picks the
        one with ``conversion_multiplier == 1.0`` and
        ``conversion_offset == 0.0``.  Results are memoised in
        ``_si_unit_cache``.

        Parameters
        ----------
        unit_uri : str
            Any QUDT unit URI (full or prefixed).

        Returns
        -------
        str
            Full SI base unit URI.  If no SI candidate is found for the
            unit's quantity kinds, the input unit is returned as a
            fallback and a warning is logged (covers supplemental /
            custom quantity kinds that lack a canonical base).

        Raises
        ------
        ValueError
            If ``unit_uri`` is unknown to :class:`QUDTManager`.
        """
        normalized = self._qm.normalize_unit_uri(unit_uri)

        # Check cache first
        if normalized in self._si_unit_cache:
            return self._si_unit_cache[normalized]

        unit = self._qm.get_unit_by_uri(normalized)
        if not unit:
            raise ValueError(f"Unit not found in QUDT: {unit_uri}")

        # Already SI? (multiplier=1.0 and offset=0.0)
        if unit.conversion_multiplier == 1.0 and unit.conversion_offset == 0.0:
            self._si_unit_cache[normalized] = normalized
            return normalized

        # Search through the unit's quantity kinds for the SI base unit
        for qk in unit.quantity_kinds:
            si_uri = self.find_si_unit_for_quantity_kind(qk)
            if si_uri:
                self._si_unit_cache[normalized] = si_uri
                return si_uri

        # Fallback: if no unit with multiplier=1.0 found, the unit itself
        # might be the most "base" unit for a custom QK (e.g., supplemental).
        # In that case, converting to itself is a no-op.
        logger.warning(
            f"No SI base unit (multiplier=1.0, offset=0.0) found for "
            f"quantity kinds {unit.quantity_kinds} of {unit_uri}. "
            f"Returning unit itself as fallback."
        )
        self._si_unit_cache[normalized] = normalized
        return normalized

    def find_unit_with_multiplier(
        self,
        quantity_kind_uri: str,
        multiplier: float,
        *,
        rel_tol: float = 1e-9,
    ) -> str | None:
        """
        Find a ratio-scale unit in *quantity_kind_uri* whose
        ``conversion_multiplier`` matches *multiplier* within *rel_tol*.

        Compositional unit resolution helper.  Given a Length unit's
        ``conversion_multiplier`` squared, searching the ``qkdv:Area``
        units returns the matching Area unit — e.g. ``unit:IN``
        (multiplier ``0.0254``) → square ``6.4516e-4`` → ``unit:IN2``.
        Purely data-driven: no length→area URI table is needed because
        QUDT already records both factors and quantity-kind memberships.

        Parameters
        ----------
        quantity_kind_uri : str
            Target quantity kind URI (e.g.
            ``http://qudt.org/vocab/quantitykind/Area``).
        multiplier : float
            Desired ``conversion_multiplier``.  Caller computes this from
            the input unit(s) — e.g.
            ``length.conversion_multiplier ** 2``.
        rel_tol : float, default ``1e-9``
            Relative tolerance for the multiplier comparison.  QUDT
            stores factors to high precision, so a tight tolerance is
            appropriate.

        Returns
        -------
        str or None
            Full URI of the first matching ratio-scale unit
            (``conversion_offset == 0``).  ``None`` when no candidate is
            within tolerance, when *multiplier* is zero, or when the
            quantity kind has no registered units.
        """
        if multiplier == 0 or quantity_kind_uri is None:
            return None
        units = self._qm.get_units_for_quantity_kind(quantity_kind_uri)
        if not units:
            return None
        target = abs(multiplier)
        for u in units:
            if u.conversion_offset != 0.0:
                continue
            if abs(u.conversion_multiplier - multiplier) / target <= rel_tol:
                return u.uri
        return None

    def find_si_unit_for_quantity_kind(self, quantity_kind_uri: str) -> str | None:
        """
        Find the SI unit of a quantity kind.

        Candidates are the kind's ratio-scale units with
        ``conversion_multiplier == 1.0``; on a tie the shortest URI
        wins.  The curated dictionary allows ties only between aliases
        that convert identically (e.g. ``unit:NUM`` over ``unit:UNITLESS``
        for DimensionlessRatio).  Per-unit counterpart:
        :meth:`resolve_si_unit_for`.

        Parameters
        ----------
        quantity_kind_uri : str
            Full quantity-kind URI (e.g.
            ``http://qudt.org/vocab/quantitykind/Area``).

        Returns
        -------
        str or None
            Full SI unit URI, or ``None`` when the kind has no
            registered units or no multiplier-1.0 candidate.
        """
        units = self._qm.get_units_for_quantity_kind(quantity_kind_uri)
        if not units:
            return None

        candidates = [
            u for u in units
            if u.conversion_multiplier == 1.0 and u.conversion_offset == 0.0
        ]

        if not candidates:
            return None

        if len(candidates) == 1:
            return candidates[0].uri

        # Multiple candidates — pick shortest URI as heuristic
        candidates.sort(key=lambda u: len(u.uri))
        logger.debug(
            f"Multiple SI candidates for {quantity_kind_uri}: "
            f"{[c.uri for c in candidates]}. Picking {candidates[0].uri}"
        )
        return candidates[0].uri

    # ---- Internal helpers -------------------------------------------------

    def _resolve_unit(self, unit_uri: str) -> QUDTUnit:
        """Look up a :class:`QUDTUnit`, raising ``ValueError`` if not found."""
        normalized = self._qm.normalize_unit_uri(unit_uri)
        unit = self._qm.get_unit_by_uri(normalized)
        if not unit:
            raise ValueError(f"Unit not found in QUDT: {unit_uri}")
        return unit


# ============================================================================
# Layer 2 — Property Unit Resolver
# ============================================================================

class PropertyUnitResolver:
    """
    Resolve ``dyn:hasUnit`` / ``qudt:hasQuantityKind`` for a property URI.

    Given a property URI (e.g. ``dyn:hasOriginalLength``), reads its
    default unit and quantity kind directly from the RDF graph — no
    hardcoded maps — then runs Layer-1 conversions against those
    defaults.  Both lookups are memoised per-instance.  All URI
    resolution goes through
    :class:`~dynamat.ontology.core.NamespaceManager`, so prefix handling
    stays consistent with the rest of the platform.

    Parameters
    ----------
    ontology_graph : rdflib.Graph
        Loaded ontology graph containing the property definitions.
    converter : QUDTConverter
        Layer-1 converter used to perform the actual conversions.
    namespace_manager : NamespaceManager, optional
        Namespace registry used for prefixed-URI resolution.  When
        omitted, a fresh :class:`NamespaceManager` is constructed from
        ``ontology_graph`` so legacy callers keep working unchanged.

    Attributes
    ----------
    _graph : rdflib.Graph
        The ontology graph.
    _converter : QUDTConverter
        The injected Layer-1 converter.
    _ns : NamespaceManager
        The namespace manager used for prefix resolution.
    _has_unit_ref, _has_qk_ref : rdflib.URIRef
        Pre-resolved predicate URIs for ``dyn:hasUnit`` and
        ``qudt:hasQuantityKind``.
    _unit_cache : dict[str, str or None]
        Property URI → unit URI (or ``None`` if the property has no
        ``dyn:hasUnit``).
    _qk_cache : dict[str, str or None]
        Property URI → quantity kind URI (or ``None``).

    Examples
    --------
    >>> resolver = PropertyUnitResolver(ontology_graph, converter)
    >>> resolver.get_property_unit('dyn:hasOriginalLength')
    'unit:MilliM'
    >>> resolver.property_value_to_si(6.5, 'dyn:hasOriginalLength')
    0.0065
    """

    def __init__(
        self,
        ontology_graph: Graph,
        converter: QUDTConverter,
        namespace_manager: NamespaceManager | None = None,
    ):
        self._graph = ontology_graph
        self._converter = converter
        self._ns = namespace_manager or NamespaceManager(ontology_graph)
        # Pre-resolve the two predicate URIs used on every lookup
        self._has_unit_ref = self._ns.resolve_prefixed_uri("dyn:hasUnit")
        self._has_qk_ref = self._ns.resolve_prefixed_uri("qudt:hasQuantityKind")
        # Cache: property URI → unit URI
        self._unit_cache: dict[str, str | None] = {}
        # Cache: property URI → quantity kind URI
        self._qk_cache: dict[str, str | None] = {}

    @property
    def converter(self) -> QUDTConverter:
        """Underlying :class:`QUDTConverter` (read-only access for callers needing direct conversion)."""
        return self._converter

    def get_property_unit(self, property_uri: str) -> str | None:
        """
        Read ``dyn:hasUnit`` from the ontology for a property.

        Parameters
        ----------
        property_uri : str
            Property URI (prefixed, e.g. ``'dyn:hasOriginalLength'``, or full).

        Returns
        -------
        str or None
            Unit URI (e.g. ``'unit:MilliM'``) or ``None`` if the property
            has no ``dyn:hasUnit`` triple.
        """
        prop_ref = self._ns.resolve_prefixed_uri(property_uri)
        normalized = str(prop_ref)

        if normalized in self._unit_cache:
            return self._unit_cache[normalized]

        try:
            unit_value = self._graph.value(prop_ref, self._has_unit_ref)
            result = str(unit_value) if unit_value else None
            self._unit_cache[normalized] = result
            return result
        except Exception as e:
            logger.debug(f"Could not get unit for {property_uri}: {e}")
            self._unit_cache[normalized] = None
            return None

    def get_property_quantity_kind(self, property_uri: str) -> str | None:
        """
        Read ``qudt:hasQuantityKind`` from the ontology for a property.

        Parameters
        ----------
        property_uri : str
            Property URI (prefixed or full).

        Returns
        -------
        str or None
            Quantity-kind URI or ``None`` if the property has no
            ``qudt:hasQuantityKind`` triple.
        """
        prop_ref = self._ns.resolve_prefixed_uri(property_uri)
        normalized = str(prop_ref)

        if normalized in self._qk_cache:
            return self._qk_cache[normalized]

        try:
            qk_value = self._graph.value(prop_ref, self._has_qk_ref)
            result = str(qk_value) if qk_value else None
            self._qk_cache[normalized] = result
            return result
        except Exception as e:
            logger.debug(f"Could not get quantity kind for {property_uri}: {e}")
            self._qk_cache[normalized] = None
            return None

    def property_value_to_si(self, value: float, property_uri: str) -> float:
        """
        Convert a value to SI using the property's ontology-defined unit.

        Reads ``dyn:hasUnit`` for the property, then delegates to
        :meth:`QUDTConverter.to_si`.  Falls back to returning ``value``
        unchanged when no unit is defined or the conversion raises.

        Parameters
        ----------
        value : float
            Numeric value in the property's default unit.
        property_uri : str
            Property URI.

        Returns
        -------
        float
            Value in SI base unit, or ``value`` unchanged on fallback.
        """
        unit = self.get_property_unit(property_uri)
        if not unit:
            return value
        try:
            return self._converter.to_si(value, unit)
        except Exception as e:
            logger.debug(f"SI conversion failed for {property_uri} ({unit}): {e}")
            return value

    def property_value_from_si(self, si_value: float, property_uri: str) -> float:
        """
        Convert an SI value back to the property's ontology-defined unit.

        Parameters
        ----------
        si_value : float
            Value in SI base unit.
        property_uri : str
            Property URI.

        Returns
        -------
        float
            Value in the property's default unit, or ``si_value`` on
            fallback (no unit defined or conversion error).
        """
        unit = self.get_property_unit(property_uri)
        if not unit:
            return si_value
        try:
            return self._converter.from_si(si_value, unit)
        except Exception as e:
            logger.debug(f"SI-to-display conversion failed for {property_uri} ({unit}): {e}")
            return si_value

    def property_array_to_si(self, array: np.ndarray, property_uri: str) -> np.ndarray:
        """
        Convert a numpy array to SI using the property's ontology-defined unit.

        Parameters
        ----------
        array : numpy.ndarray
            Input array in the property's default unit.
        property_uri : str
            Property URI.

        Returns
        -------
        numpy.ndarray
            Array in SI base units, or ``array`` unchanged on fallback.
        """
        unit = self.get_property_unit(property_uri)
        if not unit:
            return array
        try:
            return self._converter.array_to_si(array, unit)
        except Exception as e:
            logger.debug(f"Array SI conversion failed for {property_uri} ({unit}): {e}")
            return array

    def property_array_from_si(self, si_array: np.ndarray, property_uri: str) -> np.ndarray:
        """
        Convert a numpy array from SI to the property's ontology-defined unit.

        Parameters
        ----------
        si_array : numpy.ndarray
            Input array in SI base unit.
        property_uri : str
            Property URI.

        Returns
        -------
        numpy.ndarray
            Array in the property's default unit, or ``si_array`` on
            fallback.
        """
        unit = self.get_property_unit(property_uri)
        if not unit:
            return si_array
        try:
            return self._converter.array_from_si(si_array, unit)
        except Exception as e:
            logger.debug(f"Array SI-to-display conversion failed for {property_uri} ({unit}): {e}")
            return si_array


# ============================================================================
# Layer 3 — Widget / QuantityValue Dict Helpers
# ============================================================================

class QVHelper:
    """
    Conversion helpers for ``QuantityValue`` dicts from widgets and queries.

    Consumes the :class:`QuantityValueDict` shape produced by:

    - :meth:`QuantityValueWidget.getData` —
      ``{'value', 'unit', 'unit_symbol', 'quantity_kind', 'pattern'}``
    - :func:`~dynamat.ontology.query.quantity_helpers.extract_quantity_value_dict`
      (every graph reader) — ``{'value', 'unit', 'pattern', ...}``

    Only the ``value`` and ``unit`` keys are required; extra keys are
    ignored.

    Parameters
    ----------
    converter : QUDTConverter
        Layer-1 converter used for the actual math.

    Attributes
    ----------
    _converter : QUDTConverter
        The injected Layer-1 converter.

    Examples
    --------
    >>> qv = QVHelper(converter)
    >>> data = widget.getData()  # {'value': 6.5, 'unit': 'http://.../MilliM', ...}
    >>> qv.qv_to_si(data)
    0.0065
    """

    def __init__(self, converter: QUDTConverter):
        self._converter = converter

    def convert_qv(self, qv_dict: QuantityValueDict, to_unit: str) -> float:
        """
        Extract value + unit from a QV dict and convert to ``to_unit``.

        Parameters
        ----------
        qv_dict : dict
            Dict with ``'value'`` and ``'unit'`` keys.
        to_unit : str
            Target unit URI.

        Returns
        -------
        float
            Converted numeric value.

        Raises
        ------
        KeyError
            If ``qv_dict`` is missing ``'value'`` or ``'unit'``.
        ValueError
            If the units are unknown or incompatible (raised by the
            underlying converter).
        """
        value = self._extract_value(qv_dict)
        from_unit = self._extract_unit(qv_dict)
        return self._converter.convert(value, from_unit, to_unit)

    def qv_to_si(self, qv_dict: QuantityValueDict) -> float:
        """
        Convert a QV dict's value to its SI base unit.

        Parameters
        ----------
        qv_dict : dict
            Dict with ``'value'`` and ``'unit'`` keys.

        Returns
        -------
        float
            Value in SI base unit.

        Raises
        ------
        KeyError
            If ``qv_dict`` is missing ``'value'`` or ``'unit'``.
        """
        value = self._extract_value(qv_dict)
        from_unit = self._extract_unit(qv_dict)
        return self._converter.to_si(value, from_unit)

    def qv_from_si(self, si_value: float, qv_dict: QuantityValueDict) -> float:
        """
        Convert an SI value to the unit declared in a QV dict.

        Parameters
        ----------
        si_value : float
            Value in SI base unit.
        qv_dict : dict
            Dict whose ``'unit'`` key specifies the target unit.  The
            ``'value'`` key is ignored.

        Returns
        -------
        float
            Value in the QV dict's unit.

        Raises
        ------
        KeyError
            If ``qv_dict`` is missing the ``'unit'`` key.
        """
        to_unit = self._extract_unit(qv_dict)
        return self._converter.from_si(si_value, to_unit)

    @staticmethod
    def _extract_value(qv_dict: QuantityValueDict) -> float:
        """Extract numeric value from a QV dict; raise ``KeyError`` if missing."""
        value = qv_dict.get('value')
        if value is None:
            raise KeyError("QuantityValue dict missing 'value' key")
        return float(value)

    @staticmethod
    def _extract_unit(qv_dict: QuantityValueDict) -> str:
        """Extract unit URI from a QV dict; raise ``KeyError`` if missing."""
        unit = qv_dict.get('unit')
        if not unit:
            raise KeyError("QuantityValue dict missing 'unit' key")
        return str(unit)
