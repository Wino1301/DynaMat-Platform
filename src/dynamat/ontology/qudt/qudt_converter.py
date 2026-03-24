"""
DynaMat Platform - QUDT Unit Converter (Layered Architecture)

Provides centralized, ontology-driven unit conversion in three layers:

Layer 1 — QUDTConverter: Core math using QUDTManager data
    convert(), convert_array(), to_si(), from_si(), resolve_si_unit_for()

Layer 2 — PropertyUnitResolver: Reads dyn:hasUnit / qudt:hasQuantityKind
    from the ontology graph for a given property URI

Layer 3 — QVHelper: Works with QuantityValue dicts from widgets and
    query builders (getData() / _extract_quantity_value() formats)

Typical flow (widget → calculator):
    widget.getData() → qv_to_si() → calculator(SI inputs) → from_si() → display
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Union

from .qudt_manager import QUDTManager, QUDTUnit

logger = logging.getLogger(__name__)


# ============================================================================
# Layer 1 — Core Converter
# ============================================================================

class QUDTConverter:
    """Centralized unit conversion using QUDT ontology data.

    All conversions use the QUDT formula:
        SI = (value + offset) × multiplier
        target = (SI / to_multiplier) - to_offset

    SI base units are auto-resolved from QUDT data (no hardcoded map):
    for a given quantity kind, the SI unit is the one with
    conversion_multiplier == 1.0 and conversion_offset == 0.0.
    """

    def __init__(self, qudt_manager: QUDTManager):
        if not qudt_manager:
            raise ValueError("QUDTManager instance is required")
        self._qm = qudt_manager
        if not self._qm._is_loaded:
            self._qm.load()
        # Cache: unit URI → resolved SI unit URI
        self._si_unit_cache: Dict[str, str] = {}

    # ---- Scalar conversion ------------------------------------------------

    def convert(self, value: float, from_unit: str, to_unit: str) -> float:
        """Convert a scalar value between two units.

        Args:
            value: Numeric value in from_unit.
            from_unit: Source unit URI (full or prefixed, e.g. 'unit:MilliM').
            to_unit: Target unit URI.

        Returns:
            Converted value.

        Raises:
            ValueError: If units not found or incompatible.
        """
        return self._qm.convert_value(value, from_unit, to_unit)

    def to_si(self, value: float, from_unit: str) -> float:
        """Convert a scalar to its SI base unit.

        Auto-resolves the SI base unit from the source unit's quantity kind.

        Args:
            value: Numeric value in from_unit.
            from_unit: Source unit URI.

        Returns:
            Value in SI base unit.
        """
        si_unit = self.resolve_si_unit_for(from_unit)
        if si_unit == self._qm._normalize_unit_uri(from_unit):
            return value
        return self._qm.convert_value(value, from_unit, si_unit)

    def from_si(self, si_value: float, to_unit: str) -> float:
        """Convert from SI base unit to target unit.

        Auto-resolves the SI base unit from the target unit's quantity kind.

        Args:
            si_value: Value in SI base unit.
            to_unit: Target unit URI.

        Returns:
            Value in to_unit.
        """
        si_unit = self.resolve_si_unit_for(to_unit)
        if si_unit == self._qm._normalize_unit_uri(to_unit):
            return si_value
        return self._qm.convert_value(si_value, si_unit, to_unit)

    # ---- Array conversion -------------------------------------------------

    def convert_array(self, array, from_unit: str, to_unit: str):
        """Convert a numpy array between two units.

        For ratio scales (offset=0), this is a single multiply — very fast.
        For interval scales (offset≠0), uses the full formula element-wise.

        Args:
            array: Input numpy array.
            from_unit: Source unit URI.
            to_unit: Target unit URI.

        Returns:
            New numpy array with converted values.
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

    def array_to_si(self, array, from_unit: str):
        """Convert a numpy array to SI base units.

        Args:
            array: Input numpy array.
            from_unit: Source unit URI.

        Returns:
            New numpy array in SI units.
        """
        si_unit = self.resolve_si_unit_for(from_unit)
        return self.convert_array(array, from_unit, si_unit)

    def array_from_si(self, si_array, to_unit: str):
        """Convert a numpy array from SI base units to target unit.

        Args:
            si_array: Input numpy array in SI units.
            to_unit: Target unit URI.

        Returns:
            New numpy array in to_unit.
        """
        si_unit = self.resolve_si_unit_for(to_unit)
        return self.convert_array(si_array, si_unit, to_unit)

    # ---- Conversion factor ------------------------------------------------

    def get_conversion_factor(self, from_unit: str, to_unit: str) -> float:
        """Get the multiplicative factor between two ratio-scale units.

        Only valid when both units have conversion_offset == 0.
        For interval-scale units (temperature), raises ValueError.

        Args:
            from_unit: Source unit URI.
            to_unit: Target unit URI.

        Returns:
            Factor such that target_value = source_value * factor.

        Raises:
            ValueError: If either unit has a non-zero offset.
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
        """Find the SI base unit for the given unit's quantity kind.

        Looks up the unit's quantity kind(s) in QUDTManager, then finds
        the unit with conversion_multiplier == 1.0 and conversion_offset == 0.0.
        Results are cached for performance.

        Args:
            unit_uri: Any QUDT unit URI (full or prefixed).

        Returns:
            Full SI base unit URI.

        Raises:
            ValueError: If the unit is not found or no SI unit can be resolved.
        """
        normalized = self._qm._normalize_unit_uri(unit_uri)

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
            si_uri = self._find_si_unit_for_qk(qk)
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

    def _find_si_unit_for_qk(self, quantity_kind_uri: str) -> Optional[str]:
        """Find the SI unit for a specific quantity kind.

        Filters units to those with multiplier=1.0 and offset=0.0.
        If multiple candidates, picks the one with the shortest URI
        (heuristic: shorter URIs tend to be more fundamental, e.g.
        'unit:M' vs 'unit:M_Planck').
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
        """Look up a QUDTUnit, raising if not found."""
        normalized = self._qm._normalize_unit_uri(unit_uri)
        unit = self._qm.get_unit_by_uri(normalized)
        if not unit:
            raise ValueError(f"Unit not found in QUDT: {unit_uri}")
        return unit


# ============================================================================
# Layer 2 — Property Unit Resolver
# ============================================================================

class PropertyUnitResolver:
    """Reads dyn:hasUnit and qudt:hasQuantityKind from the ontology graph.

    Given a property URI (e.g. 'dyn:hasOriginalLength'), resolves its
    default unit and quantity kind directly from the RDF graph — no
    hardcoded maps.

    Example:
        >>> resolver = PropertyUnitResolver(ontology_graph, converter)
        >>> resolver.get_property_unit('dyn:hasOriginalLength')
        'unit:MilliM'
        >>> resolver.property_value_to_si(6.5, 'dyn:hasOriginalLength')
        0.0065
    """

    # Namespace URIs (same as used throughout the platform)
    DYN_NS = "https://dynamat.utep.edu/ontology#"
    QUDT_NS = "http://qudt.org/schema/qudt/"

    def __init__(self, ontology_graph, converter: QUDTConverter):
        """
        Args:
            ontology_graph: RDFLib Graph containing the loaded ontology.
            converter: QUDTConverter instance for performing conversions.
        """
        self._graph = ontology_graph
        self._converter = converter
        # Cache: property URI → unit URI
        self._unit_cache: Dict[str, Optional[str]] = {}
        # Cache: property URI → quantity kind URI
        self._qk_cache: Dict[str, Optional[str]] = {}

    def get_property_unit(self, property_uri: str) -> Optional[str]:
        """Read dyn:hasUnit from ontology for a property.

        Args:
            property_uri: Property URI (prefixed or full).
                e.g. 'dyn:hasOriginalLength' or full URI.

        Returns:
            Unit URI string (e.g. 'unit:MilliM') or None.
        """
        normalized = self._normalize_property_uri(property_uri)

        if normalized in self._unit_cache:
            return self._unit_cache[normalized]

        from rdflib import URIRef
        prop_ref = URIRef(normalized)
        has_unit = URIRef(f"{self.DYN_NS}hasUnit")

        try:
            unit_value = self._graph.value(prop_ref, has_unit)
            result = str(unit_value) if unit_value else None
            self._unit_cache[normalized] = result
            return result
        except Exception as e:
            logger.debug(f"Could not get unit for {property_uri}: {e}")
            self._unit_cache[normalized] = None
            return None

    def get_property_quantity_kind(self, property_uri: str) -> Optional[str]:
        """Read qudt:hasQuantityKind from ontology for a property.

        Args:
            property_uri: Property URI (prefixed or full).

        Returns:
            Quantity kind URI or None.
        """
        normalized = self._normalize_property_uri(property_uri)

        if normalized in self._qk_cache:
            return self._qk_cache[normalized]

        from rdflib import URIRef
        prop_ref = URIRef(normalized)
        has_qk = URIRef(f"{self.QUDT_NS}hasQuantityKind")

        try:
            qk_value = self._graph.value(prop_ref, has_qk)
            result = str(qk_value) if qk_value else None
            self._qk_cache[normalized] = result
            return result
        except Exception as e:
            logger.debug(f"Could not get quantity kind for {property_uri}: {e}")
            self._qk_cache[normalized] = None
            return None

    def property_value_to_si(self, value: float, property_uri: str) -> float:
        """Convert a value to SI using the property's ontology-defined unit.

        Reads dyn:hasUnit from the ontology graph, then converts to SI.
        Falls back to returning the value unchanged if no unit is defined.

        Args:
            value: Numeric value in the property's default unit.
            property_uri: Property URI.

        Returns:
            Value in SI base unit.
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
        """Convert SI value back to property's ontology-defined unit.

        Args:
            si_value: Value in SI base unit.
            property_uri: Property URI.

        Returns:
            Value in the property's default unit.
        """
        unit = self.get_property_unit(property_uri)
        if not unit:
            return si_value
        try:
            return self._converter.from_si(si_value, unit)
        except Exception as e:
            logger.debug(f"SI-to-display conversion failed for {property_uri} ({unit}): {e}")
            return si_value

    def property_array_to_si(self, array, property_uri: str):
        """Convert a numpy array to SI using the property's ontology-defined unit.

        Args:
            array: Numpy array in the property's default unit.
            property_uri: Property URI.

        Returns:
            Array in SI base unit.
        """
        unit = self.get_property_unit(property_uri)
        if not unit:
            return array
        try:
            return self._converter.array_to_si(array, unit)
        except Exception as e:
            logger.debug(f"Array SI conversion failed for {property_uri} ({unit}): {e}")
            return array

    def property_array_from_si(self, si_array, property_uri: str):
        """Convert a numpy array from SI to the property's ontology-defined unit.

        Args:
            si_array: Numpy array in SI base unit.
            property_uri: Property URI.

        Returns:
            Array in the property's default unit.
        """
        unit = self.get_property_unit(property_uri)
        if not unit:
            return si_array
        try:
            return self._converter.array_from_si(si_array, unit)
        except Exception as e:
            logger.debug(f"Array SI-to-display conversion failed for {property_uri} ({unit}): {e}")
            return si_array

    @staticmethod
    def _normalize_property_uri(prop_uri: str) -> str:
        """Normalize a property URI to full form."""
        if not prop_uri:
            return ""
        prop_uri = str(prop_uri).strip()
        if prop_uri.startswith('http'):
            return prop_uri
        if prop_uri.startswith('dyn:'):
            return f"{PropertyUnitResolver.DYN_NS}{prop_uri[4:]}"
        if ':' in prop_uri:
            # Unknown prefix — assume dyn namespace
            _, local = prop_uri.split(':', 1)
            return f"{PropertyUnitResolver.DYN_NS}{local}"
        return f"{PropertyUnitResolver.DYN_NS}{prop_uri}"


# ============================================================================
# Layer 3 — Widget / QuantityValue Dict Helpers
# ============================================================================

class QVHelper:
    """Helpers for QuantityValue dicts from widgets and query builders.

    Works with dicts in the format produced by:
    - QuantityValueWidget.getData():  {'value', 'unit', 'unit_symbol', 'quantity_kind', 'pattern'}
    - InstanceQueryBuilder._extract_quantity_value():  {'value', 'unit', 'pattern', ...}

    Example:
        >>> qv = QVHelper(converter)
        >>> data = widget.getData()  # {'value': 6.5, 'unit': 'http://.../MilliM', ...}
        >>> qv.qv_to_si(data)
        0.0065
    """

    def __init__(self, converter: QUDTConverter):
        self._converter = converter

    def convert_qv(self, qv_dict: dict, to_unit: str) -> float:
        """Extract value + unit from a QuantityValue dict and convert.

        Args:
            qv_dict: Dict with 'value' and 'unit' keys.
            to_unit: Target unit URI.

        Returns:
            Converted numeric value.

        Raises:
            KeyError: If 'value' or 'unit' missing from dict.
            ValueError: If units are incompatible.
        """
        value = self._extract_value(qv_dict)
        from_unit = self._extract_unit(qv_dict)
        return self._converter.convert(value, from_unit, to_unit)

    def qv_to_si(self, qv_dict: dict) -> float:
        """Convert a QuantityValue dict's value to SI base unit.

        Args:
            qv_dict: Dict with 'value' and 'unit' keys.

        Returns:
            Value in SI base unit.
        """
        value = self._extract_value(qv_dict)
        from_unit = self._extract_unit(qv_dict)
        return self._converter.to_si(value, from_unit)

    def qv_from_si(self, si_value: float, qv_dict: dict) -> float:
        """Convert an SI value to the unit specified in a QV dict.

        Args:
            si_value: Value in SI base unit.
            qv_dict: Dict with 'unit' key specifying the target unit.

        Returns:
            Value in the QV dict's unit.
        """
        to_unit = self._extract_unit(qv_dict)
        return self._converter.from_si(si_value, to_unit)

    @staticmethod
    def _extract_value(qv_dict: dict) -> float:
        """Extract numeric value from a QV dict."""
        value = qv_dict.get('value')
        if value is None:
            raise KeyError("QuantityValue dict missing 'value' key")
        return float(value)

    @staticmethod
    def _extract_unit(qv_dict: dict) -> str:
        """Extract unit URI from a QV dict."""
        unit = qv_dict.get('unit')
        if not unit:
            raise KeyError("QuantityValue dict missing 'unit' key")
        return str(unit)
