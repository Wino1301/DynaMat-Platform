"""QuantityValue extraction utilities.

Helper functions for extracting numeric values and uncertainties from
QuantityValue dicts produced by InstanceQueryBuilder._extract_quantity_value()
or from plain scalars.

These are general-purpose ontology utilities, not SHPB-specific.
"""

from typing import Any, Optional


def extract_numeric_value(value: Any) -> Optional[float]:
    """Extract a numeric value from a QuantityValue dict or a scalar.

    Handles the dual format produced by the QuantityValue pattern:
    - If *value* is a dict with a ``'value'`` key, returns the numeric value.
    - If *value* is already numeric (int/float), returns ``float(value)``.
    - If *value* is a numeric string, returns ``float(value)``.
    - Otherwise returns ``None``.

    Args:
        value: A QuantityValue dict (``{'value': 6.35, 'unit': ...}``)
               or a plain numeric scalar.

    Returns:
        The extracted float, or ``None`` if the input is not numeric.

    Examples:
        >>> extract_numeric_value({'value': 6.35, 'unit': 'http://qudt.org/vocab/unit/MilliM'})
        6.35
        >>> extract_numeric_value(6.35)
        6.35
        >>> extract_numeric_value("not a number")
    """
    if isinstance(value, dict):
        v = value.get('value')
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                return None
        return None
    if isinstance(value, (int, float)):
        return float(value)
    # Try string-to-float as last resort (RDF Literal .toPython() may return str)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def extract_uncertainty_value(value: Any) -> Optional[float]:
    """Extract standardUncertainty from a QuantityValue dict.

    Returns the uncertainty as a float, or None if not present.

    Args:
        value: A QuantityValue dict (``{'value': 6.35, 'uncertainty': 0.01, ...}``)
               or any other type (returns None).

    Returns:
        The extracted uncertainty float (positive), or ``None`` if not present.

    Examples:
        >>> extract_uncertainty_value({'value': 6.35, 'uncertainty': 0.01})
        0.01
        >>> extract_uncertainty_value({'value': 6.35})
        >>> extract_uncertainty_value(6.35)
    """
    if isinstance(value, dict):
        unc = value.get('uncertainty')
        if unc is not None:
            try:
                f = float(unc)
                return f if f > 0 else None
            except (TypeError, ValueError):
                return None
    return None
