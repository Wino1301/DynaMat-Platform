"""
Tolerant extractors for ``qudt:QuantityValue`` dicts and scalars.

Role
----
General-purpose adapters that take whatever the ontology read path
returned — a ``QuantityValue`` dict, a bare float, a string from an
:class:`rdflib.Literal.toPython()` call, or ``None`` — and return a
plain float (or ``None``) without the caller having to branch on type.
Consumers include SHPB signal-processing helpers that accept values
from both the instance query builder and user-side scalars.

Ontology Terms
--------------
- ``qudt:QuantityValue`` — dict shape whose ``value`` and ``uncertainty``
  keys these functions read.  The source of truth for the shape lives
  in :class:`dynamat.ontology.types.QuantityValueDict`.
- ``qudt:standardUncertainty`` — the dict key ``uncertainty`` stores
  the payload of this predicate.

Related Modules
---------------
- :mod:`dynamat.ontology.types` — canonical home of
  :class:`QuantityValueDict`.
- :mod:`dynamat.ontology.query.instance_query_builder` — produces the
  ``QuantityValue`` dicts consumed here.
- :mod:`dynamat.mechanical.shpb.io.rdf_helpers` — legacy SHPB-side
  wrapper; callers there delegate to :func:`extract_numeric_value`.
"""

from decimal import Decimal
from typing import Any, Optional


def extract_numeric_value(value: Any) -> Optional[float]:
    """
    Coerce a ``QuantityValue`` dict, rdflib value, or scalar to ``float`` (or ``None``).

    Handles every shape the ontology read path can produce:

    - a ``QuantityValue`` dict with a ``'value'`` key
    - an ``rdflib`` value exposing ``toPython()`` (``Literal`` /
      ``URIRef``) — unwrapped first, then coerced
    - :class:`decimal.Decimal` — cast directly
    - bare ``int`` / ``float`` — cast to ``float``
    - a numeric string — parsed via ``float``
    - anything else — returns ``None``

    Parameters
    ----------
    value : Any
        QV dict, rdflib value, scalar, numeric string, or ``None``.

    Returns
    -------
    float or None
        Extracted float, or ``None`` when the input is not numeric.

    Examples
    --------
    >>> extract_numeric_value({'value': 6.35, 'unit': 'http://qudt.org/vocab/unit/MilliM'})
    6.35
    >>> extract_numeric_value(6.35)
    6.35
    >>> from decimal import Decimal
    >>> extract_numeric_value(Decimal("6.35"))
    6.35
    >>> extract_numeric_value("not a number") is None
    True
    """
    if value is None:
        return None

    # QV dict: read the 'value' key
    if isinstance(value, dict):
        v = value.get('value')
        if v is None:
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    # rdflib Literal / URIRef / BNode — unwrap to native Python first.
    # str already has a bogus toPython lookup (it doesn't), and dict was
    # handled above, so only true rdflib types fall through here.
    if hasattr(value, 'toPython'):
        try:
            value = value.toPython()
        except Exception:
            return None

    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def extract_uncertainty_value(value: Any) -> Optional[float]:
    """
    Return the positive standard uncertainty from a ``QuantityValue`` dict.

    Only inspects dicts.  Non-dict inputs, missing ``'uncertainty'``
    keys, non-numeric uncertainty values, and non-positive uncertainty
    values all return ``None`` — positive uncertainty is a precondition
    for weighted aggregation (see
    :func:`dynamat.ontology.consensus.aggregation.inverse_variance_weighted_mean`).

    Parameters
    ----------
    value : Any
        A ``QuantityValue`` dict
        (``{'value': 6.35, 'uncertainty': 0.01, ...}``) or any other
        type.

    Returns
    -------
    float or None
        The extracted uncertainty (strictly positive) or ``None``.

    Examples
    --------
    >>> extract_uncertainty_value({'value': 6.35, 'uncertainty': 0.01})
    0.01
    >>> extract_uncertainty_value({'value': 6.35}) is None
    True
    >>> extract_uncertainty_value(6.35) is None
    True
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
