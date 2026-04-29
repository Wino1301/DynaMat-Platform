"""
Shared kwarg-scanning primitive used across dependency engines.

Role
----
Hosts :func:`_extract_kwarg`, the case- and underscore-insensitive
substring lookup used by :mod:`calculation_engine` (semantic-pattern
input dispatch) and :mod:`generation_engine` (material-URI
discovery in inputs dicts).  Extracted from ``calculation_engine``
to keep both consumers aligned on a single matching contract.

Related Modules
---------------
- :mod:`dynamat.gui.dependencies.calculation_engine` — every
  ``_calc_*`` and ``_unc_*`` method dispatches inputs through
  this helper.
- :mod:`dynamat.gui.dependencies.generation_engine` — uses it via
  :class:`DependencyManager` to find the material URI in a generic
  generation-inputs dict before calling
  :meth:`GenerationEngine.generate_with_material_code`.
"""

from __future__ import annotations

from typing import Any


def _extract_kwarg(
    kwargs: dict[str, Any], *patterns: str, default: Any = None
) -> Any:
    """Return the first kwarg value whose key contains any of *patterns*.

    Comparison is case-insensitive and underscore-insensitive — both
    the kwarg key and each pattern are lower-cased and stripped of
    underscores before substring matching.  This lets a single
    semantic pattern (e.g. ``'StrikerLength'``) match both URI
    local-name keys (``hasStrikerLength``) and snake_case param-name
    keys (``striker_length``) without the caller having to enumerate
    both shapes.

    Parameters
    ----------
    kwargs : dict[str, Any]
        Mapping of kwarg key (URI local name or param name) to value.
    *patterns : str
        Substrings to match against keys.
    default : Any, optional
        Value returned when no key matches.

    Returns
    -------
    Any
        First matching value, or *default* when none found.
    """
    normalized_patterns = [p.lower().replace("_", "") for p in patterns]
    for key, value in kwargs.items():
        key_norm = key.lower().replace("_", "")
        if any(p in key_norm for p in normalized_patterns):
            return value
    return default
