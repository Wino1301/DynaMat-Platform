"""
Significant-figure precision of stored and displayed measurement numbers.

Role
----
The one precision rule of the platform (decided 2026-10-12): a measured
or derived number, and its standard uncertainty, is meaningful to
:data:`SIGNIFICANT_FIGURES` (6) significant figures.  Every layer applies
it through these two functions, so the form, the writer and the save
gate agree:

- the form's spinboxes (a calculation target's value through
  ``DependencyManager``, every ``QuantityValueWidget`` uncertainty) show
  :func:`decimals_for` decimals;
- :func:`dynamat.gui.parsers.rdf_core.create_quantity_value` stores
  ``qudt:standardUncertainty`` rounded by :func:`round_significant`,
  after normalising to the property's ``dyn:hasUnit``;
- :mod:`dynamat.ontology.rule_conformance` compares a stored uncertainty
  with the propagated one rounded the same way;
- a calculated field's value is held to :func:`decimals_for` decimals
  (:func:`round_calculated`): the form's ``DependencyManager`` and the
  headless :class:`~dynamat.ontology.rules.RuleEvaluator` both round
  with it, so a derived value written by a form and by a headless
  service (e.g. the SHPB pulse characteristics) is the same number.

Qt-free and dependency-free, so the ontology layer (the gate) and the
GUI layer import the same functions.

Ontology Terms
--------------
- ``qudt:standardUncertainty`` — rounded to 6 significant figures when
  written.
- ``dyn:hasUnit`` — the storage unit a value is normalised to before it
  is rounded.

Related Modules
---------------
- :mod:`dynamat.gui.dependencies.dependency_manager` — sizes a
  calculation target's value spinbox with :func:`decimals_for`.
- :mod:`dynamat.gui.widgets.base.uncertainty_spinbox` — the uncertainty
  spinbox both point-value widgets use.
- :mod:`dynamat.gui.parsers.rdf_core` — the writer.
- :mod:`dynamat.ontology.rules.rule_evaluator` — the headless rule
  pass rounds a calculated value with :func:`round_calculated`.
- :mod:`dynamat.ontology.rule_conformance` — the gate.
"""

from __future__ import annotations

import math

#: Significant figures a measured or derived number (and its uncertainty)
#: keeps, on screen and on disk.
SIGNIFICANT_FIGURES = 6

#: Decimal-count ceiling for a spinbox; QDoubleSpinBox accepts very large
#: counts, but the display should stay sane (and a double carries ~15-17).
MAX_DECIMALS = 15


def decimals_for(
    value: float, significant: int = SIGNIFICANT_FIGURES, max_decimals: int = MAX_DECIMALS,
) -> int:
    """
    Return the decimal count that shows *value* to *significant* figures.

    Parameters
    ----------
    value : float
        The number about to be shown (in its display unit).
    significant : int, optional
        Significant figures to keep; :data:`SIGNIFICANT_FIGURES` by default.
    max_decimals : int, optional
        Ceiling; :data:`MAX_DECIMALS` by default.

    Returns
    -------
    int
        *significant* decimals for zero, a non-finite value, or any
        value that already keeps *significant* figures at that many
        decimals (the spinboxes' default); otherwise enough decimals to
        keep *significant* figures, capped at *max_decimals*.

    Examples
    --------
    >>> decimals_for(78.539816)
    6
    >>> decimals_for(7.1842e-8)
    13
    """
    if value == 0 or not math.isfinite(value):
        return significant
    needed = significant - 1 - math.floor(math.log10(abs(value)))
    return min(max(significant, needed), max_decimals)


def round_significant(value: float, significant: int = SIGNIFICANT_FIGURES) -> float:
    """
    Round *value* to *significant* significant figures.

    Parameters
    ----------
    value : float
        Any float.
    significant : int, optional
        Significant figures to keep; :data:`SIGNIFICANT_FIGURES` by default.

    Returns
    -------
    float
        The rounded value; zero and non-finite values are returned
        unchanged.

    Examples
    --------
    >>> round_significant(0.12617024)
    0.12617
    >>> round_significant(7.18420034e-8)
    7.1842e-08
    """
    if value == 0 or not math.isfinite(value):
        return value
    return round(value, significant - 1 - math.floor(math.log10(abs(value))))


def round_calculated(value: float) -> float:
    """
    Round a calculated field's value as the form's spinbox holds it.

    The value keeps :func:`decimals_for` decimals: at least
    :data:`SIGNIFICANT_FIGURES` decimals, more where a small value needs
    them to keep :data:`SIGNIFICANT_FIGURES` significant figures.  The
    form (``DependencyManager``, which also sizes the target spinbox with
    :func:`decimals_for`) and the headless rule pass
    (:class:`~dynamat.ontology.rules.RuleEvaluator`) both round a derived
    value with it, so the GUI and the headless services store the same
    number (GUI-parity audit D3, 2026-10-16: the SHPB pulse duration
    0.1846034 ms headless vs 0.184603 ms from the form).

    Parameters
    ----------
    value : float
        The calculated value, in the unit it is shown and stored in
        (the form's display unit; the storage unit headless).

    Returns
    -------
    float
        The rounded value; zero and non-finite values are returned
        unchanged.

    Examples
    --------
    >>> round_calculated(0.18460339)
    0.184603
    >>> round_calculated(0.0019047834)
    0.00190478
    >>> round_calculated(4953.3213456)
    4953.321346
    """
    if value == 0 or not math.isfinite(value):
        return value
    return round(value, decimals_for(value))
