"""
SPARQL clause + binding builders for parameterised query assembly.

Role
----
Co-mints a SPARQL clause and its ``initBindings`` entry so callers in
:mod:`dynamat.ontology.query.domain_queries` and
:mod:`dynamat.ontology.query.instance_query_builder` can compose
optional filters without f-string interpolation of leaf values.  Every
caller-supplied value flows through :class:`rdflib.URIRef` or
:class:`rdflib.Literal` with an explicit datatype; the SPARQL clause
refers to the value by a freshly minted ``?_bN`` variable, and the
binding is registered in a caller-owned ``bindings`` dict that is
finalised and passed to :meth:`SPARQLExecutor.execute_query` as the
``bindings`` keyword.

This module is the recommended boundary for the
``project_sparql_fstring_hardening`` migration.  Callers keep their
existing conditional clause-assembly rhythm (``if material_name:
filters.append(...)``) — only the **leaf values** move from
interpolation to ``initBindings``.

Variable naming
---------------
Bindings minted here are named ``_b0``, ``_b1``, … (no leading ``?`` in
the dict key, with leading ``?`` in the returned SPARQL reference).
The counter is held under the reserved key ``_n`` in the bindings dict
and stripped by :func:`finalize` before the dict is handed to
``execute_query``.  Caller-authored bindings should not use names
starting with ``_b`` or ``_n``.

Predicate format
----------------
Predicate URIs are accepted in either absolute (``http://...``) or
prefixed (``dyn:hasShape``) form; :func:`_format_predicate` chooses the
correct SPARQL syntax.  Predicates remain interpolated as text since
they decide query shape and are platform-controlled, not user-supplied.

Ontology Terms
--------------
None — this module is namespace-agnostic.  Property URIs are passed in
already resolved (or in prefixed form, in which case the receiving
SPARQL executor expands them via its prefix injection).

Related Modules
---------------
- :mod:`dynamat.ontology.query.sparql_executor` — consumes the
  ``bindings`` dict returned by :func:`finalize` via ``initBindings``.
- :mod:`dynamat.ontology.query.domain_queries` — primary caller.
- :mod:`dynamat.ontology.query.instance_query_builder` — primary
  caller.
"""

from __future__ import annotations

from typing import Any

from rdflib import Literal, URIRef
from rdflib.namespace import XSD

# Sentinel — plain (untyped) literal.  Distinct from XSD.string because
# rdflib treats plain literals and xsd:string-typed literals as
# non-equal during SPARQL term-equality matching.  Bare ``"value"``
# interpolation in legacy f-string SPARQL parses to plain literals, so
# the helpers default to plain to preserve existing match semantics.
#: Sentinel for a *plain* literal — no datatype, matching the legacy
#: bare-string f-string semantics these helpers replaced.
_PLAIN: URIRef | None = None

__all__ = [
    "bind_uri",
    "bind_literal",
    "filter_uri",
    "filter_literal",
    "filter_literal_path",
    "filter_literal_path_str",
    "filter_date",
    "filter_contains",
    "finalize",
]


_COUNTER_KEY = "_n"


def _next_var(bindings: dict) -> str:
    """Return a fresh ``_bN`` name and bump the counter held in *bindings*."""
    n = bindings.setdefault(_COUNTER_KEY, 0)
    bindings[_COUNTER_KEY] = n + 1
    return f"_b{n}"


def _format_predicate(pred: str) -> str:
    """Return SPARQL-safe predicate text — ``<uri>`` for absolutes, prefixed forms untouched."""
    if pred.startswith(("http://", "https://", "urn:")):
        return f"<{pred}>"
    return pred


def bind_uri(bindings: dict, value: Any) -> str:
    """
    Register *value* as a ``URIRef`` binding and return its SPARQL reference.

    Parameters
    ----------
    bindings : dict
        Caller-owned binding accumulator.  Mutated in place.
    value : str or rdflib.URIRef
        Absolute URI.  Stringified, then wrapped in :class:`URIRef`.

    Returns
    -------
    str
        SPARQL variable reference including leading ``?`` (e.g.
        ``"?_b0"``) — paste directly into the query text.
    """
    var = _next_var(bindings)
    bindings[var] = URIRef(str(value))
    return f"?{var}"


def bind_literal(
    bindings: dict, value: Any, *, datatype: URIRef | None = _PLAIN,
) -> str:
    """
    Register *value* as a ``Literal`` binding and return its SPARQL reference.

    Parameters
    ----------
    bindings : dict
        Caller-owned binding accumulator.  Mutated in place.
    value : Any
        Literal payload.  Wrapped in :class:`rdflib.Literal`.
    datatype : URIRef or None, optional
        XSD datatype URI.  Defaults to ``None`` (plain literal) to
        match the semantics of legacy bare-string f-string interpolation
        — ``Literal("X")`` and ``Literal("X", datatype=XSD.string)`` are
        **not** equal under rdflib's SPARQL matching, and the legacy
        code stores values as plain literals.  Pass ``XSD.string``
        explicitly only when the consuming graph stores values typed
        (see :mod:`instance_query_builder` for an example).

    Returns
    -------
    str
        SPARQL variable reference including leading ``?``.
    """
    var = _next_var(bindings)
    bindings[var] = Literal(value, datatype=datatype) if datatype is not None else Literal(value)
    return f"?{var}"


def filter_uri(
    clauses: list,
    bindings: dict,
    subj: str,
    pred_uri: str,
    value: Any,
) -> None:
    """
    Append ``{subj} <pred> ?_bN`` to *clauses* with the URI binding registered.

    Parameters
    ----------
    clauses : list of str
        Accumulator for SPARQL triple patterns.  Mutated in place.
    bindings : dict
        Accumulator for ``initBindings`` entries.  Mutated in place.
    subj : str
        Subject term — either a SPARQL variable (``"?specimen"``) or a
        previously-bound reference (``"?_b0"``).  Emitted verbatim.
    pred_uri : str
        Predicate URI in absolute or prefixed form.
    value : str or rdflib.URIRef
        Object URI to bind.
    """
    ref = bind_uri(bindings, value)
    clauses.append(f"{subj} {_format_predicate(pred_uri)} {ref}")


def filter_literal(
    clauses: list,
    bindings: dict,
    subj: str,
    pred_uri: str,
    value: Any,
    *,
    datatype: URIRef | None = _PLAIN,
) -> None:
    """Append a literal-valued triple with the binding registered.

    Defaults to a *plain* literal (no datatype) to match the legacy
    bare-string f-string semantics — see :func:`bind_literal`.
    """
    ref = bind_literal(bindings, value, datatype=datatype)
    clauses.append(f"{subj} {_format_predicate(pred_uri)} {ref}")


def filter_literal_path(
    clauses: list,
    bindings: dict,
    subj: str,
    path: str,
    value: Any,
    *,
    datatype: URIRef | None = _PLAIN,
) -> None:
    """
    Append a property-path triple ``{subj} {path} ?_bN`` with the binding registered.

    Property paths cannot include variables on the path itself, so the
    full path string is emitted verbatim and only the object value is
    parameterised.

    Parameters
    ----------
    path : str
        Property path expression (e.g.
        ``"dyn:hasMaterial/dyn:hasMaterialName"``).  Emitted verbatim.
    """
    ref = bind_literal(bindings, value, datatype=datatype)
    clauses.append(f"{subj} {path} {ref}")


def filter_literal_path_str(
    clauses: list,
    bindings: dict,
    subj: str,
    path: str,
    value: Any,
) -> None:
    """
    Append a property-path triple plus a ``STR(...)``-coerced equality
    FILTER — for matching the lexical form of a literal regardless of
    how the stored literal is tagged.

    Use when the stored object is (or might be) a *language-tagged*
    literal (``"A356"@en``) or *typed-string* literal
    (``"A356"^^xsd:string``) and the caller only knows the plain
    form.  ``STR(?l)`` returns the lexical form of any literal
    (stripping both datatype and language tag), so the FILTER matches
    regardless of how the data is stored.  Bound value is a plain
    ``Literal``.

    Produces a clause of the shape::

        {subj} {path} ?_bN . FILTER(STR(?_bN) = ?_bM)

    where ``?_bN`` is a fresh free variable used to bind the
    property's actual literal and ``?_bM`` is the
    ``initBindings``-substituted plain literal.

    Parameters
    ----------
    path : str
        Property path expression (e.g.
        ``"dyn:hasMaterial/dyn:hasMaterialName"``).  Emitted verbatim.
    """
    free_var = _next_var(bindings)  # bumps counter, no binding registered
    ref = bind_literal(bindings, value)
    clauses.append(
        f"{subj} {path} ?{free_var} . FILTER(STR(?{free_var}) = {ref})"
    )


def filter_date(
    clauses: list,
    bindings: dict,
    subj: str,
    pred_uri: str,
    value: Any,
    *,
    op: str = ">=",
    date_var: str = "?filterDate",
) -> None:
    """
    Append ``{subj} <pred> ?d . FILTER(?d {op} ?_bN)`` with an ``xsd:date`` binding.

    Parameters
    ----------
    value : str or datetime.date
        Date value.  ``datetime.date`` is serialised via ``.isoformat()``;
        strings are used verbatim (caller's responsibility to pass
        ISO 8601).
    op : str, optional
        Comparison operator (``">="``, ``"<="``, ``">"``, ``"<"``,
        ``"="``).  Defaults to ``">="``.
    date_var : str, optional
        Free variable used to bind the property's date value.  Callers
        wanting to share one variable across multiple ``filter_date``
        calls (e.g. range filters) should pass the same name to both.

    Notes
    -----
    The triple ``{subj} <pred> {date_var}`` is appended on every call —
    repeating it across two range calls produces a duplicate BGP, which
    SPARQL treats as equivalent to a single triple, so the dual-filter
    semantics are preserved.
    """
    ref = bind_literal(bindings, value, datatype=XSD.date)
    clauses.append(
        f"{subj} {_format_predicate(pred_uri)} {date_var} . "
        f"FILTER({date_var} {op} {ref})"
    )


def filter_contains(
    clauses: list,
    bindings: dict,
    target_var: str,
    substring: str,
) -> None:
    """
    Append ``FILTER(CONTAINS(STR({target_var}), ?_bN))`` with the string bound.

    Parameters
    ----------
    target_var : str
        SPARQL variable to test (``"?columnName"``).
    substring : str
        Substring to search for.  Bound as a plain literal; ``CONTAINS``
        operates on the lexical form returned by ``STR(...)``, so
        datatype is immaterial here.
    """
    ref = bind_literal(bindings, substring)
    clauses.append(f"FILTER(CONTAINS(STR({target_var}), {ref}))")


def finalize(bindings: dict) -> dict:
    """
    Return *bindings* with the internal counter key stripped.

    Use immediately before handing the dict to
    :meth:`SPARQLExecutor.execute_query` as the ``bindings`` keyword.

    Parameters
    ----------
    bindings : dict
        The accumulated binding map, still carrying the internal counter.

    Returns
    -------
    dict
        A copy without the counter key. The input is left untouched.
    """
    return {k: v for k, v in bindings.items() if k != _COUNTER_KEY}
