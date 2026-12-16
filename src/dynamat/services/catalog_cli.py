"""
``dynamat catalog`` -- curate catalog individuals from a CSV or JSON file, headlessly.

Role
----
The command-line face of :func:`dynamat.services.catalog.save_individual`:

- ``dynamat catalog create --from FILE [--class CLASS] --user URI [--apply] [--ttl]``
- ``dynamat catalog update --from FILE --user URI [--apply] [--ttl]``
- ``dynamat catalog export URI [--out FILE]``
- ``dynamat catalog fields [CLASS]``

Every row of the input file is one entry of a catalog class (a material,
a bar, a strain gauge, a pulse shaper, a batch, a user, a bounds card, a
process vocabulary term), saved under the catalog editor's rules
(source-required provenance, derived fields re-derived, the URI from the
identity fields, export-control routing, the save gate).  As with the
other data-tree tools, a run is a **dry run by default**: it prints what
each row would write and writes nothing; ``--apply`` writes.  The exit
code is non-zero when any row has an error or a blocking gate
violation.  ``export`` prints a stored entry as JSON, the starting point
of an update; ``fields`` lists a class's fields (or the classes).

Ontology Terms
--------------
- ``gui:allowsUserCreation`` -- the classes ``--class`` / ``rdf:type`` may name
- ``gui:requiresProvenance`` -- the measurements that need a ``.source``
- ``dyn:User`` -- ``--user`` must name one (stamped as creator / modifier)
- ``dyn:hasUnit`` -- the unit of a bare number in a measurement column

Related Modules
---------------
- :mod:`dynamat.services.catalog` -- the save service
- :mod:`dynamat.services.cli` -- the ``dynamat specimen`` command, whose
  file reader this one shares
- :mod:`dynamat.cli` -- dispatches ``dynamat catalog ...`` here

Notes
-----
**Input files.**  JSON: one object or a list of objects, keyed as
:func:`save_individual` accepts (the shape ``export`` prints).  CSV
(UTF-8, header row): one column per field, one row per entry, empty
cells skipped.  A measurement column holds a number in the property's
``dyn:hasUnit``, or ``hasDensity [unit:GM-PER-CentiM3]`` gives the unit;
``hasDensity.uncertainty`` / ``.source`` / ``.citation`` / ``.role``
columns carry the rest (``.role``: ``Specified`` / ``Measured`` /
``Determined``, one the property holds; empty gives its entry role, or
its Literature role, where it has one, for a ``Literature`` source).
A bounds corridor is ``hasJCYieldStrength.lower_bound`` /
``.upper_bound`` / ``.unit``.  ``rdf:type``, ``rdfs:label`` and
``rdfs:comment`` are columns too (``rdfs:label.lang`` for a language
other than English).  Several values of a multi-valued field are
separated by ``;``.

**The class** of a row is ``--class``, else the row's ``rdf:type``
(``dyn:SteelAlloy`` names both the Material form and the subclass), and
on ``update`` the stored entry's.

**Applied runs reload the ontology** after each written row, so a later
row sees the entry an earlier one made (a bar on a material created two
rows up, a duplicate within the file).  The service never pushes to the
hub; the next sync publishes the change.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

logger = logging.getLogger(__name__)

#: CSV column suffixes folded into a field's dict (``hasDensity.source``).
CATALOG_SUBKEYS = ("uncertainty", "source", "citation", "role", "lower_bound",
                   "upper_bound", "unit", "lang")
_TEXT_KEYS = ("rdfs:label", "rdfs:comment")


def main(argv: Sequence[str] | None = None, *, out: TextIO | None = None) -> int:
    """
    Run ``dynamat catalog ...``.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Arguments after ``catalog``; ``None`` reads ``sys.argv[2:]``.
    out : text stream or None, optional
        Where results are printed; defaults to ``sys.stdout``.

    Returns
    -------
    int
        ``0`` when every row saved (or would save) cleanly, ``1`` when any
        row has an error or a blocking gate violation (or ``export`` /
        ``fields`` found nothing), ``2`` on a usage or input-file error.
    """
    out = out or sys.stdout
    args = _parser().parse_args(list(sys.argv[2:] if argv is None else argv))
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if args.command == "export":
        return _export(args.uri, args.out, out)
    if args.command == "fields":
        return _fields(args.class_uri, out)
    try:
        rows = read_catalog_records(Path(args.source))
    except (OSError, ValueError) as exc:
        print(f"Cannot read {args.source}: {exc}", file=out)
        return 2
    if not rows:
        print(f"No records in {args.source}", file=out)
        return 2
    return _save_rows(rows, args, out)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dynamat catalog",
        description=(
            "Create, update or export catalog individuals (materials, bars, strain "
            "gauges, pulse shapers, batches, users, bounds cards, ...) under the "
            "catalog editor's rules. Dry run by default: nothing is written without --apply."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    dynamat catalog fields dyn:StrainGauge
    dynamat catalog create --from gauges.csv --class dyn:StrainGauge --user dyn:User_ErwinCazares
    dynamat catalog create --from gauges.csv --class dyn:StrainGauge --user dyn:User_ErwinCazares --apply
    dynamat catalog export dyn:ST4140 --out st4140.json
    dynamat catalog update --from st4140.json --user dyn:User_ErwinCazares --apply
        """,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("create", "add new catalog entries"),
                            ("update", "rewrite existing entries' editor fields")):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--from", dest="source", required=True, metavar="FILE",
                         help="CSV or JSON file, one entry per row / object")
        sub.add_argument("--class", dest="class_uri", metavar="CLASS",
                         help="catalog class of every row (default: each row's rdf:type"
                              + ("" if name == "create" else ", else the stored entry's")
                              + ")")
        sub.add_argument("--user", metavar="URI",
                         help="dyn:User saving the entries (full URI or dyn: CURIE); "
                              "required except for dyn:User / dyn:Laboratory")
        sub.add_argument("--apply", action="store_true",
                         help="write (default: dry run, nothing written)")
        sub.add_argument("--ttl", action="store_true",
                         help="print each entry's Turtle as it is (or would be) written")
        sub.add_argument("--debug", action="store_true", help="debug logging")
    export = commands.add_parser("export", help="print a stored entry as JSON")
    export.add_argument("uri", metavar="URI", help="the entry (dyn:ST4140)")
    export.add_argument("--out", metavar="FILE", help="write the JSON to FILE")
    export.add_argument("--debug", action="store_true", help="debug logging")
    fields = commands.add_parser("fields", help="list a catalog class's fields, or the classes")
    fields.add_argument("class_uri", nargs="?", metavar="CLASS", help="e.g. dyn:Material")
    fields.add_argument("--debug", action="store_true", help="debug logging")
    return parser


# ============================================================================
# Input files
# ============================================================================

def read_catalog_records(path: Path) -> list[dict[str, Any]]:
    """
    Read catalog entries from a JSON or CSV file.

    Parameters
    ----------
    path : pathlib.Path
        ``*.json`` or ``*.csv`` (see the module Notes for the columns).

    Returns
    -------
    list of dict
        One values mapping per entry, ready for :func:`save_individual`.

    Raises
    ------
    ValueError
        Unknown extension or malformed content.
    OSError
        The file cannot be read.
    """
    from dynamat.services.cli import read_records

    records = read_records(path, subkeys=CATALOG_SUBKEYS)
    for record in records:
        for key in _TEXT_KEYS:                 # rdfs:label + rdfs:label.lang -> {text, lang}
            value = record.get(key)
            if isinstance(value, dict) and "value" in value:
                record[key] = {"text": value["value"], "lang": value.get("lang")}
    return records


# ============================================================================
# Commands
# ============================================================================

def _save_rows(rows: list[dict[str, Any]], args: argparse.Namespace, out: TextIO) -> int:
    from dynamat.services.catalog import save_individual
    from dynamat.services.specimens import _ontology_manager

    om = _ontology_manager(None)
    apply = bool(args.apply)
    print(f"Catalog {args.command} [{'APPLY' if apply else 'DRY RUN'}] - {len(rows)} "
          f"record(s) from {args.source}", file=out)
    failed = 0
    for index, values in enumerate(rows, start=1):
        result = save_individual(args.class_uri, values, args.user, mode=args.command,
                                 dry_run=not apply, ontology_manager=om)
        failed += 0 if result.ok else 1
        _print_result(index, len(rows), result, out, show_ttl=args.ttl)
        if result.written and index < len(rows):
            om.reload_ontology()               # the next row sees this entry
    tail = "" if apply else " (dry run: no files written)"
    print(f"\nDone: {len(rows) - failed} ok, {failed} with errors{tail}", file=out)
    return 1 if failed else 0


def _print_result(index: int, total: int, result: Any, out: TextIO, *, show_ttl: bool) -> None:
    from dynamat.services.cli import _format_value, _issue, _short

    status = "OK" if result.ok else "ERROR"
    action = ("wrote" if result.written else "would write") if result.ok else "not written"
    print(f"\n[{index}/{total}] {status}  {_short(result.individual_uri or '(no URI)')}  "
          f"({_short(result.rdf_type or '?')})  {action} {result.ttl_path or ''}", file=out)
    if result.moved_from is not None:
        print(f"    moved from {result.moved_from} (export-control flag changed)", file=out)
    if result.restricted:
        print("    export-controlled: restricted tree (never synced)", file=out)
    for prop, value in sorted(result.derived.items()):
        print(f"    derived: {_short(prop)} = {_format_value(value)}", file=out)
    for warning in result.warnings:
        print(f"    warning: {warning}", file=out)
    for error in result.errors:
        print(f"    error: {error}", file=out)
    if result.gate is not None:
        for issue in result.gate.violations:
            print(f"    gate violation: {_issue(issue)}", file=out)
        for issue in result.gate.warnings:
            print(f"    gate warning: {_issue(issue)}", file=out)
    if show_ttl and result.graph is not None:
        print("    ---- Turtle ----", file=out)
        for line in result.turtle.splitlines():
            if line and not line.startswith("@prefix"):
                print(f"    {line}", file=out)


def _export(uri: str, target: str | None, out: TextIO) -> int:
    from dynamat.services.catalog import individual_values

    try:
        values = individual_values(uri)
    except LookupError as exc:
        print(str(exc), file=out)
        return 1
    text = json.dumps(values, indent=2, sort_keys=True, ensure_ascii=False)
    if target:
        Path(target).write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {target}", file=out)
    else:
        print(text, file=out)
    return 0


def _fields(class_uri: str | None, out: TextIO) -> int:
    from dynamat.ontology import catalog
    from dynamat.ontology.rules.rule_evaluator import widget_kind
    from dynamat.services._form_values import curie, evaluator_for
    from dynamat.services.specimens import _ontology_manager

    om = _ontology_manager(None)
    if not class_uri:
        for cls in catalog.user_creatable_classes(om):
            subclasses = ", ".join(uri for _, uri in catalog.concrete_subclasses(om, cls))
            print(f"{curie(cls)}" + (f"  (rdf:type one of: {subclasses})" if subclasses else ""),
                  file=out)
        return 0
    form_class = catalog.catalog_form_class(
        om, str(om.namespace_manager.resolve_prefixed_uri(class_uri)))
    if form_class is None:
        print(f"{class_uri} is not a catalog class (dynamat catalog fields lists them)", file=out)
        return 1
    evaluator = evaluator_for(om)
    subclasses = [uri for _, uri in catalog.concrete_subclasses(om, form_class)]
    print(f"{curie(form_class)} -- file {catalog.individuals_filename(form_class)}", file=out)
    if subclasses:
        print(f"  rdf:type (required): one of {', '.join(subclasses)}", file=out)
    print("  rdfs:label / rdfs:comment: text (English) or {text, lang}", file=out)
    derived = {r.calculation_target for r in evaluator.constraints_for_class(form_class)
               if r.calculation_target}
    for prop, meta in evaluator.form_fields(form_class).items():
        kind = "bounds" if meta.is_bounds else widget_kind(meta)
        notes = []
        unit = evaluator.storage_unit(prop)
        if unit:
            notes.append(f"stored in {curie(unit)}")
        if prop in derived:
            notes.append("derived by the form rules (leave it out)")
        elif getattr(meta, "requires_provenance", False) and not meta.is_bounds:
            notes.append("source required")
        if meta.value_role_order:
            note = f"role {meta.value_role}"
            if meta.value_role_literature:
                note += f", {meta.value_role_literature} when the source is Literature"
            if len(meta.value_role_order) > 1:
                note += f" (holds {' / '.join(meta.value_role_order)})"
            notes.append(note)
        if meta.is_read_only and prop not in derived:
            notes.append("read-only (written by another tool)")
        print(f"  {curie(prop):40s} {kind:14s} {'; '.join(notes)}", file=out)
    return 0
