"""
``dynamat design`` -- define lattice / monolithic geometry designs from a CSV or JSON file, headlessly.

Role
----
The command-line face of :func:`dynamat.services.designs.save_design`:

- ``dynamat design create --from FILE [--class CLASS] --user URI [--apply] [--ttl]``
- ``dynamat design update --from FILE --user URI [--apply] [--ttl]``
- ``dynamat design export NAME [--out FILE]``
- ``dynamat design fields [CLASS]``

Every row of the input file is one design (``dyn:LatticeDesign`` or
``dyn:MonolithicDesign``), saved under the design form's rules (the name
checks, the topology rules, the PhaseDescription's populated fields,
export-control routing, the provenance stamps, the save gate).  As with
the other data-tree tools, a run is a **dry run by default**: it prints
what each row would write and writes nothing; ``--apply`` writes.  The
exit code is non-zero when any row has an error or a blocking gate
violation.  ``export`` prints a stored design as JSON, the starting point
of an update; ``fields`` lists a design class's fields (or the classes).

Ontology Terms
--------------
- ``dyn:LatticeDesign`` / ``dyn:MonolithicDesign`` -- the classes
  ``--class`` / ``rdf:type`` may name
- ``dyn:User`` -- ``--user`` must name one (stamped as creator / modifier)
- ``dyn:hasUnit`` -- the unit of a bare number in a measurement column

Related Modules
---------------
- :mod:`dynamat.services.designs` -- the save service
- :mod:`dynamat.services.cli` -- the ``dynamat specimen`` command, whose
  file reader and printers this one shares
- :mod:`dynamat.__main__` -- dispatches ``dynamat design ...`` here

Notes
-----
**Input files.**  JSON: one object or a list of objects, keyed as
:func:`save_design` accepts (the shape ``export`` prints).  CSV (UTF-8,
header row): a ``name`` column, one column per field, one row per
design, empty cells skipped.  A measurement column holds a number in the
property's ``dyn:hasUnit``, or ``hasCellLengthA [unit:MilliM]`` gives
the unit; a ``hasCellLengthA.uncertainty`` column carries the
uncertainty.  ``rdf:type`` is a column too.

**The class** of a row is ``--class``, else the row's ``rdf:type``, and
on ``update`` the stored design's.

**Never overwrites.**  ``create`` refuses an existing name (``update``
rewrites it); the form's "Overwrite Design?" prompt has no CLI
counterpart.  The service never pushes to the hub; the next sync
publishes the change.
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


def main(argv: Sequence[str] | None = None, *, out: TextIO | None = None) -> int:
    """
    Run ``dynamat design ...``.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Arguments after ``design``; ``None`` reads ``sys.argv[2:]``.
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
        return _export(args.name, args.out, out)
    if args.command == "fields":
        return _fields(args.class_uri, out)
    from dynamat.services.cli import read_records

    try:
        rows = read_records(Path(args.source))
    except (OSError, ValueError) as exc:
        print(f"Cannot read {args.source}: {exc}", file=out)
        return 2
    if not rows:
        print(f"No records in {args.source}", file=out)
        return 2
    return _save_rows(rows, args, out)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dynamat design",
        description=(
            "Create, update or export geometry designs (dyn:LatticeDesign, "
            "dyn:MonolithicDesign) under the design form's rules. Dry run by default: "
            "nothing is written without --apply."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    dynamat design fields dyn:LatticeDesign
    dynamat design create --from designs.csv --class dyn:LatticeDesign --user dyn:User_ErwinCazares
    dynamat design create --from designs.csv --class dyn:LatticeDesign --user dyn:User_ErwinCazares --apply
    dynamat design export GyrTest_001 --out gyr.json
    dynamat design update --from gyr.json --user dyn:User_ErwinCazares --apply
        """,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("create", "add new designs"),
                            ("update", "rewrite existing designs' form fields")):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--from", dest="source", required=True, metavar="FILE",
                         help="CSV or JSON file, one design per row / object")
        sub.add_argument("--class", dest="class_uri", metavar="CLASS",
                         help="design class of every row, dyn:LatticeDesign or "
                              "dyn:MonolithicDesign (default: each row's rdf:type"
                              + ("" if name == "create" else ", else the stored design's")
                              + ")")
        sub.add_argument("--user", metavar="URI", required=True,
                         help="dyn:User saving the designs (full URI or dyn: CURIE)")
        sub.add_argument("--apply", action="store_true",
                         help="write (default: dry run, nothing written)")
        sub.add_argument("--ttl", action="store_true",
                         help="print each design's Turtle as it is (or would be) written")
        sub.add_argument("--debug", action="store_true", help="debug logging")
    export = commands.add_parser("export", help="print a stored design as JSON")
    export.add_argument("name", metavar="NAME", help="the design name (GyrTest_001)")
    export.add_argument("--out", metavar="FILE", help="write the JSON to FILE")
    export.add_argument("--debug", action="store_true", help="debug logging")
    fields = commands.add_parser("fields", help="list a design class's fields, or the classes")
    fields.add_argument("class_uri", nargs="?", metavar="CLASS", help="e.g. dyn:LatticeDesign")
    fields.add_argument("--debug", action="store_true", help="debug logging")
    return parser


# ============================================================================
# Commands
# ============================================================================

def _save_rows(rows: list[dict[str, Any]], args: argparse.Namespace, out: TextIO) -> int:
    from dynamat.services.designs import save_design
    from dynamat.services.specimens import _ontology_manager

    om = _ontology_manager(None)
    apply = bool(args.apply)
    print(f"Design {args.command} [{'APPLY' if apply else 'DRY RUN'}] - {len(rows)} "
          f"record(s) from {args.source}", file=out)
    failed = 0
    for index, values in enumerate(rows, start=1):
        result = save_design(args.class_uri, values, args.user, mode=args.command,
                             dry_run=not apply, ontology_manager=om)
        failed += 0 if result.ok else 1
        _print_result(index, len(rows), result, out, show_ttl=args.ttl)
    tail = "" if apply else " (dry run: no files written)"
    print(f"\nDone: {len(rows) - failed} ok, {failed} with errors{tail}", file=out)
    return 1 if failed else 0


def _print_result(index: int, total: int, result: Any, out: TextIO, *, show_ttl: bool) -> None:
    from dynamat.services.cli import _format_value, _issue, _short

    status = "OK" if result.ok else "ERROR"
    action = ("wrote" if result.written else "would write") if result.ok else "not written"
    print(f"\n[{index}/{total}] {status}  {result.name or '(no name)'}  "
          f"({_short(result.class_uri or '?')})  {action} {result.ttl_path or ''}", file=out)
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


def _export(name: str, target: str | None, out: TextIO) -> int:
    from dynamat.services.designs import design_values

    try:
        values = design_values(name)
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
    from dynamat.ontology.rules.rule_evaluator import widget_kind
    from dynamat.services._form_values import curie, evaluator_for
    from dynamat.services.designs import DESIGN_CLASSES
    from dynamat.services.specimens import _ontology_manager

    om = _ontology_manager(None)
    if not class_uri:
        for cls in DESIGN_CLASSES:
            print(curie(cls), file=out)
        return 0
    full = str(om.namespace_manager.resolve_prefixed_uri(class_uri))
    if full not in DESIGN_CLASSES:
        print(f"{class_uri} is not a design class (dynamat design fields lists them)", file=out)
        return 1
    evaluator = evaluator_for(om)
    rules = evaluator.constraints_for_class(full)
    populated = {p for r in rules for p, _ in (r.populate_fields or [])}
    print(f"{curie(full)} -- file {{design root}}/{{name}}.ttl", file=out)
    print("  name (required): letters, digits, '_' and '-'; the file name and the URI", file=out)
    for prop, meta in evaluator.form_fields(full).items():
        notes = []
        unit = evaluator.storage_unit(prop)
        if unit:
            notes.append(f"stored in {curie(unit)}")
        if prop in populated:
            notes.append("populated by the form rules (leave it out)")
        print(f"  {curie(prop):40s} {widget_kind(meta):14s} {'; '.join(notes)}", file=out)
    return 0
