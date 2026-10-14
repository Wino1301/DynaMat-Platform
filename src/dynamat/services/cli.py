"""
``dynamat specimen`` -- enter specimens from a CSV or JSON file, headlessly.

Role
----
The command-line face of :func:`dynamat.services.specimens.save_specimen`:

- ``dynamat specimen create --from FILE --user URI [--apply] [--renumber]``
- ``dynamat specimen update --from FILE --user URI [--apply]``
- ``dynamat specimen export SPECIMEN_ID [--out FILE]``

Every row of the input file is one specimen, saved under the specimen
form's rules (derived fields re-derived, hidden fields dropped, the save
gate run).  As with the other data-tree tools, a run is a **dry run by
default**: it prints what each row would write, its derived values and
the gate's findings, and writes nothing; ``--apply`` writes.  The exit
code is non-zero when any row has an error or a blocking gate violation,
so a batch surfaces problems.  ``export`` prints a stored specimen's
form fields as JSON, the starting point for an update.

Ontology Terms
--------------
- ``dyn:Specimen`` -- the record class every row is saved as
- ``dyn:User`` -- ``--user`` must name one (stamped as creator / modifier)
- ``dyn:hasUnit`` -- the unit of a bare number in a measurement column

Related Modules
---------------
- :mod:`dynamat.services.specimens` -- the save service
- :mod:`dynamat.__main__` -- dispatches ``dynamat specimen ...`` here

Notes
-----
**Input files.**  JSON: one object (one specimen) or a list of objects,
keyed as :func:`save_specimen` accepts (``dyn:hasMaterial``,
``hasOriginalDiameter``, ...).  CSV (UTF-8, header row): one column per
field, one row per specimen, empty cells skipped.  A measurement column
holds a number in the property's ``dyn:hasUnit``; a header
``hasOriginalDiameter [unit:IN]`` gives the unit explicitly, and a
column ``hasOriginalDiameter.uncertainty`` the standard uncertainty (in
the value's unit).  Several values of a multi-valued field are separated
by ``;``.

**Dry-run IDs.**  A dry run writes no folder, so every row that leaves
its ID to the allocator is shown with the same next free number; an
applied run allocates them one after another.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

logger = logging.getLogger(__name__)

# "hasOriginalDiameter [unit:IN]": a measurement column with its unit.
_UNIT_HEADER = re.compile(r"^(?P<field>[^\[\]]+?)\s*\[(?P<unit>[^\[\]]+)\]$")
# "hasOriginalDiameter.uncertainty": the standard uncertainty column of a field.
UNCERTAINTY_SUBKEY = "uncertainty"
# Sub-keys that build a dict on their own, without a value column (a corridor).
_STANDALONE_SUBKEYS = frozenset({"lower_bound", "upper_bound"})


def main(argv: Sequence[str] | None = None, *, out: TextIO | None = None) -> int:
    """
    Run ``dynamat specimen ...``.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Arguments after ``specimen`` (``["create", "--from", ...]``);
        ``None`` reads ``sys.argv[2:]``.
    out : text stream or None, optional
        Where results are printed; defaults to ``sys.stdout``.

    Returns
    -------
    int
        ``0`` when every row saved (or would save) cleanly, ``1`` when any
        row has an error or a blocking gate violation, ``2`` on a usage or
        input-file error.
    """
    out = out or sys.stdout
    parser = _parser()
    args = parser.parse_args(list(sys.argv[2:] if argv is None else argv))
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if args.command == "export":
        return _export(args.specimen_id, args.out, out)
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
        prog="dynamat specimen",
        description=(
            "Create, update or export specimens under the specimen form's rules. "
            "Dry run by default: nothing is written without --apply."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    dynamat specimen create --from new_specimens.csv --user dyn:User_ErwinCazares
    dynamat specimen create --from new_specimens.csv --user dyn:User_ErwinCazares --apply
    dynamat specimen export DYNML-SS316-0040 --out 0040.json
    dynamat specimen update --from 0040.json --user dyn:User_ErwinCazares --apply
        """,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("create", "save new specimens"),
                            ("update", "rewrite existing specimens' form fields")):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--from", dest="source", required=True, metavar="FILE",
                         help="CSV or JSON file, one specimen per row / object")
        sub.add_argument("--user", required=True, metavar="URI",
                         help="dyn:User saving the records (full URI or dyn: CURIE)")
        sub.add_argument("--apply", action="store_true",
                         help="write (default: dry run, nothing written)")
        sub.add_argument("--debug", action="store_true", help="debug logging")
        if name == "create":
            sub.add_argument("--renumber", action="store_true",
                             help="move an ID the hub reports as contested to the "
                                  "next free one (default: report it)")
    export = commands.add_parser("export", help="print a stored specimen's fields as JSON")
    export.add_argument("specimen_id", metavar="SPECIMEN_ID")
    export.add_argument("--out", metavar="FILE", help="write the JSON to FILE")
    export.add_argument("--debug", action="store_true", help="debug logging")
    return parser


# ============================================================================
# Input files
# ============================================================================

def read_records(
    path: Path, *, subkeys: tuple[str, ...] = (UNCERTAINTY_SUBKEY,),
) -> list[dict[str, Any]]:
    """
    Read records (one per row / object) from a JSON or CSV file.

    Parameters
    ----------
    path : pathlib.Path
        ``*.json`` (an object or a list of objects) or ``*.csv`` (header
        row; see the module Notes for measurement columns).
    subkeys : tuple of str, optional
        CSV column suffixes folded into a field's measurement dict
        (``hasOriginalDiameter.uncertainty``); the specimen command takes
        ``uncertainty``, ``dynamat catalog`` also ``source``, ``citation``,
        ``lower_bound`` / ``upper_bound`` / ``unit`` and ``lang``.

    Returns
    -------
    list of dict
        One values mapping per specimen, ready for :func:`save_specimen`.

    Raises
    ------
    ValueError
        Unknown extension, malformed JSON, or a JSON value that is not
        an object / list of objects.
    OSError
        The file cannot be read.
    """
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        records = data if isinstance(data, list) else [data]
        if not all(isinstance(r, dict) for r in records):
            raise ValueError("JSON must be an object or a list of objects")
        return records
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as handle:
            return [_csv_record(row, subkeys) for row in csv.DictReader(handle)]
    raise ValueError(f"expected a .csv or .json file, got {path.name}")


def _csv_record(
    row: dict[str, str | None], subkeys: tuple[str, ...] = (UNCERTAINTY_SUBKEY,),
) -> dict[str, Any]:
    """One CSV row -> a values mapping (measurement columns folded into dicts)."""
    record: dict[str, Any] = {}
    parts: dict[str, dict[str, str]] = {}
    for header, cell in row.items():
        if header is None or cell is None or not cell.strip():
            continue
        header, cell = header.strip(), cell.strip()
        field_key, dot, subkey = header.rpartition(".")
        if dot and subkey in subkeys:
            parts.setdefault(field_key.strip(), {})[subkey] = cell
            continue
        match = _UNIT_HEADER.match(header)
        if match:
            record[match.group("field").strip()] = {
                "value": cell, "unit": match.group("unit").strip(),
            }
        else:
            record[header] = cell
    for field_key, extra in parts.items():
        value = record.get(field_key)
        if isinstance(value, dict):
            value.update(extra)
        elif value is not None:
            record[field_key] = {"value": value, **extra}
        elif _STANDALONE_SUBKEYS & set(extra):
            record[field_key] = dict(extra)
    return record


# ============================================================================
# Commands
# ============================================================================

def _save_rows(rows: list[dict[str, Any]], args: argparse.Namespace, out: TextIO) -> int:
    from dynamat.services.specimens import save_specimen

    apply = bool(args.apply)
    label = "APPLY" if apply else "DRY RUN"
    print(f"Specimen {args.command} [{label}] - {len(rows)} record(s) from {args.source}",
          file=out)
    if not apply:
        print("(dry run: nothing is written; rows that leave the ID to the allocator "
              "all show the next free number)", file=out)
    failed = 0
    for index, values in enumerate(rows, start=1):
        result = save_specimen(
            values, args.user, mode=args.command, dry_run=not apply,
            renumber=bool(getattr(args, "renumber", False)),
        )
        failed += 0 if result.ok else 1
        _print_result(index, len(rows), result, out)
    ok = len(rows) - failed
    tail = "" if apply else " (dry run: no files written)"
    print(f"\nDone: {ok} ok, {failed} with errors{tail}", file=out)
    return 1 if failed else 0


def _print_result(index: int, total: int, result: Any, out: TextIO) -> None:
    status = "OK" if result.ok else "ERROR"
    action = ("wrote" if result.written else "would write") if result.ok else "not written"
    print(f"\n[{index}/{total}] {status}  {result.specimen_id or '(no ID)'}  "
          f"{action} {result.ttl_path or ''}", file=out)
    if result.restricted:
        print("    export-controlled: restricted tree (never synced)", file=out)
    if result.written and result.mode == "create":
        renumbered = f" (renumbered from {result.renumbered_from})" if result.renumbered_from else ""
        print(f"    hub claim: {result.claim}{renumbered}", file=out)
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


def _export(specimen_id: str, target: str | None, out: TextIO) -> int:
    from dynamat.services.specimens import specimen_values

    try:
        values = specimen_values(specimen_id)
    except FileNotFoundError as exc:
        print(str(exc), file=out)
        return 1
    text = json.dumps(values, indent=2, sort_keys=True)
    if target:
        Path(target).write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {target}", file=out)
    else:
        print(text, file=out)
    return 0


# ============================================================================
# Formatting
# ============================================================================

def _short(uri: str) -> str:
    text = str(uri)
    for base, prefix in (("https://dynamat.utep.edu/ontology#", "dyn:"),
                         ("http://qudt.org/vocab/unit/", "unit:")):
        if text.startswith(base):
            return prefix + text[len(base):]
    return text


def _format_value(value: Any) -> str:
    if isinstance(value, dict) and "value" in value:
        text = f"{float(value['value']):.7g} {_short(value.get('unit') or '')}".strip()
        if value.get("uncertainty"):
            text += f" +/- {float(value['uncertainty']):.6g}"
        if value.get("source"):
            text += f" ({value['source']})"
        return text
    if isinstance(value, list):
        return ", ".join(_short(v) for v in value)
    return _short(value)


def _issue(issue: Any) -> str:
    path = f"{_short(issue.result_path)}: " if getattr(issue, "result_path", None) else ""
    return f"{path}{issue.message}"
