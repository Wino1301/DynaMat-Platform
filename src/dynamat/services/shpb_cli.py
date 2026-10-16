"""
``dynamat shpb`` -- record and analyse SHPB compression tests, headlessly.

Role
----
The command-line face of :func:`dynamat.services.shpb_tests.save_shpb_test`:

- ``dynamat shpb setup --from FILE --user URI [--elastic] [--edit]
  [--apply]`` -- one setup record (the test conditions from the lab log)
  per row of a CSV or JSON file.  ``--elastic``: the rows are elastic
  bar-on-bar tests (``dyn:hasTestType dyn:ElasticTest``, no
  ``performedOn``; each create is allocated the next
  ``ELASTIC_SHPB_<YYYYMMDD>_<NNNN>`` for its ``hasTestDate``; an edit
  row names its ``hasTestID``).  A row may also carry
  ``hasTestType=ElasticTest`` itself.
- ``dynamat shpb analyze ID --raw CSV --user URI [--gauges INC,TRS]
  [--columns ...] [--units ...] [--choices FILE] [--windows ...]
  [--shifts T,R] [--seed N] [--realign] [--report-dir DIR
  [--report-title TEXT] [--report-subtitle TEXT]] [--no-search-checks]
  [--apply]`` -- analyse one test (a specimen ID or its test ID, or an
  elastic test's ``ELASTIC_SHPB_...`` ID): an existing record is edited
  (its conditions and creation stamps kept), otherwise a specimen test
  is created; an elastic test must have been set up first.  An elastic
  test takes two windows (``--windows I0:I1,T0:T1``) and one shift
  (``--shifts T``).  Re-analysing an analysed record replays its stored
  alignment inputs; ``--realign`` aligns it with the current method
  instead (keeping its t = 0 threshold and detection).

As with ``dynamat specimen``, a run is a **dry run by default**: it
prints what would be written (derived pulse values, windows, shifts and
their sources, the acceptance checks, the gate's findings) and writes
nothing to the data tree; ``--apply`` writes.  ``analyze`` writes the
checks' JSON and 6-panel PNG to ``--report-dir`` on a dry run too, with
the run dashboard: the test's row file and the directory's ``runs.csv``,
``run_data.json`` and ``index.html`` rebuilt from every row there
(:mod:`dynamat.mechanical.shpb.report`; run many tests into one
directory and open ``index.html``).  ``--report-title`` /
``--report-subtitle`` name the page; they are saved in the directory's
``report.json`` (:func:`~dynamat.mechanical.shpb.report.write_report_info`)
before the analysis, so every later run into the directory keeps them
(default title: the directory's name).  The
exit code is non-zero when any record has an error or a blocking gate
violation; failed acceptance checks are reported, they do not change it
(the operator reads the report and decides).

Ontology Terms
--------------
- ``dyn:SHPBCompression`` -- the record class every row is saved as
- ``dyn:User`` -- ``--user`` must name one
- ``dyn:StrainGauge`` -- ``--gauges``
- ``dyn:hasWindowSource`` / ``dc:source`` on each result shift --
  ``"User"`` for ``--windows`` / ``--shifts``, else ``"Computed"``
- ``dyn:ShiftSearchActivity`` -- the search the record keeps (printed:
  its method, chosen seed and fitness; a replay that reproduces it keeps
  it)

Related Modules
---------------
- :mod:`dynamat.services.shpb_tests` -- the save service
- :mod:`dynamat.services.cli` -- ``dynamat specimen``; its input-file
  reader (:func:`~dynamat.services.cli.read_records`) and value
  formatting are shared
- :mod:`dynamat.__main__` -- dispatches ``dynamat shpb ...`` here

Notes
-----
**Input files** (``setup --from``) are read like ``dynamat specimen``'s:
JSON (an object or a list of objects) or CSV (header row; a measurement
column ``hasStrikerLaunchPressure [unit:PSI]``, an uncertainty column
``hasStrikerVelocity.uncertainty``).  ``performedOn`` names the specimen.

**Choices file** (``analyze --choices``): JSON with the keys of
``save_shpb_test(analysis=...)``: ``detection``, ``incident``,
``transmitted``, ``reflected``, ``segmentation``, ``alignment``,
``export``; each an object of that class's fields.  A search box is
``{"alignment": {"hasTransmittedShift": {"lower_bound": -300,
"upper_bound": 0}}}`` (``hasReflectedShift`` alike, in samples).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

from dynamat.services.cli import _format_value, _issue, _short, read_records

logger = logging.getLogger(__name__)

_PULSES = ("incident", "transmitted", "reflected")
_ELASTIC_PULSES = ("incident", "transmitted")


def main(argv: Sequence[str] | None = None, *, out: TextIO | None = None) -> int:
    """
    Run ``dynamat shpb ...``.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Arguments after ``shpb``; ``None`` reads ``sys.argv[2:]``.
    out : text stream or None, optional
        Where results are printed; defaults to ``sys.stdout``.

    Returns
    -------
    int
        ``0`` when every record saved (or would save) cleanly, ``1`` when
        any has an error or a blocking gate violation, ``2`` on a usage
        or input-file error.
    """
    out = out or sys.stdout
    args = _parser().parse_args(list(sys.argv[2:] if argv is None else argv))
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if args.command == "setup":
        return _setup(args, out)
    return _analyze(args, out)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dynamat shpb",
        description=(
            "Record SHPB test conditions and analyse the raw signal under the wizard's "
            "rules, without the GUI. Dry run by default: nothing is written without --apply."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    dynamat shpb setup --from oct26_log.csv --user dyn:User_ErwinCazares
    dynamat shpb setup --from oct26_log.csv --user dyn:User_ErwinCazares --apply
    dynamat shpb analyze DYNML-ST4140-0001 --raw shot1.csv --user dyn:User_ErwinCazares \\
        --gauges dyn:StrainGauge_SHPB_001,dyn:StrainGauge_SHPB_002 --report-dir reports/ \\
        --report-title "ST4140, 2026-10-26 session"
    dynamat shpb analyze DYNML-ST4140-0001 --raw shot1.csv --user dyn:User_ErwinCazares \\
        --shifts 1000,-3066 --apply
    dynamat shpb setup --from bar_on_bar.csv --elastic --user dyn:User_ErwinCazares --apply
    dynamat shpb analyze ELASTIC_SHPB_20260411_0001 --raw shot.csv --user dyn:User_ErwinCazares \\
        --gauges dyn:StrainGauge_SHPB_001,dyn:StrainGauge_SHPB_002 --report-dir reports/
        """,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    setup = commands.add_parser("setup", help="write setup records (test conditions)")
    setup.add_argument("--from", dest="source", required=True, metavar="FILE",
                       help="CSV or JSON file, one test per row / object")
    setup.add_argument("--user", required=True, metavar="URI",
                       help="dyn:User saving the records (full URI or dyn: CURIE)")
    setup.add_argument("--elastic", action="store_true",
                       help="elastic bar-on-bar tests (dyn:ElasticTest): no specimen, a dated test ID")
    setup.add_argument("--edit", action="store_true",
                       help="rewrite existing setup records (default: create new ones)")
    setup.add_argument("--apply", action="store_true", help="write (default: dry run)")
    setup.add_argument("--debug", action="store_true", help="debug logging")

    analyze = commands.add_parser("analyze", help="analyse one test's raw signal")
    analyze.add_argument("test", metavar="ID",
                         help="specimen ID, SHPB test ID, or an elastic test's ELASTIC_SHPB_... ID")
    analyze.add_argument("--raw", required=True, metavar="CSV", help="raw signal CSV")
    analyze.add_argument("--user", required=True, metavar="URI", help="dyn:User saving the record")
    analyze.add_argument("--gauges", metavar="INC,TRS",
                         help="incident and transmission strain gauges (default: the record's)")
    analyze.add_argument("--columns", metavar="KEY=COL,...",
                         help="time=...,incident=...,transmitted=... (default: canonical names)")
    analyze.add_argument("--units", metavar="KEY=UNIT,...",
                         help="unit each column was recorded in, e.g. time=unit:MicroSEC")
    analyze.add_argument("--choices", metavar="FILE",
                         help="JSON analysis choices (detection / segmentation / alignment ...)")
    analyze.add_argument("--windows", metavar="I0:I1,T0:T1,R0:R1",
                         help="incident, transmitted, reflected windows set by hand "
                              "(an elastic test: I0:I1,T0:T1)")
    analyze.add_argument("--shifts", metavar="T,R",
                         help="transmitted, reflected shifts set by hand (an elastic test: T)")
    analyze.add_argument("--seed", type=int,
                         help="the search's first seed (default: the stored search's, else 1)")
    analyze.add_argument("--realign", action="store_true",
                         help="an analysed record: align with the current method, not its stored "
                              "alignment inputs (its t = 0 threshold and detection are kept)")
    analyze.add_argument("--report-dir", metavar="DIR",
                         help="write the acceptance checks' JSON + PNG and the run dashboard "
                              "(this test's row, DIR/index.html, DIR/run_data.json, DIR/runs.csv) here")
    analyze.add_argument("--report-title", metavar="TEXT",
                         help="the dashboard page's title, kept by later runs into --report-dir "
                              "(default: the directory's name)")
    analyze.add_argument("--report-subtitle", metavar="TEXT",
                         help="the line under the dashboard's title, kept like --report-title")
    analyze.add_argument("--no-search-checks", action="store_true",
                         help="skip the shift replay of check 1 (one more search) and the score map")
    analyze.add_argument("--apply", action="store_true", help="write (default: dry run)")
    analyze.add_argument("--debug", action="store_true", help="debug logging")
    return parser


# ============================================================================
# Commands
# ============================================================================

def _setup(args: argparse.Namespace, out: TextIO) -> int:
    from dynamat.services.shpb_tests import save_shpb_test

    try:
        rows = read_records(Path(args.source))
    except (OSError, ValueError) as exc:
        print(f"Cannot read {args.source}: {exc}", file=out)
        return 2
    if not rows:
        print(f"No records in {args.source}", file=out)
        return 2
    apply = bool(args.apply)
    mode = "edit" if args.edit else "create"
    kind = " elastic" if args.elastic else ""
    print(f"SHPB{kind} setup ({mode}) [{'APPLY' if apply else 'DRY RUN'}] - {len(rows)} record(s) "
          f"from {args.source}", file=out)
    failed = 0
    for index, row in enumerate(rows, start=1):
        if args.elastic and not any(str(k).strip().endswith("hasTestType") for k in row):
            row = {**row, "dyn:hasTestType": "dyn:ElasticTest"}
        result = save_shpb_test(row, args.user, stage="setup", mode=mode, dry_run=not apply)
        failed += 0 if result.ok else 1
        _print_header(f"[{index}/{len(rows)}]", result, out)
        for prop, value in sorted(result.derived.items()):
            print(f"    derived: {_short(prop)} = {_format_value(value)}", file=out)
        _print_findings(result, out)
    tail = "" if apply else " (dry run: no files written)"
    print(f"\nDone: {len(rows) - failed} ok, {failed} with errors{tail}", file=out)
    return 1 if failed else 0


def _analyze(args: argparse.Namespace, out: TextIO) -> int:
    from dynamat.config import config
    from dynamat.services.shpb_tests import RawInput, save_shpb_test

    elastic_id = _elastic_id(args.test)
    try:
        raw = RawInput(
            csv=Path(args.raw),
            columns=_pairs(args.columns),
            units=_pairs(args.units),
            gauges=_gauges(args.gauges),
        )
        choices = json.loads(Path(args.choices).read_text(encoding="utf-8")) if args.choices else None
        windows = _windows(args.windows, _ELASTIC_PULSES if elastic_id else _PULSES) if args.windows else None
        shifts = (_ints(args.shifts, 1 if elastic_id else 2, "--shifts") if args.shifts else None)
        if (args.report_title is not None or args.report_subtitle is not None) and not args.report_dir:
            raise ValueError("--report-title / --report-subtitle need --report-dir")
    except (OSError, ValueError) as exc:
        print(f"Bad argument: {exc}", file=out)
        return 2

    apply = bool(args.apply)
    if elastic_id:
        test_ttl = config.ELASTIC_DIR / elastic_id / f"{elastic_id}.ttl"
        if not test_ttl.exists():
            print(f"No elastic test record {elastic_id} ({test_ttl}); record its conditions first "
                  f"with 'dynamat shpb setup --elastic'", file=out)
            return 1
        mode, label, conditions = "edit", elastic_id, {"dyn:hasTestID": elastic_id}
    else:
        specimen_id = _specimen_id(args.test)
        test_ttl = config.resolve_specimen_dir(specimen_id) / f"{specimen_id.replace('-', '_')}_SHPBTest.ttl"
        mode = "edit" if test_ttl.exists() else "create"
        label, conditions = specimen_id, {"dyn:performedOn": specimen_id}
    print(f"SHPB{' elastic' if elastic_id else ''} analysis ({mode}) [{'APPLY' if apply else 'DRY RUN'}] "
          f"- {label}, raw {args.raw}", file=out)
    if args.report_title is not None or args.report_subtitle is not None:
        from dynamat.mechanical.shpb.report import write_report_info

        write_report_info(args.report_dir, title=args.report_title, subtitle=args.report_subtitle)
    result = save_shpb_test(
        conditions, args.user, stage="analysis", mode=mode, raw=raw,
        analysis=choices, windows=windows, shifts=shifts, seed=args.seed, dry_run=not apply,
        report_dir=args.report_dir, run_search_checks=not args.no_search_checks,
        realign=bool(args.realign),
    )
    _print_header("", result, out)
    _print_analysis(result, out)
    _print_findings(result, out)
    tail = "" if apply else " (dry run: no files written to the data tree)"
    print(f"\nDone: {'ok' if result.ok else 'with errors'}{tail}", file=out)
    return 0 if result.ok else 1


# ============================================================================
# Argument parsing
# ============================================================================

def _elastic_id(text: str) -> str | None:
    """``ELASTIC_SHPB_20260411_0001`` (a ``dyn:`` CURIE accepted), or ``None`` for a specimen test."""
    from dynamat.mechanical.shpb.io.record_setup import ELASTIC_TEST_PREFIX

    text = text.strip()
    if text.startswith("dyn:"):
        text = text[4:]
    return text if text.startswith(ELASTIC_TEST_PREFIX) else None


def _specimen_id(text: str) -> str:
    """``DYNML-SS316-0040`` from a specimen ID or a test ID (``DYNML_SS316_0040_SHPBTest``)."""
    text = text.strip()
    if text.startswith("dyn:"):
        text = text[4:]
    if text.endswith("_SHPBTest"):
        text = text[: -len("_SHPBTest")]
    return text.replace("_", "-")


def _pairs(text: str | None) -> dict[str, str]:
    if not text:
        return {}
    out = {}
    for item in text.split(","):
        key, sep, value = item.partition("=")
        if not sep or not key.strip() or not value.strip():
            raise ValueError(f"expected KEY=VALUE, got {item!r}")
        out[key.strip()] = value.strip()
    return out


def _gauges(text: str | None) -> dict[str, str]:
    if not text:
        return {}
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 2 or not all(parts):
        raise ValueError("--gauges takes INCIDENT,TRANSMISSION")
    return {"incident": parts[0], "transmitted": parts[1]}


def _ints(text: str, count: int, flag: str) -> tuple[int, ...]:
    try:
        values = tuple(int(v) for v in text.split(","))
    except ValueError as exc:
        raise ValueError(f"{flag} takes {count} integers, got {text!r}") from exc
    if len(values) != count:
        raise ValueError(f"{flag} takes {count} integers, got {text!r}")
    return values


def _windows(text: str, pulses: tuple[str, ...] = _PULSES) -> dict[str, tuple[int, int]]:
    parts = text.split(",")
    if len(parts) != len(pulses):
        shape = ",".join(f"{p[0].upper()}0:{p[0].upper()}1" for p in pulses)
        raise ValueError(f"--windows takes {shape}")
    return {pulse: _ints(part.replace(":", ","), 2, "--windows")
            for pulse, part in zip(pulses, parts)}


# ============================================================================
# Printing
# ============================================================================

def _print_header(prefix: str, result: Any, out: TextIO) -> None:
    status = "OK" if result.ok else "ERROR"
    action = ("wrote" if result.written else "would write") if result.ok else "not written"
    lead = f"{prefix} " if prefix else ""
    print(f"\n{lead}{status}  {result.test_id or '(no test ID)'}  {action} "
          f"{result.ttl_path or ''}", file=out)


def _print_analysis(result: Any, out: TextIO) -> None:
    for pulse in _PULSES:
        if pulse in result.windows:
            start, end = result.windows[pulse]
            source = getattr(result, "detection_source", {}).get(pulse)
            print(f"    window {pulse:<11} {start:>7} - {end:<7} ({result.window_source}"
                  + (f"; parameters {source}" if source and result.window_source != "User" else "") + ")",
                  file=out)
    elastic = getattr(result, "is_elastic", False)    # an elastic test has no reflected shift
    if result.expected_shifts is not None:
        t, r = result.expected_shifts
        print(f"    geometric shifts      T {t:9.0f}" + ("" if elastic else f"  R {r:9.0f}"), file=out)
    if result.search_bounds is not None:
        (t0, t1), (r0, r1) = result.search_bounds
        print(f"    search bounds         T [{t0}, {t1}]" + ("" if elastic else f"  R [{r0}, {r1}]")
              + f"  seed {result.seed}", file=out)
    search = getattr(result, "alignment_search", None)
    if search:
        centre = getattr(result, "search_centre", None)
        print(f"    search region         {result.search_region}"
              + (f" around v2 ({centre[0]}" + ("" if elastic else f", {centre[1]}") + ")" if centre else "")
              + ("  (widened once)" if search.get("widened") else ""), file=out)
        for k, p in enumerate(search["passes"], start=1):
            (t0, t1), (r0, r1) = p["bounds_t"], p["bounds_r"]
            seeds = p["seeds"]
            print(f"      pass {k}: T [{t0}, {t1}]" + ("" if elastic else f" R [{r0}, {r1}]")
                  + f"  seeds {seeds[0]}-{seeds[-1]}  median {p['median'][0]:.0f}"
                  + ("" if elastic else f", {p['median'][1]:.0f}")
                  + f"  spread {p['spread'][0]:.1f}" + ("" if elastic else f", {p['spread'][1]:.1f}"),
                  file=out)
    record = getattr(result, "shift_search", None)
    if result.shifts is not None:
        t, r = result.shifts
        sources = (record or {}).get("sources") or [result.shift_source, result.shift_source]
        print(f"    shifts                T {t:9d} ({sources[0]})"
              + ("" if elastic else f"  R {r:9d} ({sources[1]})"), file=out)
    if record and record.get("method"):
        fitness = record.get("fitness")
        print(f"    recorded search       {record['method']}, {len(record.get('passes') or [])} pass(es), "
              f"chosen seed {record.get('seed')}"
              + ("" if fitness is None else f", fitness {fitness:.4f}"), file=out)
    report = result.checks
    if report is not None:
        print(f"    acceptance checks: {report.status.upper()}", file=out)
        for check in report.results:
            value = "" if check.value is None else f" = {check.value:.6g}{(' ' + check.unit) if check.unit else ''}"
            print(f"      {check.number}. {check.status.upper():<4} {check.title}{value}", file=out)
            if check.detail and check.status in ("fail", "warn"):
                print(f"         {check.detail}", file=out)
    for kind, path in sorted(result.diagnostics.items()):
        print(f"    diagnostics ({kind}): {path}", file=out)


def _print_findings(result: Any, out: TextIO) -> None:
    for warning in result.warnings:
        print(f"    warning: {warning}", file=out)
    for error in result.errors:
        print(f"    error: {error}", file=out)
    if result.gate is not None:
        for issue in result.gate.violations:
            print(f"    gate violation: {_issue(issue)}", file=out)
        for issue in result.gate.warnings:
            print(f"    gate warning: {_issue(issue)}", file=out)
