"""
Backfill each analysed SHPB test's striker velocity from its incident pulse.

Since 2026-12-15 the SHPB writer states, in every analysed test's record,
the striker velocity its incident pulse gives, beside the gate's reading::

    dyn:DYNML_AL7075T6_0020_SHPBTest dyn:hasStrikerVelocity [
        a qudt:QuantityValue, dyn:DeterminedValue ;
        dc:source "Computed" ;
        qudt:numericValue "21.4"^^xsd:double ;
        ... ;
        prov:wasGeneratedBy dyn:DYNML_AL7075T6_0020_SHPBTest ] .

This tool adds that statement to the records written before.  Each record
is replayed as stored (the raw CSV, the windows and shifts it applied, the
bar wave speed it used; no detection, no search) through the pipeline's
own calculation, and the statement is the writer's own
(:func:`dynamat.mechanical.shpb.io.record_writer.add_striker_velocity`).
Nothing else of the record changes: no new stamps, no new files, and the
gate's reading stays as it is.

The write is surgical, as ``backfill_echo_speed.py``'s: the statement is
appended to the file's text (a missing prefix is added), and the result
must parse to the stored graph plus exactly the new triples.  A record
that already states its determined velocity is left alone.

The report sets the pulse's velocity beside the gate's, by system and
trap, and lists the records whose ratio is far from their group's median.
A record marked with a closed trap (``dyn:MomentumTrap_Full``) that was
shot with a gap comes out 1.5 times too high: correct its trap first, or
leave it out with ``--skip``.

Dry run by default (nothing is written); ``--apply`` writes the records.

Usage
-----
    python tools/migrations/backfill_striker_velocity.py                  # dry run, both trees
    python tools/migrations/backfill_striker_velocity.py --report out.json
    python tools/migrations/backfill_striker_velocity.py --skip ELASTIC_SHPB_20260411_0001 --apply
    python tools/migrations/backfill_striker_velocity.py --dir <tests root> ...

Ontology Terms
--------------
- ``dyn:hasStrikerVelocity`` -- the statement added (a ``dyn:DeterminedValue``)
- ``dyn:hasPulseSpeed`` -- the wave speed of the stored analysis (the
  catalog's where a record has none)
- ``dyn:hasMomentumTrap`` -- the closed trap takes a third of the pulse
- ``dyn:SHPBCompression`` -- the records backfilled
- ``prov:wasGeneratedBy`` / ``dc:source`` -- the value's test and ``"Computed"``
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
for _path in (str(_SRC), str(Path(__file__).resolve().parent)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from rdflib import Graph, Namespace, URIRef  # noqa: E402
from rdflib.namespace import RDF  # noqa: E402

from backfill_echo_speed import (  # noqa: E402
    append_statement, apply, default_roots, record_files,
)

DYN = Namespace("https://dynamat.utep.edu/ontology#")
PROV = Namespace("http://www.w3.org/ns/prov#")
QUDT = Namespace("http://qudt.org/schema/qudt/")

#: A pulse / gate ratio this far from its group's median is listed.
_RATIO_OFF = 0.15


@dataclass
class RecordPlan:
    """What the backfill does to one test record."""

    path: str
    root: str
    test: str | None = None
    status: str = "skip"            # add | present | skip | error
    reason: str = ""
    date: str | None = None
    striker: str | None = None
    trap: str | None = None
    gate: float | None = None
    velocity: float | None = None
    uncertainty: float | None = None
    statement: str = field(default="", repr=False)

    @property
    def ratio(self) -> float | None:
        """The pulse's velocity over the gate's."""
        return self.velocity / self.gate if self.velocity and self.gate else None


def _replay(path: Path, graph: Graph, test: URIRef, om, specimen_loader):
    """The record's analysis as stored, recalculated: the state the writer reads the pulse from."""
    from dynamat.mechanical.shpb import pipeline as P
    from dynamat.mechanical.shpb.io import TestTTLLoader, resolve_equipment
    from dynamat.mechanical.shpb.regenerate import use_recorded_wave_speed

    state = P.AnalysisState()
    if not TestTTLLoader(qudt_manager=om.qudt_manager, ontology_graph=om.graph).load(path, state):
        raise ValueError("the record did not load")
    if state.raw_df is None:
        raise ValueError("no raw CSV")
    specimen = graph.value(test, DYN.performedOn)
    state.is_elastic = specimen is None
    unit = next((graph.value(s, DYN.hasSeriesUnit) for s in graph.objects(test, DYN.hasDataSeries)
                 if str(s).endswith("_time")), None)
    state.raw_dt_ms = P.measure_raw_dt_ms(
        state.raw_df, P.resolve_raw_column(state.raw_df, "time", state.column_mapping),
        str(unit) if unit is not None else None)
    if specimen is not None:
        state.specimen_uri = str(specimen)
        state.specimen_data = P.load_specimen_data(state.specimen_uri, om)
        if not state.specimen_data:
            raise ValueError("the specimen's record was not found")
    state.equipment_properties = resolve_equipment(
        equipment_form_data=state.equipment_form_data, gauge_mapping=state.gauge_mapping,
        specimen_loader=specimen_loader)
    if state.equipment_properties is None:
        raise ValueError("the equipment did not resolve")
    use_recorded_wave_speed(state)
    pulses = ("incident", "transmitted") if state.is_elastic else P.SPECIMEN_PULSES
    state.pulse_windows.update(P.effective_windows(state, pulses))
    P.segment_pulses(state, pulses)
    P.apply_stored_shifts(state)
    P.calculate(state, om)
    return state


def plan_record(root: Path, path: Path, om, specimen_loader, skip: frozenset[str] = frozenset()) -> RecordPlan:
    """Read one record and decide what the backfill adds."""
    from dynamat.mechanical.shpb.io.record_writer import add_striker_velocity, measure_striker_velocity
    from dynamat.ontology.query.quantity_helpers import extract_numeric_value
    from dynamat.ontology.rules.rule_evaluator import record_values

    plan = RecordPlan(path=str(path), root=str(root))
    text = path.read_bytes().decode("utf-8")   # not read_text: the file keeps its line endings
    graph = Graph().parse(data=text, format="turtle")
    test = next(iter(graph.subjects(RDF.type, DYN.SHPBCompression)), None)
    if test is None:
        plan.reason = "no dyn:SHPBCompression"
        return plan
    plan.test = _short(test)
    reading = record_values(graph, test, om.graph)
    plan.gate = extract_numeric_value(reading.get(str(DYN.hasStrikerVelocity)))
    plan.date = str(graph.value(test, DYN.hasTestDate) or "")[:10]
    plan.striker = _short(graph.value(test, DYN.hasStrikerBar))
    plan.trap = _short(graph.value(test, DYN.hasMomentumTrap))
    for node in graph.objects(test, DYN.hasStrikerVelocity):
        if graph.value(node, PROV.wasGeneratedBy) == test:
            plan.status, plan.reason = "present", "already states its determined velocity"
            plan.velocity = float(graph.value(node, QUDT.numericValue))
            return plan
    if graph.value(test, DYN.hasIncidentDetectionParams) is None:
        plan.reason = "not analysed (setup record)"
        return plan
    if plan.test in skip:
        plan.reason = "left out (--skip)"
        return plan
    try:
        state = _replay(path, graph, test, om, specimen_loader)
        plan.velocity, plan.uncertainty = measure_striker_velocity(state)
    except Exception as exc:  # report every record; one failure never stops the pass
        plan.reason = f"{type(exc).__name__}: {exc}"
        return plan
    added = Graph()
    add_striker_velocity(added, test, state, ontology_manager=om, ns_manager=om.namespace_manager)
    try:
        plan.statement = append_statement(text, graph, added)
    except ValueError as exc:
        plan.status, plan.reason = "error", str(exc)
        return plan
    plan.status = "add"
    return plan


def _short(uri) -> str:
    return str(uri if uri is not None else "-").rsplit("#", 1)[-1]


def print_report(plans: list[RecordPlan], applied: int | None) -> None:
    """The plan per root and status, the records left out, and the pulse beside the gate."""
    counts: dict[tuple[str, str], int] = defaultdict(int)
    reasons: dict[str, list[str]] = defaultdict(list)
    groups: dict[tuple[str, str], list[RecordPlan]] = defaultdict(list)
    for plan in plans:
        counts[(Path(plan.root).name, plan.status)] += 1
        if plan.status in ("skip", "error"):
            reasons[plan.reason].append(Path(plan.path).stem)
        elif plan.ratio is not None:
            groups[(plan.striker, plan.trap)].append(plan)
    print("\nRecords")
    for (root, status), n in sorted(counts.items()):
        print(f"  {root:14s} {status:8s} {n:4d}")
    if reasons:
        print("\nNot added")
        for reason, names in sorted(reasons.items(), key=lambda item: -len(item[1])):
            print(f"  {len(names):4d}  {reason}  ({', '.join(names[:4])}{', ...' if len(names) > 4 else ''})")
    print("\nPulse / gate velocity")
    for (striker, trap), members in sorted(groups.items()):
        ratios = [p.ratio for p in members]
        middle = statistics.median(ratios)
        print(f"  {striker:34s} {trap:26s} N {len(members):4d}  median {middle:.3f}  "
              f"{min(ratios):.3f} - {max(ratios):.3f}")
        for p in sorted(members, key=lambda p: p.ratio):
            if abs(p.ratio / middle - 1) > _RATIO_OFF:
                print(f"      {p.test:34s} {p.date}  gate {p.gate:6.2f}  pulse {p.velocity:6.2f}  ratio {p.ratio:.3f}")
    print("\nDry run: nothing written.  --apply writes the records above marked 'add'." if applied is None
          else f"\nWrote {applied} records.")


def run(roots: list[Path], *, apply_changes: bool = False, report: Path | None = None,
        skip: frozenset[str] = frozenset()) -> list[RecordPlan]:
    """Plan (and with *apply_changes* write) every record under *roots*; print the report."""
    from dynamat.mechanical.shpb.io.specimen_loader import SpecimenLoader
    from dynamat.services.specimens import _ontology_manager

    om = _ontology_manager(None)
    specimen_loader = SpecimenLoader(om)
    plans = []
    for root, path in record_files(roots):
        try:
            plans.append(plan_record(root, path, om, specimen_loader, skip))
        except Exception as exc:  # an unreadable file is reported, the pass goes on
            plans.append(RecordPlan(path=str(path), root=str(root), status="error",
                                    reason=f"{type(exc).__name__}: {exc}"))
    applied = apply(plans) if apply_changes else None
    print_report(plans, applied)
    if report is not None:
        rows = [{k: v for k, v in asdict(p).items() if k != "statement"} | {"ratio": p.ratio} for p in plans]
        report.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(f"Report: {report}")
    return plans


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0].strip(),
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="write the records (default: dry run)")
    parser.add_argument("--dir", dest="dirs", type=Path, action="append", default=[],
                        help="a tests root (<root>/<folder>/*.ttl); default: the elastic and both specimen roots")
    parser.add_argument("--skip", action="append", default=[], help="a test to leave out (its ID; repeatable)")
    parser.add_argument("--report", type=Path, help="write the plan as JSON")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(name)s: %(message)s")
    run(args.dirs or default_roots(), apply_changes=args.apply, report=args.report, skip=frozenset(args.skip))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
