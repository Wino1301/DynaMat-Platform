"""
Backfill the samples each stored quality measurement was computed from.

Since 2026-12-28 every measurement the SHPB metrics compute from signal
samples states them, as a half-open range on the index space its metric
declares (``dyn:hasIndexSpace``: the raw record or the aligned segment)::

    [ a dqv:QualityMeasurement ;
        dqv:computedOn dyn:DYNML_SS316_0040_SHPBTest ;
        dqv:isMeasurementOf dyn:Metric_E_bal ;
        dqv:value "1.125671"^^xsd:double ;
        dyn:hasEndIndex 19002 ;
        dyn:hasStartIndex 4802 ]

This tool adds the two indices to the measurements of the records written
before.  Each record is replayed as stored (the raw CSV, the windows and
shifts it applied, the bar wave speed it used; no detection, no search)
through the pipeline's calculation and its metrics
(:func:`dynamat.mechanical.shpb.pipeline.evaluate_metrics`, which sets each
metric's range).  A measurement gets its indices only when the replay
reproduces its stored value (relative difference at most 2e-6; the record
keeps 7 significant digits): the stored value was then computed from those
samples.  A measurement whose value does not reproduce is left as it is
and counted, by metric, in the report: other code or other inputs made it,
and which samples they read is not known.

Nothing else of the record changes: no new stamps, no new measurement (an
elastic record does not gain the SNR_trs it never had), and an older
measurement keeps its ``dyn:windowSpec``.  The write is surgical: the two
lines go into the measurement's block in rdflib's predicate order
(:mod:`dynamat.ontology.turtle_text`), and the result must parse to the
stored graph plus exactly the new triples.  A measurement that already
states its indices is left alone, so the tool can run again (after a
re-analysis, or after the metrics change).

Only the records of ``<root>/<folder>/*.ttl`` are read: an archived
analysis under ``<folder>/analyses/`` keeps what it was saved with.  The
processed files are not written.

Dry run by default (nothing is written); ``--apply`` writes the records.

Usage
-----
    python tools/migrations/backfill_measurement_windows.py                  # dry run, every tree
    python tools/migrations/backfill_measurement_windows.py --report out.json
    python tools/migrations/backfill_measurement_windows.py --dir <tests root> --apply
    python tools/migrations/backfill_measurement_windows.py --skip DYNML_SS316_0028_SHPBTest

Ontology Terms
--------------
- ``dyn:hasStartIndex`` / ``dyn:hasEndIndex`` -- the indices added (on a
  ``dqv:QualityMeasurement``)
- ``dyn:hasIndexSpace`` -- the array they count on, declared by the metric
- ``dyn:hasScienceTrustCard`` / ``dqv:hasQualityMeasurement`` /
  ``dqv:isMeasurementOf`` / ``dqv:value`` -- the measurements read
- ``dyn:hasPulseSpeed`` -- the wave speed of the stored analysis (the
  catalog's where a record has none)
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
for _path in (str(_SRC), str(Path(__file__).resolve().parent)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from rdflib import Graph, Literal, Namespace, URIRef  # noqa: E402
from rdflib.compare import isomorphic  # noqa: E402

from backfill_echo_speed import default_roots, record_files  # noqa: E402
from backfill_striker_velocity import _replay  # noqa: E402
from dynamat.ontology import turtle_text  # noqa: E402

logger = logging.getLogger("backfill_measurement_windows")

DYN = Namespace("https://dynamat.utep.edu/ontology#")
DQV = Namespace("http://www.w3.org/ns/dqv#")

#: A stored value and the replay's agree within this relative difference
#: (the record keeps 7 significant digits) ...
_REL_TOL = 2e-6
#: ... or within this absolute one, for a value of zero.
_ABS_TOL = 1e-12


@dataclass
class RecordPlan:
    """What the backfill does to one test record."""

    path: str
    root: str
    test: str | None = None
    status: str = "skip"            # add | present | skip | error
    reason: str = ""
    added: int = 0                  # measurements given their indices
    present: int = 0                # measurements that already state them
    no_signal: int = 0              # measurements of a metric computed from no signal
    differ: list[str] = field(default_factory=list)      # value not reproduced
    not_computed: list[str] = field(default_factory=list)  # the replay skipped the metric
    text: str = field(default="", repr=False)


def _metric_name(uri) -> str:
    return str(uri).rsplit("#Metric_", 1)[-1]


def agrees(stored: float, value: float) -> bool:
    """Whether a stored value is the replay's, to the digits a record keeps."""
    if math.isnan(stored) or math.isnan(value):
        return False
    return abs(stored - value) <= max(_ABS_TOL, _REL_TOL * max(abs(stored), abs(value)))


def _blocks(text: str, card: URIRef) -> dict[str, turtle_text.Frame]:
    """The ``[ ... ]`` block of each measurement on *card*, by metric name."""
    prefixes = turtle_text.prefix_map(text)
    own = [frame for frame in turtle_text.statements(text)
           if frame.subject is not None and turtle_text.resolve(frame.subject, prefixes) == str(card)]
    if len(own) != 1:
        raise ValueError(f"{len(own)} statements of the card")
    blocks: dict[str, turtle_text.Frame] = {}
    for token, block in own[0].brackets:
        if turtle_text.resolve(token.text, prefixes) != str(DQV.hasQualityMeasurement):
            continue
        metric = next((
            turtle_text.resolve(text[spans[0][0]:spans[0][1]], prefixes)
            for tok, spans in zip(block.predicates, block.objects)
            if turtle_text.resolve(tok.text, prefixes) == str(DQV.isMeasurementOf) and spans
        ), None)
        if metric is None:
            raise ValueError("a measurement block names no metric")
        name = _metric_name(metric)
        if name in blocks:
            raise ValueError(f"two measurements of {name}")
        blocks[name] = block
    return blocks


def insert_windows(text: str, card: URIRef, windows: dict[str, tuple[int, int]]) -> str:
    """
    *text* with ``dyn:hasStartIndex`` / ``dyn:hasEndIndex`` in the block of each measurement of *windows*.

    Raises
    ------
    ValueError
        When the card's layout is not handled (one statement of the card,
        one block per metric), or the result does not parse to the stored
        graph plus the new triples and nothing else.
    """
    blocks = _blocks(text, card)
    spelling = turtle_text.Spelling(text)
    prefixes = dict(spelling.prefixes)
    nl = turtle_text.file_newline(text)
    edits = []
    for name, (start, end) in windows.items():
        if name not in blocks:
            raise ValueError(f"no block for {name}")
        edits += turtle_text.predicate_edits(text, blocks[name], [
            (DYN.hasStartIndex, f"{spelling.iri(DYN.hasStartIndex)} {int(start)}"),
            (DYN.hasEndIndex, f"{spelling.iri(DYN.hasEndIndex)} {int(end)}"),
        ], prefixes, nl)
    edits += turtle_text.prefix_edits(text, spelling, nl)
    new_text = turtle_text.apply_edits(text, edits)

    stored = Graph().parse(data=text, format="turtle")
    expected = Graph()
    for triple in stored:
        expected.add(triple)
    for measurement in stored.objects(card, DQV.hasQualityMeasurement):
        window = windows.get(_metric_name(stored.value(measurement, DQV.isMeasurementOf)))
        if window is not None:
            expected.add((measurement, DYN.hasStartIndex, Literal(int(window[0]))))
            expected.add((measurement, DYN.hasEndIndex, Literal(int(window[1]))))
    if not isomorphic(Graph().parse(data=new_text, format="turtle"), expected):
        raise ValueError("the edited text does not parse to the record plus the indices")
    return new_text


def plan_record(root: Path, path: Path, om, specimen_loader, skip: frozenset[str] = frozenset()) -> RecordPlan:
    """What the backfill would write to one record (nothing is written here)."""
    from dynamat.mechanical.shpb.pipeline import evaluate_metrics

    plan = RecordPlan(path=str(path), root=str(root))
    text = path.read_bytes().decode("utf-8")
    graph = Graph().parse(data=text, format="turtle")
    test = next(graph.subjects(DYN.hasScienceTrustCard, None), None)
    if test is None:
        plan.reason = "no trust card"
        return plan
    plan.test = str(test).rsplit("#", 1)[-1]
    if plan.test in skip:
        plan.reason = "--skip"
        return plan
    card = graph.value(test, DYN.hasScienceTrustCard)
    stored = {}
    for measurement in graph.objects(card, DQV.hasQualityMeasurement):
        name = _metric_name(graph.value(measurement, DQV.isMeasurementOf))
        present = graph.value(measurement, DYN.hasStartIndex) is not None
        stored[name] = (float(graph.value(measurement, DQV.value)), present)
    plan.present = sum(present for _, present in stored.values())
    if stored and plan.present == len(stored):
        plan.status, plan.reason = "present", "every measurement states its indices"
        return plan

    try:
        result = evaluate_metrics(_replay(path, graph, test, om, specimen_loader), om)
    except Exception as exc:  # a record that does not replay is reported, not fixed here
        plan.status, plan.reason = "error", f"replay: {exc}"
        return plan

    windows: dict[str, tuple[int, int]] = {}
    for name, (value, present) in stored.items():
        metric = result.metrics.get(name)
        if present:
            continue
        if metric is None or metric.skipped:
            plan.not_computed.append(name)
        elif metric.window is None:
            plan.no_signal += 1
        elif not agrees(value, metric.value):
            plan.differ.append(name)
        else:
            windows[name] = metric.window
    if not windows:
        if plan.present:
            plan.status, plan.reason = "present", "nothing more reproduces"
        else:
            plan.reason = "no measurement reproduces"
        return plan
    try:
        plan.text = insert_windows(text, card, windows)
    except ValueError as exc:
        plan.status, plan.reason = "error", f"text: {exc}"
        return plan
    plan.status, plan.added = "add", len(windows)
    return plan


def apply(plans: list[RecordPlan]) -> int:
    """Write every planned record; returns the count."""
    n = 0
    for plan in plans:
        if plan.status == "add":
            Path(plan.path).write_bytes(plan.text.encode("utf-8"))
            n += 1
    return n


def print_report(plans: list[RecordPlan], applied: int | None) -> None:
    """Per root: the records by status, the indices added, and the values that did not reproduce."""
    for root in sorted({p.root for p in plans}):
        group = [p for p in plans if p.root == root]
        status = Counter(p.status for p in group)
        print(f"\n{root}: {len(group)} records  " + "  ".join(f"{k} {v}" for k, v in sorted(status.items())))
        print(f"  measurements given indices: {sum(p.added for p in group)}"
              f"   already stating them: {sum(p.present for p in group)}"
              f"   of no signal: {sum(p.no_signal for p in group)}")
        differ = Counter(name for p in group for name in p.differ)
        if differ:
            print("  value not reproduced (left without indices), by metric:")
            print("    " + ", ".join(f"{name} {n}" for name, n in differ.most_common()))
        not_computed = Counter(name for p in group for name in p.not_computed)
        if not_computed:
            print("  stored but skipped by the replay: " + ", ".join(f"{n} {c}" for n, c in not_computed.most_common()))
        reasons = Counter(p.reason for p in group if p.status in ("skip", "error"))
        for reason, n in reasons.most_common():
            print(f"  {n:4d}  {reason}")
        partial = [p for p in group if p.status == "add" and p.differ]
        for p in sorted(partial, key=lambda p: -len(p.differ))[:15]:
            print(f"    {p.test:34s} added {p.added:2d}  not reproduced {len(p.differ):2d}: {', '.join(p.differ)}")
    print("\nDry run: nothing written.  --apply writes the records marked 'add'." if applied is None
          else f"\nWrote {applied} records.")


def run(roots: list[Path], *, apply_changes: bool = False, report: Path | None = None,
        skip: frozenset[str] = frozenset()) -> list[RecordPlan]:
    """Plan every record under *roots*, print the report, write when *apply_changes*."""
    from dynamat.mechanical.shpb.io.specimen_loader import SpecimenLoader
    from dynamat.ontology import OntologyManager

    om = OntologyManager()
    specimen_loader = SpecimenLoader(om)
    plans = []
    for root, path in record_files(roots):
        try:
            plans.append(plan_record(root, path, om, specimen_loader, skip))
        except Exception as exc:  # an unreadable record is reported, the run goes on
            plans.append(RecordPlan(path=str(path), root=str(root), status="error", reason=f"read: {exc}"))
    applied = apply(plans) if apply_changes else None
    print_report(plans, applied)
    if report is not None:
        report.write_text(json.dumps([{k: v for k, v in asdict(p).items() if k != "text"} for p in plans],
                                     indent=1), encoding="utf-8")
    return plans


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--dir", dest="dirs", action="append", type=Path,
                        help="a tests root (repeatable; default: the elastic tests and both specimen roots)")
    parser.add_argument("--apply", action="store_true", help="write the records (default: dry run)")
    parser.add_argument("--report", type=Path, help="write the per-record plan as JSON")
    parser.add_argument("--skip", action="append", default=[], help="a test ID to leave out (repeatable)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    run(args.dirs or default_roots(), apply_changes=args.apply, report=args.report, skip=frozenset(args.skip))
    return 0


if __name__ == "__main__":
    sys.exit(main())
