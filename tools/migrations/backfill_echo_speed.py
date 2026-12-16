"""
Backfill each stored SHPB test's transmission-bar echo speed (``dyn:hasEchoSpeed``).

Since 2026-12-10 the SHPB writer states, in every analysed test's record,
the wave speed of its transmission bar from the bar's free-end echo::

    dyn:TransmissionBar_SC350_6ft_0375in dyn:hasEchoSpeed [
        a qudt:QuantityValue, dyn:DeterminedValue ;
        dc:source "Computed" ;
        qudt:numericValue "4921.2"^^xsd:double ;
        qudt:standardUncertainty "1.348"^^xsd:double ;
        ... ;
        prov:wasGeneratedBy dyn:DYNML_AL7075T6_0020_SHPBTest ] .

This tool adds that statement to the records written before.  Each echo
is measured by the writer's own code
(:func:`dynamat.mechanical.shpb.io.record_writer.measure_test_echo`) on
the record as the analysis wizard loads it
(:class:`~dynamat.mechanical.shpb.io.TestTTLLoader`: the raw CSV, the
stored transmitted window, the resolved bars), with the sampling
interval measured from the raw time column as an analysis does
(:func:`~dynamat.mechanical.shpb.pipeline.measure_raw_dt_ms`).  Nothing
else of the record changes: no re-analysis, no new stamps, and a stored
``dyn:hasMeasuredWaveSpeed`` stays where it is.  A record on a bar whose
catalog entry says its echo is unusable (``dyn:isEchoUnusable``) is left
alone, as the writer leaves it.

The write is surgical: the statement, rendered by
:func:`dynamat.gui.parsers.rdf_core.save_graph` under the file's own
prefixes (a missing one is added), is appended to the file's text, and the result must parse to
the stored graph plus exactly the new triples before it is written (a
whole re-serialization reorders the blank nodes of most records).  A
record that already states its echo speed is left alone.

Then a **consensus preview**, read-only: what the next consensus run
would write from the stored and backfilled values (the median and the
scaled MAD; a target written to the open root reads the open trees
only), beside the value stored now, for each transmission bar's
``dyn:hasEchoSpeed``, each bar material's ``dyn:hasWaveSpeed``, and
every pulse shaper's ``dyn:hasRiseTime`` (per incident bar).

Dry run by default (nothing is written); ``--apply`` writes the records.
``--bar`` limits the pass to the records of the transmission bars named
(the C350 system first, 2026-12-10: the ST4140 / DCS bars' echo scatters
by session and waits for its own analysis).
The consensus is never written here: it runs on the next saved test, or
through :class:`~dynamat.ontology.consensus.ConsensusRunner`.

Usage
-----
    python tools/migrations/backfill_echo_speed.py                  # dry run, both trees
    python tools/migrations/backfill_echo_speed.py --report out.json
    python tools/migrations/backfill_echo_speed.py --apply
    python tools/migrations/backfill_echo_speed.py --bar dyn:TransmissionBar_SC350_6ft_0375in --apply
    python tools/migrations/backfill_echo_speed.py --dir <tests root> ...

Ontology Terms
--------------
- ``dyn:hasEchoSpeed`` -- the statement added (on the transmission bar)
- ``dyn:hasTransmissionBar`` -- the bar it is stated on
- ``dyn:isEchoUnusable`` -- a bar the backfill skips
- ``dyn:SHPBCompression`` -- the records backfilled
- ``prov:wasGeneratedBy`` / ``dc:source`` -- the value's test and ``"Computed"``
- ``dyn:hasWaveSpeed`` / ``dyn:hasRiseTime`` -- previewed consensus targets
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rdflib import Graph, Literal, Namespace, URIRef  # noqa: E402
from rdflib.compare import isomorphic  # noqa: E402
from rdflib.namespace import RDF  # noqa: E402

from dynamat.config import config  # noqa: E402
from dynamat.ontology.consensus import is_echo_unusable  # noqa: E402
from dynamat.ontology.turtle_text import (  # noqa: E402
    Spelling, apply_edits, file_newline, prefix_edits, prefix_map,
)

logger = logging.getLogger("backfill_echo_speed")

DYN = Namespace("https://dynamat.utep.edu/ontology#")
PROV = Namespace("http://www.w3.org/ns/prov#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
DC = Namespace("http://purl.org/dc/terms/")

#: A stored sampling interval this far from the raw time column's is reported.
_DT_MISMATCH = 1e-3


@dataclass
class RecordPlan:
    """What the backfill does to one test record."""

    path: str
    root: str
    test: str | None = None
    bar: str | None = None
    status: str = "skip"            # add | present | skip | error
    reason: str = ""
    speed: float | None = None
    uncertainty: float | None = None
    correlation: float | None = None
    lag_us: float | None = None
    dt_stored_us: float | None = None
    dt_measured_us: float | None = None
    excluded: bool = False
    shaper: str | None = None
    incident_bar: str | None = None
    statement: str = field(default="", repr=False)


def default_roots() -> list[Path]:
    """The elastic tests and both specimen roots."""
    return [config.ELASTIC_DIR, *config.specimen_roots()]


def record_files(roots: list[Path]) -> list[tuple[Path, Path]]:
    """``(root, path)`` of every test record under *roots* (``<root>/<folder>/*.ttl`` naming a test)."""
    out = []
    for root in roots:
        if not Path(root).exists():
            continue
        for path in sorted(Path(root).glob("*/*.ttl")):
            if path.name.endswith("_specimen.ttl"):
                continue
            out.append((Path(root), path))
    return out


def _measure(path: Path, graph: Graph, test: URIRef, om, specimen_loader) -> tuple:
    """``(echo, stored dt us, measured dt us)`` of one record, through the writer's own measurement."""
    from dynamat.mechanical.shpb.io import TestTTLLoader, resolve_equipment
    from dynamat.mechanical.shpb.io.record_writer import measure_test_echo
    from dynamat.mechanical.shpb.pipeline import AnalysisState, measure_raw_dt_ms, resolve_raw_column

    state = AnalysisState()
    if not TestTTLLoader(qudt_manager=getattr(om, "qudt_manager", None), ontology_graph=om.graph).load(path, state):
        raise ValueError("the record did not load")
    if state.raw_df is None:
        raise ValueError("no raw CSV")
    stored = state.sampling_interval
    time_column = resolve_raw_column(state.raw_df, "time", state.column_mapping)
    unit = None
    for series in graph.objects(test, DYN.hasDataSeries):
        if str(series).endswith("_time"):
            unit = graph.value(series, DYN.hasSeriesUnit)
            break
    measured_ms = measure_raw_dt_ms(state.raw_df, time_column, str(unit) if unit is not None else None)
    if measured_ms:
        state.sampling_interval = measured_ms * 1e3
    state.equipment_properties = resolve_equipment(
        equipment_form_data=state.equipment_form_data, gauge_mapping=state.gauge_mapping,
        specimen_loader=specimen_loader)
    if state.equipment_properties is None:
        raise ValueError("the equipment did not resolve")
    return measure_test_echo(state), stored, state.sampling_interval


def echo_statement(bar: URIRef, test: URIRef, echo, has_length_unc: bool, om) -> Graph:
    """The triples of ``<bar> dyn:hasEchoSpeed [ ... ]``, as the writer would make them."""
    from dynamat.gui.parsers import rdf_core
    from dynamat.ontology.types import COMPUTED_SOURCE

    qv = {'value': echo.speed, 'unit': 'unit:M-PER-SEC', 'quantity_kind': 'qkdv:Velocity',
          'source': COMPUTED_SOURCE, 'activity': str(test)}
    if has_length_unc:
        qv['uncertainty'] = echo.uncertainty
    statement = Graph()
    node = rdf_core.create_quantity_value(statement, qv, property_uri=str(DYN.hasEchoSpeed),
                                          ontology_graph=om.graph, ns_manager=om.namespace_manager)
    statement.add((bar, DYN.hasEchoSpeed, node))
    return statement


def append_statement(text: str, graph: Graph, statement: Graph) -> str:
    """
    *text* with *statement* appended as its last statement.

    Rendered by the writers' serializer under the file's own prefixes (a
    missing one is added to its prefix block), in the file's line endings.

    Raises
    ------
    ValueError
        When the result does not parse to the stored *graph* (of *text*)
        plus *statement*'s triples and nothing else.
    """
    from dynamat.gui.parsers import rdf_core

    newline = file_newline(text)
    spelling = Spelling(text)
    for triple in statement:
        for term in triple:
            iri = term.datatype if isinstance(term, Literal) else term
            if isinstance(iri, URIRef):
                spelling.iri(iri)
    text = apply_edits(text, prefix_edits(text, spelling, newline))
    block = Graph(bind_namespaces="none")
    for label, iri in prefix_map(text).items():
        block.bind(label, iri, override=True, replace=True)
    for triple in statement:
        block.add(triple)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "block.ttl"
        rdf_core.save_graph(block, out)
        rendered = out.read_text(encoding="utf-8")
        added = Graph().parse(out, format="turtle")          # as serialized: the writers round a computed value
    body = "\n".join(line for line in rendered.splitlines() if not line.startswith("@prefix")).strip("\n")
    tail = text[len(text.rstrip("\r\n")):] or newline
    new_text = text.rstrip("\r\n") + newline * 2 + body.replace("\n", newline) + tail

    expected = Graph()
    for triple in (*graph, *added):
        expected.add(triple)
    if not isomorphic(Graph().parse(data=new_text, format="turtle"), expected):
        raise ValueError("the spliced text does not parse to the record plus the statement")
    return new_text


def bar_uri(text: str) -> str:
    """A ``--bar`` argument as an IRI: ``dyn:<name>``, a bare ``<name>`` or a full IRI."""
    if text.startswith(("http://", "https://")):
        return text
    return str(DYN[text.split(":", 1)[1] if text.startswith("dyn:") else text])


def plan_record(root: Path, path: Path, om, specimen_loader, bars: set[str] | None = None) -> RecordPlan:
    """Read one record and decide what the backfill adds (only on *bars*, when given)."""
    plan = RecordPlan(path=str(path), root=str(root))
    text = path.read_bytes().decode("utf-8")   # not read_text: it turns CRLF into LF, and the file keeps its endings
    graph = Graph()
    graph.parse(data=text, format="turtle")
    test = next(iter(graph.subjects(RDF.type, DYN.SHPBCompression)), None)
    if test is None:
        plan.reason = "no dyn:SHPBCompression"
        return plan
    plan.test = str(test)
    bar = graph.value(test, DYN.hasTransmissionBar)
    shaper, incident = graph.value(test, DYN.hasPulseShaper), graph.value(test, DYN.hasIncidentBar)
    plan.shaper = str(shaper) if shaper is not None else None
    plan.incident_bar = str(incident) if incident is not None else None
    plan.excluded = bool(graph.value(test, DYN.isExcludedFromEchoSpeedConsensus))
    if bar is None:
        plan.reason = "no transmission bar"
        return plan
    plan.bar = str(bar)
    if bars and plan.bar not in bars:
        plan.reason = "another transmission bar (--bar)"
        return plan
    if is_echo_unusable(om.graph, bar):
        plan.reason = "the bar's echo is unusable (catalog)"
        return plan
    for node in graph.objects(bar, DYN.hasEchoSpeed):
        if graph.value(node, PROV.wasGeneratedBy) == test:
            plan.status, plan.reason = "present", "already states its echo speed"
            value = graph.value(node, QUDT.numericValue)
            plan.speed = float(value) if value is not None else None
            return plan
    if graph.value(test, DYN.hasTransmittedDetectionParams) is None:
        plan.reason = "not analysed (setup record)"
        return plan
    try:
        echo, stored_dt, measured_dt = _measure(path, graph, test, om, specimen_loader)
    except Exception as exc:  # report every record; one failure never stops the pass
        plan.reason = f"{type(exc).__name__}: {exc}"
        return plan
    plan.dt_stored_us, plan.dt_measured_us = stored_dt, measured_dt
    plan.speed, plan.uncertainty = echo.speed, echo.uncertainty
    plan.correlation, plan.lag_us = echo.correlation, echo.lag * 1e6
    length_unc = om.graph.value(om.graph.value(bar, DYN.hasOriginalLength), QUDT.standardUncertainty)
    try:
        plan.statement = append_statement(text, graph, echo_statement(bar, test, echo, length_unc is not None, om))
    except ValueError as exc:
        plan.status, plan.reason = "error", str(exc)
        return plan
    plan.status = "add"
    return plan


def apply(plans: list[RecordPlan]) -> int:
    """Write every planned record; returns the count."""
    n = 0
    for plan in plans:
        if plan.status == "add":
            Path(plan.path).write_bytes(plan.statement.encode("utf-8"))
            n += 1
    return n


def _median_mad(values: list[float]) -> tuple[float, float, float] | None:
    """``(median, scaled MAD (the median's SE when the MAD is 0), SE)`` via the consensus aggregator."""
    from dynamat.ontology.consensus.aggregation import median_consensus

    result = median_consensus([(v, str(i)) for i, v in enumerate(values)], min_tests=config.MIN_CONSENSUS_TESTS)
    return None if result is None else (result.value, result.uncertainty, result.standard_error)


def _stored_consensus(om, subject: str, prop: str, bar_system: str | None = None) -> tuple | None:
    """``(value, uncertainty)`` of *subject*'s stored Consensus value of *prop* (of one bar system)."""
    g = om.graph
    for node in g.objects(URIRef(subject), DYN[prop]):
        if str(g.value(node, DC.source)) != "Consensus":
            continue
        tag = g.value(node, DYN.forIncidentBar)
        if bar_system is not None and str(tag) != bar_system:
            continue
        value, unc = g.value(node, QUDT.numericValue), g.value(node, QUDT.standardUncertainty)
        return (float(value), float(unc) if unc is not None else None)
    return None


def consensus_preview(plans: list[RecordPlan], om) -> list[dict]:
    """What the next consensus run would write, beside what is stored (read-only)."""
    from dynamat.ontology.consensus import ConsensusRunner

    open_roots = {str(config.ELASTIC_DIR), str(config.specimen_roots()[0])}
    by_bar: dict[str, list[float]] = defaultdict(list)
    for plan in plans:
        if plan.status in ("add", "present") and plan.speed is not None and not plan.excluded \
                and plan.root in open_roots:
            by_bar[plan.bar].append(plan.speed)
    rows = []
    by_material: dict[str, list[float]] = defaultdict(list)
    for bar, values in sorted(by_bar.items()):
        material = om.graph.value(URIRef(bar), DYN.hasMaterial)
        if material is not None:
            by_material[str(material)].extend(values)
        rows.append(dict(target=bar, property="hasEchoSpeed", n=len(values),
                         new=_median_mad(values), stored=_stored_consensus(om, bar, "hasEchoSpeed")))
    for material, values in sorted(by_material.items()):
        rows.append(dict(target=material, property="hasWaveSpeed", n=len(values),
                         new=_median_mad(values), stored=_stored_consensus(om, material, "hasWaveSpeed")))
    runner = ConsensusRunner(om)
    shapers = sorted({(p.shaper, p.incident_bar) for p in plans if p.shaper})
    for shaper, incident in shapers:
        values = [m.value for m in runner._collect_measurements(shaper, "hasRiseTime", incident)]
        rows.append(dict(target=shaper, property="hasRiseTime", bar_system=incident, n=len(values),
                         new=_median_mad(values), stored=_stored_consensus(om, shaper, "hasRiseTime", incident),
                         mean_sd=(statistics.mean(values), statistics.stdev(values)) if len(values) >= 2 else None))
    return rows


def _short(uri: str | None) -> str:
    return (uri or "-").rsplit("#", 1)[-1]


def print_report(plans: list[RecordPlan], preview: list[dict], applied: int | None) -> None:
    """The plan per root and status, the skipped records' reasons, and the consensus preview."""
    print("\nRecords")
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for plan in plans:
        counts[(Path(plan.root).name, plan.status)] += 1
    for (root, status), n in sorted(counts.items()):
        print(f"  {root:14s} {status:8s} {n:4d}")
    reasons: dict[str, list[str]] = defaultdict(list)
    for plan in plans:
        if plan.status in ("skip", "error"):
            reasons[plan.reason].append(Path(plan.path).stem)
    if reasons:
        print("\nNot added")
        for reason, names in sorted(reasons.items(), key=lambda item: -len(item[1])):
            print(f"  {len(names):4d}  {reason}" + (f"  ({', '.join(names[:4])}{', ...' if len(names) > 4 else ''})"))
    added = [p for p in plans if p.status == "add"]
    if added:
        corr = [p.correlation for p in added]
        dt_off = [p for p in added if p.dt_stored_us and abs(p.dt_measured_us / p.dt_stored_us - 1) > _DT_MISMATCH]
        print(f"\nEchoes added: {len(added)}; correlation {min(corr):.3f}-{max(corr):.3f}; "
              f"{len(dt_off)} with a stored sampling interval off the raw time column by > {_DT_MISMATCH:.1%}")
        by_bar: dict[str, list[float]] = defaultdict(list)
        for p in added:
            by_bar[p.bar].append(p.speed)
        for bar, values in sorted(by_bar.items()):
            print(f"  {_short(bar):36s} N {len(values):4d}  {min(values):7.1f} - {max(values):7.1f} m/s")
    print("\nConsensus preview (not written): median +- scaled MAD [SE of the median]; stored now")
    for row in preview:
        new = row["new"]
        new_text = f"{new[0]:9.2f} +- {new[1]:6.2f} [{new[2]:.2f}]" if new else "   (too few tests)"
        stored = row["stored"]
        stored_text = (f"{stored[0]:9.2f} +- {stored[1]:.2f}" if stored and stored[1] is not None
                       else f"{stored[0]:9.2f}" if stored else "none")
        extra = f"  mean {row['mean_sd'][0]:.2f} sd {row['mean_sd'][1]:.2f}" if row.get("mean_sd") else ""
        where = f" @{_short(row.get('bar_system'))}" if row.get("bar_system") else ""
        print(f"  {row['property']:12s} {_short(row['target']) + where:62s} N {row['n']:4d}  {new_text}   "
              f"stored {stored_text}{extra}")
    if applied is None:
        print("\nDry run: nothing written.  --apply writes the records above marked 'add'.")
    else:
        print(f"\nWrote {applied} records.")


def run(roots: list[Path], *, apply_changes: bool = False, report: Path | None = None,
        bars: set[str] | None = None) -> list[RecordPlan]:
    """Plan (and with *apply_changes* write) every record under *roots* (on *bars*, when given); print the report."""
    from dynamat.mechanical.shpb.io.specimen_loader import SpecimenLoader
    from dynamat.services.specimens import _ontology_manager

    om = _ontology_manager(None)
    specimen_loader = SpecimenLoader(om)
    plans = []
    for root, path in record_files(roots):
        try:
            plans.append(plan_record(root, path, om, specimen_loader, bars))
        except Exception as exc:  # an unreadable file is reported, the pass goes on
            plans.append(RecordPlan(path=str(path), root=str(root), status="error",
                                    reason=f"{type(exc).__name__}: {exc}"))
    preview = consensus_preview(plans, om)
    applied = apply(plans) if apply_changes else None
    print_report(plans, preview, applied)
    if report is not None:
        rows = [{k: v for k, v in asdict(p).items() if k != "statement"} for p in plans]
        report.write_text(json.dumps({"records": rows, "consensus_preview": preview}, indent=1, default=str),
                          encoding="utf-8")
        print(f"Report: {report}")
    return plans


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0].strip(),
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="write the records (default: dry run)")
    parser.add_argument("--dir", dest="dirs", type=Path, action="append", default=[],
                        help="a tests root (<root>/<folder>/*.ttl); default: the elastic and both specimen roots")
    parser.add_argument("--report", type=Path, help="write the plan and the preview as JSON")
    parser.add_argument("--bar", dest="bars", action="append", default=[],
                        help="only the records on this transmission bar (dyn:<name> or IRI; repeatable)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    run(args.dirs or default_roots(), apply_changes=args.apply, report=args.report,
        bars={bar_uri(b) for b in args.bars} or None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
