"""The recorded shots, read from the test records for shot planning.

Role
----
:class:`LaunchHistory` walks the elastic and specimen trees and returns one
:class:`~.launch.LaunchShot` per test with a launch pressure and an
analysed incident pulse (:meth:`LaunchHistory.family`), or the tests of
some specimens (:meth:`LaunchHistory.tests`).  Test records and processed signals are read once
and again only when they changed.

Ontology Terms
--------------
- ``dyn:SHPBCompression`` — the tests read
- ``dyn:hasStrikerBar``, ``dyn:hasIncidentBar``, ``dyn:hasPulseShaper``,
  ``dyn:hasMomentumTrap`` — what the shot was fired with
- ``dyn:hasStrikerLaunchPressure``, ``dyn:hasMomentumTrapTailoredDistance``
  — ``qudt:QuantityValue``, converted from its own ``qudt:unit``
- ``dyn:hasTestDate`` — orders the shots
- ``dyn:performedOn`` — the specimen of a test
- ``dyn:hasAlignmentParams`` / ``dyn:hasResponseEndIndex`` — the
  operator's end of a test's response (:attr:`RecordedTest.response_end`),
  read from the record beside its processed file

Related Modules
---------------
- :mod:`dynamat.ontology.consensus.measured_tests` — the record reader,
  shared with the consensus.
- :mod:`dynamat.mechanical.shpb.core.incident_pulse` — the plateau, rise and
  fall of each signal, and the velocity the plateau gives.
- :mod:`.launch` — learns from the shots.
- :mod:`dynamat.mechanical.shpb.io.response_end` — reads the response end.

Notes
-----
A test without an analysed pulse (a setup record, or a data tree whose
processed files were not regenerated after a sync) gives no shot.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import RDF

from dynamat.mechanical.shpb.core.incident_pulse import (
    IncidentPulse, measure_incident_pulse, striker_velocity, trap_share,
)
from dynamat.mechanical.shpb.io.response_end import response_end_for_processed, test_ttl_of_processed
from dynamat.ontology.consensus.measured_tests import MeasuredTestIndex
from dynamat.ontology.core.namespace_manager import NamespaceManager
from dynamat.ontology.payload_checksum import check_saved_file

from .catalog import Family, MissingCatalogValue, bar_family, read_bar, read_si
from .launch import LaunchShot

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager

logger = logging.getLogger(__name__)

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")

_LAUNCH_PREDICATES = frozenset({
    DYN.hasStrikerBar, DYN.hasIncidentBar, DYN.hasPulseShaper,
    DYN.hasMomentumTrap, DYN.hasMomentumTrapTailoredDistance,
    DYN.hasStrikerLaunchPressure, DYN.hasTestDate, DYN.performedOn,
    QUDT.numericValue, QUDT.unit,
})

_TIME_COLUMN, _INCIDENT_COLUMN = "time_windowed", "incident_windowed"
#: Unit the record writer stores ``time_windowed`` in.
_TIME_UNIT = "unit:MilliSEC"


@dataclass(frozen=True)
class RecordedTest:
    """One analysed specimen test, as it was fired.

    Attributes
    ----------
    test_id : str
        Local name of the test.
    date : str
        ISO test date, ``""`` when the record has none.
    specimen : str
        Specimen URI.
    bar, striker : str
        Incident bar and striker URIs.
    shaper, trap : str or None
        Pulse shaper and momentum trap URIs.
    pressure : float or None
        Launch pressure, Pa.
    processed : pathlib.Path
        Its processed signals.
    trap_gap : float or None
        Gap of a tailored momentum trap, m; ``None`` when not on record.
    """

    test_id: str
    date: str
    specimen: str
    bar: str
    striker: str
    shaper: str | None
    trap: str | None
    pressure: float | None
    processed: Path
    trap_gap: float | None = None

    @property
    def response_end(self) -> int | None:
        """The operator's end of the response (``dyn:hasResponseEndIndex``).

        The processed rows before it are the response; ``None``: the whole
        segment.  Read from the record beside :attr:`processed` at each
        call (its alignment is a node of its own, which the record index
        does not keep).
        """
        return response_end_for_processed(self.processed)

    def read_signals(
        self, om: "OntologyManager", columns: Sequence[str] = (),
    ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """Return time in seconds, the incident strain, and *columns* as stored."""
        return _read_signals(om, self.processed, columns)


def _read_signals(
    om: "OntologyManager", path: Path, columns: Sequence[str] = (),
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Time in seconds, incident strain and *columns* of a processed file."""
    check_saved_file(path, test_ttl_of_processed(path))
    wanted = [_TIME_COLUMN, _INCIDENT_COLUMN, *columns]
    frame = (pd.read_parquet(path, columns=wanted) if path.suffix == ".parquet"
             else pd.read_csv(path, usecols=wanted))
    to_seconds = om.domain_queries.convert_value_to_si(1.0, _TIME_UNIT)
    return (frame[_TIME_COLUMN].to_numpy() * to_seconds,
            frame[_INCIDENT_COLUMN].to_numpy(), frame)


def _processed_file(folder: Path, test_id: str) -> Path | None:
    """A test's processed signals under its record *folder*, if on disk."""
    for suffix in (".parquet", ".csv"):
        path = folder / "processed" / f"{test_id}_processed{suffix}"
        if path.is_file():
            return path
    return None


def _uri_or_none(node) -> str | None:
    return None if node is None else str(node)


class LaunchHistory:
    """Every recorded shot of the data trees.

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology and catalog (strikers, bars, units).
    roots : Iterable of pathlib.Path or None, optional
        Trees laid out as ``<root>/<record folder>/*.ttl``.  Default: the
        configured elastic tree and both specimen trees.
    """

    def __init__(
        self, om: "OntologyManager", roots: Iterable[Path] | None = None,
    ) -> None:
        if roots is None:
            from dynamat.config import config
            roots = (config.ELASTIC_DIR, *config.specimen_roots())
        self._om = om
        self._roots = tuple(Path(root) for root in roots)
        self._tests = MeasuredTestIndex(_LAUNCH_PREDICATES)
        self._pulses: dict[Path, tuple[tuple[int, int], IncidentPulse | None]] = {}

    def tests(self, specimens: Collection[str]) -> list[RecordedTest]:
        """Return the analysed tests of some specimens, by date.

        Parameters
        ----------
        specimens : Collection of str
            Specimen URIs (:func:`.specimens.list_specimens`).
        """
        wanted = set(specimens)
        found = []
        for path, graph in self._tests.files(self._roots).items():
            for test in graph.subjects(RDF.type, DYN.SHPBCompression):
                specimen = graph.value(test, DYN.performedOn)
                bar = graph.value(test, DYN.hasIncidentBar)
                striker = graph.value(test, DYN.hasStrikerBar)
                if str(specimen) not in wanted or bar is None or striker is None:
                    continue
                test_id = NamespaceManager.extract_local_name(str(test))
                processed = _processed_file(path.parent, test_id)
                if processed is None:
                    continue
                found.append(RecordedTest(
                    test_id=test_id,
                    date=str(graph.value(test, DYN.hasTestDate) or ""),
                    specimen=str(specimen), bar=str(bar), striker=str(striker),
                    shaper=_uri_or_none(graph.value(test, DYN.hasPulseShaper)),
                    trap=_uri_or_none(graph.value(test, DYN.hasMomentumTrap)),
                    pressure=self._pressure(graph, test) or None,
                    processed=processed,
                    trap_gap=self._quantity(
                        graph, test, DYN.hasMomentumTrapTailoredDistance),
                ))
        return sorted(found, key=lambda t: (t.date, t.test_id))

    def family(self, striker: str) -> list[LaunchShot]:
        """Return the shots of every striker like *striker*, itself included.

        Parameters
        ----------
        striker : str
            Striker bar URI, full or prefixed.
        """
        striker = str(self._om.namespace_manager.resolve_prefixed_uri(striker))
        wanted = bar_family(self._om, striker)
        families: dict[str, Family | None] = {striker: wanted}
        lengths: dict[str, float | None] = {}
        speeds: dict[str, float | None] = {}
        shots = []
        for path, graph in self._tests.files(self._roots).items():
            for test in graph.subjects(RDF.type, DYN.SHPBCompression):
                used = graph.value(test, DYN.hasStrikerBar)
                bar = graph.value(test, DYN.hasIncidentBar)
                if used is None or bar is None:
                    continue
                used, bar = str(used), str(bar)
                if used not in families:
                    families[used] = self._or_none(
                        lambda uri: bar_family(self._om, uri), used)
                if families[used] != wanted:
                    continue
                if used not in lengths:
                    lengths[used] = read_si(
                        self._om, used, "hasOriginalLength")["hasOriginalLength"]
                if bar not in speeds:
                    config = self._or_none(lambda uri: read_bar(self._om, uri), bar)
                    speeds[bar] = config and config.wave_speed
                if lengths[used] and speeds[bar]:
                    shot = self._shot(
                        path, graph, test, used, lengths[used], speeds[bar])
                    if shot is not None:
                        shots.append(shot)
        logger.info("LaunchHistory: %d shots with strikers like %s",
                    len(shots), NamespaceManager.extract_local_name(striker))
        return shots

    @staticmethod
    def _or_none(read, uri: str):
        """``read(uri)``, or ``None`` for an incomplete catalog entry."""
        try:
            return read(uri)
        except MissingCatalogValue as exc:
            logger.debug("LaunchHistory: %s", exc)
            return None

    def _shot(
        self, path: Path, graph: Graph, test: URIRef, striker: str,
        striker_length: float, wave_speed: float,
    ) -> LaunchShot | None:
        """The shot of one test, ``None`` without a pressure or a pulse."""
        pressure = self._pressure(graph, test)
        if pressure is None or pressure <= 0.0:
            return None
        test_id = NamespaceManager.extract_local_name(str(test))
        processed = _processed_file(path.parent, test_id)
        pulse = None if processed is None else self._pulse(processed)
        if pulse is None:
            return None
        share = trap_share(_uri_or_none(graph.value(test, DYN.hasMomentumTrap)))
        return LaunchShot(
            test_id=test_id,
            date=str(graph.value(test, DYN.hasTestDate) or ""),
            striker=striker,
            shaper=_uri_or_none(graph.value(test, DYN.hasPulseShaper)),
            pressure=pressure,
            striker_length=striker_length,
            velocity=striker_velocity(pulse.strain, wave_speed, share),
            rise_time=pulse.rise_time,
            fall_time=pulse.fall_time,
        )

    def _pressure(self, graph: Graph, test: URIRef) -> float | None:
        """Launch pressure in Pa, from the value's own unit."""
        return self._quantity(graph, test, DYN.hasStrikerLaunchPressure)

    def _quantity(self, graph: Graph, test: URIRef, predicate: URIRef) -> float | None:
        """A test's *predicate* value in SI, from its own unit; ``None`` without one."""
        node = graph.value(test, predicate)
        value = node is not None and graph.value(node, QUDT.numericValue)
        unit = node is not None and graph.value(node, QUDT.unit)
        if not value or not unit:
            return None
        return self._om.domain_queries.convert_value_to_si(float(value), str(unit))

    def _pulse(self, path: Path) -> IncidentPulse | None:
        """The incident pulse of a processed file, measured once per version."""
        st = path.stat()
        stamp = (st.st_mtime_ns, st.st_size)
        known = self._pulses.get(path)
        if known is None or known[0] != stamp:
            known = (stamp, self._measure(path))
            self._pulses[path] = known
        return known[1]

    def _measure(self, path: Path) -> IncidentPulse | None:
        """Read and measure one processed file; ``None`` if it cannot be."""
        try:
            time, incident, _ = _read_signals(self._om, path)
        except Exception as exc:  # noqa: BLE001 - one bad file is one shot less
            logger.debug("LaunchHistory: cannot read %s: %s", path, exc)
            return None
        return measure_incident_pulse(time, incident)
