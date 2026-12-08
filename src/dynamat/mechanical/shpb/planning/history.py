"""The recorded shots, read from the test records for shot planning.

Role
----
:class:`LaunchHistory` walks the elastic and specimen trees and returns one
:class:`~.launch.LaunchShot` per test with a launch pressure and an
analysed incident pulse.  Test records and processed signals are read once
and again only when they changed.

Ontology Terms
--------------
- ``dyn:SHPBCompression`` — the tests read
- ``dyn:hasStrikerBar``, ``dyn:hasIncidentBar``, ``dyn:hasPulseShaper``,
  ``dyn:hasMomentumTrap`` — what the shot was fired with
- ``dyn:hasStrikerLaunchPressure`` — ``qudt:QuantityValue``, converted from
  its own ``qudt:unit``
- ``dyn:hasTestDate`` — orders the shots

Related Modules
---------------
- :mod:`dynamat.ontology.consensus.measured_tests` — the record reader,
  shared with the consensus.
- :mod:`.pulse` — the plateau, rise and fall of each signal.
- :mod:`.launch` — learns from the shots.

Notes
-----
A test without an analysed pulse (a setup record, or a data tree whose
processed files were not regenerated after a sync) gives no shot.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import RDF

from dynamat.ontology.consensus.measured_tests import MeasuredTestIndex
from dynamat.ontology.core.namespace_manager import NamespaceManager

from .catalog import MissingCatalogValue, material_of, read_bar, read_si
from .launch import LaunchShot
from .pulse import IncidentPulse, measure_incident_pulse, trap_share

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager

logger = logging.getLogger(__name__)

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")

_LAUNCH_PREDICATES = frozenset({
    DYN.hasStrikerBar, DYN.hasIncidentBar, DYN.hasPulseShaper,
    DYN.hasMomentumTrap, DYN.hasStrikerLaunchPressure, DYN.hasTestDate,
    QUDT.numericValue, QUDT.unit,
})

_TIME_COLUMN, _INCIDENT_COLUMN = "time_windowed", "incident_windowed"
#: Unit the record writer stores ``time_windowed`` in.
_TIME_UNIT = "unit:MilliSEC"

#: Striker material URI and diameter (mm, rounded): one launch law holds.
Family = tuple[str, float]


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

    def family_of(self, striker: str) -> Family:
        """Return the material and diameter that group strikers.

        Raises
        ------
        MissingCatalogValue
            If the striker's entry lacks either.
        """
        diameter = read_si(
            self._om, striker, "hasOriginalDiameter")["hasOriginalDiameter"]
        if diameter is None:
            raise MissingCatalogValue(striker, ("hasOriginalDiameter",))
        return material_of(self._om, striker), round(
            self._om.domain_queries.convert_si_to_unit(diameter, "unit:MilliM"), 2)

    def family(self, striker: str) -> list[LaunchShot]:
        """Return the shots of every striker like *striker*, itself included.

        Parameters
        ----------
        striker : str
            Striker bar URI, full or prefixed.
        """
        striker = str(self._om.namespace_manager.resolve_prefixed_uri(striker))
        wanted = self.family_of(striker)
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
                    families[used] = self._or_none(self.family_of, used)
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
        pulse = self._pulse(path.parent / "processed", test_id)
        if pulse is None:
            return None
        shaper = graph.value(test, DYN.hasPulseShaper)
        trap = graph.value(test, DYN.hasMomentumTrap)
        share = trap_share(None if trap is None else str(trap))
        return LaunchShot(
            test_id=test_id,
            date=str(graph.value(test, DYN.hasTestDate) or ""),
            striker=striker,
            shaper=None if shaper is None else str(shaper),
            pressure=pressure,
            striker_length=striker_length,
            velocity=2.0 * wave_speed * pulse.strain / share,
            rise_time=pulse.rise_time,
            fall_time=pulse.fall_time,
        )

    def _pressure(self, graph: Graph, test: URIRef) -> float | None:
        """Launch pressure in Pa, from the value's own unit."""
        node = graph.value(test, DYN.hasStrikerLaunchPressure)
        value = node is not None and graph.value(node, QUDT.numericValue)
        unit = node is not None and graph.value(node, QUDT.unit)
        if not value or not unit:
            return None
        return self._om.domain_queries.convert_value_to_si(float(value), str(unit))

    def _pulse(self, folder: Path, test_id: str) -> IncidentPulse | None:
        """The measured incident pulse of a test's processed file."""
        for suffix, read in (
            (".parquet", pd.read_parquet),
            (".csv", lambda p, columns: pd.read_csv(p, usecols=columns)),
        ):
            path = folder / f"{test_id}_processed{suffix}"
            try:
                st = path.stat()
            except OSError:
                continue
            stamp = (st.st_mtime_ns, st.st_size)
            known = self._pulses.get(path)
            if known is None or known[0] != stamp:
                known = (stamp, self._measure(path, read))
                self._pulses[path] = known
            return known[1]
        return None

    def _measure(self, path: Path, read) -> IncidentPulse | None:
        """Read and measure one processed file; ``None`` if it cannot be."""
        try:
            frame = read(path, columns=[_TIME_COLUMN, _INCIDENT_COLUMN])
        except Exception as exc:  # noqa: BLE001 - one bad file is one shot less
            logger.debug("LaunchHistory: cannot read %s: %s", path, exc)
            return None
        to_seconds = self._om.domain_queries.convert_value_to_si(1.0, _TIME_UNIT)
        return measure_incident_pulse(
            frame[_TIME_COLUMN].to_numpy() * to_seconds,
            frame[_INCIDENT_COLUMN].to_numpy(),
        )
