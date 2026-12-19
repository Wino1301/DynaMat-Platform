"""
Consensus runner — query test TTL files, aggregate, and write consensus.

Role
----
Workflow layer of the consensus pipeline.  Scans elastic and specimen
test directories for measured properties, delegates aggregation (the
median, with the scaled MAD as its uncertainty) to
:mod:`dynamat.ontology.consensus.aggregation`, and writes the result as
a consensus ``qudt:QuantityValue`` BNode on the target catalog
individual.  The literature BNode (``dc:source "Literature"``) is never
modified — only the consensus BNode (``dc:source "Consensus"``) is
replaced on each update.

The write target is routed per individual (see
:meth:`ConsensusRunner._resolve_target_file`) with the catalog's own
placement rules (:mod:`dynamat.ontology.catalog`): the user-individuals
file that already holds the entry (any ``*.ttl`` of the open or the
restricted root), else the class's canonical file
(``material_individuals.ttl``, ``pulse_shaper_individuals.ttl``) in the
root its export-control routing picks.  A controlled entry is only ever
written under the restricted (local-only) root.  Nothing is written
under the package's ``class_individuals/`` tree: consensus is
lab-derived data and the code repository is mirrored publicly.
The write is surgical: only the target's Consensus ``[ ... ]`` block
changes in the file (see :meth:`ConsensusRunner._write_consensus`).
A target written to the open root reads the open trees only (the
elastic tests and the open specimen root): its activity names every
contributing test, and a restricted test's ID must not reach a file
that syncs.  A controlled target also reads the restricted
specimen root.  (Until 2026-12-10 the rise time read both roots for any
shaper.)

**The run is recorded with the value** (2026-12-19): a Consensus value is
``prov:wasGeneratedBy`` a ``dyn:ConsensusActivity`` nested in it, which is
``prov:wasInformedBy`` each contributing test and names who ran it, when
and with which code.  Until then the value was ``prov:wasDerivedFrom``
the tests; PROV-O allows that between entities only, and a test is an
activity.  The activity is a blank node on purpose: it lives and dies
with its value (a catalog save copies it along, a delete or a move to
the restricted tree takes it), and no other record refers to it.  A run
that finds the stored value again, from the same tests, writes nothing:
the stored activity stands.

**Three consensus properties** (2026-12-10):

- ``dyn:hasEchoSpeed`` on a bar: the tests' echo speeds measured on it
  (each test states ``<its transmission bar> dyn:hasEchoSpeed [ ...
  prov:wasGeneratedBy <test> ]`` in its own record).
- ``dyn:hasWaveSpeed`` on a material: the same echo speeds, of every
  bar made of the material.  A bar whose echo is unusable
  (``dyn:isEchoUnusable`` in the catalog, since 2026-12-15: the DCS
  ST4140 bars) contributes instead the front-based
  ``dyn:hasMeasuredWaveSpeed``, (d_inc + d_trs) / lag, of its elastic
  tests with a greased joint: the front crosses the joint, and the 13
  DCS tests greased on the striker side only read 128 m/s low.  A test
  on a gauge whose ``dyn:hasDistanceFromSpecimen`` was worked out from
  test timing at an assumed speed (``dyn:DeterminedValue``; on a value
  written before roles a ``dc:source`` in
  :data:`DERIVED_DISTANCE_SOURCES`) does not count either: its front
  speed returns that assumption (ruled 2026-10-26).  No distance enters
  an echo speed.  Until 2026-12-10 every material read the front speed.
- ``dyn:hasRiseTime`` on a pulse shaper: the tests' ``dyn:hasPulseRiseTime``.

**A test can be kept out** by its operator (the SHPB export page):
``dyn:isExcludedFromEchoSpeedConsensus`` keeps its echo speed out of the
bar's and the material's consensus, ``dyn:isExcludedFromRiseTimeConsensus``
its rise time out of the shaper's.  The values stay in the record.

**A pulse shaper's rise time is kept per bar system** (since
2026-11-20): the rise time depends on the bars the shaper is used on, so
the tests are grouped by their ``dyn:hasIncidentBar`` and each group
gets its own Consensus value, tagged ``dyn:forIncidentBar <bar>``.
Tests that name no incident bar pool into one untagged value (the
pre-2026-11-20 shape).  When every contributing test names a bar, the
first tagged write replaces a stored untagged (pooled) value.

Ontology Terms
--------------
- ``dyn:SHPBCompression`` — test class scanned as the source of measured values
- ``dyn:hasEchoSpeed`` — a test's echo speed, stated on its transmission
  bar (``prov:wasGeneratedBy`` the test); also the consensus target
  property on bar individuals
- ``dyn:isEchoUnusable`` — on a bar: its tests' echoes are not counted, its
  elastic tests' front speeds are
- ``dyn:hasMeasuredWaveSpeed`` — an elastic test's 10 % front speed (bars
  with an unusable echo only)
- ``dyn:hasLubricationCondition`` — whether the front crossed a greased joint
- ``dyn:hasIncidentStrainGauge`` / ``dyn:hasTransmissionStrainGauge`` and
  ``dyn:hasDistanceFromSpecimen`` — that test's gauges and, in their
  catalog entries, whether their distances were measured
- ``dyn:hasPulseRiseTime`` — measured rise-time value read from each test
- ``dyn:hasWaveSpeed`` — consensus target property on material individuals
- ``dyn:hasRiseTime`` — consensus target property on pulse-shaper individuals
- ``dyn:Material`` / ``dyn:Bar`` / ``dyn:PulseShaper`` — catalog classes of
  the three targets; name the canonical user file the consensus is written to
- ``dyn:hasTransmissionBar`` — the bar a test's echo speed is measured on
- ``dyn:hasIncidentBar`` — a test's bar system (the per-bar rise time)
- ``dyn:hasMaterial`` — links bar to material; lives in the ontology graph, not the test file
- ``dyn:isExcludedFromEchoSpeedConsensus`` /
  ``dyn:isExcludedFromRiseTimeConsensus`` — the operator keeps a test out
- ``prov:wasGeneratedBy`` — ties an echo-speed value to its test
- ``dyn:hasPulseShaper`` — links test to pulse shaper for rise-time matching
- ``dyn:forIncidentBar`` — tags each per-bar-system rise-time Consensus
  value with the incident bar its tests used (``dyn:hasIncidentBar``)
- ``qudt:QuantityValue`` — BNode pattern for the consensus value written back
- ``dyn:DeterminedValue`` — value role of the consensus value written back
- ``qudt:numericValue`` — numeric payload of the consensus BNode
- ``qudt:standardUncertainty`` — the contributing tests' scaled MAD; the median's standard error when the MAD is 0
- ``qudt:unit`` — ``unit:M-PER-SEC`` (wave and echo speed) or ``unit:MicroSEC`` (rise time)
- ``qudt:hasQuantityKind`` — ``qkdv:Velocity`` or ``qkdv:Time``
- ``dc:source`` — provenance marker; only ``"Consensus"`` BNodes are replaced
- ``dyn:ConsensusActivity`` — the run that computed the value
  (``prov:wasGeneratedBy``): ``dyn:hasUser``, ``prov:endedAtTime``,
  ``dyn:hasAppVersion`` and the code stamps
- ``prov:wasInformedBy`` — from that activity to each contributing test

Related Modules
---------------
- :mod:`dynamat.ontology.consensus.aggregation` — pure-math aggregator consumed here.
- :mod:`dynamat.ontology.consensus.measured_tests` — reads the test files,
  each once and again only when it changed.
- :mod:`dynamat.config` — supplies ``ELASTIC_DIR``, ``specimen_roots()``,
  the user/restricted individuals dirs, ``MIN_CONSENSUS_TESTS`` and
  ``CONSENSUS_INDEX_CACHE`` (the index's file, across sessions).
- :mod:`dynamat.ontology.catalog` — ``locate_individual_file`` (the
  stored entry) and ``individual_output_path`` (the class's canonical
  file, export-control routed): the target-file rules, shared with the
  catalog editor and the headless catalog service.
- :mod:`dynamat.ontology.turtle_text` — finds the block's span in the
  file's text for the surgical write.
- :mod:`dynamat.ontology.provenance` — the activity's code stamps.
- :mod:`dynamat.mechanical.shpb.io.record_writer` — current caller;
  ``trigger_consensus`` invokes :meth:`ConsensusRunner.run` after a test
  is written (the SHPB export page and ``dynamat shpb analyze``).
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.compare import isomorphic
from rdflib.namespace import RDF, XSD
from rdflib.term import Node

from ...config import config
from .. import turtle_text
from ..catalog import individual_output_path, locate_individual_file
from ..provenance import HAS_APP_VERSION, MissingUserError, add_code_stamps, running_code
from ..query.quantity_helpers import preferred_measurement
from ..value_roles import DETERMINED, role_of_node
from .aggregation import ConsensusResult, median_consensus
from .measured_tests import MeasuredTestIndex

if TYPE_CHECKING:
    from ..manager import OntologyManager

logger = logging.getLogger(__name__)

DYN_NS = "https://dynamat.utep.edu/ontology#"
DYN = Namespace(DYN_NS)
QUDT = Namespace("http://qudt.org/schema/qudt/")
QKDV = Namespace("http://qudt.org/vocab/quantitykind/")
UNIT = Namespace("http://qudt.org/vocab/unit/")
PROV = Namespace("http://www.w3.org/ns/prov#")
DC = Namespace("http://purl.org/dc/terms/")

#: The content of one ``[ ... ]``: predicate-object pairs, an object that
#: is itself a ``[ ... ]`` given as such a list.
_Block = list[tuple[URIRef, "Node | _Block"]]

# rdflib's layout: a statement's predicates at 4 spaces, the lines of a
# ``[ ... ]`` object under them at 12, of one nested in that at 20.  The
# first two are used only when the file has no block of its own to copy
# the indent from.
_NESTED_INDENT = " " * 8
_STATEMENT_BLOCK_INDENT = " " * 12

# Consensus property name -> what each test contributes ("bar_speed": the
# echo speed it states on its transmission bar, or its front speed when that
# bar's echo is unusable; "rise_time": its dyn:hasPulseRiseTime), the flag that keeps a test out, the consensus
# value's unit and quantity kind, and the catalog class of the target
# individual, which names its canonical user file through
# ``catalog.individuals_filename`` (Material -> material_individuals.ttl,
# Bar -> bar_individuals.ttl, PulseShaper -> pulse_shaper_individuals.ttl).
_PROPERTY_CONFIG = {
    "hasWaveSpeed": {
        "measured": "bar_speed",
        "excluded_by": DYN.isExcludedFromEchoSpeedConsensus,
        "unit": UNIT["M-PER-SEC"],
        "quantity_kind": QKDV.Velocity,
        "catalog_class": str(DYN.Material),
        "per_bar_system": False,
    },
    "hasEchoSpeed": {
        "measured": "bar_speed",
        "excluded_by": DYN.isExcludedFromEchoSpeedConsensus,
        "unit": UNIT["M-PER-SEC"],
        "quantity_kind": QKDV.Velocity,
        "catalog_class": str(DYN.Bar),
        "per_bar_system": False,
    },
    "hasRiseTime": {
        "measured": "rise_time",
        "excluded_by": DYN.isExcludedFromRiseTimeConsensus,
        "unit": UNIT.MicroSEC,
        "quantity_kind": QKDV.Time,
        "catalog_class": str(DYN.PulseShaper),
        # One Consensus value per incident bar, tagged dyn:forIncidentBar.
        "per_bar_system": True,
    },
}

#: Tags a per-bar-system Consensus value with its incident bar.
BAR_SYSTEM_TAG = DYN.forIncidentBar

# Elastic tests whose bar joint was greased: the only ones whose front speed
# counts (a dry joint delays the front; a test that states no condition does
# not say).
_GREASED_JOINT = frozenset({DYN.Lubrication_Both, DYN.Lubrication_BetweenBars})

#: ``dc:source`` values of a gauge distance derived from test data (pulse
#: lags at an assumed wave speed), read on a distance written before value
#: roles; a typed one says so by ``dyn:DeterminedValue``.
DERIVED_DISTANCE_SOURCES = frozenset({"Experimental", "Computed"})

# What every runner reads of the test files.  Process-wide, not on a runner:
# a new one is built after each saved test.  Kept on disk between sessions
# (config.CONSENSUS_INDEX_CACHE), so a fresh process reads only the files
# that changed since.
_TESTS = MeasuredTestIndex(cache_file=config.CONSENSUS_INDEX_CACHE)


def is_echo_unusable(graph: Graph, bar: Node) -> bool:
    """Whether *bar*'s catalog entry in *graph* says its echo is unusable (``dyn:isEchoUnusable true``)."""
    return graph.value(bar, DYN.isEchoUnusable) == Literal(True)


class _Measurement(NamedTuple):
    """One test's contribution to a consensus."""

    value: float
    test: str
    bar_system: str | None   # the test's incident bar (the per-bar rise time)


class ConsensusRunner:
    """
    Query test files, aggregate measured values, write consensus QV BNodes.

    Workflow wrapper around :func:`median_consensus`.
    Handles all TTL I/O: discovering tests that reference a target
    catalog individual, extracting measured ``qudt:QuantityValue`` BNodes
    from each test file, feeding values to the aggregator, and
    serializing the result back to the correct catalog TTL.  The
    ontology graph from ``ontology_manager`` is consulted when a test
    file omits the bar -> material link (``dyn:hasMaterial``) and that
    triple lives in the ontology itself.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Provides the loaded ontology graph for resolving bar -> material
        links and namespace management.

    Attributes
    ----------
    om : OntologyManager
        The ontology manager supplied at construction time.

    See Also
    --------
    dynamat.ontology.consensus.aggregation.median_consensus :
        The math kernel this class wraps.
    """

    def __init__(self, ontology_manager: "OntologyManager") -> None:
        self.om = ontology_manager

    def count_tests(
        self, individual_uri: str, property_name: str, bar_system: str | None = None,
    ) -> int:
        """
        Count tests contributing aggregable measurements for a property.

        Discovery-only helper — scans the same TTL files
        :meth:`run` would aggregate, but does not touch the catalog.
        Useful for UI gating (e.g. showing "N tests available" before
        offering a consensus button) and for the export-page trigger
        threshold ``n >= MIN_CONSENSUS_TESTS and n % CONSENSUS_TRIGGER_INTERVAL
        == 0`` — both rely on this count matching what
        :func:`median_consensus` would consume.

        Parameters
        ----------
        individual_uri : str
            Full URI of the target individual (material, bar or pulse shaper).
        property_name : str
            Consensus property name (``"hasWaveSpeed"``, ``"hasEchoSpeed"``
            or ``"hasRiseTime"``).
        bar_system : str or None, optional
            Incident bar URI: count only the tests on that bar (the
            per-bar-system rise time); ``None`` counts every test.

        Returns
        -------
        int
            Number of tests with a measured value for the property that
            their operator did not exclude (:meth:`_scan`).
        """
        return len(self._collect_measurements(individual_uri, property_name, bar_system))

    def run(
        self, individual_uri: str, property_name: str, bar_system: str | None = None,
        *, user: str, now: datetime | None = None,
    ) -> bool:
        """
        Run consensus aggregation for one property and write the result.

        Collects measurements, invokes
        :func:`median_consensus` with the platform-wide
        ``config.MIN_CONSENSUS_TESTS`` gate, and — on success — replaces
        any existing ``dc:source "Consensus"`` BNode on the catalog
        individual with the new value.  Any ``dc:source "Literature"``
        BNode present on the same property is left untouched.

        Parameters
        ----------
        individual_uri : str
            Full URI of the target catalog individual (material, bar or
            pulse shaper).
        property_name : str
            Consensus property name; must be a key of ``_PROPERTY_CONFIG``
            (``"hasWaveSpeed"``, ``"hasEchoSpeed"`` or ``"hasRiseTime"``).
        bar_system : str or None, optional
            For a per-bar-system property (the rise time): the incident
            bar whose Consensus value to update; ``None`` updates every
            bar system with enough tests (and the untagged value of the
            tests that name no bar).  Ignored for the wave and echo speeds.
        user : str
            Full ``dyn:User`` URI of the person whose action runs the
            consensus (the analyst whose save triggered it).
        now : datetime or None, optional
            When the run ended; defaults to :func:`datetime.now`.

        Returns
        -------
        bool
            ``True`` if the catalog holds the result (any bar system):
            written now, or stored already with the same value and tests;
            ``False`` if the
            property is unknown, fewer than ``config.MIN_CONSENSUS_TESTS``
            valid measurements were found, or no user-individuals file
            can take the value (see :meth:`_resolve_target_file`).

        Raises
        ------
        MissingUserError
            *user* is empty: every activity names who carried it out, and
            the catalog entry could not be saved again without it.
        """
        if not user:
            raise MissingUserError("No active user: a consensus names who ran it (dyn:hasUser).")
        cfg = _PROPERTY_CONFIG.get(property_name)
        if cfg is None:
            logger.warning(f"Unknown consensus property: {property_name}")
            return False

        scanned = self._scan(individual_uri, property_name)
        if cfg["per_bar_system"]:
            groups: dict[str | None, list[tuple[float, str]]] = {}
            for m in scanned:
                groups.setdefault(m.bar_system, []).append((m.value, m.test))
            if bar_system is not None:
                groups = {bar_system: groups.get(bar_system, [])}
            # A stored untagged (pooled) value is superseded once every
            # test names its bar: the first tagged write replaces it.
            replace_untagged = not any(m.bar_system is None for m in scanned)
        else:
            groups = {None: [(m.value, m.test) for m in scanned]}
            replace_untagged = False

        target_file = None
        written = False
        for bar, measurements in sorted(groups.items(), key=lambda item: item[0] or ""):
            result = median_consensus(
                measurements,
                min_tests=config.MIN_CONSENSUS_TESTS,
            )
            where = f" for bar system {bar.split('#')[-1]}" if bar else ""
            if result is None:
                logger.info(
                    f"Consensus skipped for {property_name} on "
                    f"{individual_uri}{where} — {len(measurements)} measurements "
                    f"(need {config.MIN_CONSENSUS_TESTS})"
                )
                continue

            if target_file is None:
                target_file = self._resolve_target_file(individual_uri, cfg["catalog_class"])
                if target_file is None:
                    logger.warning(
                        f"Consensus not written for {property_name} on "
                        f"{individual_uri}: the individual is neither stored in "
                        f"the user individuals tree nor known to the ontology"
                    )
                    return False

            changed = self._write_consensus(
                individual_uri=individual_uri,
                property_name=property_name,
                result=result,
                unit_uri=cfg["unit"],
                qkdv_uri=cfg["quantity_kind"],
                target_file=target_file,
                user=user,
                now=now,
                bar_system=bar,
                replace_untagged=replace_untagged,
            )
            written = True

            logger.info(
                f"Consensus {'written' if changed else 'unchanged'}: {property_name} on "
                f"{individual_uri.split('#')[-1]}{where} = "
                f"{result.value:.4f} +/- {result.uncertainty:.4f} "
                f"(median and scaled MAD, N={result.n_tests}; standard error "
                f"of the median {result.standard_error:.4f})"
            )
        return written

    # ── Private helpers ──────────────────────────────────────────────────

    def _resolve_target_file(
        self, individual_uri: str, catalog_class: str,
    ) -> Path | None:
        """
        The user-individuals file the consensus BNode is written to.

        The catalog's placement rules, so a consensus value sits with the
        entry the catalog editor and the headless catalog service read
        and write:

        1. **Stored entry**: the file that already holds the individual
           (:func:`~dynamat.ontology.catalog.locate_individual_file`,
           every ``*.ttl`` of the open, then the restricted root), so a
           shaper filed in ``pulse_shaper_individuals.ttl`` or a lab
           entry filed in ``user_individuals.ttl`` is updated in place.
        2. **Canonical file**: otherwise (an individual shipped in the
           package's ``class_individuals/``, or one only in the loaded
           graph) the class's file in the root its export-control
           routing picks
           (:func:`~dynamat.ontology.catalog.individual_output_path` over
           the individual's loaded triples).  The file is created on
           write; the entry's other triples stay where they are.

        A controlled entry (``dyn:isExportControlled true``, or a link to
        a controlled material) is only ever written under
        ``Config.RESTRICTED_INDIVIDUALS_DIR``: its consensus names
        restricted tests (its activity's ``prov:wasInformedBy``), so a stored
        copy in the open root is passed over for the restricted file.
        Never a file under ``Config.ONTOLOGY_DIR``: consensus is
        lab-derived data and the code repository is mirrored publicly.

        Parameters
        ----------
        individual_uri : str
            Full URI of the target individual.
        catalog_class : str
            Full URI of its catalog class (``_PROPERTY_CONFIG``), which
            names the canonical file.

        Returns
        -------
        pathlib.Path or None
            The target file; ``None`` when the individual is neither
            stored in a user-individuals file nor known to the loaded
            ontology (nothing to attach the value to).
        """
        subject = URIRef(individual_uri)
        canonical = individual_output_path(
            self.om, catalog_class, self._stored_fields(subject),
        )
        controlled = canonical.parent == config.RESTRICTED_INDIVIDUALS_DIR

        stored = locate_individual_file(
            self.om, catalog_class, individual_uri, any_file=True,
        )
        if stored is not None:
            if not controlled or stored.parent == config.RESTRICTED_INDIVIDUALS_DIR:
                return stored
            logger.warning(
                f"{individual_uri} is export-controlled but stored in "
                f"{stored}; consensus routed to {canonical} instead"
            )
            return canonical

        if (subject, None, None) not in self.om.graph:
            return None
        return canonical

    def _stored_fields(self, subject: URIRef) -> dict[str, Any]:
        """
        The individual's loaded triples as catalog form data.

        The export-control routing input of
        :func:`~dynamat.ontology.catalog.individual_output_path`: keyed
        by full predicate URI, a URI object as its string, a literal as
        its Python value, a repeated predicate as a list.
        """
        fields: dict[str, Any] = {}
        for predicate, obj in self.om.graph.predicate_objects(subject):
            if isinstance(obj, URIRef):
                value: Any = str(obj)
            elif isinstance(obj, Literal):
                value = obj.toPython()
            else:
                continue
            key = str(predicate)
            if key not in fields:
                fields[key] = value
            elif isinstance(fields[key], list):
                fields[key].append(value)
            else:
                fields[key] = [fields[key], value]
        return fields

    def _collect_measurements(
        self, individual_uri: str, property_name: str, bar_system: str | None = None,
    ) -> list[_Measurement]:
        """The measurements of :meth:`_scan`, of one bar system when given.

        *bar_system* (an incident bar URI) keeps the tests on that bar
        only; ``None`` keeps every test.
        """
        return [m for m in self._scan(individual_uri, property_name)
                if bar_system is None or m.bar_system == bar_system]

    def _scan(self, individual_uri: str, property_name: str) -> list[_Measurement]:
        """Return the stored tests' measurements for the target.

        The tests come from the shared :class:`MeasuredTestIndex`, so a
        scan re-reads only the files that changed since the last one.
        The trees read are the elastic tests and the open specimen root,
        plus the restricted specimen root when the target is controlled
        (:meth:`_is_controlled`): an open target's consensus names its
        tests, and no restricted test may be named in a file that syncs.
        A test its operator excluded from this consensus
        (``_PROPERTY_CONFIG[...]["excluded_by"]``) contributes nothing.
        Both :meth:`count_tests` and :meth:`run` go through here, so the
        trigger's count is what the aggregation consumes.
        """
        cfg = _PROPERTY_CONFIG.get(property_name)
        if cfg is None:
            return []
        open_root, restricted_root = config.specimen_roots()
        scan_dirs = [config.ELASTIC_DIR, open_root]
        if self._is_controlled(individual_uri, cfg["catalog_class"]):
            scan_dirs.append(restricted_root)
        measurements: list[_Measurement] = []
        for tests in _TESTS.tests(scan_dirs):
            measurements.extend(self._extract(tests, individual_uri, property_name))
        return measurements

    def _extract(self, g: Graph, individual_uri: str, property_name: str) -> list[_Measurement]:
        """The measurements one test file's graph contributes to the target."""
        cfg = _PROPERTY_CONFIG[property_name]
        target = URIRef(individual_uri)
        results: list[_Measurement] = []
        for test in g.subjects(RDF.type, DYN.SHPBCompression):
            if g.value(test, cfg["excluded_by"]) == Literal(True):
                logger.debug("%s excluded from the %s consensus by its operator", test, property_name)
                continue
            if cfg["measured"] == "bar_speed":
                node = self._bar_speed_node(g, test, target, property_name)
            else:
                node = g.value(test, DYN.hasPulseRiseTime) if g.value(test, DYN.hasPulseShaper) == target else None
            value = g.value(node, QUDT.numericValue) if node is not None else None
            if value is None:
                continue
            try:
                val_f = float(value.toPython())
            except (TypeError, ValueError) as e:
                logger.debug(f"Skipping {test}: {e}")
                continue
            bar = g.value(test, DYN.hasIncidentBar)
            results.append(_Measurement(val_f, str(test), str(bar) if bar is not None else None))
        return results

    def _bar_speed_node(self, g: Graph, test: URIRef, target: URIRef, property_name: str) -> Node | None:
        """The speed value *test* measured on its transmission bar, when it informs *target*.

        ``dyn:hasEchoSpeed`` informs the bar itself; ``dyn:hasWaveSpeed``
        the bar's material, whose ``dyn:hasMaterial`` triple is read from
        the test file when it states it, else from the ontology graph.
        The value is the echo speed the test states on the bar.  A bar
        whose echo is unusable (:func:`is_echo_unusable`) gets no
        echo-speed consensus, and informs its material with the test's
        front speed when the joint was greased (``_GREASED_JOINT``) and
        both gauge distances were measured (:meth:`_derived_gauge`).
        """
        bar = g.value(test, DYN.hasTransmissionBar)
        if bar is None:
            return None
        if property_name == "hasWaveSpeed":
            material = g.value(bar, DYN.hasMaterial)
            if material is None and self.om:
                material = self.om.graph.value(bar, DYN.hasMaterial)
            if material != target:
                return None
        elif bar != target:
            return None
        if self.om and is_echo_unusable(self.om.graph, bar):
            if property_name != "hasWaveSpeed" or g.value(test, DYN.hasLubricationCondition) not in _GREASED_JOINT:
                return None
            derived = self._derived_gauge(g, test)
            if derived is not None:
                logger.info("%s left out of the wave-speed consensus: %s's distance was derived, not measured",
                            test, derived)
                return None
            return g.value(test, DYN.hasMeasuredWaveSpeed)
        for node in g.objects(bar, DYN.hasEchoSpeed):
            if g.value(node, PROV.wasGeneratedBy) == test:
                return node
        return None

    def _derived_gauge(self, g: Graph, test: URIRef) -> Node | None:
        """The first of *test*'s gauges whose catalog distance was derived from test data, else ``None``.

        Of several distances the one the readers take
        (:func:`preferred_measurement`: a measured one before a
        determined one).
        """
        catalog = self.om.graph
        for prop in (DYN.hasIncidentStrainGauge, DYN.hasTransmissionStrainGauge):
            gauge = g.value(test, prop)
            distances = list(catalog.objects(gauge, DYN.hasDistanceFromSpecimen)) if gauge is not None else []
            if not distances:
                continue
            distance = preferred_measurement(catalog, distances, DYN.hasDistanceFromSpecimen) or distances[0]
            role = role_of_node(catalog, distance)
            if role == DETERMINED or (
                    role is None and str(catalog.value(distance, DC.source)) in DERIVED_DISTANCE_SOURCES):
                return gauge
        return None

    def _is_controlled(self, individual_uri: str, catalog_class: str) -> bool:
        """The target's consensus is routed to the restricted root (:meth:`_resolve_target_file`)."""
        canonical = individual_output_path(self.om, catalog_class, self._stored_fields(URIRef(individual_uri)))
        return canonical.parent == config.RESTRICTED_INDIVIDUALS_DIR

    def _write_consensus(
        self,
        individual_uri: str,
        property_name: str,
        result: ConsensusResult,
        unit_uri: URIRef,
        qkdv_uri: URIRef,
        target_file: Path,
        user: str,
        now: datetime | None = None,
        bar_system: str | None = None,
        replace_untagged: bool = False,
    ) -> bool:
        """
        Write the consensus QV BNode into *target_file*, editing only its block.

        *bar_system* tags the value ``dyn:forIncidentBar <bar>`` (the
        per-bar-system rise time); the Consensus value replaced is the one
        with the same tag (untagged for ``None``), plus an untagged
        (pooled) one when *replace_untagged*.  Other bar systems' values
        stay.  The new value carries its activity (:func:`_consensus_run`:
        *user*, *now*, the tests).  When the one value to replace already
        states the same result from the same tests, the file is left as it
        is, with the activity it holds.

        The graph change is the same as ever: every BNode on the
        property whose ``dc:source`` is ``"Consensus"`` is removed (with
        its subtree) and one new Consensus BNode is added (its
        ``dc:source`` typed ``xsd:string``, as the catalog writer stores
        it, so a re-write of a catalog-saved value changes no other
        byte); any other
        value of the property (``"Literature"``, ``"User"``,
        ``"Experimental"``, unsourced, a literal) stays.  The text change
        is surgical (:func:`_splice_consensus`): the old ``[ ... ]``
        block is replaced, or the new one inserted, and every other byte
        of the file -- statement order, comments, prefixes, number
        spellings, line endings -- is kept.  The edited text is re-parsed
        and must be isomorphic to the graph change before it is written.

        A layout the splice cannot place unambiguously (a labelled
        ``_:b`` node, two Consensus blocks, a tokenizer failure, a failed
        isomorphism check, a non-UTF-8 file) falls back to re-serializing
        the whole graph through rdflib, with a warning: the value is
        never silently dropped, only the file's layout is.  A missing
        file is created by rdflib.

        Returns
        -------
        bool
            ``False`` when the stored value stands and nothing was written.
        """
        individual_ref = URIRef(individual_uri)
        property_ref = DYN[property_name]
        qv: _Block = [
            (RDF.type, QUDT.QuantityValue),
            (RDF.type, DYN.DeterminedValue),
            (QUDT.numericValue, Literal(result.value, datatype=XSD.double)),
            (QUDT.unit, unit_uri),
            (QUDT.hasQuantityKind, qkdv_uri),
            (QUDT.standardUncertainty, Literal(result.uncertainty, datatype=XSD.double)),
            (DC.source, Literal("Consensus", datatype=XSD.string)),
        ]
        if bar_system is not None:
            qv.append((BAR_SYSTEM_TAG, URIRef(bar_system)))
        run = _consensus_run(result.test_uris, user, now or datetime.now())
        replaces = _Replaces(bar_system, replace_untagged)

        g = Graph()
        if not target_file.exists():
            target_file.parent.mkdir(parents=True, exist_ok=True)
            self._full_write(g, individual_ref, property_ref, [*qv, (PROV.wasGeneratedBy, run)],
                             target_file, replaces)
            return True

        raw = target_file.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = None
        g.parse(data=raw, format="turtle")
        stored = [node for node in g.objects(individual_ref, property_ref)
                  if isinstance(node, BNode) and _is_consensus(g, node) and replaces.covers(g, node)]
        if len(stored) == 1 and _states(g, stored[0], qv, result.test_uris):
            return False
        qv.append((PROV.wasGeneratedBy, run))
        new_text = None
        if text is not None:
            expected = Graph()
            for triple in g:
                expected.add(triple)
            self._replace_consensus(expected, individual_ref, property_ref, qv, replaces)
            new_text = _splice_consensus(
                text, g, expected, individual_ref, property_ref, qv, replaces,
            )
        if new_text is None:
            logger.warning(
                f"Consensus for {property_name} on {individual_uri}: the block "
                f"could not be placed in {target_file} as text; re-serializing "
                f"the whole file"
            )
            self._full_write(g, individual_ref, property_ref, qv, target_file, replaces)
            return True
        target_file.write_bytes(new_text.encode("utf-8"))
        return True

    def _full_write(
        self, g: Graph, individual_ref: URIRef, property_ref: URIRef,
        qv: _Block, target_file: Path, replaces: _Replaces,
    ) -> None:
        """Apply the consensus change to *g* and serialize all of it to *target_file* (the fallback)."""
        # Canonical prefixes (dc -> dcterms, ...): without them rdflib
        # writes dc:source under an auto-bound ``dct:`` prefix.
        self.om.namespace_manager.setup_graph_namespaces(g)
        self._replace_consensus(g, individual_ref, property_ref, qv, replaces)
        g.serialize(target_file, format="turtle")

    @classmethod
    def _replace_consensus(
        cls, g: Graph, individual_ref: URIRef, property_ref: URIRef,
        qv: _Block, replaces: _Replaces,
    ) -> None:
        """Drop the Consensus BNodes on the property *replaces* names from *g* and add one built from *qv*."""
        for qv_bnode in list(g.objects(individual_ref, property_ref)):
            if isinstance(qv_bnode, BNode) and _is_consensus(g, qv_bnode) and replaces.covers(g, qv_bnode):
                cls._remove_bnode_tree(g, qv_bnode)
                g.remove((individual_ref, property_ref, qv_bnode))
        g.add((individual_ref, property_ref, _add_block(g, qv)))

    @staticmethod
    def _remove_bnode_tree(g: Graph, bnode: BNode) -> None:
        """Recursively remove all triples where *bnode* is the subject."""
        for _, _, obj in list(g.triples((bnode, None, None))):
            if isinstance(obj, BNode):
                ConsensusRunner._remove_bnode_tree(g, obj)
        g.remove((bnode, None, None))


# ── The run ──────────────────────────────────────────────────────────────

def _consensus_run(tests: list[str], user: str, ended: datetime) -> _Block:
    """
    The ``dyn:ConsensusActivity`` that computed a value, as the block nested in it.

    No creation stamps: they are required of named records only, and
    *user* and *ended* say the same of a run that is never edited.
    """
    graph, run = Graph(), BNode()
    graph.add((run, RDF.type, DYN.ConsensusActivity))
    graph.add((run, DYN.hasUser, URIRef(user)))
    graph.add((run, PROV.endedAtTime, Literal(ended.isoformat(), datatype=XSD.dateTime)))
    graph.add((run, URIRef(HAS_APP_VERSION), Literal(config.VERSION, datatype=XSD.string)))
    for test in tests:
        graph.add((run, PROV.wasInformedBy, URIRef(test)))
    add_code_stamps(graph, run, running_code())
    return list(graph.predicate_objects(run))


def _states(g: Graph, node: Node, qv: _Block, tests: list[str]) -> bool:
    """Whether the stored value *node* is *qv*, computed from exactly *tests* by a recorded run."""
    if {pair for pair in g.predicate_objects(node) if pair[0] != PROV.wasGeneratedBy} != set(qv):
        return False
    run = g.value(node, PROV.wasGeneratedBy)
    return run is not None and set(g.objects(run, PROV.wasInformedBy)) == {URIRef(test) for test in tests}


def _add_block(g: Graph, block: _Block) -> BNode:
    """Add *block* to *g* as a blank node, the blocks nested in it too; returns the node."""
    node = BNode()
    for predicate, obj in block:
        g.add((node, predicate, _add_block(g, obj) if isinstance(obj, list) else obj))
    return node


# ── Surgical text edit ───────────────────────────────────────────────────

def _is_consensus(g: Graph, node: Node) -> bool:
    """``True`` when *node* carries ``dc:source "Consensus"`` (plain or ``xsd:string``)."""
    return any(str(source) == "Consensus" for source in g.objects(node, DC.source))


class _Replaces:
    """Which stored Consensus values a write replaces: the same bar-system tag, and the untagged one if asked."""

    def __init__(self, bar_system: str | None, replace_untagged: bool) -> None:
        self.bar_system = bar_system
        self.replace_untagged = replace_untagged

    def covers(self, g: Graph, node: Node) -> bool:
        tag = g.value(node, BAR_SYSTEM_TAG)
        if tag is None:
            return self.bar_system is None or self.replace_untagged
        return str(tag) == self.bar_system


def _block_is_consensus(
    block: str, prefixes: dict[str, str], subject: URIRef, prop: URIRef,
    replaces: _Replaces | None = None,
) -> bool:
    """
    Whether one ``[ ... ]`` block of the file is a Consensus value (that *replaces* covers, when given).

    Parsed on its own, with the file's prefixes, as the object of
    ``subject prop``.

    Raises
    ------
    ValueError
        When the block does not parse in isolation.
    """
    head = "".join(f"@prefix {label}: <{ns}> .\n" for label, ns in prefixes.items())
    g = Graph()
    try:
        g.parse(data=f"{head}<{subject}> <{prop}> {block} .", format="turtle")
    except Exception as exc:  # rdflib raises a variety of parser errors
        raise ValueError(f"block does not parse alone: {exc}") from exc
    return any(_is_consensus(g, node) and (replaces is None or replaces.covers(g, node))
               for node in g.objects(subject, prop))


def _block_indent(text: str, block: turtle_text.Frame) -> str | None:
    """Indent of the block's own predicate lines; ``None`` for a one-line block."""
    for token in block.predicates[1:]:
        indent = turtle_text.line_indent(text, token.start)
        if indent is not None:
            return indent
    return None


def _render_block(
    spelling: turtle_text.Spelling, block: _Block, inner: str | None, nl: str,
) -> str:
    """
    The ``[ ... ]`` text of the new Consensus BNode, laid out as rdflib does.

    ``a`` on the ``[`` line, the other predicates one per line at
    *inner* in IRI order, object-list continuations four spaces deeper,
    objects sorted; on one line when *inner* is ``None``.  A nested block
    is laid out the same way, :data:`_NESTED_INDENT` deeper.
    """
    nested = None if inner is None else inner + _NESTED_INDENT
    by_predicate: dict[str, list[Node]] = {}
    blocks: dict[str, list[str]] = {}
    for predicate, obj in block:
        objects = by_predicate.setdefault(str(predicate), [])
        if isinstance(obj, list):
            blocks.setdefault(str(predicate), []).append(_render_block(spelling, obj, nested, nl))
        else:
            objects.append(obj)
    rdf_type = str(RDF.type)
    ordered = sorted(by_predicate.items(), key=lambda item: (item[0] != rdf_type, item[0]))
    object_sep = ", " if inner is None else f",{nl}{inner}    "
    parts = [
        f"{spelling.iri(predicate)} "
        f"{object_sep.join([spelling.term(obj) for obj in sorted(objs)] + blocks.get(predicate, []))}"
        for predicate, objs in ordered
    ]
    predicate_sep = " ; " if inner is None else f" ;{nl}{inner}"
    return "[ " + predicate_sep.join(parts) + " ]"


def _splice_consensus(
    text: str, before: Graph, expected: Graph,
    subject: URIRef, prop: URIRef, qv: _Block,
    replaces: _Replaces | None = None,
) -> str | None:
    """
    *text* with the Consensus block of ``subject prop`` replaced or inserted.

    Located with :mod:`dynamat.ontology.turtle_text`:

    - **Replace**: the one ``[ ... ]`` block under ``subject prop`` that
      is a Consensus value *replaces* covers (by default any; with a
      bar-system tag, the block with the same tag, or an untagged one
      when asked) is swapped for the new block, at its own indent and
      line ending; the punctuation around it stays.
    - **Insert** (no such Consensus block yet, e.g. a new bar system
      beside another one's value): a ``prop [ ... ]`` line goes
      into the subject's statement (the one already holding ``prop``,
      else the first) in rdflib's predicate order, at the indent of a
      sibling block or the statement's predicate indent plus
      :data:`_NESTED_INDENT`; with no statement for the subject, a new
      one is appended at the end of the file.

    A missing ``@prefix`` the block needs is added in alphabetical
    position.

    Returns
    -------
    str or None
        The new text, which re-parses to a graph isomorphic to
        *expected*; ``None`` when the layout is not handled (the
        caller re-serializes): a tokenizer failure, a ``prop`` value
        written as a labelled ``_:b`` node (text blocks do not match the
        graph's blank nodes), more than one Consensus block to replace, a block
        that does not parse alone, or a failed isomorphism check.
    """
    try:
        frames = turtle_text.statements(text)
    except ValueError as exc:
        logger.debug(f"Consensus splice: {exc}")
        return None
    spelling = turtle_text.Spelling(text)
    prefixes = dict(spelling.prefixes)
    nl = turtle_text.file_newline(text)

    own = [
        frame for frame in frames
        if frame.subject is not None
        and turtle_text.resolve(frame.subject, prefixes) == str(subject)
    ]
    blocks = [
        (frame, block) for frame in own for token, block in frame.brackets
        if turtle_text.resolve(token.text, prefixes) == str(prop)
    ]
    if len(blocks) != sum(1 for o in before.objects(subject, prop) if isinstance(o, BNode)):
        logger.debug("Consensus splice: text blocks do not match the graph's blank nodes")
        return None
    try:
        consensus = [
            (frame, block) for frame, block in blocks
            if _block_is_consensus(text[block.start:block.end], prefixes, subject, prop, replaces)
        ]
    except ValueError as exc:
        logger.debug(f"Consensus splice: {exc}")
        return None
    if len(consensus) > 1:
        logger.debug("Consensus splice: more than one Consensus block")
        return None

    if consensus:
        block = consensus[0][1]
        line_nl = turtle_text.line_newline(text, block.start, nl)
        rendered = _render_block(spelling, qv, _block_indent(text, block), line_nl)
        edits = [(block.start, block.end, rendered)]
    elif own:
        frame = blocks[0][0] if blocks else own[0]
        inner = next(
            (indent for _, block in blocks if (indent := _block_indent(text, block))), None,
        )
        if inner is None:
            predicate_indent = next(
                (indent for token in frame.predicates
                 if (indent := turtle_text.line_indent(text, token.start))),
                None,
            )
            if predicate_indent is not None:
                inner = predicate_indent + _NESTED_INDENT
        line_nl = turtle_text.line_newline(text, frame.start, nl)
        rendered = _render_block(spelling, qv, inner, line_nl)
        edits = turtle_text.predicate_edits(
            text, frame, [(prop, f"{spelling.iri(prop)} {rendered}")], prefixes, nl,
        )
    else:
        rendered = _render_block(spelling, qv, _STATEMENT_BLOCK_INDENT, nl)
        statement = f"{spelling.iri(subject)} {spelling.iri(prop)} {rendered} ."
        lead = "" if not text or text.endswith("\n") else nl
        edits = [(len(text), len(text), f"{lead}{nl if text else ''}{statement}{nl}")]
    edits += turtle_text.prefix_edits(text, spelling, nl)

    new_text = turtle_text.apply_edits(text, edits)
    after = Graph()
    try:
        after.parse(data=new_text, format="turtle")
    except Exception as exc:  # rdflib raises a variety of parser errors
        logger.debug(f"Consensus splice: edited text does not parse: {exc}")
        return None
    if not isomorphic(after, expected):
        logger.debug("Consensus splice: edited graph is not the expected one")
        return None
    return new_text
