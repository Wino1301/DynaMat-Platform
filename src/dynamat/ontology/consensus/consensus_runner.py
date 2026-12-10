"""
Consensus runner — query test TTL files, aggregate, and write consensus.

Role
----
Workflow layer of the consensus pipeline.  Scans elastic and specimen
test directories for measured properties, delegates aggregation to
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
Specimen scanning covers both specimen roots so tests on restricted
specimens contribute to their material's (restricted) consensus.

**A pulse shaper's rise time is kept per bar system** (since
2026-11-20): the rise time depends on the bars the shaper is used on, so
the tests are grouped by their ``dyn:hasIncidentBar`` and each group
gets its own Consensus value, tagged ``dyn:forIncidentBar <bar>``.
Tests that name no incident bar pool into one untagged value (the
pre-2026-11-20 shape).  When every contributing test names a bar, the
first tagged write replaces a stored untagged (pooled) value.

**An elastic test measures the bar wave speed only on independently
measured gauges.**  Its speed is ``(d_inc + d_trs) / lag``; when either
gauge's ``dyn:hasDistanceFromSpecimen`` was itself derived from test
timing at an assumed speed (typed ``dyn:DeterminedValue``; a value
written before roles: ``dc:source`` in :data:`DERIVED_DISTANCE_SOURCES`,
``"Experimental"`` or ``"Computed"``), the measured speed is that
assumption returned, so the test is left out
of the wave-speed consensus (it still counts for the pulse-shaper rise
time, which no gauge distance enters).  Ruled 2026-10-26, for the
June 2026 sessions whose distances were recovered from the ST1018
reflected lags and the elastic lags.

Ontology Terms
--------------
- ``dyn:SHPBCompression`` — test class scanned as the source of measured values
- ``dyn:hasMeasuredWaveSpeed`` — measured wave-speed value read from each test
- ``dyn:hasPulseRiseTime`` — measured rise-time value read from each test
- ``dyn:hasWaveSpeed`` — consensus target property on material individuals
- ``dyn:hasRiseTime`` — consensus target property on pulse-shaper individuals
- ``dyn:Material`` / ``dyn:PulseShaper`` — catalog classes of the two targets;
  name the canonical user file the consensus is written to
- ``dyn:hasIncidentBar`` — traversed to resolve a test's bar for material matching
- ``dyn:hasMaterial`` — links bar to material; lives in the ontology graph, not the test file
- ``dyn:hasIncidentStrainGauge`` / ``dyn:hasTransmissionStrainGauge`` and
  ``dyn:hasDistanceFromSpecimen`` — an elastic test's gauges and their
  distances, whose ``dc:source`` decides whether the test measures the
  wave speed (catalog entries; the ontology graph)
- ``dyn:hasPulseShaper`` — links test to pulse shaper for rise-time matching
- ``dyn:forIncidentBar`` — tags each per-bar-system rise-time Consensus
  value with the incident bar its tests used (``dyn:hasIncidentBar``)
- ``qudt:QuantityValue`` — BNode pattern for the consensus value written back
- ``dyn:DeterminedValue`` — value role of the consensus value written back
- ``qudt:numericValue`` — numeric payload of the consensus BNode
- ``qudt:standardUncertainty`` — the contributing tests' sample standard deviation (the standard error of the weighted mean is only logged)
- ``qudt:unit`` — ``unit:M-PER-SEC`` (wave speed) or ``unit:MicroSEC`` (rise time)
- ``qudt:hasQuantityKind`` — ``qkdv:Velocity`` or ``qkdv:Time``
- ``dc:source`` — provenance marker; only ``"Consensus"`` BNodes are replaced
- ``prov:wasDerivedFrom`` — link from consensus BNode to each contributing test URI

Related Modules
---------------
- :mod:`dynamat.ontology.consensus.aggregation` — pure-math aggregator consumed here.
- :mod:`dynamat.ontology.consensus.measured_tests` — reads the test files,
  each once and again only when it changed.
- :mod:`dynamat.config` — supplies ``ELASTIC_DIR``, ``specimen_roots()``,
  the user/restricted individuals dirs, and ``MIN_CONSENSUS_TESTS``.
- :mod:`dynamat.ontology.catalog` — ``locate_individual_file`` (the
  stored entry) and ``individual_output_path`` (the class's canonical
  file, export-control routed): the target-file rules, shared with the
  catalog editor and the headless catalog service.
- :mod:`dynamat.ontology.turtle_text` — finds the block's span in the
  file's text for the surgical write.
- :mod:`dynamat.mechanical.shpb.io.record_writer` — current caller;
  ``trigger_consensus`` invokes :meth:`ConsensusRunner.run` after a test
  is written (the SHPB export page and ``dynamat shpb analyze``).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Tuple

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.compare import isomorphic
from rdflib.namespace import RDF, XSD
from rdflib.term import Node

from ...config import config
from .. import turtle_text
from ..catalog import individual_output_path, locate_individual_file
from ..query.quantity_helpers import preferred_measurement
from ..value_roles import DETERMINED, role_of_node
from .aggregation import ConsensusResult, inverse_variance_weighted_mean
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

#: ``dc:source`` values of a gauge distance derived from test data (an
#: elastic shot's timing at an assumed wave speed), read on a distance
#: written before value roles; a typed one says so by
#: ``dyn:DeterminedValue``.  An elastic test on such a gauge does not
#: count toward the wave-speed consensus.  The words go when the stored
#: tree is backfilled with roles (the 8 pulse-lag distances become
#: Determined).
DERIVED_DISTANCE_SOURCES = frozenset({"Experimental", "Computed"})

# rdflib's layout: a statement's predicates at 4 spaces, the lines of a
# ``[ ... ]`` object under them at 12.  Used only when the file has no
# block of its own to copy the indent from.
_NESTED_INDENT = " " * 8
_STATEMENT_BLOCK_INDENT = " " * 12

# Consensus property name -> the measured property read from each test,
# the consensus value's unit and quantity kind, and the catalog class of
# the target individual, which names its canonical user file through
# ``catalog.individuals_filename`` (Material -> material_individuals.ttl,
# PulseShaper -> pulse_shaper_individuals.ttl).
_PROPERTY_CONFIG = {
    "hasWaveSpeed": {
        "measured_prop": DYN.hasMeasuredWaveSpeed,
        "unit": UNIT["M-PER-SEC"],
        "quantity_kind": QKDV.Velocity,
        "catalog_class": str(DYN.Material),
        "per_bar_system": False,
    },
    "hasRiseTime": {
        "measured_prop": DYN.hasPulseRiseTime,
        "unit": UNIT.MicroSEC,
        "quantity_kind": QKDV.Time,
        "catalog_class": str(DYN.PulseShaper),
        # One Consensus value per incident bar, tagged dyn:forIncidentBar.
        "per_bar_system": True,
    },
}

#: Tags a per-bar-system Consensus value with its incident bar.
BAR_SYSTEM_TAG = DYN.forIncidentBar

# What every runner reads of the test files.  Process-wide, not on a runner:
# a new one is built after each saved test.
_TESTS = MeasuredTestIndex()

#: One aggregable measurement: (value, uncertainty, test URI, incident bar URI or None).
_Measurement = Tuple[float, float, str, "str | None"]


class ConsensusRunner:
    """
    Query test files, aggregate measured values, write consensus QV BNodes.

    Workflow wrapper around :func:`inverse_variance_weighted_mean`.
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
    dynamat.ontology.consensus.aggregation.inverse_variance_weighted_mean :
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
        :func:`inverse_variance_weighted_mean` would consume.

        Parameters
        ----------
        individual_uri : str
            Full URI of the target individual (material or pulse shaper).
        property_name : str
            Consensus property name (``"hasWaveSpeed"`` or ``"hasRiseTime"``).
        bar_system : str or None, optional
            Incident bar URI: count only the tests on that bar (the
            per-bar-system rise time); ``None`` counts every test.

        Returns
        -------
        int
            Number of tests with an aggregable measured value for the
            property. A measurement is aggregable when its
            ``qudt:standardUncertainty`` is present and > 0 — non-positive
            uncertainties are filtered upstream in
            :meth:`_collect_measurements` so the count matches what the
            aggregator would actually consume.
        """
        return len(self._collect_measurements(individual_uri, property_name, bar_system))

    def run(
        self, individual_uri: str, property_name: str, bar_system: str | None = None,
    ) -> bool:
        """
        Run consensus aggregation for one property and write the result.

        Collects measurements, invokes
        :func:`inverse_variance_weighted_mean` with the platform-wide
        ``config.MIN_CONSENSUS_TESTS`` gate, and — on success — replaces
        any existing ``dc:source "Consensus"`` BNode on the catalog
        individual with the new value.  Any ``dc:source "Literature"``
        BNode present on the same property is left untouched.

        Parameters
        ----------
        individual_uri : str
            Full URI of the target catalog individual (material or
            pulse shaper).
        property_name : str
            Consensus property name; must be a key of ``_PROPERTY_CONFIG``
            (``"hasWaveSpeed"`` or ``"hasRiseTime"``).
        bar_system : str or None, optional
            For a per-bar-system property (the rise time): the incident
            bar whose Consensus value to update; ``None`` updates every
            bar system with enough tests (and the untagged value of the
            tests that name no bar).  Ignored for the wave speed.

        Returns
        -------
        bool
            ``True`` if a consensus BNode was written (any bar system);
            ``False`` if the
            property is unknown, fewer than ``config.MIN_CONSENSUS_TESTS``
            valid measurements were found, or no user-individuals file
            can take the value (see :meth:`_resolve_target_file`).
        """
        cfg = _PROPERTY_CONFIG.get(property_name)
        if cfg is None:
            logger.warning(f"Unknown consensus property: {property_name}")
            return False

        scanned = self._scan(individual_uri, property_name)
        if cfg["per_bar_system"]:
            groups: dict[str | None, list[Tuple[float, float, str]]] = {}
            for value, unc, test, bar in scanned:
                groups.setdefault(bar, []).append((value, unc, test))
            if bar_system is not None:
                groups = {bar_system: groups.get(bar_system, [])}
            # A stored untagged (pooled) value is superseded once every
            # test names its bar: the first tagged write replaces it.
            replace_untagged = not any(bar is None for *_, bar in scanned)
        else:
            groups = {None: [m[:3] for m in scanned]}
            replace_untagged = False

        target_file = None
        written = False
        for bar, measurements in sorted(groups.items(), key=lambda item: item[0] or ""):
            result = inverse_variance_weighted_mean(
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

            self._write_consensus(
                individual_uri=individual_uri,
                property_name=property_name,
                result=result,
                unit_uri=cfg["unit"],
                qkdv_uri=cfg["quantity_kind"],
                target_file=target_file,
                bar_system=bar,
                replace_untagged=replace_untagged,
            )
            written = True

            logger.info(
                f"Consensus written: {property_name} on "
                f"{individual_uri.split('#')[-1]}{where} = "
                f"{result.value:.4f} +/- {result.uncertainty:.4f} "
                f"(N={result.n_tests}; standard error of the mean "
                f"{result.standard_error:.4f})"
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
        ``Config.RESTRICTED_INDIVIDUALS_DIR``: its consensus carries
        ``prov:wasDerivedFrom`` links to restricted tests, so a stored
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
    ) -> List[Tuple[float, float, str]]:
        """Aggregable ``(value, uncertainty, test URI)`` measurements, of one bar system when given.

        *bar_system* (an incident bar URI) keeps the tests on that bar
        only; ``None`` keeps every test.  See :meth:`_scan`.
        """
        return [(value, unc, test) for value, unc, test, bar in self._scan(individual_uri, property_name)
                if bar_system is None or bar == bar_system]

    def _scan(self, individual_uri: str, property_name: str) -> List[_Measurement]:
        """Return the aggregable measured QV values of the stored tests.

        The tests come from the shared :class:`MeasuredTestIndex`, so a
        scan re-reads only the files that changed since the last one.
        ``_extract`` extracts every QV BNode tied to the target
        individual; this method then drops any measurement with
        non-positive uncertainty so the returned list is exactly what
        :func:`inverse_variance_weighted_mean` will keep. Filtering here
        — at the integration boundary both :meth:`count_tests` and
        :meth:`run` share — guarantees that ``count_tests`` matches the
        aggregable count, not the raw extracted count.

        Returns list of (value, uncertainty, test_uri, incident bar URI
        or ``None``) tuples.
        """
        cfg = _PROPERTY_CONFIG.get(property_name)
        if cfg is None:
            return []

        measured_prop = cfg["measured_prop"]

        # Determine which directories to scan
        if property_name == "hasWaveSpeed":
            scan_dirs = [config.ELASTIC_DIR]
        else:
            # Rise time: elastic + specimen tests (both specimen roots —
            # tests on export-controlled specimens contribute too; the
            # write side routes their consensus to the restricted file).
            scan_dirs = [config.ELASTIC_DIR, *config.specimen_roots()]

        measurements: List[_Measurement] = []
        for tests in _TESTS.tests(scan_dirs):
            measurements.extend(self._extract(tests, individual_uri, property_name, measured_prop))

        # Drop non-aggregable measurements (uncertainty <= 0). Matches the
        # filter inside ``inverse_variance_weighted_mean``; pre-filtering
        # here lets ``count_tests`` report the count that ``run`` will act on.
        return [m for m in measurements if m[1] > 0]

    def _extract(
        self,
        g: Graph,
        individual_uri: str,
        property_name: str,
        measured_prop: URIRef,
    ) -> List[_Measurement]:
        """The relevant measurements of one test file's graph (with each test's incident bar)."""
        results: List[_Measurement] = []

        for test_subj in g.subjects(RDF.type, DYN.SHPBCompression):
            # Check if this test references the target individual
            if not self._test_matches(g, test_subj, individual_uri, property_name):
                continue

            # Extract the measured QV BNode
            qv_bnode = g.value(test_subj, measured_prop)
            if qv_bnode is None:
                continue

            value = g.value(qv_bnode, QUDT.numericValue)
            unc = g.value(qv_bnode, QUDT.standardUncertainty)

            if value is None:
                continue

            try:
                val_f = float(value.toPython())
                unc_f = float(unc.toPython()) if unc is not None else 0.0
            except (TypeError, ValueError) as e:
                logger.debug(f"Skipping {test_subj}: {e}")
                continue

            bar = g.value(test_subj, DYN.hasIncidentBar)
            results.append((val_f, unc_f, str(test_subj), str(bar) if bar is not None else None))

        return results

    def _test_matches(
        self,
        g: Graph,
        test_subj: URIRef,
        individual_uri: str,
        property_name: str,
    ) -> bool:
        """Check if a test instance references the target individual."""
        target = URIRef(individual_uri)

        if property_name == "hasWaveSpeed":
            # Test -> hasIncidentBar -> bar -> hasMaterial -> target material
            inc_bar = g.value(test_subj, DYN.hasIncidentBar)
            if inc_bar is None:
                return False

            # The bar's hasMaterial triple may be in the ontology graph,
            # not in the test file.  Check both.
            bar_material = g.value(inc_bar, DYN.hasMaterial)
            if bar_material is None and self.om:
                bar_material = self.om.graph.value(inc_bar, DYN.hasMaterial)

            if bar_material is None or bar_material != target:
                return False
            derived = self._derived_gauge_distance(g, test_subj)
            if derived is not None:
                logger.info("%s left out of the wave-speed consensus: %s's distance is derived (%s)",
                            test_subj, *derived)
                return False
            return True

        elif property_name == "hasRiseTime":
            # Test -> hasPulseShaper -> target shaper
            shaper = g.value(test_subj, DYN.hasPulseShaper)
            return shaper is not None and shaper == target

        return False

    def _derived_gauge_distance(self, g: Graph, test_subj: URIRef) -> tuple[str, str] | None:
        """``(gauge, why)`` of the first of the test's gauges whose distance is derived, else ``None``.

        The gauge's ``dyn:hasDistanceFromSpecimen`` is read from the
        ontology graph (the catalog entry), else from the test file; of
        several, the one the readers take (a measured distance before a
        determined one, :func:`preferred_measurement`).  It is derived
        when typed ``dyn:DeterminedValue`` (*why* ``"Determined"``) or,
        written before roles, when its ``dc:source`` is in
        :data:`DERIVED_DISTANCE_SOURCES` (*why* the source word).
        """
        for prop in (DYN.hasIncidentStrainGauge, DYN.hasTransmissionStrainGauge):
            gauge = g.value(test_subj, prop)
            if gauge is None:
                continue
            for graph in ((self.om.graph, g) if self.om else (g,)):
                distances = list(graph.objects(gauge, DYN.hasDistanceFromSpecimen))
                if not distances:
                    continue
                distance = (preferred_measurement(graph, distances, DYN.hasDistanceFromSpecimen)
                            or distances[0])
                role = role_of_node(graph, distance)
                if role == DETERMINED:
                    return str(gauge), role
                source = graph.value(distance, DC.source)
                if role is None and source is not None and str(source) in DERIVED_DISTANCE_SOURCES:
                    return str(gauge), str(source)
                break
        return None

    def _write_consensus(
        self,
        individual_uri: str,
        property_name: str,
        result: ConsensusResult,
        unit_uri: URIRef,
        qkdv_uri: URIRef,
        target_file: Path,
        bar_system: str | None = None,
        replace_untagged: bool = False,
    ) -> None:
        """
        Write the consensus QV BNode into *target_file*, editing only its block.

        *bar_system* tags the value ``dyn:forIncidentBar <bar>`` (the
        per-bar-system rise time); the Consensus value replaced is the one
        with the same tag (untagged for ``None``), plus an untagged
        (pooled) one when *replace_untagged*.  Other bar systems' values
        stay.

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
        """
        individual_ref = URIRef(individual_uri)
        property_ref = DYN[property_name]
        qv: list[tuple[URIRef, Node]] = [
            (RDF.type, QUDT.QuantityValue),
            (RDF.type, DYN.DeterminedValue),
            (QUDT.numericValue, Literal(result.value, datatype=XSD.double)),
            (QUDT.unit, unit_uri),
            (QUDT.hasQuantityKind, qkdv_uri),
            (QUDT.standardUncertainty, Literal(result.uncertainty, datatype=XSD.double)),
            (DC.source, Literal("Consensus", datatype=XSD.string)),
            *((PROV.wasDerivedFrom, URIRef(test_uri)) for test_uri in result.test_uris),
        ]
        if bar_system is not None:
            qv.append((BAR_SYSTEM_TAG, URIRef(bar_system)))
        replaces = _Replaces(bar_system, replace_untagged)

        g = Graph()
        if not target_file.exists():
            target_file.parent.mkdir(parents=True, exist_ok=True)
            self._full_write(g, individual_ref, property_ref, qv, target_file, replaces)
            return

        raw = target_file.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = None
        g.parse(data=raw, format="turtle")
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
            return
        target_file.write_bytes(new_text.encode("utf-8"))

    def _full_write(
        self, g: Graph, individual_ref: URIRef, property_ref: URIRef,
        qv: list[tuple[URIRef, Node]], target_file: Path, replaces: _Replaces,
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
        qv: list[tuple[URIRef, Node]], replaces: _Replaces,
    ) -> None:
        """Drop the Consensus BNodes on the property *replaces* names from *g* and add one built from *qv*."""
        for qv_bnode in list(g.objects(individual_ref, property_ref)):
            if isinstance(qv_bnode, BNode) and _is_consensus(g, qv_bnode) and replaces.covers(g, qv_bnode):
                cls._remove_bnode_tree(g, qv_bnode)
                g.remove((individual_ref, property_ref, qv_bnode))
        bnode = BNode()
        g.add((individual_ref, property_ref, bnode))
        for predicate, obj in qv:
            g.add((bnode, predicate, obj))

    @staticmethod
    def _remove_bnode_tree(g: Graph, bnode: BNode) -> None:
        """Recursively remove all triples where *bnode* is the subject."""
        for _, _, obj in list(g.triples((bnode, None, None))):
            if isinstance(obj, BNode):
                ConsensusRunner._remove_bnode_tree(g, obj)
        g.remove((bnode, None, None))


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


def _render_qv(
    spelling: turtle_text.Spelling, qv: list[tuple[URIRef, Node]],
    inner: str | None, nl: str,
) -> str:
    """
    The ``[ ... ]`` text of the new Consensus BNode, laid out as rdflib does.

    ``a`` on the ``[`` line, the other predicates one per line at
    *inner* in IRI order, object-list continuations four spaces deeper,
    objects sorted; on one line when *inner* is ``None``.
    """
    by_predicate: dict[str, list[Node]] = {}
    for predicate, obj in qv:
        by_predicate.setdefault(str(predicate), []).append(obj)
    rdf_type = str(RDF.type)
    ordered = sorted(by_predicate.items(), key=lambda item: (item[0] != rdf_type, item[0]))
    object_sep = ", " if inner is None else f",{nl}{inner}    "
    parts = [
        f"{spelling.iri(predicate)} "
        f"{object_sep.join(spelling.term(obj) for obj in sorted(objs))}"
        for predicate, objs in ordered
    ]
    predicate_sep = " ; " if inner is None else f" ;{nl}{inner}"
    return "[ " + predicate_sep.join(parts) + " ]"


def _splice_consensus(
    text: str, before: Graph, expected: Graph,
    subject: URIRef, prop: URIRef, qv: list[tuple[URIRef, Node]],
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
        rendered = _render_qv(spelling, qv, _block_indent(text, block), line_nl)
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
        rendered = _render_qv(spelling, qv, inner, line_nl)
        edits = turtle_text.predicate_edits(
            text, frame, [(prop, f"{spelling.iri(prop)} {rendered}")], prefixes, nl,
        )
    else:
        rendered = _render_qv(spelling, qv, _STATEMENT_BLOCK_INDENT, nl)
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
