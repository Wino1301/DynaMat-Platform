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
:meth:`ConsensusRunner._resolve_target_file`): export-controlled
materials → the restricted user-individuals file (local-only);
user-created individuals → the open user-individuals file; packaged
catalog individuals (bars, pulse shapers) → the in-package
``class_individuals/`` tree.  Specimen scanning covers both specimen
roots so tests on restricted specimens contribute to their material's
(restricted) consensus.

Ontology Terms
--------------
- ``dyn:SHPBCompression`` — test class scanned as the source of measured values
- ``dyn:hasMeasuredWaveSpeed`` — measured wave-speed value read from each test
- ``dyn:hasPulseRiseTime`` — measured rise-time value read from each test
- ``dyn:hasWaveSpeed`` — consensus target property on material individuals
- ``dyn:hasRiseTime`` — consensus target property on pulse-shaper individuals
- ``dyn:hasIncidentBar`` — traversed to resolve a test's bar for material matching
- ``dyn:hasMaterial`` — links bar to material; lives in the ontology graph, not the test file
- ``dyn:hasPulseShaper`` — links test to pulse shaper for rise-time matching
- ``qudt:QuantityValue`` — BNode pattern for the consensus value written back
- ``qudt:numericValue`` — numeric payload of the consensus BNode
- ``qudt:standardUncertainty`` — combined uncertainty from inverse-variance weighting
- ``qudt:unit`` — ``unit:M-PER-SEC`` (wave speed) or ``unit:MicroSEC`` (rise time)
- ``qudt:hasQuantityKind`` — ``qkdv:Velocity`` or ``qkdv:Time``
- ``dc:source`` — provenance marker; only ``"Consensus"`` BNodes are replaced
- ``prov:wasDerivedFrom`` — link from consensus BNode to each contributing test URI

Related Modules
---------------
- :mod:`dynamat.ontology.consensus.aggregation` — pure-math aggregator consumed here.
- :mod:`dynamat.config` — supplies ``ELASTIC_DIR``, ``specimen_roots()``,
  ``ONTOLOGY_DIR``, the user/restricted individuals dirs, and
  ``MIN_CONSENSUS_TESTS``.
- :mod:`dynamat.ontology.query.export_control` — flag lookup for the
  restricted-file routing branch.
- :mod:`dynamat.gui.widgets.shpb.pages.export_page` — current caller;
  invokes :meth:`ConsensusRunner.run` after a test export.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Tuple

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from ...config import config
from .aggregation import ConsensusResult, inverse_variance_weighted_mean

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

# Maps consensus property name -> (measured property on test, unit URI,
# quantity kind URI, scan dirs function, SPARQL link pattern)
_PROPERTY_CONFIG = {
    "hasWaveSpeed": {
        "measured_prop": DYN.hasMeasuredWaveSpeed,
        "unit": UNIT["M-PER-SEC"],
        "quantity_kind": QKDV.Velocity,
        "target_file": "material_individuals.ttl",
    },
    "hasRiseTime": {
        "measured_prop": DYN.hasPulseRiseTime,
        "unit": UNIT.MicroSEC,
        "quantity_kind": QKDV.Time,
        "target_file": "mechanical_testing_individuals.ttl",
    },
}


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
        self, individual_uri: str, property_name: str,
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
        measurements = self._collect_measurements(individual_uri, property_name)
        return len(measurements)

    def run(
        self, individual_uri: str, property_name: str,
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

        Returns
        -------
        bool
            ``True`` if a consensus BNode was written; ``False`` if the
            property is unknown or fewer than
            ``config.MIN_CONSENSUS_TESTS`` valid measurements were found.
        """
        cfg = _PROPERTY_CONFIG.get(property_name)
        if cfg is None:
            logger.warning(f"Unknown consensus property: {property_name}")
            return False

        measurements = self._collect_measurements(individual_uri, property_name)

        result = inverse_variance_weighted_mean(
            measurements,
            min_tests=config.MIN_CONSENSUS_TESTS,
        )

        if result is None:
            logger.info(
                f"Consensus skipped for {property_name} on "
                f"{individual_uri} — {len(measurements)} measurements "
                f"(need {config.MIN_CONSENSUS_TESTS})"
            )
            return False

        target_file = self._resolve_target_file(individual_uri, cfg["target_file"])

        self._write_consensus(
            individual_uri=individual_uri,
            property_name=property_name,
            result=result,
            unit_uri=cfg["unit"],
            qkdv_uri=cfg["quantity_kind"],
            target_file=target_file,
        )

        logger.info(
            f"Consensus written: {property_name} on "
            f"{individual_uri.split('#')[-1]} = "
            f"{result.value:.4f} +/- {result.uncertainty:.4f} "
            f"(N={result.n_tests})"
        )
        return True

    # ── Private helpers ──────────────────────────────────────────────────

    def _resolve_target_file(self, individual_uri: str, filename: str) -> Path:
        """Pick the catalog file the consensus BNode must be written to.

        Routing, in priority order:

        1. **Export-controlled individual** → the restricted user file
           (``Config.RESTRICTED_INDIVIDUALS_DIR / filename``).  Consensus
           on a controlled material carries ``prov:wasDerivedFrom`` test
           URIs — it must never leave the local-only tree.
        2. **User-created individual** (subject present in the open
           user file) → ``Config.USER_INDIVIDUALS_DIR / filename``.
           Writing user-material consensus into the packaged
           ``class_individuals/`` tree would put lab-derived data into
           the code repository (which is mirrored publicly).
        3. **Packaged catalog individual** (bars, pulse shapers, shipped
           materials) → ``Config.ONTOLOGY_DIR / class_individuals /
           filename`` — the pre-existing behaviour.
        """
        from dynamat.ontology.query.export_control import (
            is_material_export_controlled,
        )

        if is_material_export_controlled(self.om, individual_uri):
            return config.RESTRICTED_INDIVIDUALS_DIR / filename

        user_file = config.USER_INDIVIDUALS_DIR / filename
        if user_file.exists():
            try:
                g = Graph()
                g.parse(user_file, format="turtle")
                if (URIRef(individual_uri), None, None) in g:
                    return user_file
            except Exception as e:
                logger.warning(
                    f"Could not parse {user_file} while routing consensus: {e}"
                )

        return config.ONTOLOGY_DIR / "class_individuals" / filename

    def _collect_measurements(
        self, individual_uri: str, property_name: str,
    ) -> List[Tuple[float, float, str]]:
        """Scan test TTL files and return aggregable measured QV values.

        ``_extract_from_file`` extracts every QV BNode tied to the target
        individual; this method then drops any measurement with
        non-positive uncertainty so the returned list is exactly what
        :func:`inverse_variance_weighted_mean` will keep. Filtering here
        — at the integration boundary both :meth:`count_tests` and
        :meth:`run` share — guarantees that ``count_tests`` matches the
        aggregable count, not the raw extracted count.

        Returns list of (value, uncertainty, test_uri) tuples.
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

        measurements: List[Tuple[float, float, str]] = []

        for scan_dir in scan_dirs:
            if not scan_dir.exists():
                continue

            for folder in sorted(scan_dir.iterdir()):
                if not folder.is_dir():
                    continue

                for ttl_file in folder.glob("*.ttl"):
                    results = self._extract_from_file(
                        ttl_file, individual_uri, property_name,
                        measured_prop,
                    )
                    measurements.extend(results)

        # Drop non-aggregable measurements (uncertainty <= 0). Matches the
        # filter inside ``inverse_variance_weighted_mean``; pre-filtering
        # here lets ``count_tests`` report the count that ``run`` will act on.
        return [m for m in measurements if m[1] > 0]

    def _extract_from_file(
        self,
        ttl_file: Path,
        individual_uri: str,
        property_name: str,
        measured_prop: URIRef,
    ) -> List[Tuple[float, float, str]]:
        """Parse a single test TTL and extract relevant measurements."""
        results: List[Tuple[float, float, str]] = []

        try:
            g = Graph()
            g.parse(ttl_file, format="turtle")

            for test_subj in g.subjects(RDF.type, DYN.SHPBCompression):
                # Check if this test references the target individual
                if not self._test_matches(
                    g, test_subj, individual_uri, property_name
                ):
                    continue

                # Extract the measured QV BNode
                qv_bnode = g.value(test_subj, measured_prop)
                if qv_bnode is None:
                    continue

                value = g.value(qv_bnode, QUDT.numericValue)
                unc = g.value(qv_bnode, QUDT.standardUncertainty)

                if value is None:
                    continue

                val_f = float(value.toPython())
                unc_f = float(unc.toPython()) if unc is not None else 0.0

                results.append((val_f, unc_f, str(test_subj)))

        except Exception as e:
            logger.debug(f"Skipping {ttl_file}: {e}")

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

            return bar_material is not None and bar_material == target

        elif property_name == "hasRiseTime":
            # Test -> hasPulseShaper -> target shaper
            shaper = g.value(test_subj, DYN.hasPulseShaper)
            return shaper is not None and shaper == target

        return False

    def _write_consensus(
        self,
        individual_uri: str,
        property_name: str,
        result: ConsensusResult,
        unit_uri: URIRef,
        qkdv_uri: URIRef,
        target_file: Path,
    ) -> None:
        """Write consensus QV BNode to the target individual's TTL file."""
        g = Graph()
        g.parse(target_file, format="turtle")

        individual_ref = URIRef(individual_uri)
        property_ref = DYN[property_name]

        # Remove existing Consensus BNode (keep Literature)
        for qv_bnode in list(g.objects(individual_ref, property_ref)):
            if not isinstance(qv_bnode, BNode):
                continue
            source = g.value(qv_bnode, DC.source)
            if source is not None and str(source) == "Consensus":
                self._remove_bnode_tree(g, qv_bnode)
                g.remove((individual_ref, property_ref, qv_bnode))

        # Write new Consensus BNode
        bnode = BNode()
        g.add((individual_ref, property_ref, bnode))
        g.add((bnode, RDF.type, QUDT.QuantityValue))
        g.add((bnode, QUDT.numericValue,
               Literal(result.value, datatype=XSD.double)))
        g.add((bnode, QUDT.unit, unit_uri))
        g.add((bnode, QUDT.hasQuantityKind, qkdv_uri))
        g.add((bnode, QUDT.standardUncertainty,
               Literal(result.uncertainty, datatype=XSD.double)))
        g.add((bnode, DC.source, Literal("Consensus")))

        for test_uri in result.test_uris:
            g.add((bnode, PROV.wasDerivedFrom, URIRef(test_uri)))

        g.serialize(target_file, format="turtle")

    @staticmethod
    def _remove_bnode_tree(g: Graph, bnode: BNode) -> None:
        """Recursively remove all triples where *bnode* is the subject."""
        for _, _, obj in list(g.triples((bnode, None, None))):
            if isinstance(obj, BNode):
                ConsensusRunner._remove_bnode_tree(g, obj)
        g.remove((bnode, None, None))
