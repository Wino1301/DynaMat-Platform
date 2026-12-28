"""SHACL tests for the SHPB simulation activity/result/artifact shapes.

Pins the P1 ontology of the LS-DYNA Run Package (see the
project_lsdyna_run_package memory): the Activity/Artifact-aligned
simulation vocabulary that superseded the legacy ``dyn:Simulation``
class, deprecated 2026-06-12 and removed from ``DynaMat_core.ttl``
2026-09-22.

- ``SHPBSimulationActivityShape`` requires at least one ``prov:used``
  input and at least one emitted ``dyn:hasAnalysisFile``; bounds the
  generated result (which must be a ``dyn:SHPBSimulationResult``), the
  solver / material-model links, the processor
  count (>= 1), and the status enum.
- ``SHPBSimulationResultShape`` bounds the back-link + result files.
- ``dyn:SHPBSimulationArtifact`` inherits ``dyn:AnalysisFileShape``
  (``dyn:hasFilePath`` + ``dyn:hasFileFormat`` required).

The operator (``dyn:hasUser``) and the creation stamps are required by
``dyn:ActivityShape`` / ``dyn:ProvenanceStampRequiredShape`` in
``core_shapes.ttl``, which this module's shapes graph does not load;
``tests/ontology/shapes/test_provenance_stamp_shape.py`` covers them.

Tests run ``pyshacl`` against a minimal in-memory data graph; the shapes
graph unions the new shapes with the class hierarchy
(``simulation_activity_class.ttl`` for the SHPBSimulation* subClassOf
axioms, ``data_series_class.ttl`` for ``dyn:AnalysisFile``) plus the
inherited ``AnalysisFileShape`` (``data_series_shapes.ttl``) and
``QuantityValueShape`` (``qudt_shapes.ttl``).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

DYN = Namespace("https://dynamat.utep.edu/ontology#")
PROV = Namespace("http://www.w3.org/ns/prov#")

_ROOT = Path(__file__).resolve().parents[3] / "src" / "dynamat" / "ontology"
_SHAPES_DIR = _ROOT / "shapes"
_CLASS_DIR = _ROOT / "class_properties"


@pytest.fixture(scope="module")
def shapes_graph():
    """New shapes + class hierarchy + inherited AnalysisFile / QV shapes."""
    g = Graph()
    g.parse(str(_SHAPES_DIR / "simulation_activity_shapes.ttl"), format="turtle")
    g.parse(str(_CLASS_DIR / "simulation_activity_class.ttl"), format="turtle")
    g.parse(str(_CLASS_DIR / "data_series_class.ttl"), format="turtle")
    g.parse(str(_SHAPES_DIR / "data_series_shapes.ttl"), format="turtle")
    g.parse(str(_SHAPES_DIR / "qudt_shapes.ttl"), format="turtle")
    return g


def _validate(data_graph: Graph, shapes_graph: Graph) -> bool:
    from pyshacl import validate
    conforms, _, _ = validate(
        data_graph=data_graph, shacl_graph=shapes_graph,
        inference=None, advanced=True,
    )
    return conforms


def _artifact(g: Graph, name: str, fmt: str = "KFILE") -> URIRef:
    """A valid SHPBSimulationArtifact (satisfies AnalysisFileShape).

    Typed as both the concrete subclass and ``dyn:AnalysisFile`` directly
    so the ``sh:class dyn:AnalysisFile`` constraints resolve without
    relying on rdfs-subclass inference (the production validator loads the
    full ontology, which carries the subClassOf axiom; here we type the
    node directly, mirroring the geometry-design shape tests).
    """
    ref = DYN[name]
    g.add((ref, RDF.type, DYN.SHPBSimulationArtifact))
    g.add((ref, RDF.type, DYN.AnalysisFile))
    g.add((ref, DYN.hasFilePath, Literal(f"{name}.k", datatype=XSD.string)))
    g.add((ref, DYN.hasFileFormat, Literal(fmt, datatype=XSD.string)))
    return ref


def _activity(
    name: str = "SimRun",
    *,
    used: tuple[URIRef, ...] = (DYN.MeshInstance_1,),
    with_artifact: bool = True,
    result: URIRef | None = None,
    status: str | None = None,
    processor_count: int | None = None,
) -> Graph:
    g = Graph()
    s = DYN[name]
    g.add((s, RDF.type, DYN.SHPBSimulationActivity))
    for u in used:
        g.add((s, PROV.used, u))
    if with_artifact:
        g.add((s, DYN.hasAnalysisFile, _artifact(g, f"{name}_KFile")))
    if result is not None:
        g.add((s, PROV.generated, result))
    if status is not None:
        # Plain string literal (xsd:string implied) — matches the sh:in
        # enum list + what rdf_core emits for a Python str.
        g.add((s, DYN.hasSimulationStatus, Literal(status)))
    if processor_count is not None:
        g.add((s, DYN.hasProcessorCount, Literal(processor_count, datatype=XSD.integer)))
    return g


class TestSHPBSimulationActivityShape:

    def test_minimal_conforms(self, shapes_graph):
        # One prov:used input + one emitted artifact is the floor.
        assert _validate(_activity(), shapes_graph) is True

    def test_full_conforms(self, shapes_graph):
        g = Graph()
        s = DYN.SimRun_full
        g.add((s, RDF.type, DYN.SHPBSimulationActivity))
        # Inputs (mesh, material card, file, batch) are used; the test and
        # its analysis are activities, they inform.
        for u in (DYN.MeshInstance_1, DYN.JCCard_1, DYN.SHPBTest_1_processed_parquet_aaaaaaaa,
                  DYN.BATCH_SS316_A356):
            g.add((s, PROV.used, u))
        for u in (DYN.SHPBTest_1, DYN.SHPBTest_1_Analysis_20261219T101500):
            g.add((s, PROV.wasInformedBy, u))
        result = DYN.SimResult_full
        g.add((result, RDF.type, DYN.SHPBSimulationResult))
        g.add((s, PROV.generated, result))
        g.add((s, DYN.hasAnalysisFile, _artifact(g, "SimRun_full_KFile")))
        g.add((s, DYN.hasSoftwareModel, DYN.LSDYNA_Solver))
        g.add((s, DYN.hasSolverVersion, Literal("smp d R14", datatype=XSD.string)))
        g.add((s, DYN.hasSolverRevision, Literal("R14.1.1-8-g2ef819c24f", datatype=XSD.string)))
        g.add((s, DYN.hasSolverPrecision, Literal("Double precision (I8R8)", datatype=XSD.string)))
        g.add((s, DYN.hasMaterialModel, DYN.JohnsonCook_SS316L))
        g.add((s, DYN.hasProcessorCount, Literal(24, datatype=XSD.integer)))
        g.add((s, DYN.hasSimulationStatus, Literal("Completed")))
        g.add((s, DYN.hasUser, DYN.User_Test))
        g.add((s, PROV.startedAtTime, Literal("2026-06-12T12:00:00+00:00", datatype=XSD.dateTime)))
        assert _validate(g, shapes_graph) is True

    def test_no_used_violates(self, shapes_graph):
        assert _validate(_activity(used=()), shapes_graph) is False

    def test_no_analysis_file_violates(self, shapes_graph):
        assert _validate(_activity(with_artifact=False), shapes_graph) is False

    def test_bad_status_violates(self, shapes_graph):
        assert _validate(_activity(status="Bogus"), shapes_graph) is False

    def test_valid_status_conforms(self, shapes_graph):
        assert _validate(_activity(status="Running"), shapes_graph) is True

    def test_zero_processors_violates(self, shapes_graph):
        assert _validate(_activity(processor_count=0), shapes_graph) is False

    @pytest.mark.parametrize("pred", [DYN.hasSolverVersion, DYN.hasSolverRevision,
                                      DYN.hasSolverPrecision])
    def test_one_solver_build_per_run(self, shapes_graph, pred):
        g = _activity()
        s = next(g.subjects(RDF.type, DYN.SHPBSimulationActivity))
        g.add((s, pred, Literal("R14", datatype=XSD.string)))
        assert _validate(g, shapes_graph) is True
        g.add((s, pred, Literal("R15", datatype=XSD.string)))
        assert _validate(g, shapes_graph) is False

    def test_generated_must_be_result(self, shapes_graph):
        # prov:generated pointing at a non-SHPBSimulationResult node fails
        # the sh:class constraint.
        g = _activity(name="SimRun_badgen")
        bogus = DYN.NotAResult
        g.add((bogus, RDF.type, DYN.Entity))
        g.add((DYN.SimRun_badgen, PROV.generated, bogus))
        assert _validate(g, shapes_graph) is False


class TestSHPBSimulationResultShape:

    def test_result_with_csv_conforms(self, shapes_graph):
        g = Graph()
        r = DYN.SimResult_1
        g.add((r, RDF.type, DYN.SHPBSimulationResult))
        g.add((r, PROV.wasGeneratedBy, DYN.SimRun_1))
        g.add((r, DYN.hasAnalysisFile, _artifact(g, "SimResult_1_CSV", fmt="CSV")))
        assert _validate(g, shapes_graph) is True

    def test_bare_result_conforms(self, shapes_graph):
        # Result files are optional (pre-post-process) — a bare result node
        # with just a back-link is valid.
        g = Graph()
        r = DYN.SimResult_bare
        g.add((r, RDF.type, DYN.SHPBSimulationResult))
        g.add((r, PROV.wasGeneratedBy, DYN.SimRun_2))
        assert _validate(g, shapes_graph) is True
