"""A test analysed on disk and a run that read it, for the kept-analyses tests.

Written as the export and the run writers do, without an ontology: the
processed CSV, the record that describes it, and the run's activity.
"""

from __future__ import annotations

from pathlib import Path

from rdflib import Graph, Literal
from rdflib.namespace import PROV, RDF, XSD

from dynamat.ontology import kept_analyses
from dynamat.ontology.payload_checksum import (
    DYN, digest_file, name_of_test, processed_file_name, write_checksum,
)
from dynamat.ontology.run_inputs import write_run_inputs

SPECIMEN_ID = "DYNML-SS316-0040"
TEST = "DYNML_SS316_0040_SHPBTest"
CSV_NAME = f"{TEST}_processed.csv"
V1, V2 = b"strain,stress\r\n0,1\r\n", b"strain,stress\r\n0,2\r\n"


def analyse(specimens: Path, content: bytes = V1, ended: str = "2026-12-19T10:15:00", *,
            specimen_id: str = SPECIMEN_ID, described: bool = True) -> dict[str, str]:
    """Write one analysis of a specimen's test; return its CSV's node -> checksum.

    ``described=False`` writes a record that says nothing of the file.
    """
    folder = specimens / specimen_id
    test = f"{specimen_id.replace('-', '_')}_SHPBTest"
    path = folder / "processed" / f"{test}_processed.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    digest = digest_file(path)
    node = DYN[processed_file_name(test, "csv", digest)]
    run = DYN[f"{test}_Analysis_{ended.replace('-', '').replace(':', '')}"]
    record = Graph()
    record.add((DYN[test], RDF.type, DYN.SHPBCompression))
    if described:
        record.add((DYN[test], DYN.hasAnalysis, run))
        record.add((run, RDF.type, DYN.SHPBAnalysisActivity))
        record.add((run, PROV.wasInformedBy, DYN[test]))
        record.add((run, PROV.endedAtTime, Literal(ended, datatype=XSD.dateTime)))
        record.add((DYN[test], DYN.hasAnalysisFile, node))
        record.add((node, RDF.type, DYN.AnalysisFile))
        record.add((node, DYN.hasFileName, Literal(path.name)))
        record.add((node, DYN.hasFilePath, Literal(f"processed/{path.name}", datatype=XSD.string)))
        record.add((node, PROV.wasGeneratedBy, run))
        write_checksum(record, node, digest)
        kept_analyses.add_kept_versions(record, DYN[test], folder)
    record.serialize(folder / f"{test}.ttl", format="turtle")
    return {str(node): digest}


def save_run(root: Path, files: dict[str, str], name: str = "JCFIT_SS316_001", *,
             activity: str = "", file_name: str = "") -> Path:
    """Write the activity record of a run that read *files*; return its folder."""
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    tests = [str(DYN[name_of_test(uri)]) for uri in files]
    graph = Graph()
    write_run_inputs(graph, DYN[activity or f"{name}_CalibActivity"], tests=tests, files=files,
                     analyses=[f"{test}_Analysis_20261219T101500" for test in tests])
    graph.serialize(folder / (file_name or f"{name}_calibration_activity.ttl"), format="turtle")
    return folder


def run_record(folder: Path) -> Graph:
    """A run's records as one graph."""
    graph = Graph()
    for path in sorted(folder.glob("*.ttl")):
        graph.parse(path, format="turtle")
    return graph
