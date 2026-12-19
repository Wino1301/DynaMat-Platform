"""
Tests for :mod:`dynamat.ontology.run_inputs`: a run's links to its tests and files.

Validates that:
- a test is recognised by name, and neither its analysis, its files, a
  calibration run, a card nor a mesh is taken for one;
- :func:`write_run_inputs` informs the run by each test and analysis, uses
  each file with its checksum, never uses a test, and leaves out what the
  caller does not give;
- :func:`run_tests` reads the same tests from a new run and from one
  written before 2026-12-19, and never the members of an ensemble or the
  parent of a continued run.

Ontology Terms
--------------
- ``prov:wasInformedBy`` / ``prov:used`` / ``prov:qualifiedUsage``
- ``dyn:hasChecksum``
"""

from __future__ import annotations

import pytest
from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import PROV

from dynamat.ontology.payload_checksum import digest_bytes, processed_file_name, read_used_files
from dynamat.ontology.run_inputs import is_test, run_tests, write_run_inputs

DYN = Namespace("https://dynamat.utep.edu/ontology#")
RUN = DYN.JCPINN_SS316_001_Calib
TEST_A, TEST_B = str(DYN.DYNML_SS316_0040_SHPBTest), str(DYN.DYNML_SS316_0041_SHPBTest)
DIGEST = digest_bytes(b"processed")
FILE_A = str(DYN[processed_file_name("DYNML_SS316_0040_SHPBTest", "csv", DIGEST)])
ANALYSIS_A = f"{TEST_A}_Analysis_20261219T103005"


@pytest.mark.parametrize("name, expected", [
    ("DYNML_SS316_0040_SHPBTest", True),
    ("ELASTIC_SHPB_20261120_0145", True),
    ("DYNML_SS316_0040_SHPBTest_Analysis_20261219T103005", False),
    ("ELASTIC_SHPB_20261120_0145_Analysis_20261219T103005", False),
    ("DYNML_SS316_0040_SHPBTest_processed_csv_1f0c9a3e", False),
    ("DYNML_SS316_0040", False),
    ("JCPINN_SS316_001_Calib", False),
    ("JCPINN_SS316_001_CalibCard", False),
    ("DYNML_SS316_0040_FEA_Mesh", False),
])
def test_is_test(name, expected):
    assert is_test(str(DYN[name])) is expected


def test_links_of_a_run():
    graph = Graph()
    write_run_inputs(graph, RUN, tests=[TEST_A, TEST_B], files={FILE_A: DIGEST}, analyses=[ANALYSIS_A, ""])
    assert {str(o) for o in graph.objects(RUN, PROV.wasInformedBy)} == {TEST_A, TEST_B, ANALYSIS_A}
    assert {str(o) for o in graph.objects(RUN, PROV.used)} == {FILE_A}
    assert read_used_files(graph, RUN) == {FILE_A: DIGEST}
    assert run_tests(graph, RUN) == [TEST_A, TEST_B]


def test_a_test_without_a_file_is_still_named():
    graph = Graph()
    write_run_inputs(graph, RUN, tests=[TEST_A])
    assert run_tests(graph, RUN) == [TEST_A] and len(graph) == 1


def test_reads_a_run_that_used_its_tests():
    """An ensemble written before 2026-12-19, continued from another run."""
    graph = Graph()
    for uri in (TEST_B, TEST_A, str(DYN.JCPINN_SS316_001_CalibCard)):
        graph.add((RUN, PROV.used, URIRef(uri)))
    for member in (DYN.JCPINN_SS316_600_Calib, DYN.JCPINN_SS316_601_Calib):
        graph.add((RUN, PROV.wasInformedBy, member))
        graph.add((member, PROV.used, DYN.DYNML_SS316_0099_SHPBTest))
    assert run_tests(graph, RUN) == [TEST_A, TEST_B]
