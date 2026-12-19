"""A computational run's inputs: the tests it rests on and the files it read.

Role
----
A run (a calibration, an ensemble, a bounds derivation, a simulation)
starts from SHPB tests.  A test is itself an activity, the shot, so the run
does not *use* it: it is informed by it, and it uses the processed file
that one analysis of the test made.  :func:`write_run_inputs` writes the
three links every run writer needs:

- ``prov:wasInformedBy`` -> each **test**, whatever version was read;
- ``prov:wasInformedBy`` -> the **analysis** that made the file it read;
- ``prov:used`` -> the **file**, with its checksum as read.

:func:`run_tests` reads the tests back, from a run written before
2026-12-19 too, which links them with ``prov:used``.  It is the only
reader to use for this: a run is also informed by other runs (an ensemble
by its members, a continued run by its parent), and follows none of them.
Qt-free.

Ontology Terms
--------------
- ``prov:wasInformedBy`` -- run -> test, run -> ``dyn:SHPBAnalysisActivity``
- ``prov:used`` / ``prov:qualifiedUsage`` -- run -> ``dyn:AnalysisFile``
  (:func:`~dynamat.ontology.payload_checksum.write_used_files`)

Related Modules
---------------
- :mod:`dynamat.ontology.payload_checksum` -- file names, checksums and the
  comparison of a run's files with those on disk
- :mod:`dynamat.ontology.query.reference_check` -- the delete guards, which
  look for the same two links to a test
- :mod:`dynamat.mechanical.shpb.io.record_writer` -- writes the analysis and
  the file nodes

Notes
-----
A run's own file says nothing about what its links point to, so a test is
recognised by its name: ``<specimen>_SHPBTest`` or
``ELASTIC_SHPB_<date>_<number>``, the two forms the test writer gives.

The file and the analysis of a test are left out when the caller does not
pass them; the link to the test itself is always written.

Public API
----------
- :func:`write_run_inputs` / :func:`run_tests` / :func:`is_test`
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

from rdflib import Graph, URIRef
from rdflib.namespace import PROV

from .payload_checksum import write_used_files

_TEST_NAME = re.compile(r"(?:\w+_SHPBTest|ELASTIC_SHPB_\d{8}_\d+)$")


def is_test(uri: str) -> bool:
    """Whether *uri* is named like an SHPB test, and not like its analysis or its files."""
    return _TEST_NAME.fullmatch(str(uri).rsplit("#", 1)[-1]) is not None


def write_run_inputs(
    graph: Graph, activity: URIRef, *, tests: Iterable[str],
    files: Mapping[str, str] | None = None, analyses: Iterable[str] = (),
) -> None:
    """
    Link a run to its tests, the analyses it read and their files.

    Parameters
    ----------
    graph : rdflib.Graph
        The run's graph; mutated.
    activity : URIRef
        The run.
    tests : iterable of str
        Full test URIs.
    files : mapping of str to str, optional
        File node URI -> checksum of the bytes that were read.
    analyses : iterable of str, optional
        Full URIs of the ``dyn:SHPBAnalysisActivity`` nodes that made
        *files*; empty entries are skipped.
    """
    for uri in (*tests, *analyses):
        if uri:
            graph.add((activity, PROV.wasInformedBy, URIRef(str(uri))))
    write_used_files(graph, activity, files or {})


def run_tests(graph: Graph, activity: URIRef) -> list[str]:
    """
    Return the tests a run rests on.

    Parameters
    ----------
    graph : rdflib.Graph
        The run's graph.
    activity : URIRef
        The run.

    Returns
    -------
    list of str
        Full test URIs, sorted.  Runs it was informed by, files, cards and
        meshes are not among them.
    """
    linked = {*graph.objects(activity, PROV.wasInformedBy), *graph.objects(activity, PROV.used)}
    return sorted(str(uri) for uri in linked if is_test(uri))
