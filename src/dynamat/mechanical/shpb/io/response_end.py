"""
The operator's end of an SHPB response: one index, read the same way everywhere.

Role
----
An SHPB segment (25 000 samples at the lab's sampling) holds more than the
specimen's response: the unloading, the points after a failure, a later
wave.  The operator marks where the response ends on the alignment page,
``dyn:hasResponseEndIndex`` on the test's ``dyn:AlignmentParams``: a sample
index on the incident segment, the aligned frame (the alignment never shifts
the incident, so one index ends all three pulses), **exclusive** like a
``dyn:PulseWindow`` end: the response is the samples before it.  Absent, the
response is the whole segment.

The processed series keep the whole segment.  Every consumer cuts its view
with the helpers here, so none of them reads the index its own way:

- in an analysis (the wizard's results page, the trust card, the acceptance
  checks, the run report): :func:`response_end_of` on the alignment form
  data, through :func:`dynamat.mechanical.shpb.pipeline.response_end`, and
  :func:`cut_results` on the calculation results;
- off a saved record (the Visualize tab, the LS-DYNA boundary curve, the
  simulation overlay, the calibration loader, the shot predictor's
  recorded tests): :func:`read_response_end` on the test graph, or
  :func:`response_end_for_processed` next to a processed file.

Ontology Terms
--------------
- ``dyn:hasAlignmentParams`` -- test -> its ``dyn:AlignmentParams``
- ``dyn:hasResponseEndIndex`` -- the index (``xsd:integer``)
- ``dyn:hasCenteredSegmentPoints`` -- the segment length it was set in
  (:data:`SEGMENT_POINTS_COPY`)

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.pipeline` -- :func:`response_end`,
  :func:`response_end_problem`, :func:`response_results`; its
  ``_finish_alignment`` clears an index set in another segment length
- :mod:`dynamat.mechanical.shpb.metrics.evaluator` -- ``response_end_idx``

Public API
----------
- :data:`RESPONSE_END` / :data:`SEGMENT_POINTS_COPY`
- :func:`response_end_of`
- :func:`cut_results` / :func:`cut_frame`
- :func:`read_response_end` / :func:`response_end_for_ttl`
- :func:`test_ttl_of_processed` / :func:`response_end_for_processed`
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from rdflib import Graph, URIRef

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

DYN_NS = "https://dynamat.utep.edu/ontology#"

#: The operator's end of the response, on ``dyn:AlignmentParams``.
RESPONSE_END = DYN_NS + "hasResponseEndIndex"
#: The segment length of the last alignment, on ``dyn:AlignmentParams``: the frame the end was set in.
SEGMENT_POINTS_COPY = DYN_NS + "hasCenteredSegmentPoints"

_HAS_ALIGNMENT = URIRef(DYN_NS + "hasAlignmentParams")
_RESPONSE_END = URIRef(RESPONSE_END)

# The processed file's name: ``{test_id}_processed.{csv,parquet}`` under the
# specimen's processed/ folder, beside ``{test_id}.ttl`` one level up.
_PROCESSED_SUFFIX = "_processed"


def response_end_of(form: Mapping[str, Any] | None) -> int | None:
    """
    The end index an alignment form holds, or ``None`` (the whole segment).

    Parameters
    ----------
    form : mapping or None
        ``dyn:AlignmentParams`` form data, keyed by full property URI (the
        local name ``hasResponseEndIndex`` is accepted too).

    Returns
    -------
    int or None
        The index; ``None`` when absent, empty or not positive (an
        untouched form field holds 0, which is "no end").
    """
    if not form:
        return None
    value = form.get(RESPONSE_END, form.get("hasResponseEndIndex"))
    if value is None or value == "":
        return None
    end = int(round(float(value)))
    return end if end > 0 else None


def cut_results(results: Mapping[str, Any] | None, end: int | None) -> dict[str, Any]:
    """
    The response view of an analysis's results: every series cut at *end*.

    A series is an array as long as the segment (the longest array in
    *results*); scalars and shorter arrays (an uncertainty, the
    transmission coefficient) pass through.

    Parameters
    ----------
    results : mapping or None
        ``state.calculation_results`` or ``state.calculation_results_si``.
    end : int or None
        Exclusive end index; ``None`` returns a copy of *results*.

    Returns
    -------
    dict
        The same keys.
    """
    results = dict(results or {})
    if end is None:
        return results
    lengths = [len(v) for v in results.values() if isinstance(v, (np.ndarray, list)) and len(v) > 1]
    if not lengths:
        return results
    segment = max(lengths)
    return {key: (value[:end] if isinstance(value, (np.ndarray, list)) and len(value) == segment else value)
            for key, value in results.items()}


def cut_frame(frame: pd.DataFrame, end: int | None) -> pd.DataFrame:
    """
    The rows of a processed frame before *end* (all of them when ``None``).

    Parameters
    ----------
    frame : pandas.DataFrame
        A processed file's rows, one per segment sample.
    end : int or None
        Exclusive end index.

    Returns
    -------
    pandas.DataFrame
    """
    return frame if end is None else frame.iloc[:end]


def read_response_end(graph: Graph, test: URIRef | str | None = None) -> int | None:
    """
    The end index a test graph records, or ``None``.

    Parameters
    ----------
    graph : rdflib.Graph
        A test record (or a graph holding it).
    test : URIRef or str, optional
        The test; ``None`` reads the first ``dyn:hasAlignmentParams`` link
        found (a test file holds one test).

    Returns
    -------
    int or None
    """
    subjects = [URIRef(str(test))] if test is not None else list(graph.subjects(_HAS_ALIGNMENT, None))
    for subject in subjects:
        for align in graph.objects(subject, _HAS_ALIGNMENT):
            value = graph.value(align, _RESPONSE_END)
            if value is not None:
                return response_end_of({RESPONSE_END: value.toPython()})
    return None


def response_end_for_ttl(ttl_path: Path | str) -> int | None:
    """
    The end index a test TTL records; ``None`` when it has none or cannot be read.

    Parameters
    ----------
    ttl_path : Path or str
        A ``*_SHPBTest.ttl``.

    Returns
    -------
    int or None
    """
    path = Path(ttl_path)
    if not path.exists():
        return None
    try:
        graph = Graph().parse(path, format="turtle")
    except Exception as exc:  # an unreadable record shows the whole segment, loudly
        logger.warning("Cannot read the response end from %s: %s", path, exc)
        return None
    return read_response_end(graph)


def test_ttl_of_processed(processed_path: Path | str) -> Path:
    """
    The test TTL beside a processed file.

    Parameters
    ----------
    processed_path : Path or str
        ``<specimen>/processed/{test_id}_processed.{csv,parquet}``.

    Returns
    -------
    Path
        ``<specimen>/{test_id}.ttl``.
    """
    path = Path(processed_path)
    stem = path.stem[: -len(_PROCESSED_SUFFIX)] if path.stem.endswith(_PROCESSED_SUFFIX) else path.stem
    return path.parent.parent / f"{stem}.ttl"


def response_end_for_processed(processed_path: Path | str) -> int | None:
    """
    The end index of the test a processed file belongs to.

    Parameters
    ----------
    processed_path : Path or str
        ``<specimen>/processed/{test_id}_processed.{csv,parquet}``.

    Returns
    -------
    int or None
        ``None`` when the test records none (or its TTL is missing).
    """
    return response_end_for_ttl(test_ttl_of_processed(processed_path))
