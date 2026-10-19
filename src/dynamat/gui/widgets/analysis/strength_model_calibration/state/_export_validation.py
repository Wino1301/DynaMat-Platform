"""Headless SHACL validation of an export tree — shared by page, worker, campaign.

Role
----
The SHACL pass that gates every calibration export, in its **merged-
tree partial-graph** form — the only form that is both correct and
fast against a loaded application session:

1. Parse every TTL under the tree and merge them into ONE graph, so
   cross-file references (parameter card → activity) resolve to
   fully-populated subjects instead of type-only stubs whose missing
   property triples fire every ``sh:minCount`` (the spurious-
   violation mode that once pushed a 3-seed export to 30 minutes).
2. Augment with :func:`augment_with_external_types` — type-only stubs
   for *catalog* URIs the tree references (materials, methods, DQV
   metrics) pulled from the ontology graph.
3. Validate ONCE via :meth:`InputContract.validate_graph` with
   ``merge_ontology=False`` + ``scope_subjects``.  This is the
   load-bearing choice: the default full-ontology merge turns every
   catalog individual into a SHACL focus node, and an application
   session's ontology graph GROWS as instance data loads (13 k
   triples fresh → 133 k after one dataset load), which measured
   587 s on a 2-file export in 2026-08-03 and 373 s again when the
   seed campaign's first cut of this module regressed to the
   merge path (2026-08-10).  With the fast path the same tree
   validates in seconds regardless of session history.
4. Attribute violations back to files by subject/BNode lookup;
   unattributable ones (catalog individuals) are dropped — the
   ``scope_subjects`` filter already removes most.

**It fails closed.**  A file that does not parse, and every file when
the validator itself crashes, gets a violation naming the error, so no
caller exports a tree the gate did not check.  Until 2026-10-19 both
were silent: an unparseable file was left out of the results and a
crash returned all-conforming results.

History: the per-file-with-closure helpers below
(:func:`build_type_index` / :func:`augment_with_cross_refs`) are the
Export page's earlier algorithm, kept for its tests and any
per-file caller; the tree entry point stopped using them when the
campaign's live test exposed the session-growth pathology and this
module converged on :class:`ValidationWorker`'s proven fast path.

Ontology Terms
--------------
None written.  Reads every triple of the tree under validation;
shape selection is :class:`InputContract`'s.

Related Modules
---------------
- :mod:`dynamat.ontology.input_contract` —
  :func:`get_cached_contract` / :func:`augment_with_external_types` /
  :meth:`InputContract.validate_graph`.
- :mod:`..workers.validation_worker` — the Export page's background
  wrapper; delegates here.
- :mod:`.campaign` — unattended caller (a violation blocks the
  member's finalize and is recorded on the campaign report).

Public API
----------
- :func:`validate_export_tree`
- :func:`build_type_index`
- :func:`augment_with_cross_refs`
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from rdflib import BNode, Graph, URIRef
from rdflib.namespace import RDF

if TYPE_CHECKING:
    from dynamat.ontology import OntologyManager

logger = logging.getLogger(__name__)


def build_type_index(per_file_graphs: dict[Path, Graph]) -> dict[str, set]:
    """Build a URI → set-of-``rdf:type``-objects index over all graphs.

    One pass over all triples — O(total triples).  Consumed by
    :func:`augment_with_cross_refs` to inject minimal type stubs for
    cross-file references.  Retained for per-file callers and tests;
    the tree entry point (:func:`validate_export_tree`) merges the
    files instead, which resolves cross-references exactly.

    Parameters
    ----------
    per_file_graphs : dict[Path, Graph]
        All parsed TTL graphs from the export directory.

    Returns
    -------
    dict[str, set]
        Maps ``str(uri_subject)`` → set of ``rdf:type`` objects
        (``URIRef`` or ``BNode``) found anywhere in the input graphs.
    """
    index: dict[str, set] = {}
    for g in per_file_graphs.values():
        for subj, _, obj in g.triples((None, RDF.type, None)):
            key = str(subj)
            if key not in index:
                index[key] = set()
            index[key].add(obj)
    return index


def augment_with_cross_refs(
    file_graph: Graph,
    type_index: dict[str, set],
) -> Graph:
    """Return a copy of ``file_graph`` plus cross-reference type stubs.

    For every URI that appears as an **object** in ``file_graph`` but
    whose subject is absent from it, inject ``(uri, rdf:type, type)``
    triples from ``type_index`` — the minimal closure ``sh:class``
    needs on cross-file edges.  ``file_graph`` is not mutated.
    Retained for per-file callers and tests; see
    :func:`build_type_index`.

    Parameters
    ----------
    file_graph : rdflib.Graph
        The per-file graph to augment.
    type_index : dict[str, set]
        URI → ``rdf:type`` objects from :func:`build_type_index`.

    Returns
    -------
    rdflib.Graph
    """
    file_subjects = {str(s) for s in file_graph.subjects()}

    augmented = Graph()
    for triple in file_graph:
        augmented.add(triple)

    for _, _, obj in file_graph:
        if not isinstance(obj, URIRef):
            continue
        obj_str = str(obj)
        if obj_str in file_subjects:
            continue
        for type_obj in type_index.get(obj_str, ()):
            augmented.add((obj, RDF.type, type_obj))

    return augmented


def validate_export_tree(
    destination: Path,
    ontology_manager: "OntologyManager",
    on_progress: Callable[[int, int], None] | None = None,
) -> dict[Path, Any]:
    """SHACL-validate every ``*.ttl`` under ``destination`` (fast path).

    Parameters
    ----------
    destination : pathlib.Path
        The freshly-populated export (or staged) directory.
    ontology_manager : OntologyManager
        Supplies the cached :class:`InputContract`.
    on_progress : callable or None
        ``on_progress(done, total)`` — called with ``(0, N)`` before
        the blocking validate and ``(N, N)`` after.  Per-file progress
        is not meaningful with merged validation.

    Returns
    -------
    dict[Path, ValidationResult]
        Per-file results, keyed by TTL path; violations are
        attributed to the file owning their focus node.  A TTL that
        does not parse gets one violation naming the parser error (the
        rest of the tree is still validated); a crash inside the
        validator gives every file one violation naming the error.
        Empty only when the tree holds no TTL at all.
    """
    from dynamat.ontology.input_contract import (
        augment_with_external_types,
        get_cached_contract,
    )
    from dynamat.ontology import ValidationResult
    from dynamat.ontology.validation import ValidationIssue, ValidationSeverity

    def blocked(message: str) -> ValidationResult:
        """A result carrying one violation: the gate could not check this file."""
        return ValidationResult(
            conforms=False,
            violations=[ValidationIssue(severity=ValidationSeverity.VIOLATION,
                                        message=message)],
            warnings=[], infos=[],
        )

    t_parse = time.perf_counter()
    per_file_subjects: dict[Path, set[URIRef]] = {}
    per_file_bnodes: dict[Path, set[str]] = {}
    merged = Graph()
    file_order: list[Path] = []
    unparsed: dict[Path, ValidationResult] = {}

    for ttl in sorted(Path(destination).rglob("*.ttl")):
        try:
            g = Graph()
            g.parse(str(ttl), format="turtle")
        except Exception as e:  # any parser failure: the file cannot be checked
            logger.warning("Could not parse %s: %s", ttl, e)
            unparsed[ttl] = blocked(
                f"{ttl.name} cannot be parsed, so the save gate cannot check it "
                f"({type(e).__name__}: {e})"
            )
            continue
        per_file_subjects[ttl] = {
            s for s in g.subjects() if isinstance(s, URIRef)
        }
        # BNodes captured as strings so focus_node string compares
        # work without ambiguity (pyshacl returns focus_node as str).
        per_file_bnodes[ttl] = (
            {str(s) for s in g.subjects() if isinstance(s, BNode)}
            | {str(o) for o in g.objects() if isinstance(o, BNode)}
        )
        merged += g
        file_order.append(ttl)
    logger.info(
        "validate_export_tree: parsed + merged %d files in %.2fs (%d triples)",
        len(file_order), time.perf_counter() - t_parse, len(merged),
    )

    if not file_order:
        return unparsed

    contract = get_cached_contract(ontology_manager)
    if on_progress is not None:
        on_progress(0, len(file_order))

    t_val = time.perf_counter()
    scope_subjects = {str(s) for s in merged.subjects()}
    augmented = augment_with_external_types(merged, contract.ontology_graph)
    try:
        report = contract.validate_graph(
            augmented,
            merge_ontology=False,
            scope_subjects=scope_subjects,
        )
    except Exception as e:  # a validator bug blocks the export, never waves it through
        logger.error("SHACL validation crashed on %s: %s", destination, e, exc_info=True)
        results = {
            p: blocked(
                f"SHACL validation could not run ({type(e).__name__}: {e}); "
                f"the export stays blocked until the gate runs"
            )
            for p in file_order
        }
        results.update(unparsed)
        if on_progress is not None:
            on_progress(len(file_order), len(file_order))
        return results
    logger.info(
        "validate_export_tree: validate_graph (merged, partial-graph) in "
        "%.2fs (%d violations, %d warnings, %d infos)",
        time.perf_counter() - t_val,
        len(report.errors), len(report.warnings), len(report.infos),
    )

    results: dict[Path, Any] = {
        p: ValidationResult(conforms=True, violations=[], warnings=[], infos=[])
        for p in file_order
    }

    def attribute(focus_str: str) -> Path | None:
        """Find which file owns ``focus_str`` as a subject."""
        if not focus_str:
            return None
        try:
            focus_uri = URIRef(focus_str)
        except Exception:
            focus_uri = None
        for p in file_order:
            if focus_uri is not None and focus_uri in per_file_subjects[p]:
                return p
            if focus_str in per_file_bnodes[p]:
                return p
        return None

    # One conversion (ValidationReport.to_validation_result, which keeps
    # focus node, path, value and source shape), then each issue goes to
    # the file that owns its focus node.
    converted = report.to_validation_result()
    for bucket in ("violations", "warnings", "infos"):
        for issue in getattr(converted, bucket):
            owner = attribute(issue.focus_node or "")
            if owner is None:
                continue
            getattr(results[owner], bucket).append(issue)
            if bucket == "violations":
                results[owner].conforms = False
    results.update(unparsed)

    if on_progress is not None:
        on_progress(len(file_order), len(file_order))
    return results
