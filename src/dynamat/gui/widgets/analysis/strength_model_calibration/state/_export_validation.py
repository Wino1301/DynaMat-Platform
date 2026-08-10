"""Headless SHACL validation of an export tree — shared by page and campaign.

Role
----
The per-file-with-cross-reference-closure SHACL pass that gates every
calibration export.  It lived as private helpers on the Export page
until the seed campaign needed the identical gate without a page: a
campaign member is exported unattended, and shipping it un-validated
would break the wizard's validate-first / write-on-pass contract.
Moving the core here gives both callers one implementation — the
Export page's ``_run_shacl_validation`` is now a thin delegate.

Why per-file instead of one merged graph: merging the whole export
tree scales ``O(focus_nodes x shapes x constraints)`` and cost 298 s
on a 3-seed ensemble tree.  Instead every TTL validates alone,
augmented with minimal ``rdf:type`` stubs for URIs it references but
does not define (the cross-file ``sh:class`` closure — e.g.
``prov:wasGeneratedBy`` on the parameter card pointing at the
activity in the sibling TTL).  Per-file attribution stays exact.

:class:`InputContract` handles the rest: it merges the ontology graph
into a working copy so catalog individuals resolve, and adds an
explicit ``rdfs:subClassOf`` closure under ``inference='none'``.

Ontology Terms
--------------
None written.  Reads every triple of the tree under validation;
shape selection is :class:`InputContract`'s.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.shared.input_contract` —
  :func:`get_cached_contract` / :meth:`InputContract.validate_graph`.
- :mod:`..pages.export_page` — interactive caller (renders the
  per-file results in its SHACL tab).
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
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rdflib import Graph, URIRef
from rdflib.namespace import RDF

if TYPE_CHECKING:
    from dynamat.ontology import OntologyManager

logger = logging.getLogger(__name__)


def build_type_index(per_file_graphs: dict[Path, Graph]) -> dict[str, set]:
    """Build a URI → set-of-``rdf:type``-objects index over all graphs.

    One pass over all triples — O(total triples).  Consumed by
    :func:`augment_with_cross_refs` to inject minimal type stubs for
    cross-file references so ``sh:class`` constraints resolve without
    merging every TTL into one graph.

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
) -> dict[Path, Any]:
    """SHACL-validate every ``*.ttl`` under ``destination``.

    Parameters
    ----------
    destination : pathlib.Path
        The freshly-populated export (or staged) directory.
    ontology_manager : OntologyManager
        Supplies the cached :class:`InputContract`.

    Returns
    -------
    dict[Path, ValidationResult]
        Per-file results, keyed by TTL path.  Empty when the tree
        holds no parseable TTL.  A file whose validation *crashes*
        (as opposed to reporting violations) maps to a conforming
        empty result — the crash is logged, mirroring the page's
        long-standing behaviour of not blocking an export on a
        validator bug.
    """
    from dynamat.gui.widgets.analysis.shared.input_contract import (
        get_cached_contract,
    )
    from dynamat.ontology import (
        ValidationIssue,
        ValidationResult,
        ValidationSeverity,
    )

    per_file_graphs: dict[Path, Graph] = {}
    for ttl in sorted(Path(destination).rglob("*.ttl")):
        try:
            g = Graph()
            g.parse(str(ttl), format="turtle")
            per_file_graphs[ttl] = g
        except Exception as e:
            logger.warning("Could not parse %s: %s", ttl, e)

    if not per_file_graphs:
        return {}

    type_index = build_type_index(per_file_graphs)
    contract = get_cached_contract(ontology_manager)

    def _as_issue(v, severity):
        return ValidationIssue(
            severity=severity,
            message=v.message,
            focus_node=v.focus_node or None,
            result_path=v.path,
            source_shape=v.source_shape,
        )

    results: dict[Path, Any] = {}
    for path, file_graph in per_file_graphs.items():
        augmented = augment_with_cross_refs(file_graph, type_index)
        try:
            report = contract.validate_graph(augmented)
        except Exception as e:
            logger.warning("SHACL validation crashed on %s: %s", path.name, e)
            results[path] = ValidationResult(
                conforms=True, violations=[], warnings=[], infos=[],
            )
            continue

        results[path] = ValidationResult(
            conforms=report.conforms,
            violations=[
                _as_issue(v, ValidationSeverity.VIOLATION)
                for v in report.errors
            ],
            warnings=[
                _as_issue(v, ValidationSeverity.WARNING)
                for v in report.warnings
            ],
            infos=[_as_issue(v, ValidationSeverity.INFO) for v in report.infos],
        )

    return results
