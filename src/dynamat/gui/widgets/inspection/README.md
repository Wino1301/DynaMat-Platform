# TTL Inspect (inspection)

Explore saved instance metadata as a navigable RDF graph.

## Role in the Platform

The metadata twin of the numeric Visualize tab. Where Visualize plots a
specimen's `raw/` and `processed/` data columns, the Inspect tab renders the
saved `*.ttl` metadata — the specimen file plus every test, model, and
simulation TTL, including those nested in per-activity subfolders — as a
navigable graph. Three views are offered: an **Activity** tree (specimen-rooted,
following `dyn:`/`prov:` links so a simulation reads as `SimRun -> SimResult ->
artifacts`), a flat **Subject** tree (raw triple structure), and faithful **Raw
Turtle**. Blank-node `QuantityValue` measurements flatten inline; URI objects
resolve against the in-memory ontology (`rdfs:label` + `rdf:type`) and are
click-to-navigate, walking across data trees (a calibration card under
`calibration/`, a lattice design under `lattice_designs/`) by resolving the URI
through a cross-tree subject index. The data layer (`ttl_source`, `ttl_model`)
is Qt-free so discovery and the graph-to-tree transform stay unit-testable.

## Ontology Terms Used

- `dyn:Specimen` — the root subject each Activity tree is built around
- `dyn:hasMaterial`, `dyn:hasOriginalLength`, `dyn:hasDataSeries`, `dyn:hasAnalysisFile` — example object/measurement predicates the tree renders and resolves
- `prov:used`, `prov:generated`, `prov:wasGeneratedBy` — the activity links the Activity view follows (`SimRun -> SimResult -> artifacts`)
- `rdfs:label`, `rdf:type` — resolved from the backdrop ontology to annotate each URI object
- `unit:MilliM` — example unit on a flattened `QuantityValue` row

## Public API

`TtlInspectorWidget` (the activity widget) is imported directly from
`ttl_inspector_widget` — it is not re-exported from the package, which would
pull PyQt6 at import. The package exports the Qt-free data layer:

Classes:
- `SubjectNode`, `PropertyNode`, `ObjectRef` — the subject-tree node types
- `EntityNode`, `EntitySection` — the activity-tree node types (nested branches)
- `SpecimenTtls` — one specimen's discovered TTL files, grouped for the selection tree

Functions:
- `discover_ttls()` — walk the specimen roots, group each specimen's TTL files into `SpecimenTtls`
- `load_graph(paths)` — parse a selected set of TTL files into one merged `rdflib.Graph`
- `build_subject_index(roots=None)` — map every subject URI across the data trees to its defining file (cross-tree navigation)
- `build_subject_tree(...)` — graph -> `list[SubjectNode]` (subject grouping + inline bnode flattening + backdrop resolution)
- `build_activity_tree(...)` — graph -> `list[EntityNode]` (specimen-rooted; tests/models/sims nest as collapsible branches)
- `build_backlinks(...)` — map each subject to the subjects that reference it (the navigation backlinks)

## Usage

```python
# Qt-free data layer — no QApplication needed
from dynamat.gui.widgets.inspection import (
    discover_ttls, load_graph, build_subject_tree, build_backlinks,
)

specimens = discover_ttls(config)                 # one SpecimenTtls per specimen
graph = load_graph(specimens[0].all_files())      # merged rdflib.Graph
subjects = build_subject_tree(graph, backdrop=om.graph)
backlinks = build_backlinks(graph)

# The Qt widget:
from dynamat.gui.widgets.inspection.ttl_inspector_widget import TtlInspectorWidget
```

## Dependencies

- **Upstream** (what this package imports from):
  - `dynamat.ontology` (`OntologyManager`, `namespace_manager`) — backdrop graph for URI resolution + cross-tree subject index
  - `dynamat.config` — `specimen_roots()` (syncable + restricted trees, honouring `paths.json` relocation)
  - `rdflib` — graph parsing/merge
- **Downstream** (what imports this package):
  - `dynamat.gui.main_window` — wires `TtlInspectorWidget` into the `inspect` activity

## Notes / Gotchas

- **Qt-free data layer.** `ttl_source` and `ttl_model` import no PyQt6 — only the widget does — so discovery and the graph-to-tree transform are testable without a `QApplication`.
- **Blank nodes flatten inline.** A `QuantityValue` (or any bnode) object expands as child predicate rows on its owning predicate, so `dyn:hasOriginalLength` reads as one expandable row (`numericValue 10.0` / `unit unit:MilliM`) instead of a four-triple blob. A visited set guards against bnode cycles.
- **URI resolution uses a backdrop graph.** Object URIs resolve against `OntologyManager.graph` (TBox + individuals), so `dyn:hasMaterial dyn:A356` carries the referent's `rdfs:label`/`rdf:type` even though `dyn:A356` is defined in `class_individuals/`, not the specimen file.
- **Navigation crosses data trees.** Click-through walks to a referent's definition even when it lives in another tree (calibration card, lattice design) by resolving the URI through a cross-tree subject index and loading its file on demand.

## See Also

- `src/dynamat/gui/widgets/visualization/README.md` — the numeric twin (plots data columns)
- `src/dynamat/ontology/README.md` — `OntologyManager`, the backdrop graph
- `src/dynamat/config.py` — `specimen_roots()` discovery roots
