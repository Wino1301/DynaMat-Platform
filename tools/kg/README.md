# DynaMat Knowledge Graph (tools/kg)

Federated knowledge graph for the DynaMat Platform. Three layers + URI bridge, queryable via CLI or Python API.

## Setup

### Prerequisites
- Python 3.11+ (already required by DynaMat)
- RDFLib (already in requirements.txt)
- jedi (`pip install jedi` — already installed in most Python environments)

### Optional (currently broken on Windows)
- Node.js 18+ and `@sourcegraph/scip-python` for SCIP-based code indexing
  - `npm install -g @sourcegraph/scip-python`
  - Known issue: crashes on Windows due to path separator regex bug
  - Fallback: AST + jedi (currently active)

## Quick Start

```bash
# Build all layers
PYTHONUTF8=1 PYTHONPATH="src" python tools/kg/graph/build.py all

# Query
PYTHONUTF8=1 PYTHONPATH="src" python -m tools.kg.query.cli who-uses dyn:hasOriginalLength
PYTHONUTF8=1 PYTHONPATH="src" python -m tools.kg.query.cli what-is dyn:Specimen
PYTHONUTF8=1 PYTHONPATH="src" python -m tools.kg.query.cli summary

# Validate
PYTHONUTF8=1 PYTHONPATH="src" python tools/kg/graph/validate.py
```

## Architecture

```
tools/kg/
├── schema/v1/           # JSON schema definitions (pinned)
├── extractors/
│   ├── ontology.py      # RDFLib via OntologyManager → ontology_graph.json
│   ├── code.py          # Python AST + jedi → code_graph.json
│   ├── uri_bridge.py    # Regex scanner → bridge_edges.json
│   └── docs.py          # (future) Claude-as-extractor → docs_graph.json
├── graph/
│   ├── build.py         # Build orchestrator
│   └── validate.py      # Schema validation
├── query/
│   ├── facade.py        # Cross-graph query API (KGQuery class)
│   └── cli.py           # CLI entry point
├── out/                  # Outputs (gitignored)
└── snapshots/            # Prior builds for diffing (gitignored)
```

## Layers

### Ontology (ontology_graph.json)
- **Source:** `src/dynamat/ontology/` (44 TTL files)
- **Extractor:** RDFLib via OntologyManager + DomainQueries + GUISchemaBuilder
- **Nodes:** owl:Class, owl:ObjectProperty, owl:DatatypeProperty, sh:NodeShape, owl:NamedIndividual
- **Edges:** subclass_of, has_domain, has_range, has_quantity_kind, has_default_unit, shape_targets, shape_constrains, type_of
- **GUI annotations:** display_name, form_group, display_order, widget_type (on property nodes)
- **Measurement metadata:** quantity_kind, default_unit, compatible_units (on measurement properties)

### Code (code_graph.json)
- **Source:** `src/dynamat/**/*.py` (245 files via SCIP, 191 via AST fallback)
- **Primary extractor:** SCIP (Sourcegraph) — requires `index.scip` from `scip-python`
- **Fallback extractor:** Python AST + jedi (if no `index.scip` present)
- **Nodes:** module, class, function, method (with docstrings via SCIP symbol info)
- **Edges (SCIP):** `references` — 2,700 precision cross-file reference edges (every call site resolved to its definition)
- **Edges (AST):** defined_in, method_of, imports, inherits — 526 internal imports resolved (99.2%)
- **SCIP advantage:** finds all 34 occurrences of `extract_numeric_value` across 7 files (AST: 6 import edges only)

#### SCIP Setup
```bash
npm install -g @sourcegraph/scip-python
# Windows requires patching scip-python.js (path.sep regex bug):
#   In dist/scip-python.js, replace:  a=new RegExp(o.sep,"g")
#   With: a=new RegExp(o.sep.replace("\\","\\\\"),"g")
scip-python index --project-name dynamat --output tools/kg/out/index.scip src/
```

### URI Bridge (bridge_edges.json)
- **Source:** `src/dynamat/**/*.py` (204 files)
- **Extractor:** Regex scan for prefixed URIs (dyn:, gui:, qudt:, unit:, qkdv:, sh:) and full URIs
- **Edges:** references_ontology_term (code file:line → ontology URI)
- **Limitation:** Does not capture bare local names (e.g., `'hasOriginalLength'` without `dyn:` prefix)

### Docs (docs_graph.json) — Not Yet Built
- **Source:** `src/dynamat/**/*.md` + `improvements/*.md`
- **Extractor:** Claude-as-extractor skill (LLM entity/relation extraction)
- **Planned:** Entity + relation extraction, community detection, LLM summaries

## Query API

```python
from tools.kg.query.facade import KGQuery

kg = KGQuery()

# Who uses a URI? (ontology def + code refs + doc mentions)
result = kg.who_uses_uri("dyn:hasOriginalLength")

# What is a concept? (class + properties + shapes + code refs)
result = kg.what_is("dyn:Specimen")

# Quick stats
result = kg.summary()
```

## Rebuild

Run after commits that change code, ontology, or docs:

```bash
PYTHONUTF8=1 PYTHONPATH="src" python tools/kg/graph/build.py all
```

Or per-layer: `ontology`, `code`, `bridge`.

## Schema Versioning

Every output JSON includes `schema_version`, `built_at`, and `git_sha`. The query facade checks staleness automatically and warns if the graph is behind HEAD.
