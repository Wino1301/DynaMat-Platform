# tools

Development and maintenance scripts. None of this is part of the installed `dynamat` package; run everything from the repository root with the package installed (`pip install -e .`).

## CI lints

Both run on every push and pull request, and are worth running locally before you open one.

| Script | What it checks |
|---|---|
| `kg/extractors/sparql_binding.py` | Every f-string SPARQL query under `src/dynamat/` binds its interpolated values through `dynamat.ontology.query.binding_helpers`. |
| `check_readme_imports.py` | Every `from dynamat... import ...` line in tracked Markdown still resolves, so a rename cannot leave a broken copy-paste example in a README. |

## Validators

Read-only checks over ontology or data files. Safe to run against any tree.

| Script | What it does |
|---|---|
| `validate_ttl.py` | SHACL-validates one TTL file through the GUI form save gate (`rdf_core.validate_graph`: `InputContract`, subclass closure, results scoped to the file), with a readable violation report; a file passes here exactly when it would pass a save. References to individuals the ontology manager loads (packaged `class_individuals/`, the data tree's `individuals/`: a material, a bar, a `dyn:User`) resolve; a reference to a record in another data file (a test's specimen, a card's activity in a sibling file) still reads as a false `sh:class` violation. Folders and cross-file checks: `dynamat --validate [PATH ...]`. Both run the gate's two generated checks too (since 2026-10-09): the `gui:` form rules (a hidden field stored, a derived value or its uncertainty off the formula, a read-only populated field off its source, an ID off its template, a filtered-out dropdown value; source shape = the rule's URI) and the storage-unit shapes generated from `dyn:hasUnit` / `qudt:hasQuantityKind` (source shape under `https://dynamat.utep.edu/ontology/generated#`). See `src/dynamat/ontology/README.md`, *Generated checks at the gate*. |
| `validate_constraints.py` | Loads the GUI constraint definitions for a class and reports what the dependency engine will do with them. |
| `validate_statistics.py` | Checks that a manager's `get_statistics()` payload follows `STATISTICS_SPEC.md`. |
| `validate_widget.py` | For one property of a class, builds its widget and reads the factory's per-build ledger (`WidgetFactory.last_build`): the widget type the ontology requested, the decision path that chose it, and the type and class actually created (a mismatch fails). Also checks the initial value, runs the `QuantityValueWidget` checks for measurement properties, and lists the GUI constraints touching the property. Needs `PYTHONPATH="src;."`. |
| `validate_export_boundary.py` | Confirms no export-controlled material data sits inside the syncable data tree. |
| `validators/` | The reusable functions behind the scripts above (`statistics_validator`, `unit_value_widget_validator` for `QuantityValueWidget`, `convert_units`). `tests/integration/test_statistics_spec_conformance.py` runs the statistics validator across the managers. |
| `STATISTICS_SPEC.md` | The unified statistics structure the managers report. |

## Inspection and utilities

| Script | What it does |
|---|---|
| `inspect_instance_index.py` | Points `InstanceQueryBuilder` at a folder of TTL files and prints the resulting index (text or `--json`). Useful when an entity does not appear in a selector. |
| `lookup_qudt_unit.py` | Looks up a unit in the curated QUDT unit dictionary (plus the lab extension) by name or quantity kind; accepts `unit:`, `qkdv:` and `dyn:` (project-defined unit) prefixes. Offline. |
| `check_qudt_dictionary.py` | Maintainer check of the curated unit dictionary (`src/dynamat/ontology/qudt/qudt_units.ttl`). Default: downloads QUDT 2.1 and fails on any drift of the QUDT-sourced entries (symbol, label, factor, offset, kind membership), listing the project-defined entries separately (project-defined units such as `dyn:MicroSTRAIN` are only listed, never checked against QUDT). `--kind Length` lists QUDT's candidate units for a kind. `--scan-data` (offline) reports unit references in the source and data trees the dictionary cannot resolve. |
| `bench_mesh_decimation.py` | Benchmarks the lattice STL decimation modes across a standard structure set. |
| `visualize_jc_pinn_architecture.py` | Renders a wireframe figure of the PINN architecture with a Johnson-Cook head. |

## Data-tree maintenance

These write to a user data tree. Both are dry-run by default; read `--help` first.

| Script | What it does |
|---|---|
| `rename_specimen.py` | Renumbers a specimen within one data tree and rewrites every cross-bundle reference to it (calibration runs, models, catalog consensus values); exits 1 when a record still names the old ID afterwards. |
| `reconcile_user_data.py` | Merges one specimen tree into another, reconciling IDs the two share. |

Entering specimens is not a script here: `dynamat specimen create | update | export` (the package CLI, `src/dynamat/services/cli.py`) saves specimens from a CSV or JSON file under the specimen form's rules, with the same dry-run-by-default / `--apply` convention.  SHPB tests likewise: `dynamat shpb setup` (conditions from a lab log) and `dynamat shpb analyze` (the wizard's analysis on a raw CSV, with acceptance checks and a diagnostic plot; `src/dynamat/services/shpb_cli.py`).  Catalog entries (materials, bars, strain gauges, pulse shapers, batches, users, bounds cards, vocabularies): `dynamat catalog create | update | export | fields` (`src/dynamat/services/catalog_cli.py`), under the catalog editor's rules.  See `src/dynamat/services/README.md`.

## Subfolders

| Folder | Contents |
|---|---|
| `kg/` | The federated knowledge graph over code, ontology and docs: build, query and the extractors. See `kg/README.md`. |
| `gitea/` | Setup guide and data-repository templates for the optional multi-machine data sync. See `gitea/README.md`. |
| `migrations/` | Historical one-shot data migrations, kept for provenance. Not needed for a new installation. See `migrations/README.md`. |
