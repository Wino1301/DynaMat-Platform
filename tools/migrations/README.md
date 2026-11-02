# tools/migrations

Historical one-shot scripts. Each one rewrote existing user-data TTL files once, to follow a change in the ontology or in how the SHPB pipeline stores a value. They are kept for provenance: the data repository's history refers to the changes they made, and reading the script is the quickest way to see exactly what a given schema change did to the data.

**You do not need any of these for a new installation.** Data written by the current application already has the current shape. They matter only if you hold a data tree that predates the change in question.

## Conventions

- **The write default is not uniform. Check the table before running anything.** Fourteen scripts are a dry run by default and write only with `--apply`. Four older ones **write by default** and take `--dry-run` to preview instead. Always preview first, and work on a copy or a committed tree.
- Seven of the `--apply` scripts accept `--backup` (leave a `.bak` beside each rewritten file) and `--dir` (target a tree other than the configured data directory). `migrate_jc_predicates.py` backs up by default and takes `--no-backup`.
- Each is written to be safe to re-run over already-migrated data, but only `migrate_sed_series_unit.py`, `migrate_type_bounds_nodes.py`, `migrate_provenance_stamps.py` and `backfill_computed_qv_provenance.py` have a test that pins that (`tests/tools/migrations/`); treat a second run of the others as something to preview too.
- Run them from the repository root, for example `python tools/migrations/migrate_drop_tukey.py --dir <data tree>`.
- They are not part of the installed package and are not imported by it. `src/` and `tests/` mention some of them by path in comments, as the pointer to "how old data was brought forward".

## Scripts

Dates are the last change to the script, which is close to when the migration was run.

| Script | Date | Default | What it changed |
|---|---|---|---|
| `migrate_bar_displacement_to_particle_velocity.py` | 2026-04-10 | **writes** (`--dry-run` to preview) | Renamed the mislabelled `bar_displacement` series to `particle_velocity` and computed the real bar displacement. |
| `backfill_rise_time.py` | 2026-04-12 | **writes** (`--dry-run` to preview) | Added `dyn:hasPulseRiseTime` to SHPB test TTLs written before the writer recorded it. |
| `migrate_phase_description.py` | 2026-05-22 | dry run (`--apply` to write) | Renamed `CompositePhaseDescription` to `PhaseDescription` across user-data TTLs. |
| `migrate_strip_batch_inherited.py` | 2026-05-24 | dry run (`--apply` to write) | Removed batch-owned predicates from specimen TTLs once specimens inherit them from their batch. |
| `repopulate_specimen_material.py` | 2026-05-24 | dry run (`--apply` to write) | Follow-up to the previous script: re-attached `dyn:hasMaterial` where the strip went too far. |
| `migrate_bar_uris.py` | 2026-05-26 | dry run (`--apply` to write) | Rewrote legacy `dyn:{Incident,Striker,Transmission}Bar_C350_*` URIs to the current naming scheme. |
| `migrate_pulse_shaper_uris.py` | 2026-05-26 | dry run (`--apply` to write) | Rewrote legacy `dyn:PulseShaper_Copper_*` URIs to the current naming scheme. |
| `migrate_to_quantity_value.py` | 2026-05-28 | dry run (`--apply` to write) | The large one: converted measurement literals to `qudt:QuantityValue` blank nodes, the pattern all measurements use today. |
| `backfill_shpb_column_indices.py` | 2026-05-28 | **writes** (`--dry-run` to preview) | Set `dyn:hasColumnIndex` on SHPB data series to match the actual CSV column positions. |
| `migrate_jc_predicates.py` | 2026-06-22 | **writes** (`--dry-run` to preview) | Moved Johnson-Cook calibration cards and bounds to the model-specific subproperties introduced with the constitutive-model registry. |
| `migrate_drop_tukey.py` | 2026-07-30 | dry run (`--apply` to write) | Stripped the retired Tukey-window vocabulary. The TTL loader still tolerates the old terms and points here. |
| `backfill_sampling_interval.py` | 2026-08-04 | dry run (`--apply` to write) | Recomputed `dyn:hasSamplingInterval` from each specimen's raw time column. |
| `backfill_cluster_robust_se.py` | 2026-08-25 | dry run (`--apply` to write) | Recomputed PINN parameter standard errors on the cluster-robust (per-test) basis and recorded `dyn:hasUncertaintySource`. |
| `migrate_sed_series_unit.py` | 2026-09-25 | dry run (`--apply` to write) | Retagged the strain-energy-density series of SHPB tests from `unit:MegaPA` to `unit:MegaJ-PER-M3` (tag only; values were already MJ/m³). A text edit of one token per series, verified by re-parsing; scans the restricted tree too, takes `--dir`/`--data-dir`, no `--backup`. |
| `migrate_type_bounds_nodes.py` | 2026-09-29 | dry run (`--apply` to write) | Typed every bounds corridor blank node (`qudt:lowerBound`, previously untyped) `dyn:BoundsQuantityValue` (finding H5): one `a dyn:BoundsQuantityValue ;` inserted per node, plus `@prefix dyn:` where missing. Text edit located by a string/comment-aware tokenizer, verified by re-parsing (new graph isomorphic to old plus the type triples). Skips already-typed and otherwise-typed corridors and named subjects. Roots are positional (default `Config.USER_DATA_DIR` plus the restricted twin; `--dir` also accepted), `--exclude <prefix>` repeatable, no `--backup`. |
| `migrate_provenance_stamps.py` | 2026-09-30 | dry run (`--apply` to write) | Finding H8: moved the operator of SHPB-simulation and model-generation activities from `dyn:hasOperator` (IRI objects only; the comparison-operator string on measurement-criterion blank nodes is untouched) to `dyn:hasUser`, gave every activity a `dyn:hasUser`, and backfilled `dyn:hasCreatedBy` / `hasCreatedDate` / `hasAppVersion` on every stamp-scope record (URI subjects under `dyn:Entity` plus JC/ZA parameter cards, JC/ZA parameter-bounds cards and bounds derivations; `User`, `Laboratory`, `DataSeries`, `SHPBSimulationResult` and blank nodes exempt; classes read from the ontology). Dates come from the record's own timestamps, then its generating activity, then the file mtime (listed; `--mtime-date-override PATH=YYYY-MM-DD`, repeatable, replaces that fallback date for matching files and must match a scanned file); versions from a git-reconstructed `Config.VERSION` timeline. Requires `--user`. Same text-edit + re-parse verification as the H5 script, plus a second-pass-plans-nothing check; `--verbose` for per-file detail, no `--backup`. |
| `migrate_pulse_shaper_disc_type.py` | 2026-11-02 | dry run (`--apply` to write) | The pulse-shaper split: `dyn:PulseShaper` became the untyped parent of `dyn:PulseShaperDisc` and `dyn:PulseShaperStack`, so every catalog shaper typed `dyn:PulseShaper` alone (each a single disc) was retyped `dyn:PulseShaperDisc`. URIs unchanged, so test links and consensus rise times stay. One class token per entry replaced, verified by re-parsing (new graph isomorphic to the old with the type swapped); a file whose bare class tokens do not match the entries to retype is refused. Scans the individuals roots (open + restricted; `--dir` repeatable), no `--backup`; pinned by `tests/tools/migrations/`. |
| `backfill_computed_qv_provenance.py` | 2026-10-09 | dry run (`--apply` to write) | Finding H9: stamped the values the SHPB wizard computes -- the `qudt:QuantityValue` blank nodes under `dyn:hasPulseDuration` / `hasPulseLength` / `hasPulseSpeed` / `hasPulseStrainAmplitude` / `hasPulseStressAmplitude` / `hasPulseRiseTime` / `hasMeasuredWaveSpeed` of a `dyn:SHPBCompression` test, and `dyn:hasSamplingInterval` of a `dyn:RawSignal` -- with `prov:wasGeneratedBy` the test (for a signal, the one test that lists it under `dyn:hasDataSeries`) and `dc:source "Computed"^^xsd:string` (typed, as the writer and `dyn:ComputedQuantityValueShape` require), as commit 65822b29 does for new tests. Two lines inserted inside each node's `[ ... ]` block in writer order, plus `@prefix dc:` / `prov:` where missing. Nodes that already name an activity are left alone; a different stored `dc:source` is kept and listed; literal-valued pulse properties (16 legacy SS316 tests) and signals without exactly one owning test are skipped and listed. Same text-edit + re-parse verification as the H8 script (new graph = old plus exactly the planned triples) and a second-pass-plans-nothing check. Roots positional (default `Config.USER_DATA_DIR` plus the restricted twin; `--dir` also accepted), `--exclude <prefix>` repeatable, no `--backup`. |

## Companion audit

| Script | Date | Default | What it does |
|---|---|---|---|
| `audit_property_domains.py` | 2026-04 | read-only | Checked that the migration pass above had put each `dyn:` predicate on a subject of the right domain class. |

**It does not run as written** — see its module docstring. It targets `user_data/specimens`, a path that stopped existing when user data left git tracking, and `Path.rglob` on a missing directory returns empty *without raising*, so it prints "Files checked: 0 / ALL PROPERTIES ON CORRECT DOMAIN NODES" and exits 0. Fixing the path is not enough either: its `DOMAIN_MAP` and `TYPE_PARENTS` are a hand-written April-2026 snapshot of `rdfs:domain` and `rdfs:subClassOf` (≈143 domains and 3 subclass edges, against 455 and 98 today), so against the current tree it reports ~6,500 violations that are nearly all false. Reviving it means reading both from the loaded ontology instead of hardcoding them.

## Adding one

A new migration belongs here when a released ontology change makes existing data invalid or ambiguous. Follow the conventions above (dry run by default, idempotent, `--dir`), add a row to the table, and mention the script by path in the loader or writer that tolerates the old shape, so the next reader can find it.
