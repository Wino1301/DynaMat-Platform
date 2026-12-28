# Data-repository git templates

Canonical `.gitignore` / `.gitattributes` for the **DynaMat data repository**
(the Gitea-tracked `USER_DATA_DIR` tree), staged here so a future init path
(`dynamat --init-data-repo` / SyncManager) copies them into the data-tree
root at `git init` time. Rename `.template` off on copy.

These govern the **data** repo, not this code repo.

## Sync policy

| Category | Files | Disposition | Rationale |
|----------|-------|-------------|-----------|
| FAIR metadata | `*.ttl`, `*.json` | **plain git** | Small (~8 MB), diffable, the source of truth |
| Calibration surfaces/assessment | `calibration/**/surfaces/*.csv`, `calibration/**/assessment/*.csv` | **plain git** | Genuinely small text (~6 MB total), diffable, part of run provenance |
| Calibration training logs | `calibration/**/logs/**` (`epoch_metrics`, `gradient_norms`, `network_health`, `per_layer_gradient_norms`) | **Git LFS** | Per-epoch telemetry, 11-13 MB per run and one more set with every run. Too large for the web UI to diff usefully, so plain git bought nothing and grew the pack without bound (rule added 2026-08-03 — logs were 93 MiB of the first seed's 93 MiB pack, 229 MB accumulated by then) |
| Raw signals | `**/raw/**` (`*.csv`, ~4.6 MB each) | **Git LFS** | Irreplaceable experimental source |
| Checkpoints | `*.pt` (~31 MB) | **Git LFS** | Expensive to retrain, not bit-reproducible |
| SimRun artifact | `specimens/<ID>/<ID>_SimRun_NNN/processed/*_stress_strain.csv` | **plain git** | Small derived run artifact, kept as FAIR provenance |
| Processed signals | specimen/elastic `processed/` (`/specimens/*/processed/`, `/shpb_elastic/*/processed/`; `*.csv` + `*.parquet`, ~3 GB) | **ignored** | Reproducible from `raw/ + TTL` (see caveat); anchored so the deeper SimRun `processed/` is NOT caught |
| Kept analyses | `specimens/<ID>/analyses/<YYYYMMDD>_<sha8>/`: one processed `*.csv` (~13 MB) and the test's `*.ttl` | **CSV in Git LFS, TTL in plain git** | The version of a test a saved calibration, bounds card or simulation read; a later analysis replaces the current files, so these cannot be rebuilt. One per version that a run read (rule added 2026-12-19) |
| Bundle meshes | `**/<owner>_ModelGen_NNN/<owner>_Model_NNN.k` (up to 218 MB for a lattice) | **Git LFS** | The mesh a simulation ran on, one per model-generation bundle. A simulation records the k-file with its checksum, and a regeneration is not guaranteed to give those bytes (rule added 2026-12-22) |
| Other FEA geometry | `*.k` elsewhere (SimRun `mesh.k` and decks); every `*.npz`, a bundle's voxel grid included | **ignored** | A deck is rebuilt from the bundle mesh + the run's TTL; the solver input stays on the machine that ran it. No simulation reads the voxel grid, only the model view's cross sections, and it can be regenerated from the design (kept local since 2026-12-27) |
| LS-DYNA results | `d3plot*`, `binout*`, `d3hsp`, `nodout`, … (extensionless) | **ignored** | Regenerable from design TTL + deck |
| Tool junk | `lspost.*` | **ignored** | LS-DYNA post-processor session/log files |
| Backup files | `*.bak` (e.g. parameter-card `.ttl.bak`) | **ignored** | Tool-written pre-overwrite backups; the live file is the record (rule added 2026-08-03 — six had reached the hub) |

Net effect on the current tree: ~3.6 GB -> well under 1 GB, with plain-git
history reduced to reviewable metadata.

> **Rule changes never retroactively convert tracked files.** A
> `.gitattributes` rule applies at `git add` time only — files committed
> before the rule keep their plain-blob form even in later commits that
> reuse the tree. After adding or widening an LFS rule, run
> `git add --renormalize .` and commit: it re-runs the LFS clean filter and
> converts existing plain blobs to pointers. (Used 2026-08-03 to convert
> the 229 MB of calibration logs plus 8 pre-rule `.pt` checkpoints and 10
> pre-rule raw CSVs that had ridden along as plain blobs since before their
> rules existed.)

## Regeneration caveat (processed signals)

Ignoring `processed/` is safe **only** because every analysis parameter is
persisted in the test TTL (`PulseDetectionParams`, `SegmentationParams`,
`AlignmentParams` including the stored shift VALUES, `ScienceWindow`).

The alignment shifts are produced by an **unseeded** stochastic optimizer
(`scipy.optimize.differential_evolution` in
`mechanical/shpb/core/pulse_alignment.py`). Re-running that search can yield
different shifts. Therefore any reprocessor that regenerates `processed/`
**must apply the stored shift values directly** (the deterministic
`_shift_signal` path / a public `apply_shifts`), never re-run the search --
otherwise derived metric triplets drift. The same constraint applies to the
wizard's reload-existing-test path.

A fresh clone's TTLs reference `processed/` files that do not exist until
regenerated. `dynamat --regenerate all --apply` rebuilds them headlessly,
applying the stored shifts via `PulseAligner.apply_shifts` and never
re-running the search — see `tools/gitea/README.md` Step 7 for the workflow
and its current validation caveat.
